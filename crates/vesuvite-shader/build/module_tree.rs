//! Reads a crate's module tree from its source text and tells test-only files from production files.
use std::collections::{BTreeSet, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

/// Files the module tree reaches, relative to the source root with `/` separators.
#[derive(Debug, Default)]
pub struct ModuleTree {
    /// Reached by at least one declaration that a build without `cfg(test)` can take, or included by such a file.
    pub production: BTreeSet<String>,
    /// Reached only through declarations that need `cfg(test)`.
    pub test_only: BTreeSet<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    Ident(String),
    Str(String),
    Punct(char),
}

impl Tok {
    pub fn is(&self, c: char) -> bool {
        *self == Tok::Punct(c)
    }
}

/// One file to read: `children` is the directory its plain `mod x;` declarations resolve in.
#[derive(Clone, PartialEq, Eq, Hash)]
struct Visit {
    file: PathBuf,
    children: PathBuf,
    gated: bool,
}

/// Follow every `mod` declaration from `src/<root>`; any declaration or include that cannot be resolved is an error.
pub fn read(src: &Path, root: &str) -> Result<ModuleTree, String> {
    let src = src.canonicalize().map_err(|e| format!("{}: {e}", src.display()))?;
    follow(&src, Visit { file: src.join(root), children: src.clone(), gated: false })
}

/// The same from the file of the module `name` of the crate root.
pub fn read_module(src: &Path, name: &str) -> Result<ModuleTree, String> {
    let src = src.canonicalize().map_err(|e| format!("{}: {e}", src.display()))?;
    follow(&src, by_name(name, &src, false)?)
}

fn follow(src: &Path, first: Visit) -> Result<ModuleTree, String> {
    let mut work = vec![first];
    let mut seen = HashSet::new();
    let mut production = BTreeSet::new();
    let mut gated = BTreeSet::new();
    while let Some(visit) = work.pop() {
        if !seen.insert(visit.clone()) {
            continue;
        }
        let name = relative(src, &visit.file)?;
        if visit.gated { gated.insert(name) } else { production.insert(name) };
        let text = fs::read_to_string(&visit.file).map_err(|e| format!("{}: {e}", visit.file.display()))?;
        let found = lex(&text)
            .and_then(|tokens| declarations(&tokens, &visit))
            .map_err(|e| format!("{}: {e}", visit.file.display()))?;
        for file in found.included {
            production.insert(relative(src, &file)?);
        }
        work.extend(found.modules);
    }
    let test_only = gated.difference(&production).cloned().collect();
    Ok(ModuleTree { production, test_only })
}

pub fn relative(src: &Path, file: &Path) -> Result<String, String> {
    file.strip_prefix(src)
        .map_err(|_| format!("{} is outside {}", file.display(), src.display()))?
        .to_str()
        .map(|s| s.replace('\\', "/"))
        .ok_or_else(|| format!("non-UTF-8 source path: {}", file.display()))
}

#[derive(Default)]
struct Found {
    modules: Vec<Visit>,
    included: Vec<PathBuf>,
}

enum Scope {
    Module { gated: bool, children: PathBuf },
    Other,
}

fn declarations(tokens: &[Tok], visit: &Visit) -> Result<Found, String> {
    let dir = visit.file.parent().ok_or("a source file has no directory")?;
    let mut found = Found::default();
    let mut scopes: Vec<Scope> = Vec::new();
    let mut attributes: Vec<&[Tok]> = Vec::new();
    let mut at = 0;
    while at < tokens.len() {
        match &tokens[at] {
            Tok::Punct('#') => {
                let inner = tokens.get(at + 1).is_some_and(|t| t.is('!'));
                let open = at + 1 + usize::from(inner);
                if tokens.get(open).is_some_and(|t| t.is('[')) {
                    let end = close(tokens, open)?;
                    let attribute = &tokens[open + 1..end];
                    if inner && ["cfg", "cfg_attr", "path"].iter().any(|n| named(attribute, n)) {
                        return Err(format!("unsupported inner attribute {attribute:?}"));
                    }
                    if !inner {
                        attributes.push(attribute);
                    }
                    at = end;
                }
            }
            Tok::Punct('{') => {
                scopes.push(Scope::Other);
                attributes.clear();
            }
            Tok::Punct('}') => {
                scopes.pop().ok_or("unbalanced `}`")?;
                attributes.clear();
            }
            Tok::Punct(';' | ',') => attributes.clear(),
            Tok::Ident(word) if word == "mod" => {
                let Some(Tok::Ident(name)) = tokens.get(at + 1) else {
                    return Err(format!("`mod` without a plain name before {:?}", tokens.get(at + 1)));
                };
                let name = name.strip_prefix("r#").unwrap_or(name);
                if attributes.iter().any(|a| named(a, "cfg_attr")) {
                    return Err(format!("`mod {name}` has a `cfg_attr`, which this reader does not evaluate"));
                }
                let (outer, children) = enclosing(&scopes, visit);
                let gated = outer || attributes.iter().any(|a| gates(a));
                let path = attributes.iter().find(|a| named(a, "path"));
                match tokens.get(at + 2) {
                    Some(t) if t.is('{') => {
                        if path.is_some() {
                            return Err(format!("inline `mod {name}` has a `path` attribute"));
                        }
                        let children = children.join(name);
                        scopes.push(Scope::Module { gated, children });
                    }
                    Some(t) if t.is(';') => {
                        if matches!(scopes.last(), Some(Scope::Other)) {
                            return Err(format!("`mod {name};` inside a block"));
                        }
                        let base = if scopes.is_empty() { dir } else { children };
                        found.modules.push(match path {
                            Some(p) => by_path(p, name, base, gated)?,
                            None => by_name(name, children, gated)?,
                        });
                    }
                    other => return Err(format!("`mod {name}` followed by {other:?}")),
                }
                attributes.clear();
                at += 2;
            }
            Tok::Ident(word)
                if !enclosing(&scopes, visit).0
                    && ["include", "include_str", "include_bytes"].contains(&word.as_str())
                    && tokens.get(at + 1).is_some_and(|t| t.is('!')) =>
            {
                match tokens.get(at + 3) {
                    // Its own `mod` and `include!` items would go unread, and a file they name could count as test-only.
                    Some(Tok::Str(file)) if word == "include" => {
                        return Err(format!("`include!(\"{file}\")`: declare it as a module instead"));
                    }
                    Some(Tok::Str(file)) if file.ends_with(".rs") => found.included.push(existing(&dir.join(file))?),
                    // The digest takes Rust files alone.
                    Some(Tok::Str(file)) => return Err(format!("`{word}!(\"{file}\")`: not a Rust file")),
                    _ => {
                        let end = close(tokens, at + 2)?;
                        if !tokens[at + 2..end].contains(&Tok::Str("OUT_DIR".to_owned())) {
                            return Err(format!("`{word}!` of a file this reader cannot resolve"));
                        }
                    }
                }
            }
            _ => {}
        }
        at += 1;
    }
    if scopes.is_empty() { Ok(found) } else { Err("unbalanced `{`".to_owned()) }
}

/// Whether the innermost module needs `cfg(test)`, and the directory its plain `mod x;` declarations resolve in.
fn enclosing<'a>(scopes: &'a [Scope], visit: &'a Visit) -> (bool, &'a Path) {
    scopes
        .iter()
        .rev()
        .find_map(|s| match s {
            Scope::Module { gated, children } => Some((*gated, children.as_path())),
            Scope::Other => None,
        })
        .unwrap_or((visit.gated, &visit.children))
}

/// A `cfg` that cannot hold unless `test` is set.
pub fn gates(attribute: &[Tok]) -> bool {
    named(attribute, "cfg") && needs_test(&attribute[1..])
}

fn named(attribute: &[Tok], name: &str) -> bool {
    matches!(attribute.first(), Some(Tok::Ident(n)) if n == name)
}

fn existing(file: &Path) -> Result<PathBuf, String> {
    file.canonicalize().map_err(|e| format!("{}: {e}", file.display()))
}

fn by_path(attribute: &[Tok], name: &str, base: &Path, gated: bool) -> Result<Visit, String> {
    match attribute {
        [_, eq, Tok::Str(path)] if eq.is('=') && !path.contains('\\') => {
            let file = existing(&base.join(path)).map_err(|e| format!("`mod {name};`: {e}"))?;
            let children = file.parent().ok_or("a source file has no directory")?.to_path_buf();
            Ok(Visit { file, children, gated })
        }
        _ => Err(format!("`mod {name};` has an unreadable `path` attribute")),
    }
}

fn by_name(name: &str, children: &Path, gated: bool) -> Result<Visit, String> {
    let own = children.join(name);
    let candidates = [children.join(format!("{name}.rs")), own.join("mod.rs")];
    match candidates.each_ref().map(|c| c.is_file()) {
        [true, false] => Ok(Visit { file: existing(&candidates[0])?, children: own, gated }),
        [false, true] => Ok(Visit { file: existing(&candidates[1])?, children: own, gated }),
        [both, _] => Err(format!(
            "`mod {name};` resolves to {} of {candidates:?}",
            if both { "both" } else { "neither" }
        )),
    }
}

/// `(predicate)` cannot hold unless `test` is set; anything not proven so counts as production.
fn needs_test(predicate: &[Tok]) -> bool {
    match predicate {
        [open, inner @ .., end] if open.is('(') && end.is(')') => match inner {
            [Tok::Ident(n)] => n == "test",
            [Tok::Ident(n), rest @ ..] if n == "all" => arguments(rest).iter().any(|a| needs_test(a)),
            [Tok::Ident(n), rest @ ..] if n == "any" => {
                let arguments = arguments(rest);
                !arguments.is_empty() && arguments.iter().all(|a| needs_test(a))
            }
            _ => false,
        },
        _ => false,
    }
}

/// The arguments of `(a, b(c), ..)`, each wrapped back in parentheses.
fn arguments(group: &[Tok]) -> Vec<Vec<Tok>> {
    let [_, inner @ .., _] = group else { return Vec::new() };
    let mut out = vec![Vec::new()];
    let mut depth = 0usize;
    for tok in inner {
        match tok {
            Tok::Punct('(') => depth += 1,
            Tok::Punct(')') => depth = depth.saturating_sub(1),
            Tok::Punct(',') if depth == 0 => {
                out.push(Vec::new());
                continue;
            }
            _ => {}
        }
        if let Some(last) = out.last_mut() {
            last.push(tok.clone());
        }
    }
    out.retain(|a| !a.is_empty());
    out.into_iter()
        .map(|a| [Tok::Punct('(')].into_iter().chain(a).chain([Tok::Punct(')')]).collect())
        .collect()
}

/// Index of the bracket that closes the one at `open`.
pub fn close(tokens: &[Tok], open: usize) -> Result<usize, String> {
    let mut depth = 0usize;
    for (i, tok) in tokens.iter().enumerate().skip(open) {
        match tok {
            Tok::Punct('(' | '[' | '{') => depth += 1,
            Tok::Punct(')' | ']' | '}') => {
                depth = depth.checked_sub(1).ok_or("unbalanced bracket")?;
                if depth == 0 {
                    return Ok(i);
                }
            }
            _ => {}
        }
    }
    Err("unclosed bracket".to_owned())
}

/// Identifiers, string literals and punctuation; comments, characters, numbers' values and lifetimes carry nothing here.
pub fn lex(text: &str) -> Result<Vec<Tok>, String> {
    let c: Vec<char> = text.chars().collect();
    let is = |i: usize, want: char| c.get(i) == Some(&want);
    let word = |ch: char| ch == '_' || ch.is_alphanumeric();
    let mut out = Vec::new();
    let mut i = 0;
    while i < c.len() {
        match c[i] {
            ch if ch.is_whitespace() => i += 1,
            '/' if is(i + 1, '/') => {
                while i < c.len() && c[i] != '\n' {
                    i += 1;
                }
            }
            '/' if is(i + 1, '*') => {
                let mut depth = 0usize;
                loop {
                    if i >= c.len() {
                        return Err("unclosed block comment".to_owned());
                    }
                    if is(i, '/') && is(i + 1, '*') {
                        depth += 1;
                        i += 2;
                    } else if is(i, '*') && is(i + 1, '/') {
                        depth -= 1;
                        i += 2;
                        if depth == 0 {
                            break;
                        }
                    } else {
                        i += 1;
                    }
                }
            }
            '"' => i = quoted(&c, i, None, &mut out)?,
            '\'' if is(i + 1, '\\') => {
                i += 3;
                while i < c.len() && c[i] != '\'' {
                    i += 1;
                }
                i += 1;
            }
            '\'' if is(i + 2, '\'') => i += 3,
            '\'' => i += 1,
            ch if word(ch) => {
                let start = i;
                while i < c.len() && word(c[i]) {
                    i += 1;
                }
                let ident: String = c[start..i].iter().collect();
                let hashes = c[i..].iter().take_while(|&&h| h == '#').count();
                let raw = matches!(ident.as_str(), "r" | "br" | "cr");
                if raw && is(i + hashes, '"') {
                    i = quoted(&c, i + hashes, Some(hashes), &mut out)?;
                } else if ident == "r" && hashes == 1 && c.get(i + 1).is_some_and(|&n| word(n)) {
                    let start = i + 1;
                    i = start;
                    while i < c.len() && word(c[i]) {
                        i += 1;
                    }
                    out.push(Tok::Ident(format!("r#{}", c[start..i].iter().collect::<String>())));
                } else {
                    out.push(Tok::Ident(ident));
                }
            }
            ch => {
                out.push(Tok::Punct(ch));
                i += 1;
            }
        }
    }
    Ok(out)
}

/// Push the literal whose opening quote is at `open` and return the index after it; `raw` holds its `#` count.
fn quoted(c: &[char], open: usize, raw: Option<usize>, out: &mut Vec<Tok>) -> Result<usize, String> {
    let mut i = open + 1;
    while i < c.len() {
        match (c[i], raw) {
            ('\\', None) => i += 2,
            ('"', _) => {
                let hashes = raw.unwrap_or(0);
                if c[i + 1..].iter().take(hashes).filter(|&&h| h == '#').count() == hashes {
                    out.push(Tok::Str(c[open + 1..i].iter().collect()));
                    return Ok(i + 1 + hashes);
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
    Err("unclosed string literal".to_owned())
}
