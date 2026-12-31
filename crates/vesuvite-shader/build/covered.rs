//! Which files the shader identity covers: follows the path dependencies of the translator and stops where a crate or a module stands in no list.
use super::module_tree::{self, Tok};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

/// What the identity takes of a crate of this workspace.
#[derive(Clone, Copy, Debug)]
pub enum Cover {
    /// Every file a build without `cfg(test)` can compile.
    Whole,
    /// Those files of these modules of the crate root. They must need no other module, and no covered crate may name one.
    Modules(&'static [&'static str]),
    /// Nothing, for this reason.
    Exempt(&'static str),
}

/// Every workspace crate the translator can reach. An entry that no manifest leads to does nothing.
pub const CRATES: &[(&str, Cover)] = &[
    ("vesuvite-shader", Cover::Whole),
    // Most of this crate describes the host's commands, and its files change many times a day. What decides emitted code is named here.
    (
        "vesuvite-gpu-abi",
        Cover::Modules(&["driver_floats", "graphics_heap", "handles", "interface", "pick_report", "push_plan", "view_record"]),
    ),
    ("vesuvite-tracy", Cover::Exempt("it times and names zones for a profiler; no emitted word depends on it")),
];

/// A covered file; `name` is `<crate>/src/<path>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Source {
    pub name: String,
    pub file: PathBuf,
}

#[derive(Debug, Default)]
pub struct Covered {
    /// By name.
    pub sources: Vec<Source>,
    /// Manifests and source directories that decide the list.
    pub watched: Vec<PathBuf>,
    /// Files of whole crates that no `mod` leads to. They are covered.
    pub unreached: Vec<String>,
}

/// The files the crate in `start` is made of, as `crates` lists them.
pub fn collect(start: &Path, crates: &[(&str, Cover)]) -> Result<Covered, String> {
    let mut out = Covered::default();
    let mut sets: Vec<(String, &'static [&'static str])> = Vec::new();
    let mut covered: Vec<(String, PathBuf)> = Vec::new();
    let mut work = vec![canonical(start)?];
    let mut seen = BTreeSet::new();
    while let Some(dir) = work.pop() {
        if !seen.insert(dir.clone()) {
            continue;
        }
        let manifest = Manifest::read(&dir)?;
        let name = manifest.package.clone().ok_or_else(|| format!("{} names no package", dir.display()))?;
        let rule = crates.iter().find(|(of, _)| *of == name).map(|(_, rule)| *rule).ok_or_else(|| {
            format!("the shader translator is built from `{name}`, which stands in no list of build/covered.rs: cover it, or exempt it with a reason")
        })?;
        out.watched.push(dir.join("Cargo.toml"));
        if !matches!(rule, Cover::Exempt(_)) && !covered.is_empty() && dir.join("build.rs").is_file() {
            return Err(format!("`{name}` has a build script, whose output the shader identity does not see"));
        }
        let src = dir.join("src");
        let files = match rule {
            Cover::Exempt("") => return Err(format!("`{name}` is exempt without a reason")),
            Cover::Exempt(_) => continue,
            Cover::Whole => {
                let tree = module_tree::read(&src, "lib.rs").map_err(|e| format!("the module tree of `{name}`: {e}"))?;
                let mut all = Vec::new();
                rust_files(&src, &src, &mut all)?;
                all.retain(|file| !tree.test_only.contains(file));
                out.unreached.extend(all.iter().filter(|f| !tree.production.contains(*f)).map(|f| format!("{name}/src/{f}")));
                all
            }
            Cover::Modules(set) => {
                sets.push((name.replace('-', "_"), set));
                modules(&name, &src, set)?
            }
        };
        if files.is_empty() {
            return Err(format!("`{name}` has no covered file"));
        }
        for file in files {
            let path = src.join(&file);
            covered.push((format!("{name}/src/{file}"), path));
        }
        out.watched.push(src);
        work.extend(manifest.path_dependencies(&dir, &mut out.watched)?);
    }
    for (name, file) in &covered {
        let text = read(file)?;
        for (of, set) in &sets {
            if text.contains(of.as_str()) && !name.starts_with(&format!("{}/", of.replace('_', "-"))) {
                only_names(&production_tokens(name, &text)?, of, set).map_err(|e| format!("{name}: {e}"))?;
            }
        }
    }
    covered.sort();
    out.sources = covered.into_iter().map(|(name, file)| Source { name, file }).collect();
    out.watched.sort();
    out.watched.dedup();
    Ok(out)
}

/// The files of `set`, after a look whether they stand alone in their crate.
fn modules(name: &str, src: &Path, set: &[&str]) -> Result<Vec<String>, String> {
    let whole = module_tree::read(src, "lib.rs").map_err(|e| format!("the module tree of `{name}`: {e}"))?;
    let mut files = BTreeSet::new();
    for module in set {
        let tree = module_tree::read_module(src, module).map_err(|e| format!("the listed module `{name}::{module}`: {e}"))?;
        files.extend(tree.production);
    }
    if let Some(apart) = files.iter().find(|file| !whole.production.contains(*file)) {
        return Err(format!("`{name}` does not build the listed file src/{apart}"));
    }
    let mut types = BTreeSet::new();
    for file in &files {
        let at = format!("{name}/src/{file}");
        let tokens = production_tokens(&at, &read(&src.join(file))?)?;
        stands_alone(&tokens, file, set).map_err(|e| format!("{at}: {e}"))?;
        types.extend(declared(&tokens));
    }
    for file in whole.production.difference(&files) {
        let at = format!("{name}/src/{file}");
        let tokens = production_tokens(&at, &read(&src.join(file))?)?;
        let own = declared(&tokens);
        if let Some(of) = implemented(&tokens).into_iter().find(|of| types.contains(of) && !own.contains(of)) {
            return Err(format!("{at}: an `impl` of `{of}`, whose module is covered while this one is not"));
        }
    }
    Ok(files.into_iter().collect())
}

fn read(file: &Path) -> Result<String, String> {
    fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))
}

fn canonical(path: &Path) -> Result<PathBuf, String> {
    path.canonicalize().map_err(|e| format!("{}: {e}", path.display()))
}

fn rust_files(dir: &Path, src: &Path, out: &mut Vec<String>) -> Result<(), String> {
    let failed = |e: std::io::Error| format!("{}: {e}", dir.display());
    for entry in fs::read_dir(dir).map_err(failed)? {
        let path = entry.map_err(failed)?.path();
        if path.is_dir() {
            rust_files(&path, src, out)?;
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push(module_tree::relative(src, &path)?);
        }
    }
    Ok(())
}

/// What the file holds without the items that need `cfg(test)`. Where an item's end is not plain, more of it stays.
fn production_tokens(name: &str, text: &str) -> Result<Vec<Tok>, String> {
    let tokens = module_tree::lex(text).map_err(|e| format!("{name}: {e}"))?;
    let mut out = Vec::new();
    let mut at = 0;
    while at < tokens.len() {
        if tokens[at].is('#') && tokens.get(at + 1).is_some_and(|t| t.is('[')) {
            let end = module_tree::close(&tokens, at + 1).map_err(|e| format!("{name}: {e}"))?;
            if module_tree::gates(&tokens[at + 2..end]) {
                at = end_of_item(&tokens, end + 1).map_err(|e| format!("{name}: {e}"))?;
                continue;
            }
        }
        out.push(tokens[at].clone());
        at += 1;
    }
    Ok(out)
}

/// The index behind the item at `at`: behind its first `;`, `,` or braces.
fn end_of_item(tokens: &[Tok], mut at: usize) -> Result<usize, String> {
    while let Some(tok) = tokens.get(at) {
        match tok {
            Tok::Punct('{') => return Ok(module_tree::close(tokens, at)? + 1),
            Tok::Punct('(' | '[') => at = module_tree::close(tokens, at)? + 1,
            Tok::Punct(';' | ',') => return Ok(at + 1),
            Tok::Punct(')' | ']' | '}') => return Ok(at),
            _ => at += 1,
        }
    }
    Ok(at)
}

/// Every path that begins with `root` goes on with a module of `set`.
fn only_names(tokens: &[Tok], root: &str, set: &[&str]) -> Result<(), String> {
    for (at, _) in tokens.iter().enumerate().filter(|(_, t)| matches!(t, Tok::Ident(n) if n == root)) {
        // `crate` alone is a visibility.
        if root == "crate" && tokens.get(at + 1).is_some_and(|t| t.is(')')) {
            continue;
        }
        if !path_follows(tokens, at) {
            return Err(format!("`{root}` without a module behind it; name one of {set:?}"));
        }
        for first in heads(tokens, at + 3)? {
            if !set.contains(&first.as_str()) {
                return Err(format!("`{root}::{first}` is not covered by the shader identity: use a module of {set:?}, or list its module in build/covered.rs"));
            }
        }
    }
    Ok(())
}

fn path_follows(tokens: &[Tok], at: usize) -> bool {
    [1, 2].iter().all(|k| tokens.get(at + k).is_some_and(|t| t.is(':')))
}

/// The first names of the path or of the group of paths at `at`; `*` for a glob.
fn heads(tokens: &[Tok], at: usize) -> Result<Vec<String>, String> {
    match tokens.get(at) {
        Some(Tok::Ident(name)) => Ok(vec![name.clone()]),
        Some(Tok::Punct('{')) => {
            let end = module_tree::close(tokens, at)?;
            let (mut out, mut next, mut k) = (Vec::new(), true, at + 1);
            while k < end {
                if next {
                    out.extend(heads(tokens, k)?);
                }
                next = tokens[k].is(',');
                k = if tokens[k].is('{') { module_tree::close(tokens, k)? + 1 } else { k + 1 };
            }
            Ok(out)
        }
        Some(Tok::Punct(c)) => Ok(vec![c.to_string()]),
        other => Err(format!("a path that goes on with {other:?}")),
    }
}

/// A file of the set names other modules of its crate only from the set.
fn stands_alone(tokens: &[Tok], file: &str, set: &[&str]) -> Result<(), String> {
    only_names(tokens, "crate", set)?;
    let below = file.trim_end_matches("/mod.rs").matches('/').count();
    let mut at = 0;
    while at < tokens.len() {
        let mut steps = 0;
        while matches!(tokens.get(at), Some(Tok::Ident(n)) if n == "super") && path_follows(tokens, at) {
            steps += 1;
            at += 3;
        }
        if steps > below {
            return Err("`super::` leads out of the covered module; write the path from `crate`".to_owned());
        }
        at += 1;
    }
    Ok(())
}

/// The types and traits the tokens declare.
fn declared(tokens: &[Tok]) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for pair in tokens.windows(2) {
        if let [Tok::Ident(kind), Tok::Ident(name)] = pair
            && ["struct", "enum", "union", "trait", "type"].contains(&kind.as_str())
        {
            out.insert(name.clone());
        }
    }
    out
}

/// The names in the self types of the `impl` items.
fn implemented(tokens: &[Tok]) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for at in 0..tokens.len() {
        let item = match at.checked_sub(1).map(|before| &tokens[before]) {
            None | Some(Tok::Punct('{' | '}' | ';' | ']')) => true,
            Some(Tok::Ident(n)) => n == "unsafe",
            Some(_) => false,
        };
        if !item || !matches!(&tokens[at], Tok::Ident(n) if n == "impl") {
            continue;
        }
        let head: Vec<&Tok> = tokens[at + 1..].iter().take_while(|t| !t.is('{')).collect();
        let of = head
            .windows(2)
            .rposition(|w| matches!(w[0], Tok::Ident(n) if n == "for") && !w[1].is('<'))
            .map_or(0, |k| k + 1);
        out.extend(head[of..].iter().filter_map(|t| match t {
            Tok::Ident(n) => Some(n.clone()),
            _ => None,
        }));
    }
    out
}

/// The parts of a `Cargo.toml` that lead to other crates. Anything it cannot read is an error.
#[derive(Debug, Default)]
struct Manifest {
    package: Option<String>,
    workspace: bool,
    /// Built into the crate or into its build script: name, then the fields that say where the crate comes from.
    dependencies: BTreeMap<String, Fields>,
    shared: BTreeMap<String, Fields>,
}

type Fields = BTreeMap<String, String>;

impl Manifest {
    fn read(dir: &Path) -> Result<Self, String> {
        let file = dir.join("Cargo.toml");
        Self::parse(&read(&file)?).map_err(|e| format!("{}: {e}", file.display()))
    }

    fn parse(text: &str) -> Result<Self, String> {
        let mut out = Self::default();
        let mut section: Vec<String> = Vec::new();
        for line in logical_lines(text)? {
            if let Some(head) = line.strip_prefix('[') {
                let head = head.trim_start_matches('[').trim_end_matches(']');
                section = split(head, '.');
                match section[0].as_str() {
                    "workspace" => out.workspace = true,
                    "patch" | "replace" => return Err(format!("[{head}]: the shader identity does not follow replaced crates")),
                    _ => {}
                }
                continue;
            }
            let (key, value) = cut(&line, '=').ok_or_else(|| format!("no `=` in {line:?}"))?;
            let path: Vec<String> = section.iter().cloned().chain(split(&key, '.')).collect();
            let path: Vec<&str> = path.iter().map(String::as_str).collect();
            let (into, rest) = match path.as_slice() {
                ["package", "name"] => {
                    out.package = Some(unquoted(&value).to_owned());
                    continue;
                }
                ["lib", "name" | "path"] | ["package", "build"] => return Err(format!("the shader identity does not follow {line:?}")),
                ["workspace", "dependencies", rest @ ..] => (&mut out.shared, rest),
                ["dependencies" | "build-dependencies", rest @ ..]
                | ["target", _, "dependencies" | "build-dependencies", rest @ ..] => (&mut out.dependencies, rest),
                _ => continue,
            };
            let [name, field @ ..] = rest else { return Err(format!("an unreadable dependency: {line:?}")) };
            let fields = into.entry((*name).to_owned()).or_default();
            match field {
                [] if value.starts_with('{') => {
                    let inner = value.trim_start_matches('{').trim_end_matches('}');
                    for part in split_raw(inner, ',').into_iter().filter(|part| !part.trim().is_empty()) {
                        let (key, value) = cut(&part, '=').ok_or_else(|| format!("no `=` in {part:?}"))?;
                        fields.insert(unquoted(&key).to_owned(), unquoted(&value).to_owned());
                    }
                }
                [] => {}
                [field] => {
                    fields.insert((*field).to_owned(), unquoted(&value).to_owned());
                }
                _ => return Err(format!("an unreadable dependency: {line:?}")),
            }
        }
        Ok(out)
    }

    /// The directories of the dependencies that are crates of this workspace.
    fn path_dependencies(&self, dir: &Path, watched: &mut Vec<PathBuf>) -> Result<Vec<PathBuf>, String> {
        let mut out = Vec::new();
        let mut root = None;
        for (name, fields) in &self.dependencies {
            let shared = fields.get("workspace").is_some_and(|v| v == "true");
            let (base, fields) = if shared {
                if root.is_none() {
                    root = Some(workspace(dir)?);
                }
                let (at, workspace) = root.as_ref().ok_or("no workspace")?;
                watched.push(at.join("Cargo.toml"));
                (at.as_path(), workspace.shared.get(name).ok_or_else(|| format!("the workspace has no dependency `{name}`"))?)
            } else {
                (dir, fields)
            };
            let Some(path) = fields.get("path") else { continue };
            if fields.get("package").is_some_and(|package| package != name) {
                return Err(format!("`{name}` is a renamed crate of this workspace, which the shader identity does not follow"));
            }
            out.push(canonical(&base.join(path))?);
        }
        Ok(out)
    }
}

fn workspace(dir: &Path) -> Result<(PathBuf, Manifest), String> {
    for at in dir.ancestors().filter(|at| at.join("Cargo.toml").is_file()) {
        let manifest = Manifest::read(at)?;
        if manifest.workspace {
            return Ok((at.to_path_buf(), manifest));
        }
    }
    Err(format!("{} is in no workspace", dir.display()))
}

/// The lines without comments; a value with open brackets goes on in the next.
fn logical_lines(text: &str) -> Result<Vec<String>, String> {
    if text.contains("\"\"\"") || text.contains("'''") {
        return Err("a string of several lines".to_owned());
    }
    let mut out: Vec<String> = Vec::new();
    let mut open = 0i32;
    for line in text.lines() {
        let line = cut(line, '#').map_or(line.to_owned(), |(before, _)| before);
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        match out.last_mut().filter(|_| open > 0) {
            Some(last) => last.push_str(line),
            None => out.push(line.to_owned()),
        }
        outside_quotes(line, |_, c| {
            open += i32::from(matches!(c, '[' | '{')) - i32::from(matches!(c, ']' | '}'));
            true
        });
    }
    if open == 0 { Ok(out) } else { Err("unbalanced brackets".to_owned()) }
}

/// Calls `see` with the place of every character outside quotes, until it says no.
fn outside_quotes(text: &str, mut see: impl FnMut(usize, char) -> bool) {
    let (mut quote, mut escaped) = (None, false);
    for (at, c) in text.char_indices() {
        match quote {
            Some(_) if escaped => escaped = false,
            Some('"') if c == '\\' => escaped = true,
            Some(q) if q == c => quote = None,
            Some(_) => {}
            None if matches!(c, '"' | '\'') => quote = Some(c),
            None => {
                if !see(at, c) {
                    return;
                }
            }
        }
    }
}

fn cut(text: &str, by: char) -> Option<(String, String)> {
    let mut found = None;
    outside_quotes(text, |at, c| {
        found = (c == by).then_some(at);
        found.is_none()
    });
    found.map(|at| (text[..at].trim().to_owned(), text[at + by.len_utf8()..].trim().to_owned()))
}

/// The parts between `by`, outside quotes and brackets.
fn split_raw(text: &str, by: char) -> Vec<String> {
    let (mut out, mut from, mut depth) = (Vec::new(), 0, 0i32);
    outside_quotes(text, |at, c| {
        depth += i32::from(matches!(c, '[' | '{' | '(')) - i32::from(matches!(c, ']' | '}' | ')'));
        if c == by && depth == 0 {
            out.push(text[from..at].to_owned());
            from = at + by.len_utf8();
        }
        true
    });
    out.push(text[from..].to_owned());
    out
}

fn split(text: &str, by: char) -> Vec<String> {
    split_raw(text, by).iter().map(|part| unquoted(part).to_owned()).collect()
}

fn unquoted(text: &str) -> &str {
    let text = text.trim();
    ['"', '\''].iter().find_map(|&q| text.strip_prefix(q)?.strip_suffix(q)).unwrap_or(text)
}
