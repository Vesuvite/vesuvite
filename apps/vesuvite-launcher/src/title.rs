use std::path::{Component, Path, PathBuf};

use vesuvite_core::PolicyError;

use crate::model::{FolderVerdict, KNOWN_EXE, MANIFEST_FILE, TitleFolder, TitleManifest};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XmlElement {
    pub path: String,
    pub text: String,
    pub attrs: Vec<(String, String)>,
}

struct Open<'a> {
    name: &'a str,
    index: usize,
    collecting: bool,
}

struct StartTag<'a> {
    name: &'a str,
    attrs: Vec<(String, String)>,
    self_closing: bool,
}

pub fn parse_manifest(xml: &str) -> TitleManifest {
    let elements = xml_elements(xml);
    let find = |path: &str| elements.iter().find(|e| e.path == path);
    let text_of = |path: &str| find(path).map(|e| e.text.as_str());
    let title_id_text = text_of("Game/TitleId")
        .filter(|t| !t.is_empty())
        .map(str::to_owned);
    let display_name = find("Game/ShellVisuals")
        .and_then(|e| attr(e, "DefaultDisplayName"))
        .into_iter()
        .chain(text_of("Game/DisplayName"))
        .map(str::trim)
        .find(|n| !n.is_empty() && !is_resource_ref(n))
        .map(str::to_owned);
    TitleManifest {
        title_id: text_of("Game/TitleId")
            .and_then(|t| u32::from_str_radix(t, 16).ok())
            .unwrap_or(0),
        title_id_text,
        store_id: text_of("Game/StoreId").unwrap_or_default().to_owned(),
        display_name,
        executable: find("Game/ExecutableList/Executable")
            .and_then(|e| attr(e, "Name"))
            .map(str::trim)
            .filter(|n| !n.is_empty())
            .map(str::to_owned),
        pls_mb: text_of("Game/PersistentLocalStorage/SizeMB")
            .and_then(|t| t.parse().ok())
            .unwrap_or(0),
    }
}

pub fn inspect_folder(selected: &Path) -> TitleFolder {
    let selected = match selected.parent() {
        Some(parent) if std::fs::metadata(selected).is_ok_and(|m| m.is_file()) => {
            if parent.as_os_str().is_empty() {
                Path::new(".")
            } else {
                parent
            }
        }
        _ => selected,
    };
    let policy = vesuvite_core::ensure_outside_repo(selected);
    let listing = std::fs::read_dir(selected).err();
    let Candidate {
        dir: title_dir,
        manifest,
        exe,
    } = resolve_title(selected);
    let verdict = match policy {
        Err(PolicyError::InsideRepo { root, .. }) => FolderVerdict::InsideRepo { root },
        Err(PolicyError::Io { source, .. }) => FolderVerdict::Unreadable(source.to_string()),
        Ok(()) => match listing {
            Some(e) => FolderVerdict::Unreadable(e.to_string()),
            None if exe.is_none() => FolderVerdict::MissingExecutable,
            None if manifest.is_none() => FolderVerdict::NoManifest,
            None => FolderVerdict::Valid,
        },
    };
    TitleFolder {
        selected: selected.to_path_buf(),
        title_dir,
        exe,
        manifest,
        verdict,
    }
}

pub fn xml_elements(xml: &str) -> Vec<XmlElement> {
    let mut out: Vec<XmlElement> = Vec::new();
    let mut open: Vec<Open> = Vec::new();
    let mut rest = xml;
    while !rest.is_empty() {
        let at = rest.find('<').unwrap_or(rest.len());
        push_text(&mut out, &open, &decode_entities(&rest[..at]));
        rest = &rest[at..];
        if rest.is_empty() {
            break;
        }
        if let Some(top) = open.last_mut() {
            top.collecting = false;
        }
        if let Some(body) = rest.strip_prefix("<!--") {
            let Some(end) = body.find("-->") else { break };
            rest = &body[end + 3..];
        } else if let Some(body) = rest.strip_prefix("<![CDATA[") {
            let Some(end) = body.find("]]>") else { break };
            rest = &body[end + 3..];
        } else if let Some(body) = rest.strip_prefix("<?") {
            let Some(end) = body.find("?>") else { break };
            rest = &body[end + 2..];
        } else if let Some(body) = rest.strip_prefix("<!") {
            let Some(end) = body.find('>') else { break };
            rest = &body[end + 1..];
        } else if let Some(body) = rest.strip_prefix("</") {
            let Some(end) = body.find('>') else { break };
            let name = body[..end].trim();
            if let Some(at) = open.iter().rposition(|o| o.name == name) {
                open.truncate(at);
            }
            rest = &body[end + 1..];
        } else {
            let Some((tag, after)) = parse_start_tag(&rest[1..]) else {
                break;
            };
            rest = after;
            if tag.name.is_empty() {
                continue;
            }
            let path = open
                .iter()
                .map(|o| o.name)
                .chain(std::iter::once(tag.name))
                .collect::<Vec<_>>()
                .join("/");
            out.push(XmlElement {
                path,
                text: String::new(),
                attrs: tag.attrs,
            });
            if !tag.self_closing {
                open.push(Open {
                    name: tag.name,
                    index: out.len() - 1,
                    collecting: true,
                });
            }
        }
    }
    for e in &mut out {
        let trimmed = e.text.trim();
        if trimmed.len() != e.text.len() {
            e.text = trimmed.to_owned();
        }
    }
    out
}

fn attr<'a>(e: &'a XmlElement, name: &str) -> Option<&'a str> {
    e.attrs
        .iter()
        .find(|(k, _)| k == name)
        .map(|(_, v)| v.as_str())
}

fn is_resource_ref(name: &str) -> bool {
    name.get(..12)
        .is_some_and(|p| p.eq_ignore_ascii_case("ms-resource:"))
}

fn push_text(out: &mut [XmlElement], open: &[Open], text: &str) {
    if let Some(top) = open.last().filter(|o| o.collecting) {
        out[top.index].text.push_str(text);
    }
}

fn parse_start_tag(s: &str) -> Option<(StartTag<'_>, &str)> {
    let name_end = s
        .find(|c: char| c.is_whitespace() || c == '/' || c == '>')
        .unwrap_or(s.len());
    let name = &s[..name_end];
    let mut rest = &s[name_end..];
    let mut attrs = Vec::new();
    loop {
        rest = rest.trim_start();
        match rest.chars().next()? {
            '>' => return Some((start_tag(name, attrs, false), &rest[1..])),
            '/' => {
                let after = rest[1..].trim_start();
                if let Some(end) = after.strip_prefix('>') {
                    return Some((start_tag(name, attrs, true), end));
                }
                rest = after;
            }
            '=' => rest = &rest[1..],
            _ => {
                let key_end = rest
                    .find(|c: char| c.is_whitespace() || matches!(c, '=' | '/' | '>'))
                    .unwrap_or(rest.len());
                let key = &rest[..key_end];
                let after = rest[key_end..].trim_start();
                let (value, remaining) = match after.strip_prefix('=') {
                    Some(v) => attr_value(v.trim_start())?,
                    None => (String::new(), after),
                };
                attrs.push((key.to_owned(), value));
                rest = remaining;
            }
        }
    }
}

fn start_tag<'a>(name: &'a str, attrs: Vec<(String, String)>, self_closing: bool) -> StartTag<'a> {
    StartTag {
        name,
        attrs,
        self_closing,
    }
}

fn attr_value(s: &str) -> Option<(String, &str)> {
    match s.chars().next()? {
        quote @ ('"' | '\'') => {
            let body = &s[1..];
            let end = body.find(quote)?;
            Some((decode_entities(&body[..end]), &body[end + 1..]))
        }
        _ => {
            let end = s
                .find(|c: char| c.is_whitespace() || c == '>')
                .unwrap_or(s.len());
            Some((decode_entities(&s[..end]), &s[end..]))
        }
    }
}

fn decode_entities(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('&') {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        match rest
            .find(';')
            .and_then(|end| Some((end, entity(&rest[1..end])?)))
        {
            Some((end, c)) => {
                out.push(c);
                rest = &rest[end + 1..];
            }
            None => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

fn entity(name: &str) -> Option<char> {
    match name {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        _ => {
            let digits = name.strip_prefix('#')?;
            let code = match digits.strip_prefix(['x', 'X']) {
                Some(hex) => u32::from_str_radix(hex, 16).ok()?,
                None => digits.parse().ok()?,
            };
            char::from_u32(code)
        }
    }
}

struct Candidate {
    dir: PathBuf,
    manifest: Option<TitleManifest>,
    exe: Option<PathBuf>,
}

fn resolve_entry(dir: &Path, name: &str) -> Option<PathBuf> {
    let exact = dir.join(name);
    if std::fs::symlink_metadata(&exact).is_ok() {
        return Some(exact);
    }
    #[cfg(not(windows))]
    {
        use std::os::unix::ffi::OsStrExt;
        let mut matches: Vec<std::ffi::OsString> = std::fs::read_dir(dir)
            .ok()?
            .filter_map(Result::ok)
            .map(|entry| entry.file_name())
            .filter(|file| file.to_str().is_some_and(|f| f.eq_ignore_ascii_case(name)))
            .collect();
        matches.sort_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
        matches.into_iter().next().map(|first| dir.join(first))
    }
    #[cfg(windows)]
    {
        None
    }
}

fn read_manifest(dir: &Path, canon_dir: &Path, canon_selected: &Path) -> Option<TitleManifest> {
    let path = resolve_entry(dir, MANIFEST_FILE)?;
    let canon = std::fs::canonicalize(&path).ok()?;
    if !canon.is_file() || !canon.starts_with(canon_dir) || !canon.starts_with(canon_selected) {
        return None;
    }
    let bytes = std::fs::read(&canon).ok()?;
    Some(parse_manifest(&String::from_utf8_lossy(&bytes)))
}

fn contained_subdir(
    parent: &Path,
    canon_selected: &Path,
    name: &str,
) -> Option<(PathBuf, PathBuf)> {
    let dir = resolve_entry(parent, name)?;
    let meta = std::fs::symlink_metadata(&dir).ok()?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return None;
    }
    let canon = std::fs::canonicalize(&dir).ok()?;
    (canon.is_dir() && canon.starts_with(canon_selected)).then_some((dir, canon))
}

fn resolve_title(selected: &Path) -> Candidate {
    let Ok(canon_selected) = std::fs::canonicalize(selected) else {
        return Candidate {
            dir: selected.to_path_buf(),
            manifest: None,
            exe: None,
        };
    };
    if !canon_selected.is_dir() {
        return Candidate {
            dir: selected.to_path_buf(),
            manifest: None,
            exe: None,
        };
    }
    let mut dirs = Vec::with_capacity(2);
    dirs.push((selected.to_path_buf(), canon_selected.clone()));
    if let Some(game_dir) = contained_subdir(selected, &canon_selected, "game") {
        dirs.push(game_dir);
    }
    let mut candidates: Vec<Candidate> = dirs
        .into_iter()
        .map(|(dir, canon_dir)| {
            let manifest = read_manifest(&dir, &canon_dir, &canon_selected);
            let exe = find_exe(&dir, &canon_dir, &canon_selected, manifest.as_ref());
            Candidate { dir, manifest, exe }
        })
        .collect();
    candidates.sort_by_key(|c| c.manifest.is_none());
    let at = candidates.iter().position(|c| c.exe.is_some());
    candidates.swap_remove(at.unwrap_or(0))
}

fn find_exe(
    dir: &Path,
    canon_dir: &Path,
    canon_selected: &Path,
    manifest: Option<&TitleManifest>,
) -> Option<PathBuf> {
    let named = manifest.and_then(|m| m.executable.as_deref());
    if let Some(name) = named
        && name.eq_ignore_ascii_case(KNOWN_EXE)
    {
        return contained_file(dir, canon_dir, canon_selected, name);
    }
    named
        .and_then(|name| contained_file(dir, canon_dir, canon_selected, name))
        .or_else(|| contained_file(dir, canon_dir, canon_selected, KNOWN_EXE))
}

fn is_single_filename(name: &str) -> bool {
    if name.contains(['/', '\\']) {
        return false;
    }
    let mut comps = Path::new(name).components();
    matches!(
        (comps.next(), comps.next()),
        (Some(Component::Normal(_)), None)
    )
}

fn contained_file(
    dir: &Path,
    canon_dir: &Path,
    canon_selected: &Path,
    name: &str,
) -> Option<PathBuf> {
    if !is_single_filename(name) {
        return None;
    }
    let path = resolve_entry(dir, name)?;
    let canonical = std::fs::canonicalize(&path).ok()?;
    let inside = canonical.starts_with(canon_dir) && canonical.starts_with(canon_selected);
    (inside && canonical.is_file()).then_some(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MANIFEST: &str = r#"<?xml version="1.0" encoding="utf-8"?>
<!-- generated -->
<Game configVersion="1">
  <Identity Name="Example.Title" Publisher="CN=Example" Version="1.0.0.0"/>
  <TitleId>1A2B3C4D</TitleId>
  <StoreId>9TESTSTORE00</StoreId>
  <ShellVisuals DefaultDisplayName="Example Title" PublisherDisplayName="Example"/>
  <PersistentLocalStorage>
    <SizeMB>256</SizeMB>
  </PersistentLocalStorage>
  <ExecutableList>
    <Executable Name="example_game.exe" TargetDeviceFamily="Scarlett" Id="Game"/>
    <Executable Name="second.exe" Id="Other"/>
  </ExecutableList>
</Game>
"#;

    struct Temp(PathBuf);

    impl Temp {
        fn new(name: &str) -> Temp {
            let dir =
                std::env::temp_dir().join(format!("vesuvite-test-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Temp(dir)
        }

        fn file(&self, rel: &str, text: &str) -> PathBuf {
            let path = self.0.join(rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, text).unwrap();
            path
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn manifest_with_exe(exe: &str) -> String {
        MANIFEST.replace("example_game.exe", exe)
    }

    #[test]
    fn manifest_reads_id_store_pls_name_exe() {
        let m = parse_manifest(MANIFEST);
        assert_eq!(m.title_id, 0x1A2B_3C4D);
        assert_eq!(m.title_id_text.as_deref(), Some("1A2B3C4D"));
        assert_eq!(m.store_id, "9TESTSTORE00");
        assert_eq!(m.pls_mb, 256);
        assert_eq!(m.display_name.as_deref(), Some("Example Title"));
        assert_eq!(m.executable.as_deref(), Some("example_game.exe"));
    }

    #[test]
    fn titleid_with_0x_prefix_is_zero_like_engine() {
        let m = parse_manifest("<Game><TitleId>0x1A2B3C4D</TitleId></Game>");
        assert_eq!(m.title_id, 0);
        assert_eq!(m.title_id_text.as_deref(), Some("0x1A2B3C4D"));
        let folder = TitleFolder {
            selected: PathBuf::new(),
            title_dir: PathBuf::new(),
            exe: None,
            manifest: Some(m),
            verdict: FolderVerdict::Valid,
        };
        assert_eq!(
            folder.data_title_dir(Path::new("data")),
            Path::new("data").join("00000000")
        );
    }

    #[test]
    fn ms_resource_display_name_is_ignored() {
        let xml = r#"<Game><ShellVisuals DefaultDisplayName="MS-Resource:AppName"/><DisplayName>Fallback Name</DisplayName></Game>"#;
        assert_eq!(
            parse_manifest(xml).display_name.as_deref(),
            Some("Fallback Name")
        );
        let none = r#"<Game><ShellVisuals DefaultDisplayName="ms-resource:AppName"/></Game>"#;
        assert_eq!(parse_manifest(none).display_name, None);
        assert_eq!(parse_manifest("<Game/>"), TitleManifest::default());
    }

    #[test]
    fn comments_cdata_entities_and_numeric_refs() {
        let xml = "<Game><!-- <TitleId>FFFF</TitleId> --><StoreId>a&amp;b&lt;c&gt;d&quot;e&apos;f</StoreId>\
                   <DisplayName><![CDATA[<raw> & text]]></DisplayName><Note>&#65;&#x42;&#x1F600;&amp;lt;&bogus;</Note></Game>";
        let els = xml_elements(xml);
        let text = |p: &str| els.iter().find(|e| e.path == p).unwrap().text.clone();
        assert_eq!(text("Game/StoreId"), "a&b<c>d\"e'f");
        assert_eq!(text("Game/DisplayName"), "");
        assert_eq!(text("Game/Note"), "AB\u{1F600}&lt;&bogus;");
        assert!(els.iter().all(|e| e.path != "Game/TitleId"));
    }

    #[test]
    fn cdata_is_skipped_like_hle_and_ends_the_text() {
        let m = parse_manifest("<Game><TitleId><![CDATA[CAFE1234]]></TitleId></Game>");
        assert_eq!(m.title_id, 0);
        assert_eq!(m.title_id_text, None);
        let els = xml_elements("<Game><TitleId>CA<![CDATA[FE]]>1234</TitleId></Game>");
        assert_eq!(els[1].text, "CA");
        let els = xml_elements("<Game><TitleId>CA<!-- c -->FE</TitleId></Game>");
        assert_eq!(els[1].text, "CA");
    }

    #[test]
    fn text_stops_at_first_child_and_paths_nest() {
        let els = xml_elements("<A> one <B>inner</B> two </A>");
        let paths: Vec<_> = els
            .iter()
            .map(|e| (e.path.as_str(), e.text.as_str()))
            .collect();
        assert_eq!(paths, [("A", "one"), ("A/B", "inner")]);
    }

    #[test]
    fn single_quoted_and_self_closing() {
        let els = xml_elements(
            "<Game><Executable Name='a b.exe' Id = \"x&amp;y\" flag/><TitleId>1</TitleId></Game>",
        );
        assert_eq!(els[1].path, "Game/Executable");
        assert_eq!(
            els[1].attrs,
            [
                ("Name".to_owned(), "a b.exe".to_owned()),
                ("Id".to_owned(), "x&y".to_owned()),
                ("flag".to_owned(), String::new()),
            ]
        );
        assert_eq!(els[2].path, "Game/TitleId");
        assert_eq!(els[2].text, "1");
    }

    #[test]
    fn malformed_xml_never_panics() {
        let full = format!("{MANIFEST}é<x a='1");
        for end in 0..=full.len() {
            if full.is_char_boundary(end) {
                let _ = xml_elements(&full[..end]);
                let _ = parse_manifest(&full[..end]);
            }
        }
        for junk in [
            "<",
            "<<>>",
            "</",
            "<a b=",
            "<a b=\"",
            "&",
            "<![CDATA[",
            "<!--",
            "<a/",
            "<>",
            "< a>x</ a>",
        ] {
            let _ = xml_elements(junk);
        }
        assert_eq!(parse_manifest(""), TitleManifest::default());
    }

    #[test]
    fn inspect_finds_manifest_in_game_subdir() {
        let t = Temp::new("subdir");
        t.file("game/MicrosoftGame.config", MANIFEST);
        let exe = t.file("game/example_game.exe", "");
        let folder = inspect_folder(&t.0);
        assert_eq!(folder.verdict, FolderVerdict::Valid);
        assert_eq!(folder.title_dir, t.0.join("game"));
        assert_eq!(folder.exe, Some(exe));
        assert_eq!(folder.title_id(), 0x1A2B_3C4D);
        assert!(folder.can_continue());
    }

    #[test]
    fn inspect_unsafe_exe_names_fall_back_to_known_exe_in_same_dir() {
        let t = Temp::new("rootfirst");
        t.file("MicrosoftGame.config", &manifest_with_exe("../outside.exe"));
        t.file("outside.exe", "");
        let known = t.file("game_scarlett_master.exe", "");
        let folder = inspect_folder(&t.0);
        assert_eq!(folder.title_dir, t.0);
        assert_eq!(folder.exe, Some(known));
        assert_eq!(folder.verdict, FolderVerdict::Valid);
    }

    #[test]
    fn inspect_root_manifest_never_pairs_with_game_subdir_exe() {
        let t = Temp::new("mixroots");
        t.file("MicrosoftGame.config", MANIFEST);
        let exe = t.file("game/game_scarlett_master.exe", "");
        let folder = inspect_folder(&t.0);
        assert_eq!(folder.title_dir, t.0.join("game"));
        assert_eq!(folder.exe, Some(exe));
        assert!(folder.manifest.is_none());
        assert_eq!(folder.verdict, FolderVerdict::NoManifest);
        assert_eq!(folder.title_id(), 0);
    }

    #[test]
    fn inspect_game_manifest_pairs_with_its_own_exe_over_root_manifest() {
        let t = Temp::new("ownexe");
        t.file(
            "MicrosoftGame.config",
            &manifest_with_exe("root_missing.exe"),
        );
        t.file("game/MicrosoftGame.config", MANIFEST);
        let exe = t.file("game/example_game.exe", "");
        let folder = inspect_folder(&t.0);
        assert_eq!(folder.title_dir, t.0.join("game"));
        assert_eq!(folder.exe, Some(exe));
        assert_eq!(folder.title_id(), 0x1A2B_3C4D);
    }

    #[test]
    fn inspect_cdata_title_id_matches_hle_skip() {
        let t = Temp::new("cdatatitle");
        t.file(
            "MicrosoftGame.config",
            "<Game><TitleId><![CDATA[CAFE1234]]></TitleId></Game>",
        );
        t.file("game_scarlett_master.exe", "");
        assert_eq!(inspect_folder(&t.0).title_id(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn inspect_symlinked_exe_escaping_the_package_is_rejected() {
        use std::os::unix::fs::symlink;
        let outside = Temp::new("symlink-outside");
        let target = outside.file("real.exe", "");
        let t = Temp::new("symlink-pkg");
        t.file("MicrosoftGame.config", &manifest_with_exe("link.exe"));
        symlink(&target, t.0.join("link.exe")).unwrap();
        let folder = inspect_folder(&t.0);
        assert_eq!(folder.exe, None);
        assert_eq!(folder.verdict, FolderVerdict::MissingExecutable);
        assert!(!folder.can_continue());
        symlink(&target, t.0.join(KNOWN_EXE)).unwrap();
        assert_eq!(inspect_folder(&t.0).exe, None);
        std::fs::remove_file(t.0.join(KNOWN_EXE)).unwrap();
        let known = t.file(KNOWN_EXE, "");
        assert_eq!(inspect_folder(&t.0).exe, Some(known));
    }

    #[cfg(unix)]
    #[test]
    fn inspect_known_exe_case_variant_escape_does_not_fall_through() {
        use std::os::unix::fs::symlink;
        let variant = KNOWN_EXE.to_ascii_uppercase();
        assert_ne!(variant, KNOWN_EXE);
        let outside = Temp::new("known-variant-outside");
        let target = outside.file("real.exe", "");
        let t = Temp::new("known-variant-pkg");
        t.file("MicrosoftGame.config", &manifest_with_exe(&variant));
        symlink(&target, t.0.join(&variant)).unwrap();
        t.file(KNOWN_EXE, "");
        let folder = inspect_folder(&t.0);
        assert_eq!(folder.exe, None);
        assert_eq!(folder.verdict, FolderVerdict::MissingExecutable);
    }

    #[cfg(unix)]
    #[test]
    fn inspect_symlinked_exe_inside_the_package_is_accepted() {
        use std::os::unix::fs::symlink;
        let t = Temp::new("symlink-inside");
        t.file("MicrosoftGame.config", &manifest_with_exe("alias.exe"));
        let real = t.file("bin/real.exe", "");
        symlink(&real, t.0.join("alias.exe")).unwrap();
        assert_eq!(inspect_folder(&t.0).exe, Some(t.0.join("alias.exe")));
    }

    #[cfg(unix)]
    #[test]
    fn inspect_symlinked_game_dir_escaping_selected_is_rejected() {
        use std::os::unix::fs::symlink;
        let outside = Temp::new("game-dir-escape-outside");
        outside.file("MicrosoftGame.config", MANIFEST);
        outside.file("example_game.exe", "");
        let t = Temp::new("game-dir-escape-pkg");
        symlink(&outside.0, t.0.join("game")).unwrap();
        let folder = inspect_folder(&t.0);
        assert_eq!(folder.title_dir, t.0);
        assert_eq!(folder.exe, None);
        assert!(folder.manifest.is_none());
        assert_eq!(folder.verdict, FolderVerdict::MissingExecutable);
        assert!(!folder.can_continue());
    }

    #[cfg(unix)]
    #[test]
    fn inspect_symlinked_manifest_escaping_selected_is_rejected() {
        use std::os::unix::fs::symlink;
        let outside = Temp::new("manifest-escape-outside");
        let ext_manifest = outside.file("MicrosoftGame.config", MANIFEST);
        let t = Temp::new("manifest-escape-pkg");
        symlink(&ext_manifest, t.0.join("MicrosoftGame.config")).unwrap();
        let known = t.file(KNOWN_EXE, "");
        let folder = inspect_folder(&t.0);
        assert_eq!(folder.manifest, None);
        assert_eq!(folder.exe, Some(known));
        assert_eq!(folder.verdict, FolderVerdict::NoManifest);
        assert_eq!(folder.title_id(), 0);

        let sub = Temp::new("manifest-escape-subdir");
        let outer_manifest = sub.file("outer.config", MANIFEST);
        let sub_known = sub.file(&format!("game/{KNOWN_EXE}"), "");
        symlink(&outer_manifest, sub.0.join("game/MicrosoftGame.config")).unwrap();
        let sub_folder = inspect_folder(&sub.0);
        assert_eq!(sub_folder.title_dir, sub.0.join("game"));
        assert_eq!(sub_folder.manifest, None);
        assert_eq!(sub_folder.exe, Some(sub_known));
        assert_eq!(sub_folder.verdict, FolderVerdict::NoManifest);
    }

    #[cfg(not(windows))]
    fn manifest_with_id(id: &str) -> String {
        MANIFEST.replace("1A2B3C4D", id)
    }

    #[cfg(not(windows))]
    #[test]
    fn inspect_manifest_name_is_case_insensitive() {
        for (name, tag) in [
            ("MicrosoftGame.Config", "upper-c"),
            ("microsoftgame.config", "lower"),
        ] {
            let t = Temp::new(&format!("manifest-case-{tag}"));
            t.file(name, MANIFEST);
            let exe = t.file("example_game.exe", "");
            let folder = inspect_folder(&t.0);
            assert_eq!(folder.verdict, FolderVerdict::Valid, "{name}");
            assert_eq!(folder.title_id(), 0x1A2B_3C4D, "{name}");
            assert_eq!(
                folder.manifest.and_then(|m| m.display_name).as_deref(),
                Some("Example Title")
            );
            assert_eq!(folder.exe, Some(exe));
        }
    }

    #[cfg(not(windows))]
    #[test]
    fn inspect_mixed_case_manifest_executable_resolves_real_name() {
        let t = Temp::new("exe-case");
        t.file(
            "MicrosoftGame.config",
            &manifest_with_exe("Example_Game.EXE"),
        );
        let exe = t.file("example_game.exe", "");
        let folder = inspect_folder(&t.0);
        assert_eq!(folder.exe, Some(exe));
        assert_eq!(folder.verdict, FolderVerdict::Valid);
    }

    #[cfg(not(windows))]
    #[test]
    fn inspect_mixed_case_known_exe_resolves() {
        let t = Temp::new("known-exe-case");
        t.file("MicrosoftGame.config", MANIFEST);
        let known = t.file("Game_Scarlett_Master.EXE", "");
        let folder = inspect_folder(&t.0);
        assert_eq!(folder.exe, Some(known));
        assert_eq!(folder.verdict, FolderVerdict::Valid);
    }

    #[cfg(not(windows))]
    #[test]
    fn inspect_mixed_case_game_subdir_resolves() {
        let t = Temp::new("subdir-case");
        t.file("Game/microsoftgame.CONFIG", MANIFEST);
        let exe = t.file("Game/example_game.exe", "");
        let folder = inspect_folder(&t.0);
        assert_eq!(folder.verdict, FolderVerdict::Valid);
        assert_eq!(folder.title_dir, t.0.join("Game"));
        assert_eq!(folder.exe, Some(exe));
        assert_eq!(folder.title_id(), 0x1A2B_3C4D);
    }

    #[cfg(not(windows))]
    #[test]
    fn inspect_case_variants_exact_wins_else_byte_smallest() {
        let t = Temp::new("variants");
        t.file("microsoftgame.config", &manifest_with_id("00000002"));
        t.file("MicrosoftGAME.config", &manifest_with_id("00000003"));
        t.file("MICROSOFTGAME.CONFIG", &manifest_with_id("00000001"));
        t.file("example_game.exe", "");
        assert_eq!(inspect_folder(&t.0).title_id(), 1);
        t.file(MANIFEST_FILE, &manifest_with_id("00000004"));
        assert_eq!(inspect_folder(&t.0).title_id(), 4);
    }

    #[cfg(unix)]
    #[test]
    fn inspect_mixed_case_manifest_symlink_escaping_is_rejected() {
        use std::os::unix::fs::symlink;
        let outside = Temp::new("case-manifest-outside");
        let ext_manifest = outside.file("MicrosoftGame.config", MANIFEST);
        let t = Temp::new("case-manifest-pkg");
        symlink(&ext_manifest, t.0.join("microsoftgame.config")).unwrap();
        let known = t.file(KNOWN_EXE, "");
        let folder = inspect_folder(&t.0);
        assert_eq!(folder.manifest, None);
        assert_eq!(folder.exe, Some(known));
        assert_eq!(folder.verdict, FolderVerdict::NoManifest);
    }

    #[cfg(unix)]
    #[test]
    fn inspect_mixed_case_exe_symlink_escaping_is_rejected() {
        use std::os::unix::fs::symlink;
        let outside = Temp::new("case-exe-outside");
        let target = outside.file("real.exe", "");
        let t = Temp::new("case-exe-pkg");
        t.file(
            "MicrosoftGame.config",
            &manifest_with_exe("Example_Game.EXE"),
        );
        symlink(&target, t.0.join("example_game.exe")).unwrap();
        let folder = inspect_folder(&t.0);
        assert_eq!(folder.exe, None);
        assert_eq!(folder.verdict, FolderVerdict::MissingExecutable);
    }

    #[cfg(unix)]
    #[test]
    fn inspect_exact_name_escaping_symlink_blocks_case_variant_fallthrough() {
        use std::os::unix::fs::symlink;
        let outside = Temp::new("exact-escape-outside");
        let ext_manifest = outside.file("outer.config", MANIFEST);
        let t = Temp::new("exact-escape-pkg");
        symlink(&ext_manifest, t.0.join(MANIFEST_FILE)).unwrap();
        t.file("microsoftgame.config", MANIFEST);
        let known = t.file(KNOWN_EXE, "");
        let folder = inspect_folder(&t.0);
        assert_eq!(folder.manifest, None);
        assert_eq!(folder.exe, Some(known));
        assert_eq!(folder.verdict, FolderVerdict::NoManifest);
    }

    #[test]
    fn inspect_parent_traversal_executable_stays_rejected() {
        let t = Temp::new("traversal");
        let pkg = t.0.join("pkg");
        t.file("pkg/MicrosoftGame.config", &manifest_with_exe("../x.exe"));
        t.file("x.exe", "");
        let folder = inspect_folder(&pkg);
        assert_eq!(folder.exe, None);
        assert_eq!(folder.verdict, FolderVerdict::MissingExecutable);
        assert_eq!(contained_file(&pkg, &pkg, &pkg, "../x.exe"), None);
    }

    #[test]
    fn inspect_path_typed_to_exe_normalizes_to_parent() {
        let t = Temp::new("typed-exe");
        t.file("MicrosoftGame.config", MANIFEST);
        let exe = t.file("example_game.exe", "");
        let folder = inspect_folder(&exe);
        assert_eq!(folder.selected, t.0);
        assert_eq!(folder.title_dir, t.0);
        assert_eq!(folder.exe, Some(exe));
        assert_eq!(folder.verdict, FolderVerdict::Valid);
    }

    #[test]
    fn inspect_subdir_manifest_executable_is_rejected() {
        let t = Temp::new("subdir-exe-slash");
        t.file("MicrosoftGame.config", &manifest_with_exe("bin/game.exe"));
        t.file("bin/game.exe", "");
        let folder = inspect_folder(&t.0);
        assert_eq!(folder.exe, None);
        assert_eq!(folder.verdict, FolderVerdict::MissingExecutable);
        assert!(!folder.can_continue());

        let known = t.file(KNOWN_EXE, "");
        let with_fallback = inspect_folder(&t.0);
        assert_eq!(with_fallback.exe, Some(known));
        assert_eq!(with_fallback.verdict, FolderVerdict::Valid);

        let tb = Temp::new("subdir-exe-backslash");
        tb.file("MicrosoftGame.config", &manifest_with_exe(r"sub\game.exe"));
        tb.file("sub/game.exe", "");
        tb.file(r"sub\game.exe", "");
        let bfolder = inspect_folder(&tb.0);
        assert_eq!(bfolder.exe, None);
        assert_eq!(bfolder.verdict, FolderVerdict::MissingExecutable);

        let bknown = tb.file(KNOWN_EXE, "");
        assert_eq!(inspect_folder(&tb.0).exe, Some(bknown));
    }

    #[test]
    fn inspect_no_manifest_finds_known_exe() {
        let t = Temp::new("noman");
        let exe = t.file("game/game_scarlett_master.exe", "");
        let folder = inspect_folder(&t.0);
        assert_eq!(folder.verdict, FolderVerdict::NoManifest);
        assert_eq!(folder.exe, Some(exe));
        assert_eq!(folder.title_dir, t.0.join("game"));
        assert!(folder.manifest.is_none());
        assert!(folder.can_continue());
        t.file("game_scarlett_master.exe", "");
        assert_eq!(inspect_folder(&t.0).title_dir, t.0);
    }

    #[test]
    fn inspect_missing_executable() {
        let t = Temp::new("noexe");
        t.file("MicrosoftGame.config", MANIFEST);
        let folder = inspect_folder(&t.0);
        assert_eq!(folder.verdict, FolderVerdict::MissingExecutable);
        assert_eq!(folder.exe, None);
        assert_eq!(folder.title_dir, t.0);
        assert!(folder.manifest.is_some());
        assert!(!folder.can_continue());
    }

    #[test]
    fn inspect_unreadable_folder() {
        let t = Temp::new("unreadable");
        let folder = inspect_folder(&t.0.join("missing"));
        assert!(matches!(folder.verdict, FolderVerdict::Unreadable(_)));
        assert_eq!(folder.exe, None);
    }

    #[test]
    fn inspect_inside_repo_is_blocked() {
        let t = Temp::new("insiderepo");
        t.file("x/.vesuvite-root", "");
        t.file("x/sub/MicrosoftGame.config", MANIFEST);
        t.file("x/sub/example_game.exe", "");
        let folder = inspect_folder(&t.0.join("x/sub"));
        let root = std::fs::canonicalize(t.0.join("x")).unwrap();
        assert!(
            matches!(&folder.verdict, FolderVerdict::InsideRepo { root: r } if *r == root),
            "{:?}",
            folder.verdict
        );
        assert!(folder.exe.is_some());
        assert!(!folder.can_continue());
    }

    #[test]
    fn data_title_dir_is_upper_hex_8() {
        let folder = |id: u32| TitleFolder {
            selected: PathBuf::new(),
            title_dir: PathBuf::new(),
            exe: None,
            manifest: Some(TitleManifest {
                title_id: id,
                ..TitleManifest::default()
            }),
            verdict: FolderVerdict::Valid,
        };
        let data = Path::new("data");
        assert_eq!(
            folder(0x1A2B_3C4D).data_title_dir(data),
            data.join("1A2B3C4D")
        );
        assert_eq!(folder(0).data_title_dir(data), data.join("00000000"));
        assert_eq!(
            folder(0xAB).settings_ini(data),
            data.join("000000AB").join("settings.ini")
        );
    }
}
