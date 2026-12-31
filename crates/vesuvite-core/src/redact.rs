//! Takes the player's name, home folder and computer name out of texts that leave the computer: the launcher's report and `vesuvite zip-logs`.

use std::cmp::Reverse;
use std::collections::HashSet;
use std::ffi::OsString;

mod folders;
mod names;
mod who;
use folders::Folders;
use names::Names;

/// Of a variable's name its value.
pub type Env<'a> = &'a dyn Fn(&str) -> Option<OsString>;

/// What everybody says who promises anything of an archive.
pub const PROMISE: &str = "The archive replaces the names and paths it recognizes, not all of them: look through it before you send it.";

const HOST_TOKEN: &str = "<host>";
const USER_TOKEN: &str = "<user>";
const MAX_SEPARATOR_RUN: usize = 4;
const MAX_USER_SEGMENT_LEN: usize = 64;
const MAX_USER_WORDS: usize = 3;

/// The words that stand where something was taken out.
pub const TOKENS: [&str; 12] = [USER_TOKEN, HOST_TOKEN, "<home>", "<cache>", "<config>", "<data>", "<state>", "<run>", "<game>", "<prefix>", "<log file>", "<config file>"];

/// A line something was taken out of.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RedactionHit {
    pub entry: String,
    pub line_no: usize,
    pub raw: String,
    pub redacted: String,
    pub spans: Vec<(usize, usize)>,
}

#[derive(Debug, Clone, Copy)]
struct Span {
    start: usize,
    end: usize,
    token: &'static str,
}

#[derive(Debug, Clone, Default)]
pub struct Redactor {
    users: Vec<String>,
    folders: Folders,
    names: Names,
    knows_computer: bool,
}

fn ends_segment(b: u8) -> bool {
    b <= b' '
        || b == 0x7F
        || matches!(
            b,
            b'/' | b'\\'
                | b'"'
                | b'\''
                | b'`'
                | b'<'
                | b'>'
                | b'|'
                | b','
                | b';'
                | b':'
                | b')'
                | b']'
                | b'}'
                | b'*'
                | b'?'
        )
}

fn is_name_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b >= 0x80
}

fn stops_spaced_segment(b: u8) -> bool {
    b < b' '
        || b == 0x7F
        || matches!(
            b,
            b'"' | b'\''
                | b'`'
                | b'<'
                | b'>'
                | b'|'
                | b','
                | b';'
                | b':'
                | b'('
                | b')'
                | b'['
                | b']'
                | b'{'
                | b'}'
                | b'*'
                | b'?'
                | b'='
        )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Quote {
    Double,
    Single,
    EscapedDouble,
}

fn quote_before(bytes: &[u8], pos: usize) -> Option<Quote> {
    let q = pos.checked_sub(1)?;
    match bytes[q] {
        b'\'' => Some(Quote::Single),
        b'"' => {
            let slashes = bytes[..q].iter().rev().take_while(|&&b| b == b'\\').count();
            if slashes % 2 == 1 {
                Some(Quote::EscapedDouble)
            } else {
                Some(Quote::Double)
            }
        }
        _ => None,
    }
}

fn is_path_prefix_byte(b: u8) -> bool {
    b > b' '
        && b != 0x7F
        && !matches!(
            b,
            b'"' | b'\''
                | b'`'
                | b'<'
                | b'>'
                | b'|'
                | b','
                | b';'
                | b'('
                | b')'
                | b'['
                | b']'
                | b'{'
                | b'}'
                | b'*'
                | b'='
        )
}

fn is_path_root_prefix(prefix: &[u8]) -> bool {
    prefix.starts_with(b"/")
        || prefix.starts_with(b"\\")
        || (prefix.len() >= 3
            && prefix[0].is_ascii_alphabetic()
            && prefix[1] == b':'
            && matches!(prefix[2], b'/' | b'\\'))
}

fn opening_quote(bytes: &[u8], at: usize) -> Option<Quote> {
    if let Some(q) = quote_before(bytes, at) {
        return Some(q);
    }
    // No path is longer, and a line of many paths without a space would be walked back for each of them.
    let least = at.saturating_sub(4096);
    let mut pos = at;
    while pos > least && is_path_prefix_byte(bytes[pos - 1]) {
        pos -= 1;
    }
    if pos < at && is_path_root_prefix(&bytes[pos..at]) {
        return quote_before(bytes, pos);
    }
    None
}

fn spaced_segment_end(bytes: &[u8], start: usize, quote: Option<Quote>) -> Option<usize> {
    let limit = bytes
        .len()
        .min(start.saturating_add(MAX_USER_SEGMENT_LEN + 1));
    let mut i = start;
    while i < limit {
        let b = bytes[i];
        let at_terminator = match b {
            b'/' | b'\\' => true,
            b'"' => quote == Some(Quote::Double),
            b'\'' => quote == Some(Quote::Single),
            _ => false,
        };
        if at_terminator {
            let candidate = &bytes[start..i];
            if candidate.is_empty()
                || candidate.len() > MAX_USER_SEGMENT_LEN
                || candidate.first() == Some(&b' ')
                || candidate.last() == Some(&b' ')
            {
                return None;
            }
            let words = candidate
                .split(|&c| c == b' ')
                .filter(|w| !w.is_empty())
                .count();
            return (1..=MAX_USER_WORDS).contains(&words).then_some(i);
        }
        if stops_spaced_segment(b) {
            return None;
        }
        i += 1;
    }
    None
}

fn separator_end(bytes: &[u8], at: usize) -> Option<usize> {
    match bytes.get(at)? {
        b'/' => Some(at + 1),
        b'\\' => {
            let run = bytes[at..]
                .iter()
                .take(MAX_SEPARATOR_RUN)
                .take_while(|b| **b == b'\\')
                .count();
            Some(at + run)
        }
        _ => None,
    }
}

fn word_end(bytes: &[u8], at: usize, word: &str, ignore_case: bool) -> Option<usize> {
    let end = at.checked_add(word.len())?;
    let found = bytes.get(at..end)?;
    let same = if ignore_case {
        found.eq_ignore_ascii_case(word.as_bytes())
    } else {
        found == word.as_bytes()
    };
    same.then_some(end)
}

/// Behind the slash at `at`, or behind several.
fn slashes_end(bytes: &[u8], at: usize) -> Option<usize> {
    let run = bytes.get(at..)?.iter().take_while(|b| **b == b'/').count();
    (run > 0).then_some(at + run)
}

/// Whether the slash at `at` is a path's first byte: nothing of a path is ahead of it, or the colon of a list of paths, but no drive.
fn begins_a_path(bytes: &[u8], at: usize) -> bool {
    match bytes[..at] {
        [] | [b':'] => true,
        [ref ahead @ .., letter, b':'] => !letter.is_ascii_alphabetic() || ahead.last().is_some_and(|b| is_path_prefix_byte(*b)),
        [.., last] => !is_path_prefix_byte(last),
    }
}

fn segment_start(bytes: &[u8], at: usize) -> Option<usize> {
    let first = *bytes.get(at)?;
    if first.is_ascii_alphabetic() && bytes.get(at + 1) == Some(&b':') {
        let sep = separator_end(bytes, at + 2)?;
        return ["users", "home"].iter().find_map(|word| {
            let end = word_end(bytes, sep, word, true)?;
            separator_end(bytes, end)
        });
    }
    if first == b'd' || first == b'D' {
        let end = word_end(bytes, at, "drive_c", true)?;
        let users = separator_end(bytes, end)?;
        let users_end = word_end(bytes, users, "users", true)?;
        return separator_end(bytes, users_end);
    }
    if first == b'/' {
        // At the root only: `media` is a folder's name elsewhere too.
        if begins_a_path(bytes, at) {
            let own = ["run/user", "run/media", "media"].iter().find_map(|word| {
                let end = word_end(bytes, at + 1, word, false)?;
                slashes_end(bytes, end)
            });
            if own.is_some() {
                return own;
            }
        }
        return ["home", "Users"].iter().find_map(|word| {
            let end = word_end(bytes, at + 1, word, false)?;
            slashes_end(bytes, end)
        });
    }
    None
}

fn apply_spans(text: &str, spans: &[Span]) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    for span in spans {
        out.push_str(&text[last..span.start]);
        out.push_str(span.token);
        last = span.end;
    }
    out.push_str(&text[last..]);
    out
}

fn push_user(users: &mut Vec<String>, name: String) {
    if !name.is_empty()
        && !name.contains('<')
        && !users.iter().any(|u| u.eq_ignore_ascii_case(&name))
    {
        users.push(name);
    }
}

fn home_profile_user(path: &str) -> Option<&str> {
    let bytes = path.as_bytes();
    for at in 0..bytes.len() {
        if let Some(start) = segment_start(bytes, at) {
            let tail = path.get(start..)?.trim_end_matches(['/', '\\']);
            if !tail.is_empty() && !tail.contains(['/', '\\']) {
                return Some(tail);
            }
        }
    }
    None
}

/// The folders in an archive whose names are ours.
pub fn is_fixed_root_dir(segment: &str) -> bool {
    matches!(segment, "logs" | "data" | "data-beside-vesuvite" | "data-linux" | "veprof")
}

fn is_fixed_file_name(segment: &str) -> bool {
    matches!(
        segment.to_ascii_lowercase().as_str(),
        "options.ini"
            | "controls.ini"
            | "settings.ini"
            | "menu_style.ini"
            | "crashes.log"
            | "faults.log"
            | "play.log"
            | "summary.json"
            | "recording.veprof"
    )
}

impl Redactor {
    /// Of what `env` says alone.
    pub fn from_env(env: Env<'_>) -> Redactor {
        Self::learn(env, None, None)
    }

    /// Of the environment this process has, and of what the system says of its account and its computer.
    pub fn of_this_process() -> Redactor {
        Self::learn(&|key| std::env::var_os(key), who::account(), who::computer())
    }

    fn learn(env: Env<'_>, account: Option<String>, computer: Option<String>) -> Redactor {
        let read = |key: &str| {
            env(key)
                .map(|v| v.to_string_lossy().trim().to_owned())
                .filter(|v| !v.is_empty())
        };
        let mut users: Vec<String> = Vec::new();
        for name in ["USERNAME", "USER", "LOGNAME"].into_iter().filter_map(read).chain(account) {
            push_user(&mut users, name);
        }
        for home in ["HOME", "USERPROFILE"].into_iter().filter_map(read) {
            let home = home.trim_end_matches(['/', '\\']);
            if let Some(user) = home_profile_user(home) {
                push_user(&mut users, user.to_owned());
            }
            let last = home.rsplit(['/', '\\']).next().unwrap_or_default();
            if !["root", "home", "users", "user", "tmp", "nobody", "nonexistent"].contains(&last.to_ascii_lowercase().as_str()) && !last.ends_with(':') {
                push_user(&mut users, last.to_owned());
            }
        }
        users.sort_by_key(|u| Reverse(u.len()));
        let mut redactor = Redactor { names: Names::default(), users, folders: Folders::default(), knows_computer: false };
        for user in &redactor.users {
            redactor.names.add(user, USER_TOKEN);
        }
        for host in ["HOSTNAME", "HOST", "COMPUTERNAME"].into_iter().filter_map(read).chain(computer) {
            redactor.names.add_host(&host);
            redactor.knows_computer = true;
        }
        for (path, token) in folders::of(env) {
            redactor.folders.add(&path, token);
        }
        redactor
    }

    /// What is not known, so that it stays wherever it stands.
    pub fn unknown(&self) -> Vec<&'static str> {
        [(self.users.is_empty(), "your user name"), (!self.knows_computer, "your computer's name")].into_iter().filter(|(unknown, _)| *unknown).map(|(_, what)| what).collect()
    }

    /// Whether a name is so short or so common a word that it is replaced only where it is surely a name: in home folders and beside words like `user=`.
    pub fn leaves_common_words(&self) -> bool {
        self.names.any_common()
    }

    pub fn redact(&self, text: &str) -> (String, usize) {
        let spans = self.spans(text.as_bytes());
        (apply_spans(text, &spans), spans.len())
    }

    pub fn redact_entry_name(&self, name: &str) -> (String, usize) {
        let mut spans = self.path_spans(name.as_bytes());
        let mut count = spans.len();
        for span in &mut spans {
            let starts_sep = matches!(name.as_bytes()[span.start], b'/' | b'\\');
            span.token = match span.token {
                USER_TOKEN => "user",
                _ if span.start > 0 && starts_sep => "/home",
                _ => "home",
            };
        }
        let cleaned = apply_spans(name, &spans);
        let segments: Vec<&str> = cleaned.split('/').collect();
        let last_idx = segments.len() - 1;
        let mut rebuilt = Vec::with_capacity(segments.len());
        for (idx, seg) in segments.into_iter().enumerate() {
            if (idx == 0 && is_fixed_root_dir(seg)) || (idx == last_idx && is_fixed_file_name(seg))
            {
                rebuilt.push(seg.to_owned());
                continue;
            }
            let (stem, ext) = if idx == last_idx {
                match seg.rfind('.') {
                    Some(dot)
                        if dot > 0
                            && (1..=8).contains(&(seg.len() - dot - 1))
                            && seg[dot + 1..].bytes().all(|b| b.is_ascii_alphanumeric()) =>
                    {
                        seg.split_at(dot)
                    }
                    _ => (seg, ""),
                }
            } else {
                (seg, "")
            };
            let found = self.names.in_file_name(stem);
            count += found.len();
            rebuilt.push(apply_spans(stem, &found) + ext);
        }
        (rebuilt.join("/"), count)
    }

    pub fn hits(&self, entry: &str, text: &str, max: usize) -> Vec<RedactionHit> {
        let mut out = Vec::new();
        for (index, line) in text.split('\n').enumerate() {
            if out.len() >= max {
                break;
            }
            let line = line.strip_suffix('\r').unwrap_or(line);
            let spans = self.spans(line.as_bytes());
            if spans.is_empty() {
                continue;
            }
            out.push(RedactionHit {
                entry: entry.to_owned(),
                line_no: index + 1,
                raw: line.to_owned(),
                redacted: apply_spans(line, &spans),
                spans: spans.iter().map(|s| (s.start, s.end)).collect(),
            });
        }
        out
    }

    /// Home folders in a file of bytes. No bare names: in bytes that are no text a short one turns up by chance.
    pub fn scan_bytes(&self, bytes: &[u8]) -> usize {
        self.path_spans(bytes).len()
            + self.scan_utf16(bytes, u16::from_le_bytes)
            + self.scan_utf16(bytes, u16::from_be_bytes)
    }

    fn scan_utf16(&self, bytes: &[u8], word: fn([u8; 2]) -> u16) -> usize {
        const CHUNK_WORDS: usize = 32 * 1024;
        let overlap_words = self
            .folders
            .longest()
            .max(128)
            .saturating_add(128);
        let mut total = 0;
        let mut buf = String::new();
        for offset in 0..2 {
            let Some(slice) = bytes.get(offset..) else {
                continue;
            };
            let word_count = slice.len() / 2;
            if word_count == 0 {
                continue;
            }
            let mut cursor = 0;
            while cursor < word_count {
                let start = cursor.saturating_sub(overlap_words);
                let end = (cursor + CHUNK_WORDS).min(word_count);
                buf.clear();
                let mut cut_bytes = 0;
                if start < cursor {
                    let prefix = slice[start * 2..cursor * 2]
                        .chunks_exact(2)
                        .map(|c| word([c[0], c[1]]));
                    for ch in char::decode_utf16(prefix) {
                        buf.push(ch.unwrap_or('\u{FFFD}'));
                    }
                    cut_bytes = buf.len();
                }
                let main = slice[cursor * 2..end * 2]
                    .chunks_exact(2)
                    .map(|c| word([c[0], c[1]]));
                for ch in char::decode_utf16(main) {
                    buf.push(ch.unwrap_or('\u{FFFD}'));
                }
                total += self
                    .path_spans(buf.as_bytes())
                    .into_iter()
                    .filter(|s| s.end > cut_bytes)
                    .count();
                cursor = end;
            }
        }
        total
    }

    fn segment_end(&self, bytes: &[u8], start: usize, quote: Option<Quote>) -> usize {
        let plain = bytes[start..]
            .iter()
            .position(|b| ends_segment(*b))
            .map_or(bytes.len(), |p| start + p);
        let spaced = spaced_segment_end(bytes, start, quote).unwrap_or(plain);
        let known = self
            .users
            .iter()
            .filter_map(|user| {
                let end = start.checked_add(user.len())?;
                let name = bytes.get(start..end)?;
                let closed = bytes.get(end).is_none_or(|b| ends_segment(*b));
                (closed && name.eq_ignore_ascii_case(user.as_bytes())).then_some(end)
            })
            .max()
            .unwrap_or(plain);
        plain.max(spaced).max(known)
    }

    fn spans(&self, bytes: &[u8]) -> Vec<Span> {
        self.walk(bytes, true)
    }

    fn path_spans(&self, bytes: &[u8]) -> Vec<Span> {
        self.walk(bytes, false)
    }

    fn walk(&self, bytes: &[u8], names: bool) -> Vec<Span> {
        let mut spans = Vec::new();
        let mut at = 0;
        while at < bytes.len() {
            if let Some((end, token)) = self.folders.at(bytes, at) {
                spans.push(Span { start: at, end, token });
                at = end;
                continue;
            }
            if let Some(start) = segment_start(bytes, at) {
                let end = self.segment_end(bytes, start, opening_quote(bytes, at));
                if end > start {
                    spans.push(Span {
                        start,
                        end,
                        token: USER_TOKEN,
                    });
                }
                at = end.max(start);
                continue;
            }
            if names && let Some(span) = self.names.at(bytes, at) {
                at = span.end;
                spans.push(span);
                continue;
            }
            at += 1;
        }
        spans
    }
}

/// `name`, or with a number behind it if `names` has it already.
pub fn unique_entry_name(names: &mut HashSet<String>, name: String) -> String {
    if names.insert(name.clone()) {
        return name;
    }
    let file_start = name.rfind('/').map_or(0, |i| i + 1);
    let (stem, ext) = match name[file_start..].rfind('.') {
        Some(dot) if dot > 0 => name.split_at(file_start + dot),
        _ => (name.as_str(), ""),
    };
    let mut n = 2u64;
    loop {
        let candidate = format!("{stem}-{n}{ext}");
        if names.insert(candidate.clone()) {
            return candidate;
        }
        n += 1;
    }
}

#[cfg(test)]
mod tests;
