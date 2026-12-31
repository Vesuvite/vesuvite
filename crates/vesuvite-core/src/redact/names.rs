//! Names as words of a text, outside the folders that hold them.

use std::cmp::Reverse;

use super::{HOST_TOKEN, Span};

/// Words our logs and settings use, and accounts and computers that many share: a name of these says nothing about anybody, and taking it out everywhere would tear the text to pieces.
const COMMON: &str = "\
    account admin administrator all alpha and any app apps archlinux area art asset audio auto back bar base bazzite beta bin bind bit block blue boot box buffer bug build cache cachyos camera card cat city \
    class clear client code color common computer config console copy core count crash cursor dark data date day debian debug deck default desktop dev developer device dir disk display dock done door draw drive driver \
    end engine entry error event exit fail false fast fedora file fire first fix flag flight float font for foundation frame free from full game gamer games gaming get glass gold gpu gray green grid group guest half head heap \
    heat height help hit home host hour image index info init input intel item job key kind lamp laptop vesuvite last late launcher layer left len level life light limit line linux list live load local localhost lock log login logs long loop low \
    main map mark mask master max may memory menu mesh min mint mode model moon move name native net new next night nixos node none normal not note nvidia off old one only open operator option order out owner pack page panel part pass patch \
    path pause pc performance pipeline pixel plan play player point pool port power press process profile program public queue quick radeon rain ram range rate raw ray read ready real red render replay report reset right river road room root rtx \
    run safe sand save scene screen set setting settings shader shadow shared ship shot show side size sky slot small smoke snow sound space speed stage star start state steam steamdeck steamos steamuser step stone stop store storm stream street string sun \
    surface switch system table tag target task temp test tester text texture the thread tile time title token tool top total tower trace track train tree true type ubuntu unit unknown update upload use user username users value version vertex vesuvite video view vram vulkan \
    wait wall wave weather west white width will win wind window windows wine wood work worker workstation world write xbox yes zero zone";

/// A name shorter than this is an ordinary word's length and turns up by chance.
const SHORT: usize = 3;
const KEYS: [&str; 9] = ["user", "username", "user_name", "logname", "login", "owner", "account", "host", "hostname"];

#[derive(Debug, Clone)]
struct Name {
    text: String,
    token: &'static str,
    /// Replaced only where it is surely a name.
    common: bool,
}

#[derive(Debug, Clone, Default)]
pub(super) struct Names(Vec<Name>);

impl Names {
    pub(super) fn add(&mut self, name: &str, token: &'static str) {
        let lower = name.to_lowercase();
        let common = name.chars().count() < SHORT || !name.chars().any(char::is_alphabetic) || COMMON.split_whitespace().any(|word| word == lower);
        // Bytes are compared with the case of ASCII ignored; other letters have a form for each case.
        for text in [name.to_owned(), lower, name.to_uppercase()] {
            if !text.is_empty() && !text.contains('<') && !self.0.iter().any(|known| known.text.eq_ignore_ascii_case(&text)) {
                self.0.push(Name { text, token, common });
            }
        }
        self.0.sort_by_key(|name| Reverse(name.text.len()));
    }

    /// The computer's name, whole and without its domain.
    pub(super) fn add_host(&mut self, host: &str) {
        self.add(host, HOST_TOKEN);
        if let Some((own, _)) = host.split_once('.') {
            self.add(own, HOST_TOKEN);
        }
    }

    /// Names in the name of a file or a folder: there of [`SHORT`] letters or more anywhere, common words too, and shorter ones as whole words.
    pub(super) fn in_file_name(&self, text: &str) -> Vec<Span> {
        let bytes = text.as_bytes();
        let mut spans = Vec::new();
        let mut at = 0;
        while at < bytes.len() {
            let found = self.0.iter().find(|name| {
                let end = at + name.text.len();
                let same = bytes.get(at..end).is_some_and(|found| found.eq_ignore_ascii_case(name.text.as_bytes()));
                same && (name.text.chars().count() >= SHORT || !in_word(char_before(bytes, at)) && !in_word(char_at(bytes, end)))
            });
            let Some(name) = found else {
                at += 1;
                continue;
            };
            let end = at + name.text.len();
            spans.push(Span { start: at, end, token: if name.token == HOST_TOKEN { "host" } else { "user" } });
            at = end;
        }
        spans
    }

    pub(super) fn any_common(&self) -> bool {
        self.0.iter().any(|name| name.common)
    }

    /// The name that begins at `at`, as a whole word.
    pub(super) fn at(&self, bytes: &[u8], at: usize) -> Option<Span> {
        let name = self.0.iter().find(|name| {
            let end = at + name.text.len();
            bytes.get(at..end).is_some_and(|found| found.eq_ignore_ascii_case(name.text.as_bytes()))
                && !in_word(char_before(bytes, at))
                && !in_word(char_at(bytes, end))
                && (!name.common || beside_a_key(bytes, at, end))
        })?;
        let mut end = at + name.text.len();
        // The network's name behind a computer's.
        while name.token == HOST_TOKEN && bytes.get(end) == Some(&b'.') {
            let label = bytes[end + 1..].iter().take_while(|b| b.is_ascii_alphanumeric() || **b == b'-').count();
            if label == 0 {
                break;
            }
            end += 1 + label;
        }
        Some(Span { start: at, end, token: name.token })
    }
}

fn in_word(neighbour: Option<char>) -> bool {
    neighbour.is_some_and(char::is_alphanumeric)
}

fn char_at(bytes: &[u8], at: usize) -> Option<char> {
    let rest = &bytes[at..];
    (1..=rest.len().min(4)).find_map(|len| std::str::from_utf8(&rest[..len]).ok()?.chars().next())
}

fn char_before(bytes: &[u8], at: usize) -> Option<char> {
    (1..=at.min(4)).find_map(|len| std::str::from_utf8(&bytes[at - len..at]).ok()?.chars().next())
}

/// `name@..`, `..@name`, or one of [`KEYS`] with `=` or `:` ahead of it.
fn beside_a_key(bytes: &[u8], at: usize, end: usize) -> bool {
    if bytes.get(end) == Some(&b'@') || at > 0 && bytes[at - 1] == b'@' {
        return true;
    }
    let ahead = &bytes[..at];
    let between = ahead.iter().rev().take(5).take_while(|b| matches!(b, b' ' | b'=' | b':' | b'"' | b'\'')).count();
    let (key, signs) = ahead.split_at(at - between);
    signs.iter().any(|b| matches!(b, b'=' | b':'))
        && KEYS.iter().any(|word| {
            key.len() >= word.len()
                && key[key.len() - word.len()..].eq_ignore_ascii_case(word.as_bytes())
                && !in_word(char_before(key, key.len() - word.len()))
        })
}
