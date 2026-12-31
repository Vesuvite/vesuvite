//! Tests for overlay pixel Latin glyphs, smooth-font baseline alignment, cell containment, and notice pictures.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use super::super::{BACKGROUND, Band, CELL_W, GLYPH_H, Look, Panel, Row, Span, Tone, font, size, top, ui::png};
use super::raster;

const ACCENTED_LATIN: &str = "ÀÁÂÃÄĄÇĆÈÉÊĘĞÍÎİŁÑŃÓÔÕÖẞŚŞÙÚÜŹŻàáâãäąçćèéêęğíîıłñńóôõößśşùúüźż";
const DESCENDER_OR_BELOW: &str = "gjpqyğÇçŞşĄąĘę";
const CAPITALS_WITH_TOP_MARK: &str = "ÀÁÂÃÄĆÈÉÊĞÍÎİÑŃÓÔÕÖŚÙÚÜŹŻ";

fn locales_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../locales")
}

fn is_non_ascii_latin_letter(c: char) -> bool {
    let cp = c as u32;
    c.is_alphabetic() && ((0x00C0..=0x024F).contains(&cp) || (0x1E00..=0x1EFF).contains(&cp))
}

fn extract_json_strings(src: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = src.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'"' {
            i += 1;
            continue;
        }
        i += 1;
        let mut cur = String::new();
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'"' {
                i += 1;
                break;
            }
            if b == b'\\' && i + 1 < bytes.len() {
                i += 1;
                match bytes[i] {
                    b'"' => cur.push('"'),
                    b'\\' => cur.push('\\'),
                    b'/' => cur.push('/'),
                    b'n' => cur.push('\n'),
                    b'r' => cur.push('\r'),
                    b't' => cur.push('\t'),
                    b'u' if i + 4 < bytes.len() => {
                        if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 5])
                            && let Ok(code) = u32::from_str_radix(hex, 16)
                            && let Some(ch) = char::from_u32(code)
                        {
                            cur.push(ch);
                        }
                        i += 4;
                    }
                    other => cur.push(char::from(other)),
                }
                i += 1;
            } else {
                let ch = src[i..].chars().next().expect("valid utf8");
                cur.push(ch);
                i += ch.len_utf8();
            }
        }
        out.push(cur);
    }
    out
}

fn locale_value(lang: &str, key: &str) -> String {
    let raw = std::fs::read_to_string(locales_dir().join(format!("{lang}.json"))).expect("read locale");
    let needle = format!("\"{key}\": \"");
    let (_, rest) = raw.split_once(&needle).expect("key in locale");
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => break,
            '\\' => match chars.next().expect("escape") {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                'n' => out.push('\n'),
                other => out.push(other),
            },
            other => out.push(other),
        }
    }
    out
}

fn single_char_panel(c: char) -> Panel {
    Panel {
        columns: 4,
        rows: vec![Row { band: Band::Plain, spans: vec![Span { column: 1, text: c.to_string(), tone: Tone::Heading }] }],
    }
}

fn lit_bounds_in_surf(surf: &super::super::ui::surface::Surface) -> Option<(u32, u32, u32, u32)> {
    let bg = [BACKGROUND[0], BACKGROUND[1], BACKGROUND[2], 255];
    let (mut x0, mut y0, mut x1, mut y1) = (surf.w, surf.h, 0u32, 0u32);
    for y in 0..surf.h {
        let row = (y * surf.w) as usize;
        for x in 0..surf.w {
            if surf.px[row + x as usize] != bg {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
            }
        }
    }
    (x0 < x1 && y0 < y1).then_some((x0, y0, x1, y1))
}

#[test]
fn every_locale_latin_letter_and_both_cases_have_own_pixel_glyph() {
    let box_glyph = font::glyph('\u{FFFD}');
    let mut found = BTreeSet::new();
    let mut files = 0usize;
    for entry in std::fs::read_dir(locales_dir()).expect("read locales dir") {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        files += 1;
        let raw = std::fs::read_to_string(&path).expect("locale utf8");
        for text in extract_json_strings(&raw) {
            for ch in text.chars().filter(|&c| is_non_ascii_latin_letter(c)) {
                found.insert(ch);
            }
        }
    }
    assert!(files >= 10, "expected all locale files, found {files}");
    assert!(found.len() >= 40, "expected >=40 non-ASCII Latin letters in locales, found {}", found.len());

    let mut checked = BTreeSet::new();
    for ch in found {
        checked.insert(ch);
        let lower: Vec<char> = ch.to_lowercase().collect();
        if lower.len() == 1 {
            checked.insert(lower[0]);
        }
        let upper: Vec<char> = ch.to_uppercase().collect();
        if upper.len() == 1 {
            checked.insert(upper[0]);
        }
    }
    for ch in checked {
        assert!(font::has_glyph(ch), "missing pixel glyph for {ch:?} U+{:04X}", ch as u32);
        assert_ne!(font::glyph(ch), box_glyph, "box returned for {ch:?} U+{:04X}", ch as u32);
    }
}

#[test]
fn latin_letter_baselines_and_descenders_match_grid() {
    let all_letters = ('A'..='Z').chain('a'..='z').chain(ACCENTED_LATIN.chars());
    for c in all_letters {
        assert!(font::has_glyph(c), "missing glyph for {c:?}");
        let g = font::glyph(c);
        let lowest = (0..g.len()).rev().find(|&y| g[y].iter().any(|&p| p)).expect("non-empty glyph");
        if DESCENDER_OR_BELOW.contains(c) {
            assert!(lowest > font::BASELINE_ROW, "{c:?} should extend below baseline, got row {lowest}");
        } else {
            assert_eq!(lowest, font::BASELINE_ROW, "{c:?} lowest set row {lowest} != baseline {}", font::BASELINE_ROW);
        }
    }
    for c in CAPITALS_WITH_TOP_MARK.chars() {
        let g = font::glyph(c);
        assert!(g[0].iter().any(|&p| p) || g[1].iter().any(|&p| p), "{c:?} missing top mark");
        assert!(g[2].iter().all(|&p| !p), "{c:?} top mark touches letter body on row 2");
    }
}

#[test]
fn no_two_latin_letters_have_the_same_picture() {
    let all_letters = ('A'..='Z').chain('a'..='z').chain(ACCENTED_LATIN.chars());
    let mut seen: BTreeMap<[[bool; 2 * font::WIDTH]; 2 * font::HEIGHT], char> = BTreeMap::new();
    for c in all_letters {
        let g = font::glyph(c);
        if let Some(prev) = seen.insert(g, c) {
            panic!("duplicate pixel glyph picture for {prev:?} and {c:?}");
        }
    }
    assert_eq!(seen.len(), 52 + ACCENTED_LATIN.chars().count());
}

#[test]
fn cyrillic_stands_on_the_pixel_baseline_and_chinese_fills_its_cell() {
    for scale in [0.75f32, 1.0, 1.125] {
        let look = Look::corner(scale);
        let ref_panel = single_char_panel('H');
        let ref_surf = raster(&ref_panel, look);
        let (_, ref_top, _, ref_bottom) = lit_bounds_in_surf(&ref_surf).expect("pixel H lit");
        let cell_y0 = look.px(top(&ref_panel, &look) + (look.row - GLYPH_H) / 2);
        let cell_y1 = look.px(top(&ref_panel, &look) + (look.row - GLYPH_H) / 2 + GLYPH_H);

        for c in ['А', 'Б', 'В', 'Г', 'Ж', 'Ш', 'в', 'г', 'ж', 'н', 'п', 'ш'] {
            let panel = single_char_panel(c);
            let surf = raster(&panel, look);
            let (x0, y0, x1, y1) = lit_bounds_in_surf(&surf).unwrap_or_else(|| panic!("empty Cyrillic {c:?}"));
            let cell_x0 = look.px(look.margin + CELL_W);
            let cell_x1 = look.px(look.margin + 2 * CELL_W);
            assert!((y1 as i32 - ref_bottom as i32).abs() <= 1, "scale={scale} Cyrillic {c:?} bottom {y1} vs pixel {ref_bottom}");
            assert!(x0 >= cell_x0 && x1 <= cell_x1, "scale={scale} Cyrillic {c:?} x=[{x0}..{x1}) outside [{cell_x0}..{cell_x1})");
            assert!(y0 >= cell_y0 && y1 <= cell_y1, "scale={scale} Cyrillic {c:?} y=[{y0}..{y1}) outside [{cell_y0}..{cell_y1})");
        }
        // Tall and descender Cyrillic letters stay strictly inside their cell too.
        for c in ['Й', 'Щ', 'Ц', 'д', 'р', 'у', 'ф', 'щ', 'ё'] {
            let panel = single_char_panel(c);
            let surf = raster(&panel, look);
            let (x0, y0, x1, y1) = lit_bounds_in_surf(&surf).unwrap_or_else(|| panic!("empty Cyrillic {c:?}"));
            let cell_x0 = look.px(look.margin + CELL_W);
            let cell_x1 = look.px(look.margin + 2 * CELL_W);
            assert!(x0 >= cell_x0 && x1 <= cell_x1, "scale={scale} Cyrillic {c:?} x=[{x0}..{x1}) outside [{cell_x0}..{cell_x1})");
            assert!(y0 >= cell_y0 && y1 <= cell_y1, "scale={scale} Cyrillic {c:?} y=[{y0}..{y1}) outside [{cell_y0}..{cell_y1})");
        }
        for c in ['正', '使', '旧', '绘', '显', '存', '程', '序', '游', '戏'] {
            let panel = single_char_panel(c);
            let surf = raster(&panel, look);
            let (x0, y0, x1, y1) = lit_bounds_in_surf(&surf).unwrap_or_else(|| panic!("empty Chinese {c:?}"));
            let cell_x0 = look.px(look.margin + CELL_W);
            let cell_x1 = look.px(look.margin + 3 * CELL_W);
            assert!(y1 >= ref_bottom && y1 - y0 > ref_bottom - ref_top, "scale={scale} Chinese {c:?} y=[{y0}..{y1}) smaller than the letter H [{ref_top}..{ref_bottom})");
            assert!(x0 >= cell_x0 && x1 <= cell_x1, "scale={scale} Chinese {c:?} x=[{x0}..{x1}) outside [{cell_x0}..{cell_x1})");
            assert!(y0 >= cell_y0 && y1 <= cell_y1, "scale={scale} Chinese {c:?} y=[{y0}..{y1}) outside [{cell_y0}..{cell_y1})");
        }
    }
}

#[test]
fn unknown_character_stays_a_visible_box_not_empty() {
    let unknown = '\u{E000}';
    assert!(!font::has_glyph(unknown));
    let g = font::glyph(unknown);
    let lit_count = g.iter().flatten().filter(|&&p| p).count();
    assert!(lit_count >= 24, "font fallback box should be visibly lit, got {lit_count}");
    assert!(!g[6][4] && !g[6][5], "font fallback box should be hollow");

    for scale in [0.75f32, 1.125] {
        let look = Look::corner(scale);
        let panel = single_char_panel(unknown);
        let surf = raster(&panel, look);
        let (x0, y0, x1, y1) = lit_bounds_in_surf(&surf).expect("unknown char must render visible box, not empty");
        assert!(x1 - x0 >= 3 && y1 - y0 >= 5, "visible box too small at scale={scale}: ({x0},{y0})..({x1},{y1})");
        let (w, h) = size(&panel, &look);
        assert_eq!((w, h), (2 * look.margin + 4 * CELL_W, 2 * look.margin + look.row));
    }
}

#[test]
fn accented_letters_are_drawn_by_the_pixel_font_and_control_characters_as_a_box() {
    for scale in [0.75f32, 1.0, 1.125] {
        let look = Look::corner(scale);
        let drawn = |c| lit_bounds_in_surf(&raster(&single_char_panel(c), look)).unwrap_or_else(|| panic!("scale={scale} nothing drawn for {c:?}"));
        let foot = drawn('H').3;
        for c in ['ı', 'ö', 'ü', 'ğ', 'ß', 'É', 'ł'] {
            let has_descender = DESCENDER_OR_BELOW.contains(c);
            assert!(if has_descender { drawn(c).3 > foot } else { drawn(c).3 == foot }, "scale={scale} {c:?} ends at {}, the letter H at {foot}", drawn(c).3);
        }
        let boxed = raster(&single_char_panel('\t'), look);
        assert_eq!(boxed.px, raster(&single_char_panel('\u{7F}'), look).px);
        assert_eq!(drawn('\t').3, foot, "a box as high as a letter");
    }
}

#[test]
fn tiny_scales_and_the_last_column_draw_without_a_panic() {
    for scale in [0.05f32, 0.1, 0.25, 0.5] {
        for c in ['Ж', 'щ', 'Й', '正', 'ş', '\u{E000}'] {
            for column in [0u16, 3] {
                let mut panel = single_char_panel(c);
                panel.rows[0].spans[0].column = column;
                let surf = raster(&panel, Look::corner(scale));
                assert_eq!(surf.px.len(), (surf.w * surf.h) as usize);
            }
        }
    }
}

fn notice_panel(lang: &str) -> Panel {
    let row = |text: String, tone| Row { band: Band::Plain, spans: vec![Span { column: 0, text, tone }] };
    Panel {
        columns: 40,
        rows: vec![
            row(locale_value(lang, "overlay.left_out_run"), Tone::Later),
            row(locale_value(lang, "overlay.left_out_why"), Tone::Text),
        ],
    }
    .fit(40)
}

#[test]
#[ignore]
fn render_notice_pictures() {
    let dir = PathBuf::from(std::env::var_os("VSV_LETTERS_DIR").expect("VSV_LETTERS_DIR, the folder for the pictures"));
    let stage = std::env::var("VSV_LETTERS_STAGE").unwrap_or_else(|_| "after".into());
    std::fs::create_dir_all(&dir).expect("create pictures dir");
    let (w, h) = (1920u32, 1080u32);
    for lang in ["tr", "de", "pl", "ru", "zh-CN"] {
        let panel = notice_panel(lang);
        for (pct, scale) in [(100u32, 0.75f32), (150u32, 1.125f32)] {
            let look = Look::corner(scale);
            let surf = raster(&panel, look);
            let inset = look.px(16);
            let at = (((w.saturating_sub(surf.w)) / 2) as i32, inset as i32);
            let mut bg = png::backdrop(w, h);
            png::composite_over(&mut bg, w, &surf, at);
            let path = dir.join(format!("{stage}-{lang}-{w}x{h}-{pct}.png"));
            png::write_rgba(&path, w, h, png::pixels_as_bytes(&bg)).expect("write notice png");
        }
    }
}
