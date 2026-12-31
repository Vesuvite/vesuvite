use std::borrow::Cow;
use std::path::Path;
use std::sync::Arc;

use egui::epaint::{Mesh, Shape};
use egui::{
    Align, Color32, ComboBox, CornerRadius, CursorIcon, FontData, FontDefinitions, FontFamily,
    FontId, Frame, InnerResponse, Layout, Margin, Pos2, Rect, Response, RichText, Sense, Stroke,
    StrokeKind, Style, TextStyle, Ui, Vec2, Visuals,
};

use crate::model::{TimingBadge, Tone};

pub mod color {
    use egui::Color32;

    pub const OBSIDIAN_950: Color32 = Color32::from_rgb(0x09, 0x0B, 0x0C);
    pub const OBSIDIAN_900: Color32 = Color32::from_rgb(0x0E, 0x11, 0x13);
    pub const OBSIDIAN_850: Color32 = Color32::from_rgb(0x14, 0x18, 0x1B);
    pub const OBSIDIAN_800: Color32 = Color32::from_rgb(0x1B, 0x21, 0x25);
    pub const OBSIDIAN_750: Color32 = Color32::from_rgb(0x23, 0x2A, 0x2F);
    pub const OBSIDIAN_700: Color32 = Color32::from_rgb(0x2D, 0x36, 0x3C);
    pub const VES_300: Color32 = Color32::from_rgb(0x9C, 0xE0, 0xA6);
    pub const VES_400: Color32 = Color32::from_rgb(0x72, 0xC8, 0x80);
    pub const VES_500: Color32 = Color32::from_rgb(0x4D, 0xA8, 0x62);
    pub const VES_600: Color32 = Color32::from_rgb(0x37, 0x83, 0x49);
    pub const VES_900: Color32 = Color32::from_rgb(0x15, 0x2B, 0x1C);
    pub const MAGMA_300: Color32 = Color32::from_rgb(0xF0, 0xBC, 0x6D);
    pub const MAGMA_400: Color32 = Color32::from_rgb(0xE2, 0x9D, 0x3E);
    pub const MAGMA_500: Color32 = Color32::from_rgb(0xC4, 0x7A, 0x1E);
    pub const MAGMA_900: Color32 = Color32::from_rgb(0x2D, 0x20, 0x10);
    pub const OXIDE_300: Color32 = Color32::from_rgb(0xF0, 0x8A, 0x7B);
    pub const OXIDE_400: Color32 = Color32::from_rgb(0xDE, 0x5D, 0x4C);
    pub const OXIDE_500: Color32 = Color32::from_rgb(0xB8, 0x3D, 0x2E);
    pub const OXIDE_900: Color32 = Color32::from_rgb(0x2E, 0x15, 0x12);
    pub const QUARTZ_300: Color32 = Color32::from_rgb(0x8B, 0xC4, 0xD9);
    pub const QUARTZ_400: Color32 = Color32::from_rgb(0x5B, 0xA3, 0xBE);
    pub const QUARTZ_900: Color32 = Color32::from_rgb(0x12, 0x24, 0x2C);
    pub const CALCITE_50: Color32 = Color32::from_rgb(0xF1, 0xEF, 0xE9);
    pub const CALCITE_300: Color32 = Color32::from_rgb(0xB4, 0xBB, 0xB8);
    pub const CALCITE_500: Color32 = Color32::from_rgb(0x76, 0x80, 0x7E);
    pub const CALCITE_700: Color32 = Color32::from_rgb(0x4A, 0x53, 0x52);
    pub const CENSUS: Color32 = Color32::from_rgb(0x4B, 0x8E, 0xA8);
    pub const SCRIM_80: Color32 = Color32::from_rgba_unmultiplied_const(9, 11, 12, 204);
    pub const HUD_80: Color32 = Color32::from_rgba_unmultiplied_const(14, 17, 19, 204);
    pub const VES_TINT_12: Color32 = Color32::from_rgba_unmultiplied_const(77, 168, 98, 31);
    pub const VES_GLOW_18: Color32 = Color32::from_rgba_unmultiplied_const(77, 168, 98, 46);
    pub const VES_BORDER_35: Color32 = Color32::from_rgba_unmultiplied_const(77, 168, 98, 89);
    pub const VES_HIGHLIGHT_22: Color32 = Color32::from_rgba_unmultiplied_const(77, 168, 98, 56);
    pub const OXIDE_HIGHLIGHT_22: Color32 = Color32::from_rgba_unmultiplied_const(222, 93, 76, 56);
    pub const OXIDE_TINT_24: Color32 = Color32::from_rgba_unmultiplied_const(222, 93, 76, 61);
    pub const LINE_08: Color32 = Color32::from_rgba_unmultiplied_const(241, 239, 233, 20);
    pub const FOCUS_40: Color32 = Color32::from_rgba_unmultiplied_const(114, 200, 128, 102);
    pub const SHADOW_40: Color32 = Color32::from_rgba_unmultiplied_const(9, 11, 12, 102);
    pub const SHADOW_60: Color32 = Color32::from_rgba_unmultiplied_const(9, 11, 12, 153);
    pub const PREP_PHASES: [Color32; 14] = [
        QUARTZ_400,
        CENSUS,
        QUARTZ_300,
        VES_500,
        VES_400,
        VES_300,
        VES_600,
        MAGMA_400,
        MAGMA_300,
        MAGMA_500,
        CALCITE_500,
        CALCITE_300,
        OXIDE_400,
        OXIDE_300,
    ];
    pub const QUEUE_DIRECT: Color32 = VES_500;
    pub const QUEUE_COMPUTE: Color32 = QUARTZ_400;
    pub const QUEUE_COPY: Color32 = MAGMA_400;
    pub const QUEUE_LAYER: Color32 = VES_300;
}

pub mod size {
    pub const RAIL_W: f32 = 184.0;
    pub const TOPBAR_H: f32 = 48.0;
    pub const FOCUS_COL_W: f32 = 880.0;
    pub const SETUP_CARD_W: f32 = 840.0;
    pub const GRID_W: f32 = 1328.0;
    pub const PAGE_PAD: f32 = 24.0;
    pub const CARD_PAD: i8 = 24;
    pub const CARD_PAD_LG: i8 = 32;
    pub const R_CONTROL: u8 = 6;
    pub const R_CARD: u8 = 8;
    pub const R_HERO: u8 = 10;
    pub const R_PILL_SHARP: u8 = 2;
    pub const H_PLAY: f32 = 56.0;
    pub const H_LG: f32 = 48.0;
    pub const H_MD: f32 = 44.0;
    pub const H_SM: f32 = 36.0;
    pub const PROGRESS_H: f32 = 14.0;
    pub const WINDOW: [f32; 2] = [1440.0, 900.0];
    pub const WINDOW_MIN: [f32; 2] = [1100.0, 720.0];
}

pub fn display_family() -> FontFamily {
    FontFamily::Name("display".into())
}

pub fn mono_family() -> FontFamily {
    FontFamily::Name("mono".into())
}

pub fn display(size: f32) -> FontId {
    FontId::new(size, display_family())
}

pub fn sans(size: f32) -> FontId {
    FontId::new(size, FontFamily::Proportional)
}

pub fn mono(size: f32) -> FontId {
    FontId::new(size, mono_family())
}

pub fn tone_colors(tone: Tone) -> (Color32, Color32, Color32) {
    match tone {
        Tone::Warm => (color::VES_300, color::VES_900, color::VES_500),
        Tone::Compiling => (color::MAGMA_300, color::MAGMA_900, color::MAGMA_400),
        Tone::Warning => (color::MAGMA_300, color::MAGMA_900, color::MAGMA_500),
        Tone::Error => (color::OXIDE_300, color::OXIDE_900, color::OXIDE_400),
        Tone::Info => (color::QUARTZ_300, color::QUARTZ_900, color::QUARTZ_400),
        Tone::Neutral => (color::CALCITE_300, color::OBSIDIAN_850, color::OBSIDIAN_700),
    }
}

fn tone_dot(tone: Tone) -> Color32 {
    match tone {
        Tone::Warm => color::VES_400,
        Tone::Compiling | Tone::Warning => color::MAGMA_400,
        Tone::Error => color::OXIDE_400,
        Tone::Info => color::QUARTZ_400,
        Tone::Neutral => color::CALCITE_500,
    }
}

pub fn install(ctx: &egui::Context) {
    install_fonts(ctx);

    let mut visuals = Visuals::dark();
    visuals.panel_fill = color::OBSIDIAN_900;
    visuals.window_fill = color::OBSIDIAN_800;
    visuals.extreme_bg_color = color::OBSIDIAN_950;
    visuals.faint_bg_color = color::OBSIDIAN_850;
    visuals.code_bg_color = color::OBSIDIAN_850;
    visuals.override_text_color = Some(color::CALCITE_50);
    visuals.hyperlink_color = color::VES_300;
    visuals.warn_fg_color = color::MAGMA_300;
    visuals.error_fg_color = color::OXIDE_300;
    visuals.selection.bg_fill = color::VES_900;
    visuals.selection.stroke = Stroke::new(1.5_f32, color::VES_400);
    visuals.window_stroke = Stroke::new(1.0_f32, color::OBSIDIAN_700);
    visuals.window_corner_radius = CornerRadius::same(size::R_CARD);

    visuals.widgets.noninteractive.bg_fill = color::OBSIDIAN_850;
    visuals.widgets.noninteractive.weak_bg_fill = color::OBSIDIAN_850;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, color::OBSIDIAN_700);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, color::CALCITE_300);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(size::R_CONTROL);

    visuals.widgets.inactive.bg_fill = color::OBSIDIAN_850;
    visuals.widgets.inactive.weak_bg_fill = color::OBSIDIAN_750;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, color::OBSIDIAN_700);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, color::CALCITE_50);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(size::R_CONTROL);

    visuals.widgets.hovered.bg_fill = color::OBSIDIAN_750;
    visuals.widgets.hovered.weak_bg_fill = color::OBSIDIAN_750;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, color::CALCITE_500);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, color::CALCITE_50);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(size::R_CONTROL);
    visuals.widgets.hovered.expansion = 0.0;

    visuals.widgets.active.bg_fill = color::OBSIDIAN_850;
    visuals.widgets.active.weak_bg_fill = color::OBSIDIAN_850;
    visuals.widgets.active.bg_stroke = Stroke::new(1.5_f32, color::VES_400);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0_f32, color::CALCITE_50);
    visuals.widgets.active.corner_radius = CornerRadius::same(size::R_CONTROL);
    visuals.widgets.active.expansion = 0.0;

    visuals.widgets.open.bg_fill = color::OBSIDIAN_800;
    visuals.widgets.open.weak_bg_fill = color::OBSIDIAN_800;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0_f32, color::VES_400);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0_f32, color::CALCITE_50);
    visuals.widgets.open.corner_radius = CornerRadius::same(size::R_CONTROL);

    let mut style = Style {
        visuals,
        animation_time: if reduced_motion() { 0.0 } else { 0.16 },
        ..Style::default()
    };
    style.spacing.item_spacing = Vec2::new(8.0, 8.0);
    style.spacing.button_padding = Vec2::new(12.0, 6.0);
    style.spacing.interact_size = Vec2::new(40.0, 28.0);
    style.text_styles.insert(TextStyle::Body, sans(14.0));
    style.text_styles.insert(TextStyle::Small, sans(12.0));
    style.text_styles.insert(TextStyle::Button, sans(13.0));
    style.text_styles.insert(TextStyle::Heading, display(20.0));
    style.text_styles.insert(TextStyle::Monospace, mono(12.0));

    ctx.set_style(style);
}

#[cfg(any(target_os = "linux", windows))]
fn try_load_first(
    fonts: &mut FontDefinitions,
    key: &str,
    candidates: &[&Path],
    targets: &[FontFamily],
    prepend: bool,
) {
    for path in candidates {
        match std::fs::read(path) {
            Ok(bytes) => {
                fonts.font_data.insert(
                    key.to_owned(),
                    Arc::new(FontData {
                        font: Cow::Owned(bytes),
                        index: 0,
                        tweak: Default::default(),
                    }),
                );
                for family in targets {
                    let list = fonts.families.entry(family.clone()).or_default();
                    if prepend {
                        list.insert(0, key.to_owned());
                    } else {
                        list.push(key.to_owned());
                    }
                }
                return;
            }
            Err(err) => {
                tracing::debug!(path = %path.display(), %err, "optional system font not loaded");
            }
        }
    }
}

pub fn install_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    let prop_defaults = fonts
        .families
        .get(&FontFamily::Proportional)
        .cloned()
        .unwrap_or_default();
    let mono_defaults = fonts
        .families
        .get(&FontFamily::Monospace)
        .cloned()
        .unwrap_or_default();

    fonts.families.insert(display_family(), prop_defaults);
    fonts.families.insert(mono_family(), mono_defaults);

    #[cfg(target_os = "linux")]
    {
        try_load_first(
            &mut fonts,
            "vesuvite_display",
            &[
                Path::new("/usr/share/fonts/truetype/saira/Saira-SemiBold.ttf"),
                Path::new("/usr/share/fonts/truetype/saira/Saira-Bold.ttf"),
                Path::new("/usr/share/fonts/opentype/saira/Saira-SemiBold.otf"),
                Path::new("/usr/share/fonts/saira/Saira-SemiBold.ttf"),
                Path::new("/usr/share/fonts/TTF/Saira-SemiBold.ttf"),
            ],
            &[display_family()],
            true,
        );
        try_load_first(
            &mut fonts,
            "vesuvite_sans",
            &[
                Path::new("/usr/share/fonts/truetype/ibm-plex/IBMPlexSans-Regular.ttf"),
                Path::new("/usr/share/fonts/opentype/ibm-plex/IBMPlexSans-Regular.otf"),
                Path::new("/usr/share/fonts/ibm-plex/IBMPlexSans-Regular.ttf"),
                Path::new("/usr/share/fonts/TTF/IBMPlexSans-Regular.ttf"),
                Path::new("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"),
                Path::new("/usr/share/fonts/noto/NotoSans-Regular.ttf"),
            ],
            &[FontFamily::Proportional],
            true,
        );
        try_load_first(
            &mut fonts,
            "vesuvite_mono",
            &[
                Path::new("/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf"),
                Path::new("/usr/share/fonts/TTF/JetBrainsMono-Regular.ttf"),
                Path::new("/usr/share/fonts/jetbrains-mono/JetBrainsMono-Regular.ttf"),
            ],
            &[mono_family(), FontFamily::Monospace],
            true,
        );
        try_load_first(
            &mut fonts,
            "vesuvite_cjk",
            &[
                Path::new("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
                Path::new("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"),
                Path::new("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
            ],
            &[FontFamily::Proportional, display_family()],
            false,
        );
    }

    #[cfg(windows)]
    {
        let fonts_dir = std::env::var_os("WINDIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from(r"C:\Windows"))
            .join("Fonts");
        let display_path = fonts_dir.join("bahnschrift.ttf");
        let sans_path = fonts_dir.join("segoeui.ttf");
        let mono_path = fonts_dir.join("CascadiaMono.ttf");
        let cjk_path = fonts_dir.join("msyh.ttc");
        try_load_first(
            &mut fonts,
            "vesuvite_display",
            &[display_path.as_path()],
            &[display_family()],
            true,
        );
        try_load_first(
            &mut fonts,
            "vesuvite_sans",
            &[sans_path.as_path()],
            &[FontFamily::Proportional],
            true,
        );
        try_load_first(
            &mut fonts,
            "vesuvite_mono",
            &[mono_path.as_path()],
            &[mono_family(), FontFamily::Monospace],
            true,
        );
        try_load_first(
            &mut fonts,
            "vesuvite_cjk",
            &[cjk_path.as_path()],
            &[FontFamily::Proportional, display_family()],
            false,
        );
    }

    #[cfg(not(any(target_os = "linux", windows)))]
    let _ = (Path::new(""), Cow::Borrowed(&[] as &[u8]), Arc::new(()));

    ctx.set_fonts(fonts);
}

pub fn reduced_motion() -> bool {
    std::env::var_os("VESUVITE_REDUCED_MOTION").is_some_and(|v| v == "1")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ButtonKind {
    Primary,
    Secondary,
    Subtle,
    Ghost,
    Link,
    Danger,
    DangerSubtle,
}

fn paint_focus_ring(painter: &egui::Painter, rect: Rect, radius: CornerRadius) {
    painter.rect_stroke(
        rect.expand(1.5),
        radius,
        Stroke::new(3.0_f32, color::FOCUS_40),
        StrokeKind::Outside,
    );
    painter.rect_stroke(
        rect.expand(1.0),
        radius,
        Stroke::new(2.0_f32, color::VES_400),
        StrokeKind::Outside,
    );
}

fn button_palette(
    kind: ButtonKind,
    enabled: bool,
    hovered: bool,
    pressed: bool,
) -> (Color32, Color32, Color32) {
    if !enabled {
        return match kind {
            ButtonKind::Primary | ButtonKind::Danger => {
                (color::OBSIDIAN_750, color::CALCITE_700, color::OBSIDIAN_700)
            }
            ButtonKind::Ghost | ButtonKind::Link => (
                Color32::TRANSPARENT,
                color::CALCITE_700,
                Color32::TRANSPARENT,
            ),
            ButtonKind::Secondary | ButtonKind::Subtle | ButtonKind::DangerSubtle => {
                (color::OBSIDIAN_850, color::CALCITE_700, color::OBSIDIAN_700)
            }
        };
    }

    match kind {
        ButtonKind::Primary => {
            let bg = if pressed {
                color::VES_600
            } else if hovered {
                color::VES_400
            } else {
                color::VES_500
            };
            (bg, color::OBSIDIAN_950, color::VES_400)
        }
        ButtonKind::Secondary => {
            if pressed {
                (color::OBSIDIAN_850, color::CALCITE_50, color::CALCITE_700)
            } else if hovered {
                (color::OBSIDIAN_700, color::CALCITE_50, color::CALCITE_500)
            } else {
                (color::OBSIDIAN_750, color::CALCITE_50, color::CALCITE_700)
            }
        }
        ButtonKind::Subtle => {
            if pressed {
                (color::OBSIDIAN_900, color::CALCITE_50, color::OBSIDIAN_700)
            } else if hovered {
                (color::OBSIDIAN_750, color::CALCITE_50, color::OBSIDIAN_700)
            } else {
                (color::OBSIDIAN_850, color::CALCITE_300, color::OBSIDIAN_700)
            }
        }
        ButtonKind::Ghost => {
            if pressed {
                (color::OBSIDIAN_850, color::CALCITE_50, Color32::TRANSPARENT)
            } else if hovered {
                (color::OBSIDIAN_750, color::CALCITE_50, Color32::TRANSPARENT)
            } else {
                (
                    Color32::TRANSPARENT,
                    color::CALCITE_300,
                    Color32::TRANSPARENT,
                )
            }
        }
        ButtonKind::Link => {
            let fg = if hovered || pressed {
                color::VES_400
            } else {
                color::VES_300
            };
            (Color32::TRANSPARENT, fg, Color32::TRANSPARENT)
        }
        ButtonKind::Danger => {
            let bg = if pressed {
                color::OXIDE_900
            } else if hovered {
                color::OXIDE_400
            } else {
                color::OXIDE_500
            };
            (bg, color::CALCITE_50, color::OXIDE_400)
        }
        ButtonKind::DangerSubtle => {
            let bg = if hovered && !pressed {
                color::OXIDE_TINT_24
            } else {
                color::OXIDE_900
            };
            (bg, color::OXIDE_300, color::OXIDE_400)
        }
    }
}

pub fn button(ui: &mut Ui, kind: ButtonKind, label: &str, size: Vec2, enabled: bool) -> Response {
    let font = match kind {
        ButtonKind::Primary if size.y >= size::H_LG => display(16.0),
        ButtonKind::Link => sans(13.0),
        _ => sans(13.5),
    };
    let measure = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font.clone(), color::CALCITE_50);
    let pad_x = if kind == ButtonKind::Link { 4.0 } else { 28.0 };
    let desired = Vec2::new(
        if size.x > 0.0 {
            size.x
        } else {
            measure.size().x + pad_x
        },
        if size.y > 0.0 {
            size.y
        } else if kind == ButtonKind::Link {
            measure.size().y + 6.0
        } else {
            size::H_SM
        },
    );

    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, response) = ui.allocate_exact_size(desired, sense);
    let response = if enabled {
        response.on_hover_cursor(CursorIcon::PointingHand)
    } else {
        response.on_hover_cursor(CursorIcon::NotAllowed)
    };

    if ui.is_rect_visible(rect) {
        let hovered = enabled && response.hovered();
        let pressed = enabled && response.is_pointer_button_down_on();
        let (bg, fg, border) = button_palette(kind, enabled, hovered, pressed);
        let radius = CornerRadius::same(size::R_CONTROL);
        let painter = ui.painter();

        if enabled && kind == ButtonKind::Primary {
            painter.rect_filled(
                rect.translate(Vec2::new(0.0, 2.0)),
                radius,
                color::SHADOW_40,
            );
        }
        if bg != Color32::TRANSPARENT {
            painter.rect_filled(rect, radius, bg);
        }
        if border != Color32::TRANSPARENT {
            painter.rect_stroke(
                rect,
                radius,
                Stroke::new(1.0_f32, border),
                StrokeKind::Inside,
            );
        }

        let galley = painter.layout_no_wrap(label.to_owned(), font, fg);
        let text_pos = rect.center() - galley.size() * 0.5;
        painter.galley(text_pos, galley.clone(), fg);

        if kind == ButtonKind::Link && hovered {
            let y = text_pos.y + galley.size().y + 1.0;
            painter.line_segment(
                [
                    Pos2::new(text_pos.x, y),
                    Pos2::new(text_pos.x + galley.size().x, y),
                ],
                Stroke::new(1.0_f32, fg),
            );
        }

        if response.has_focus() {
            paint_focus_ring(painter, rect, radius);
        }
    }

    response
}

pub fn play_button(ui: &mut Ui, enabled: bool) -> Response {
    let desired = Vec2::new(224.0, size::H_PLAY);
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, response) = ui.allocate_exact_size(desired, sense);
    let response = if enabled {
        response.on_hover_cursor(CursorIcon::PointingHand)
    } else {
        response.on_hover_cursor(CursorIcon::NotAllowed)
    };

    if ui.is_rect_visible(rect) {
        let hovered = enabled && response.hovered();
        let pressed = enabled && response.is_pointer_button_down_on();
        let (bg, fg, border) = button_palette(ButtonKind::Primary, enabled, hovered, pressed);
        let radius = CornerRadius::same(size::R_CONTROL);
        let painter = ui.painter();

        if enabled {
            painter.rect_filled(
                rect.translate(Vec2::new(0.0, 2.0)),
                radius,
                color::SHADOW_40,
            );
        }
        painter.rect_filled(rect, radius, bg);
        painter.rect_stroke(
            rect,
            radius,
            Stroke::new(1.0_f32, border),
            StrokeKind::Inside,
        );

        let galley = painter.layout_no_wrap("Play".to_owned(), display(18.0), fg);
        let tri_w = 14.0;
        let tri_h = 16.0;
        let gap = 10.0;
        let group_w = tri_w + gap + galley.size().x;
        let start_x = rect.center().x - group_w * 0.5;
        let cy = rect.center().y;

        painter.add(Shape::convex_polygon(
            vec![
                Pos2::new(start_x, cy - tri_h * 0.5),
                Pos2::new(start_x, cy + tri_h * 0.5),
                Pos2::new(start_x + tri_w, cy),
            ],
            fg,
            Stroke::NONE,
        ));
        painter.galley(
            Pos2::new(start_x + tri_w + gap, cy - galley.size().y * 0.5),
            galley,
            fg,
        );

        if response.has_focus() {
            paint_focus_ring(painter, rect, radius);
        }
    }

    response
}

pub fn pill(ui: &mut Ui, tone: Tone, text: &str) -> Response {
    let (fg, bg, border) = tone_colors(tone);
    let dot = tone_dot(tone);
    let galley = ui.painter().layout_no_wrap(text.to_owned(), sans(12.0), fg);
    let pad_x = 12.0;
    let dot_d = 6.0;
    let gap = 6.0;
    let desired = Vec2::new(pad_x * 2.0 + dot_d + gap + galley.size().x, 26.0);
    let (rect, response) = ui.allocate_exact_size(desired, Sense::click());

    if ui.is_rect_visible(rect) {
        let radius = CornerRadius::same(255);
        let painter = ui.painter();
        painter.rect_filled(rect, radius, bg);
        painter.rect_stroke(
            rect,
            radius,
            Stroke::new(1.0_f32, border),
            StrokeKind::Inside,
        );
        painter.circle_filled(
            Pos2::new(rect.left() + pad_x + dot_d * 0.5, rect.center().y),
            dot_d * 0.5,
            dot,
        );
        painter.galley(
            Pos2::new(
                rect.left() + pad_x + dot_d + gap,
                rect.center().y - galley.size().y * 0.5,
            ),
            galley,
            fg,
        );
        if response.has_focus() {
            paint_focus_ring(painter, rect, radius);
        }
    }

    response
}

pub fn dev_pill(ui: &mut Ui, tone: Tone, text: &str) -> Response {
    let (fg, bg, border) = tone_colors(tone);
    let galley = ui.painter().layout_no_wrap(text.to_owned(), mono(10.0), fg);
    let desired = Vec2::new(galley.size().x + 16.0, galley.size().y + 6.0);
    let (rect, response) = ui.allocate_exact_size(desired, Sense::hover());

    if ui.is_rect_visible(rect) {
        let radius = CornerRadius::same(size::R_PILL_SHARP);
        let painter = ui.painter();
        painter.rect_filled(rect, radius, bg);
        painter.rect_stroke(
            rect,
            radius,
            Stroke::new(1.0_f32, border),
            StrokeKind::Inside,
        );
        painter.galley(rect.center() - galley.size() * 0.5, galley, fg);
    }

    response
}

pub fn timing_pill(ui: &mut Ui, badge: TimingBadge) -> Response {
    let (tone, text) = match badge {
        TimingBadge::LiveInGame => (Tone::Warm, "Live in-game"),
        TimingBadge::FrameReset => (Tone::Info, "Frame reset"),
        TimingBadge::NextLaunch => (Tone::Neutral, "Next launch"),
    };
    let (fg, bg, border) = tone_colors(tone);
    let galley = ui.painter().layout_no_wrap(text.to_owned(), sans(11.0), fg);
    let desired = Vec2::new(galley.size().x + 14.0, 20.0);
    let (rect, response) = ui.allocate_exact_size(desired, Sense::hover());

    if ui.is_rect_visible(rect) {
        let radius = CornerRadius::same(255);
        let painter = ui.painter();
        painter.rect_filled(rect, radius, bg);
        painter.rect_stroke(
            rect,
            radius,
            Stroke::new(1.0_f32, border),
            StrokeKind::Inside,
        );
        painter.galley(rect.center() - galley.size() * 0.5, galley, fg);
    }

    response
}

pub fn card<R>(
    ui: &mut Ui,
    border: Option<Tone>,
    hero: bool,
    add: impl FnOnce(&mut Ui) -> R,
) -> InnerResponse<R> {
    let stroke_color = border.map_or(color::OBSIDIAN_700, |t| tone_colors(t).2);
    let radius = if hero { size::R_HERO } else { size::R_CARD };
    let pad = if hero {
        size::CARD_PAD_LG
    } else {
        size::CARD_PAD
    };
    Frame::new()
        .fill(color::OBSIDIAN_800)
        .stroke(Stroke::new(1.0_f32, stroke_color))
        .corner_radius(CornerRadius::same(radius))
        .inner_margin(Margin::same(pad))
        .show(ui, add)
}

pub fn recessed<R>(ui: &mut Ui, add: impl FnOnce(&mut Ui) -> R) -> InnerResponse<R> {
    Frame::new()
        .fill(color::OBSIDIAN_850)
        .stroke(Stroke::new(1.0_f32, color::OBSIDIAN_700))
        .corner_radius(CornerRadius::same(size::R_CONTROL))
        .inner_margin(Margin::same(16))
        .show(ui, add)
}

pub fn eyebrow(ui: &mut Ui, text: &str) {
    ui.label(
        RichText::new(text)
            .font(sans(11.0))
            .color(color::CALCITE_500)
            .strong(),
    );
}

pub fn heading(ui: &mut Ui, size: f32, text: &str) {
    ui.label(
        RichText::new(text)
            .font(display(size))
            .color(color::CALCITE_50)
            .strong(),
    );
}

pub fn body(ui: &mut Ui, text: &str) {
    ui.label(
        RichText::new(text)
            .font(sans(14.0))
            .color(color::CALCITE_300),
    );
}

pub fn segmented<T: PartialEq + Copy>(
    ui: &mut Ui,
    value: &mut T,
    options: &[(T, &str)],
    enabled: bool,
) -> bool {
    let mut changed = false;
    Frame::new()
        .fill(color::OBSIDIAN_850)
        .stroke(Stroke::new(1.0_f32, color::OBSIDIAN_700))
        .corner_radius(CornerRadius::same(size::R_CONTROL))
        .inner_margin(Margin::same(3))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                for &(opt, label) in options {
                    let selected = *value == opt;
                    let galley = ui.painter().layout_no_wrap(
                        label.to_owned(),
                        sans(12.0),
                        color::CALCITE_50,
                    );
                    let desired = Vec2::new((galley.size().x + 22.0).max(52.0), 30.0);
                    let sense = if enabled {
                        Sense::click()
                    } else {
                        Sense::hover()
                    };
                    let (rect, resp) = ui.allocate_exact_size(desired, sense);
                    let resp = if enabled {
                        resp.on_hover_cursor(CursorIcon::PointingHand)
                    } else {
                        resp.on_hover_cursor(CursorIcon::NotAllowed)
                    };

                    if enabled && resp.clicked() && !selected {
                        *value = opt;
                        changed = true;
                    }

                    if ui.is_rect_visible(rect) {
                        let hovered = enabled && resp.hovered();
                        let radius = CornerRadius::same(4);
                        let painter = ui.painter();
                        let (bg, border, fg) = if !enabled {
                            (
                                Color32::TRANSPARENT,
                                Color32::TRANSPARENT,
                                color::CALCITE_700,
                            )
                        } else if selected {
                            (color::VES_900, color::VES_500, color::VES_300)
                        } else if hovered {
                            (color::OBSIDIAN_750, Color32::TRANSPARENT, color::CALCITE_50)
                        } else {
                            (
                                Color32::TRANSPARENT,
                                Color32::TRANSPARENT,
                                color::CALCITE_300,
                            )
                        };

                        if bg != Color32::TRANSPARENT {
                            painter.rect_filled(rect, radius, bg);
                        }
                        if border != Color32::TRANSPARENT {
                            painter.rect_stroke(
                                rect,
                                radius,
                                Stroke::new(1.5_f32, border),
                                StrokeKind::Inside,
                            );
                        }
                        let text_galley = painter.layout_no_wrap(label.to_owned(), sans(12.0), fg);
                        painter.galley(rect.center() - text_galley.size() * 0.5, text_galley, fg);
                        if resp.has_focus() {
                            paint_focus_ring(painter, rect, radius);
                        }
                    }
                }
            });
        });
    changed
}

pub fn profile_segmented<T: PartialEq + Copy>(
    ui: &mut Ui,
    value: &mut T,
    options: &[(T, &str, &str)],
) -> bool {
    let mut changed = false;
    let total_size = Vec2::new(384.0, 76.0);
    let (outer, _) = ui.allocate_exact_size(total_size, Sense::hover());

    if ui.is_rect_visible(outer) {
        let painter = ui.painter();
        painter.rect_filled(
            outer,
            CornerRadius::same(size::R_CONTROL),
            color::OBSIDIAN_850,
        );
        painter.rect_stroke(
            outer,
            CornerRadius::same(size::R_CONTROL),
            Stroke::new(1.0_f32, color::OBSIDIAN_700),
            StrokeKind::Inside,
        );
    }

    if options.is_empty() {
        return false;
    }

    let inner = outer.shrink(4.0);
    let gap = 4.0;
    let count = options.len() as f32;
    let seg_w = (inner.width() - gap * (count - 1.0)) / count;

    for (i, &(opt, title, sub)) in options.iter().enumerate() {
        let left = inner.left() + i as f32 * (seg_w + gap);
        let seg_rect = Rect::from_min_size(
            Pos2::new(left, inner.top()),
            Vec2::new(seg_w, inner.height()),
        );
        let id = ui.id().with(("profile_seg", i));
        let resp = ui
            .interact(seg_rect, id, Sense::click())
            .on_hover_cursor(CursorIcon::PointingHand);
        let selected = *value == opt;
        if resp.clicked() && !selected {
            *value = opt;
            changed = true;
        }

        if ui.is_rect_visible(seg_rect) {
            let hovered = resp.hovered();
            let radius = CornerRadius::same(4);
            let painter = ui.painter();
            let (bg, border, title_fg, sub_fg) = if selected {
                (
                    color::VES_900,
                    color::VES_500,
                    color::CALCITE_50,
                    color::VES_300,
                )
            } else if hovered {
                (
                    color::OBSIDIAN_750,
                    Color32::TRANSPARENT,
                    color::CALCITE_50,
                    color::CALCITE_300,
                )
            } else {
                (
                    Color32::TRANSPARENT,
                    Color32::TRANSPARENT,
                    color::CALCITE_300,
                    color::CALCITE_500,
                )
            };

            if bg != Color32::TRANSPARENT {
                painter.rect_filled(seg_rect, radius, bg);
            }
            if border != Color32::TRANSPARENT {
                painter.rect_stroke(
                    seg_rect,
                    radius,
                    Stroke::new(1.5_f32, border),
                    StrokeKind::Inside,
                );
            }

            let title_g = painter.layout_no_wrap(title.to_owned(), display(15.0), title_fg);
            let sub_g = painter.layout_no_wrap(sub.to_owned(), sans(12.0), sub_fg);
            let total_h = title_g.size().y + 3.0 + sub_g.size().y;
            let top_y = seg_rect.center().y - total_h * 0.5;
            painter.galley(
                Pos2::new(seg_rect.center().x - title_g.size().x * 0.5, top_y),
                title_g.clone(),
                title_fg,
            );
            painter.galley(
                Pos2::new(
                    seg_rect.center().x - sub_g.size().x * 0.5,
                    top_y + title_g.size().y + 3.0,
                ),
                sub_g,
                sub_fg,
            );

            if resp.has_focus() {
                paint_focus_ring(painter, seg_rect, radius);
            }
        }
    }

    changed
}

pub fn toggle(ui: &mut Ui, on: &mut bool, enabled: bool) -> Response {
    let desired = Vec2::new(40.0, 22.0);
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, mut response) = ui.allocate_exact_size(desired, sense);
    response = if enabled {
        response.on_hover_cursor(CursorIcon::PointingHand)
    } else {
        response.on_hover_cursor(CursorIcon::NotAllowed)
    };

    if enabled && response.clicked() {
        *on = !*on;
        response.mark_changed();
    }

    if ui.is_rect_visible(rect) {
        let radius = CornerRadius::same(11);
        let painter = ui.painter();
        let (track, border, knob) = if !enabled {
            (color::OBSIDIAN_850, color::OBSIDIAN_700, color::CALCITE_700)
        } else if *on {
            (color::VES_500, color::VES_400, color::OBSIDIAN_950)
        } else {
            (color::OBSIDIAN_700, color::CALCITE_700, color::CALCITE_300)
        };
        painter.rect_filled(rect, radius, track);
        painter.rect_stroke(
            rect,
            radius,
            Stroke::new(1.0_f32, border),
            StrokeKind::Inside,
        );

        let knob_x = if *on {
            rect.left() + 29.0
        } else {
            rect.left() + 11.0
        };
        painter.circle_filled(Pos2::new(knob_x, rect.center().y), 8.0, knob);

        if response.has_focus() {
            paint_focus_ring(painter, rect, radius);
        }
    }

    response
}

pub fn disclosure(
    ui: &mut Ui,
    open: bool,
    forced_open: bool,
    label_closed: &str,
    label_open: &str,
    summary: &str,
) -> bool {
    let is_open = open || forced_open;
    let width = ui.available_width().max(200.0);
    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, 36.0), Sense::click());
    let response = response.on_hover_cursor(CursorIcon::PointingHand);

    if ui.is_rect_visible(rect) {
        let hovered = response.hovered();
        let radius = if is_open {
            CornerRadius {
                nw: size::R_CONTROL,
                ne: size::R_CONTROL,
                sw: 0,
                se: 0,
            }
        } else {
            CornerRadius::same(size::R_CONTROL)
        };
        let bg = if hovered {
            color::OBSIDIAN_800
        } else {
            color::OBSIDIAN_850
        };
        let border = if hovered || is_open {
            color::CALCITE_700
        } else {
            color::OBSIDIAN_700
        };
        let fg = if hovered {
            color::CALCITE_50
        } else {
            color::CALCITE_300
        };
        let glyph = if is_open { "\u{25BE}" } else { "\u{25B8}" };
        let title = if is_open { label_open } else { label_closed };
        let painter = ui.painter();

        painter.rect_filled(rect, radius, bg);
        painter.rect_stroke(
            rect,
            radius,
            Stroke::new(1.0_f32, border),
            StrokeKind::Inside,
        );

        let left_text = format!("{glyph}  {title}");
        let left_g = painter.layout_no_wrap(left_text, sans(12.5), fg);
        painter.galley(
            Pos2::new(rect.left() + 12.0, rect.center().y - left_g.size().y * 0.5),
            left_g,
            fg,
        );

        if !summary.is_empty() {
            let right_g =
                painter.layout_no_wrap(summary.to_owned(), sans(11.0), color::CALCITE_500);
            painter.galley(
                Pos2::new(
                    rect.right() - 12.0 - right_g.size().x,
                    rect.center().y - right_g.size().y * 0.5,
                ),
                right_g,
                color::CALCITE_500,
            );
        }

        if response.has_focus() {
            paint_focus_ring(painter, rect, radius);
        }
    }

    response.clicked()
}

pub fn kv_row(ui: &mut Ui, key: &str, value: &str, mono_value: bool) {
    let row = ui.horizontal(|ui| {
        ui.label(
            RichText::new(key)
                .font(sans(12.0))
                .color(color::CALCITE_500),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let font = if mono_value { mono(12.0) } else { sans(12.5) };
            ui.label(RichText::new(value).font(font).color(color::CALCITE_50));
        });
    });
    let rect = row.response.rect;
    let y = rect.bottom() + 4.0;
    ui.painter().line_segment(
        [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
        Stroke::new(1.0_f32, color::LINE_08),
    );
    ui.add_space(6.0);
}

pub fn banner(
    ui: &mut Ui,
    tone: Tone,
    title: &str,
    body_text: &str,
    action: Option<&str>,
) -> Option<Response> {
    let (fg, bg, border) = tone_colors(tone);
    let mut action_resp = None;
    // A long text leaves the button its room.
    let action_width = action.map_or(0.0, |label| {
        let label = ui.painter().layout_no_wrap(label.to_owned(), sans(13.5), color::CALCITE_50);
        label.size().x + 28.0 + 16.0
    });
    Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0_f32, border))
        .corner_radius(CornerRadius::same(size::R_CONTROL))
        .inner_margin(Margin::symmetric(16, 12))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.set_max_width((ui.available_width() - action_width).max(0.0));
                    ui.label(RichText::new(title).font(sans(13.0)).color(fg).strong());
                    if !body_text.is_empty() {
                        ui.label(
                            RichText::new(body_text)
                                .font(sans(13.0))
                                .color(color::CALCITE_300),
                        );
                    }
                });
                if let Some(action_label) = action {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        action_resp = Some(button(
                            ui,
                            ButtonKind::Secondary,
                            action_label,
                            Vec2::new(0.0, size::H_SM),
                            true,
                        ));
                    });
                }
            });
        });
    action_resp
}

fn pill_half_height(inner: Rect, r: f32, x: f32) -> f32 {
    let left_cap = inner.left() + r;
    let right_cap = inner.right() - r;
    let dx = if x < left_cap {
        left_cap - x
    } else if x > right_cap {
        x - right_cap
    } else {
        0.0
    };
    (r * r - dx * dx).max(0.0).sqrt()
}

fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let mix = |u: u8, v: u8| -> u8 { (u as f32 + (v as f32 - u as f32) * t).round() as u8 };
    Color32::from_rgba_unmultiplied(
        mix(a.r(), b.r()),
        mix(a.g(), b.g()),
        mix(a.b(), b.b()),
        mix(a.a(), b.a()),
    )
}

fn pill_x_stops(inner: Rect, r: f32, x0: f32, x1: f32) -> Vec<f32> {
    let lo = x0.max(inner.left());
    let hi = x1.min(inner.right());
    if hi <= lo {
        return Vec::new();
    }
    let mut xs = Vec::with_capacity(20);
    xs.push(lo);
    xs.push(hi);
    const CAP_STEPS: usize = 8;
    for i in 1..=CAP_STEPS {
        let frac = i as f32 / CAP_STEPS as f32;
        let lx = inner.left() + r * frac;
        if lx > lo && lx < hi {
            xs.push(lx);
        }
        let rx = inner.right() - r * frac;
        if rx > lo && rx < hi {
            xs.push(rx);
        }
    }
    xs.sort_by(|a, b| a.total_cmp(b));
    xs.dedup_by(|a, b| (*a - *b).abs() < 1e-3);
    xs
}

fn pill_band_mesh(
    inner: Rect,
    r: f32,
    x0: f32,
    x1: f32,
    y_span: impl Fn(f32, f32, f32) -> Option<(f32, f32)>,
    color_at: impl Fn(f32) -> Color32,
) -> Option<Mesh> {
    pill_strip_mesh(inner, r, pill_x_stops(inner, r, x0, x1), y_span, color_at)
}

fn pill_strip_mesh(
    inner: Rect,
    r: f32,
    xs: Vec<f32>,
    y_span: impl Fn(f32, f32, f32) -> Option<(f32, f32)>,
    color_at: impl Fn(f32) -> Color32,
) -> Option<Mesh> {
    if xs.len() < 2 {
        return None;
    }
    let cy = inner.center().y;
    let mut mesh = Mesh::default();
    let mut prev: Option<(u32, u32)> = None;
    for x in xs {
        let half = pill_half_height(inner, r, x);
        let top = cy - half;
        let bot = cy + half;
        if let Some((y0, y1)) = y_span(x, top, bot) {
            let c = color_at(x);
            let idx = mesh.vertices.len() as u32;
            mesh.colored_vertex(Pos2::new(x, y0), c);
            mesh.colored_vertex(Pos2::new(x, y1), c);
            if let Some((pt, pb)) = prev {
                mesh.add_triangle(pt, idx, idx + 1);
                mesh.add_triangle(pt, idx + 1, pb);
            }
            prev = Some((idx, idx + 1));
        } else {
            prev = None;
        }
    }
    (!mesh.indices.is_empty()).then_some(mesh)
}

const SHIMMER_PERIOD_S: f64 = 1.8;

fn shimmer_band_w(inner: Rect) -> f32 {
    (inner.width() * 0.3).clamp(40.0, 180.0)
}

fn shimmer_center(inner: Rect, band_w: f32, t: f64) -> f32 {
    let phase = if t.is_finite() {
        (t / SHIMMER_PERIOD_S).rem_euclid(1.0) as f32
    } else {
        0.0
    };
    let eased = phase * phase * (3.0 - 2.0 * phase);
    inner.left() - band_w * 0.5 + eased * (inner.width() + band_w)
}

fn shimmer_mesh(
    inner: Rect,
    r: f32,
    clip_right: f32,
    center_x: f32,
    band_w: f32,
    peak: Color32,
) -> Option<Mesh> {
    const SOFT_STEPS: usize = 16;
    if !center_x.is_finite() || !band_w.is_finite() || band_w <= 0.0 || !clip_right.is_finite() {
        return None;
    }
    let right = clip_right.min(inner.right());
    let half_w = band_w * 0.5;
    let lo = center_x - half_w;
    let hi = center_x + half_w;
    if hi <= inner.left() || lo >= right {
        return None;
    }
    let mut xs = pill_x_stops(inner, r, lo, hi.min(right));
    for i in 0..=SOFT_STEPS {
        let x = lo + band_w * (i as f32 / SOFT_STEPS as f32);
        xs.push(x.clamp(inner.left(), right));
    }
    xs.sort_by(|a, b| a.total_cmp(b));
    xs.dedup_by(|a, b| (*a - *b).abs() < 1e-3);
    pill_strip_mesh(
        inner,
        r,
        xs,
        |_, top, bot| (bot > top).then_some((top, bot)),
        |x| {
            let dist = ((x - center_x).abs() / half_w).clamp(0.0, 1.0);
            let alpha = if dist >= 1.0 {
                0
            } else {
                let w = 0.5 + 0.5 * (std::f32::consts::PI * dist).cos();
                (f32::from(peak.a()) * w).round() as u8
            };
            Color32::from_rgba_unmultiplied(peak.r(), peak.g(), peak.b(), alpha)
        },
    )
}

pub fn progress_bar(ui: &mut Ui, fraction: Option<f32>, width: f32, tone: Tone) -> Response {
    progress_bar_sized(ui, fraction, width, size::PROGRESS_H, tone)
}

pub fn progress_bar_sized(
    ui: &mut Ui,
    fraction: Option<f32>,
    width: f32,
    height: f32,
    tone: Tone,
) -> Response {
    let h = height.max(6.0);
    let (rect, response) = ui.allocate_exact_size(Vec2::new(width.max(40.0), h), Sense::hover());

    if ui.is_rect_visible(rect) {
        let r_u8 = (h * 0.5).floor().clamp(3.0, 255.0) as u8;
        let radius = CornerRadius::same(r_u8);
        let painter = ui.painter();
        painter.rect_filled(rect, radius, color::OBSIDIAN_950);

        let (left_c, right_c) = match tone {
            Tone::Error => (color::OXIDE_400, color::OXIDE_400),
            Tone::Warning => (color::MAGMA_400, color::MAGMA_300),
            Tone::Neutral => (color::CALCITE_500, color::CALCITE_300),
            _ => (color::VES_500, color::VES_400),
        };

        let inner = rect.shrink(1.0);
        let cap_r = (inner.height() * 0.5).min(f32::from(r_u8.saturating_sub(1)));
        let inner_r = CornerRadius::same(r_u8.saturating_sub(1));
        match fraction {
            Some(f) => {
                let frac = if f.is_finite() {
                    f.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let fill_w = inner.width() * frac;
                if fill_w > 0.5 {
                    let fill_right = inner.left() + fill_w;
                    let inv_w = inner.width().max(1.0).recip();
                    if let Some(mesh) = pill_band_mesh(
                        inner,
                        cap_r,
                        inner.left(),
                        fill_right,
                        |_, top, bot| (bot > top).then_some((top, bot)),
                        |x| lerp_color(left_c, right_c, (x - inner.left()) * inv_w),
                    ) {
                        painter.add(Shape::mesh(mesh));
                    }
                    if tone == Tone::Compiling && frac > 0.0 && frac < 1.0 {
                        let fill_rect =
                            Rect::from_min_max(inner.min, Pos2::new(fill_right, inner.bottom()));
                        let band_w = (fill_w * 0.45).clamp(28.0, 140.0);
                        let center_x =
                            shimmer_center(fill_rect, band_w, ui.input(|i| i.time));
                        let peak = Color32::from_rgba_unmultiplied(
                            color::VES_300.r(),
                            color::VES_300.g(),
                            color::VES_300.b(),
                            120,
                        );
                        if let Some(shimmer) =
                            shimmer_mesh(inner, cap_r, fill_right, center_x, band_w, peak)
                        {
                            painter.add(Shape::mesh(shimmer));
                        }
                    }
                }
            }
            None => {
                let (track, peak_rgb) = match tone {
                    Tone::Error => (color::OXIDE_900, color::OXIDE_400),
                    Tone::Warning => (color::VES_900, color::MAGMA_400),
                    _ => (color::VES_900, color::VES_400),
                };
                painter.rect_filled(inner, inner_r, track);
                let peak = Color32::from_rgba_unmultiplied(peak_rgb.r(), peak_rgb.g(), peak_rgb.b(), 200);
                let band_w = shimmer_band_w(inner);
                let center_x = if tone == Tone::Compiling {
                    shimmer_center(inner, band_w, ui.input(|i| i.time))
                } else {
                    inner.center().x
                };
                if let Some(shimmer) =
                    shimmer_mesh(inner, cap_r, inner.right(), center_x, band_w, peak)
                {
                    painter.add(Shape::mesh(shimmer));
                }
            }
        }

        painter.rect_stroke(
            rect,
            radius,
            Stroke::new(1.0_f32, color::OBSIDIAN_700),
            StrokeKind::Inside,
        );
    }

    response
}

pub fn select(ui: &mut Ui, id: &str, current: &str, options: &[&str]) -> Option<usize> {
    let mut picked = None;
    ComboBox::from_id_salt(id)
        .height(240.0)
        .width(220.0)
        .selected_text(
            RichText::new(current)
                .font(sans(13.0))
                .color(color::CALCITE_50),
        )
        .show_ui(ui, |ui| {
            for (idx, &opt) in options.iter().enumerate() {
                let selected = opt == current;
                if ui
                    .selectable_label(
                        selected,
                        RichText::new(opt).font(sans(13.0)).color(if selected {
                            color::VES_300
                        } else {
                            color::CALCITE_50
                        }),
                    )
                    .clicked()
                {
                    picked = Some(idx);
                }
            }
        });
    picked
}

pub fn fmt_ms(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.2} ms")
    } else {
        "\u{2014}".to_owned()
    }
}

pub fn fmt_mib(mb: u64) -> String {
    let digits = mb.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3 + 4);
    let len = digits.len();
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (len - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out.push_str(" MiB");
    out
}

fn collect_from_shape(shape: &Shape, out: &mut Vec<String>) {
    match shape {
        Shape::Text(text) => out.push(text.galley.text().to_owned()),
        Shape::Vec(children) => {
            for child in children {
                collect_from_shape(child, out);
            }
        }
        _ => {}
    }
}

pub fn collect_text(output: &egui::FullOutput) -> Vec<String> {
    let mut out = Vec::new();
    for clipped in &output.shapes {
        collect_from_shape(&clipped.shape, &mut out);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fmt_mib_adds_commas() {
        assert_eq!(fmt_mib(0), "0 MiB");
        assert_eq!(fmt_mib(512), "512 MiB");
        assert_eq!(fmt_mib(1024), "1,024 MiB");
        assert_eq!(fmt_mib(12288), "12,288 MiB");
        assert_eq!(fmt_mib(1_048_576), "1,048,576 MiB");
    }

    #[test]
    fn fmt_ms_handles_non_finite() {
        assert_eq!(fmt_ms(16.666), "16.67 ms");
        assert_eq!(fmt_ms(f64::NAN), "\u{2014}");
        assert_eq!(fmt_ms(f64::INFINITY), "\u{2014}");
    }

    #[test]
    fn tone_colors_match_design_tokens() {
        assert_eq!(
            tone_colors(Tone::Warm),
            (color::VES_300, color::VES_900, color::VES_500)
        );
        assert_eq!(
            tone_colors(Tone::Compiling),
            (color::MAGMA_300, color::MAGMA_900, color::MAGMA_400)
        );
        assert_eq!(
            tone_colors(Tone::Warning),
            (color::MAGMA_300, color::MAGMA_900, color::MAGMA_500)
        );
        assert_eq!(
            tone_colors(Tone::Error),
            (color::OXIDE_300, color::OXIDE_900, color::OXIDE_400)
        );
        assert_eq!(
            tone_colors(Tone::Info),
            (color::QUARTZ_300, color::QUARTZ_900, color::QUARTZ_400)
        );
        assert_eq!(
            tone_colors(Tone::Neutral),
            (color::CALCITE_300, color::OBSIDIAN_850, color::OBSIDIAN_700)
        );
    }

    #[test]
    fn collect_text_reads_rendered_widgets() {
        let ctx = egui::Context::default();
        install(&ctx);
        let output = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                eyebrow(ui, "STEP 1 OF 2");
                heading(ui, 24.0, "Vesuvite");
                body(ui, "Ready to launch");
                let _ = play_button(ui, true);
                let _ = pill(ui, Tone::Warm, "Shaders Ready");
            });
        });
        let texts = collect_text(&output);
        let joined = texts.join("\n");
        assert!(joined.contains("STEP 1 OF 2"));
        assert!(joined.contains("Vesuvite"));
        assert!(joined.contains("Ready to launch"));
        assert!(joined.contains("Play"));
        assert!(joined.contains("Shaders Ready"));
    }

    #[test]
    fn progress_bar_vertices_stay_inside_rounded_pill() {
        let inner = Rect::from_min_size(Pos2::new(10.0, 20.0), Vec2::new(400.0, 12.0));
        let r = 6.0_f32;
        let assert_in_pill = |mesh: &Mesh, label: &str| {
            let cy = inner.center().y;
            for v in &mesh.vertices {
                assert!(
                    v.pos.x >= inner.left() - 1e-3 && v.pos.x <= inner.right() + 1e-3,
                    "{label}: x={} outside [{}, {}]",
                    v.pos.x,
                    inner.left(),
                    inner.right()
                );
                let max_half = pill_half_height(inner, r, v.pos.x);
                let dy = (v.pos.y - cy).abs();
                assert!(
                    dy <= max_half + 1e-3,
                    "{label}: vertex ({}, {}) overflows pill cap (dy={dy} > {max_half})",
                    v.pos.x,
                    v.pos.y
                );
            }
        };

        for frac in [0.005_f32, 0.01, 0.02, 0.5, 1.0] {
            let fill_right = inner.left() + inner.width() * frac;
            let fill = pill_band_mesh(
                inner,
                r,
                inner.left(),
                fill_right,
                |_, top, bot| (bot > top).then_some((top, bot)),
                |_| color::VES_500,
            )
            .expect("fill mesh");
            assert_in_pill(&fill, &format!("fill {frac}"));
        }

        let band_w = shimmer_band_w(inner);
        for center in [
            inner.left() - band_w,
            inner.left() - band_w * 0.5,
            inner.left(),
            inner.center().x,
            inner.right(),
            inner.right() + band_w * 0.5,
        ] {
            if let Some(shimmer) =
                shimmer_mesh(inner, r, inner.right(), center, band_w, color::VES_400)
            {
                assert_in_pill(&shimmer, &format!("shimmer@{center}"));
            }
        }
    }

    #[test]
    fn determinate_shimmer_stays_inside_pill_and_fill_right() {
        let inner = Rect::from_min_size(Pos2::new(10.0, 20.0), Vec2::new(774.0, 12.0));
        let r = 6.0_f32;
        let cy = inner.center().y;
        let peak = Color32::from_rgba_unmultiplied(
            color::VES_300.r(),
            color::VES_300.g(),
            color::VES_300.b(),
            120,
        );
        for frac in [0.05_f32, 0.25, 0.5, 0.95] {
            let fill_w = inner.width() * frac;
            let fill_right = inner.left() + fill_w;
            let fill_rect = Rect::from_min_max(inner.min, Pos2::new(fill_right, inner.bottom()));
            let band_w = (fill_w * 0.45).clamp(28.0, 140.0);
            let mut painted = 0;
            for k in 0..120 {
                let t = SHIMMER_PERIOD_S * f64::from(k) / 120.0;
                let center = shimmer_center(fill_rect, band_w, t);
                let Some(mesh) = shimmer_mesh(inner, r, fill_right, center, band_w, peak) else {
                    continue;
                };
                painted += 1;
                for v in &mesh.vertices {
                    assert!(
                        v.pos.x >= inner.left() - 1e-3 && v.pos.x <= fill_right + 1e-3,
                        "frac {frac} t={t}: x={} outside [{}, {fill_right}]",
                        v.pos.x,
                        inner.left()
                    );
                    let max_half = pill_half_height(inner, r, v.pos.x);
                    assert!(
                        (v.pos.y - cy).abs() <= max_half + 1e-3,
                        "frac {frac} t={t}: vertex ({}, {}) leaks outside pill",
                        v.pos.x,
                        v.pos.y
                    );
                }
            }
            assert!(painted > 0, "frac {frac}: shimmer never painted");
        }
    }

    #[test]
    fn indeterminate_shimmer_stays_inside_pill() {
        for width in [40.0_f32, 320.0, 774.0] {
            for height in [6.0_f32, 14.0] {
                let rect = Rect::from_min_size(Pos2::new(10.0, 20.0), Vec2::new(width, height));
                let r_u8 = (height * 0.5).floor().clamp(3.0, 255.0) as u8;
                let inner = rect.shrink(1.0);
                let cap_r = (inner.height() * 0.5).min(f32::from(r_u8.saturating_sub(1)));
                let band_w = shimmer_band_w(inner);
                let cy = inner.center().y;
                let steps = 180;
                let mut painted = 0;
                for k in 0..steps {
                    let t = SHIMMER_PERIOD_S * f64::from(k) / f64::from(steps);
                    let center = shimmer_center(inner, band_w, t);
                    let Some(mesh) =
                        shimmer_mesh(inner, cap_r, inner.right(), center, band_w, color::VES_400)
                    else {
                        continue;
                    };
                    painted += 1;
                    for v in &mesh.vertices {
                        let max_half = pill_half_height(inner, cap_r, v.pos.x);
                        assert!(
                            v.pos.x >= inner.left() - 1e-3 && v.pos.x <= inner.right() + 1e-3,
                            "{width}x{height} t={t}: x={} outside pill span",
                            v.pos.x
                        );
                        assert!(
                            (v.pos.y - cy).abs() <= max_half + 1e-3,
                            "{width}x{height} t={t}: vertex ({}, {}) leaks outside pill (max_half={max_half})",
                            v.pos.x,
                            v.pos.y
                        );
                    }
                }
                assert!(painted > 0, "{width}x{height}: shimmer never painted");
            }
        }
    }

    #[test]
    fn shimmer_is_soft_gradient() {
        let inner = Rect::from_min_size(Pos2::new(10.0, 20.0), Vec2::new(774.0, 12.0));
        let r = 6.0_f32;
        let band_w = shimmer_band_w(inner);
        let center = inner.center().x;
        let peak = Color32::from_rgba_unmultiplied(0x72, 0xC8, 0x80, 200);
        let mesh =
            shimmer_mesh(inner, r, inner.right(), center, band_w, peak).expect("shimmer mesh");
        let mut stops: Vec<(f32, u8)> = mesh.vertices.iter().map(|v| (v.pos.x, v.color.a())).collect();
        stops.sort_by(|a, b| a.0.total_cmp(&b.0));
        stops.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-3);
        let half = band_w * 0.5;
        let interior = stops
            .iter()
            .filter(|(x, _)| *x > center - half + 1e-3 && *x < center + half - 1e-3)
            .count();
        assert!(interior >= 8, "only {interior} interior stops");
        let (peak_x, peak_a) = stops
            .iter()
            .copied()
            .max_by_key(|&(_, a)| a)
            .expect("stops");
        assert!((peak_x - center).abs() < 1.0, "alpha peak at {peak_x}, expected {center}");
        assert!(peak_a >= 190, "peak alpha {peak_a}");
        let (first_x, first_a) = stops[0];
        let (last_x, last_a) = stops[stops.len() - 1];
        assert!((first_x - (center - half)).abs() < 1e-3 && first_a == 0, "left edge {first_x}/{first_a}");
        assert!((last_x - (center + half)).abs() < 1e-3 && last_a == 0, "right edge {last_x}/{last_a}");
        let mut prev_a = 0;
        for &(x, a) in stops.iter().filter(|(x, _)| *x <= center + 1e-3) {
            assert!(a >= prev_a, "alpha not rising toward center at x={x}");
            prev_a = a;
        }
    }

    #[test]
    fn shimmer_center_sweeps_monotonically_within_period() {
        let inner = Rect::from_min_size(Pos2::new(10.0, 20.0), Vec2::new(400.0, 12.0));
        let band_w = shimmer_band_w(inner);
        let samples = 64;
        let mut prev = f32::NEG_INFINITY;
        for k in 0..samples {
            let t = SHIMMER_PERIOD_S * f64::from(k) / f64::from(samples);
            let c = shimmer_center(inner, band_w, t);
            assert!(c > prev, "center not increasing at t={t}: {c} <= {prev}");
            prev = c;
        }
        assert!((shimmer_center(inner, band_w, 0.0) - (inner.left() - band_w * 0.5)).abs() < 1e-3);
        assert!(prev < inner.right() + band_w * 0.5);
    }

    #[test]
    fn compiling_progress_bar_never_requests_repaint_and_guards_non_finite() {
        let ctx = egui::Context::default();
        install(&ctx);
        for warmup in 0..2 {
            let _ = ctx.run(
                egui::RawInput {
                    time: Some(warmup as f64),
                    ..Default::default()
                },
                |ctx| {
                    egui::CentralPanel::default().show(ctx, |_| {});
                },
            );
        }
        for (idx, fraction) in [Some(0.45_f32), None, Some(f32::NAN), Some(f32::INFINITY)]
            .into_iter()
            .enumerate()
        {
            let input = egui::RawInput {
                time: Some(2.0 + idx as f64),
                ..Default::default()
            };
            let full_output = ctx.run(input, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    let _ = progress_bar(ui, fraction, 320.0, Tone::Compiling);
                });
            });
            let repaint_delay = full_output.viewport_output[&egui::ViewportId::ROOT].repaint_delay;
            assert_eq!(
                repaint_delay,
                std::time::Duration::MAX,
                "progress_bar({fraction:?}) must never schedule a repaint"
            );
            let clipped = ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
            for prim in &clipped {
                if let egui::epaint::Primitive::Mesh(mesh) = &prim.primitive {
                    for v in &mesh.vertices {
                        assert!(
                            v.pos.x.is_finite() && v.pos.y.is_finite(),
                            "non-finite vertex {:?} for fraction={fraction:?}",
                            v.pos
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn timing_pill_renders_all_badges_with_finite_geometry() {
        assert_eq!(size::RAIL_W, 184.0);
        let ctx = egui::Context::default();
        install(&ctx);
        let full_output = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                for badge in [
                    TimingBadge::LiveInGame,
                    TimingBadge::FrameReset,
                    TimingBadge::NextLaunch,
                ] {
                    let resp = timing_pill(ui, badge);
                    assert!(resp.rect.width() > 20.0 && resp.rect.height() == 20.0);
                }
            });
        });
        let clipped = ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
        assert!(!clipped.is_empty());
        for prim in &clipped {
            if let egui::epaint::Primitive::Mesh(mesh) = &prim.primitive {
                for v in &mesh.vertices {
                    assert!(v.pos.x.is_finite() && v.pos.y.is_finite());
                }
            }
        }
    }
}
