//! Vesuvite design system color, typography, spacing, radius, shadow, and brand-mark tokens locked to figma-tokens.json.

/// Straight sRGB RGBA color; premultiplied at fill time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Rgba(pub [u8; 4]);

impl Rgba {
    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self([r, g, b, a])
    }

    /// Opaque color from 0xRRGGBB.
    pub const fn hex(rgb: u32) -> Self {
        Self([((rgb >> 16) & 0xFF) as u8, ((rgb >> 8) & 0xFF) as u8, (rgb & 0xFF) as u8, 255])
    }

    /// Translucent color from 0xRRGGBBAA.
    pub const fn hex_alpha(rgba: u32) -> Self {
        Self([
            ((rgba >> 24) & 0xFF) as u8,
            ((rgba >> 16) & 0xFF) as u8,
            ((rgba >> 8) & 0xFF) as u8,
            (rgba & 0xFF) as u8,
        ])
    }

    pub const fn alpha(self, a: u8) -> Self {
        Self([self.0[0], self.0[1], self.0[2], a])
    }

    pub const fn rgb(self) -> [u8; 3] {
        [self.0[0], self.0[1], self.0[2]]
    }

    pub fn scale_alpha(self, factor: f32) -> Self {
        let a = (f32::from(self.0[3]) * factor).round().clamp(0.0, 255.0) as u8;
        self.alpha(a)
    }

    /// Premultiplied RGBA guaranteed to uphold r,g,b <= a.
    pub const fn premul(self) -> [u8; 4] {
        let a = self.0[3] as u16;
        let r = ((self.0[0] as u16 * a + 127) / 255) as u8;
        let g = ((self.0[1] as u16 * a + 127) / 255) as u8;
        let b = ((self.0[2] as u16 * a + 127) / 255) as u8;
        [r, g, b, self.0[3]]
    }
}

pub const OBSIDIAN_950: Rgba = Rgba::hex(0x090B0C);
pub const OBSIDIAN_900: Rgba = Rgba::hex(0x0E1113);
pub const OBSIDIAN_850: Rgba = Rgba::hex(0x14181B);
pub const OBSIDIAN_800: Rgba = Rgba::hex(0x1B2125);
pub const OBSIDIAN_750: Rgba = Rgba::hex(0x232A2F);
pub const OBSIDIAN_700: Rgba = Rgba::hex(0x2D363C);

pub const VES_300: Rgba = Rgba::hex(0x9CE0A6);
pub const VES_400: Rgba = Rgba::hex(0x72C880);
pub const VES_500: Rgba = Rgba::hex(0x4DA862);
pub const VES_600: Rgba = Rgba::hex(0x378349);
pub const VES_900: Rgba = Rgba::hex(0x152B1C);

pub const MAGMA_300: Rgba = Rgba::hex(0xF0BC6D);
pub const MAGMA_400: Rgba = Rgba::hex(0xE29D3E);
pub const MAGMA_500: Rgba = Rgba::hex(0xC47A1E);
pub const MAGMA_900: Rgba = Rgba::hex(0x2D2010);

pub const OXIDE_300: Rgba = Rgba::hex(0xF08A7B);
pub const OXIDE_400: Rgba = Rgba::hex(0xDE5D4C);
pub const OXIDE_500: Rgba = Rgba::hex(0xB83D2E);
pub const OXIDE_900: Rgba = Rgba::hex(0x2E1512);

pub const QUARTZ_300: Rgba = Rgba::hex(0x8BC4D9);
pub const QUARTZ_400: Rgba = Rgba::hex(0x5BA3BE);
pub const QUARTZ_900: Rgba = Rgba::hex(0x12242C);

pub const CALCITE_50: Rgba = Rgba::hex(0xF1EFE9);
pub const CALCITE_300: Rgba = Rgba::hex(0xB4BBB8);
pub const CALCITE_500: Rgba = Rgba::hex(0x76807E);
pub const CALCITE_700: Rgba = Rgba::hex(0x4A5352);

pub const HUD_CARD_BG: Rgba = Rgba::hex_alpha(0x0E1113E0);
pub const HUD_PILL_BG: Rgba = Rgba::hex_alpha(0x0E1113CC);
pub const HUD_SMALL_BG: Rgba = Rgba::hex_alpha(0x0E111399);
pub const RIM_14: Rgba = Rgba::hex_alpha(0xF1EFE924);
pub const RIM_08: Rgba = Rgba::hex_alpha(0xF1EFE914);
pub const TINT_12: Rgba = Rgba::hex_alpha(0x4DA8621F);
pub const FOCUS_40: Rgba = Rgba::hex_alpha(0x72C88066);
pub const SCRIM_80: Rgba = Rgba::hex_alpha(0x090B0CCC);

/// Drop-shadow specification drawn inside a surface's padding margin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shadow {
    pub color: Rgba,
    pub dy: f32,
    pub blur: f32,
}

pub const SHADOW_HUD: Shadow = Shadow { color: Rgba::hex_alpha(0x090B0CB3), dy: 6.0, blur: 18.0 };
pub const SHADOW_LG: Shadow = Shadow { color: Rgba::hex_alpha(0x090B0CCC), dy: 16.0, blur: 40.0 };

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Face {
    Sans,
    Mono,
    Display,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum Weight {
    Regular = 400,
    Medium = 500,
    SemiBold = 600,
    Bold = 700,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TypeStyle {
    pub face: Face,
    pub px: f32,
    pub weight: Weight,
    pub line: f32,
    pub tracking: f32,
}

pub const H3: TypeStyle = TypeStyle { face: Face::Display, px: 16.0, weight: Weight::SemiBold, line: 1.25, tracking: 0.4 };
pub const BODY: TypeStyle = TypeStyle { face: Face::Sans, px: 14.0, weight: Weight::Regular, line: 1.45, tracking: 0.0 };
pub const BODY_SM: TypeStyle = TypeStyle { face: Face::Sans, px: 12.0, weight: Weight::Regular, line: 1.45, tracking: 0.0 };
pub const BODY_SM_SEMI: TypeStyle = TypeStyle { face: Face::Sans, px: 12.0, weight: Weight::SemiBold, line: 1.45, tracking: 0.0 };
pub const ROW: TypeStyle = TypeStyle { face: Face::Sans, px: 13.0, weight: Weight::Regular, line: 1.35, tracking: 0.0 };
pub const ROW_VALUE: TypeStyle = TypeStyle { face: Face::Sans, px: 13.0, weight: Weight::Medium, line: 1.35, tracking: 0.0 };
pub const LABEL: TypeStyle = TypeStyle { face: Face::Sans, px: 11.0, weight: Weight::SemiBold, line: 1.0, tracking: 1.2 };
pub const MICRO: TypeStyle = TypeStyle { face: Face::Mono, px: 10.0, weight: Weight::SemiBold, line: 1.0, tracking: 0.8 };
pub const MONO_METRIC: TypeStyle = TypeStyle { face: Face::Mono, px: 20.0, weight: Weight::SemiBold, line: 1.0, tracking: -0.4 };
pub const MONO_CODE: TypeStyle = TypeStyle { face: Face::Mono, px: 12.0, weight: Weight::SemiBold, line: 1.25, tracking: 0.0 };
pub const HUD_PILL: TypeStyle = TypeStyle { face: Face::Mono, px: 13.0, weight: Weight::SemiBold, line: 1.0, tracking: 0.0 };

pub const RADIUS_XS: f32 = 2.0;
pub const RADIUS_SM: f32 = 4.0;
pub const RADIUS_MD: f32 = 6.0;
pub const RADIUS_LG: f32 = 10.0;
pub const RADIUS_XL: f32 = 14.0;
pub const RADIUS_PILL: f32 = 9999.0;

pub const BORDER_HAIRLINE: f32 = 1.0;
pub const BORDER_DEFAULT: f32 = 1.5;
pub const BORDER_FOCUS: f32 = 2.0;
pub const BORDER_ACCENT: f32 = 3.0;

pub const SPACE_2: f32 = 2.0;
pub const SPACE_4: f32 = 4.0;
pub const SPACE_6: f32 = 6.0;
pub const SPACE_8: f32 = 8.0;
pub const SPACE_12: f32 = 12.0;
pub const SPACE_16: f32 = 16.0;
pub const SPACE_20: f32 = 20.0;
pub const SPACE_24: f32 = 24.0;
pub const SPACE_32: f32 = 32.0;
pub const SPACE_40: f32 = 40.0;
pub const SPACE_48: f32 = 48.0;
pub const SPACE_64: f32 = 64.0;

/// Reference artboard frame height in design pixels.
pub const REF_H: f32 = 900.0;

/// Canonical 32x32 viewBox size for the Vesuvite tetragonal prism brand mark.
pub const PRISM_VIEWBOX: f32 = 32.0;

/// Outer octagon of the monochrome prism mark in clockwise winding (32x32 viewBox).
pub const PRISM_MONO_OUTER: &[(f32, f32)] = &[
    (13.0, 2.0),
    (19.0, 2.0),
    (27.0, 10.0),
    (27.0, 22.0),
    (19.0, 30.0),
    (13.0, 30.0),
    (5.0, 22.0),
    (5.0, 10.0),
];

/// Inner cutout of the monochrome prism mark in counter-clockwise winding for nonzero fill (32x32 viewBox).
pub const PRISM_MONO_INNER: &[(f32, f32)] = &[
    (14.0, 5.0),
    (8.0, 11.0),
    (8.0, 21.0),
    (14.0, 27.0),
    (18.0, 27.0),
    (24.0, 21.0),
    (24.0, 11.0),
    (18.0, 5.0),
];

/// Central V-incision of the monochrome prism mark (32x32 viewBox).
pub const PRISM_MONO_V: &[(f32, f32)] = &[
    (11.5, 12.0),
    (16.0, 22.0),
    (20.5, 12.0),
    (17.9, 12.0),
    (16.0, 16.6),
    (14.1, 12.0),
];

/// Full-color faceted prism polygons and token fills (32x32 viewBox).
pub const PRISM_FACETS: &[(&[(f32, f32)], Rgba)] = &[
    (&[(13.0, 2.0), (16.0, 7.0), (9.0, 12.0), (5.0, 10.0)], VES_300),
    (&[(19.0, 2.0), (27.0, 10.0), (23.0, 12.0), (16.0, 7.0)], VES_400),
    (&[(13.0, 2.0), (19.0, 2.0), (16.0, 7.0)], VES_300),
    (&[(5.0, 10.0), (9.0, 12.0), (9.0, 20.0), (5.0, 22.0)], VES_500),
    (&[(27.0, 10.0), (23.0, 12.0), (23.0, 20.0), (27.0, 22.0)], VES_600),
    (&[(5.0, 22.0), (9.0, 20.0), (16.0, 25.0), (13.0, 30.0)], VES_600),
    (&[(27.0, 22.0), (19.0, 30.0), (16.0, 25.0), (23.0, 20.0)], VES_900),
    (&[(13.0, 30.0), (19.0, 30.0), (16.0, 25.0)], VES_600),
    (&[(16.0, 7.0), (23.0, 12.0), (23.0, 20.0), (16.0, 25.0), (9.0, 20.0), (9.0, 12.0)], OBSIDIAN_900),
    (&[(11.5, 12.5), (16.0, 21.5), (20.5, 12.5), (18.25, 12.5), (16.0, 17.25), (13.75, 12.5)], VES_300),
];
