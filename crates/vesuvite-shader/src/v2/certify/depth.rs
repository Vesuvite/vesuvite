//! When a pixel program's depth and stencil tests run, read from the console's `DB_SHADER_CONTROL` and planned as SPIR-V modes.
use crate::HwStage;

const Z_EXPORT_ENABLE: u32 = 1;
const MASK_EXPORT_ENABLE: u32 = 1 << 8;
const EXEC_ON_HIER_FAIL: u32 = 1 << 9;
const DEPTH_BEFORE_SHADER: u32 = 1 << 12;
const CONSERVATIVE_Z_EXPORT_SHIFT: u32 = 13;
const PRE_SHADER_DEPTH_COVERAGE_ENABLE: u32 = 1 << 23;

/// The raw GFX10.3 `DB_SHADER_CONTROL` of a pixel program; zero for every other stage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DbShaderControl(pub u32);

impl DbShaderControl {
    const fn has(self, bits: u32) -> bool {
        self.0 & bits != 0
    }

    /// The tests and their writes come before the program: a kill or a depth export cannot change them, hidden pixels never run.
    pub const fn depth_before_shader(self) -> bool {
        self.has(DEPTH_BEFORE_SHADER)
    }
}

/// What the entry declares about its depth tests; the directions compare values, so they hold for any depth compare, reversed Z included.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DepthMode {
    /// As if after the program, with no promise about an exported depth.
    #[default]
    Late,
    /// `EarlyFragmentTests`.
    Early,
    /// `DepthLess`: an exported depth is at most the rasterized one (`EXPORT_LESS_THAN_Z`).
    Less,
    /// `DepthGreater`: an exported depth is at least the rasterized one (`EXPORT_GREATER_THAN_Z`).
    Greater,
}

/// Why the console's depth state is not declared to the host, which then tests late.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DepthUndeclared {
    /// The quad-mask variant demotes uncovered pixels in the program; an early test would already have written their depth.
    QuadMask,
    /// An early test beside an exported coverage mask.
    MaskExport,
    /// An early test whose coverage input counts only the samples that passed.
    PostDepthCoverage,
    /// `CONSERVATIVE_Z_EXPORT` holds its reserved value.
    ReservedConservative,
    /// A conservative export whose hidden pixels must still run, so a promise could only drop them.
    HiddenPixelsRun,
}

impl DepthUndeclared {
    pub const ALL: [Self; 5] =
        [Self::QuadMask, Self::MaskExport, Self::PostDepthCoverage, Self::ReservedConservative, Self::HiddenPixelsRun];

    pub const fn name(self) -> &'static str {
        match self {
            Self::QuadMask => "quad_mask",
            Self::MaskExport => "mask_export",
            Self::PostDepthCoverage => "post_depth_coverage",
            Self::ReservedConservative => "reserved_conservative",
            Self::HiddenPixelsRun => "hidden_pixels_run",
        }
    }
}

/// The declared mode and, where it says less than the console state, why.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DepthPlan {
    mode: DepthMode,
    undeclared: Option<DepthUndeclared>,
}

impl DepthPlan {
    pub fn of(stage: HwStage, db: DbShaderControl, quad_mask: bool) -> Self {
        let late = |why| Self { mode: DepthMode::Late, undeclared: Some(why) };
        if !matches!(stage, HwStage::Ps) {
            return Self { mode: DepthMode::Late, undeclared: None };
        }
        if db.depth_before_shader() {
            return if quad_mask {
                late(DepthUndeclared::QuadMask)
            } else if db.has(MASK_EXPORT_ENABLE) {
                late(DepthUndeclared::MaskExport)
            } else if db.has(PRE_SHADER_DEPTH_COVERAGE_ENABLE) {
                late(DepthUndeclared::PostDepthCoverage)
            } else {
                Self { mode: DepthMode::Early, undeclared: None }
            };
        }
        if !db.has(Z_EXPORT_ENABLE) {
            return Self { mode: DepthMode::Late, undeclared: None };
        }
        let mode = match db.0 >> CONSERVATIVE_Z_EXPORT_SHIFT & 3 {
            0 => return Self { mode: DepthMode::Late, undeclared: None },
            1 => DepthMode::Less,
            2 => DepthMode::Greater,
            _ => return late(DepthUndeclared::ReservedConservative),
        };
        if db.has(EXEC_ON_HIER_FAIL) {
            return late(DepthUndeclared::HiddenPixelsRun);
        }
        Self { mode, undeclared: None }
    }

    pub const fn mode(self) -> DepthMode {
        self.mode
    }

    pub const fn undeclared(self) -> Option<DepthUndeclared> {
        self.undeclared
    }

    /// One byte of the translation identity.
    pub(in crate::v2) const fn tag(self) -> u8 {
        match self.undeclared {
            None => self.mode as u8,
            Some(why) => 0x10 + why as u8,
        }
    }

    pub(in crate::v2) fn from_tag(tag: u8) -> Option<Self> {
        let mode = |mode| Some(Self { mode, undeclared: None });
        match tag {
            0 => mode(DepthMode::Late),
            1 => mode(DepthMode::Early),
            2 => mode(DepthMode::Less),
            3 => mode(DepthMode::Greater),
            _ => {
                let why = *DepthUndeclared::ALL.get(usize::from(tag.checked_sub(0x10)?))?;
                Some(Self { mode: DepthMode::Late, undeclared: Some(why) })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ps(word: u32, quad_mask: bool) -> DepthPlan {
        DepthPlan::of(HwStage::Ps, DbShaderControl(word), quad_mask)
    }

    #[test]
    fn every_console_state_of_the_title_has_its_host_mode() {
        use DepthMode::*;
        let rows = [
            (0x0010, Late), (0x0011, Late), (0x0050, Late), (0x0051, Late), (0x0070, Late), (0x0200, Late), (0x0201, Late),
            (0x0240, Late), (0x1010, Early), (0x1050, Early), (0x1410, Early), (0x1450, Early), (0x2061, Less), (0x4051, Greater),
        ];
        for (word, mode) in rows {
            assert_eq!((ps(word, false).mode(), ps(word, false).undeclared()), (mode, None), "{word:#x}");
        }
        let kept = ps(0x4241, false);
        assert_eq!((kept.mode(), kept.undeclared()), (Late, Some(DepthUndeclared::HiddenPixelsRun)));
    }

    #[test]
    fn undeclared_states_test_late_and_say_why() {
        for (word, quad, why) in [
            (0x1010, true, DepthUndeclared::QuadMask),
            (0x1110, false, DepthUndeclared::MaskExport),
            (0x80_1010, false, DepthUndeclared::PostDepthCoverage),
            (0x6011, false, DepthUndeclared::ReservedConservative),
        ] {
            let plan = ps(word, quad);
            assert_eq!((plan.mode(), plan.undeclared()), (DepthMode::Late, Some(why)), "{word:#x}");
        }
        assert_eq!(ps(0x3011, false).mode(), DepthMode::Early, "an early test ignores the exported depth");
        assert_eq!(ps(0x2010, false), DepthPlan::default(), "no promise without an export");
        assert_eq!(ps(0x2061, true).mode(), DepthMode::Less, "a demote cannot break a conservative export");
        assert_eq!(DepthPlan::of(HwStage::Cs, DbShaderControl(0x1010), false), DepthPlan::default());
    }

    #[test]
    fn plan_tags_round_trip_and_reject_others() {
        let mut plans: Vec<DepthPlan> = [0x10, 0x1010, 0x2061, 0x4051].map(|w| ps(w, false)).to_vec();
        plans.extend(DepthUndeclared::ALL.map(|why| DepthPlan { mode: DepthMode::Late, undeclared: Some(why) }));
        let tags: std::collections::HashSet<u8> = plans.iter().map(|p| p.tag()).collect();
        assert_eq!(tags.len(), plans.len());
        for tag in 0..=u8::MAX {
            assert_eq!(DepthPlan::from_tag(tag).map(DepthPlan::tag), tags.contains(&tag).then_some(tag));
        }
    }
}
