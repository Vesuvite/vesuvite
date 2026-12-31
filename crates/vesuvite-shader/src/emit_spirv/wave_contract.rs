use crate::native::HwStage;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SubgroupPinStages(pub u32);

impl SubgroupPinStages {
    pub const LS: u32 = 1 << 0;
    pub const HS: u32 = 1 << 1;
    pub const ES: u32 = 1 << 2;
    pub const GS: u32 = 1 << 3;
    pub const VS: u32 = 1 << 4;
    pub const PS: u32 = 1 << 5;
    pub const MS: u32 = 1 << 6;
    pub const CS: u32 = 1 << 7;

    pub const NONE: Self = Self(0);
    pub const ALL: Self =
        Self(Self::LS | Self::HS | Self::ES | Self::GS | Self::VS | Self::PS | Self::MS | Self::CS);
    pub const RADV_DEFAULT: Self = Self(Self::PS | Self::MS | Self::CS);

    pub const fn bit(stage: HwStage) -> u32 {
        match stage {
            HwStage::Ls => Self::LS,
            HwStage::Hs => Self::HS,
            HwStage::Es => Self::ES,
            HwStage::Gs => Self::GS,
            HwStage::Vs => Self::VS,
            HwStage::Ps => Self::PS,
            HwStage::Ms => Self::MS,
            HwStage::Cs => Self::CS,
        }
    }

    pub const fn supports(self, stage: HwStage) -> bool {
        (self.0 & Self::bit(stage)) != 0
    }

    pub const fn with(self, stage: HwStage) -> Self {
        Self(self.0 | Self::bit(stage))
    }

    pub const fn without(self, stage: HwStage) -> Self {
        Self(self.0 & !Self::bit(stage))
    }
}

impl Default for SubgroupPinStages {
    fn default() -> Self {
        Self::ALL
    }
}
