//! Names the FidelityFX upscalers the settings offer.

/// `FFX_API_RETURN_ERROR` of `ffxReturnCode_t`.
pub const ERROR: u32 = 1;

/// The FidelityFX runtimes the layer names: AMD's, and DittoSR's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Library {
    Amd,
    Ditto,
}

impl Library {
    /// The upscaler's name in lines and the menu.
    pub fn name(self) -> &'static str {
        match self {
            Library::Amd => "FSR",
            Library::Ditto => "DittoSR",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn library_names() {
        assert_eq!(Library::Amd.name(), "FSR");
        assert_eq!(Library::Ditto.name(), "DittoSR");
    }
}
