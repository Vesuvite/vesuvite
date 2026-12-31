//! Float operations SPIR-V leaves open or a driver may fold: what the device was seen to do with them.

/// Each fact is true only after the device ran it on every chosen input and gave the console's bits; a device nobody asked has none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DriverFloats {
    /// `OpConvertFToU` and `OpConvertFToS` give 0 for a NaN and the nearest limit for a value out of range.
    pub int_casts: bool,
    /// A half that an unknown zero was OR-ed into unpacks to the rounded value, not to the float it was made from.
    pub half_rounding: bool,
}

impl DriverFloats {
    pub const NONE: Self = Self { int_casts: false, half_rounding: false };
    pub const ALL: Self = Self { int_casts: true, half_rounding: true };

    /// One byte for keys and headers.
    pub const fn bits(self) -> u8 {
        self.int_casts as u8 | (self.half_rounding as u8) << 1
    }

    pub const fn from_bits(bits: u8) -> Option<Self> {
        if bits > 3 { None } else { Some(Self { int_casts: bits & 1 != 0, half_rounding: bits & 2 != 0 }) }
    }
}

#[cfg(test)]
mod tests {
    use super::DriverFloats;

    #[test]
    fn every_byte_is_one_set_of_facts_or_none() {
        for bits in 0..=u8::MAX {
            match DriverFloats::from_bits(bits) {
                Some(facts) => assert_eq!(facts.bits(), bits),
                None => assert!(bits > DriverFloats::ALL.bits()),
            }
        }
        assert_eq!(DriverFloats::from_bits(0), Some(DriverFloats::NONE));
        assert_eq!(DriverFloats::default(), DriverFloats::NONE);
    }
}
