use super::types::{VariantId, Wave};

pub const MAX_LANES: usize = 64;
pub const COLUMN_BYTES: u32 = (MAX_LANES as u32) * 4;

pub const F32_POS_ZERO: u32 = 0x0000_0000;
pub const F32_NEG_ZERO: u32 = 0x8000_0000;
pub const F32_POS_INF: u32 = 0x7f80_0000;
pub const F32_NEG_INF: u32 = 0xff80_0000;
pub const F32_POS_QNAN_CANON: u32 = 0x7fc0_0000;
pub const F32_POS_QNAN_PAYLOAD1: u32 = 0x7fc0_0001;
pub const F32_POS_QNAN_PAYLOAD2: u32 = 0x7fc0_1234;
pub const F32_POS_QNAN_MAX: u32 = 0x7fff_ffff;
pub const F32_NEG_QNAN_CANON: u32 = 0xffc0_0000;
pub const F32_NEG_QNAN_PAYLOAD: u32 = 0xffc0_5678;
pub const F32_POS_SNAN_MIN: u32 = 0x7f80_0001;
pub const F32_POS_SNAN_MAX: u32 = 0x7fbf_ffff;
pub const F32_NEG_SNAN_MIN: u32 = 0xff80_0001;
pub const F32_NEG_SNAN_MAX: u32 = 0xffbf_ffff;
pub const F32_POS_SUBNORMAL_MIN: u32 = 0x0000_0001;
pub const F32_POS_SUBNORMAL_MAX: u32 = 0x007f_ffff;
pub const F32_NEG_SUBNORMAL_MIN: u32 = 0x8000_0001;
pub const F32_NEG_SUBNORMAL_MAX: u32 = 0x807f_ffff;
pub const F32_POS_NORMAL_MIN: u32 = 0x0080_0000;
pub const F32_NEG_NORMAL_MIN: u32 = 0x8080_0000;
pub const F32_BELOW_ONE: u32 = 0x3f7f_ffff;
pub const F32_ONE: u32 = 0x3f80_0000;
pub const F32_ABOVE_ONE: u32 = 0x3f80_0001;
pub const F32_NEG_ONE: u32 = 0xbf80_0000;
pub const F32_HALFWAY_A: u32 = 0x3f80_1800;
pub const F32_HALFWAY_B: u32 = 0x3f80_3000;
pub const F32_MAX_BITS: u32 = 0x7f7f_ffff;
pub const F32_MIN_BITS: u32 = 0xff7f_ffff;

pub const F16_POS_ZERO: u16 = 0x0000;
pub const F16_NEG_ZERO: u16 = 0x8000;
pub const F16_POS_INF: u16 = 0x7c00;
pub const F16_NEG_INF: u16 = 0xfc00;
pub const F16_POS_QNAN_CANON: u16 = 0x7e00;
pub const F16_POS_QNAN_PAYLOAD: u16 = 0x7e55;
pub const F16_NEG_QNAN_CANON: u16 = 0xfe00;
pub const F16_NEG_QNAN_PAYLOAD: u16 = 0xfeaa;
pub const F16_POS_SNAN_MIN: u16 = 0x7c01;
pub const F16_POS_SNAN_MAX: u16 = 0x7dff;
pub const F16_NEG_SNAN_MIN: u16 = 0xfc01;
pub const F16_NEG_SNAN_MAX: u16 = 0xfdff;
pub const F16_POS_SUBNORMAL_MIN: u16 = 0x0001;
pub const F16_POS_SUBNORMAL_MAX: u16 = 0x03ff;
pub const F16_NEG_SUBNORMAL_MIN: u16 = 0x8001;
pub const F16_NEG_SUBNORMAL_MAX: u16 = 0x83ff;
pub const F16_POS_NORMAL_MIN: u16 = 0x0400;
pub const F16_NEG_NORMAL_MIN: u16 = 0x8400;
pub const F16_ONE: u16 = 0x3c00;
pub const F16_NEG_ONE: u16 = 0xbc00;
pub const F16_MAX_BITS: u16 = 0x7bff;
pub const F16_MIN_BITS: u16 = 0xfbff;

pub const F64_POS_ZERO: u64 = 0x0000_0000_0000_0000;
pub const F64_NEG_ZERO: u64 = 0x8000_0000_0000_0000;
pub const F64_POS_INF: u64 = 0x7ff0_0000_0000_0000;
pub const F64_NEG_INF: u64 = 0xfff0_0000_0000_0000;
pub const F64_POS_QNAN_CANON: u64 = 0x7ff8_0000_0000_0000;
pub const F64_POS_QNAN_PAYLOAD: u64 = 0x7ff8_1234_5678_9abc;
pub const F64_NEG_QNAN_CANON: u64 = 0xfff8_0000_0000_0000;
pub const F64_NEG_QNAN_PAYLOAD: u64 = 0xfff8_dead_beef_0001;
pub const F64_POS_SNAN_MIN: u64 = 0x7ff0_0000_0000_0001;
pub const F64_NEG_SNAN_MIN: u64 = 0xfff0_0000_0000_0001;
pub const F64_POS_SUBNORMAL_MIN: u64 = 0x0000_0000_0000_0001;
pub const F64_POS_SUBNORMAL_MAX: u64 = 0x000f_ffff_ffff_ffff;
pub const F64_NEG_SUBNORMAL_MIN: u64 = 0x8000_0000_0000_0001;
pub const F64_NEG_SUBNORMAL_MAX: u64 = 0x800f_ffff_ffff_ffff;
pub const F64_POS_NORMAL_MIN: u64 = 0x0010_0000_0000_0000;
pub const F64_ONE: u64 = 0x3ff0_0000_0000_0000;
pub const F64_ONE_HALF: u64 = 0x3ff8_0000_0000_0000;
pub const F64_NEG_TWO_QUARTER: u64 = 0xc002_0000_0000_0000;
pub const F64_MAX_BITS: u64 = 0x7fef_ffff_ffff_ffff;
pub const F64_MIN_BITS: u64 = 0xffef_ffff_ffff_ffff;

pub const EXEC_W64_FULL: u64 = u64::MAX;
pub const EXEC_W64_ALT_EVEN: u64 = 0x5555_5555_5555_5555;
pub const EXEC_W64_ALT_ODD: u64 = 0xaaaa_aaaa_aaaa_aaaa;
pub const EXEC_W64_LANE0: u64 = 1;
pub const EXEC_W64_LANE31: u64 = 1u64 << 31;
pub const EXEC_W64_CROSS_HALF: u64 = (1u64 << 31) | (1u64 << 32) | (1u64 << 63);
pub const EXEC_W64_SPARSE_A: u64 = 0x8421_0001_8000_8d01;
pub const EXEC_W64_SPARSE_B: u64 = !EXEC_W64_SPARSE_A;
pub const EXEC_W64_LOW_HALF: u64 = 0x0000_0000_ffff_ffff;
pub const EXEC_W64_HIGH_HALF: u64 = 0xffff_ffff_0000_0000;

pub const EXEC_W32_FULL: u64 = u32::MAX as u64;
pub const EXEC_W32_ALT_EVEN: u64 = 0x5555_5555;
pub const EXEC_W32_ALT_ODD: u64 = 0xaaaa_aaaa;
pub const EXEC_W32_LANE0: u64 = 1;
pub const EXEC_W32_LANE31: u64 = 1u64 << 31;
pub const EXEC_W32_CROSS_ROW: u64 = (1u64 << 0) | (1u64 << 15) | (1u64 << 16) | (1u64 << 31);
pub const EXEC_W32_SPARSE_A: u64 = 0x8000_8d01;
pub const EXEC_W32_SPARSE_B: u64 = (!0x8000_8d01u32) as u64;
pub const EXEC_W32_LOW_HALF: u64 = 0x0000_ffff;
pub const EXEC_W32_HIGH_HALF: u64 = 0xffff_0000;

const EXEC_MASKS_W64: [u64; 10] = [
    EXEC_W64_FULL,
    EXEC_W64_ALT_EVEN,
    EXEC_W64_ALT_ODD,
    EXEC_W64_LANE0,
    EXEC_W64_LANE31,
    EXEC_W64_CROSS_HALF,
    EXEC_W64_SPARSE_A,
    EXEC_W64_SPARSE_B,
    EXEC_W64_LOW_HALF,
    EXEC_W64_HIGH_HALF,
];

const EXEC_MASKS_W32: [u64; 10] = [
    EXEC_W32_FULL,
    EXEC_W32_ALT_EVEN,
    EXEC_W32_ALT_ODD,
    EXEC_W32_LANE0,
    EXEC_W32_LANE31,
    EXEC_W32_CROSS_ROW,
    EXEC_W32_SPARSE_A,
    EXEC_W32_SPARSE_B,
    EXEC_W32_LOW_HALF,
    EXEC_W32_HIGH_HALF,
];

const F32_BASE_A: [u32; MAX_LANES] = [
    F32_POS_ZERO,
    F32_NEG_ZERO,
    F32_POS_INF,
    F32_NEG_INF,
    F32_POS_QNAN_CANON,
    F32_POS_QNAN_PAYLOAD2,
    F32_NEG_QNAN_CANON,
    F32_POS_SNAN_MIN,
    F32_NEG_SNAN_MIN,
    F32_POS_SUBNORMAL_MIN,
    F32_POS_SUBNORMAL_MAX,
    F32_NEG_SUBNORMAL_MIN,
    F32_NEG_SUBNORMAL_MAX,
    F32_POS_NORMAL_MIN,
    F32_NEG_NORMAL_MIN,
    F32_BELOW_ONE,
    F32_ONE,
    F32_ABOVE_ONE,
    F32_NEG_ONE,
    F32_HALFWAY_A,
    F32_HALFWAY_B,
    F32_MAX_BITS,
    F32_MIN_BITS,
    0x3e80_0000,
    0x3f00_0000,
    0x3fc0_0000,
    0x4000_0000,
    0x4040_0000,
    0x4080_0000,
    0xbf00_0000,
    0xbfc0_0000,
    0xc020_0000,
    F32_POS_QNAN_PAYLOAD1,
    F32_POS_QNAN_MAX,
    F32_NEG_QNAN_PAYLOAD,
    F32_POS_SNAN_MAX,
    F32_NEG_SNAN_MAX,
    0x0040_0000,
    0x8040_0000,
    0x3f80_0800,
    0x3f80_2800,
    0xbf80_1800,
    0xbf80_3000,
    0x4020_0000,
    0x4060_0000,
    0x4100_0000,
    0x4180_0000,
    0x4280_0000,
    0x4380_0000,
    0x477f_e000,
    0x4780_0000,
    0xc77f_e000,
    0x4b00_0001,
    0x4f00_0000,
    0xcf00_0000,
    0x4f80_0000,
    0x3880_0000,
    0x3380_0000,
    0x3300_0000,
    0x3e00_0000,
    0x3f40_0000,
    0x40a0_0000,
    0x7f00_0000,
    0xbf7f_ffff,
];

const F32_BASE_B: [u32; MAX_LANES] = [
    F32_NEG_ZERO,
    F32_POS_ZERO,
    F32_NEG_INF,
    F32_POS_INF,
    F32_ONE,
    F32_POS_QNAN_PAYLOAD1,
    F32_NEG_ONE,
    0x4000_0000,
    F32_POS_ZERO,
    0x3f00_0000,
    0x4000_0000,
    0x3f00_0000,
    0x4000_0000,
    0x3f00_0000,
    0x4000_0000,
    F32_ABOVE_ONE,
    F32_ONE,
    F32_BELOW_ONE,
    F32_ONE,
    0x3f80_0800,
    0x3f80_1800,
    F32_MAX_BITS,
    F32_MIN_BITS,
    0x4080_0000,
    0x4000_0000,
    0xbf00_0000,
    0x3f00_0000,
    0x3fc0_0000,
    0x3e80_0000,
    0x3f00_0000,
    0x3fc0_0000,
    0x4020_0000,
    F32_NEG_QNAN_PAYLOAD,
    F32_POS_INF,
    F32_POS_QNAN_CANON,
    F32_NEG_SNAN_MIN,
    F32_ONE,
    F32_POS_SUBNORMAL_MIN,
    F32_NEG_SUBNORMAL_MAX,
    F32_HALFWAY_B,
    F32_HALFWAY_A,
    0x3f80_1800,
    0x3f80_3000,
    0xc020_0000,
    0x3f40_0000,
    0x3e00_0000,
    0x3e80_0000,
    0x3f00_0000,
    0xbf80_0000,
    0x4000_0000,
    0x3f00_0000,
    0x4000_0000,
    0x3f80_0000,
    0xbf80_0000,
    0x3f80_0000,
    0x3f00_0000,
    0x3f00_0000,
    0x3f00_0000,
    0x4000_0000,
    0x4100_0000,
    0x3fc0_0000,
    0xbf80_0000,
    0x4000_0000,
    F32_ABOVE_ONE,
];

const F32_BASE_C: [u32; MAX_LANES] = [
    F32_POS_ZERO,
    F32_NEG_ZERO,
    F32_POS_ZERO,
    F32_NEG_ZERO,
    F32_ONE,
    F32_NEG_QNAN_CANON,
    F32_POS_INF,
    F32_ONE,
    F32_NEG_ONE,
    F32_NEG_SUBNORMAL_MIN,
    F32_POS_SUBNORMAL_MIN,
    F32_POS_SUBNORMAL_MIN,
    F32_NEG_SUBNORMAL_MIN,
    F32_NEG_NORMAL_MIN,
    F32_POS_NORMAL_MIN,
    F32_NEG_ONE,
    F32_NEG_ONE,
    F32_NEG_ONE,
    F32_ONE,
    F32_NEG_ONE,
    F32_NEG_ONE,
    F32_MIN_BITS,
    F32_MAX_BITS,
    F32_NEG_ONE,
    F32_NEG_ONE,
    0x3f40_0000,
    F32_NEG_ONE,
    0xc090_0000,
    F32_NEG_ONE,
    0x3e80_0000,
    0x4010_0000,
    0x40c8_0000,
    F32_POS_ZERO,
    F32_NEG_INF,
    F32_ONE,
    F32_POS_ZERO,
    F32_NEG_ZERO,
    F32_POS_NORMAL_MIN,
    F32_NEG_NORMAL_MIN,
    F32_NEG_ONE,
    F32_NEG_ONE,
    F32_ONE,
    F32_ONE,
    0x40c8_0000,
    0xbf00_0000,
    F32_NEG_ONE,
    0xc080_0000,
    0xc200_0000,
    0x4380_0000,
    0xc77f_e000,
    0xc700_0000,
    0x477f_e000,
    0xcb00_0000,
    0x3f80_0000,
    0xbf80_0000,
    F32_NEG_ONE,
    0x3380_0000,
    0x0000_0001,
    0x0000_0001,
    F32_NEG_ONE,
    0xbf90_0000,
    0x40a0_0000,
    0xff00_0000,
    F32_ONE,
];

const F32_TRANSCENDENTAL_POS: [u32; MAX_LANES] = [
    0x3e80_0000,
    0x3f00_0000,
    0x3f40_0000,
    0x3f80_0000,
    0x3fa0_0000,
    0x3fc0_0000,
    0x3fe0_0000,
    0x4000_0000,
    0x4020_0000,
    0x4040_0000,
    0x4060_0000,
    0x4080_0000,
    0x40a0_0000,
    0x40c0_0000,
    0x40e0_0000,
    0x4100_0000,
    0x3d80_0000,
    0x3e00_0000,
    0x3e40_0000,
    0x3ec0_0000,
    0x3f10_0000,
    0x3f20_0000,
    0x3f60_0000,
    0x3f7f_ffff,
    0x3f80_0001,
    0x3f90_0000,
    0x3fb0_0000,
    0x3fd0_0000,
    0x4010_0000,
    0x4030_0000,
    0x4050_0000,
    0x4090_0000,
    0x3c80_0000,
    0x3d00_0000,
    0x3e20_0000,
    0x3e60_0000,
    0x3ea0_0000,
    0x3ee0_0000,
    0x3f30_0000,
    0x3f50_0000,
    0x3f70_0000,
    0x3f88_0000,
    0x3f98_0000,
    0x3fa8_0000,
    0x3fb8_0000,
    0x3fc8_0000,
    0x3fd8_0000,
    0x3fe8_0000,
    0x4008_0000,
    0x4018_0000,
    0x4028_0000,
    0x4038_0000,
    0x4048_0000,
    0x4058_0000,
    0x4068_0000,
    0x4078_0000,
    0x4120_0000,
    0x4140_0000,
    0x4160_0000,
    0x4180_0000,
    0x41a0_0000,
    0x41c0_0000,
    0x41e0_0000,
    0x4200_0000,
];

const F16_LO_TABLE: [u16; MAX_LANES] = [
    F16_POS_ZERO,
    F16_NEG_ZERO,
    F16_POS_INF,
    F16_NEG_INF,
    F16_POS_QNAN_CANON,
    F16_POS_QNAN_PAYLOAD,
    F16_NEG_QNAN_CANON,
    F16_POS_SNAN_MIN,
    F16_NEG_SNAN_MIN,
    F16_POS_SUBNORMAL_MIN,
    F16_POS_SUBNORMAL_MAX,
    F16_NEG_SUBNORMAL_MIN,
    F16_NEG_SUBNORMAL_MAX,
    F16_POS_NORMAL_MIN,
    F16_NEG_NORMAL_MIN,
    0x3bff,
    F16_ONE,
    0x3c01,
    F16_NEG_ONE,
    0x3800,
    0x3e00,
    0x4100,
    0xb800,
    0xbe00,
    0x3c03,
    0x3c05,
    F16_MAX_BITS,
    F16_MIN_BITS,
    0x3400,
    0x4000,
    0x4200,
    0x4400,
    0x7e01,
    0x7fff,
    F16_NEG_QNAN_PAYLOAD,
    F16_POS_SNAN_MAX,
    F16_NEG_SNAN_MAX,
    0x0200,
    0x8200,
    0x0002,
    0x03fe,
    0x3a00,
    0x4300,
    0x4500,
    0x4800,
    0x4c00,
    0x5000,
    0x5400,
    0x5800,
    0x6401,
    0x4401,
    0xc401,
    0x7800,
    0xf800,
    0x3000,
    0x2c00,
    0xb400,
    0xc000,
    0xc200,
    0xc400,
    0x3c02,
    0xbc01,
    0xbbff,
    0x7bfe,
];

const F16_HI_TABLE: [u16; MAX_LANES] = [
    F16_ONE,
    F16_POS_ZERO,
    F16_NEG_ONE,
    F16_POS_INF,
    F16_NEG_INF,
    F16_NEG_QNAN_PAYLOAD,
    F16_POS_QNAN_PAYLOAD,
    F16_NEG_SNAN_MAX,
    F16_POS_SNAN_MAX,
    F16_MAX_BITS,
    F16_POS_SUBNORMAL_MIN,
    F16_MIN_BITS,
    F16_NEG_SUBNORMAL_MIN,
    0x3800,
    0x4000,
    0x3c01,
    F16_NEG_ZERO,
    0x3bff,
    0x3e00,
    0x4100,
    0xb800,
    0xbe00,
    F16_POS_SUBNORMAL_MAX,
    F16_NEG_SUBNORMAL_MAX,
    F16_POS_NORMAL_MIN,
    F16_NEG_NORMAL_MIN,
    0x4200,
    0x4400,
    0x3c03,
    0x3c05,
    F16_POS_QNAN_CANON,
    F16_NEG_QNAN_CANON,
    F16_POS_SNAN_MIN,
    F16_NEG_SNAN_MIN,
    0x3400,
    0x3a00,
    0x4800,
    0x4c00,
    0x5000,
    0x5400,
    0x5800,
    0x6401,
    0x4401,
    0xc401,
    0x0200,
    0x8200,
    0x7800,
    0xf800,
    F16_ONE,
    F16_NEG_ONE,
    F16_MAX_BITS,
    F16_MIN_BITS,
    0x3000,
    0x2c00,
    0xb400,
    0xc000,
    0xc200,
    0xc400,
    0x7e01,
    0x7fff,
    0x3c02,
    0xbc01,
    0xbbff,
    0x7bfe,
];

const F16_TRANSCENDENTAL_LO: [u16; MAX_LANES] = [
    0x3400, 0x3800, 0x3a00, 0x3c00, 0x3d00, 0x3e00, 0x3f00, 0x4000, 0x4100, 0x4200, 0x4300, 0x4400,
    0x4500, 0x4600, 0x4700, 0x4800, 0x2c00, 0x3000, 0x3200, 0x3600, 0x3900, 0x3b00, 0x3bff, 0x3c01,
    0x3c40, 0x3c80, 0x3cc0, 0x3d40, 0x3d80, 0x3dc0, 0x3e40, 0x3e80, 0x2400, 0x2800, 0x2e00, 0x3100,
    0x3300, 0x3500, 0x3700, 0x3880, 0x3980, 0x3a80, 0x3b80, 0x3c20, 0x3c60, 0x3ca0, 0x3ce0, 0x3d20,
    0x4040, 0x4080, 0x40c0, 0x4140, 0x4180, 0x41c0, 0x4240, 0x4280, 0x4900, 0x4a00, 0x4b00, 0x4c00,
    0x4d00, 0x4e00, 0x4f00, 0x5000,
];

const F64_BASE_A: [u64; MAX_LANES] = [
    F64_POS_ZERO,
    F64_NEG_ZERO,
    F64_POS_INF,
    F64_NEG_INF,
    F64_POS_QNAN_CANON,
    F64_POS_QNAN_PAYLOAD,
    F64_NEG_QNAN_CANON,
    F64_POS_SNAN_MIN,
    F64_NEG_SNAN_MIN,
    F64_POS_SUBNORMAL_MIN,
    F64_POS_SUBNORMAL_MAX,
    F64_NEG_SUBNORMAL_MIN,
    F64_NEG_SUBNORMAL_MAX,
    F64_POS_NORMAL_MIN,
    0x8010_0000_0000_0000,
    0x3fef_ffff_ffff_ffff,
    F64_ONE,
    0x3ff0_0000_0000_0001,
    F64_ONE_HALF,
    F64_NEG_TWO_QUARTER,
    0x3ff0_0000_1000_0000,
    0x3ff0_0000_3000_0000,
    F64_MAX_BITS,
    F64_MIN_BITS,
    0x3fd0_0000_0000_0000,
    0x3fe0_0000_0000_0000,
    0x4000_0000_0000_0000,
    0x4008_0000_0000_0000,
    0x4010_0000_0000_0000,
    0xbfe0_0000_0000_0000,
    0xbff0_0000_0000_0000,
    0xbff8_0000_0000_0000,
    0x7ff8_0000_0000_0001,
    0x7fff_ffff_ffff_ffff,
    F64_NEG_QNAN_PAYLOAD,
    0x7ff7_ffff_ffff_ffff,
    0xfff7_ffff_ffff_ffff,
    0x0008_0000_0000_0000,
    0x8008_0000_0000_0000,
    0x3ff0_0000_0800_0000,
    0x3ff0_0000_2800_0000,
    0xbff0_0000_1000_0000,
    0xbff0_0000_3000_0000,
    0x4004_0000_0000_0000,
    0x400c_0000_0000_0000,
    0x4020_0000_0000_0000,
    0x4030_0000_0000_0000,
    0x4050_0000_0000_0000,
    0x4070_0000_0000_0000,
    0x41e0_0000_0000_0000,
    0xc1e0_0000_0000_0000,
    0x41f0_0000_0000_0000,
    0x4330_0000_0000_0001,
    0x4340_0000_0000_0000,
    0x47ef_ffff_e000_0000,
    0x47ef_ffff_f000_0000,
    0x3810_0000_0000_0000,
    0x36a0_0000_0000_0000,
    0x3690_0000_0000_0000,
    0x3fc0_0000_0000_0000,
    0x3fe8_0000_0000_0000,
    0x4014_0000_0000_0000,
    0x7fe0_0000_0000_0000,
    0xbfef_ffff_ffff_ffff,
];

const U32_BASE_A: [u32; MAX_LANES] = [
    0x0000_0000,
    0x0000_0001,
    0x0000_0002,
    0x7fff_ffff,
    0x8000_0000,
    0xffff_ffff,
    0x5555_5555,
    0xaaaa_aaaa,
    0x0000_ffff,
    0xffff_0000,
    0x00ff_00ff,
    0xff00_ff00,
    0x0000_00ff,
    0x0000_8000,
    0x7fff_0000,
    0x8000_0001,
    0xffff_fffe,
    0x0001_0000,
    0x0123_4567,
    0x89ab_cdef,
    0x00ff_ffff,
    0x007f_ffff,
    0x0080_0000,
    0xff80_0000,
    0x0000_000f,
    0x0000_0010,
    0x0000_001f,
    0x0000_0020,
    0x0000_003f,
    0x0000_7fff,
    0xffff_8000,
    0x4000_0000,
    0xc000_0000,
    0x3333_3333,
    0xcccc_cccc,
    0x0f0f_0f0f,
    0xf0f0_f0f0,
    0x0001_0001,
    0x8000_8000,
    0x7fff_8000,
    0xdead_beef,
    0x1357_9bdf,
    0x2468_ace0,
    0x0000_0003,
    0x0000_0007,
    0x0000_0008,
    0x0000_00fe,
    0x0000_0100,
    0x7fff_fffe,
    0x8000_0002,
    0xffff_0001,
    0x0001_ffff,
    0x1000_0000,
    0x2000_0000,
    0x0000_1234,
    0xabcd_0000,
    0x0000_0080,
    0x0000_007f,
    0xffff_ff80,
    0xffff_ff7f,
    0x0000_0040,
    0x0000_0101,
    0x7f7f_7f7f,
    0x8080_8080,
];

const U32_SHIFT_EDGES: [u32; MAX_LANES] = [
    0,
    1,
    2,
    3,
    4,
    7,
    8,
    15,
    16,
    17,
    23,
    24,
    30,
    31,
    32,
    33,
    47,
    48,
    62,
    63,
    64,
    65,
    95,
    127,
    128,
    255,
    0xffff_ffff,
    0x8000_0000,
    0x7fff_ffff,
    5,
    6,
    9,
    10,
    11,
    12,
    13,
    14,
    18,
    19,
    20,
    21,
    22,
    25,
    26,
    27,
    28,
    29,
    34,
    35,
    39,
    40,
    45,
    46,
    49,
    55,
    56,
    60,
    61,
    0x0000_0100,
    0x0001_0000,
    0x0001_001f,
    0x0000_0020,
    0x0000_003f,
    0x0000_001f,
];

const U32_CARRY_LHS: [u32; MAX_LANES] = [
    0xffff_ffff,
    0xffff_ffff,
    0x8000_0000,
    0x7fff_ffff,
    0x0000_0000,
    0x0000_0000,
    0x8000_0000,
    0x0000_0000,
    0x7fff_ffff,
    0x0000_0001,
    0x0000_ffff,
    0xffff_0000,
    0x5555_5555,
    0xaaaa_aaaa,
    0xffff_fffe,
    0x0000_0001,
    0x8000_0001,
    0x7fff_fffe,
    0x4000_0000,
    0xc000_0000,
    0x0000_0002,
    0x0000_0003,
    0xffff_fffd,
    0x1234_5678,
    0x8765_4321,
    0x0001_0000,
    0xffff_0000,
    0x00ff_ffff,
    0xff00_0000,
    0x0f0f_0f0f,
    0xf0f0_f0f0,
    0x7fff_ffff,
    0xffff_ffff,
    0x0000_0000,
    0x8000_0000,
    0x7fff_ffff,
    0x0000_0001,
    0xffff_fffe,
    0x5555_5555,
    0xaaaa_aaaa,
    0x0000_8000,
    0x0000_7fff,
    0xffff_8000,
    0xffff_7fff,
    0x0000_00ff,
    0x0000_0100,
    0xffff_ff00,
    0xffff_ff01,
    0x3fff_ffff,
    0x4000_0001,
    0xbfff_ffff,
    0xc000_0001,
    0xdead_beef,
    0x2152_4111,
    0x1111_1111,
    0xeeee_eeee,
    0x0101_0101,
    0xfefe_fefe,
    0x0000_0000,
    0x0000_0001,
    0x7fff_ffff,
    0x8000_0000,
    0xffff_fffe,
    0xffff_ffff,
];

const U32_CARRY_RHS: [u32; MAX_LANES] = [
    0x0000_0001,
    0xffff_ffff,
    0x8000_0000,
    0x0000_0001,
    0x0000_0001,
    0xffff_ffff,
    0x0000_0001,
    0x0000_0000,
    0x8000_0000,
    0x0000_0001,
    0x0000_0001,
    0x0001_0000,
    0xaaaa_aaaa,
    0x5555_5556,
    0x0000_0002,
    0xffff_ffff,
    0x7fff_ffff,
    0x0000_0002,
    0x4000_0000,
    0x4000_0000,
    0x0000_0002,
    0x0000_0004,
    0x0000_0003,
    0xedcb_a988,
    0x789a_bcdf,
    0xffff_0000,
    0x0001_0000,
    0xff00_0001,
    0x0100_0000,
    0xf0f0_f0f1,
    0x0f0f_0f10,
    0x7fff_ffff,
    0x0000_0000,
    0x8000_0000,
    0x7fff_ffff,
    0xffff_ffff,
    0x8000_0000,
    0x0000_0001,
    0xaaaa_aaab,
    0x5555_5555,
    0x0000_8000,
    0x0000_8001,
    0x0000_8000,
    0x0000_8001,
    0x0000_0001,
    0xffff_ff00,
    0x0000_0100,
    0x0000_00ff,
    0x4000_0001,
    0x3fff_ffff,
    0x4000_0001,
    0x3fff_ffff,
    0x2152_4111,
    0xdead_beef,
    0xeeee_eeef,
    0x1111_1112,
    0xfefe_feff,
    0x0101_0102,
    0xffff_fffe,
    0x7fff_ffff,
    0x8000_0001,
    0x8000_0001,
    0x0000_0003,
    0x8000_0000,
];

const U64_BASE_A: [u64; MAX_LANES] = [
    0x0000_0000_0000_0000,
    0x0000_0000_0000_0001,
    0x0000_0000_0000_0002,
    0x0000_0000_7fff_ffff,
    0x0000_0000_8000_0000,
    0x0000_0000_ffff_ffff,
    0x0000_0001_0000_0000,
    0x7fff_ffff_ffff_ffff,
    0x8000_0000_0000_0000,
    0xffff_ffff_ffff_ffff,
    0x5555_5555_5555_5555,
    0xaaaa_aaaa_aaaa_aaaa,
    0xffff_ffff_0000_0000,
    0x0000_ffff_0000_ffff,
    0xffff_0000_ffff_0000,
    0x0123_4567_89ab_cdef,
    0xfedc_ba98_7654_3210,
    0x0000_0001_ffff_ffff,
    0xffff_fffe_0000_0000,
    0x8000_0000_0000_0001,
    0x7fff_ffff_0000_0000,
    0x0000_0000_5555_5555,
    0x5555_5555_0000_0000,
    0x0000_0000_aaaa_aaaa,
    0xaaaa_aaaa_0000_0000,
    0x0000_0000_0000_001f,
    0x0000_0000_0000_0020,
    0x0000_0000_0000_003f,
    0x0000_0000_0000_0040,
    0x0000_0000_0000_ffff,
    0xffff_ffff_ffff_fffe,
    0x4000_0000_0000_0000,
    0xc000_0000_0000_0000,
    0x00ff_00ff_00ff_00ff,
    0xff00_ff00_ff00_ff00,
    0x0f0f_0f0f_0f0f_0f0f,
    0xf0f0_f0f0_f0f0_f0f0,
    0x3333_3333_3333_3333,
    0xcccc_cccc_cccc_cccc,
    0x0000_0000_0001_0000,
    0x0001_0000_0000_0000,
    0x0000_0000_8000_0001,
    0x8000_0001_0000_0000,
    0x7fff_ffff_ffff_fffe,
    0x8000_0000_0000_0002,
    0x1357_9bdf_2468_ace0,
    0xdead_beef_cafe_babe,
    0x0000_0000_0000_000f,
    0x0000_0000_0000_0010,
    0x0000_0000_0000_0080,
    0x0000_0000_0000_8000,
    0x0000_8000_0000_8000,
    0x0000_7fff_0000_7fff,
    0x1000_0000_0000_0001,
    0x2000_0000_0000_0002,
    0x0000_0002_0000_0001,
    0xffff_ffff_8000_0000,
    0xffff_ffff_7fff_ffff,
    0x0000_0001_8000_0000,
    0x0000_0001_7fff_ffff,
    0x0000_0000_0000_0003,
    0x0000_0000_0000_0007,
    0x7f7f_7f7f_7f7f_7f7f,
    0x8080_8080_8080_8080,
];

const SCALAR_U32_BASELINE: [u32; 16] = [
    0x0000_0000,
    0x0000_0001,
    0x0000_0002,
    0x0000_001f,
    0x0000_0020,
    0x0000_ffff,
    0xffff_0000,
    0x5555_5555,
    0xaaaa_aaaa,
    0x7fff_ffff,
    0x8000_0000,
    0xffff_ffff,
    0x0123_4567,
    0x89ab_cdef,
    0x0000_000f,
    0x0000_0010,
];

const SCALAR_U32_DIRECTED: [u32; 16] = [
    0xffff_ffff,
    0x8000_0000,
    0x7fff_ffff,
    0x0000_0000,
    0x0000_0001,
    0x0000_003f,
    0xaaaa_aaaa,
    0x5555_5555,
    0xffff_fffe,
    0x8000_0001,
    0x00ff_00ff,
    0xff00_ff00,
    0x0000_8000,
    0x7fff_0000,
    0x0000_0020,
    0x0000_001f,
];

const SCALAR_U64_BASELINE: [u64; 12] = [
    0x0000_0000_0000_0000,
    0x0000_0000_0000_0001,
    0x0000_0000_ffff_ffff,
    0x0000_0001_0000_0000,
    0x5555_5555_5555_5555,
    0xaaaa_aaaa_aaaa_aaaa,
    0x7fff_ffff_ffff_ffff,
    0x8000_0000_0000_0000,
    0xffff_ffff_ffff_ffff,
    0x0123_4567_89ab_cdef,
    0x0000_0000_8000_0000,
    0xffff_ffff_0000_0000,
];

const SCALAR_U64_DIRECTED: [u64; 12] = [
    0xffff_ffff_ffff_ffff,
    0x8000_0000_0000_0000,
    0x7fff_ffff_ffff_ffff,
    0x0000_0000_ffff_ffff,
    0x0000_0001_0000_0000,
    EXEC_W64_CROSS_HALF,
    EXEC_W64_SPARSE_A,
    EXEC_W64_SPARSE_B,
    0x0000_0000_0000_0000,
    0x0000_0000_0000_0001,
    0xfedc_ba98_7654_3210,
    0x5555_5555_aaaa_aaaa,
];

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InputSpec {
    pub columns: Vec<[u32; MAX_LANES]>,
    pub scalar_words: Vec<u32>,
}

impl InputSpec {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_column(&mut self, col: [u32; MAX_LANES]) -> u32 {
        let idx = self.columns.len() as u32;
        self.columns.push(col);
        idx
    }

    pub fn push_column_padded(&mut self, values: &[u32], pad: u32) -> u32 {
        assert!(
            values.len() <= MAX_LANES,
            "column exceeds {MAX_LANES} lanes"
        );
        let mut col = [pad; MAX_LANES];
        col[..values.len()].copy_from_slice(values);
        self.push_column(col)
    }

    pub fn push_pair_columns(&mut self, pairs: &[[u32; 2]; MAX_LANES]) -> (u32, u32) {
        let (lo, hi) = split_u64_column(pairs);
        let lo_idx = self.push_column(lo);
        let hi_idx = self.push_column(hi);
        (lo_idx, hi_idx)
    }

    pub fn push_scalar(&mut self, word: u32) -> u32 {
        let idx = self.scalar_words.len() as u32;
        self.scalar_words.push(word);
        idx
    }

    pub const fn column_byte_offset(col_idx: u32) -> u32 {
        col_idx * COLUMN_BYTES
    }

    pub fn scalar_base_offset(&self) -> u32 {
        (self.columns.len() as u32) * COLUMN_BYTES
    }

    pub fn scalar_byte_offset(&self, scalar_idx: u32) -> u32 {
        self.scalar_base_offset() + scalar_idx * 4
    }

    pub fn byte_len(&self) -> u32 {
        let raw = self.scalar_base_offset() + (self.scalar_words.len() as u32) * 4;
        raw.max(COLUMN_BYTES)
    }
}

pub fn build_input_buffer(spec: &InputSpec) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(spec.byte_len() as usize);
    for col in &spec.columns {
        for &word in col {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
    }
    for &word in &spec.scalar_words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    if bytes.len() < COLUMN_BYTES as usize {
        bytes.resize(COLUMN_BYTES as usize, 0);
    }
    bytes
}

pub const fn pack_f16(lo: u16, hi: u16) -> u32 {
    ((hi as u32) << 16) | (lo as u32)
}

pub const fn split_u64(value: u64) -> [u32; 2] {
    [value as u32, (value >> 32) as u32]
}

pub fn split_u64_column(pairs: &[[u32; 2]; MAX_LANES]) -> ([u32; MAX_LANES], [u32; MAX_LANES]) {
    let lo = std::array::from_fn(|i| pairs[i][0]);
    let hi = std::array::from_fn(|i| pairs[i][1]);
    (lo, hi)
}

pub const fn dst_sentinel_base(reg: u8) -> u32 {
    0x5a00_0000 | ((reg as u32) << 8)
}

pub const fn dst_sentinel(reg: u8, lane: u32) -> u32 {
    dst_sentinel_base(reg) | (lane & 0xff)
}

pub const fn sgpr_sentinel(reg: u8) -> u32 {
    0x5b00_0000 | ((reg as u32) << 8) | 0xa5
}

fn rotate_halves<T: Copy>(src: &[T; MAX_LANES], shift: usize) -> [T; MAX_LANES] {
    // Rotate within each 32-lane half so Wave32 retains the complete edge set.
    let s = shift % 32;
    std::array::from_fn(|i| {
        let half = i & !31;
        let idx = (i + s) & 31;
        src[half + idx]
    })
}

pub fn f32_column(variant: VariantId, slot: usize) -> [u32; MAX_LANES] {
    let base = match slot % 3 {
        0 => F32_BASE_A,
        1 => F32_BASE_B,
        _ => F32_BASE_C,
    };
    let shift = match variant {
        VariantId::Directed => 1 + (slot * 5),
        VariantId::Baseline | VariantId::GraphicsStage => (slot / 3) * 3,
    };
    if shift == 0 {
        base
    } else {
        rotate_halves(&base, shift)
    }
}

pub fn f32_transcendental_column(variant: VariantId) -> [u32; MAX_LANES] {
    match variant {
        VariantId::Baseline | VariantId::GraphicsStage => F32_TRANSCENDENTAL_POS,
        VariantId::Directed => std::array::from_fn(|i| {
            if i % 2 == 0 {
                F32_TRANSCENDENTAL_POS[(i + 7) % MAX_LANES]
            } else {
                F32_BASE_A[i]
            }
        }),
    }
}

pub fn f16_packed_column(variant: VariantId, slot: usize) -> [u32; MAX_LANES] {
    let lo_shift = match variant {
        VariantId::Directed => 3 + slot * 7,
        VariantId::Baseline | VariantId::GraphicsStage => slot * 5,
    };
    let hi_shift = match variant {
        VariantId::Directed => 11 + slot * 9,
        VariantId::Baseline | VariantId::GraphicsStage => slot * 7,
    };
    let lo = rotate_halves(&F16_LO_TABLE, lo_shift);
    let hi = rotate_halves(&F16_HI_TABLE, hi_shift);
    std::array::from_fn(|i| pack_f16(lo[i], hi[i]))
}

pub fn f16_transcendental_packed_column(variant: VariantId) -> [u32; MAX_LANES] {
    match variant {
        VariantId::Baseline | VariantId::GraphicsStage => {
            let hi = rotate_halves(&F16_TRANSCENDENTAL_LO, 13);
            std::array::from_fn(|i| pack_f16(F16_TRANSCENDENTAL_LO[i], hi[i]))
        }
        VariantId::Directed => {
            let lo = rotate_halves(&F16_LO_TABLE, 5);
            let hi = rotate_halves(&F16_TRANSCENDENTAL_LO, 9);
            std::array::from_fn(|i| {
                if i % 2 == 0 {
                    pack_f16(F16_TRANSCENDENTAL_LO[i], F16_HI_TABLE[i])
                } else {
                    pack_f16(lo[i], hi[i])
                }
            })
        }
    }
}

pub fn f64_pair_column(variant: VariantId, slot: usize) -> [[u32; 2]; MAX_LANES] {
    let shift = match variant {
        VariantId::Directed => 5 + slot * 9,
        VariantId::Baseline | VariantId::GraphicsStage => slot * 7,
    };
    let rotated = if shift == 0 {
        F64_BASE_A
    } else {
        rotate_halves(&F64_BASE_A, shift)
    };
    std::array::from_fn(|i| split_u64(rotated[i]))
}

pub fn u32_column(variant: VariantId, slot: usize) -> [u32; MAX_LANES] {
    let shift = match variant {
        VariantId::Directed => 3 + slot * 11,
        VariantId::Baseline | VariantId::GraphicsStage => slot * 7,
    };
    if shift == 0 {
        U32_BASE_A
    } else {
        rotate_halves(&U32_BASE_A, shift)
    }
}

pub fn u32_shift_column(variant: VariantId) -> [u32; MAX_LANES] {
    match variant {
        VariantId::Baseline | VariantId::GraphicsStage => U32_SHIFT_EDGES,
        VariantId::Directed => rotate_halves(&U32_SHIFT_EDGES, 9),
    }
}

pub fn u32_carry_pair(variant: VariantId) -> ([u32; MAX_LANES], [u32; MAX_LANES]) {
    match variant {
        VariantId::Baseline | VariantId::GraphicsStage => (U32_CARRY_LHS, U32_CARRY_RHS),
        VariantId::Directed => (
            rotate_halves(&U32_CARRY_RHS, 5),
            rotate_halves(&U32_CARRY_LHS, 5),
        ),
    }
}

pub fn u64_pair_column(variant: VariantId, slot: usize) -> [[u32; 2]; MAX_LANES] {
    let shift = match variant {
        VariantId::Directed => 7 + slot * 13,
        VariantId::Baseline | VariantId::GraphicsStage => slot * 5,
    };
    let rotated = if shift == 0 {
        U64_BASE_A
    } else {
        rotate_halves(&U64_BASE_A, shift)
    };
    std::array::from_fn(|i| split_u64(rotated[i]))
}

pub fn scalar_u32_inputs(variant: VariantId) -> &'static [u32] {
    match variant {
        VariantId::Baseline | VariantId::GraphicsStage => &SCALAR_U32_BASELINE,
        VariantId::Directed => &SCALAR_U32_DIRECTED,
    }
}

pub fn scalar_u64_inputs(variant: VariantId) -> &'static [u64] {
    match variant {
        VariantId::Baseline | VariantId::GraphicsStage => &SCALAR_U64_BASELINE,
        VariantId::Directed => &SCALAR_U64_DIRECTED,
    }
}

pub fn directed_exec_masks(wave: Wave) -> &'static [u64] {
    match wave {
        Wave::W64 => &EXEC_MASKS_W64,
        Wave::W32 => &EXEC_MASKS_W32,
    }
}

pub fn primary_directed_exec(wave: Wave) -> u64 {
    match wave {
        Wave::W64 => EXEC_W64_ALT_EVEN,
        Wave::W32 => EXEC_W32_ALT_EVEN,
    }
}

pub fn directed_exec_for_seed(wave: Wave, seed: u16) -> u64 {
    let masks = directed_exec_masks(wave);
    // Index 0 is the full mask; Directed selects strictly non-full masks.
    let non_full = &masks[1..];
    non_full[usize::from(seed) % non_full.len()]
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn f32_tables_cover_all_special_bit_patterns_in_first_32_lanes() {
        for variant in [VariantId::Baseline, VariantId::Directed] {
            let col = f32_column(variant, 0);
            let first32 = &col[..32];
            for required in [
                F32_POS_ZERO,
                F32_NEG_ZERO,
                F32_POS_INF,
                F32_NEG_INF,
                F32_POS_QNAN_CANON,
                F32_POS_QNAN_PAYLOAD2,
                F32_NEG_QNAN_CANON,
                F32_POS_SNAN_MIN,
                F32_NEG_SNAN_MIN,
                F32_POS_SUBNORMAL_MIN,
                F32_POS_SUBNORMAL_MAX,
                F32_NEG_SUBNORMAL_MIN,
                F32_NEG_SUBNORMAL_MAX,
                F32_POS_NORMAL_MIN,
                F32_BELOW_ONE,
                F32_ONE,
                F32_ABOVE_ONE,
                F32_HALFWAY_A,
                F32_HALFWAY_B,
                F32_MAX_BITS,
                F32_MIN_BITS,
                0x3e80_0000,
                0x3f00_0000,
                0x3fc0_0000,
                0x4000_0000,
                0x4040_0000,
            ] {
                assert!(
                    first32.contains(&required),
                    "{variant:?} missing FP32 special {required:#010x} in lanes 0..32"
                );
            }
            let pos_qnan_payloads: BTreeSet<u32> = col
                .into_iter()
                .filter(|&w| (w & 0x7fc0_0000) == 0x7fc0_0000 && (w >> 31) == 0)
                .collect();
            assert!(pos_qnan_payloads.len() >= 3);
        }
    }

    #[test]
    fn f32_transcendental_baseline_is_strictly_positive_finite() {
        let col = f32_transcendental_column(VariantId::Baseline);
        for (lane, &bits) in col.iter().enumerate() {
            let v = f32::from_bits(bits);
            assert!(
                v.is_finite() && v > 0.0,
                "lane {lane} bits={bits:#010x} is not positive finite"
            );
        }
        for required in [0.25f32, 0.5, 1.0, 1.5, 2.0, 3.0] {
            assert!(col[..32].contains(&required.to_bits()));
        }
    }

    #[test]
    fn f16_packed_tables_cover_specials_and_distinct_halves() {
        for variant in [VariantId::Baseline, VariantId::Directed] {
            let col = f16_packed_column(variant, 0);
            let lo_first32: Vec<u16> = col[..32].iter().map(|&w| w as u16).collect();
            for required in [
                F16_POS_ZERO,
                F16_NEG_ZERO,
                F16_POS_INF,
                F16_NEG_INF,
                F16_POS_QNAN_CANON,
                F16_POS_QNAN_PAYLOAD,
                F16_NEG_QNAN_CANON,
                F16_POS_SNAN_MIN,
                F16_NEG_SNAN_MIN,
                F16_POS_SUBNORMAL_MIN,
                F16_POS_SUBNORMAL_MAX,
                F16_ONE,
                F16_NEG_ONE,
                F16_MAX_BITS,
            ] {
                assert!(
                    lo_first32.contains(&required),
                    "{variant:?} missing FP16 special {required:#06x} in lo16 lanes 0..32"
                );
            }
            let distinct_halves = col
                .iter()
                .filter(|&&w| (w as u16) != ((w >> 16) as u16))
                .count();
            assert!(distinct_halves >= 60);
        }
    }

    #[test]
    fn f64_pair_tables_cover_all_special_bit_patterns() {
        for variant in [VariantId::Baseline, VariantId::Directed] {
            let pairs = f64_pair_column(variant, 0);
            let words: Vec<u64> = pairs[..32]
                .iter()
                .map(|&[lo, hi]| u64::from(lo) | (u64::from(hi) << 32))
                .collect();
            for required in [
                F64_POS_ZERO,
                F64_NEG_ZERO,
                F64_POS_INF,
                F64_NEG_INF,
                F64_POS_QNAN_CANON,
                F64_POS_QNAN_PAYLOAD,
                F64_NEG_QNAN_CANON,
                F64_POS_SNAN_MIN,
                F64_NEG_SNAN_MIN,
                F64_POS_SUBNORMAL_MIN,
                F64_POS_SUBNORMAL_MAX,
                F64_ONE,
                F64_ONE_HALF,
                F64_NEG_TWO_QUARTER,
                F64_MAX_BITS,
            ] {
                assert!(
                    words.contains(&required),
                    "{variant:?} missing FP64 special {required:#018x}"
                );
            }
            assert_eq!(f64::from_bits(F64_ONE), 1.0);
            assert_eq!(f64::from_bits(F64_ONE_HALF), 1.5);
            assert_eq!(f64::from_bits(F64_NEG_TWO_QUARTER), -2.25);
            assert_eq!(f64::from_bits(F64_MAX_BITS), f64::MAX);
        }
    }

    #[test]
    fn integer_shift_and_carry_tables_cover_edges() {
        let u32s = u32_column(VariantId::Baseline, 0);
        for required in [
            0u32,
            1,
            2,
            0x7fff_ffff,
            0x8000_0000,
            0xffff_ffff,
            0x5555_5555,
            0xaaaa_aaaa,
            0x0000_ffff,
            0xffff_0000,
        ] {
            assert!(u32s[..32].contains(&required));
        }
        let shifts = u32_shift_column(VariantId::Baseline);
        for required in [0u32, 1, 15, 16, 31, 32, 63] {
            assert!(shifts[..32].contains(&required));
        }
        let (lhs, rhs) = u32_carry_pair(VariantId::Baseline);
        let carries = (0..32)
            .filter(|&i| lhs[i].overflowing_add(rhs[i]).1)
            .count();
        let borrows = (0..32)
            .filter(|&i| lhs[i].overflowing_sub(rhs[i]).1)
            .count();
        assert!(carries >= 8 && borrows >= 8);
    }

    #[test]
    fn directed_exec_masks_respect_wave_width_and_complementarity() {
        let w64 = directed_exec_masks(Wave::W64);
        assert!(w64.contains(&u64::MAX));
        assert!(w64.contains(&EXEC_W64_ALT_EVEN));
        assert!(w64.contains(&EXEC_W64_LANE0));
        assert!(w64.contains(&EXEC_W64_LANE31));
        assert!(w64.contains(&EXEC_W64_CROSS_HALF));
        assert_eq!(EXEC_W64_SPARSE_A ^ EXEC_W64_SPARSE_B, u64::MAX);

        let w32 = directed_exec_masks(Wave::W32);
        assert!(w32.iter().all(|&m| m <= u32::MAX as u64));
        assert!(w32.contains(&(u32::MAX as u64)));
        assert!(w32.contains(&EXEC_W32_ALT_EVEN));
        assert!(w32.contains(&EXEC_W32_LANE0));
        assert!(w32.contains(&EXEC_W32_LANE31));
        assert_eq!(EXEC_W32_SPARSE_A ^ EXEC_W32_SPARSE_B, u32::MAX as u64);
    }

    #[test]
    fn dst_sentinel_is_unique_across_regs_and_lanes() {
        let mut seen = BTreeSet::new();
        for reg in 0u8..64 {
            for lane in 0u32..64 {
                let s = dst_sentinel(reg, lane);
                assert_eq!(s, 0x5a00_0000 | ((reg as u32) << 8) | lane);
                assert!(seen.insert(s));
            }
        }
        assert_eq!(seen.len(), 64 * 64);
    }

    #[test]
    fn build_input_buffer_lays_out_columns_and_scalars_deterministically() {
        let mut spec = InputSpec::new();
        let c0 = spec.push_column(f32_column(VariantId::Baseline, 0));
        let c1 = spec.push_column(u32_column(VariantId::Baseline, 0));
        let s0 = spec.push_scalar(0x1234_5678);
        let s1 = spec.push_scalar(0x9abc_def0);
        assert_eq!(c0, 0);
        assert_eq!(c1, 1);
        assert_eq!(InputSpec::column_byte_offset(c0), 0);
        assert_eq!(InputSpec::column_byte_offset(c1), 256);
        assert_eq!(spec.scalar_byte_offset(s0), 512);
        assert_eq!(spec.scalar_byte_offset(s1), 516);

        let buf = build_input_buffer(&spec);
        assert_eq!(buf.len(), 520);
        let read_u32 = |off: usize| u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
        assert_eq!(read_u32(0), F32_BASE_A[0]);
        assert_eq!(read_u32(16 * 4), F32_BASE_A[16]);
        assert_eq!(read_u32(256 + 5 * 4), U32_BASE_A[5]);
        assert_eq!(read_u32(512), 0x1234_5678);
        assert_eq!(read_u32(516), 0x9abc_def0);

        let empty = build_input_buffer(&InputSpec::new());
        assert_eq!(empty.len(), COLUMN_BYTES as usize);
        assert!(empty.iter().all(|&b| b == 0));
    }
}
