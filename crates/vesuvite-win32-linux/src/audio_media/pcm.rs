use super::*;

const WAVE_FORMAT_PCM: u16 = 1;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
const EXTENSIBLE_CB_SIZE: u16 = 22;
const MAX_CHANNELS: u16 = 8;
const MIN_RATE: u32 = 8_000;
const MAX_RATE: u32 = 192_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SampleKind {
    Int,
    Float,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FormatError {
    Invalid,
    Unsupported,
}

/// The interleaved sample layout of a WAVE stream; `bits` is the container size, so 24-in-32 is `Int` with 32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PcmFormat {
    pub kind: SampleKind,
    pub bits: u16,
    pub channels: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WaveFormat {
    pub sample_rate: u32,
    pub pcm: PcmFormat,
}

impl PcmFormat {
    pub(super) const STEREO_F32: Self = Self {
        kind: SampleKind::Float,
        bits: 32,
        channels: 2,
    };

    pub(super) fn frame_bytes(self) -> usize {
        usize::from(self.channels) * usize::from(self.bits / 8)
    }

    /// Appends the whole frames in `bytes` as interleaved f32 in [-1, 1]; a trailing partial frame is ignored.
    pub(super) fn decode_into(self, bytes: &[u8], out: &mut Vec<f32>) {
        let width = usize::from(self.bits / 8);
        let whole = bytes.len() - bytes.len() % self.frame_bytes().max(1);
        let samples = bytes[..whole].chunks_exact(width);
        match (self.kind, self.bits) {
            (SampleKind::Int, 8) => out.extend(samples.map(|b| (f32::from(b[0]) - 128.0) / 128.0)),
            (SampleKind::Int, 16) => out.extend(
                samples.map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32_768.0),
            ),
            (SampleKind::Int, 24) => out.extend(samples.map(|b| {
                let v = i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8;
                v as f32 / 8_388_608.0
            })),
            (SampleKind::Int, 32) => out.extend(samples.map(|b| {
                (f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])) / 2_147_483_648.0) as f32
            })),
            (SampleKind::Float, 32) => {
                out.extend(samples.map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])))
            }
            _ => unreachable!("parse_wave_format only builds 8/16/24/32-bit int and 32-bit float"),
        }
    }
}

/// Classifies a WAVEFORMATEX plus its optional EXTENSIBLE tail; `Invalid` is a malformed header, `Unsupported` a valid one this mixer cannot play.
pub(super) fn parse_wave_format(
    base: WaveFormatEx,
    ext: Option<WaveFormatExtensible>,
) -> Result<WaveFormat, FormatError> {
    let (tag, channels, rate, bits, block_align) = (
        base.w_format_tag,
        base.n_channels,
        base.n_samples_per_sec,
        base.w_bits_per_sample,
        base.n_block_align,
    );
    if channels == 0 || rate == 0 || bits == 0 || bits % 8 != 0 {
        return Err(FormatError::Invalid);
    }
    if usize::from(block_align) != usize::from(channels) * usize::from(bits / 8) {
        return Err(FormatError::Invalid);
    }
    let kind = match tag {
        WAVE_FORMAT_PCM => SampleKind::Int,
        WAVE_FORMAT_IEEE_FLOAT => SampleKind::Float,
        WAVE_FORMAT_EXTENSIBLE => {
            let ext = ext.ok_or(FormatError::Invalid)?;
            let (valid_bits, sub_format) = (ext.valid_bits_per_sample, ext.sub_format);
            if valid_bits > bits {
                return Err(FormatError::Invalid);
            }
            if sub_format == KSDATAFORMAT_SUBTYPE_PCM {
                SampleKind::Int
            } else if sub_format == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT {
                SampleKind::Float
            } else {
                return Err(FormatError::Unsupported);
            }
        }
        _ => return Err(FormatError::Unsupported),
    };
    let width_ok = match kind {
        SampleKind::Int => matches!(bits, 8 | 16 | 24 | 32),
        SampleKind::Float => bits == 32,
    };
    if !width_ok || channels > MAX_CHANNELS || !(MIN_RATE..=MAX_RATE).contains(&rate) {
        return Err(FormatError::Unsupported);
    }
    Ok(WaveFormat {
        sample_rate: rate,
        pcm: PcmFormat {
            kind,
            bits,
            channels,
        },
    })
}

/// Reads a caller's WAVEFORMATEX, plus the EXTENSIBLE tail when `cbSize` says it is there; `p` must be readable that far.
pub(super) unsafe fn read_wave_format(p: *const WaveFormatEx) -> Result<WaveFormat, FormatError> {
    let base = unsafe { ptr::read_unaligned(p) };
    let ext = if base.w_format_tag == WAVE_FORMAT_EXTENSIBLE {
        if base.cb_size < EXTENSIBLE_CB_SIZE {
            return Err(FormatError::Invalid);
        }
        Some(unsafe { ptr::read_unaligned(p.cast::<WaveFormatExtensible>()) })
    } else {
        None
    };
    parse_wave_format(base, ext)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base(tag: u16, channels: u16, rate: u32, bits: u16) -> WaveFormatEx {
        let align = channels * (bits / 8);
        WaveFormatEx {
            w_format_tag: tag,
            n_channels: channels,
            n_samples_per_sec: rate,
            n_avg_bytes_per_sec: rate * u32::from(align),
            n_block_align: align,
            w_bits_per_sample: bits,
            cb_size: if tag == WAVE_FORMAT_EXTENSIBLE { 22 } else { 0 },
        }
    }

    fn extensible(channels: u16, bits: u16, valid: u16, sub: [u8; 16]) -> WaveFormatExtensible {
        WaveFormatExtensible {
            format: base(WAVE_FORMAT_EXTENSIBLE, channels, 48_000, bits),
            valid_bits_per_sample: valid,
            dw_channel_mask: 0x3,
            sub_format: sub,
        }
    }

    fn parse_ext(e: WaveFormatExtensible) -> Result<WaveFormat, FormatError> {
        parse_wave_format(e.format, Some(e))
    }

    fn pcm(kind: SampleKind, bits: u16, channels: u16) -> PcmFormat {
        PcmFormat {
            kind,
            bits,
            channels,
        }
    }

    #[test]
    fn extensible_subformat_decides_int_versus_float_at_32_bits() {
        let int = parse_ext(extensible(2, 32, 32, KSDATAFORMAT_SUBTYPE_PCM)).unwrap();
        assert_eq!(int.pcm, pcm(SampleKind::Int, 32, 2));
        let float = parse_ext(extensible(2, 32, 32, KSDATAFORMAT_SUBTYPE_IEEE_FLOAT)).unwrap();
        assert_eq!(float.pcm, pcm(SampleKind::Float, 32, 2));
        assert_eq!(float.sample_rate, 48_000);
    }

    #[test]
    fn plain_tags_and_packed_24_in_32_are_classified() {
        let p16 = parse_wave_format(base(1, 2, 44_100, 16), None).unwrap();
        assert_eq!(p16.pcm, pcm(SampleKind::Int, 16, 2));
        let f32_ = parse_wave_format(base(3, 1, 48_000, 32), None).unwrap();
        assert_eq!(f32_.pcm, pcm(SampleKind::Float, 32, 1));
        let p24 = parse_ext(extensible(2, 32, 24, KSDATAFORMAT_SUBTYPE_PCM)).unwrap();
        assert_eq!(p24.pcm, pcm(SampleKind::Int, 32, 2));
    }

    #[test]
    fn unsupported_layouts_are_rejected_not_reinterpreted() {
        let other_sub = [0x11; 16];
        assert_eq!(
            parse_ext(extensible(2, 32, 32, other_sub)),
            Err(FormatError::Unsupported)
        );
        assert_eq!(
            parse_wave_format(base(2, 2, 48_000, 16), None),
            Err(FormatError::Unsupported)
        );
        assert_eq!(
            parse_wave_format(base(3, 2, 48_000, 64), None),
            Err(FormatError::Unsupported)
        );
        assert_eq!(
            parse_wave_format(base(1, 9, 48_000, 16), None),
            Err(FormatError::Unsupported)
        );
        assert_eq!(
            parse_wave_format(base(1, 2, 4_000, 16), None),
            Err(FormatError::Unsupported)
        );
        assert_eq!(
            parse_ext(extensible(2, 16, 16, KSDATAFORMAT_SUBTYPE_IEEE_FLOAT)),
            Err(FormatError::Unsupported)
        );
    }

    #[test]
    fn malformed_headers_are_invalid() {
        assert_eq!(
            parse_wave_format(base(1, 0, 48_000, 16), None),
            Err(FormatError::Invalid)
        );
        let mut wrong_align = base(1, 2, 48_000, 16);
        wrong_align.n_block_align = 6;
        assert_eq!(parse_wave_format(wrong_align, None), Err(FormatError::Invalid));
        assert_eq!(
            parse_wave_format(base(WAVE_FORMAT_EXTENSIBLE, 2, 48_000, 32), None),
            Err(FormatError::Invalid)
        );
        assert_eq!(
            parse_ext(extensible(2, 16, 24, KSDATAFORMAT_SUBTYPE_PCM)),
            Err(FormatError::Invalid)
        );
    }

    #[test]
    fn read_wave_format_honours_cb_size_before_touching_the_tail() {
        let ext = extensible(2, 32, 32, KSDATAFORMAT_SUBTYPE_PCM);
        let ok = unsafe { read_wave_format((&ext as *const WaveFormatExtensible).cast()) };
        assert_eq!(ok.unwrap().pcm, pcm(SampleKind::Int, 32, 2));
        let mut short = ext;
        short.format.cb_size = 0;
        let bad = unsafe { read_wave_format((&short as *const WaveFormatExtensible).cast()) };
        assert_eq!(bad, Err(FormatError::Invalid));
    }

    fn decode(format: PcmFormat, bytes: &[u8]) -> Vec<f32> {
        let mut out = Vec::new();
        format.decode_into(bytes, &mut out);
        out
    }

    #[test]
    fn int32_full_scale_is_unity_not_float_reinterpretation() {
        let bytes: Vec<u8> = [i32::MAX, i32::MIN, 0, 0x4000_0000]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let out = decode(pcm(SampleKind::Int, 32, 2), &bytes);
        assert_eq!(out, [1.0, -1.0, 0.0, 0.5]);
    }

    #[test]
    fn int16_int24_and_u8_decode_to_unit_range() {
        let s16: Vec<u8> = [i16::MIN, 16_384, i16::MAX]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let out = decode(pcm(SampleKind::Int, 16, 1), &s16);
        assert_eq!(out[0], -1.0);
        assert_eq!(out[1], 0.5);
        assert!((out[2] - 32_767.0 / 32_768.0).abs() < 1e-9);
        let s24 = [0x00, 0x00, 0x80, 0x00, 0x00, 0x40, 0xFF, 0xFF, 0x7F];
        let out = decode(pcm(SampleKind::Int, 24, 1), &s24);
        assert_eq!(out[..2], [-1.0, 0.5]);
        assert!((out[2] - 8_388_607.0 / 8_388_608.0).abs() < 1e-9);
        let out = decode(pcm(SampleKind::Int, 8, 1), &[0, 128, 255]);
        assert_eq!(out[..2], [-1.0, 0.0]);
        assert!((out[2] - 127.0 / 128.0).abs() < 1e-9);
    }

    #[test]
    fn float32_passes_through_and_partial_frames_are_dropped() {
        let bytes: Vec<u8> = [0.25f32, -0.75, 0.5]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let out = decode(PcmFormat::STEREO_F32, &bytes);
        assert_eq!(out, [0.25, -0.75]);
        assert_eq!(PcmFormat::STEREO_F32.frame_bytes(), 8);
    }
}
