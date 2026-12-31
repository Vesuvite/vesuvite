#[path = "ledger.rs"]
pub mod ledger;

use crate::{capture::VERTICES, corpus_diff::VendorFp, device::DeviceId, draw::Batch};
use std::collections::BTreeMap;

pub const REPEATS: usize = 8;
pub type Frame = Vec<Vec<u8>>;
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Key {
    device: DeviceId,
    wave: u32,
    repeat: usize,
}
pub fn manifest(rtx: &DeviceId, radv: &DeviceId) -> Vec<Key> {
    manifest_with_repeats(rtx, radv, REPEATS)
}

pub fn manifest_with_repeats(rtx: &DeviceId, radv: &DeviceId, repeats: usize) -> Vec<Key> {
    [(rtx, 32), (radv, 64), (radv, 32)]
        .into_iter()
        .flat_map(|(id, wave)| {
            (0..repeats).map(move |repeat| Key {
                device: id.clone(),
                wave,
                repeat,
            })
        })
        .collect()
}

#[derive(Default)]
pub struct Runs {
    baseline: Option<Frame>,
    frames: BTreeMap<Key, Frame>,
}
#[derive(Clone, Copy)]
pub enum Target {
    Pixel { input_bytes: usize },
    Pair { colors: usize, depth: bool },
    DepthOnly { uav_regions: usize },
    Mesh { varying_bytes: usize },
    Vertex,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JudgeOutcome {
    pub verdict: String,
    pub pixel_contributed: bool,
    pub depth_contributed: bool,
    pub uav_contributed: bool,
    pub stage_tap_contributed: bool,
    pub tap_summary: Option<crate::capture::StageTapSummary>,
}

#[derive(Clone, Debug, Default)]
pub struct DetailedDiff {
    pub split_class: Option<String>,
    pub rtx32_eq_radv64: Option<bool>,
    pub rtx32_eq_radv32: Option<bool>,
    pub radv64_eq_radv32: Option<bool>,
    pub max_ulp: Option<u64>,
    pub max_abs_diff: Option<f64>,
    pub has_nan_or_inf_diff: bool,
    pub has_huge_hdr_diff: bool,
    pub has_zero_vs_nonzero: bool,
    pub has_sign_flip: bool,
    pub first_diff_region: Option<String>,
    pub concrete_samples: Vec<String>,
    pub unstable_modes: Vec<String>,
    pub written_regions: usize,
    pub total_regions: usize,
}

impl Target {
    pub fn depth_contributed(self, base: &Frame, out: &Frame) -> bool {
        match self {
            Self::Pair { depth: true, .. } | Self::DepthOnly { .. } => {
                !base.is_empty() && base[base.len() - 1] != out[base.len() - 1]
            }
            _ => false,
        }
    }

    pub fn uav_contributed(self, base: &Frame, out: &Frame, has_tap: bool) -> bool {
        match self {
            Self::DepthOnly { uav_regions } => {
                let end = base.len().saturating_sub(1);
                let start = end.saturating_sub(uav_regions);
                start < end && base[start..end] != out[start..end]
            }
            Self::Pair { colors, depth } => {
                let color_end = base.len().saturating_sub(usize::from(depth));
                let color_start = color_end.saturating_sub(colors);
                let uav_start = usize::from(has_tap);
                uav_start < color_start && base[uav_start..color_start] != out[uav_start..color_start]
            }
            _ => false,
        }
    }

    pub fn pixel_contributed(self, base: &Frame, out: &Frame) -> bool {
        match self {
            Self::Pixel { input_bytes } => {
                let outputs = base.len() - usize::from(input_bytes != 0);
                base[..outputs] != out[..outputs]
            }
            Self::Pair { colors, depth, .. } => {
                let end = base.len().saturating_sub(usize::from(depth));
                let start = end.saturating_sub(colors);
                (colors > 0 && base[start..end] != out[start..end])
                    || (depth && !base.is_empty() && base[base.len() - 1] != out[base.len() - 1])
            }
            Self::DepthOnly { .. } => self.depth_contributed(base, out),
            Self::Mesh { .. } | Self::Vertex => false,
        }
    }

    pub fn stage_tap_contributed(self, base: &Frame, out: &Frame) -> bool {
        match self {
            Self::Pair { .. } | Self::DepthOnly { .. } => false,
            Self::Mesh { varying_bytes: n } => {
                n > 0 && !out.is_empty() && out[0].len() >= n && base[0][..n] != out[0][..n]
            }
            Self::Vertex => {
                let field = VERTICES as usize * 32;
                !out.is_empty()
                    && out[0].len() >= field
                    && out[0].len().is_multiple_of(field)
                    && (0..VERTICES as usize).all(|row| {
                        (row * 32..out[0].len())
                            .step_by(field)
                            .any(|i| out[0][i..i + 32] != base[0][i..i + 32])
                    })
            }
            Self::Pixel { .. } => false,
        }
    }

    pub fn contributed(self, base: &Frame, out: &Frame) -> bool {
        match self {
            Self::Pixel { .. } => self.pixel_contributed(base, out),
            Self::Pair { .. } => {
                self.pixel_contributed(base, out)
                    || self.uav_contributed(base, out, true)
                    || self.stage_tap_contributed(base, out)
            }
            Self::DepthOnly { .. } => {
                self.depth_contributed(base, out)
                    || self.uav_contributed(base, out, true)
                    || self.stage_tap_contributed(base, out)
            }
            Self::Mesh { .. } | Self::Vertex => self.stage_tap_contributed(base, out),
        }
    }
}
pub const EXACT: &str = "EXACT";
pub const EMPTY: &str = "CLEAR";
impl Runs {
    pub fn add(&mut self, device: &DeviceId, wave: u32, b: Batch) -> Result<(), String> {
        if b.baseline.is_empty() || b.baseline.iter().all(Vec::is_empty) {
            return Err("no output regions".into());
        }
        let base = self.baseline.get_or_insert_with(|| b.baseline.clone());
        if *base != b.baseline {
            return Err("fixture baseline changed".into());
        }
        for (repeat, frame) in b.outputs.into_iter().enumerate() {
            let key = Key {
                device: device.clone(),
                wave,
                repeat,
            };
            if frame.len() != base.len()
                || frame
                    .iter()
                    .zip(base.iter())
                    .any(|(x, y)| x.len() != y.len() || x.len() % 4 != 0)
            {
                return Err(format!("truncated or stray regions {key:?}"));
            }
            if self.frames.insert(key.clone(), frame).is_some() {
                return Err(format!("duplicate run {key:?}"));
            }
        }
        Ok(())
    }

    pub fn judge(
        &self,
        expected: &[Key],
        target: Target,
        floats: &[Vec<bool>],
    ) -> Result<String, String> {
        self.judge_with_tap(expected, target, floats, None)
            .map(|o| o.verdict)
    }

    pub fn judge_with_tap(
        &self,
        expected: &[Key],
        target: Target,
        floats: &[Vec<bool>],
        tap_layout: Option<&crate::capture::Layout>,
    ) -> Result<JudgeOutcome, String> {
        if expected.len() < 3
            || expected.len() % 3 != 0
            || self.frames.len() != expected.len()
        {
            return Err(format!(
                "incomplete manifest: {}/{}",
                self.frames.len(),
                expected.len()
            ));
        }
        let repeats = expected.len() / 3;
        let frames = expected
            .iter()
            .map(|id| {
                self.frames
                    .get(id)
                    .ok_or_else(|| format!("missing {id:?} or stray readback"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let base = self.baseline.as_ref().ok_or("missing baseline")?;
        if floats.len() != base.len()
            || floats.iter().zip(base).any(|(f, b)| 4 * f.len() != b.len())
        {
            return Err("float word typing does not match the output regions".into());
        }
        let first = [frames[0], frames[repeats], frames[2 * repeats]];
        let gpus = format!(
            "gpus=[{} w32, {} w64/w32]",
            expected[0].device.name, expected[repeats].device.name
        );
        let tap_detail = |cmp: [&Frame; 3]| -> String {
            let Some(layout) = tap_layout else {
                return String::new();
            };
            let active = layout.active_bytes.min(cmp[0][0].len());
            if cmp[0][0][..active] == cmp[1][0][..active]
                && cmp[0][0][..active] == cmp[2][0][..active]
            {
                return String::new();
            }
            let detail = crate::capture::describe_stage_tap_diff(
                layout,
                &cmp[0][0],
                &cmp[1][0],
                &cmp[2][0],
            );
            if detail.is_empty() {
                String::new()
            } else {
                format!(" stage_tap=[{detail}]")
            }
        };
        let fail_outcome = |verdict: String| JudgeOutcome {
            verdict,
            pixel_contributed: false,
            depth_contributed: false,
            uav_contributed: false,
            stage_tap_contributed: false,
            tap_summary: None,
        };
        for (i, frame) in frames.iter().enumerate() {
            let mode = i / repeats;
            if !frames_equal(frame, first[mode], base.len(), tap_layout) {
                let mut alt = first;
                alt[mode] = frame;
                let key = &expected[i];
                let mut extra = String::new();
                if let Some(layout) = tap_layout {
                    let pair_diff = crate::capture::describe_stage_tap_pair_diff(
                        layout,
                        &first[mode][0],
                        &frame[0],
                    );
                    if !pair_diff.is_empty() {
                        extra.push_str(&format!(
                            " repeat_tap=[{} w{} rep0_vs_rep{}: {pair_diff}]",
                            key.device.name, key.wave, key.repeat
                        ));
                    }
                    if let Err(e) = crate::capture::parse_stage_tap(layout, &base[0], &first[mode][0])
                    {
                        extra.push_str(&format!(
                            " malformed=[{} w{} rep=0: {e}]",
                            key.device.name, key.wave
                        ));
                    }
                    if let Err(e) = crate::capture::parse_stage_tap(layout, &base[0], &frame[0]) {
                        extra.push_str(&format!(
                            " malformed=[{} w{} rep={}: {e}]",
                            key.device.name, key.wave, key.repeat
                        ));
                    }
                }
                return Ok(fail_outcome(format!(
                    "UNSTABLE [{} w{} repeat={}] {:?} first vs repeat {} {}{}{} {gpus}",
                    key.device.name,
                    key.wave,
                    key.repeat,
                    key,
                    diffs_clipped([first[mode], frame, frame], base.len(), tap_layout),
                    diffs_clipped(alt, base.len(), tap_layout),
                    extra,
                    tap_detail(alt)
                )));
            }
        }
        let tap_summaries = if let Some(layout) = tap_layout {
            let mut parsed = Vec::with_capacity(3);
            let mut malformed = Vec::new();
            for (mode, f) in first.iter().enumerate() {
                let key = &expected[mode * repeats];
                match crate::capture::parse_stage_tap(layout, &base[0], &f[0]) {
                    Ok(s) => parsed.push(s),
                    Err(e) => {
                        malformed.push(format!("[{} w{}] {e}", key.device.name, key.wave));
                    }
                }
            }
            if !malformed.is_empty() {
                return Err(format!(
                    "malformed stage tap: {} {gpus}",
                    malformed.join("; ")
                ));
            }
            Some(parsed)
        } else {
            None
        };
        let outputs = match target {
            Target::Pixel { input_bytes: 0 } => {
                eprintln!("PS inputs: no raster input loads");
                base.len()
            }
            Target::Pixel { input_bytes } => {
                if let Some(verdict) = compare_inputs(base, first, input_bytes)? {
                    return Ok(fail_outcome(verdict));
                }
                base.len() - 1
            }
            _ => base.len(),
        };
        let ab = frames_equal(first[0], first[1], outputs, tap_layout);
        let bc = frames_equal(first[1], first[2], outputs, tap_layout);
        let ac = frames_equal(first[0], first[2], outputs, tap_layout);
        let tap_presence_and_meta_equal = |x: &Frame, y: &Frame| -> bool {
            let Some(layout) = tap_layout else {
                return true;
            };
            let start = layout.presence_word_offset * 4;
            let end = layout.active_bytes;
            x[0][start..end] == y[0][start..end]
        };
        let tolerated = match (ab, bc, ac) {
            (true, true, true) => None,
            (false, true, false) => {
                let fp = if tap_presence_and_meta_equal(first[0], first[1]) {
                    vendor_fp(first[0], first[1], outputs, floats, tap_layout)
                } else {
                    None
                };
                match fp {
                    Some(fp) => Some(fp),
                    None => {
                        return Ok(fail_outcome(format!(
                            "VENDOR SPLIT {}{} {gpus}",
                            diffs_clipped(first, outputs, tap_layout),
                            tap_detail(first)
                        )));
                    }
                }
            }
            (false, false, true) => {
                return Ok(fail_outcome(format!(
                    "WAVE LOWERING {}{} {gpus}",
                    diffs_clipped(first, outputs, tap_layout),
                    tap_detail(first)
                )));
            }
            (true, false, false) => {
                return Ok(fail_outcome(format!(
                    "RADV W32 CONTROL DIFFERS {}{} {gpus}",
                    diffs_clipped(first, outputs, tap_layout),
                    tap_detail(first)
                )));
            }
            _ => {
                return Ok(fail_outcome(format!(
                    "MIXED {}{} {gpus}",
                    diffs_clipped(first, outputs, tap_layout),
                    tap_detail(first)
                )));
            }
        };
        let has_tap = tap_layout.is_some();
        let depth_contributed = frames.iter().all(|f| target.depth_contributed(base, f));
        let uav_contributed = frames
            .iter()
            .all(|f| target.uav_contributed(base, f, has_tap));
        let pixel_contributed = match target {
            Target::Pair { .. } => {
                frames.iter().all(|f| target.pixel_contributed(base, f)) || uav_contributed
            }
            Target::DepthOnly { .. } => false,
            _ => frames.iter().all(|f| target.pixel_contributed(base, f)),
        };
        let stage_tap_contributed = if let (Some(layout), Some(summaries)) =
            (tap_layout, tap_summaries.as_ref())
        {
            match target {
                Target::Pair { .. } | Target::DepthOnly { .. } | Target::Mesh { .. } => {
                    summaries.iter().all(|s| s.has_varying_exports())
                }
                Target::Vertex => first.iter().all(|f| layout.all_vertex_rows_written(&f[0])),
                Target::Pixel { .. } => false,
            }
        } else {
            frames.iter().all(|f| target.stage_tap_contributed(base, f))
        };
        let contributed = match target {
            Target::Pixel { .. } => pixel_contributed,
            Target::Pair { .. } => {
                pixel_contributed || depth_contributed || uav_contributed || stage_tap_contributed
            }
            Target::DepthOnly { .. } => {
                depth_contributed || uav_contributed || stage_tap_contributed
            }
            Target::Mesh { .. } | Target::Vertex => stage_tap_contributed,
        };
        let tap_summary = tap_summaries.and_then(|mut v| (!v.is_empty()).then(|| v.remove(0)));
        if !contributed {
            return Ok(JudgeOutcome {
                verdict: EMPTY.into(),
                pixel_contributed,
                depth_contributed,
                uav_contributed,
                stage_tap_contributed,
                tap_summary,
            });
        }
        let verdict = tolerated.map_or_else(
            || EXACT.into(),
            |fp| {
                format!(
                    "{fp} {}{}",
                    diffs_clipped(first, outputs, tap_layout),
                    tap_detail(first)
                )
            },
        );
        Ok(JudgeOutcome {
            verdict,
            pixel_contributed,
            depth_contributed,
            uav_contributed,
            stage_tap_contributed,
            tap_summary,
        })
    }

    pub fn inspect_diff(
        &self,
        expected: &[Key],
        floats: &[Vec<bool>],
        region_names: &[String],
        tap_layout: Option<&crate::capture::Layout>,
    ) -> DetailedDiff {
        let mut out = DetailedDiff::default();
        if expected.len() < 3 || expected.len() % 3 != 0 {
            return out;
        }
        let Some(base) = self.baseline.as_ref() else {
            return out;
        };
        let repeats = expected.len() / 3;
        let frames: Vec<&Frame> = match expected
            .iter()
            .map(|id| self.frames.get(id))
            .collect::<Option<Vec<_>>>()
        {
            Some(f) => f,
            None => return out,
        };
        out.total_regions = base.len();
        let first = [frames[0], frames[repeats], frames[2 * repeats]];
        let mode_labels = ["rtx32", "radv64", "radv32"];
        for (mode, &label) in mode_labels.iter().enumerate() {
            let unstable = (1..repeats).any(|r| {
                !frames_equal(
                    frames[mode * repeats + r],
                    first[mode],
                    base.len(),
                    tap_layout,
                )
            });
            if unstable {
                out.unstable_modes.push(label.to_string());
            }
        }
        out.written_regions = (0..base.len())
            .filter(|&r| {
                let b = active_region(base, r, tap_layout);
                first
                    .iter()
                    .any(|f| active_region(f, r, tap_layout) != b)
            })
            .count();
        let ab = frames_equal(first[0], first[1], base.len(), tap_layout);
        let bc = frames_equal(first[1], first[2], base.len(), tap_layout);
        let ac = frames_equal(first[0], first[2], base.len(), tap_layout);
        out.rtx32_eq_radv64 = Some(ab);
        out.rtx32_eq_radv32 = Some(ac);
        out.radv64_eq_radv32 = Some(bc);
        out.split_class = match (ab, bc, ac) {
            (true, true, true) => None,
            (false, true, false) => Some("VENDOR_SPLIT".into()),
            (false, false, true) => Some("WAVE_LOWERING".into()),
            (true, false, false) => Some("RADV_W32_CONTROL_DIFF".into()),
            _ => Some("MIXED".into()),
        };
        let ordered_f32 = |u: u32| -> u32 {
            if u & 0x8000_0000 != 0 {
                !u
            } else {
                u ^ 0x8000_0000
            }
        };
        let mut max_ulp: Option<u64> = None;
        let mut max_abs: Option<f64> = None;
        for r in 0..base.len() {
            let slices = first.map(|f| active_region(f, r, tap_layout));
            let rname = region_names
                .get(r)
                .cloned()
                .unwrap_or_else(|| format!("region{r}"));
            let fmask = floats.get(r);
            for w_idx in 0..(slices[0].len() / 4) {
                let off = w_idx * 4;
                let [a, b, c] =
                    slices.map(|s| u32::from_le_bytes(s[off..off + 4].try_into().unwrap()));
                if a == b && a == c {
                    continue;
                }
                if out.first_diff_region.is_none() {
                    out.first_diff_region = Some(rname.clone());
                }
                let is_pack2_f16 = r == 0
                    && tap_layout.is_some_and(|l| {
                        l.cell_pack2_f16_mask.get(w_idx).copied().unwrap_or(false)
                    });
                let is_float = fmask.and_then(|m| m.get(w_idx)).copied().unwrap_or(false);
                if is_pack2_f16 {
                    let is_f16_nan = |h: u16| (h & 0x7fff) > 0x7c00;
                    let is_f16_inf = |h: u16| (h & 0x7fff) == 0x7c00;
                    let is_f16_zero_or_denorm = |h: u16| (h & 0x7fff) < 0x0400;
                    for (x, y) in [(a, b), (b, c), (a, c)] {
                        if x == y {
                            continue;
                        }
                        for (hx, hy) in [
                            ((x & 0xffff) as u16, (y & 0xffff) as u16),
                            ((x >> 16) as u16, (y >> 16) as u16),
                        ] {
                            if hx == hy {
                                continue;
                            }
                            if is_f16_nan(hx) != is_f16_nan(hy)
                                || is_f16_inf(hx) != is_f16_inf(hy)
                                || (is_f16_inf(hx) && is_f16_inf(hy) && (hx >> 15) != (hy >> 15))
                            {
                                out.has_nan_or_inf_diff = true;
                            }
                            if !(is_f16_zero_or_denorm(hx) && is_f16_zero_or_denorm(hy))
                                && (((hx & 0x7fff) == 0) != ((hy & 0x7fff) == 0))
                            {
                                out.has_zero_vs_nonzero = true;
                            }
                        }
                    }
                    if out.concrete_samples.len() < 4 {
                        out.concrete_samples.push(format!(
                            "{rname}[{w_idx}](pack2_f16): rtx32=0x{a:08x} radv64=0x{b:08x} radv32=0x{c:08x}"
                        ));
                    }
                } else if is_float {
                    for (x, y) in [(a, b), (b, c), (a, c)] {
                        if x == y {
                            continue;
                        }
                        let fx = f32::from_bits(x);
                        let fy = f32::from_bits(y);
                        if fx.is_nan() != fy.is_nan()
                            || fx.is_infinite() != fy.is_infinite()
                            || (fx.is_infinite()
                                && fy.is_infinite()
                                && fx.is_sign_positive() != fy.is_sign_positive())
                        {
                            out.has_nan_or_inf_diff = true;
                        } else if fx.is_finite() && fy.is_finite() {
                            let abs_d = (f64::from(fx) - f64::from(fy)).abs();
                            max_abs = Some(max_abs.map_or(abs_d, |cur| cur.max(abs_d)));
                            let ulp = u64::from(ordered_f32(x).abs_diff(ordered_f32(y)));
                            max_ulp = Some(max_ulp.map_or(ulp, |cur| cur.max(ulp)));
                            if abs_d > 100.0
                                || (fx.abs() > 1e4 && fy.abs() < 10.0)
                                || (fy.abs() > 1e4 && fx.abs() < 10.0)
                            {
                                out.has_huge_hdr_diff = true;
                            }
                            if (fx == 0.0) != (fy == 0.0) {
                                out.has_zero_vs_nonzero = true;
                            }
                            if fx != 0.0 && fy != 0.0 && fx.is_sign_positive() != fy.is_sign_positive()
                            {
                                out.has_sign_flip = true;
                            }
                        }
                    }
                    if out.concrete_samples.len() < 4 {
                        out.concrete_samples.push(format!(
                            "{rname}[{w_idx}]: rtx32={:.6}(0x{a:08x}) radv64={:.6}(0x{b:08x}) radv32={:.6}(0x{c:08x})",
                            f32::from_bits(a),
                            f32::from_bits(b),
                            f32::from_bits(c)
                        ));
                    }
                } else {
                    for (x, y) in [(a, b), (b, c), (a, c)] {
                        if x != y && ((x == 0) != (y == 0)) {
                            out.has_zero_vs_nonzero = true;
                        }
                    }
                    if out.concrete_samples.len() < 4 {
                        out.concrete_samples.push(format!(
                            "{rname}[{w_idx}]: rtx32=0x{a:08x} radv64=0x{b:08x} radv32=0x{c:08x}"
                        ));
                    }
                }
            }
        }
        out.max_ulp = max_ulp;
        out.max_abs_diff = max_abs;
        out
    }
}

fn active_region<'a>(
    frame: &'a Frame,
    region: usize,
    layout: Option<&crate::capture::Layout>,
) -> &'a [u8] {
    if region == 0
        && let Some(l) = layout
    {
        &frame[0][..l.active_bytes.min(frame[0].len())]
    } else {
        &frame[region]
    }
}

fn frames_equal(
    a: &Frame,
    b: &Frame,
    regions: usize,
    layout: Option<&crate::capture::Layout>,
) -> bool {
    (0..regions).all(|r| active_region(a, r, layout) == active_region(b, r, layout))
}

/// RTX wave32 regions `rtx` against the bit-exact RADV regions `radv`: every differing word must be an f32 word within the vendor float policy.
fn vendor_fp(
    rtx: &Frame,
    radv: &Frame,
    outputs: usize,
    floats: &[Vec<bool>],
    tap_layout: Option<&crate::capture::Layout>,
) -> Option<VendorFp> {
    let word = |c: &[u8]| u32::from_le_bytes(c.try_into().expect("4 bytes"));
    let mut fp = VendorFp::default();
    for region in 0..outputs {
        let x = active_region(rtx, region, tap_layout);
        let y = active_region(radv, region, tap_layout);
        let mask = &floats[region][..x.len() / 4];
        for (idx, ((p, q), &float)) in x
            .chunks_exact(4)
            .zip(y.chunks_exact(4))
            .zip(mask)
            .enumerate()
        {
            let (p, q) = (word(p), word(q));
            if p != q {
                let present = if region == 0
                    && let Some(l) = tap_layout
                {
                    idx < l.total_cells && {
                        let poff = (l.presence_word_offset + idx) * 4;
                        word(&rtx[0][poff..poff + 4]) == 1 && word(&radv[0][poff..poff + 4]) == 1
                    }
                } else {
                    true
                };
                let is_pack2_f16 = region == 0
                    && tap_layout.is_some_and(|l| {
                        l.cell_pack2_f16_mask.get(idx).copied().unwrap_or(false)
                    });
                if !(float && present) {
                    return None;
                }
                let admitted = if is_pack2_f16 {
                    fp.admit_pack2_f16(p, q)
                } else {
                    fp.admit(p, q)
                };
                if !admitted {
                    return None;
                }
            }
        }
    }
    Some(fp)
}
fn compare_inputs(
    base: &Frame,
    first: [&Frame; 3],
    input_bytes: usize,
) -> Result<Option<String>, String> {
    let region = base.len() - 1;
    if region == 0 || base[region].len() != input_bytes || !input_bytes.is_multiple_of(32) {
        return Err("invalid PS input region".into());
    }
    let taps = first.map(|f| &f[region]);
    let mut words = 0;
    for row in 0..input_bytes / 32 {
        let start = row * 32;
        let widths =
            taps.map(|tap| u32::from_le_bytes(tap[start + 16..start + 20].try_into().unwrap()));
        if widths[0] != widths[1] || widths[0] != widths[2] {
            return Ok(Some(format!(
                "PS INPUT COVERAGE DIFFERS row={row} widths={widths:?}"
            )));
        }
        let n = match widths[0] {
            crate::capture::CLEAR => continue,
            n @ 1..=4 => n as usize,
            _ => return Err("invalid PS input width".into()),
        };
        words += n;
        for i in (0..n * 4).step_by(4) {
            let bits = taps
                .map(|tap| u32::from_le_bytes(tap[start + i..start + i + 4].try_into().unwrap()));
            if bits[0] != bits[1] || bits[0] != bits[2] {
                return Ok(Some(format!(
                    "HOST INTERPOLATION DIFFERENCE row={row} component={} bits={bits:08x?}",
                    i / 4
                )));
            }
        }
    }
    if words == 0 {
        return Err("PS input tap unwritten".into());
    }
    eprintln!("PS inputs: {words} words bit-identical across all modes and repeats");

    Ok(None)
}

fn diffs_clipped(
    frames: [&Frame; 3],
    regions: usize,
    tap_layout: Option<&crate::capture::Layout>,
) -> String {
    let mut diffs = Vec::new();
    for region in 0..regions {
        let slices = frames.map(|f| active_region(f, region, tap_layout));
        for i in (0..slices[0].len()).step_by(4) {
            let [a, b, c] =
                slices.map(|s| u32::from_le_bytes(s[i..i + 4].try_into().unwrap()));
            if a != b || a != c {
                diffs.push(format!("region{region}[{}]={a:08x}/{b:08x}/{c:08x}", i / 4));
                if diffs.len() == 8 {
                    return diffs.join(" ");
                }
            }
        }
    }
    diffs.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    fn gpu(index: usize) -> DeviceId {
        DeviceId {
            index,
            uuid: [index as u8; 16],
            name: format!("GPU{index}"),
        }
    }
    fn keys() -> Vec<Key> {
        manifest(&gpu(0), &gpu(1))
    }
    fn frame(word: u32) -> Frame {
        vec![word.to_le_bytes().to_vec()]
    }
    fn batch(word: u32) -> Batch {
        Batch {
            baseline: frame(0),
            outputs: vec![frame(word); REPEATS],
        }
    }
    fn runs(words: [u32; 3]) -> Runs {
        let mut r = Runs::default();
        for (key, value) in keys().iter().step_by(REPEATS).zip(words).rev() {
            r.add(&key.device, key.wave, batch(value)).unwrap();
        }
        r
    }
    impl Runs {
        fn verdict(&self, expected: &[Key], target: Target) -> Result<String, String> {
            let ints = self
                .baseline
                .iter()
                .flatten()
                .map(|r| vec![false; r.len() / 4]);
            self.judge(expected, target, &ints.collect::<Vec<_>>())
        }
    }
    fn typed(words: [u32; 3], float: bool, target: Target) -> String {
        runs(words).judge(&keys(), target, &[vec![float]]).unwrap()
    }
    fn two_words(words: [[u32; 2]; 3]) -> Runs {
        let mut r = Runs::default();
        for (key, pair) in keys().iter().step_by(REPEATS).zip(words) {
            let frame = vec![
                pair.iter()
                    .flat_map(|w| w.to_le_bytes())
                    .collect::<Vec<_>>(),
            ];
            let b = Batch {
                baseline: vec![vec![0; 8]],
                outputs: vec![frame; REPEATS],
            };
            r.add(&key.device, key.wave, b).unwrap();
        }
        r
    }
    #[test]
    fn vendor_fp_policy_only_relaxes_rtx_against_bit_exact_radv_floats() {
        let px = Target::Pixel { input_bytes: 0 };
        let one = 1f32.to_bits();
        let nan = [0x7fff_ffff, 0xffc0_0000, 0xffc0_0000];
        for (words, float, want) in [
            ([one, one + 1, one], true, "WAVE LOWERING"),
            ([one, 0xffc0_0000, 0x7fff_ffff], true, "MIXED"),
            ([one + 2, one + 1, one], true, "MIXED"),
            ([0x7fc0_0000, one, one], true, "VENDOR SPLIT"),
            ([one, 0x7fc0_0000, 0x7fc0_0000], true, "VENDOR SPLIT"),
            ([one + 33, one, one], true, "VENDOR SPLIT"),
            (
                [0x7f80_0000, 0x7f7f_ffff, 0x7f7f_ffff],
                true,
                "VENDOR SPLIT",
            ),
            ([one | 1 << 31, one, one], true, "VENDOR SPLIT"),
            ([one + 1, one, one], false, "VENDOR SPLIT"),
            (nan, false, "VENDOR SPLIT"),
            (
                [one + 32, one, one],
                true,
                "VENDOR FP TOLERATED (max_ulp=32, both_nan=0, denorm_zero=0, words=1)",
            ),
            (
                nan,
                true,
                "VENDOR FP TOLERATED (max_ulp=0, both_nan=1, denorm_zero=0, words=1)",
            ),
            (
                [6, 0x8000_0000, 0x8000_0000],
                true,
                "VENDOR FP TOLERATED (max_ulp=0, both_nan=0, denorm_zero=1, words=1)",
            ),
        ] {
            let verdict = typed(words, float, px);
            assert!(
                verdict.starts_with(want),
                "{words:08x?} float={float}: {verdict}"
            );
        }
        assert_eq!(
            typed([6, 0, 0], true, px),
            EMPTY,
            "a tolerated diff still needs a contribution"
        );
        let mesh = Target::Mesh { varying_bytes: 4 };
        assert!(
            typed(nan, true, mesh).starts_with("VENDOR FP TOLERATED"),
            "F54 capture NaN payloads"
        );
        assert!(
            typed(nan, false, mesh).starts_with("VENDOR SPLIT"),
            "untyped capture words stay exact"
        );
        let mixed = two_words([[one + 1, 7], [one, 8], [one, 8]]);
        assert!(
            mixed
                .judge(&keys(), px, &[vec![true, false]])
                .unwrap()
                .starts_with("VENDOR SPLIT")
        );
        let float_only = two_words([[one + 1, 8], [one, 8], [one, 8]]);
        let verdict = float_only.judge(&keys(), px, &[vec![true, false]]).unwrap();
        assert!(
            verdict.starts_with("VENDOR FP TOLERATED (max_ulp=1,"),
            "{verdict}"
        );
        for bad in [vec![], vec![vec![true]], vec![vec![true, false], vec![]]] {
            assert!(float_only.judge(&keys(), px, &bad).is_err(), "{bad:?}");
        }
    }
    #[test]
    fn float_masks_follow_their_own_region_among_equal_sized_ones() {
        let px = Target::Pixel { input_bytes: 0 };
        let one = 1f32.to_bits();
        let regions = |rtx: [u32; 2]| {
            let mut r = Runs::default();
            for (key, pair) in keys()
                .iter()
                .step_by(REPEATS)
                .zip([rtx, [one, 9], [one, 9]])
            {
                let frame: Frame = pair.iter().map(|w| w.to_le_bytes().to_vec()).collect();
                let b = Batch {
                    baseline: vec![vec![0; 4]; 2],
                    outputs: vec![frame; REPEATS],
                };
                r.add(&key.device, key.wave, b).unwrap();
            }
            r
        };
        let (float_then_int, int_then_float) =
            (vec![vec![true], vec![false]], vec![vec![false], vec![true]]);
        let float_diff = regions([one + 1, 9]);
        let int_diff = regions([one, 10]);
        let tolerated = |r: &Runs, masks: &[Vec<bool>]| {
            r.judge(&keys(), px, masks)
                .unwrap()
                .starts_with("VENDOR FP TOLERATED")
        };
        assert!(tolerated(&float_diff, &float_then_int));
        assert!(
            !tolerated(&float_diff, &int_then_float),
            "the float region's mask, not its neighbour's"
        );
        assert!(
            !tolerated(&int_diff, &float_then_int),
            "the integer region stays bit-exact"
        );
        assert!(
            !tolerated(&regions([one + 1, 10]), &float_then_int),
            "an integer split fails beside a tolerable float one"
        );
    }
    #[test]
    fn independent_pairs_and_exact_stability() {
        for (words, want) in [
            ([1, 1, 1], EXACT),
            ([1, 2, 1], "WAVE LOWERING"),
            ([1, 2, 2], "VENDOR SPLIT"),
            ([1, 2, 3], "MIXED"),
            ([1, 1, 2], "RADV W32 CONTROL DIFFERS"),
            ([0, 0, 0], EMPTY),
        ] {
            let verdict = runs(words)
                .verdict(&keys(), Target::Pixel { input_bytes: 0 })
                .unwrap();
            assert!(verdict.starts_with(want), "{words:?}: {verdict}");
        }
        for key in keys() {
            let mut r = runs([1, 2, 3]);
            r.frames.insert(key, frame(7));
            assert!(
                r.verdict(&keys(), Target::Pixel { input_bytes: 0 })
                    .unwrap()
                    .starts_with("UNSTABLE")
            );
        }
    }
    #[test]
    fn manifest_refuses_missing_duplicate_stray_and_truncated() {
        let expected = keys();
        assert_eq!(expected.len(), 24);
        for key in &expected {
            let mut r = runs([1; 3]);
            assert!(r.add(&key.device, key.wave, batch(1)).is_err());
            r.frames.remove(key);
            assert!(
                r.verdict(&expected, Target::Pixel { input_bytes: 0 })
                    .is_err()
            );
            let mut stray = key.clone();
            stray.device.uuid[0] ^= 1;
            r.frames.insert(stray, frame(1));
            assert!(
                r.verdict(&expected, Target::Pixel { input_bytes: 0 })
                    .is_err()
            );
            for bad in [
                vec![],
                vec![vec![]],
                vec![vec![0; 3]],
                vec![vec![1; 8]],
                vec![vec![1; 4]; 2],
            ] {
                let mut b = batch(1);
                b.outputs[key.repeat] = bad;
                assert!(Runs::default().add(&key.device, key.wave, b).is_err());
            }
        }
        let mut r = runs([1; 3]);
        r.frames.insert(
            Key {
                repeat: REPEATS,
                ..expected[0].clone()
            },
            frame(1),
        );
        assert!(
            r.verdict(&expected, Target::Pixel { input_bytes: 0 })
                .is_err()
        );
    }
    #[test]
    fn clear_or_passthrough_never_proves_stage_contribution() {
        let mesh = Target::Mesh { varying_bytes: 4 };
        let base = vec![vec![0; 8], vec![0; 4]];
        let mut out = base.clone();
        out[0][4] = 1;
        out[1][0] = 1;
        assert!(!mesh.contributed(&base, &out));
        out[0][0] = 1;
        assert!(mesh.contributed(&base, &out));
        let base = vec![vec![0; VERTICES as usize * 32]];
        let mut out = vec![vec![1; VERTICES as usize * 32]];
        assert!(Target::Vertex.contributed(&base, &out));
        out[0][0..32].fill(0);
        assert!(!Target::Vertex.contributed(&base, &out));
        assert!(!(Target::Pixel { input_bytes: 0 }).contributed(&base, &base));
    }

    #[test]
    fn ps_inputs_precede_output_verdict_and_never_count_as_output() {
        use crate::capture::CLEAR;
        let target = Target::Pixel { input_bytes: 32 };
        let with_inputs = |outputs, inputs: [u32; 3]| {
            let mut r = runs(outputs);
            let clear = CLEAR.to_le_bytes().repeat(8);
            r.baseline.as_mut().unwrap().push(clear.clone());
            for (i, key) in keys().iter().enumerate() {
                let mut tap = clear.clone();
                tap[..4].copy_from_slice(&inputs[i / REPEATS].to_le_bytes());
                tap[16..20].copy_from_slice(&1u32.to_le_bytes());
                r.frames.get_mut(key).unwrap().push(tap);
            }
            r
        };
        for (outputs, inputs, want) in [
            ([1, 2, 2], [7, 7, 7], "VENDOR SPLIT"),
            ([1, 2, 2], [7, 8, 8], "HOST INTERPOLATION DIFFERENCE"),
            ([1, 1, 1], [7, 7, 8], "HOST INTERPOLATION DIFFERENCE"),
            ([0, 0, 0], [CLEAR; 3], EMPTY),
            ([1, 1, 1], [CLEAR; 3], EXACT),
        ] {
            let verdict = with_inputs(outputs, inputs)
                .verdict(&keys(), target)
                .unwrap();
            assert!(verdict.starts_with(want), "{verdict}");
        }
        let mut r = with_inputs([1, 2, 2], [0; 3]);
        for f in r.frames.values_mut() {
            f[1] = CLEAR.to_le_bytes().repeat(8);
        }
        assert!(r.verdict(&keys(), target).is_err());
        for key in keys().iter().take(REPEATS) {
            r.frames.get_mut(key).unwrap()[1][16..20].copy_from_slice(&1u32.to_le_bytes());
        }
        assert!(
            r.verdict(&keys(), target)
                .unwrap()
                .starts_with("PS INPUT COVERAGE DIFFERS")
        );
    }

    #[test]
    fn paired_stage_export_tap_verifies_offscreen_draw_and_catches_tampering() {
        use crate::asm::*;
        use crate::capture::{CLEAR, mirror};
        use vesuvite_shader::emit_spirv::types::builtin;

        let mut a = Asm::new();
        a.push(vop1(op::V_MOV_B32, 1, INLINE_ONE_F));
        a.push2(exp(EXP_POS0, [1; 4], 15, true, false));
        let mut s = crate::oracle::translate_container(
            "judge_pair_ms",
            &crate::container::ms_container(&a.finish(), 64, 3, 1, 0, 2, true, false),
            32,
        )
        .unwrap();
        let layout = mirror(&mut s).unwrap();
        let meta_off = layout.mesh_counts_byte_offset().expect("mesh counts offset");
        let pos_field = layout
            .fields
            .iter()
            .find(|f| f.builtin == Some(builtin::POSITION))
            .expect("position field");
        let cull_field = layout
            .fields
            .iter()
            .find(|f| f.builtin == Some(builtin::CULL_PRIMITIVE_EXT))
            .expect("cull field");
        let tap_base = layout.baseline();
        let color_base = CLEAR.to_le_bytes().repeat(4);

        let write_u32 = |buf: &mut [u8], off: usize, v: u32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        let write_cell = |buf: &mut [u8], field: &crate::capture::ExportField, row: u32, col: u32, v: u32| {
            write_u32(buf, layout.data_byte_offset(field, row, col).unwrap(), v);
            write_u32(buf, layout.presence_byte_offset(field, row, col).unwrap(), 1);
        };
        let mut tap_full = tap_base.clone();
        for (i, f) in [12.0f32, -9.0, 0.5, 1.0].into_iter().enumerate() {
            write_cell(&mut tap_full, pos_field, 0, i as u32, f.to_bits());
        }
        write_cell(&mut tap_full, cull_field, 0, 0, 1);
        write_u32(&mut tap_full, meta_off, 3);
        write_u32(&mut tap_full, meta_off + 4, 1);
        write_u32(&mut tap_full, meta_off + 8, 1);

        let masks = vec![layout.float_mask(), vec![false; 4]];
        let target = Target::Pair {
            colors: 1,
            depth: false,
        };
        let eval_res = |taps: [&Vec<u8>; 3], colors: [&Vec<u8>; 3]| {
            let mut r = Runs::default();
            for ((key, tap), col) in keys().iter().step_by(REPEATS).zip(taps).zip(colors) {
                let frame = vec![tap.clone(), col.clone()];
                let b = Batch {
                    baseline: vec![tap_base.clone(), color_base.clone()],
                    outputs: vec![frame; REPEATS],
                };
                r.add(&key.device, key.wave, b).unwrap();
            }
            r.judge_with_tap(&keys(), target, &masks, Some(&layout))
        };
        let eval = |taps: [&Vec<u8>; 3], colors: [&Vec<u8>; 3]| eval_res(taps, colors).unwrap();

        let offscreen = eval([&tap_full; 3], [&color_base; 3]);
        assert_eq!(offscreen.verdict, EXACT);
        assert!(!offscreen.pixel_contributed);
        assert!(offscreen.stage_tap_contributed);
        assert_eq!(offscreen.tap_summary.as_ref().unwrap().mesh_outputs, Some((3, 1)));

        let mut color_hit = color_base.clone();
        write_u32(&mut color_hit, 0, 0x1234_5678);
        let both = eval([&tap_full; 3], [&color_hit; 3]);
        assert_eq!(both.verdict, EXACT);
        assert!(both.pixel_contributed);
        assert!(both.stage_tap_contributed);

        let mut tap_cull_only = tap_base.clone();
        write_cell(&mut tap_cull_only, cull_field, 0, 0, 1);
        write_u32(&mut tap_cull_only, meta_off, 3);
        write_u32(&mut tap_cull_only, meta_off + 4, 1);
        write_u32(&mut tap_cull_only, meta_off + 8, 1);
        let empty = eval([&tap_cull_only; 3], [&color_base; 3]);
        assert_eq!(empty.verdict, EMPTY);
        assert!(!empty.stage_tap_contributed);

        let mut tap_pos_bad = tap_full.clone();
        write_cell(&mut tap_pos_bad, pos_field, 0, 0, (12.0f32).to_bits() + 1);
        let wave_split = eval([&tap_full, &tap_pos_bad, &tap_full], [&color_base; 3]);
        assert!(wave_split.verdict.starts_with("WAVE LOWERING"), "{}", wave_split.verdict);
        assert!(wave_split.verdict.contains("Position[row=0].x0="), "{}", wave_split.verdict);
        assert!(wave_split.verdict.contains("GPU0"), "{}", wave_split.verdict);
        assert!(wave_split.verdict.contains("GPU1"), "{}", wave_split.verdict);

        let mut tap_count_bad = tap_full.clone();
        write_u32(&mut tap_count_bad, meta_off + 4, 0);
        let count_split = eval([&tap_count_bad, &tap_full, &tap_full], [&color_base; 3]);
        assert!(count_split.verdict.starts_with("VENDOR SPLIT"), "{}", count_split.verdict);
        assert!(
            count_split.verdict.contains("SetMeshOutputsEXT.primitive_count="),
            "{}",
            count_split.verdict
        );

        let mut tap_cull_bad = tap_full.clone();
        write_cell(&mut tap_cull_bad, cull_field, 0, 0, 0);
        let ctrl_split = eval([&tap_full, &tap_full, &tap_cull_bad], [&color_base; 3]);
        assert!(
            ctrl_split.verdict.starts_with("RADV W32 CONTROL DIFFERS"),
            "{}",
            ctrl_split.verdict
        );
        assert!(ctrl_split.verdict.contains("CullPrimitiveEXT[row=0]"), "{}", ctrl_split.verdict);

        let mut color_bad = color_hit.clone();
        write_u32(&mut color_bad, 0, 0xdead_beef);
        let pixel_split = eval([&tap_full; 3], [&color_bad, &color_hit, &color_hit]);
        assert!(pixel_split.verdict.starts_with("VENDOR SPLIT"), "{}", pixel_split.verdict);

        // P1-5: writing CLEAR bits (presence=1) vs leaving cell unwritten (presence=0) fails loudly even when another cell contributes.
        let mut tap_rtx_wrote_clear = tap_full.clone();
        write_cell(&mut tap_rtx_wrote_clear, pos_field, 1, 0, CLEAR);
        let presence_split = eval(
            [&tap_rtx_wrote_clear, &tap_full, &tap_full],
            [&color_base; 3],
        );
        assert!(
            presence_split.verdict.starts_with("VENDOR SPLIT"),
            "writing CLEAR vs unwritten must fail even with another contributing cell: {}",
            presence_split.verdict
        );
        assert!(
            presence_split.verdict.contains("Position[row=1].x0.written=1/0/0"),
            "{}",
            presence_split.verdict
        );

        let mixed_presence_and_data = eval(
            [&tap_rtx_wrote_clear, &tap_pos_bad, &tap_full],
            [&color_base; 3],
        );
        assert!(
            mixed_presence_and_data.verdict.starts_with("MIXED"),
            "presence split plus RADV wave split must stay MIXED: {}",
            mixed_presence_and_data.verdict
        );

        // P1-5: all modes writing CLEAR bits with presence=1 counts as stage-tap contribution.
        let mut tap_all_clear = tap_base.clone();
        write_cell(&mut tap_all_clear, pos_field, 0, 0, CLEAR);
        write_u32(&mut tap_all_clear, meta_off, 3);
        write_u32(&mut tap_all_clear, meta_off + 4, 1);
        write_u32(&mut tap_all_clear, meta_off + 8, 1);
        let all_clear = eval([&tap_all_clear; 3], [&color_base; 3]);
        assert_eq!(all_clear.verdict, EXACT);
        assert!(all_clear.stage_tap_contributed);

        // F148: trailing padding bytes are strictly excluded from coverage and comparison.
        let mut tap_pad_a = tap_full.clone();
        let mut tap_pad_b = tap_full.clone();
        tap_pad_a[layout.active_bytes..].fill(0x11);
        tap_pad_b[layout.active_bytes..].fill(0x22);
        let pad_ok = eval([&tap_pad_a, &tap_pad_b, &tap_full], [&color_base; 3]);
        assert_eq!(pad_ok.verdict, EXACT);
        let mut tap_empty_pad = tap_cull_only.clone();
        tap_empty_pad[layout.active_bytes..].fill(0xff);
        let pad_empty = eval([&tap_empty_pad; 3], [&color_base; 3]);
        assert_eq!(pad_empty.verdict, EMPTY);
        assert!(!pad_empty.stage_tap_contributed);

        // F146 + F148: malformed tap readbacks preserve per-GPU name, wave, and corrupt field/metadata.
        let mut tap_oob_vc = tap_full.clone();
        write_u32(&mut tap_oob_vc, meta_off, 99);
        let mal_err = eval_res([&tap_oob_vc, &tap_full, &tap_full], [&color_base; 3]).unwrap_err();
        assert!(mal_err.contains("GPU0 w32"), "{mal_err}");
        assert!(mal_err.contains("vertex_count 99 exceeds max_vertices"), "{mal_err}");

        // F146: unstable repeats preserve per-GPU name, wave, repeat index, and semantic tap diff.
        let mut unstable = Runs::default();
        let mut tap_flake = tap_full.clone();
        write_cell(&mut tap_flake, pos_field, 0, 2, (99.0f32).to_bits());
        for (mode, key) in keys().iter().step_by(REPEATS).enumerate() {
            let mut outputs = vec![vec![tap_full.clone(), color_base.clone()]; REPEATS];
            if mode == 1 {
                outputs[3][0] = tap_flake.clone();
            }
            unstable
                .add(
                    &key.device,
                    key.wave,
                    Batch {
                        baseline: vec![tap_base.clone(), color_base.clone()],
                        outputs,
                    },
                )
                .unwrap();
        }
        let unst = unstable
            .judge_with_tap(&keys(), target, &masks, Some(&layout))
            .unwrap();
        assert!(unst.verdict.starts_with("UNSTABLE [GPU1 w64 repeat=3]"), "{}", unst.verdict);
        assert!(
            unst.verdict.contains("repeat_tap=[GPU1 w64 rep0_vs_rep3: Position[row=0].z2="),
            "{}",
            unst.verdict
        );
    }

    #[test]
    fn stage_tap_pack2_f16_nan_payloads_canonicalized_and_finite_vs_nan_rejected() {
        use crate::capture::{ExportField, Layout};
        use vesuvite_shader::emit_spirv::{IoSemantic, SpirvCapabilities, SpirvMeshInfo, SpirvShader};
        use vesuvite_shader::native::{MeshIo, StageIo, Usage, VsOutput};
        use vesuvite_shader::HwStage;

        let fields = vec![
            ExportField {
                slot: 0,
                name: "TEXCOORD0".into(),
                builtin: None,
                location: Some(1),
                component: 0,
                per_primitive: false,
                is_varying: true,
                rows: 1,
                cols: 1,
                base_cell: 0,
                is_float: true,
                is_pack2_f16: false,
            },
            ExportField {
                slot: 1,
                name: "TEXCOORD1".into(),
                builtin: None,
                location: Some(2),
                component: 0,
                per_primitive: false,
                is_varying: true,
                rows: 1,
                cols: 1,
                base_cell: 1,
                is_float: true,
                is_pack2_f16: false,
            },
        ];
        let mut layout = Layout::stage_tap_for_test(1, fields, vec![true, true], Some((1, 1)));
        let shader = SpirvShader {
            stage: HwStage::Ms,
            spirv: Vec::new(),
            entry_point: "main",
            workgroup_size: Some([64, 1, 1]),
            required_subgroup_size: None,
            mesh_info: Some(SpirvMeshInfo {
                max_vertices: 1,
                max_primitives: 1,
                topology: 2,
            }),
            capabilities: SpirvCapabilities::default(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_bindings: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0, 0],
            constant_reads: Vec::new(),
            input_semantics: Vec::new(),
            output_semantics: vec![
                IoSemantic {
                    name: "TEXCOORD".into(),
                    index: 0,
                    kind: 0,
                    comp: 9,
                    row: 1,
                    col: 0,
                    cols: 4,
                    location: 1,
                    component: 0,
                    per_primitive: false,
                    var_id: 10,
                },
                IoSemantic {
                    name: "TEXCOORD".into(),
                    index: 1,
                    kind: 0,
                    comp: 9,
                    row: 2,
                    col: 0,
                    cols: 4,
                    location: 2,
                    component: 0,
                    per_primitive: false,
                    var_id: 11,
                },
            ],
            prim_output_semantics: Vec::new(),
            push_plan: None,
        };
        let stage_io = StageIo::Ms(MeshIo {
            outputs: vec![
                VsOutput {
                    usage: Usage::Generic,
                    row: 1,
                    param: 0,
                    fp16: true,
                    pack2: true,
                },
                VsOutput {
                    usage: Usage::Generic,
                    row: 2,
                    param: 1,
                    fp16: false,
                    pack2: false,
                },
            ],
            clip_cntl: 0,
            threads: 64,
            max_vertices: 1,
            max_primitives: 1,
            topology: 2,
            lds_bytes: 0,
        });
        layout.mark_pack2_f16_from_stage_io(&shader, &stage_io);
        assert!(layout.fields[0].is_pack2_f16);
        assert!(!layout.fields[1].is_pack2_f16);
        assert_eq!(layout.cell_pack2_f16_mask, vec![true, false]);

        let tap_base = layout.baseline();
        let meta_off = layout.mesh_counts_byte_offset().unwrap();
        let make_tap = |pack2_word: u32, f32_word: u32| {
            let mut buf = tap_base.clone();
            let write = |b: &mut [u8], off: usize, v: u32| {
                b[off..off + 4].copy_from_slice(&v.to_le_bytes());
            };
            write(&mut buf, layout.data_byte_offset(&layout.fields[0], 0, 0).unwrap(), pack2_word);
            write(&mut buf, layout.presence_byte_offset(&layout.fields[0], 0, 0).unwrap(), 1);
            write(&mut buf, layout.data_byte_offset(&layout.fields[1], 0, 0).unwrap(), f32_word);
            write(&mut buf, layout.presence_byte_offset(&layout.fields[1], 0, 0).unwrap(), 1);
            write(&mut buf, meta_off, 1);
            write(&mut buf, meta_off + 4, 1);
            write(&mut buf, meta_off + 8, 1);
            buf
        };
        let masks = vec![layout.float_mask()];
        let names = vec!["stage_tap".to_string()];
        let eval = |rtx_p: u32, radv_p: u32, rtx_f: u32, radv_f: u32| {
            let t_rtx = make_tap(rtx_p, rtx_f);
            let t_radv = make_tap(radv_p, radv_f);
            let mut r = Runs::default();
            for (key, tap) in keys()
                .iter()
                .step_by(REPEATS)
                .zip([&t_rtx, &t_radv, &t_radv])
            {
                let b = Batch {
                    baseline: vec![tap_base.clone()],
                    outputs: vec![vec![tap.clone()]; REPEATS],
                };
                r.add(&key.device, key.wave, b).unwrap();
            }
            let out = r
                .judge_with_tap(&keys(), Target::Mesh { varying_bytes: 8 }, &masks, Some(&layout))
                .unwrap();
            let diff = r.inspect_diff(&keys(), &masks, &names, Some(&layout));
            (out.verdict, diff)
        };
        let one = 1.0f32.to_bits();

        for (rtx, radv) in [
            (0x7fff_7fff, 0xfe00_fe00),
            (0x7fff_7fff, 0x7e00_7e00),
            (0x3c00_7fff, 0x3c00_fe00),
            (0x0000_0000, 0x0001_8000),
        ] {
            let (verdict, diff) = eval(rtx, radv, one, one);
            assert!(
                verdict.starts_with("VENDOR FP TOLERATED"),
                "expected tolerated for pack2 {rtx:#010x} vs {radv:#010x}, got: {verdict}"
            );
            assert!(!diff.has_nan_or_inf_diff, "{rtx:#010x} vs {radv:#010x}");
            assert_eq!(diff.max_ulp, None, "{rtx:#010x} vs {radv:#010x}");
        }

        for (rtx, radv, expect_nan_diff) in [
            (0x0000_0000, 0xfe00_fe00, true),
            (0x0000_3c00, 0xfe00_fe00, true),
            (0x3c00_0000, 0x3c00_0400, false),
        ] {
            let (verdict, diff) = eval(rtx, radv, one, one);
            assert!(
                verdict.starts_with("VENDOR SPLIT"),
                "expected VENDOR SPLIT for pack2 {rtx:#010x} vs {radv:#010x}, got: {verdict}"
            );
            assert_eq!(diff.has_nan_or_inf_diff, expect_nan_diff);
        }

        // Non-pack2 f32 cell must still reject 0x7fff7fff vs 0xfe00fe00 (f32 NaN vs finite).
        let (f32_verdict, _) = eval(0x3c00_3c00, 0x3c00_3c00, 0x7fff_7fff, 0xfe00_fe00);
        assert!(
            f32_verdict.starts_with("VENDOR SPLIT"),
            "non-pack2 f32 cell must reject NaN vs finite: {f32_verdict}"
        );
    }
}
