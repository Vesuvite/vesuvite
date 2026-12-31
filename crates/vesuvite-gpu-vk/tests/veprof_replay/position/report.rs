//! What a run of position pairs found, and whether it proves anything.

use std::fmt;

use serde::Serialize;

use super::compare::{PixelReport, VertexReport};
use super::meshlets::MeshletReport;

/// Generated vertices can agree by luck, so fewer sets than this never pass.
pub const MIN_GENERATED_SETS: usize = 8;
/// The JSON report lists more.
const MAX_PRINTED: usize = 4;

/// What a pair's differences amount to: the g-buffer draw may not change one pixel of what the prepass laid down.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// The only outcome that holds for every camera.
    SameBits,
    /// Position bits differ but this draw changed no pixel; another view of the mesh can.
    UnseenHere,
    /// Some pixel's depth differs, or the g-buffer draw cannot write it at all.
    Visible,
    /// The inputs were too degenerate to show a difference.
    Vacuous,
}

pub fn verdict(v: &VertexReport, pixels: Option<&PixelReport>) -> Verdict {
    // Without a depth image nothing shows that a difference stayed unseen.
    let changed = pixels.map_or(v.differing, |p| p.differing.max(p.holes));
    match (changed, v.differing) {
        (1.., _) => Verdict::Visible,
        _ if v.is_vacuous() => Verdict::Vacuous,
        (0, 0) => Verdict::SameBits,
        _ => Verdict::UnseenHere,
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct PairResult {
    pub verdict: Verdict,
    pub prepass: String,
    pub gbuffer: String,
    pub frame: u64,
    /// Which generated data set was drawn; 0 without generated inputs.
    pub set: usize,
    pub shared_inputs: usize,
    pub depth_func: u32,
    pub vertices: VertexReport,
    /// For mesh draws, how their workgroups were matched.
    pub meshlets: Option<MeshletReport>,
    /// `None` without a depth target, and when the draws show different meshlets.
    pub pixels: Option<PixelReport>,
    /// Both tapped draws left the depth image the untapped ones did, so the tap changed no position.
    pub tap_is_neutral: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub device: String,
    pub float_contract: String,
    /// Buffers whose contents were generated instead of captured.
    pub generated: Vec<String>,
    pub sets: usize,
    pub compared: Vec<PairResult>,
    pub failed: Vec<(String, String)>,
    /// Pairs whose indirect arguments ask for no work, as a culled mesh has.
    pub empty: usize,
    /// G-buffer draws whose prepass draw is not in the capture.
    pub without_prepass: usize,
}

impl Report {
    fn count(&self, v: Verdict) -> usize {
        self.compared.iter().filter(|r| r.verdict == v).count()
    }

    /// One changed pixel fails the run, and so does a run that could not have shown one.
    pub fn passes(&self) -> Result<(), String> {
        if !self.failed.is_empty() {
            return Err(format!("{} pair(s) were not compared", self.failed.len()));
        }
        let visible = self.count(Verdict::Visible);
        if visible > 0 {
            return Err(format!("{visible} g-buffer draw(s) changed pixels their prepass had laid down"));
        }
        let mut proving: std::collections::BTreeMap<(&str, &str, u64), usize> = Default::default();
        for r in &self.compared {
            *proving.entry((&r.prepass, &r.gbuffer, r.frame)).or_default() += usize::from(r.verdict != Verdict::Vacuous && r.covered() > 0);
        }
        let needed = if self.generated.is_empty() { 1 } else { MIN_GENERATED_SETS };
        match proving.values().min() {
            None => Err("no pair was compared".into()),
            Some(&n) if n < needed => Err(format!("a pair has {n} data set(s) that covered a pixel and could show a difference; {needed} are needed")),
            Some(_) => Ok(()),
        }
    }

    pub fn summary(&self) -> String {
        let vertices = |f: fn(&VertexReport) -> usize| self.compared.iter().map(|r| f(&r.vertices)).sum::<usize>();
        let pixels = |f: fn(&PixelReport) -> usize| self.compared.iter().filter_map(|r| r.pixels.as_ref()).map(f).sum::<usize>();
        let mut out = String::new();
        for (what, why) in &self.failed {
            out += &format!("NOT COMPARED {what}: {why}\n");
        }
        out + &format!(
            "position pairs on {} ({}): {} draws compared: {} change pixels, {} differ without changing one, {} have the same bits, {} vacuous; {} without work, {} not compared, {} g-buffer draw(s) without a prepass draw\n\
             each draw started from a cleared depth target, not from the contents the capture saved\n\
             all draws together: {} of {} vertices differ, {} end up behind the prepass; {} pixels covered, {} changed, {} lost",
            self.device, self.float_contract, self.compared.len(), self.count(Verdict::Visible), self.count(Verdict::UnseenHere),
            self.count(Verdict::SameBits), self.count(Verdict::Vacuous), self.empty, self.failed.len(), self.without_prepass,
            vertices(|v| v.differing), vertices(|v| v.compared), vertices(|v| v.behind),
            pixels(|p| p.prepass_covered), pixels(|p| p.differing), pixels(|p| p.holes)
        )
    }
}

impl PairResult {
    pub fn covered(&self) -> usize {
        match (&self.pixels, &self.meshlets) {
            (Some(p), _) => p.prepass_covered,
            // Without comparable images a vertex in view stands for a pixel.
            (None, Some(m)) if !m.same_set() => self.vertices.in_view,
            (None, _) => 0,
        }
    }
}

impl fmt::Display for PairResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let v = &self.vertices;
        writeln!(f, "\n{} against {} (frame {}, set {}, {} shared inputs, depth func {}): {:?}", self.prepass, self.gbuffer, self.frame, self.set, self.shared_inputs, self.depth_func, self.verdict)?;
        let [x, y, z, w] = v.differing_by_component;
        writeln!(
            f,
            "  vertices: {} of {} differ (x {x}, y {y}, z {z}, w {w}; at most {:?} steps); {} behind the prepass, {} in front, {} without a depth order; only prepass {}, only g-buffer {}",
            v.differing, v.compared, v.max_ulps, v.behind, v.in_front, v.no_depth_order, v.only_prepass, v.only_gbuffer
        )?;
        writeln!(f, "  inputs: {} distinct positions, {} in view, range {:?}", v.distinct, v.in_view, v.range)?;
        if v.is_vacuous() {
            writeln!(f, "  WARNING: the inputs are degenerate or out of view, so equal positions prove nothing")?;
        }
        if let Some(m) = &self.meshlets {
            let how = if m.by_list { "by the passes' meshlet lists" } else { "by workgroup number" };
            writeln!(f, "  meshlets: {} in both draws, matched {how}; only prepass {}, only g-buffer {}", m.shared, m.only_prepass, m.only_gbuffer)?;
        }
        match &self.pixels {
            Some(p) => writeln!(
                f,
                "  pixels: prepass covers {}, g-buffer {}; {} changed, {} lost ({} of them uncovered)",
                p.prepass_covered, p.gbuffer_covered, p.differing, p.holes, p.holes_uncovered
            )?,
            None if self.meshlets.is_some_and(|m| !m.same_set()) => writeln!(f, "  pixels: not compared, the draws show different meshlets")?,
            None => writeln!(f, "  pixels: no depth target in the capture")?,
        }
        if !self.tap_is_neutral {
            writeln!(f, "  WARNING: reading the positions back changed the drawn depth, so trust the pixel line and not the vertex line")?;
        }
        for d in v.listed.iter().take(MAX_PRINTED) {
            writeln!(f, "    {} {} vertex {}: {:?} against {:?}, steps {:?}, depth {:?}", if self.meshlets.is_some() { "meshlet" } else { "instance" }, d.group, d.vertex, d.prepass_bits, d.gbuffer_bits, d.ulps, d.depth)?;
        }
        Ok(())
    }
}
