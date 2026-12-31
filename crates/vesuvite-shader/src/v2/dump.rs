use super::cfg::{Edge, Terminator};
use super::host::HostModule;
use super::ir::{Module, Ty, ValueId};
use super::pass::PassFailureDump;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static DUMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub(in crate::v2) fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn fmt_edge(e: &Edge) -> String {
    format!("b{}[v{}]", e.to.0, e.exec.0.0)
}

fn fmt_terminator(t: &Terminator) -> String {
    match t {
        Terminator::Jump(e) => format!("jump {}", fmt_edge(e)),
        Terminator::If { condition, yes, no } => {
            format!("if v{} ? {} : {}", condition.0, fmt_edge(yes), fmt_edge(no))
        }
        Terminator::Switch {
            selector,
            default,
            cases,
        } => {
            let arms: Vec<String> = cases
                .iter()
                .map(|(k, e)| format!("{k}=>{}", fmt_edge(e)))
                .collect();
            format!(
                "switch v{} [{}] default {}",
                selector.0,
                arms.join(", "),
                fmt_edge(default)
            )
        }
        Terminator::Break(e) => format!("break {}", fmt_edge(e)),
        Terminator::Continue(e) => format!("continue {}", fmt_edge(e)),
        Terminator::Return => "return".to_owned(),
    }
}

fn fmt_value(m: &Module, id: ValueId) -> String {
    let Some(v) = m.values.get(id.index()) else {
        return format!("v{} <out-of-range>", id.0);
    };
    let guard = v
        .guard
        .map_or(String::new(), |g| format!(" guard=v{}", g.0.0));
    if v.ty == Ty::Effect {
        format!("e{} {:?}{guard} @{:#x}", id.0, v.op, v.offset)
    } else {
        format!("v{} : {:?} = {:?}{guard} @{:#x}", id.0, v.ty, v.op, v.offset)
    }
}

pub(in crate::v2) fn format_module_compact(m: &Module) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "module stage={:?} guest=w{} entry=b{} blocks={} values={} wg={:?}",
        m.stage,
        m.guest.lanes(),
        m.entry.0,
        m.blocks.len(),
        m.values.len(),
        m.workgroup_size,
    );
    for (b, block) in m.blocks.iter().enumerate() {
        let _ = writeln!(out, "b{b} exec=v{}", block.exec.0.0);
        for &id in &block.instructions {
            let _ = writeln!(out, "  {}", fmt_value(m, id));
        }
        let _ = writeln!(out, "  -> {}", fmt_terminator(&block.terminator));
    }
    out
}

pub(in crate::v2) fn format_host_compact(host: &HostModule) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "host model={:?} width=w{} chunks={} physical={:?} converges={} mem_sealed={} read_only_buffers={} fp_canon={} pred_lowered={} guards_coalesced={} loop_caps_lowered={} single_owner={}",
        host.model,
        host.width.lanes(),
        host.chunks,
        host.physical,
        host.converges,
        host.mem_meta.sealed,
        host.mem_meta.read_only_buffers,
        host.lowering_meta.fp.canonicalized,
        host.lowering_meta.predicates_lowered,
        host.lowering_meta.guards_coalesced,
        host.lowering_meta.loop_caps_lowered,
        host.lowering_meta.single_owner_values,
    );
    out.push_str(&format_module_compact(&host.module));
    out
}

pub(in crate::v2) fn format_failure_json(dump: &PassFailureDump) -> String {
    let mut out = String::from("{\n");
    let stage = format!("{:?}", dump.stage);
    let phase = format!("{:?}", dump.phase);
    let hash = format!("{:#018x}", dump.shader_hash);

    out.push_str("  \"shader_hash\": ");
    push_json_str(&mut out, &hash);
    out.push_str(",\n  \"stage\": ");
    push_json_str(&mut out, &stage);
    out.push_str(",\n  \"phase\": ");
    push_json_str(&mut out, &phase);
    out.push_str(",\n  \"failing_pass\": ");
    push_json_str(&mut out, dump.failing_pass);
    let _ = write!(out, ",\n  \"round\": {}", dump.round);
    out.push_str(",\n  \"error\": ");
    push_json_str(&mut out, &dump.error);
    out.push_str(",\n  \"ir_before\": ");
    push_json_str(&mut out, &dump.ir_before);
    out.push_str(",\n  \"ir_after\": ");
    push_json_str(&mut out, &dump.ir_after);
    out.push_str("\n}\n");
    out
}

pub(in crate::v2) fn write_failure_dump(
    dir: &Path,
    dump: &PassFailureDump,
) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let slug: String = dump
        .failing_pass
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let filename = format!("{:016x}_{:?}_{slug}_r{}.json", dump.shader_hash, dump.stage, dump.round);
    let final_path = dir.join(&filename);
    let seq = DUMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = dir.join(format!("{filename}.{}.{seq}.tmp", std::process::id()));
    let json = format_failure_json(dump);
    if let Err(err) = std::fs::write(&tmp_path, json.as_bytes()) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = std::fs::rename(&tmp_path, &final_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(final_path)
}

#[cfg(test)]
mod tests {
    use super::super::contracts::Phase;
    use super::super::ir::{Op, Width};
    use super::super::wave::build::Build;
    use super::*;
    use crate::HwStage;

    #[test]
    fn json_string_escapes_quotes_slashes_and_controls() {
        let mut out = String::new();
        push_json_str(&mut out, "a\"b\\c\nd\re\tf\x00\x1f");
        assert_eq!(out, r#""a\"b\\c\nd\re\tf\u0000\u001f""#);
    }

    #[test]
    fn failure_json_contains_all_eight_fields() {
        let dump = PassFailureDump {
            shader_hash: 0x0123_4567_89ab_cdef,
            stage: HwStage::Cs,
            phase: Phase::Optimize,
            failing_pass: "opt::dce",
            round: 3,
            error: "bad \"ir\"\nline2".to_owned(),
            ir_before: "b0\n".to_owned(),
            ir_after: "b0 corrupted\n".to_owned(),
        };
        let json = format_failure_json(&dump);
        for key in [
            "\"shader_hash\"",
            "\"stage\"",
            "\"phase\"",
            "\"failing_pass\"",
            "\"round\"",
            "\"error\"",
            "\"ir_before\"",
            "\"ir_after\"",
        ] {
            assert!(json.contains(key), "missing key {key} in {json}");
        }
        assert!(json.contains("\"0x0123456789abcdef\""), "{json}");
        assert!(json.contains("\"round\": 3"), "{json}");
        assert!(json.contains(r#"bad \"ir\"\nline2"#), "{json}");
    }

    #[test]
    fn format_module_compact_tolerates_dangling_value_ids() {
        let mut b = Build::cs(Width::W32, [64, 1, 1]);
        b.value(0, Ty::U32, Op::Bits(42));
        b.m.blocks[0].instructions.push(ValueId(999));
        let text = format_module_compact(&b.m);
        assert!(text.contains("module stage=Cs guest=w32"), "{text}");
        assert!(text.contains("v999 <out-of-range>"), "{text}");
    }
}
