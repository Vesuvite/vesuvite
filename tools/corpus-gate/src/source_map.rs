//! `inspect --emit-map`: the files of one shader's source map.
use vesuvite_shader::spirv_val;
use vesuvite_shader::v2::source_map::{MappedModule, SourceMap};
use std::fmt::Write as _;
use std::path::Path;

fn percent(part: u32, whole: u32) -> f64 {
    if whole == 0 { 0.0 } else { 100.0 * f64::from(part) / f64::from(whole) }
}

/// One line: how much of the entry function has a guest address.
pub fn coverage_line(map: &SourceMap) -> String {
    let c = map.coverage();
    let body = c.value + c.control + c.prologue + c.helper;
    format!(
        "map: {} instructions in functions; {} lower IR values, {} of them ({:.1}%) with a guest address ({:.1}% of all); \
         no address by design: control {}, prologue {}, helpers {}",
        body,
        c.value,
        c.value_known,
        percent(c.value_known, c.value),
        percent(c.value_known, body),
        c.control,
        c.prologue,
        c.helper,
    )
}

/// Write `<stem>.map` and `<stem>.map.spv` into `dir`; refuses an annotated module spirv-val rejects.
pub fn write_map(dir: &Path, stem: &str, mapped: &MappedModule) -> Result<String, String> {
    let lined = mapped.with_lines(&format!("{stem}.rdna2"));
    spirv_val::validate_words(&lined, "vulkan1.3").map_err(|e| format!("spirv-val rejects {stem}.map.spv: {e}"))?;
    std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    let bytes: Vec<u8> = lined.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut out = coverage_line(&mapped.map) + "\n";
    for (name, data) in [(format!("{stem}.map"), mapped.map.to_string().into_bytes()), (format!("{stem}.map.spv"), bytes)] {
        let path = dir.join(name);
        std::fs::write(&path, data).map_err(|e| format!("write {}: {e}", path.display()))?;
        let _ = writeln!(out, "wrote {}", path.display());
    }
    Ok(out)
}
