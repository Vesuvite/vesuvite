//! The replacements under the records interface: `scripts/replacement_interface/ship.py` converts the sources, compiles them and writes each module with its push plan into the folder `records` beside today's modules, where `vesuvite_gpu::shader_replace` reads them.

use std::path::Path;
use std::process::Command;

const FOLDER: &str = "records";

/// What the forms are made from beside the shaders.
pub(crate) const SCRIPTS: &str = "scripts/replacement_interface";

/// Makes the records form of the shaders of `sources`, but those of `skip`; those of `positions` also fetching hit positions themselves. Without python there are none, and the program made so refuses its start.
pub(crate) fn make(repo: &Path, sources: &Path, out: &Path, compiler: &Path, jobs: usize, diagnostics: bool, positions: &[String], skip: &[String]) -> Result<(), String> {
    let scripts = repo.join(SCRIPTS);
    println!("cargo:rerun-if-changed={}", scripts.display());
    let work = out.with_extension("records-work");
    let mut script = Command::new("python3");
    script.arg("-B").arg(scripts.join("ship.py")).args([sources, &work, &out.join(FOLDER)]).args(["--jobs", &jobs.to_string()]).env("DXC", compiler);
    if diagnostics {
        script.args(["--define", "VSV_DIAGNOSTICS=1"]);
    }
    for (option, stems) in [("--positions", positions), ("--skip", skip)] {
        stems.iter().for_each(|stem| {
            script.args([option, stem]);
        });
    }
    let done = match script.output() {
        Ok(done) => done,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            println!("cargo:warning=python3 not found; the replacement shaders have no records form in this build, which refuses to start the game");
            // Those of an earlier build are of other shaders, perhaps.
            let old = out.join(FOLDER);
            if old.exists() {
                std::fs::remove_dir_all(&old).map_err(|e| format!("the records forms of an earlier build stay at {}: {e}", old.display()))?;
            }
            return Ok(());
        }
        Err(e) => return Err(format!("ship.py: {e}")),
    };
    if done.status.success() { Ok(()) } else { Err(format!("ship.py: {}\n{}", done.status, String::from_utf8_lossy(&done.stderr))) }
}
