//! What the driver makes of both forms of a case: its cache data, which holds the machine code, and its statistics. Nothing is submitted.

use super::super::executor::build_linked_pipeline_in;
use super::super::executor::game_set::Binding;
use super::*;

/// The data of a cache that holds this pipeline alone, or its libraries: the game makes the stages of a draw apart, so neither knows what the other reads.
pub fn driver_cache(dev: &TargetDevice, plan: &ReplayPlan, linked: bool) -> Result<Vec<u8>, String> {
    let d = &dev.device;
    let cache = unsafe { d.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }.map_err(|e| format!("pipeline cache: {e:?}"))?;
    let made = if linked { build_linked_pipeline_in(dev, plan, cache, vk::PipelineCreateFlags::empty()).map(drop) } else { build_pipeline_for_plan(dev, plan, cache, vk::PipelineCreateFlags::empty(), None).map(drop) };
    let data = made.map(|()| unsafe { d.get_pipeline_cache_data(cache) });
    unsafe { d.destroy_pipeline_cache(cache, None) };
    data?.map_err(|e| format!("pipeline cache data: {e:?}"))
}

fn statistics(dev: &TargetDevice, plan: &ReplayPlan) -> Result<String, String> {
    let bundle = with_statistics(dev, plan)?;
    let stages = dev.query_pipeline_executable_stats(bundle.pipeline)?;
    Ok(stages.iter().flat_map(|stage| stage.stats.iter().map(move |s| format!("{:?} {}: {:?}\n", stage.stages, s.name, s.value))).collect())
}

/// Writes `<name>.<linked|whole>.cache`, which holds the machine code, and `<name>.stats.txt` for a plan as `dev`'s binding makes it.
pub fn write_plan(dev: &TargetDevice, name: &str, plan: &ReplayPlan, folder: &Path) -> Result<(), String> {
    let linked = draws_linked(dev, plan)?;
    let how = if linked { "linked" } else { "whole" };
    let hashes: Vec<String> = plan.stages.iter().map(|s| format!("module {:?} {:016x} blake3 {}\n", s.role, s.shader_hash, checked::hash(&s.spirv_words))).collect();
    let said = hashes.concat() + dev.binding().name() + &format!(", {how}\n") + &statistics(dev, plan)?;
    for (kind, bytes) in [(format!("{how}.cache"), driver_cache(dev, plan, linked)?), ("stats.txt".into(), said.into_bytes())] {
        let to = folder.join(format!("{name}.{kind}"));
        std::fs::write(&to, bytes).map_err(|e| format!("{}: {e}", to.display()))?;
    }
    Ok(())
}

/// Writes `<first program>.<form>.cache` and `.stats.txt` for both forms, bound as in the game, and `<form>-sets` for plain sets.
pub fn write(dev: &TargetDevice, forms: &Forms, folder: &Path) -> Result<(), String> {
    let written = Binding::ALL.into_iter().try_for_each(|binding| dev.set_binding(binding).and_then(|()| write_one(dev, forms, folder, binding)));
    dev.set_binding(Binding::Sets)?;
    written
}

fn write_one(dev: &TargetDevice, forms: &Forms, folder: &Path, binding: Binding) -> Result<(), String> {
    let suffix = if binding == Binding::Game { "" } else { "-sets" };
    for (name, plan) in [("lists", &forms.lists), ("records", &forms.records)] {
        let program = plan.stages.first().ok_or("a plan without stages")?.shader_hash;
        let hashes: Vec<String> = plan.stages.iter().map(|s| format!("module {:?} blake3 {}\n", s.role, checked::hash(&s.spirv_words))).collect();
        let said = hashes.concat() + binding.name() + &format!("\n") + &format!("loop report {}\n", vesuvite_shader::emit::loop_report()) + &statistics(dev, plan)?;
        for stage in plan.stages.iter().filter(|_| binding == Binding::Game) {
            let to = folder.join(format!("{:016x}.{name}.{:?}.spv", stage.shader_hash, stage.role));
            let bytes: Vec<u8> = stage.spirv_words.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(&to, bytes).map_err(|e| format!("{}: {e}", to.display()))?;
        }
        let mut files = vec![("cache", driver_cache(dev, plan, false)?), ("stats.txt", said.into_bytes())];
        if plan.stages.len() > 1 && binding == Binding::Game {
            files.push(("linked.cache", driver_cache(dev, plan, true)?));
        }
        for (kind, bytes) in files {
            let to = folder.join(format!("{program:016x}.{name}{suffix}.{kind}"));
            std::fs::write(&to, bytes).map_err(|e| format!("{}: {e}", to.display()))?;
        }
    }
    Ok(())
}
