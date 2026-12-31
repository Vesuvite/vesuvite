/// Whether the environment asks for the validation layer, by any of the ways it can: then it must be there, and every message is red.
pub(crate) fn validation_asked() -> bool {
    let names = |name: &str| std::env::var(name).is_ok_and(|v| v.contains("validation"));
    names("VK_INSTANCE_LAYERS") || names("VK_LOADER_LAYERS_ENABLE") || std::env::var("VSV_VK_DEBUG").is_ok_and(|v| v.trim() == "1")
}
