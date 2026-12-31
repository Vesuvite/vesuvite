#[allow(unused_imports)]
use super::*;

/// Program `hash` of `stage` does not translate: said if the folder has a
/// replacement for it, which then is not used.
pub fn untranslated(hash: &str, stage: &str) {
    let Some(file) = entry(hash, stage) else {
        return;
    };
    if file.interface.as_ref().is_some_and(Interface::is_standalone) {
        // Its interface from the layout was refused: said there.
        return;
    }
    UNTRANSLATED.fetch_add(1, Relaxed);
    tracing::warn!(
        hash,
        stage,
        file = %file.path.display(),
        "shader replacement not used: the program does not translate, and its binding interface comes from the \
         translation"
    );
}

/// For program `hash` of `stage`, which does not translate, the interface
/// its replacement's `.interface` file asks for, if the folder has both: what
/// [`apply`] then puts the replacement in. Made from the console layout
/// `native`, as the translation binds the same parameters:
/// - user data for each `Constants` and `Table` parameter: dword `d` of the
///   parameter at index `user_data + d` (a parameter's ranges share it);
/// - the table lists `t<SLOT_TABLES>` when a table holds views;
/// - root descriptors (`Descriptor` parameters) as root views `b`, `t` or
///   `u<root parameter> space1` by the kind the used-resource list gives (a
///   root UAV gets no bias dword: the replacement reads it from its start);
/// - the host words and samplers the file adds ([`Interface`], [`bind_user_data`]).
///
/// A program with a spilled user-data table is refused (its parameters'
/// dwords are not where the layout says), as is a layout parameter of another
/// kind.
#[allow(dead_code)]
pub(crate) fn standalone<'a>(
    hash: &'a str,
    stage: &'a str,
) -> Option<impl FnOnce(&NativeProgram) -> Option<HostShader> + 'a> {
    pre_translation_interface(hash, stage, false)
}

/// Builds a replacement's `HostShader` from console layout + `.interface` before v2 translation.
pub(crate) fn pre_translation_interface<'a>(
    hash: &'a str,
    stage: &'a str,
    allow_non_standalone: bool,
) -> Option<impl FnOnce(&NativeProgram) -> Option<HostShader> + 'a> {
    pre_translation_interface_file(hash, stage, entry(hash, stage)?, allow_non_standalone)
}

pub(super) fn pre_translation_interface_file<'a>(
    hash: &'a str,
    stage: &'a str,
    file: &'a File,
    allow_non_standalone: bool,
) -> Option<impl FnOnce(&NativeProgram) -> Option<HostShader> + 'a> {
    let interface = file.interface.as_ref()?;
    if !interface.is_standalone() {
        if !allow_non_standalone || !file.required_samplers_covered(interface.samplers.len()) {
            return None;
        }
    }
    Some(move |native: &NativeProgram| build_interface_from_native(hash, stage, file, interface, native))
}

#[cfg(test)]
pub(super) fn without_translation_file(
    hash: &str,
    stage: &str,
    file: &File,
    native: &NativeProgram,
) -> Option<HostShader> {
    pre_translation_interface_file(hash, stage, file, false)?(native)
}

#[cfg(test)]
pub(super) fn pre_translation_file(
    hash: &str,
    stage: &str,
    file: &File,
    allow_non_standalone: bool,
    native: &NativeProgram,
) -> Option<HostShader> {
    pre_translation_interface_file(hash, stage, file, allow_non_standalone)?(native)
}

fn build_interface_from_native(
    hash: &str,
    stage: &str,
    file: &File,
    f: &Interface,
    native: &NativeProgram,
) -> Option<HostShader> {
    let refuse = |why: String| {
        if f.is_standalone() {
            REFUSED.fetch_add(1, Relaxed);
            tracing::warn!(hash, stage, file = %file.path.display(), "shader replacement refused: {why}");
        }
        None
    };
    if native.is_spilled() {
        return refuse("the program does not translate and has a spilled user-data table".to_owned());
    }
    let mut host = HostShader {
        stage: native.stage,
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
    };
    for p in &native.layout {
        match p.root {
            RootType::Constants | RootType::Table => {
                for dword in 0..p.sgprs.max(1) {
                    let index = u32::from(p.user_data) + dword;
                    if !host.user_data.iter().any(|u| u.index == index) {
                        host.user_data.push(UserData { index, slot: p.slot, root: p.root, dword });
                    }
                }
            }
            RootType::Descriptor => {
                let kinds: Vec<ResourceType> =
                    native.used.iter().filter(|u| u.slot == p.slot && u.root == p.root).map(|u| u.kind).collect();
                let list = match kinds.first() {
                    Some(ResourceType::Cbv) => &mut host.root_cbvs,
                    Some(ResourceType::Srv) => &mut host.root_srvs,
                    Some(ResourceType::Uav) => &mut host.root_uavs,
                    _ => return refuse(format!("root descriptor parameter {} is read as {kinds:?}", p.slot)),
                };
                if !list.contains(&p.slot) {
                    list.push(p.slot);
                }
            }
            RootType::ImmediateSampler | RootType::ResourceHeap | RootType::SamplerHeap => {}
            RootType::Other(n) => return refuse(format!("a layout parameter of kind {n}")),
        }
    }
    let views_in_tables =
        native.used.iter().any(|u| u.root == RootType::Table && !matches!(u.kind, ResourceType::Sampler));
    let need_strides = f.strides || file.any_uses_strides();
    if views_in_tables {
        host.root_srvs.push(SLOT_TABLES);
    }
    if views_in_tables || need_strides {
        host.root_srvs.push(SLOT_SHIFTS);
    }
    if need_strides {
        host.root_srvs.push(SLOT_STRIDES);
    }
    host.user_data = match bind_user_data(&host.user_data, Some(f), &file.user_reads) {
        Ok(user_data) => user_data,
        Err(why) => return refuse(why),
    };
    for &(words, compare) in &f.samplers {
        host.samplers.push(words);
        host.static_samplers.push(build_static_sampler(words, compare));
    }
    WITHOUT.fetch_add(1, Relaxed);
    tracing::debug!(
        hash,
        stage,
        file = %file.path.display(),
        standalone = f.is_standalone(),
        interface = %interface(&host),
        "shader replacement: interface built from console layout and .interface file"
    );
    Some(host)
}
