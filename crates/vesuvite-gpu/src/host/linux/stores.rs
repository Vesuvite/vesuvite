use super::*;
use std::sync::Weak;

impl HostList {
    /// A bind of the list whose shaders may write `textures`, each used on it before: an alias copied from one of them since its last write is copied again at its next read ([`HostList::alias_refresh`]).
    pub(crate) fn note_stores(&self, textures: &[Weak<crate::resource::HostTexture>]) {
        const UNORDERED_ACCESS: u32 = 0x8;
        self.touch();
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        for texture in textures {
            d.note_use_key(texture.as_ptr() as usize, UNORDERED_ACCESS);
        }
    }
}
