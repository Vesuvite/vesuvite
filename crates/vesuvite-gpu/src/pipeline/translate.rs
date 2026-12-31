use vesuvite_gpu_abi::interface::ShaderInterface;

#[allow(unused_imports)]
use super::*;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub(crate) struct ProducerInterfaceId(pub(crate) [u8; 32]);

impl ProducerInterfaceId {
    pub(crate) fn of(producer: Option<&vesuvite_shader::emit_spirv::SpirvShader>) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(b"vesuvite-producer-iface-v2");
        let Some(prod) = producer else {
            h.update(&[0]);
            return Self(*h.finalize().as_bytes());
        };
        h.update(&[1]);
        let mut first_by_key: std::collections::BTreeMap<(String, u32, u8), (u32, u8, u8, u8, bool)> =
            std::collections::BTreeMap::new();
        for o in prod.output_semantics.iter().chain(&prod.prim_output_semantics) {
            first_by_key
                .entry((o.name.to_ascii_lowercase(), o.index, o.kind))
                .or_insert((o.location, o.component, o.col, o.cols, o.per_primitive));
        }
        h.update(&(first_by_key.len() as u64).to_le_bytes());
        for ((name, index, kind), (location, component, col, cols, per_primitive)) in first_by_key {
            h.update(&(name.len() as u64).to_le_bytes());
            h.update(name.as_bytes());
            h.update(&index.to_le_bytes());
            h.update(&location.to_le_bytes());
            h.update(&[component, col, cols, u8::from(per_primitive), kind]);
        }
        Self(*h.finalize().as_bytes())
    }
}

/// A translated shader and the console resources its code reads.
pub(crate) struct Translated {
    pub(crate) host: vesuvite_shader::emit::HostShader,
    pub(crate) used: Vec<vesuvite_shader::UsedResource>,
    /// Whether its code can store to buffer memory ([`store_kinds`]); true when its code is not known.
    pub(crate) stores: bool,
    /// Whether it can store through raw addresses ([`store_kinds`]); true when its code is not known.
    pub(crate) stores_by_address: bool,
    /// Whether it can store to textures through unordered access ([`store_kinds`]); true when not known.
    pub(crate) stores_images: bool,
    /// A compute program's thread-group size on the console (`numthreads`;
    /// a host group runs one console group, whatever its own size).
    pub(crate) threads: Option<[u32; 3]>,
    /// Its code is a replacement's (`crate::shader_replace`), not the translation's.
    pub(crate) replaced: bool,
    pub(crate) spirv: Option<Arc<vesuvite_shader::emit_spirv::SpirvShader>>,
    pub(crate) spirv_bytes: Option<SpirvBytes>,
    pub(crate) final_memo: FinalBytecodeMemo,
    /// How the stage is bound; there is no translation without one.
    pub(crate) layout: super::interface::Layout,
    /// The root parameters with words of its console program.
    pub(crate) roots: Vec<(u8, vesuvite_gpu_abi::push_plan::RootKind)>,
}

/// Who made a module's code: v2, the replacements folder, or a caller that did not say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CodeOrigin {
    Translated,
    Replacement,
    Unattributed,
}

/// A translation's SPIR-V: kept for good when it cannot be read again, else let go once a pipeline is made from it.
pub(crate) struct SpirvBytes {
    pub(super) byte_len: usize,
    held: Mutex<Held>,
    /// Read again from the quad mask variant's cache entry.
    quad: bool,
    dual_src: bool,
    profile: crate::shader_cache::SpirvProfile,
    origin: CodeOrigin,
    /// Its shader cache entry, read again straight from there.
    cache_path: Option<std::path::PathBuf>,
}

/// Code as the makings share it. One step away from the bytes, so that a weak reference to it, which keeps the memory it points at, keeps two words and never the code.
pub(super) struct Shared(pub(super) Arc<[u8]>);

enum Held {
    /// A replacement's, or with no shader cache: never let go.
    Resident(Arc<[u8]>),
    /// In the shader cache, no pipeline made from it yet.
    Fresh(Arc<Shared>),
    /// In the shader cache, held by whoever makes a pipeline from it ([`super::make::hold_code`]) and, until the start is over, by the memo of its final code.
    Released(std::sync::Weak<Shared>),
}

impl Held {
    fn bytes(&self) -> Option<Arc<[u8]>> {
        match self {
            Held::Resident(b) => Some(b.clone()),
            Held::Fresh(code) => Some(code.0.clone()),
            Held::Released(weak) => weak.upgrade().map(|code| code.0.clone()),
        }
    }
}

impl SpirvBytes {
    pub(crate) fn resident(bytes: Arc<[u8]>) -> SpirvBytes {
        SpirvBytes::resident_from(bytes, CodeOrigin::Unattributed)
    }

    pub(crate) fn translated_resident(bytes: Arc<[u8]>) -> SpirvBytes {
        SpirvBytes::resident_from(bytes, CodeOrigin::Translated)
    }

    pub(crate) fn replacement(bytes: Arc<[u8]>) -> SpirvBytes {
        SpirvBytes::resident_from(bytes, CodeOrigin::Replacement)
    }

    fn resident_from(bytes: Arc<[u8]>, origin: CodeOrigin) -> SpirvBytes {
        SpirvBytes::new(Held::Resident(bytes), false, false, crate::shader_cache::SpirvProfile::default(), origin, None)
    }

    pub(crate) fn cached(
        bytes: Arc<[u8]>,
        quad: bool,
        dual_src: bool,
        profile: crate::shader_cache::SpirvProfile,
        cache_path: Option<std::path::PathBuf>,
    ) -> SpirvBytes {
        SpirvBytes::new(Held::Fresh(Arc::new(Shared(bytes))), quad, dual_src, profile, CodeOrigin::Translated, cache_path)
    }

    fn new(
        held: Held,
        quad: bool,
        dual_src: bool,
        profile: crate::shader_cache::SpirvProfile,
        origin: CodeOrigin,
        cache_path: Option<std::path::PathBuf>,
    ) -> SpirvBytes {
        let byte_len = held.bytes().expect("code starts resident or fresh").len();
        KEPT[3].fetch_add(byte_len as u64, std::sync::atomic::Ordering::Relaxed);
        SpirvBytes { byte_len, held: Mutex::new(held), quad, dual_src, profile, origin, cache_path }
    }

    pub(crate) fn origin(&self) -> CodeOrigin {
        self.origin
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Held> {
        self.held.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn peek_resident_or_fresh(&self) -> Option<Arc<[u8]>> {
        self.lock().bytes()
    }

    /// The code as makings share it, while something holds it; none of code that is never let go.
    pub(super) fn shared(&self) -> Option<Arc<Shared>> {
        match &*self.lock() {
            Held::Resident(_) => None,
            Held::Fresh(code) => Some(code.clone()),
            Held::Released(weak) => weak.upgrade(),
        }
    }

    /// The code, read again by `reload` (given `quad`, `dual_src` and `profile`) once let go; kept with `keep`, else held by a making.
    pub(crate) fn get(
        &self,
        keep: bool,
        reload: impl FnOnce(bool, bool, crate::shader_cache::SpirvProfile) -> Option<Arc<[u8]>>,
    ) -> Option<Arc<[u8]>> {
        if let Some(b) = Self::settle(&mut self.lock(), keep) {
            return Some(b);
        }
        if self.origin != CodeOrigin::Translated {
            return None;
        }
        let loaded = Arc::new(Shared(reload(self.quad, self.dual_src, self.profile)?));
        let mut held = self.lock();
        if let Some(b) = Self::settle(&mut held, keep) {
            return Some(b);
        }
        *held = Held::Released(Arc::downgrade(&loaded));
        Self::settle(&mut held, keep)
    }

    /// The code `held` still has, kept (`keep`) or held by this thread's making; none once it is gone.
    fn settle(held: &mut Held, keep: bool) -> Option<Arc<[u8]>> {
        use std::sync::atomic::Ordering::Relaxed;
        let code = match &*held {
            Held::Resident(b) => return Some(b.clone()),
            Held::Fresh(code) => code.clone(),
            Held::Released(weak) => weak.upgrade()?,
        };
        if keep {
            if matches!(held, Held::Released(_)) {
                KEPT[3].fetch_add(code.0.len() as u64, Relaxed);
                *held = Held::Fresh(code.clone());
            }
        } else if super::make::hold_code(&code) && matches!(held, Held::Fresh(_)) {
            KEPT[3].fetch_sub(code.0.len() as u64, Relaxed);
            *held = Held::Released(Arc::downgrade(&code));
        }
        Some(code.0.clone())
    }

    /// Lets go of code just read, held by this thread's making if there is one, so it lives on only there.
    fn let_go_held(&self) {
        if let Some(code) = self.shared() {
            super::make::hold_code(&code);
        }
        self.let_go();
    }

    /// Lets go of code kept by [`Self::get`]: it lives on only while something else holds it.
    pub(crate) fn let_go(&self) {
        let mut held = self.lock();
        if let Held::Fresh(code) = &*held {
            KEPT[3].fetch_sub(code.0.len() as u64, std::sync::atomic::Ordering::Relaxed);
            *held = Held::Released(Arc::downgrade(code));
        }
    }
}

impl Drop for SpirvBytes {
    fn drop(&mut self) {
        if !matches!(self.held.get_mut().unwrap_or_else(|e| e.into_inner()), Held::Released(_)) {
            KEPT[3].fetch_sub(self.byte_len as u64, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

impl Translated {
    /// Whether its SPIR-V is still in memory: kept, or let go but still held by someone.
    #[cfg(test)]
    pub(crate) fn has_resident_spirv(&self) -> bool {
        self.spirv_bytes.as_ref().and_then(SpirvBytes::peek_resident_or_fresh).is_some()
    }

    /// Its SPIR-V (`shader` is its own, read again from the shader cache once let go).
    pub(crate) fn code(&self, shader: &Shader) -> Option<Arc<[u8]>> {
        self.code_with_entry(shader, crate::shader_cache::global_store(), crate::shader_cache::TranslateEntry::V2)
    }

    #[cfg(test)]
    fn code_with(
        &self,
        shader: &Shader,
        store: &crate::shader_cache::ProfileCacheStore,
        translate: crate::shader_cache::Translator,
    ) -> Option<Arc<[u8]>> {
        self.code_with_entry(shader, store, crate::shader_cache::TranslateEntry::Custom(translate))
    }

    fn code_with_entry(
        &self,
        shader: &Shader,
        store: &crate::shader_cache::ProfileCacheStore,
        entry: crate::shader_cache::TranslateEntry,
    ) -> Option<Arc<[u8]>> {
        let sb = self.spirv_bytes.as_ref()?;
        // Asked before the code's lock is taken, so the two locks never nest.
        let keep = super::make::prewarm_keeps(shader);
        let bytes = sb.get(keep, |quad, dual_src, profile| {
            let began = std::time::Instant::now();
            let read = reload_spirv_with_entry(store, entry, &shader.container, quad, dual_src, profile, sb.cache_path.as_deref());
            self.final_memo.note_read(shader, sb.cache_path.as_deref(), began.elapsed(), read.is_some());
            read
        })?;
        // A job's last reference may have ended between the ask and the read, leaving the code kept unpinned.
        if keep && !super::make::prewarm_is_pinned(shader) {
            sb.let_go_held();
        }
        Some(bytes)
    }

    /// What the quad mask variant takes over from this, the program's own translation: its native reading.
    fn reuse(&self) -> Option<crate::shader_cache::NativeMeta> {
        Some(crate::shader_cache::NativeMeta {
            used: self.used.clone(),
            stores: self.stores,
            stores_by_address: self.stores_by_address,
            stores_images: self.stores_images,
            threads: self.threads,
            roots: self.roots.clone(),
        })
    }
}

/// Shaders translated a second time because their let-go code was not in the shader cache any more; 0 is expected.
static TRANSLATED_AGAIN: vesuvite_core::faults::FaultCounter =
    vesuvite_core::faults::FaultCounter::new(vesuvite_core::faults::FaultKind::Fault, "gpu.pipeline", "translated_again")
        .what("shaders translated a second time, as their code was no longer in the shader cache");

/// Named as the title's containers are: by the first 8 bytes of their BLAKE3.
fn translated_again(container: &[u8]) {
    let nth = TRANSLATED_AGAIN.hit();
    if vesuvite_core::faults::should_warn_pow2(nth) {
        tracing::warn!(nth, shader = &blake3::hash(container).to_hex()[..16], "shader: its SPIR-V, let go, was no longer in the shader cache and was translated again (said at each count that doubles)");
    }
}

/// Reads of let-go SPIR-V back, and shaders translated again for one, since the start.
pub(crate) fn code_read_again() -> [u64; 2] {
    [SPIRV_RELOADS[0].load(std::sync::atomic::Ordering::Relaxed), TRANSLATED_AGAIN.get()]
}

/// Reads of let-go SPIR-V back: their count and their time in ns.
pub(super) static SPIRV_RELOADS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl Shader {
    /// Lets go of the translated SPIR-V it keeps ([`SpirvBytes::let_go`]).
    #[allow(dead_code)]
    pub(crate) fn let_go_code(&self) {
        for t in [self.translated.get(), self.quad.get(), self.dual_src.get(), self.quad_dual_src.get()]
            .into_iter()
            .flatten()
            .flatten()
        {
            if let Some(sb) = &t.spirv_bytes {
                sb.let_go();
            }
        }
    }

    /// The compiler that made its translated code; none before translation or for replaced or unattributed code.
    #[allow(dead_code)]
    pub(crate) fn compiler(&self) -> Option<vesuvite_shader::CompilerProvenance> {
        match self.translated_if_ready()?.spirv_bytes.as_ref()?.origin() {
            CodeOrigin::Translated => Some(vesuvite_shader::CompilerProvenance::V2),
            CodeOrigin::Replacement | CodeOrigin::Unattributed => None,
        }
    }
}

// Vulkan 1.3 makes both formatless capabilities legal; the bound view's format features gate each access.
fn admit_spirv_formatless(bytes: &[u8]) -> Result<(), String> {
    crate::shader_replace::formatless_requirements(bytes)
        .map(|_| ())
        .map_err(|reason| format!("SPIR-V formatless storage image admission refused: {reason}"))
}

fn admit_translated(t: &Translated) -> Result<(), String> {
    let bytes = t
        .spirv_bytes
        .as_ref()
        .and_then(SpirvBytes::peek_resident_or_fresh)
        .ok_or_else(|| "SPIR-V formatless storage image admission refused: missing SPIR-V bytes".to_owned())?;
    admit_spirv_formatless(&bytes)
}

/// The SPIR-V of `container` as [`translate`] made it: from its entry at `cache_path`, else the cache again.
#[cfg_attr(not(test), allow(dead_code))]
fn reload_spirv(
    container: &[u8],
    quad: bool,
    dual_src: bool,
    profile: crate::shader_cache::SpirvProfile,
    cache_path: Option<&std::path::Path>,
) -> Option<Arc<[u8]>> {
    reload_spirv_with_entry(
        crate::shader_cache::global_store(),
        crate::shader_cache::TranslateEntry::V2,
        container,
        quad,
        dual_src,
        profile,
        cache_path,
    )
}

#[cfg(test)]
fn reload_spirv_with(
    store: &crate::shader_cache::ProfileCacheStore,
    translate: crate::shader_cache::Translator,
    container: &[u8],
    quad: bool,
    dual_src: bool,
    profile: crate::shader_cache::SpirvProfile,
    cache_path: Option<&std::path::Path>,
) -> Option<Arc<[u8]>> {
    reload_spirv_with_entry(
        store,
        crate::shader_cache::TranslateEntry::Custom(translate),
        container,
        quad,
        dual_src,
        profile,
        cache_path,
    )
}

/// Read back only as a v2 record made for this very request.
fn reload_spirv_with_entry(
    store: &crate::shader_cache::ProfileCacheStore,
    entry: crate::shader_cache::TranslateEntry,
    container: &[u8],
    quad: bool,
    dual_src: bool,
    profile: crate::shader_cache::SpirvProfile,
    cache_path: Option<&std::path::Path>,
) -> Option<Arc<[u8]>> {
    use std::sync::atomic::Ordering::Relaxed;
    let began = std::time::Instant::now();
    let direct = cache_path.and_then(|path| {
        let expect = store.expect_v2(container, quad, dual_src, profile).ok()?;
        crate::shader_cache::read_spirv_bytes_from_path(path, &expect)
    });
    let bytes = direct.or_else(|| {
        match store.spirv_shader_split_entry(
            container,
            quad,
            dual_src,
            profile,
            None,
            native_meta_from_container,
            native_meta_from_programs,
            entry,
        ) {
            Ok(c) => {
                if c.translated_now {
                    translated_again(container);
                }
                Some(c.bytes)
            }
            Err(e) => {
                tracing::warn!(error = %e, shader = &blake3::hash(container).to_hex()[..16], "shader: its SPIR-V, let go, does not read again from the shader cache");
                None
            }
        }
    });
    let bytes = bytes.and_then(|bytes| match admit_spirv_formatless(&bytes) {
        Ok(()) => Some(bytes),
        Err(e) => {
            tracing::warn!(error = %e, "shader: reloaded SPIR-V refused by formatless admission");
            None
        }
    });
    SPIRV_RELOADS[0].fetch_add(1, Relaxed);
    SPIRV_RELOADS[1].fetch_add(u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX), Relaxed);
    bytes
}

/// `VSV_SHADER_SAVE`'s folder, read once per translation made and never for one already made.
fn shader_save_dir() -> Option<std::path::PathBuf> {
    #[cfg(test)]
    hot_path_tests::note_env_read();
    std::env::var_os("VSV_SHADER_SAVE").map(std::path::PathBuf::from)
}

#[cfg(test)]
mod hot_path_tests;
#[cfg(all(test, target_os = "linux"))]
mod late_read_bench;

impl Shader {
    pub(crate) fn translated_if_ready(&self) -> Option<&Translated> {
        self.translated.get().and_then(|t| t.as_ref())
    }

    pub(crate) fn ps_translated_if_ready(&self, quad: bool, dual_src: bool) -> Option<&Translated> {
        self.ps_cell(quad, dual_src).get().and_then(|t| t.as_ref())
    }

    fn ps_cell(&self, quad: bool, dual_src: bool) -> &OnceLock<Option<Translated>> {
        match (quad, dual_src) {
            (false, false) => &self.translated,
            (true, false) => &self.quad,
            (false, true) => &self.dual_src,
            (true, true) => &self.quad_dual_src,
        }
    }

    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        // Every bind asks this several times a stage: one already made or refused is answered before anything else is read.
        if let Some(made) = self.translated.get() {
            return made.as_ref();
        }
        self.translated_with(
            crate::shader_cache::global_store(),
            crate::shader_cache::Selector::active(),
            crate::shader_cache::SpirvProfile::active(),
        )
    }

    fn translated_with(
        &self,
        store: &crate::shader_cache::ProfileCacheStore,
        selector: crate::shader_cache::Selector,
        profile: crate::shader_cache::SpirvProfile,
    ) -> Option<&Translated> {
        self.translated_with_parity(store, selector, profile, crate::backend::parity_enabled())
    }

    fn translated_with_parity(
        &self,
        store: &crate::shader_cache::ProfileCacheStore,
        selector: crate::shader_cache::Selector,
        profile: crate::shader_cache::SpirvProfile,
        parity_on: bool,
    ) -> Option<&Translated> {
        // Before the environment (a process-wide lock) is read.
        if let Some(made) = self.translated.get() {
            return made.as_ref();
        }
        timed(&self.translated, || self.translate_under_records(false, false, store, selector, profile, parity_on))
    }

    /// `VSV_SHADER_SAVE=<dir>`: the shader as the title gave it (`.cdxil`) and as it is on records (`.spv`).
    fn save(&self, dir: &std::path::Path, done: Option<&Translated>) {
        let _ = std::fs::create_dir_all(dir);
        let stem = format!("{}.{}", self.hash, self.stage);
        let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), self.container.as_slice());
        if let Some(bytes) = done.and_then(|t| t.spirv_bytes.as_ref()).and_then(SpirvBytes::peek_resident_or_fresh) {
            let _ = std::fs::write(dir.join(format!("{stem}.spv")), &*bytes);
        }
    }

    /// Our replacement of this program: what its `.interface` file and the console's layout say of it, with the converted module and its plan.
    fn replaced_under_records(&self) -> Option<Translated> {
        let chosen = self.records_replacement()?.digest;
        let (host, native) = replaced_program(&self.container, &self.hash, self.stage)?;
        // That may have refused one of the two builds: the names of this pipeline are of the other by then.
        let form = self.records_replacement().filter(|form| form.digest == chosen)?;
        let layout = super::interface::Layout::of(self.interface(), vesuvite_shader::HwStage::Cs, Some(&form.plan), &native.roots)
            .inspect_err(|why| tracing::error!(shader = ?self, "replacement under records: {why}"))
            .ok()?;
        Some(Translated {
            host,
            used: native.used,
            stores: native.stores,
            stores_by_address: native.stores_by_address,
            stores_images: native.stores_images,
            threads: native.threads,
            replaced: true,
            spirv: None,
            spirv_bytes: Some(SpirvBytes::replacement(Arc::from(&*form.code))),
            final_memo: Default::default(),
            layout,
            roots: native.roots,
        })
    }

    /// The title's own program under records, with its push plan, or our replacement of it. A refusal of the compiler is no fault: the pipeline is not made ([`super::interface::settled`]).
    fn translate_under_records(
        &self,
        quad: bool,
        dual_src: bool,
        store: &crate::shader_cache::ProfileCacheStore,
        selector: crate::shader_cache::Selector,
        profile: crate::shader_cache::SpirvProfile,
        parity_on: bool,
    ) -> Option<Translated> {
        let done = self.translate_variant(quad, dual_src, store, selector, profile, parity_on);
        if !(quad || dual_src)
            && let Some(dir) = shader_save_dir()
        {
            self.save(&dir, done.as_ref());
        }
        done
    }

    fn translate_variant(
        &self,
        quad: bool,
        dual_src: bool,
        store: &crate::shader_cache::ProfileCacheStore,
        selector: crate::shader_cache::Selector,
        profile: crate::shader_cache::SpirvProfile,
        parity_on: bool,
    ) -> Option<Translated> {
        let fault = |why: &str| {
            super::interface::fault("", &[], &format!("{self:?} quad={quad} dual_src={dual_src}: {why}"));
            None
        };
        if let Err(e) = selector.ready() {
            super::record_shader_parity_error_if(parity_on, self.stage, &self.hash, dual_src, &e);
            tracing::debug!(stage = self.stage, hash = %self.hash, error = %e, "shader: not translated");
            return None;
        }
        let Some(interface) = self.interface() else {
            return fault("the title's program was asked for code, which only its form under records has");
        };
        if (quad || dual_src) && self.stage != "pixel" {
            return None;
        }
        if super::interface::takes_replacement(self, quad, dual_src) {
            let made = self.replaced_under_records();
            if made.is_none() {
                self.replacement_refused();
            }
            return made;
        }
        let profile = profile.under(interface);
        let _zone = vesuvite_tracy::zone!("shader translation (records)", "{self:?} quad={quad} dual_src={dual_src}");
        match translate_with(store, &self.container, quad, dual_src, selector, profile) {
            Ok(t) => {
                crate::halves::translated(&self.hash, self.stage, &t.host);
                #[cfg(feature = "diagnostics")]
                note_lds_meetings(&self.hash, t.host.lds_meetings);
                KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                tracing::trace!(shader = ?self, quad, dual_src, layout = ?t.layout, "shader: translated under records");
                Some(t)
            }
            Err(e) => {
                super::record_shader_parity_error_if(parity_on, self.stage, &self.hash, dual_src, &e);
                match store.refused(&self.container, quad, dual_src, profile) {
                Some(reason) => {
                    self.note_refused(quad, dual_src, reason);
                    // Here too, as whoever chose this shader's pipelines did not know it yet.
                    super::interface::say_once(self, (quad, dual_src), super::interface::Why::Refused(reason));
                    tracing::debug!(shader = ?self, quad, dual_src, error = %e, "shader: refused under records");
                    None
                }
                None => fault(&e),
            }
            }
        }
    }

    /// Pixel shader translation for the requested `(quad, dual_src)` variant, reusing plain native metadata.
    pub(crate) fn ps_translated(&self, quad: bool, dual_src: bool) -> Option<&Translated> {
        if let Some(made) = self.ps_cell(quad, dual_src).get() {
            return made.as_ref();
        }
        self.ps_translated_with(
            quad,
            dual_src,
            crate::shader_cache::global_store(),
            crate::shader_cache::Selector::active(),
            crate::shader_cache::SpirvProfile::active(),
        )
    }

    fn ps_translated_with(
        &self,
        quad: bool,
        dual_src: bool,
        store: &crate::shader_cache::ProfileCacheStore,
        selector: crate::shader_cache::Selector,
        profile: crate::shader_cache::SpirvProfile,
    ) -> Option<&Translated> {
        let cell = match (quad, dual_src) {
            (false, false) => return self.translated_with(store, selector, profile),
            (true, false) => &self.quad,
            (false, true) => &self.dual_src,
            (true, true) => &self.quad_dual_src,
        };
        timed(cell, || self.translate_under_records(quad, dual_src, store, selector, profile, crate::backend::parity_enabled()))
    }
}

/// The time taken to have a shader's translation (or its quad mask
/// variant's), in ns since the start: by the thread that made it (with the
/// cache's read and the console program's parse; a variant's includes its
/// program's translation where that was made for it), and by threads that
/// waited for another's to be made. Read by the "host pipelines: all made" line.
pub(crate) static TRANSLATION_NS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// `cell`'s translation, made by `init` on first use, its time counted in
/// [`TRANSLATION_NS`] unless it was there already.
pub(super) fn timed(cell: &OnceLock<Option<Translated>>, init: impl FnOnce() -> Option<Translated>) -> Option<&Translated> {
    if let Some(t) = cell.get() {
        return t.as_ref();
    }
    let began = std::time::Instant::now();
    let mut made_here = false;
    let t = cell.get_or_init(|| {
        made_here = true;
        init()
    });
    let ns = u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX);
    TRANSLATION_NS[usize::from(!made_here)].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    t.as_ref()
}

/// Whether the console depth-tests the pixel program of `container` before it
/// runs. For the diagnostics' counts: `vesuvite_shader::DepthPlan` declares such a
/// program `EarlyFragmentTests`, and its quad mask variant late with a cause.
pub(super) fn depth_first(container: &[u8]) -> bool {
    use vesuvite_shader::{Container, FourCC, HwStage, native::StageIo};
    let Some(programs) = Container::parse(container)
        .ok()
        .and_then(|c| vesuvite_shader::native_programs(c.part(FourCC::DXIL)?.data).ok())
    else {
        return false;
    };
    programs.iter().any(|p| {
        matches!((p.stage, &p.io), (HwStage::Ps, StageIo::Ps { db_shader_control, .. })
            if vesuvite_shader::DbShaderControl(*db_shader_control).depth_before_shader())
    })
}

/// What a replaced program says of its bindings and what the title's program reads: made of the replacement's `.interface` file and the console's layout, without a translation (`shader_replace::pre_translation_interface`).
fn replaced_program(container: &[u8], hash: &str, stage: &str) -> Option<(vesuvite_shader::emit::HostShader, crate::shader_cache::NativeMeta)> {
    use vesuvite_shader::HwStage;
    let interface = crate::shader_replace::pre_translation_interface(hash, stage, true)?;
    let programs = programs_of(container).ok()?;
    let native = programs.iter().find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs))?;
    let mut host = interface(native)?;
    crate::shader_replace::apply(hash, stage, &mut host)?;
    Some((host, native_meta_from_programs(&programs)))
}

#[cfg(feature = "diagnostics")]
fn note_lds_meetings(hash: &str, [made, left]: [u32; 2]) {
    use std::sync::atomic::Ordering::Relaxed;
    if made + left == 0 {
        return;
    }
    LDS_MEETINGS[0].fetch_add(1, Relaxed);
    LDS_MEETINGS[1].fetch_add(u64::from(made), Relaxed);
    LDS_MEETINGS[2].fetch_add(u64::from(left), Relaxed);
    tracing::debug!(hash, made, left, "console waves in two host waves: LDS meetings made, and left out where no LDS write lies since they met");
}

/// The console programs of `container`; none for the PC layout.
pub(super) fn programs_of(container: &[u8]) -> Result<Vec<vesuvite_shader::NativeProgram>, String> {
    use vesuvite_shader::{Container, FourCC};
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    match c.part(FourCC::DXIL) {
        Some(part) => vesuvite_shader::native_programs(part.data).map_err(|e| e.to_string()),
        None => Ok(Vec::new()),
    }
}

fn translate_with(
    store: &crate::shader_cache::ProfileCacheStore,
    container: &[u8],
    quad_masked: bool,
    dual_src: bool,
    selector: crate::shader_cache::Selector,
    profile: crate::shader_cache::SpirvProfile,
) -> Result<Translated, String> {
    let translated = translate_raw_with(store, container, quad_masked, dual_src, selector, profile)?;
    admit_translated(&translated)?;
    Ok(translated)
}

fn translate_raw_with(
    store: &crate::shader_cache::ProfileCacheStore,
    container: &[u8],
    quad_masked: bool,
    dual_src: bool,
    selector: crate::shader_cache::Selector,
    profile: crate::shader_cache::SpirvProfile,
) -> Result<Translated, String> {
    selector.ready()?;
    let crate::shader_cache::CachedSpirv { shader, bytes, native, cache_path, .. } = store.spirv_shader_split_entry(
        container,
        quad_masked,
        dual_src,
        profile,
        None,
        native_meta_from_container,
        native_meta_from_programs,
        selector.entry,
    )?;
    let layout = super::interface::Layout::of(profile.interface(), shader.stage, shader.push_plan.as_ref(), &native.roots)?;
    let spirv_bytes = if cache_path.is_some() {
        SpirvBytes::cached(bytes, quad_masked, dual_src, profile, cache_path)
    } else {
        SpirvBytes::translated_resident(bytes)
    };
    Ok(Translated {
        host: shader.to_host_shader(),
        used: native.used,
        stores: native.stores,
        stores_by_address: native.stores_by_address,
        stores_images: native.stores_images,
        threads: native.threads,
        replaced: false,
        spirv: Some(Arc::new(shader)),
        spirv_bytes: Some(spirv_bytes),
        final_memo: FinalBytecodeMemo::default(),
        layout,
        roots: native.roots,
    })
}

/// What the pipeline reads of the console programs of `container`, each decoded once.
pub(crate) fn native_meta_from_container(container: &[u8]) -> Result<crate::shader_cache::NativeMeta, String> {
    Ok(native_meta_from_programs(&programs_of(container)?))
}

/// What the pipeline reads of already-decoded console programs (shared with the single-decode cache miss path).
pub(crate) fn native_meta_from_programs(programs: &[vesuvite_shader::NativeProgram]) -> crate::shader_cache::NativeMeta {
    use vesuvite_shader::HwStage;
    let [stores, stores_by_address, stores_images] = if programs.is_empty() {
        [true; 3]
    } else {
        programs.iter().map(store_kinds).fold([false; 3], |a, k| std::array::from_fn(|i| a[i] || k[i]))
    };
    let threads = programs.iter().find_map(|p| match p.io {
        vesuvite_shader::native::StageIo::Cs(cs) => Some(cs.threads),
        _ => None,
    });
    let used = programs
        .iter()
        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs))
        .map(|p| p.used.clone())
        .unwrap_or_default();
    // Both programs of a container are of one root signature; the first one's is taken, as `used` is.
    let roots = programs
        .iter()
        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs))
        .map(|p| vesuvite_shader::root_params(&p.layout))
        .unwrap_or_default();
    crate::shader_cache::NativeMeta { used, stores, stores_by_address, stores_images, threads, roots }
}

/// The console's ray-tracing structure builder (`XboxBvhBuilder.dll`; its programs are the
/// ones with a spilled user-data table) never runs: its calls are answered by host structures
/// (`crate::bvh`), so its stages are dispatched only when those calls are not hooked. Its
/// pipelines are created by the DLL as any other; none gets a host pipeline, and a dispatch of
/// one is dropped (`draw.rs`).
/// Whether `shaders` are a pipeline of the structure builder.
pub(super) fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    use vesuvite_shader::{Container, FourCC};
    let [shader] = shaders else { return false };
    if shader.stage != "compute" {
        return false;
    }
    let Ok(c) = Container::parse(&shader.container) else {
        return false;
    };
    c.part(FourCC::DXIL)
        .and_then(|part| vesuvite_shader::native_programs(part.data).ok())
        .is_some_and(|programs| programs.iter().any(vesuvite_shader::NativeProgram::is_spilled))
}

/// Whether the title's pipeline `this` is one of the structure builder's.
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// Whether a console program, decoded once, can store to buffers, by raw address and to images (unknown code: all).
fn store_kinds(program: &vesuvite_shader::NativeProgram) -> [bool; 3] {
    use vesuvite_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return [true; 3];
    };
    let mut kinds = [false; 3];
    for i in &code {
        let name = i.name();
        let store = || name.is_none_or(|n| (n.contains("store") || n.contains("atomic")) && !n.contains("scratch"));
        match i.encoding {
            Encoding::Mubuf | Encoding::Mtbuf => kinds[0] |= store(),
            Encoding::Smem | Encoding::Flat | Encoding::Global | Encoding::Sop1 => {
                let writes = if matches!(i.encoding, Encoding::Sop1) {
                    name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64"))
                } else {
                    store()
                };
                kinds[0] |= writes;
                kinds[1] |= writes;
            }
            Encoding::Mimg => kinds[2] |= name.is_none_or(|n| n.contains("store") || n.contains("atomic")),
            _ => {}
        }
        if kinds == [true; 3] {
            break;
        }
    }
    kinds
}

#[cfg(test)]
pub(crate) mod spirv_bytes_tests {
    use super::super::make::CodeHold;
    use super::*;
    use std::sync::atomic::Ordering::Relaxed;

    /// The tests read the shared `KEPT[3]`, so they run one at a time.
    pub(crate) static SERIAL: Mutex<()> = Mutex::new(());

    fn code(n: u8) -> Arc<[u8]> {
        (0..64).map(|i| i ^ n).collect::<Vec<u8>>().into()
    }

    fn weak_of(bytes: &SpirvBytes) -> std::sync::Weak<[u8]> {
        bytes.peek_resident_or_fresh().map_or_else(|| Arc::downgrade(&code(0)), |b| Arc::downgrade(&b))
    }

    #[test]
    fn cached_code_is_counted_once_and_let_go_after_the_making() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let before = KEPT[3].load(Relaxed);
        let original = code(1);
        let profile = crate::shader_cache::SpirvProfile::default();
        let bytes = SpirvBytes::cached(original.clone(), false, false, profile, None);
        assert_eq!(KEPT[3].load(Relaxed), before + 64);
        assert_eq!(bytes.get(false, |_, _, _| unreachable!()).as_deref(), Some(&original[..]));
        assert_eq!(KEPT[3].load(Relaxed), before + 64, "read outside a making: still kept");
        drop(original);
        let hold = CodeHold::begin();
        let held = bytes.get(false, |_, _, _| unreachable!()).unwrap();
        assert_eq!(KEPT[3].load(Relaxed), before, "the making holds it, the table no longer counts it");
        let weak = weak_of(&bytes);
        drop(held);
        assert!(weak.upgrade().is_some(), "held by the making until it ends");
        drop(hold);
        assert!(weak.upgrade().is_none(), "let go once the making ends");
        drop(bytes);
        assert_eq!(KEPT[3].load(Relaxed), before);
    }

    #[test]
    fn let_go_code_reads_again_identically() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let profile = crate::shader_cache::SpirvProfile::new(true, false, false, false, false, false);
        let bytes = SpirvBytes::cached(code(2), true, true, profile, None);
        {
            let _hold = CodeHold::begin();
            bytes.get(false, |_, _, _| unreachable!()).unwrap();
        }
        assert!(weak_of(&bytes).upgrade().is_none());
        let mut reloads = Vec::new();
        let hold = CodeHold::begin();
        let again = bytes.get(false, |quad, dual_src, prof| {
            reloads.push((quad, dual_src, prof));
            Some(code(2))
        });
        assert_eq!(again.as_deref(), Some(&code(2)[..]));
        assert_eq!(reloads, [(true, true, profile)], "read again once, from the variant's entry");
        assert_eq!(bytes.get(false, |_, _, _| unreachable!()).as_deref(), Some(&code(2)[..]), "held: not read again");
        drop(again);
        drop(hold);
        assert!(weak_of(&bytes).upgrade().is_none());
        assert!(bytes.get(false, |_, _, _| None).is_none(), "a failed read gives no code");
    }

    #[test]
    fn resident_code_is_never_let_go() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let before = KEPT[3].load(Relaxed);
        let bytes = SpirvBytes::resident(code(3));
        {
            let _hold = CodeHold::begin();
            assert_eq!(bytes.get(false, |_, _, _| unreachable!()).as_deref(), Some(&code(3)[..]));
        }
        assert!(weak_of(&bytes).upgrade().is_some());
        assert_eq!(KEPT[3].load(Relaxed), before + 64);
        drop(bytes);
        assert_eq!(KEPT[3].load(Relaxed), before);
    }

    #[test]
    fn nested_holds_keep_the_outer_making_s_code() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let bytes = SpirvBytes::cached(code(4), false, false, crate::shader_cache::SpirvProfile::default(), None);
        let outer = CodeHold::begin();
        bytes.get(false, |_, _, _| unreachable!()).unwrap();
        drop(CodeHold::begin());
        assert!(weak_of(&bytes).upgrade().is_some());
        drop(outer);
        assert!(weak_of(&bytes).upgrade().is_none());
    }

    #[test]
    fn without_a_shader_cache_a_reload_fails_gracefully() {
        let profile = crate::shader_cache::SpirvProfile::default();
        assert!(reload_spirv(b"not a shader container", false, false, profile, None).is_none());
        assert!(reload_spirv(b"not a shader container", true, false, profile, None).is_none());
        assert!(reload_spirv(b"not a shader container", false, true, profile, None).is_none());
        assert!(reload_spirv(b"not a shader container", true, true, profile, None).is_none());
    }

    #[test]
    fn kept_code_outlives_the_making_until_let_go() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let before = KEPT[3].load(Relaxed);
        let bytes = SpirvBytes::cached(code(5), false, false, crate::shader_cache::SpirvProfile::default(), None);
        let hold = CodeHold::begin();
        let got = bytes.get(true, |_, _, _| unreachable!()).unwrap();
        assert!(matches!(*bytes.held.lock().unwrap(), Held::Fresh(_)), "kept: still fresh in a making");
        assert_eq!(KEPT[3].load(Relaxed), before + 64);
        drop(hold);
        let weak = weak_of(&bytes);
        bytes.let_go();
        assert!(matches!(*bytes.held.lock().unwrap(), Held::Released(_)));
        assert_eq!(KEPT[3].load(Relaxed), before, "let go: no longer counted");
        assert!(weak.upgrade().is_some(), "alive while its reader holds it");
        drop(got);
        assert!(weak.upgrade().is_none(), "gone once nothing holds it");
        bytes.let_go();
        drop(bytes);
        assert_eq!(KEPT[3].load(Relaxed), before);
    }

    #[test]
    fn kept_reads_repin_the_code_and_let_go_balances() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let profile = crate::shader_cache::SpirvProfile::default();
        let bytes = SpirvBytes::cached(code(6), true, false, profile, None);
        let before = KEPT[3].load(Relaxed) - 64;
        {
            let _hold = CodeHold::begin();
            bytes.get(false, |_, _, _| unreachable!()).unwrap();
            assert_eq!(KEPT[3].load(Relaxed), before);
            bytes.get(true, |_, _, _| unreachable!()).unwrap();
            assert!(matches!(*bytes.held.lock().unwrap(), Held::Fresh(_)), "still held: kept again, not read");
            assert_eq!(KEPT[3].load(Relaxed), before + 64);
        }
        bytes.let_go();
        assert_eq!(KEPT[3].load(Relaxed), before);
        assert!(weak_of(&bytes).upgrade().is_none());
        let mut reloads = Vec::new();
        let again = bytes.get(true, |quad, dual_src, prof| {
            reloads.push((quad, dual_src, prof));
            Some(code(6))
        });
        assert_eq!(again.as_deref(), Some(&code(6)[..]));
        assert_eq!(reloads, [(true, false, profile)]);
        assert!(matches!(*bytes.held.lock().unwrap(), Held::Fresh(_)), "read again and kept");
        assert_eq!(KEPT[3].load(Relaxed), before + 64);
        drop(again);
        assert_eq!(bytes.get(true, |_, _, _| unreachable!()).as_deref(), Some(&code(6)[..]), "kept: not read again");
        bytes.let_go();
        assert_eq!(KEPT[3].load(Relaxed), before, "balanced");
        assert!(weak_of(&bytes).upgrade().is_none());
        drop(bytes);
        assert_eq!(KEPT[3].load(Relaxed), before);
    }

    #[test]
    fn kept_read_found_unpinned_is_let_go_into_the_making() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let before = KEPT[3].load(Relaxed);
        let sb = SpirvBytes::cached(code(8), false, false, crate::shader_cache::SpirvProfile::default(), None);
        let hold = CodeHold::begin();
        let bytes = sb.get(true, |_, _, _| unreachable!()).unwrap();
        assert_eq!(KEPT[3].load(Relaxed), before + 64);
        sb.let_go_held();
        assert_eq!(KEPT[3].load(Relaxed), before, "no longer counted once found unpinned");
        let weak = weak_of(&sb);
        drop(bytes);
        assert!(weak.upgrade().is_some(), "held by the making until it ends");
        sb.let_go_held();
        assert_eq!(KEPT[3].load(Relaxed), before, "a second let go changes nothing");
        drop(hold);
        assert!(weak.upgrade().is_none(), "dies once the making ends");
        drop(sb);
        assert_eq!(KEPT[3].load(Relaxed), before);
    }

    #[test]
    fn resident_code_is_untouched_by_let_go() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let before = KEPT[3].load(Relaxed);
        let bytes = SpirvBytes::resident(code(7));
        bytes.let_go();
        assert!(matches!(*bytes.held.lock().unwrap(), Held::Resident(_)));
        assert_eq!(KEPT[3].load(Relaxed), before + 64);
        assert_eq!(bytes.get(true, |_, _, _| unreachable!()).as_deref(), Some(&code(7)[..]));
        assert_eq!(bytes.get(false, |_, _, _| unreachable!()).as_deref(), Some(&code(7)[..]));
        drop(bytes);
        assert_eq!(KEPT[3].load(Relaxed), before);
    }
}

#[cfg(test)]
mod store_kinds_tests {
    use super::*;
    use vesuvite_shader::{HwStage, NativeProgram, native::StageIo};

    fn program(code: Vec<u8>) -> NativeProgram {
        NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 0,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::None,
            code,
        }
    }

    fn host() -> vesuvite_shader::emit::HostShader {
        vesuvite_shader::emit::HostShader {
            stage: HwStage::Ps,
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
        }
    }

    fn end_only() -> NativeProgram {
        program(0xbf81_0000u32.to_le_bytes().to_vec())
    }

    #[test]
    fn code_that_does_not_decode_can_store_anywhere() {
        assert_eq!(store_kinds(&program(vec![0; 3])), [true; 3]);
        assert_eq!(store_kinds(&end_only()), [false; 3], "s_endpgm alone stores nothing");
    }

    #[test]
    fn no_programs_can_store_anywhere() {
        let t = native_meta_from_programs(&[]);
        assert!(t.stores && t.stores_by_address && t.stores_images);
        let t = native_meta_from_programs(&[end_only()]);
        assert!(!t.stores && !t.stores_by_address && !t.stores_images);
        let t = native_meta_from_programs(&[end_only(), program(vec![0; 3])]);
        assert!(t.stores && t.stores_by_address && t.stores_images, "any program's kinds count");
    }
}

#[cfg(test)]
mod profile_and_formatless_tests {
    use super::super::make::CodeHold;
    use super::*;
    use crate::shader_cache::test_support::{self, calls, entries, host};
    use crate::shader_cache::{ActiveConfig, ProfileCacheStore, Selector, SpirvProfile, TranslateEntry, Translator};
    use vesuvite_shader::CompilerProvenance::V2;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    fn sel(translate: Translator) -> Selector {
        Selector { config: ActiveConfig::Ok, entry: TranslateEntry::Custom(translate) }
    }

    fn v2() -> Selector {
        Selector { config: ActiveConfig::Ok, entry: TranslateEntry::V2 }
    }

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let id = SEQ.fetch_add(1, Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "vesuvite-translate-{label}-{}-{id}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create temp translate dir");
            Self(dir)
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn caps_with(read: bool, write: bool) -> vesuvite_gpu_abi::DeviceCapabilities {
        vesuvite_gpu_abi::DeviceCapabilities {
            storage_image_read_without_format: read,
            storage_image_write_without_format: write,
            ..Default::default()
        }
    }

    fn test_shader(stage: &'static str, hash: &str, container: Vec<u8>) -> Shader {
        Shader {
            stage,
            hash: hash.to_owned(),
            container: Arc::new(container),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            dual_src: OnceLock::new(),
            quad_dual_src: OnceLock::new(),
            under: crate::pipeline::interface::tests::on_records(stage, &hash),
        }
    }

    fn spv_has_maximal_reconvergence(bytes: &[u8]) -> (bool, bool) {
        use vesuvite_shader::emit_spirv::types::{exec_mode, op};
        assert!(bytes.len() >= 20 && bytes.len() % 4 == 0);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(words[0], 0x0723_0203);
        let mut entry_id = None;
        let mut has_ext = false;
        let mut has_mode = false;
        let mut i = 5;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let opcode = (words[i] & 0xffff) as u16;
            assert!(wc >= 1 && i + wc <= words.len());
            let ops = &words[i + 1..i + wc];
            if opcode == op::ENTRY_POINT && ops.len() >= 2 {
                entry_id = Some(ops[1]);
            } else if opcode == op::EXTENSION {
                let raw: Vec<u8> = ops.iter().flat_map(|w| w.to_le_bytes()).collect();
                let nul = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
                if &raw[..nul] == b"SPV_KHR_maximal_reconvergence" {
                    has_ext = true;
                }
            } else if opcode == op::EXECUTION_MODE && ops.len() >= 2 {
                if Some(ops[0]) == entry_id && ops[1] == exec_mode::MAXIMALLY_RECONVERGES_KHR {
                    has_mode = true;
                }
            }
            i += wc;
        }
        (has_ext, has_mode)
    }

    fn formatless_ps_container(read: bool, write: bool) -> Vec<u8> {
        const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
        const REC: usize = 0x80;
        const PS_PATCHES: usize = 0x14c;
        const PATCH_BYTES: usize = 4 + 10 * 10 * 4;
        const LAYOUT_OFF: usize = 0xf00;
        const USED_OFF: usize = 0xf40;
        const CODE: usize = 0xf80;
        let put32 = |buf: &mut [u8], at: usize, v: u32| buf[at..at + 4].copy_from_slice(&v.to_le_bytes());
        let put64 = |buf: &mut [u8], at: usize, v: u64| buf[at..at + 8].copy_from_slice(&v.to_le_bytes());

        let mut words: Vec<u32> = vec![
            0xbe81_0380,
            0x7e00_0280,
            0x7e02_0280,
            0x7e04_0281,
            0x7e06_0282,
            0x7e08_0283,
            0x7e0a_0284,
        ];
        if read {
            words.extend_from_slice(&[0xf40c_0100, 0xfa00_0000, 0xf000_0108, 0x0001_0200]);
        }
        if write {
            words.extend_from_slice(&[0xf40c_0300, 0xfa00_0020, 0xf020_0f08, 0x0003_0200]);
        }
        words.extend_from_slice(&[
            0xf800_000f,
            0x0504_0302,
            0xf800_081f,
            0x0504_0302,
            0xbf81_0000,
        ]);
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();

        let mut p = vec![0u8; CODE + code.len()];
        put64(&mut p, 0, 6);
        for off in [0x08, 0x10, 0x18, 0x20, 0x28, 0x48, 0x60] {
            put64(&mut p, off, ABSENT);
        }
        put64(&mut p, 0x30, REC as u64);
        put64(&mut p, REC, CODE as u64);
        put64(&mut p, REC + 0x08, code.len() as u64);
        put32(&mut p, REC + 0x14, (1 << 5) | (2 << 16));
        put64(&mut p, REC + 0x28, LAYOUT_OFF as u64);
        put64(&mut p, REC + 0x30, USED_OFF as u64);
        put32(&mut p, REC + 0x38, 1);
        let used_count = u32::from(read) + u32::from(write);
        put32(&mut p, REC + 0x3c, used_count);
        put32(&mut p, REC + 0x50, 8);

        put32(&mut p, LAYOUT_OFF, 3);
        put32(&mut p, LAYOUT_OFF + 4, 0);
        put32(&mut p, LAYOUT_OFF + 8, 1);
        put32(&mut p, LAYOUT_OFF + 12, 0);
        p[LAYOUT_OFF + 16] = 0;
        p[LAYOUT_OFF + 17] = 0;

        let mut u_at = USED_OFF;
        if read {
            p[u_at] = 3;
            p[u_at + 1] = 3;
            put32(&mut p, u_at + 4, 0);
            put32(&mut p, u_at + 8, 0);
            put32(&mut p, u_at + 12, 0);
            p[u_at + 16] = 8;
            p[u_at + 17] = 0;
            p[u_at + 18] = 0;
            u_at += 20;
        }
        if write {
            p[u_at] = 3;
            p[u_at + 1] = 3;
            put32(&mut p, u_at + 4, 8);
            put32(&mut p, u_at + 8, 1);
            put32(&mut p, u_at + 12, 0);
            p[u_at + 16] = 8;
            p[u_at + 17] = 0;
            p[u_at + 18] = 0;
        }

        let stage = REC + 0x54;
        for mrt in 0..8usize {
            put32(&mut p, stage + PS_PATCHES + mrt * PATCH_BYTES, u32::MAX);
        }
        p[CODE..].copy_from_slice(&code);

        let mut fssm = b"FSSM".to_vec();
        fssm.extend_from_slice(&0x101u32.to_le_bytes());
        fssm.extend_from_slice(&(p.len() as u64).to_le_bytes());
        fssm.extend_from_slice(&p);
        let (mut a, mut b) = (1u32, 0u32);
        for &x in &fssm {
            a = (a + u32::from(x)) % 65521;
            b = (b + a) % 65521;
        }
        let n = u16::try_from(fssm.len()).expect("stored deflate block <= 64 KiB");
        let mut z = vec![0x78, 0x01, 0x01];
        z.extend_from_slice(&n.to_le_bytes());
        z.extend_from_slice(&(!n).to_le_bytes());
        z.extend_from_slice(&fssm);
        z.extend_from_slice(&((b << 16) | a).to_be_bytes());
        let mut blob = b"XBCH".to_vec();
        blob.extend_from_slice(&3u32.to_le_bytes());
        blob.extend_from_slice(&(z.len() as u64).to_le_bytes());
        blob.extend_from_slice(&(fssm.len() as u64).to_le_bytes());
        blob.extend_from_slice(&z);
        let mut dxil = vec![0u8; 0x30];
        dxil[0x18..0x1c].copy_from_slice(b"XDAT");
        put32(&mut dxil, 0x1c, 1);
        put32(&mut dxil, 0x20, 0x24);
        put32(&mut dxil, 0x24, 0x0d);
        put32(&mut dxil, 0x28, 0x30);
        put32(&mut dxil, 0x2c, blob.len() as u32);
        dxil.extend_from_slice(&blob);

        let entries: &[(u32, u32, u8)] = &[(0, 0, 0x0F), (1, 1, 0x0F)];
        let mut osg1 = Vec::new();
        let names_off = 8u32 + (entries.len() as u32) * 32;
        osg1.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        osg1.extend_from_slice(&8u32.to_le_bytes());
        for &(sem_idx, reg, mask) in entries {
            osg1.extend_from_slice(&0u32.to_le_bytes());
            osg1.extend_from_slice(&names_off.to_le_bytes());
            osg1.extend_from_slice(&sem_idx.to_le_bytes());
            osg1.extend_from_slice(&64u32.to_le_bytes());
            osg1.extend_from_slice(&3u32.to_le_bytes());
            osg1.extend_from_slice(&reg.to_le_bytes());
            osg1.extend_from_slice(&[mask, mask, 0, 0]);
            osg1.extend_from_slice(&0u32.to_le_bytes());
        }
        osg1.extend_from_slice(b"SV_Target\0");

        let parts: &[(&[u8; 4], &[u8])] = &[(b"OSG1", &osg1), (b"DXIL", &dxil)];
        let header_len = 32 + 4 * parts.len();
        let mut offsets = Vec::with_capacity(parts.len());
        let mut cur = header_len;
        for (_, data) in parts {
            offsets.push(cur as u32);
            cur += 8 + data.len();
        }
        let mut out = Vec::with_capacity(cur);
        out.extend_from_slice(b"DXBC");
        out.extend_from_slice(&[0u8; 16]);
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(cur as u32).to_le_bytes());
        out.extend_from_slice(&(parts.len() as u32).to_le_bytes());
        for off in offsets {
            out.extend_from_slice(&off.to_le_bytes());
        }
        for (fourcc, data) in parts {
            out.extend_from_slice(*fourcc);
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(data);
        }
        out
    }

    #[test]
    fn eviction_direct_reload_and_deleted_entry_retranslation_preserve_originating_profile() {
        let _serial = spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let dir = TempDirGuard::new("reload-profile");
        let store = ProfileCacheStore::new();
        store.set_root(dir.0.clone()).expect("temp dir outside repo");
        let container = crate::pipeline::host::sidecar::test_containers::minimal_ps_dual_target_container();
        let profile = SpirvProfile::new(true, true, false, false, false, false);
        assert_ne!(SpirvProfile::active(), profile);

        for (quad, dual_src) in [(false, false), (true, true)] {
            let shader = test_shader("pixel", "reload_prof_test", container.clone());
            let translated = shader
                .ps_translated_with(quad, dual_src, &store, v2(), profile)
                .expect("initial translation");
            let sb = translated.spirv_bytes.as_ref().expect("cached spirv_bytes");
            let profile = profile.under(shader.interface().expect("on records"));
            assert_eq!(sb.profile, profile);
            let cache_path = sb.cache_path.clone().expect("cache_path present");
            assert!(cache_path.starts_with(ProfileCacheStore::profile_dir(&dir.0, profile)));
            let orig_bytes: Vec<u8> = sb.peek_resident_or_fresh().expect("fresh bytes").to_vec();
            assert_eq!(spv_has_maximal_reconvergence(&orig_bytes), (true, true));

            shader.let_go_code();
            assert!(sb.peek_resident_or_fresh().is_none(), "evicted after let_go");
            let (_, misses_before_direct) = store.counts();
            {
                let _hold = CodeHold::begin();
                let reloaded = translated.code_with(&shader, &store, vesuvite_shader::translate_selected).expect("direct-path reload");
                assert_eq!(&reloaded[..], &orig_bytes[..]);
                assert_eq!(spv_has_maximal_reconvergence(&reloaded), (true, true));
            }
            assert_eq!(store.counts().1, misses_before_direct, "direct-path reload did not retranslate");
            assert!(sb.peek_resident_or_fresh().is_none(), "evicted again after CodeHold drop");

            std::fs::remove_file(&cache_path).expect("delete cached entry on disk");
            let (_, misses_before_retranslate) = store.counts();
            let again_before = code_read_again()[1];
            {
                let _hold = CodeHold::begin();
                let retranslated = translated.code_with(&shader, &store, vesuvite_shader::translate_selected).expect("deleted-entry retranslation");
                assert_eq!(&retranslated[..], &orig_bytes[..]);
                assert_eq!(spv_has_maximal_reconvergence(&retranslated), (true, true));
            }
            assert_eq!(
                store.counts().1,
                misses_before_retranslate + 1,
                "deleted entry forced cache retranslation"
            );
            assert!(code_read_again()[1] > again_before, "a second translation is counted");
            assert!(cache_path.is_file(), "retranslation repopulated originating profile path");
            assert!(
                !ProfileCacheStore::profile_dir(&dir.0, SpirvProfile::default()).exists(),
                "reload must never fall back to default active profile"
            );
        }
    }

    /// Corrupts the first SPIR-V instruction of the v2 record at `cache_path`, which the store then never serves.
    fn corrupt_first_capability(
        store: &ProfileCacheStore,
        container: &[u8],
        (quad, dual_src): (bool, bool),
        profile: SpirvProfile,
        cache_path: &std::path::Path,
    ) {
        use vesuvite_shader::emit_spirv::types::op as spv_op;
        let mut entry = std::fs::read(cache_path).expect("read cached entry");
        assert_eq!(&entry[..4], b"VSV2");
        let first = 8 + u32::from_le_bytes(entry[4..8].try_into().unwrap()) as usize + 12 + 20;
        let word: [u8; 4] = entry[first..first + 4].try_into().unwrap();
        assert_eq!(u32::from_le_bytes(word), (2 << 16) | u32::from(spv_op::CAPABILITY), "first instruction");
        entry[first..first + 4].copy_from_slice(&u32::from(spv_op::CAPABILITY).to_le_bytes());
        std::fs::write(cache_path, &entry).expect("write corrupted entry");
        let expect = store.expect_v2(container, quad, dual_src, profile).expect("v2 expectation");
        assert!(crate::shader_cache::read_spirv_bytes_from_path(cache_path, &expect).is_none(), "a malformed v2 record is never served");
    }

    fn variant_cache_path(shader: &Shader, quad: bool, dual_src: bool) -> PathBuf {
        let t = shader.ps_translated_if_ready(quad, dual_src).expect("variant translated");
        t.spirv_bytes.as_ref().and_then(|sb| sb.cache_path.clone()).expect("variant cache_path")
    }

    #[test]
    fn native_formatless_admission_fails_closed_across_translated_variants_direct_and_reload() {
        let _serial = spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let dir = TempDirGuard::new("formatless-admission");
        let store = ProfileCacheStore::new();
        store.set_root(dir.0.clone()).expect("temp dir outside repo");
        let profile = SpirvProfile::new(true, false, false, false, false, false).under(ShaderInterface::Records { k_high: 0 });

        let cases = [
            ("read_only", formatless_ps_container(true, false), true, false),
            ("write_only", formatless_ps_container(false, true), false, true),
            ("read_write", formatless_ps_container(true, true), true, true),
        ];

        for (label, container, needs_read, needs_write) in cases {
            let probe = translate_raw_with(&store, &container, false, false, v2(), profile)
                .unwrap_or_else(|e| panic!("{label}: raw translation failed: {e}"));
            let probe_bytes = probe
                .spirv_bytes
                .as_ref()
                .and_then(SpirvBytes::peek_resident_or_fresh)
                .expect("raw bytes");
            assert_eq!(
                crate::shader_replace::formatless_requirements(&probe_bytes),
                Ok((needs_read, needs_write)),
                "{label}: emitted SPIR-V formatless capabilities"
            );
            assert!(
                crate::shader_replace::check_formatless_caps(&probe_bytes, Some(caps_with(false, false))).is_err(),
                "{label}: false legacy feature bits refuse this module as a DXC replacement"
            );

            assert!(
                translate_with(&store, &container, false, false, v2(), profile).is_ok(),
                "{label}: direct translate admits valid Vulkan 1.3 native SPIR-V"
            );
            let s_ok = test_shader("pixel", label, container.clone());
            let plain_ok = s_ok.translated_with(&store, v2(), profile).expect("Shader::translated admits native SPIR-V");
            assert!(
                s_ok.ps_translated_with(true, false, &store, v2(), profile).is_some(),
                "{label}: ps_translated(quad) admits native SPIR-V"
            );
            assert!(
                s_ok.ps_translated_with(false, true, &store, v2(), profile).is_some(),
                "{label}: ps_translated(dual_src) admits native SPIR-V"
            );

            let sb = plain_ok.spirv_bytes.as_ref().expect("cached spirv_bytes");
            let orig_bytes: Vec<u8> = sb.peek_resident_or_fresh().expect("fresh bytes").to_vec();
            let cache_path = sb.cache_path.clone().expect("cache_path");
            let quad_path = variant_cache_path(&s_ok, true, false);
            let dual_path = variant_cache_path(&s_ok, false, true);

            s_ok.let_go_code();
            assert!(sb.peek_resident_or_fresh().is_none(), "{label}: evicted before direct-path reload");
            {
                let _hold = CodeHold::begin();
                let reloaded = plain_ok.code_with(&s_ok, &store, vesuvite_shader::translate_selected).expect("direct-path reload admits native SPIR-V");
                assert_eq!(&reloaded[..], &orig_bytes[..]);
            }
            assert!(sb.peek_resident_or_fresh().is_none(), "{label}: evicted before fallback reload");
            std::fs::remove_file(&cache_path).expect("remove cached entry for fallback reload");
            {
                let _hold = CodeHold::begin();
                let reloaded =
                    plain_ok.code_with(&s_ok, &store, vesuvite_shader::translate_selected).expect("fallback retranslation reload admits native SPIR-V");
                assert_eq!(&reloaded[..], &orig_bytes[..]);
            }
            assert!(cache_path.is_file(), "{label}: fallback reload repopulated the entry");

            corrupt_first_capability(&store, &container, (true, false), profile, &quad_path);
            corrupt_first_capability(&store, &container, (false, true), profile, &dual_path);
            let s_var = test_shader("pixel", label, container.clone());
            assert!(s_var.translated_with(&store, v2(), profile).is_some(), "{label}: intact plain entry still admitted");
            for (quad, dual_src, path) in [(true, false, &quad_path), (false, true, &dual_path)] {
                let t = s_var
                    .ps_translated_with(quad, dual_src, &store, v2(), profile)
                    .unwrap_or_else(|| panic!("{label}: a malformed variant record is refused and translated again"));
                let bytes = t.spirv_bytes.as_ref().and_then(SpirvBytes::peek_resident_or_fresh).expect("fresh variant");
                assert_eq!(crate::shader_replace::formatless_requirements(&bytes), Ok((needs_read, needs_write)), "{label}");
                assert_eq!(t.spirv_bytes.as_ref().and_then(|sb| sb.cache_path.as_ref()), Some(path), "{label}: the record is replaced");
            }

            s_ok.let_go_code();
            assert!(sb.peek_resident_or_fresh().is_none(), "{label}: evicted before malformed reload");
            corrupt_first_capability(&store, &container, (false, false), profile, &cache_path);
            {
                let _hold = CodeHold::begin();
                let reloaded = plain_ok
                    .code_with(&s_ok, &store, vesuvite_shader::translate_selected)
                    .expect("a malformed record is refused, the reload translates again");
                assert_eq!(&reloaded[..], &orig_bytes[..], "{label}: never the malformed record");
            }
        }
    }

    #[test]
    fn parity_indirect_translate_preserves_error_only_when_enabled() {
        let store = ProfileCacheStore::new();
        let profile = SpirvProfile::default();
        let bad_container = b"not a valid DXBC shader container".to_vec();

        let hash_off = "f1300000000000a0";
        let s_off = test_shader("pixel", hash_off, bad_container.clone());
        assert!(s_off.translated_with_parity(&store, v2(), profile, false).is_none());
        assert!(super::super::lookup_shader_parity_error("pixel", hash_off, false).is_none());

        let hash_on = "f1300000000000a1";
        let s_on = test_shader("pixel", hash_on, bad_container);
        assert!(s_on.translated_with_parity(&store, v2(), profile, true).is_none());
        let saved = super::super::lookup_shader_parity_error("pixel", hash_on, false)
            .expect("translate error preserved before done.ok()");
        assert!(!saved.is_empty());
    }

    fn vs() -> Vec<u8> {
        crate::pipeline::host::sidecar::test_containers::minimal_vs_container()
    }

    fn ps() -> Vec<u8> {
        crate::pipeline::host::sidecar::test_containers::minimal_ps_dual_target_container()
    }

    fn cs() -> Vec<u8> {
        crate::pipeline::host::sidecar::test_containers::minimal_cs_container()
    }

    fn rooted(dir: &TempDirGuard, host: crate::shader_cache::HostIdentity) -> ProfileCacheStore {
        let store = ProfileCacheStore::with_host(host);
        store.set_root(dir.0.clone()).expect("temp dir outside repo");
        store
    }

    #[test]
    fn refused_config_resolves_no_alias_and_translates_nothing() {
        use crate::shader_cache::{build_hash_hex_for, build_hash_hex_under, config_for, mark_generation_complete_under};
        let _serial = spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let with_null = test_support::caps(1);
        let without_null = vesuvite_gpu_abi::DeviceCapabilities { null_descriptor: false, ..with_null };
        assert_eq!(config_for(Some(&with_null)), ActiveConfig::Ok, "v2 on a device with nullDescriptor");
        assert!(matches!(config_for(None), ActiveConfig::Refused(_)));

        let profile = SpirvProfile::default().under(ShaderInterface::Records { k_high: 0 });
        let request = crate::pipeline::host::sidecar::RequestKey([7; 32]);
        let mode = vesuvite_gpu_abi::identity::CacheModeSet::EMPTY;
        let alias = |build: &str| crate::pipeline::host::sidecar::alias_v2(&request, build, &[0; 32], mode);
        for (value, caps) in [("no nullDescriptor", without_null)] {
            let config = config_for(Some(&caps));
            assert!(matches!(config, ActiveConfig::Refused(_)), "{value}: {config:?}");
            let h = crate::shader_cache::HostIdentity::of(&caps);
            let dir = TempDirGuard::new("k2-refused");
            let store = rooted(&dir, h);
            let refused = Selector { config, entry: TranslateEntry::Custom(test_support::fixture) };
            let before = calls();
            for (stage, container) in [("pixel", ps()), ("vertex", vs()), ("compute", cs())] {
                let s = test_shader(stage, &format!("k2refused{stage}"), container.clone());
                assert!(s.translated_with_parity(&store, refused, profile, false).is_none(), "{value} {stage}");
                assert!(s.compiler().is_none());
                assert!(translate_with(&store, &container, false, false, refused, profile).is_err());
                if stage == "pixel" {
                    assert!(s.ps_translated_with(true, false, &store, refused, profile).is_none());
                    assert!(s.ps_translated_with(false, true, &store, refused, profile).is_none());
                }
            }
            assert_eq!(calls(), before, "{value}: no compiler ran");
            assert!(entries(&dir.0).is_empty(), "{value}: nothing stored");

            let hex = build_hash_hex_under(config, profile, &h);
            for bits in 0u8..64 {
                let Some(v2) = vesuvite_shader::V2Profile::from_bits(bits) else { continue };
                let p = SpirvProfile::new(
                    v2.maximal_reconvergence(),
                    v2.heap_image_dims(),
                    v2.quad_control(),
                    v2.native_half(),
                    v2.ftz32(),
                    v2.preserve32(),
                )
                .under(ShaderInterface::Records { k_high: 0 });
                let other = build_hash_hex_for(p, &h);
                assert_ne!(hex, other, "{value}: refusal namespace vs p{bits:02x}");
                assert_ne!(alias(hex), alias(other), "{value}: no warm alias resolves");
            }

            let warm = rooted(&dir, h);
            warm.spirv_shader_split(&cs(), false, false, profile, native_meta_from_container, test_support::fixture)
                .expect("v2 entry");
            let done = ProfileCacheStore::profile_dir(&dir.0, profile)
                .join(".journal")
                .join(format!("{}.done", &build_hash_hex_for(profile, &h)[..32]));
            mark_generation_complete_under(config, &warm);
            assert!(!done.exists(), "{value}: a refused session never marks a generation");
        }
    }

    #[test]
    fn exact_and_nv_observation_warm_aliases_never_resolve_each_other() {
        use crate::shader_cache::{HostIdentity, build_hash_hex_for};
        use vesuvite_shader::FloatContract;
        let request = crate::pipeline::host::sidecar::RequestKey([7; 32]);
        let mode = vesuvite_gpu_abi::identity::CacheModeSet::EMPTY;
        let exact = host(1);
        let relaxed = HostIdentity { float: FloatContract::NvObservation, ..exact };
        for (a, b) in [(exact, relaxed), (relaxed, exact)] {
            for bits in [0x00, 0x3f] {
                let profile = SpirvProfile::new(bits & 1 != 0, bits & 2 != 0, bits & 4 != 0, bits & 8 != 0, bits & 16 != 0, bits & 32 != 0);
                let (hex_a, hex_b) = (build_hash_hex_for(profile, &a), build_hash_hex_for(profile, &b));
                assert_ne!(hex_a, hex_b);
                let alias = |build: &str| crate::pipeline::host::sidecar::alias_v2(&request, build, &[0; 32], mode);
                assert_ne!(alias(hex_a), alias(hex_b), "p{bits:02x}: no warm alias resolves across contracts");
            }
        }
    }

    #[test]
    fn robust_ssbo_loads_warm_aliases_and_reloads_never_resolve_each_other() {
        use crate::shader_cache::{HostIdentity, build_hash_hex_for};
        let _serial = spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let request = crate::pipeline::host::sidecar::RequestKey([7; 32]);
        let mode = vesuvite_gpu_abi::identity::CacheModeSet::EMPTY;
        let off = HostIdentity::of(&vesuvite_gpu_abi::DeviceCapabilities {
            pipeline_robustness_ssbo2: false,
            ..test_support::caps(1)
        });
        let on = HostIdentity::of(&vesuvite_gpu_abi::DeviceCapabilities {
            pipeline_robustness_ssbo2: true,
            ..test_support::caps(1)
        });
        for (a, b) in [(off, on), (on, off)] {
            for bits in [0x00, 0x3f] {
                let profile = SpirvProfile::new(bits & 1 != 0, bits & 2 != 0, bits & 4 != 0, bits & 8 != 0, bits & 16 != 0, bits & 32 != 0);
                let (hex_a, hex_b) = (build_hash_hex_for(profile, &a), build_hash_hex_for(profile, &b));
                assert_ne!(hex_a, hex_b);
                let alias = |build: &str| crate::pipeline::host::sidecar::alias_v2(&request, build, &[0; 32], mode);
                assert_ne!(alias(hex_a), alias(hex_b), "p{bits:02x}: no warm alias resolves across robust_ssbo_loads");
            }
        }

        let dir = TempDirGuard::new("robust-ssbo-reload");
        let (off_store, on_store) = (rooted(&dir, off), rooted(&dir, on));
        let profile = SpirvProfile::default().under(ShaderInterface::Records { k_high: 0 });
        let container = cs();
        let off_entry = off_store
            .spirv_shader_split(&container, false, false, profile, native_meta_from_container, test_support::fixture)
            .expect("off v2");
        let on_entry = on_store
            .spirv_shader_split(&container, false, false, profile, native_meta_from_container, test_support::fixture)
            .expect("on v2");
        let off_path = off_entry.cache_path.clone().unwrap();
        let on_path = on_entry.cache_path.clone().unwrap();
        assert_ne!(off_path, on_path);

        let before = calls();
        let got_on = reload_spirv_with(&on_store, test_support::refusing, &container, false, false, profile, Some(&off_path))
            .expect("on reload skips mismatched direct path and hits its own cached entry");
        assert_eq!(got_on, on_entry.bytes);
        let got_off = reload_spirv_with(&off_store, test_support::refusing, &container, false, false, profile, Some(&on_path))
            .expect("off reload skips mismatched direct path and hits its own cached entry");
        assert_eq!(got_off, off_entry.bytes);
        assert_eq!(calls(), before);
    }

    #[test]
    fn reload_never_serves_a_bare_entry() {
        let _serial = spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let dir = TempDirGuard::new("k2-reload-bare");
        let store = rooted(&dir, host(1));
        let profile = SpirvProfile::default().under(ShaderInterface::Records { k_high: 0 });
        let container = cs();
        let entry = store
            .spirv_shader_split(&container, false, false, profile, native_meta_from_container, test_support::fixture)
            .expect("translated");
        let path = entry.cache_path.clone().unwrap();
        let record = std::fs::read(&path).unwrap();
        let bare = &record[8 + u32::from_le_bytes(record[4..8].try_into().unwrap()) as usize..];
        assert_eq!(&bare[..4], b"VSP4");
        std::fs::write(&path, bare).unwrap();
        let before = calls();
        let got = reload_spirv_with(&store, test_support::fixture, &container, false, false, profile, Some(&path))
            .expect("translated again");
        assert_eq!(got, entry.bytes);
        assert_eq!(calls(), before + 1, "the bare entry is never served, v2 translates again");
    }

    #[test]
    fn origins_label_replacements_and_compilers() {
        let _serial = spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let code: Arc<[u8]> = Arc::from(vec![1u8; 16]);
        assert_eq!(SpirvBytes::resident(code.clone()).origin(), CodeOrigin::Unattributed);
        assert_eq!(SpirvBytes::replacement(code.clone()).origin(), CodeOrigin::Replacement);
        assert_eq!(SpirvBytes::translated_resident(code.clone()).origin(), CodeOrigin::Translated);
        let cached = SpirvBytes::cached(code.clone(), false, false, SpirvProfile::default(), None);
        assert_eq!(cached.origin(), CodeOrigin::Translated);
        for unattributed in [SpirvBytes::resident(code.clone()), SpirvBytes::replacement(code)] {
            assert!(unattributed.get(false, |_, _, _| unreachable!("resident code is never read again")).is_some());
        }

        let dir = TempDirGuard::new("k2-origins");
        let store = rooted(&dir, host(1));
        let uncached = ProfileCacheStore::with_host(host(1));
        for (label, s) in [("cached", &store), ("uncached", &uncached)] {
            let shader = test_shader("compute", &format!("k2origin{label}"), cs());
            let t = shader.translated_with(s, sel(test_support::relabeled), SpirvProfile::default()).expect("translated");
            assert_eq!(t.spirv_bytes.as_ref().unwrap().origin(), CodeOrigin::Translated, "{label}");
            assert_eq!(shader.compiler(), Some(V2), "{label}");
            assert!(!t.replaced);
        }
    }

    fn quad_refusing(container: &[u8], opts: &vesuvite_shader::emit_spirv::SpirvOptions) -> Result<vesuvite_shader::Selected, vesuvite_shader::SelectError> {
        if opts.quad_mask {
            return test_support::refusing(container, opts);
        }
        test_support::relabeled(container, opts)
    }

    /// v2 refuses an unmasked pixel entry wherever its quad prologue would (`interface::quad_mask_refusal`), so admission translates once.
    #[test]
    fn v2_dual_source_only_does_not_populate_plain_translation() {
        let _serial = spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let store = ProfileCacheStore::with_host(host(1));
        let shader = test_shader("pixel", "dualonly", ps());
        let before = calls();
        let variant = shader.ps_translated_with(false, true, &store, sel(test_support::relabeled), SpirvProfile::default());
        assert!(variant.is_some());
        assert!(shader.translated.get().is_none());
        assert_eq!(calls(), before + 1);
    }

    #[test]
    fn v2_pixel_admission_translates_once_and_its_quad_variant_on_demand() {
        let _serial = spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let dir = TempDirGuard::new("k2-quad-admission");
        let store = rooted(&dir, host(1));
        let profile = SpirvProfile::default();
        let s = sel(test_support::relabeled);

        let admitted = test_shader("pixel", "k2quadv2admitted", ps());
        let before = calls();
        assert!(admitted.translated_with_parity(&store, s, profile, false).is_some());
        assert_eq!(calls(), before + 1, "a pixel program with no quad request translates once");
        assert!(admitted.ps_translated_with(true, false, &store, s, profile).is_some());
        assert_eq!(calls(), before + 2, "its quad variant on its first request");
        assert!(admitted.ps_translated_with(true, false, &store, s, profile).is_some());
        assert_eq!(calls(), before + 2, "and only once");
        assert_eq!(admitted.compiler(), Some(V2));

        let uncached = ProfileCacheStore::with_host(host(1));
        let broken = test_shader("pixel", "k2quadv2broken", ps());
        assert!(
            broken.translated_with_parity(&uncached, sel(quad_refusing), profile, false).is_some(),
            "admission no longer runs the quad variant"
        );
        assert!(
            broken.ps_translated_with(true, false, &uncached, sel(quad_refusing), profile).is_none(),
            "a translator breaking the v2 contract still fails closed on the variant, logged as a compiler bug"
        );

    }

    /// What a let-go stage restores to: its bytecode, after checking it is the code first translated.
    fn restore(
        shader: &Shader,
        t: &Translated,
        store: &ProfileCacheStore,
        stage: vesuvite_gpu_abi::ShaderStage,
    ) -> vesuvite_gpu_abi::ShaderBytecode {
        use vesuvite_gpu_abi::{ShaderBytecode, ShaderTarget, identity::StageId};
        let required = t.spirv.as_ref().and_then(|s| s.required_subgroup_size);
        let bytecode = |bytes| ShaderBytecode::new(ShaderTarget::Spirv, stage, bytes, 1, required);
        let sb = t.spirv_bytes.as_ref().expect("spirv bytes");
        let first = StageId::of(&bytecode(sb.peek_resident_or_fresh().expect("fresh after translation")));
        shader.let_go_code();
        assert!(sb.peek_resident_or_fresh().is_none(), "{}: let go", shader.hash);
        let _hold = CodeHold::begin();
        let restored = bytecode(t.code_with(shader, store, test_support::relabeled).expect("restored"));
        assert_eq!(StageId::of(&restored), first, "{}: restores its exact stage identity", shader.hash);
        restored
    }

    struct Round {
        vs: vesuvite_gpu_abi::ShaderBytecode,
        ps: vesuvite_gpu_abi::ShaderBytecode,
        ps_quad: vesuvite_gpu_abi::ShaderBytecode,
        cs: vesuvite_gpu_abi::ShaderBytecode,
        counts: (u64, u64),
    }

    fn translate_round(dir: &TempDirGuard) -> Round {
        use vesuvite_gpu_abi::ShaderStage;
        let store = rooted(dir, host(1));
        let s = sel(test_support::relabeled);
        let profile = SpirvProfile::default();
        let tag = "V2";
        let vs_shader = test_shader("vertex", &format!("k2switchvs{tag}"), vs());
        let ps_shader = test_shader("pixel", &format!("k2switchps{tag}"), ps());
        let cs_shader = test_shader("compute", &format!("k2switchcs{tag}"), cs());
        let t = vs_shader.translated_with_parity(&store, s, profile, false).expect("vs");
        let vs = restore(&vs_shader, t, &store, ShaderStage::Vertex);
        let t = ps_shader.translated_with_parity(&store, s, profile, false).expect("ps");
        let ps = restore(&ps_shader, t, &store, ShaderStage::Pixel);
        let t = ps_shader.ps_translated_with(true, false, &store, s, profile).expect("ps quad variant");
        let ps_quad = restore(&ps_shader, t, &store, ShaderStage::Pixel);
        let t = cs_shader.translated_with_parity(&store, s, profile, false).expect("cs");
        let cs = restore(&cs_shader, t, &store, ShaderStage::Compute);
        for shader in [&vs_shader, &ps_shader, &cs_shader] {
            assert_eq!(shader.compiler(), Some(V2));
        }
        Round { vs, ps, ps_quad, cs, counts: store.counts() }
    }

    fn graphics(vs: &vesuvite_gpu_abi::ShaderBytecode, ps: Option<&vesuvite_gpu_abi::ShaderBytecode>) -> vesuvite_gpu_abi::GraphicsPipelineDesc {
        vesuvite_gpu_abi::GraphicsPipelineDesc {
            vs: Some(vs.clone()),
            ms: None,
            ps: ps.cloned(),
            gs: None,
            stage0_schema: Default::default(),
            ps_schema: Default::default(),
            blend: Default::default(),
            sample_mask: u32::MAX,
            rasterizer: Default::default(),
            depth_stencil: Default::default(),
            input_layout: Vec::new(),
            strip_cut: Default::default(),
            topology_type: Default::default(),
            rt_formats: Default::default(),
            dsv_format: Default::default(),
            sample_desc: Default::default(),
            quad_mask: None,
            cache_key: 0,
        }
    }

    /// Cold then warm on one root, profile and host: the warm GPL, monolithic and compute aliases resolve to exactly the restored stage identities.
    #[test]
    fn cold_then_warm_restores_exact_gpl_and_monolithic_stage_identities() {
        use crate::pipeline::host::sidecar::{
            AliasKind, RequestKey, alias_v2, compute_identity_digests, encode, from_compute_stage, from_graphics_stages,
            gpl_identity_digests, mono_identity_digests, resolve_warm_alias,
        };
        use vesuvite_gpu_abi::identity::{CacheModeSet, IdentityCaps, StageId};
        use vesuvite_gpu_abi::{ComputePipelineDesc, StageBindingSchema};
        let _serial = spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let label = "k2-cold-warm";
        let dir = TempDirGuard::new(label);
        let h = host(1);
        let profile = SpirvProfile::default();
        let caps = IdentityCaps::of(&vesuvite_gpu_abi::DeviceCapabilities::default());
        let mode = CacheModeSet::EMPTY;
        let schema = StageBindingSchema { interface: Some(ShaderInterface::Records { k_high: 0 }), ..Default::default() };
        let alias = |tag: u8| {
            alias_v2(&RequestKey([tag; 32]), crate::shader_cache::build_hash_hex_for(profile, &h), &[0; 32], mode)
        };
        let mut warm: HashMap<[u8; 32], (Vec<[u8; 32]>, Vec<u8>)> = HashMap::new();
        let mut first: Option<[StageId; 4]> = None;
        for round in 0..2 {
            let r = translate_round(&dir);
            let stages = [StageId::of(&r.vs), StageId::of(&r.ps), StageId::of(&r.ps_quad), StageId::of(&r.cs)];
            let full = graphics(&r.vs, Some(&r.ps));
            let gpl = gpl_identity_digests(&full, &caps, mode);
            let mono = mono_identity_digests(&full, &caps, mode);
            let comp = compute_identity_digests(&ComputePipelineDesc { cs: r.cs.clone(), schema: schema.clone(), cache_key: 0 }, mode);
            assert_ne!(gpl_identity_digests(&graphics(&r.vs, None), &caps, mode), gpl, "{label}: a missing stage fails the key");
            assert_ne!(mono_identity_digests(&graphics(&r.vs, None), &caps, mode), mono);
            let kinds = [
                (AliasKind::Gpl, 1u8, gpl, vec![[1; 32], [2; 32]]),
                (AliasKind::Monolithic, 2, mono, vec![[3; 32]]),
                (AliasKind::Compute, 3, comp, vec![[4; 32]]),
            ];
            let lookup_keys = |a: &[u8; 32]| warm.get(a).map(|(k, _)| k.clone());
            let lookup_sidecar = |a: &[u8; 32]| warm.get(a).map(|(_, s)| s.clone());
            match &first {
                None => {
                    assert!(r.counts.1 > 0, "{label} round {round}: starts cold");
                    let mut records = Vec::new();
                    for (kind, tag, ids, keys) in kinds {
                        let a = alias(tag);
                        assert!(resolve_warm_alias(&a, kind, lookup_keys, lookup_sidecar).is_none(), "{label}: nothing warm yet");
                        let sidecar = match kind {
                            AliasKind::Compute => from_compute_stage(&schema, None, ids),
                            _ => from_graphics_stages(kind, false, &schema, Some(&schema), 0, 1, u32::MAX, false, false, ids),
                        };
                        records.push((a, (keys, encode(&sidecar))));
                    }
                    warm.extend(records);
                    first = Some(stages);
                }
                Some(stages0) => {
                    assert_eq!(r.counts.1, 0, "{label} round {round}: restores warm, nothing translated");
                    assert_eq!(&stages, stages0, "{label}: restores its exact stage identities");
                    for (kind, tag, ids, _) in kinds {
                        let resolved = resolve_warm_alias(&alias(tag), kind, lookup_keys, lookup_sidecar)
                            .unwrap_or_else(|| panic!("{label}: {kind:?} warm alias resolves"));
                        assert_eq!(resolved.sidecar.ids, ids, "{label}: {kind:?} identities restored exactly");
                    }
                }
            }
        }
    }
}
