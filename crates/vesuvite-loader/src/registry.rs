use std::cell::RefCell;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::ThreadId;

use anyhow::{Context, Result, bail};
use vesuvite_pe::ImportSymbol;

use crate::{
    BindReport, ImportResolver, LoadedImage, Provenance, Resolution, SealedStubs,
    UnimplementedPolicy,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModuleState {
    Mapping,
    Binding,
    Attaching,
    RollingBack,
    Ready,
}

#[derive(Default)]
struct LoaderLock {
    owner: Mutex<(Option<ThreadId>, usize)>,
    free: Condvar,
}

impl LoaderLock {
    fn hold<T>(&self, f: impl FnOnce() -> T) -> T {
        let me = std::thread::current().id();
        let lock = || self.owner.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut owner = lock();
            while owner.0.is_some_and(|o| o != me) {
                owner = self.free.wait(owner).unwrap_or_else(|e| e.into_inner());
            }
            *owner = (Some(me), owner.1 + 1);
        }
        struct ReleaseGuard<'a>(&'a LoaderLock);
        impl Drop for ReleaseGuard<'_> {
            fn drop(&mut self) {
                let mut owner = self.0.owner.lock().unwrap_or_else(|e| e.into_inner());
                owner.1 -= 1;
                if owner.1 == 0 {
                    owner.0 = None;
                    self.0.free.notify_one();
                }
            }
        }
        let _guard = ReleaseGuard(self);
        f()
    }
}

struct ModuleRecord {
    name: String,
    base: usize,
    path: PathBuf,
    image: Option<LoadedImage>,
    state: ModuleState,
    owner_txn: Option<u64>,
    root_txn: Option<u64>,
    owner_thread: Option<ThreadId>,
}

impl ModuleRecord {
    fn visible_to(&self, thread: ThreadId) -> bool {
        match self.state {
            ModuleState::Ready => true,
            ModuleState::Attaching => self.owner_thread == Some(thread),
            ModuleState::Mapping | ModuleState::Binding | ModuleState::RollingBack => false,
        }
    }

    fn matches_file(&self, file: &str) -> bool {
        self.path
            .file_name()
            .is_some_and(|n| n.eq_ignore_ascii_case(file))
            || (!self.name.is_empty() && self.name.eq_ignore_ascii_case(file))
    }
}

struct StagedModule {
    name: String,
    base: usize,
    image: LoadedImage,
}

struct AttachedModule {
    base: usize,
    image: LoadedImage,
}

struct TxnState {
    id: u64,
    owner_thread: Option<ThreadId>,
    own_target_base: Option<usize>,
    staged: Vec<StagedModule>,
    attached: Vec<AttachedModule>,
    stubs: Vec<SealedStubs>,
    attach_error: Option<String>,
}

struct RegistryInner {
    next_txn_id: u64,
    modules: Vec<ModuleRecord>,
    txns: Vec<TxnState>,
}

impl Default for RegistryInner {
    fn default() -> Self {
        Self {
            next_txn_id: 1,
            modules: Vec::new(),
            txns: Vec::new(),
        }
    }
}

struct ActiveTxnFrame {
    registry_addr: usize,
    txn_id: u64,
    outermost_id: u64,
    in_attaching: bool,
    rolling_back: bool,
}

thread_local! {
    static ACTIVE_TXNS: RefCell<Vec<ActiveTxnFrame>> = const { RefCell::new(Vec::new()) };
}

pub struct ModuleRegistry {
    loader_lock: LoaderLock,
    inner: Mutex<RegistryInner>,
}

static GLOBAL_REGISTRY: OnceLock<Arc<ModuleRegistry>> = OnceLock::new();

pub fn global_registry() -> &'static Arc<ModuleRegistry> {
    GLOBAL_REGISTRY.get_or_init(ModuleRegistry::new)
}

impl ModuleRegistry {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            loader_lock: LoaderLock::default(),
            inner: Mutex::new(RegistryInner::default()),
        })
    }

    fn addr(&self) -> usize {
        self as *const Self as usize
    }

    pub fn hold_loader_lock<T>(&self, f: impl FnOnce() -> T) -> T {
        self.loader_lock.hold(f)
    }

    pub fn begin_load(self: &Arc<Self>) -> Result<LoadTxn> {
        let reg_addr = self.addr();
        let (rolling_back, active_parent) = ACTIVE_TXNS.with(|stack| {
            let frames = stack.borrow();
            let rolling_back = frames
                .iter()
                .any(|f| f.registry_addr == reg_addr && f.rolling_back);
            if rolling_back {
                return (true, None);
            }
            let has_attaching = frames
                .iter()
                .any(|f| f.registry_addr == reg_addr && f.in_attaching);
            if !has_attaching {
                return (false, None);
            }
            let parent = frames
                .iter()
                .rev()
                .find(|f| f.registry_addr == reg_addr)
                .map(|f| (f.txn_id, f.outermost_id));
            (false, parent)
        });
        if rolling_back {
            bail!("cannot start module load while rolling back a transaction on this thread");
        }
        Ok(match active_parent {
            Some((parent_id, outermost_id)) => LoadTxn::nested(self, parent_id, outermost_id),
            None => LoadTxn::new_root(self, true),
        })
    }

    pub fn begin_startup_load(self: &Arc<Self>) -> LoadTxn {
        LoadTxn::new_root(self, false)
    }

    pub fn snapshot(&self) -> Vec<(String, LoadedImage)> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner
            .modules
            .iter()
            .filter(|m| m.state == ModuleState::Ready)
            .filter_map(|m| m.image.as_ref().map(|img| (m.name.clone(), img.clone())))
            .collect()
    }

    pub fn image_named(&self, file: &str) -> Option<usize> {
        let me = std::thread::current().id();
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner
            .modules
            .iter()
            .find(|m| m.visible_to(me) && m.matches_file(file))
            .map(|m| m.base)
    }

    pub fn image_path(&self, base: usize) -> Option<PathBuf> {
        let me = std::thread::current().id();
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner
            .modules
            .iter()
            .find(|m| m.base == base && m.visible_to(me))
            .map(|m| m.path.clone())
    }

    pub fn module_state(&self, base: usize) -> Option<ModuleState> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner
            .modules
            .iter()
            .find(|m| m.base == base)
            .map(|m| m.state)
    }

    pub fn is_visible_to_current_thread(&self, base: usize) -> bool {
        let me = std::thread::current().id();
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner
            .modules
            .iter()
            .find(|m| m.base == base)
            .is_some_and(|m| m.visible_to(me))
    }

    pub fn is_hidden_from_current_thread(&self, base: usize) -> bool {
        let me = std::thread::current().id();
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner
            .modules
            .iter()
            .find(|m| m.base == base)
            .is_some_and(|m| !m.visible_to(me))
    }

    pub fn has_staged_in_active_txn(&self, file: &str) -> bool {
        let reg_addr = self.addr();
        let outermost_id = ACTIVE_TXNS.with(|stack| {
            let frames = stack.borrow();
            if frames
                .iter()
                .any(|f| f.registry_addr == reg_addr && f.rolling_back)
            {
                return None;
            }
            frames
                .iter()
                .rev()
                .find(|f| f.registry_addr == reg_addr && f.in_attaching)
                .map(|f| f.outermost_id)
        });
        let Some(outermost_id) = outermost_id else {
            return false;
        };
        let me = std::thread::current().id();
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.modules.iter().any(|m| {
            m.root_txn == Some(outermost_id)
                && m.state == ModuleState::Binding
                && m.owner_thread == Some(me)
                && m.matches_file(file)
        })
    }

    pub unsafe fn attach_staged_in_active_txn(
        self: &Arc<Self>,
        file: &str,
    ) -> Result<Option<usize>> {
        let reg_addr = self.addr();
        let (rolling_back, outermost_id) = ACTIVE_TXNS.with(|stack| {
            let frames = stack.borrow();
            if frames
                .iter()
                .any(|f| f.registry_addr == reg_addr && f.rolling_back)
            {
                return (true, None);
            }
            let root = frames
                .iter()
                .rev()
                .find(|f| f.registry_addr == reg_addr && f.in_attaching)
                .map(|f| f.outermost_id);
            (false, root)
        });
        if rolling_back {
            bail!("cannot load {file} while rolling back a transaction on this thread");
        }
        let Some(outermost_id) = outermost_id else {
            return Ok(None);
        };
        if !self.has_staged_in_active_txn(file) {
            return Ok(None);
        }
        let mut promote_txn = self.begin_load()?;
        promote_txn.enter_attaching_for_current_thread();
        let promote_id = promote_txn.id;
        let mut visiting = HashSet::new();
        match unsafe { self.attach_staged_in_root(promote_id, outermost_id, file, &mut visiting) } {
            Ok(res) => {
                promote_txn.commit();
                Ok(res)
            }
            Err((err, owner_txn)) => {
                let err_msg = format!("{err:#}");
                promote_txn.rollback();
                let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(txn) = inner.txns.iter_mut().find(|t| t.id == owner_txn)
                    && txn.attach_error.is_none()
                {
                    txn.attach_error = Some(err_msg);
                }
                Err(err)
            }
        }
    }

    unsafe fn attach_staged_in_root(
        &self,
        current_txn_id: u64,
        outermost_id: u64,
        file: &str,
        visiting: &mut HashSet<usize>,
    ) -> std::result::Result<Option<usize>, (anyhow::Error, u64)> {
        let me = std::thread::current().id();
        let found = {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner
                .modules
                .iter()
                .find(|m| {
                    m.root_txn == Some(outermost_id)
                        && m.state == ModuleState::Binding
                        && m.owner_thread == Some(me)
                        && m.matches_file(file)
                })
                .and_then(|m| {
                    Some((
                        m.owner_txn?,
                        m.base,
                        m.name.clone(),
                        m.image.as_ref()?.clone(),
                    ))
                })
        };
        let Some((owner_txn, base, name, image)) = found else {
            return Ok(None);
        };
        if !visiting.insert(base) {
            return Ok(Some(base));
        }
        let deps: Vec<String> = image
            .info()
            .imports
            .iter()
            .map(|imp| imp.dll.clone())
            .collect();
        for dep in deps {
            unsafe { self.attach_staged_in_root(current_txn_id, outermost_id, &dep, visiting)? };
        }
        let should_attach = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let Some(m) = inner
                .modules
                .iter_mut()
                .find(|m| m.base == base && m.root_txn == Some(outermost_id))
            else {
                return Err((
                    anyhow::anyhow!("staged module {name} was removed before attach"),
                    owner_txn,
                ));
            };
            match m.state {
                ModuleState::Binding => {
                    m.state = ModuleState::Attaching;
                    m.owner_thread = Some(me);
                    if let Some(txn) = inner.txns.iter_mut().find(|t| t.id == current_txn_id)
                        && !txn.attached.iter().any(|a| a.base == base)
                    {
                        txn.attached.push(AttachedModule {
                            base,
                            image: image.clone(),
                        });
                    }
                    true
                }
                ModuleState::Attaching | ModuleState::Ready => false,
                ModuleState::Mapping | ModuleState::RollingBack => {
                    return Err((
                        anyhow::anyhow!(
                            "staged module {name} cannot be attached in state {:?}",
                            m.state
                        ),
                        owner_txn,
                    ));
                }
            }
        };
        if should_attach {
            unsafe { image.attach_process_only() }
                .with_context(|| format!("attaching {name}"))
                .map_err(|err| (err, owner_txn))?;
        }
        Ok(Some(base))
    }

    pub fn register_ready_path(&self, base: usize, path: &Path) {
        let path = std::path::absolute(path).unwrap_or_else(|_| path.to_owned());
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = inner.modules.iter_mut().find(|m| m.base == base) {
            existing.name = name;
            existing.path = path;
            existing.state = ModuleState::Ready;
            existing.owner_txn = None;
            existing.root_txn = None;
            existing.owner_thread = None;
            return;
        }
        inner.modules.push(ModuleRecord {
            name,
            base,
            path,
            image: None,
            state: ModuleState::Ready,
            owner_txn: None,
            root_txn: None,
            owner_thread: None,
        });
    }

    pub fn forget_image(&self, base: usize) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.modules.retain(|m| m.base != base);
    }
}

pub struct TxnResolver<'a> {
    txn_images: Vec<(String, LoadedImage)>,
    batch_bases: Vec<usize>,
    committed: Vec<(String, LoadedImage)>,
    inner: &'a dyn ImportResolver,
}

impl ImportResolver for TxnResolver<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        if let Some(address) = self
            .txn_images
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(dll))
            .and_then(|(_, image)| image.export_symbol_in_batch(symbol, &self.batch_bases))
        {
            return Resolution::Found {
                address,
                provenance: Provenance::Title,
            };
        }
        if let Some(address) = self
            .committed
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(dll))
            .and_then(|(_, image)| image.export_symbol_in_batch(symbol, &self.batch_bases))
        {
            return Resolution::Found {
                address,
                provenance: Provenance::Title,
            };
        }
        self.inner.resolve(dll, symbol)
    }
}

pub struct LoadTxn {
    registry: Arc<ModuleRegistry>,
    id: u64,
    parent_id: Option<u64>,
    outermost_id: u64,
    finished: bool,
    tls_pushed: bool,
}

impl LoadTxn {
    fn new_root(registry: &Arc<ModuleRegistry>, push_tls: bool) -> Self {
        let me = push_tls.then(|| std::thread::current().id());
        let id = {
            let mut inner = registry.inner.lock().unwrap_or_else(|e| e.into_inner());
            let id = inner.next_txn_id;
            inner.next_txn_id += 1;
            inner.txns.push(TxnState {
                id,
                owner_thread: me,
                own_target_base: None,
                staged: Vec::new(),
                attached: Vec::new(),
                stubs: Vec::new(),
                attach_error: None,
            });
            id
        };
        if push_tls {
            push_active_frame(registry.addr(), id, id, false, false);
        }
        Self {
            registry: Arc::clone(registry),
            id,
            parent_id: None,
            outermost_id: id,
            finished: false,
            tls_pushed: push_tls,
        }
    }

    pub fn nested(registry: &Arc<ModuleRegistry>, parent_id: u64, outermost_id: u64) -> Self {
        let me = std::thread::current().id();
        let id = {
            let mut inner = registry.inner.lock().unwrap_or_else(|e| e.into_inner());
            let id = inner.next_txn_id;
            inner.next_txn_id += 1;
            inner.txns.push(TxnState {
                id,
                owner_thread: Some(me),
                own_target_base: None,
                staged: Vec::new(),
                attached: Vec::new(),
                stubs: Vec::new(),
                attach_error: None,
            });
            id
        };
        push_active_frame(registry.addr(), id, outermost_id, false, false);
        Self {
            registry: Arc::clone(registry),
            id,
            parent_id: Some(parent_id),
            outermost_id,
            finished: false,
            tls_pushed: true,
        }
    }

    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn outermost_id(&self) -> u64 {
        self.outermost_id
    }

    pub fn is_nested(&self) -> bool {
        self.parent_id.is_some()
    }

    pub fn stage_mapped(&mut self, name: String, path: PathBuf, image: LoadedImage) {
        let base = image.base();
        #[cfg(target_os = "linux")]
        crate::linux::mmap::set_image_registry(base, Arc::downgrade(&self.registry));
        let lower = name.to_ascii_lowercase();
        let path = std::path::absolute(&path).unwrap_or(path);
        let mut inner = self
            .registry
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let owner_thread = inner
            .txns
            .iter()
            .find(|t| t.id == self.id)
            .and_then(|t| t.owner_thread);
        inner.modules.retain(|m| m.base != base);
        inner.modules.push(ModuleRecord {
            name: lower.clone(),
            base,
            path,
            image: Some(image.clone()),
            state: ModuleState::Mapping,
            owner_txn: Some(self.id),
            root_txn: Some(self.outermost_id),
            owner_thread,
        });
        if let Some(txn) = inner.txns.iter_mut().find(|t| t.id == self.id) {
            txn.own_target_base = Some(base);
            txn.staged.push(StagedModule {
                name: lower,
                base,
                image,
            });
        }
    }

    pub fn begin_binding(&mut self) {
        let mut inner = self
            .registry
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for m in &mut inner.modules {
            if m.owner_txn == Some(self.id) && m.state == ModuleState::Mapping {
                m.state = ModuleState::Binding;
            }
        }
    }

    pub fn images(&self) -> Vec<(String, LoadedImage)> {
        let me = std::thread::current().id();
        let inner = self
            .registry
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        if let Some(txn) = inner.txns.iter().find(|t| t.id == self.id) {
            for staged in &txn.staged {
                out.push((staged.name.clone(), staged.image.clone()));
            }
        }
        for m in &inner.modules {
            if m.owner_txn == Some(self.id) {
                continue;
            }
            if m.root_txn == Some(self.outermost_id)
                && matches!(m.state, ModuleState::Binding | ModuleState::Attaching)
                && m.owner_thread == Some(me)
                && let Some(ref img) = m.image
            {
                out.push((m.name.clone(), img.clone()));
            }
        }
        out
    }

    pub fn resolver<'a>(&self, inner: &'a dyn ImportResolver) -> TxnResolver<'a> {
        let txn_images = self.images();
        let batch_bases = txn_images.iter().map(|(_, img)| img.base()).collect();
        TxnResolver {
            txn_images,
            batch_bases,
            committed: self.registry.snapshot(),
            inner,
        }
    }

    pub fn bind_image(
        &mut self,
        image: &LoadedImage,
        resolver: &dyn ImportResolver,
        policy: UnimplementedPolicy,
    ) -> Result<BindReport> {
        let (report, stubs) = image.bind_imports_owned(resolver, policy)?;
        if let Some(stubs) = stubs {
            self.adopt_stubs(stubs);
        }
        Ok(report)
    }

    pub fn bind_all(
        &mut self,
        resolver: &dyn ImportResolver,
        policy: UnimplementedPolicy,
        on_bound: &mut dyn FnMut(&str, BindReport),
    ) -> Result<()> {
        let batch: Vec<(String, LoadedImage)> = {
            let inner = self
                .registry
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            inner
                .txns
                .iter()
                .find(|t| t.id == self.id)
                .map(|t| {
                    t.staged
                        .iter()
                        .map(|s| (s.name.clone(), s.image.clone()))
                        .collect()
                })
                .unwrap_or_default()
        };
        for (name, image) in &batch {
            let report = self.bind_image(image, resolver, policy)?;
            on_bound(name, report);
        }
        Ok(())
    }

    pub fn adopt_stubs(&mut self, stubs: SealedStubs) {
        let mut inner = self
            .registry
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(txn) = inner.txns.iter_mut().find(|t| t.id == self.id) {
            txn.stubs.push(stubs);
        }
    }

    pub fn stub_bases(&self) -> Vec<usize> {
        let inner = self
            .registry
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        inner
            .txns
            .iter()
            .find(|t| t.id == self.id)
            .map(|t| t.stubs.iter().map(SealedStubs::base).collect())
            .unwrap_or_default()
    }

    pub fn target_base(&self) -> Option<usize> {
        let inner = self
            .registry
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        inner
            .txns
            .iter()
            .find(|t| t.id == self.id)
            .and_then(|t| t.own_target_base)
    }

    pub fn enter_attaching_for_current_thread(&mut self) {
        let me = std::thread::current().id();
        if !self.tls_pushed {
            push_active_frame(self.registry.addr(), self.id, self.outermost_id, true, false);
            self.tls_pushed = true;
        } else {
            set_active_frame_attaching(self.registry.addr(), self.id, true);
        }
        let mut inner = self
            .registry
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(txn) = inner.txns.iter_mut().find(|t| t.id == self.id) {
            txn.owner_thread = Some(me);
        }
        for m in &mut inner.modules {
            if m.owner_txn == Some(self.id) {
                m.owner_thread = Some(me);
            }
        }
    }

    /// Runs `DllMain(DLL_PROCESS_ATTACH)` for each staged module in dependency order.
    pub unsafe fn attach_all(&mut self) -> Result<()> {
        self.enter_attaching_for_current_thread();
        let me = std::thread::current().id();
        let to_attach: Vec<(String, usize, LoadedImage)> = {
            let inner = self
                .registry
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            inner
                .txns
                .iter()
                .find(|t| t.id == self.id)
                .map(|t| {
                    t.staged
                        .iter()
                        .filter(|s| {
                            inner.modules.iter().any(|m| {
                                m.base == s.base
                                    && m.owner_txn == Some(self.id)
                                    && m.state == ModuleState::Binding
                            })
                        })
                        .map(|s| (s.name.clone(), s.base, s.image.clone()))
                        .collect()
                })
                .unwrap_or_default()
        };
        for (name, base, image) in to_attach {
            if self.parent_id.is_some() {
                for imp in &image.info().imports {
                    unsafe { self.registry.attach_staged_in_active_txn(&imp.dll)? };
                }
            }
            let already_attached = {
                let mut inner = self
                    .registry
                    .inner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let is_binding = inner.modules.iter().any(|m| {
                    m.base == base
                        && m.owner_txn == Some(self.id)
                        && m.state == ModuleState::Binding
                });
                let already = !is_binding
                    || inner
                        .txns
                        .iter()
                        .find(|t| t.id == self.id)
                        .is_some_and(|t| t.attached.iter().any(|a| a.base == base));
                if !already {
                    for m in &mut inner.modules {
                        if m.base == base && m.owner_txn == Some(self.id) {
                            m.state = ModuleState::Attaching;
                            m.owner_thread = Some(me);
                        }
                    }
                    if let Some(txn) = inner.txns.iter_mut().find(|t| t.id == self.id) {
                        txn.attached.push(AttachedModule {
                            base,
                            image: image.clone(),
                        });
                    }
                }
                already
            };
            if already_attached {
                continue;
            }
            unsafe { image.attach_process_only() }.with_context(|| format!("attaching {name}"))?;
            let deferred_err = {
                let inner = self
                    .registry
                    .inner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                inner
                    .txns
                    .iter()
                    .find(|t| t.id == self.id)
                    .and_then(|t| t.attach_error.clone())
            };
            if let Some(err) = deferred_err {
                bail!("{err}");
            }
        }
        Ok(())
    }

    /// Attaches all staged startup modules under the loader lock and commits or rolls back.
    pub unsafe fn attach_and_commit(mut self) -> Result<()> {
        let reg = Arc::clone(&self.registry);
        reg.hold_loader_lock(|| {
            unsafe { self.attach_all()? };
            self.commit();
            Ok(())
        })
    }

    pub fn commit(mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        if self.tls_pushed {
            pop_active_frame(self.registry.addr(), self.id);
            self.tls_pushed = false;
        }
        let me = std::thread::current().id();
        let (stubs_to_commit, attached_images) = {
            let mut inner = self
                .registry
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let Some(pos) = inner.txns.iter().position(|t| t.id == self.id) else {
                return;
            };
            let mut txn = inner.txns.remove(pos);
            if let Some(pid) = self.parent_id {
                for m in &mut inner.modules {
                    if m.owner_txn == Some(self.id) {
                        m.owner_txn = Some(pid);
                        m.root_txn = Some(self.outermost_id);
                        m.owner_thread = Some(me);
                        m.state = ModuleState::Attaching;
                    }
                }
                if let Some(parent) = inner.txns.iter_mut().find(|t| t.id == pid) {
                    parent.staged.append(&mut txn.staged);
                    parent.attached.append(&mut txn.attached);
                    parent.stubs.append(&mut txn.stubs);
                    if parent.attach_error.is_none() {
                        parent.attach_error = txn.attach_error;
                    }
                }
                (Vec::new(), Vec::new())
            } else {
                for m in &mut inner.modules {
                    if m.owner_txn == Some(self.id) {
                        m.state = ModuleState::Ready;
                        m.owner_txn = None;
                        m.root_txn = None;
                        m.owner_thread = None;
                    }
                }
                let attached_images: Vec<LoadedImage> =
                    txn.attached.into_iter().map(|a| a.image).collect();
                (txn.stubs, attached_images)
            }
        };
        for stubs in stubs_to_commit {
            stubs.commit();
        }
        for image in attached_images {
            image.publish_thread_notifications();
        }
    }

    pub fn rollback(mut self) {
        self.rollback_inner();
    }

    fn rollback_inner(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        if self.tls_pushed {
            set_active_frame_rolling_back(self.registry.addr(), self.id);
            self.tls_pushed = false;
        } else {
            push_active_frame(self.registry.addr(), self.id, self.outermost_id, false, true);
        }
        let removed = {
            let mut inner = self
                .registry
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let removed = inner
                .txns
                .iter()
                .position(|t| t.id == self.id)
                .map(|pos| inner.txns.remove(pos));
            if let Some(txn) = removed {
                let promoted_bases: Vec<usize> = txn
                    .attached
                    .iter()
                    .map(|a| a.base)
                    .filter(|&b| !txn.staged.iter().any(|s| s.base == b))
                    .collect();
                for m in &mut inner.modules {
                    if m.owner_txn == Some(self.id) || promoted_bases.contains(&m.base) {
                        m.state = ModuleState::RollingBack;
                    }
                }
                Some((txn, promoted_bases))
            } else {
                for m in &mut inner.modules {
                    if m.owner_txn == Some(self.id) {
                        m.state = ModuleState::RollingBack;
                    }
                }
                None
            }
        };
        let Some((txn, promoted_bases)) = removed else {
            pop_active_frame(self.registry.addr(), self.id);
            return;
        };
        struct TeardownGuard {
            registry: Arc<ModuleRegistry>,
            txn_id: u64,
            pop_tls: bool,
            promoted_bases: Vec<usize>,
            staged: Vec<StagedModule>,
            stubs: Vec<SealedStubs>,
        }
        impl Drop for TeardownGuard {
            fn drop(&mut self) {
                {
                    let mut inner = self
                        .registry
                        .inner
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    inner.modules.retain(|m| m.owner_txn != Some(self.txn_id));
                    for m in &mut inner.modules {
                        if self.promoted_bases.contains(&m.base)
                            && m.state == ModuleState::RollingBack
                        {
                            m.state = ModuleState::Binding;
                        }
                    }
                }
                for module in self.staged.drain(..).rev() {
                    unsafe { module.image.unload() };
                }
                self.stubs.clear();
                if self.pop_tls {
                    pop_active_frame(self.registry.addr(), self.txn_id);
                }
            }
        }
        let guard = TeardownGuard {
            registry: Arc::clone(&self.registry),
            txn_id: self.id,
            pop_tls: true,
            promoted_bases,
            staged: txn.staged,
            stubs: txn.stubs,
        };
        for attached in txn.attached.into_iter().rev() {
            unsafe { attached.image.detach_process_only() };
        }
        drop(guard);
    }
}

impl Drop for LoadTxn {
    fn drop(&mut self) {
        self.rollback_inner();
    }
}

fn push_active_frame(
    registry_addr: usize,
    txn_id: u64,
    outermost_id: u64,
    in_attaching: bool,
    rolling_back: bool,
) {
    ACTIVE_TXNS.with(|stack| {
        stack.borrow_mut().push(ActiveTxnFrame {
            registry_addr,
            txn_id,
            outermost_id,
            in_attaching,
            rolling_back,
        });
    });
}

fn set_active_frame_attaching(registry_addr: usize, txn_id: u64, in_attaching: bool) {
    ACTIVE_TXNS.with(|stack| {
        if let Some(frame) = stack
            .borrow_mut()
            .iter_mut()
            .rev()
            .find(|f| f.registry_addr == registry_addr && f.txn_id == txn_id)
        {
            frame.in_attaching = in_attaching;
        }
    });
}

fn set_active_frame_rolling_back(registry_addr: usize, txn_id: u64) {
    ACTIVE_TXNS.with(|stack| {
        if let Some(frame) = stack
            .borrow_mut()
            .iter_mut()
            .rev()
            .find(|f| f.registry_addr == registry_addr && f.txn_id == txn_id)
        {
            frame.in_attaching = false;
            frame.rolling_back = true;
        }
    });
}

fn pop_active_frame(registry_addr: usize, txn_id: u64) {
    ACTIVE_TXNS.with(|stack| {
        let mut frames = stack.borrow_mut();
        if let Some(pos) = frames
            .iter()
            .rposition(|f| f.registry_addr == registry_addr && f.txn_id == txn_id)
        {
            frames.remove(pos);
        }
    });
}

#[cfg(all(test, windows))]
mod windows_tests {
    use std::sync::atomic::AtomicU64;

    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_FREE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };

    use super::*;
    use crate::thunks::{ImportSite, ThunkBlock};

    fn region_state(addr: usize) -> u32 {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let got = unsafe {
            VirtualQuery(
                addr as *const std::ffi::c_void,
                &mut info,
                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        assert_ne!(got, 0, "VirtualQuery failed");
        info.State
    }

    fn dummy_site(name: &str) -> ImportSite {
        ImportSite {
            dll: "missing.dll".to_owned(),
            symbol: name.to_owned(),
            policy: UnimplementedPolicy::ReturnZero,
            calls: AtomicU64::new(0),
        }
    }

    #[test]
    fn windows_rollback_frees_unsealed_and_nested_sealed_stubs() {
        let mut unsealed = ThunkBlock::new(1).expect("ThunkBlock::new");
        let unsealed_addr = unsealed.emit(dummy_site("unsealed_sym")).expect("emit");
        assert_eq!(region_state(unsealed_addr), MEM_COMMIT);
        drop(unsealed);
        assert_eq!(region_state(unsealed_addr), MEM_FREE);

        let registry = ModuleRegistry::new();
        let (outer_base, child_base) = {
            let mut outer = registry.begin_load().expect("outer begin_load");
            let mut b1 = ThunkBlock::new(1).expect("outer block");
            let _ = b1.emit(dummy_site("outer_sym")).expect("outer emit");
            let s1 = b1.seal().expect("outer seal");
            let outer_base = s1.base();
            assert_eq!(region_state(outer_base), MEM_COMMIT);
            outer.adopt_stubs(s1);
            outer.enter_attaching_for_current_thread();

            let mut child = registry.begin_load().expect("child begin_load");
            assert!(child.is_nested());
            assert_eq!(child.outermost_id(), outer.id());
            let mut b2 = ThunkBlock::new(1).expect("child block");
            let _ = b2.emit(dummy_site("child_sym")).expect("child emit");
            let s2 = b2.seal().expect("child seal");
            let child_base = s2.base();
            assert_eq!(region_state(child_base), MEM_COMMIT);
            child.adopt_stubs(s2);
            child.commit();

            assert_eq!(region_state(child_base), MEM_COMMIT);
            assert_eq!(outer.stub_bases(), vec![outer_base, child_base]);
            (outer_base, child_base)
        };

        assert_eq!(region_state(outer_base), MEM_FREE);
        assert_eq!(region_state(child_base), MEM_FREE);
        assert!(registry.snapshot().is_empty());
    }
}
