//! Shaders the compiler refuses under the records interface: each kept with its reason, so that no start translates one again.

use std::collections::{BTreeSet, HashMap};

use vesuvite_shader::SelectFailure;

use super::*;

const VERSION: u32 = 1;
const MAGIC: &[u8; 4] = b"VSR1";

/// Why nothing was translated. `refused`: the compiler's named reason, where it is one; anything else is a fault of ours.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct NotMade {
    pub(super) why: String,
    pub(super) refused: Option<&'static str>,
}

impl From<String> for NotMade {
    fn from(why: String) -> Self {
        Self { why, refused: None }
    }
}

/// One variant of one shader.
#[derive(Clone, Copy)]
pub(super) struct Request<'a> {
    pub(super) container: &'a [u8],
    pub(super) quad_masked: bool,
    pub(super) dual_src: bool,
    pub(super) profile: SpirvProfile,
}

impl Request<'_> {
    const fn refusal_id(&self) -> &'static str {
        match (self.quad_masked, self.dual_src) {
            (false, false) => "shader.refused",
            (true, false) => "shader-quad-mask.refused",
            (false, true) => "shader-dual-src.refused",
            (true, true) => "shader-quad-mask-dual-src.refused",
        }
    }
}

/// What the shader cache knows of a shader under the records interface, asked without a translation.
#[derive(Debug, PartialEq)]
pub(crate) enum Kept {
    Entry { stage: HwStage, plan: Option<StagePlan>, roots: Vec<(u8, RootKind)> },
    Refused(&'static str),
    Nothing,
}

/// The reason to keep of a failure that says something of the shader; `None` for one that says something of our code.
pub(super) fn reason_of(error: &SelectFailure) -> Option<&'static str> {
    match error {
        SelectFailure::Refused { obligation, .. } => Some(obligation),
        SelectFailure::Input(e) => Some(lasting(&e.to_string())),
        _ => None,
    }
}

pub(super) fn kept_text(reason: &str) -> String {
    format!("refused before: {reason}")
}

/// `reason` for the rest of the run, each text once.
fn lasting(reason: &str) -> &'static str {
    static ALL: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());
    let mut all = ALL.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(known) = all.get(reason) {
        return known;
    }
    let leaked: &'static str = Box::leak(reason.to_owned().into_boxed_str());
    all.insert(leaked);
    leaked
}

fn encode(reason: &str) -> Vec<u8> {
    [&MAGIC[..], reason.as_bytes()].concat()
}

fn decode(bytes: &[u8]) -> Option<&'static str> {
    let reason = std::str::from_utf8(bytes.strip_prefix(MAGIC)?).ok()?;
    (!reason.is_empty()).then(|| lasting(reason))
}

impl ProfileCacheStore {
    fn remember(&self, key: CacheKey, reason: &'static str) {
        self.refusals.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(key, reason);
    }

    /// Why `request` was refused, in this run or an earlier one of the same build.
    pub(super) fn refusal(&self, request: &Request<'_>) -> Option<&'static str> {
        let host = self.host();
        let header = key_header(request.profile, &host);
        let parts = [&header[..], request.container];
        let key = CacheKey::of_parts(request.refusal_id(), VERSION, &parts);
        if let Some(&reason) = self.refusals.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|all| all.get(&key)) {
            return Some(reason);
        }
        let cache = self.bound_cache(request.profile, &host)?;
        let path = cache.path_for(&key);
        let bytes = std::fs::read(&path).ok()?;
        let Some(reason) = decode(&bytes) else {
            tracing::warn!(path = %path.display(), "shader cache: a kept refusal does not read, the shader is translated again");
            let _ = std::fs::remove_file(&path);
            return None;
        };
        // Found already: this only notes the entry as used, for the cache's collection.
        if let Err(e) = cache.get_or_convert_parts(request.refusal_id(), VERSION, &parts, || Ok(bytes)) {
            tracing::debug!(error = %e, "shader cache: a kept refusal is not noted as used");
        }
        self.remember(key, reason);
        Some(reason)
    }

    /// Keeps the reason of `miss`, if it has one, under the records identity of `request`.
    pub(super) fn keep_refusal(&self, request: &Request<'_>, miss: &NotMade) {
        let Some(reason) = miss.refused else {
            return;
        };
        let host = self.host();
        let header = key_header(request.profile, &host);
        let parts = [&header[..], request.container];
        self.remember(CacheKey::of_parts(request.refusal_id(), VERSION, &parts), reason);
        let Some(cache) = self.bound_cache(request.profile, &host) else {
            return;
        };
        if let Err(e) = cache.get_or_convert_parts(request.refusal_id(), VERSION, &parts, || Ok(encode(reason))) {
            tracing::warn!(error = %e, reason, "shader cache: a refusal is not stored, the next start translates the shader again");
        }
    }

    /// Why the compiler gave `container` no records form; `None` if it was not refused, or not asked yet.
    pub(crate) fn refused(&self, container: &[u8], quad_masked: bool, dual_src: bool, profile: SpirvProfile) -> Option<&'static str> {
        self.refusal(&Request { container, quad_masked, dual_src, profile })
    }

    /// What is kept of `container` under the records interface of `profile`. Never translates.
    pub(crate) fn kept(&self, container: &[u8], quad_masked: bool, dual_src: bool, profile: SpirvProfile) -> Kept {
        if let Some(reason) = self.refused(container, quad_masked, dual_src, profile) {
            return Kept::Refused(reason);
        }
        let (host, opts) = self.options(quad_masked, dual_src, profile);
        let Some(cache) = self.bound_cache(profile, &host) else {
            return Kept::Nothing;
        };
        let header = key_header(profile, &host);
        let path = cache.path_for(&entry_key(quad_masked, dual_src, &header, container));
        let Ok(bytes) = std::fs::read(&path) else {
            return Kept::Nothing;
        };
        let expect = expect_v2(container, &opts, &host, self.validation());
        match expect.ok().and_then(|expect| reopen_v2(&bytes, &expect)) {
            Some((shader, _, native, _)) => Kept::Entry { stage: shader.stage, plan: shader.push_plan, roots: native.roots },
            None => {
                tracing::warn!(path = %path.display(), "shader cache (spirv): a records entry is not this request's or has no plan, it is translated again");
                Kept::Nothing
            }
        }
    }
}
