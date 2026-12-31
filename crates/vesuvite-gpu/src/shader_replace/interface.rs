#[allow(unused_imports)]
use super::*;

#[path = "retired.rs"]
pub(super) mod retired;

/// The structure views a `.views` file declares: one per line, `<k> <root
/// parameter> <dword>` (decimal; `#` begins a comment), `k` below
/// `RTAS_VIEWS` and each at most once, the dword a multiple of 8 (a view
/// descriptor is 32 bytes), optionally followed by the word `positions`
/// ([`View`]); and a line `heap` for a replacement that also picks
/// structures from the view heap. Whether it has that line.
pub(super) fn views(path: &Path) -> Result<(Vec<View>, bool), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("unreadable: {e}"))?;
    let mut views: Vec<View> = Vec::new();
    let mut heap = false;
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or_default().trim();
        if line.is_empty() {
            continue;
        }
        if line == "heap" {
            heap = true;
            continue;
        }
        let bad =
            |what: &str| format!("line {}: {what} (a line is `<k> <root parameter> <dword>` [positions])", n + 1);
        let mut words: Vec<&str> = line.split_whitespace().collect();
        let positions = words.len() == 4 && words[3] == "positions";
        if positions {
            words.pop();
        }
        let words: Vec<u32> = words
            .into_iter()
            .map(str::parse)
            .collect::<Result<_, _>>()
            .map_err(|_| bad("not three decimal numbers"))?;
        let &[k, slot, dword] = words.as_slice() else {
            return Err(bad("not three numbers"));
        };
        if k >= u32::from(RTAS_VIEWS) {
            return Err(bad(&format!("structure view {k}: there are {RTAS_VIEWS} (t{SLOT_RTAS}..)")));
        }
        let slot = u8::try_from(slot).map_err(|_| bad(&format!("root parameter {slot}")))?;
        if dword % 8 != 0 {
            return Err(bad(&format!("dword {dword} is not the start of a descriptor (a multiple of 8)")));
        }
        if views.iter().any(|v| u32::from(v.k) == k) {
            return Err(bad(&format!("structure view {k} declared twice")));
        }
        views.push(View { k: k as u8, slot, dword, positions });
    }
    if views.is_empty() {
        return Err("it declares no structure view".to_owned());
    }
    Ok((views, heap))
}

pub(super) fn build_static_sampler(words: [u32; 4], compare: bool) -> StaticSampler {
    let mut s = StaticSampler::from_words(words);
    if compare {
        s.filter |= 0x80;
    }
    s
}

fn decorated_bindings_in_set(words: &[u32], target_set: u32) -> Vec<u32> {
    if words.len() < 5 || words[0] != SPIRV_MAGIC {
        return Vec::new();
    }
    let mut sets: HashMap<u32, u32> = HashMap::new();
    let mut bindings: HashMap<u32, u32> = HashMap::new();
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = words[i] & 0xffff;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == 71 && wc >= 4 {
            let target = words[i + 1];
            let dec = words[i + 2];
            let val = words[i + 3];
            if dec == 34 {
                sets.insert(target, val);
            } else if dec == 33 {
                bindings.insert(target, val);
            }
        }
        i += wc;
    }
    let mut out: Vec<u32> = sets
        .into_iter()
        .filter_map(|(id, set)| (set == target_set).then(|| bindings.get(&id).copied()).flatten())
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

pub(super) fn required_static_samplers(words: &[u32], stage: HwStage) -> Vec<u32> {
    let target_set = if stage == HwStage::Ps {
        vesuvite_gpu_abi::layout::SET_SAMPLERS_PS
    } else {
        vesuvite_gpu_abi::layout::SET_SAMPLERS_STAGE0
    };
    decorated_bindings_in_set(words, target_set)
}

pub(super) fn uses_slot_strides(raw_dxc_words: &[u32]) -> bool {
    decorated_bindings_in_set(raw_dxc_words, vesuvite_shader::emit::ROOT_CBV_SPACE)
        .contains(&u32::from(SLOT_STRIDES))
}

pub(super) fn load(path: &Path) -> Result<((String, &'static str), File), String> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let Some((hash, stage, kind)) = key(name, ".spv") else {
        return Err(
            "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.spv (or .views, a declaration)".to_owned()
        );
    };
    if retired::is_retired(&hash, stage) {
        return Err("retired (translator output matches)".to_owned());
    }
    let raw = std::fs::read(path).map_err(|e| format!("unreadable: {e}"))?;
    if raw.len() < 20 || raw.len() % 4 != 0 {
        return Err(format!("invalid SPIR-V byte length {}", raw.len()));
    }
    let words: Vec<u32> = raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if words[0] != SPIRV_MAGIC {
        return Err(format!("invalid SPIR-V magic {:#010x}", words[0]));
    }
    let hw_stage = match kind {
        ShaderKind::Vertex => HwStage::Vs,
        ShaderKind::Pixel => HwStage::Ps,
        ShaderKind::Compute => HwStage::Cs,
        ShaderKind::Mesh => HwStage::Ms,
        other => return Err(format!("unsupported replacement shader kind {other:?}")),
    };
    let user_reads = user_data_reads(&words).map_err(|e| format!("its user-data reads cannot be told: {e}"))?;
    let uses_strides = uses_slot_strides(&words);
    let remapped = vesuvite_shader::emit_spirv::remap_dxc_spirv(&words, hw_stage)
        .map_err(|e| format!("SPIR-V ABI remap failed: {e}"))?;
    let required_static_samplers = required_static_samplers(&remapped, hw_stage);
    let mut bytes = Vec::with_capacity(remapped.len() * 4);
    for w in remapped {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let file = File {
        path: path.to_owned(),
        bytes,
        views: Vec::new(),
        heap: false,
        interface: None,
        user_reads,
        required_static_samplers,
        uses_strides,
        od: None,
        pf: None,
        records: super::records::Forms::default(),
    };
    Ok(((hash, stage), file))
}
