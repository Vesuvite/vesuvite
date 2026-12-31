use std::sync::OnceLock;

use super::types::{
    CellId, CellKey, CensusEncoding, Exclusion, ExecutionKey, HwStage, ManifestEntry, Route,
    Target, VariantId, Wave,
};

const MANIFEST_TSV: &str = include_str!("manifest.tsv");
pub const MANIFEST_BYTES: &[u8] = MANIFEST_TSV.as_bytes();
pub const MANIFEST_SHA256: &str =
    "22850696d059956933b9a251177bee9d4feab773a93c53369fc0914ec6cffd65";

#[derive(Debug)]
pub struct Manifest {
    entries: Vec<ManifestEntry>,
}

impl Manifest {
    pub fn entries(&self) -> &[ManifestEntry] {
        &self.entries
    }

    pub fn by_id(&self, id: CellId) -> Option<&ManifestEntry> {
        self.entries.get(usize::from(id.0))
    }

    pub fn by_key(&self, key: &CellKey) -> Option<&ManifestEntry> {
        let index = self
            .entries
            .binary_search_by(|entry| entry.key.cmp(key))
            .ok()?;
        Some(&self.entries[index])
    }
}

pub fn manifest() -> &'static Manifest {
    static MANIFEST: OnceLock<Manifest> = OnceLock::new();
    MANIFEST.get_or_init(|| {
        let entries: Vec<_> = MANIFEST_TSV.lines().enumerate().map(parse_entry).collect();
        assert!(entries.windows(2).all(|pair| pair[0].key < pair[1].key));
        Manifest { entries }
    })
}

fn parse_entry((index, line): (usize, &str)) -> ManifestEntry {
    let mut fields = line.split('\t');
    let [
        Some(encoding),
        Some(name),
        Some(mods),
        Some(route),
        Some(stage),
        None,
    ] = std::array::from_fn(|_| fields.next())
    else {
        panic!("invalid columns at cell {index}: {line}");
    };
    let encoding = CensusEncoding::parse(encoding)
        .unwrap_or_else(|| panic!("unknown encoding at cell {index}: {encoding}"));
    assert!(!name.is_empty(), "empty name at cell {index}");
    let modifiers = if mods == "-" {
        Vec::new()
    } else {
        let tokens: Vec<_> = mods.split(',').map(str::to_owned).collect();
        assert!(tokens.iter().all(|token| !token.is_empty() && token != "-"));
        assert!(tokens.windows(2).all(|pair| pair[0] < pair[1]));
        tokens
    };
    let route = match (route, stage) {
        ("compute", "CS") => Route::Compute,
        ("graphics", "VS") => Route::Graphics(HwStage::Vs),
        ("graphics", "MS") => Route::Graphics(HwStage::Ms),
        ("graphics", "PS") => Route::Graphics(HwStage::Ps),
        ("excluded", "header_vnop") if encoding == CensusEncoding::Vop3 && name == "v_nop" => {
            Route::Excluded(Exclusion::HeaderVnop)
        }
        ("excluded", "bvh")
            if encoding == CensusEncoding::Mimg
                && matches!(
                    name,
                    "image_bvh_intersect_ray" | "image_bvh64_intersect_ray"
                ) =>
        {
            Route::Excluded(Exclusion::Bvh)
        }
        _ => panic!("invalid route at cell {index}: {line}"),
    };
    ManifestEntry {
        id: CellId(u16::try_from(index).expect("cell id overflow")),
        key: CellKey {
            encoding,
            name: name.to_owned(),
            modifiers,
        },
        route,
    }
}

pub fn guest32_on_radv64(entry: &ManifestEntry) -> bool {
    use CensusEncoding::{Flat, Mimg, Mtbuf, Mubuf, Smem};
    entry.route == Route::Compute
        && matches!(entry.key.encoding, Smem | Mubuf | Mtbuf | Flat | Mimg)
        && entry.key.name != "image_sample"
}

pub fn expand_mandatory_ledger(manifest: &Manifest) -> Vec<ExecutionKey> {
    use Target::{Radv32, Radv64, RawGfx1036, Rtx4090_32};
    let mut ledger = Vec::new();
    for entry in manifest.entries() {
        let cell = entry.id;
        match entry.route {
            Route::Compute => {
                for guest in [Wave::W32, Wave::W64] {
                    for variant in [VariantId::Baseline, VariantId::Directed] {
                        for target in [RawGfx1036, Radv64, Radv32, Rtx4090_32] {
                            if guest == Wave::W32 && target == Radv64 && !guest32_on_radv64(entry) {
                                continue;
                            }
                            ledger.push(ExecutionKey {
                                cell,
                                guest,
                                variant,
                                target,
                            });
                        }
                    }
                }
            }
            Route::Graphics(_) => {
                for target in [Radv64, Radv32, Rtx4090_32] {
                    ledger.push(ExecutionKey {
                        cell,
                        guest: Wave::W64,
                        variant: VariantId::GraphicsStage,
                        target,
                    });
                }
            }
            Route::Excluded(_) => {}
        }
    }
    ledger
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::io::Write;
    use std::process::{Command, Stdio};

    use super::*;

    #[test]
    fn manifest_bytes_and_partition_are_pinned() {
        assert_eq!(MANIFEST_BYTES.len(), 48_598);
        assert!(MANIFEST_BYTES.is_ascii());
        assert!(!MANIFEST_BYTES.contains(&b'\r'));
        assert!(MANIFEST_BYTES.ends_with(b"\n"));
        assert!(!MANIFEST_BYTES.ends_with(b"\n\n"));
        let mut child = Command::new("sha256sum")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("sha256sum is required to verify the manifest");
        child
            .stdin
            .take()
            .unwrap()
            .write_all(MANIFEST_BYTES)
            .unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success());
        assert_eq!(
            String::from_utf8(output.stdout).unwrap(),
            format!("{MANIFEST_SHA256}  -\n")
        );

        let manifest = manifest();
        assert_eq!(manifest.entries().len(), 1_271);
        let mut histogram = BTreeMap::new();
        let mut routes = BTreeMap::new();
        let mut graphics_names = BTreeSet::new();
        let mut previous = None;
        for entry in manifest.entries() {
            assert_eq!(manifest.by_id(entry.id), Some(entry));
            assert_eq!(manifest.by_key(&entry.key), Some(entry));
            let key = &entry.key;
            let tuple = (
                key.encoding.as_str(),
                key.name.as_str(),
                key.modifiers.join(","),
            );
            assert!(previous.as_ref().is_none_or(|prev| prev < &tuple));
            previous = Some(tuple);
            *histogram.entry(key.encoding.as_str()).or_default() += 1usize;
            *routes.entry(entry.route).or_default() += 1usize;
            if matches!(entry.route, Route::Graphics(_)) {
                graphics_names.insert(&key.name);
            }
        }
        assert_eq!(manifest.by_id(CellId(1271)), None);
        assert_eq!(graphics_names.len(), 20);
        assert_eq!(
            routes,
            BTreeMap::from([
                (Route::Compute, 1215usize),
                (Route::Graphics(HwStage::Ps), 40),
                (Route::Graphics(HwStage::Vs), 4),
                (Route::Graphics(HwStage::Ms), 2),
                (Route::Excluded(Exclusion::HeaderVnop), 8),
                (Route::Excluded(Exclusion::Bvh), 2),
            ])
        );
        assert_eq!(
            histogram,
            BTreeMap::from([
                ("VOP1", 62usize),
                ("VOP2", 117),
                ("VOPC", 115),
                ("VOP3", 405),
                ("VOP3P", 34),
                ("MIMG", 316),
                ("MUBUF", 62),
                ("MTBUF", 4),
                ("FLAT", 5),
                ("DS", 21),
                ("SOP1", 25),
                ("SOP2", 43),
                ("SOPC", 16),
                ("SOPK", 12),
                ("SOPP", 13),
                ("SMEM", 9),
                ("VINTRP", 3),
                ("EXP", 9),
            ])
        );
    }

    #[test]
    fn mandatory_ledger_has_exact_guest_variant_and_target_coverage() {
        use Target::{Radv32, Radv64, RawGfx1036, Rtx4090_32};
        let manifest = manifest();
        let eligible: BTreeSet<_> = manifest
            .entries()
            .iter()
            .filter(|entry| guest32_on_radv64(entry))
            .map(|entry| entry.id)
            .collect();
        assert_eq!(eligible.len(), 307);
        let ledger = expand_mandatory_ledger(manifest);
        assert_eq!(ledger.len(), 17_762);
        assert_eq!(ledger.iter().collect::<BTreeSet<_>>().len(), ledger.len());
        let mut compute = BTreeMap::new();
        let mut graphics = BTreeMap::new();
        for key in ledger {
            match manifest.by_id(key.cell).unwrap().route {
                Route::Compute => {
                    assert!(matches!(
                        key.variant,
                        VariantId::Baseline | VariantId::Directed
                    ));
                    if key.guest == Wave::W32 && key.target == Radv64 {
                        assert!(eligible.contains(&key.cell));
                    }
                    *compute.entry((key.guest, key.target)).or_insert(0) += 1;
                }
                Route::Graphics(_) => {
                    assert_eq!(key.variant, VariantId::GraphicsStage);
                    assert_eq!(key.guest, Wave::W64);
                    *graphics.entry(key.target).or_insert(0) += 1;
                }
                Route::Excluded(reason) => panic!("excluded {reason:?} has execution {key:?}"),
            }
        }
        assert_eq!(
            compute,
            BTreeMap::from([
                ((Wave::W64, RawGfx1036), 2430),
                ((Wave::W64, Radv64), 2430),
                ((Wave::W64, Radv32), 2430),
                ((Wave::W64, Rtx4090_32), 2430),
                ((Wave::W32, RawGfx1036), 2430),
                ((Wave::W32, Radv64), 614),
                ((Wave::W32, Radv32), 2430),
                ((Wave::W32, Rtx4090_32), 2430),
            ])
        );
        assert_eq!(
            graphics,
            BTreeMap::from([(Radv64, 46), (Radv32, 46), (Rtx4090_32, 46)])
        );
    }
}
