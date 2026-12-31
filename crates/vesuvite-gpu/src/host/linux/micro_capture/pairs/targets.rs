//! The meshes a pair capture knows, found again by the pipelines and buffers of their draws.

use std::collections::BTreeMap;

use vesuvite_perf_format::MeshFamily;

use super::super::super::FastMap;
use super::key::{DrawSeen, side};

/// Meshes kept at most, and frames out of sight after which one that is not recorded makes room.
pub(super) const MAX_TARGETS: usize = 256;
const STALE_FRAMES: u64 = 120;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum State {
    Wanted,
    Recorded,
    GivenUp,
}

pub(super) struct Target {
    pub(super) pipelines: [u64; 2],
    pub(super) needs_probe: [bool; 2],
    pub(super) known: [bool; 2],
    pub(super) meshes: Vec<u64>,
    pub(super) depth_target: usize,
    pub(super) family: MeshFamily,
    pub(super) last_seen: u64,
    pub(super) tries: u32,
    pub(super) busy: bool,
    pub(super) state: State,
}

impl Target {
    fn new(p: &DrawSeen, g: &DrawSeen, meshes: Vec<u64>, now: u64) -> Self {
        Self {
            pipelines: [p.pipeline, g.pipeline],
            needs_probe: [p.needs_probe, g.needs_probe],
            known: [false; 2],
            meshes,
            depth_target: p.key.depth_target,
            family: g.family,
            last_seen: now,
            tries: 0,
            busy: false,
            state: State::Wanted,
        }
    }

    pub(super) fn learned(&self) -> bool {
        (0..2).all(|s| self.known[s] || !self.needs_probe[s])
    }

    pub(super) fn is(&self, d: &DrawSeen) -> bool {
        self.pipelines[side(d.role)] == d.pipeline && self.depth_target == d.key.depth_target && d.key.shares_mesh(&self.meshes)
    }
}

/// Ids start at 1 and are never used again: they name the mesh to the slot probe.
#[derive(Default)]
pub(super) struct Targets {
    by_id: BTreeMap<u64, Target>,
    by_mesh: FastMap<(u64, u64), u64>,
    last_id: u64,
}

impl Targets {
    pub(super) fn is_empty(&self) -> bool {
        self.by_id.is_empty()
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (u64, &Target)> {
        self.by_id.iter().map(|(&id, t)| (id, t))
    }

    pub(super) fn get(&self, id: u64) -> &Target {
        &self.by_id[&id]
    }

    pub(super) fn get_mut(&mut self, id: u64) -> &mut Target {
        self.by_id.get_mut(&id).expect("a round's target is busy, so it is kept")
    }

    pub(super) fn of(&self, d: &DrawSeen) -> Option<&Target> {
        d.key.meshes.iter().find_map(|&m| self.by_mesh.get(&(d.pipeline, m))).map(|id| self.get(*id))
    }

    /// Notes that `p` and `g` show one mesh, which only they bind `meshes` of; `false` if there is no room for it.
    pub(super) fn note(&mut self, p: &DrawSeen, g: &DrawSeen, meshes: &[u64], now: u64) -> bool {
        let pipelines = [p.pipeline, g.pipeline];
        let known = meshes.iter().find_map(|&m| self.by_mesh.get(&(p.pipeline, m)).copied()).filter(|&id| self.get(id).pipelines == pipelines);
        let id = match known {
            Some(id) => id,
            None if self.by_id.len() >= MAX_TARGETS => return false,
            None => {
                self.last_id += 1;
                self.by_id.insert(self.last_id, Target::new(p, g, meshes.to_vec(), now));
                self.last_id
            }
        };
        self.forget_buffers(id);
        let target = self.by_id.get_mut(&id).expect("just found or made");
        target.last_seen = now;
        target.depth_target = p.key.depth_target;
        // Buffers that move every frame drop out here; the mesh's own stay.
        let stable: Vec<u64> = target.meshes.iter().copied().filter(|a| meshes.contains(a)).collect();
        target.meshes = if stable.is_empty() { meshes.to_vec() } else { stable };
        for &m in &target.meshes {
            self.by_mesh.insert((pipelines[0], m), id);
            self.by_mesh.insert((pipelines[1], m), id);
        }
        true
    }

    fn forget_buffers(&mut self, id: u64) {
        let t = &self.by_id[&id];
        for key in t.meshes.iter().flat_map(|&m| t.pipelines.map(|p| (p, m))) {
            if self.by_mesh.get(&key) == Some(&id) {
                self.by_mesh.remove(&key);
            }
        }
    }

    /// When full, forgets the meshes that are long out of sight and not recorded.
    pub(super) fn make_room(&mut self, now: u64) {
        if self.by_id.len() < MAX_TARGETS {
            return;
        }
        let free = |t: &Target| !t.busy && t.state != State::Recorded && t.last_seen + STALE_FRAMES < now;
        let stale: Vec<u64> = self.by_id.iter().filter(|(_, t)| free(t)).map(|(&id, _)| id).collect();
        for id in stale {
            self.forget_buffers(id);
            self.by_id.remove(&id);
        }
    }

    #[cfg(test)]
    pub(super) fn sizes_for_test(&self) -> (usize, usize) {
        (self.by_id.len(), self.by_mesh.len())
    }
}
