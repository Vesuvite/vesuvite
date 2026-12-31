//! The title buffers alive in each area, for binds to read with no lock.

use std::sync::Arc;

use arc_swap::ArcSwapOption;

use super::book::STEP;
use crate::fixed::alias::{Bytes, around};

/// The places for areas the addresses have.
pub(super) const PLACES: usize = (vesuvite_gpu_abi::address_map::BUFFER_AREAS.len / STEP) as usize;

/// By the area's first place: its title buffers with their padding, in order; none where no area starts.
pub(super) struct Live([ArcSwapOption<Vec<Bytes>>; PLACES]);

impl Live {
    pub(super) const fn new() -> Self {
        Self([const { ArcSwapOption::const_empty() }; PLACES])
    }

    /// An area starts at place `place`.
    pub(super) fn area(&self, place: usize) {
        self.0[place].store(Some(Arc::new(Vec::new())));
    }

    /// The first place of the area that holds place `place`: an area lies over several.
    fn first(&self, place: usize) -> Option<usize> {
        (0..=place.min(PLACES - 1)).rev().find(|&i| self.0[i].load().is_some())
    }

    /// Changes the list of the area at `place`; one change at a time (the pool's book is held).
    fn change(&self, place: usize, with: impl FnOnce(&mut Vec<Bytes>)) {
        let Some(list) = self.first(place).map(|i| &self.0[i]) else { return };
        let mut buffers = list.load().as_ref().map_or_else(Vec::new, |buffers| buffers.to_vec());
        with(&mut buffers);
        list.store(Some(Arc::new(buffers)));
    }

    pub(super) fn add(&self, place: usize, buffer: Bytes) {
        self.change(place, |buffers| buffers.insert(buffers.partition_point(|b| b.0 < buffer.0), buffer));
    }

    pub(super) fn remove(&self, place: usize, from: u64) {
        self.change(place, |buffers| {
            if let Ok(i) = buffers.binary_search_by_key(&from, |b| b.0) {
                buffers.remove(i);
            }
        });
    }

    /// The title buffer that holds `address`, in place `place`, and where the next one of its area starts.
    pub(super) fn around(&self, place: usize, address: u64) -> (Option<Bytes>, Option<u64>) {
        let Some(list) = self.first(place).map(|i| self.0[i].load()) else { return (None, None) };
        list.as_ref().map_or((None, None), |buffers| around(buffers, address))
    }
}
