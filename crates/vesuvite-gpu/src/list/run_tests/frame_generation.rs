//! Frame generation at a present, on a swapchain that hands out tokens and a card that is through when the test says so.

mod joined;
#[cfg(target_os = "linux")]
mod on_card;
mod pair;
mod shots;

use std::sync::{Arc, Weak};

use vesuvite_gpu_abi::{DxgiFormat, ImageId};

use super::stage::Wrong;
use super::*;

const SIZE: [u32; 2] = [64, 64];

fn owned(said: &[&str]) -> Vec<String> {
    said.iter().map(|s| (*s).to_owned()).collect()
}

/// The one list the swapchain's pictures are bound to.
fn writer(said: &[String]) -> u32 {
    let mut lists: Vec<u32> = said.iter().filter(|s| s.starts_with("bind")).map(|s| s.rsplit(' ').next().unwrap().parse().unwrap()).collect();
    lists.dedup();
    assert_eq!(lists.len(), 1, "{said:?}");
    lists[0]
}
