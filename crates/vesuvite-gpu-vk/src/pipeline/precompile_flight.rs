use std::sync::{Arc, Condvar, Mutex};

use super::{ContentKey, FxHashMap};

enum FlightState {
    Building,
    Done { stored: bool },
    Failed,
}

type FlightEntry = Arc<(Mutex<FlightState>, Condvar)>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FlightBuild {
    pub(super) compiled: bool,
    pub(super) stored: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FlightOutcome {
    Compiled { stored: bool },
    AlreadyStored { stored: bool },
}

#[derive(Default)]
pub(super) struct PrecompileFlight {
    inflight: Mutex<FxHashMap<ContentKey, FlightEntry>>,
}

impl PrecompileFlight {
    pub(super) fn new() -> Self {
        Self::default()
    }

    fn finish(&self, key: ContentKey, entry: &FlightEntry, next: FlightState) {
        let mut inflight = self.inflight.lock().unwrap_or_else(|e| e.into_inner());
        inflight.remove(&key);
        let mut state = entry.0.lock().unwrap_or_else(|e| e.into_inner());
        *state = next;
        entry.1.notify_all();
    }

    pub(super) fn run<E>(
        &self,
        key: ContentKey,
        already_stored: impl Fn() -> bool,
        compile: impl FnOnce() -> Result<FlightBuild, E>,
    ) -> Result<FlightOutcome, E> {
        let entry = loop {
            let existing = {
                let mut inflight = self.inflight.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(e) = inflight.get(&key) {
                    Some(Arc::clone(e))
                } else {
                    let e = Arc::new((Mutex::new(FlightState::Building), Condvar::new()));
                    inflight.insert(key, Arc::clone(&e));
                    break e;
                }
            };
            if let Some(waiter) = existing {
                let mut state = waiter.0.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    match *state {
                        FlightState::Building => {
                            state = waiter.1.wait(state).unwrap_or_else(|e| e.into_inner());
                        }
                        FlightState::Done { stored } => {
                            return Ok(FlightOutcome::AlreadyStored { stored });
                        }
                        FlightState::Failed => break,
                    }
                }
            }
        };

        struct Cleanup<'a> {
            flight: &'a PrecompileFlight,
            key: Option<ContentKey>,
            entry: FlightEntry,
        }

        impl Drop for Cleanup<'_> {
            fn drop(&mut self) {
                if let Some(key) = self.key.take() {
                    self.flight.finish(key, &self.entry, FlightState::Failed);
                }
            }
        }

        let mut cleanup = Cleanup {
            flight: self,
            key: Some(key),
            entry: Arc::clone(&entry),
        };
        if already_stored() {
            cleanup.key = None;
            self.finish(key, &entry, FlightState::Done { stored: true });
            return Ok(FlightOutcome::AlreadyStored { stored: true });
        }
        let build = compile()?;
        cleanup.key = None;
        self.finish(key, &entry, FlightState::Done { stored: build.stored });
        if build.compiled {
            Ok(FlightOutcome::Compiled { stored: build.stored })
        } else {
            Ok(FlightOutcome::AlreadyStored { stored: build.stored })
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::mpsc::channel;
    use std::sync::{Arc, Barrier, Mutex};
    use std::time::{Duration, Instant};

    use super::*;

    fn key(tag: u8) -> ContentKey {
        ContentKey([tag; 32])
    }

    fn wait_for_waiter(flight: &PrecompileFlight, k: ContentKey) {
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let attached = flight
                .inflight
                .lock()
                .unwrap()
                .get(&k)
                .is_some_and(|e| Arc::strong_count(e) >= 4);
            if attached {
                return;
            }
            assert!(Instant::now() < deadline, "waiter did not attach to inflight entry");
            std::thread::yield_now();
        }
    }

    #[test]
    fn concurrent_same_content_key_compiles_once_and_binds_all_aliases() {
        let flight = Arc::new(PrecompileFlight::new());
        let store = Arc::new(Mutex::new(HashSet::new()));
        let aliases = Arc::new(Mutex::new(HashMap::new()));
        let compile_calls = Arc::new(AtomicUsize::new(0));
        let compiled_count = Arc::new(AtomicUsize::new(0));
        let already_stored_count = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(8));
        let k = key(0x11);

        std::thread::scope(|s| {
            for tid in 0..8u32 {
                let flight = Arc::clone(&flight);
                let store = Arc::clone(&store);
                let aliases = Arc::clone(&aliases);
                let compile_calls = Arc::clone(&compile_calls);
                let compiled_count = Arc::clone(&compiled_count);
                let already_stored_count = Arc::clone(&already_stored_count);
                let barrier = Arc::clone(&barrier);
                s.spawn(move || {
                    barrier.wait();
                    let outcome = flight
                        .run(
                            k,
                            || store.lock().unwrap().contains(&k),
                            || {
                                compile_calls.fetch_add(1, Ordering::AcqRel);
                                store.lock().unwrap().insert(k);
                                Ok::<FlightBuild, ()>(FlightBuild {
                                    compiled: true,
                                    stored: true,
                                })
                            },
                        )
                        .expect("precompile succeeds");
                    let stored = match outcome {
                        FlightOutcome::Compiled { stored } => {
                            compiled_count.fetch_add(1, Ordering::Relaxed);
                            stored
                        }
                        FlightOutcome::AlreadyStored { stored } => {
                            already_stored_count.fetch_add(1, Ordering::Relaxed);
                            stored
                        }
                    };
                    assert!(stored);
                    aliases.lock().unwrap().insert(tid, k);
                });
            }
        });

        assert_eq!(compile_calls.load(Ordering::Acquire), 1);
        assert_eq!(compiled_count.load(Ordering::Relaxed), 1);
        assert_eq!(already_stored_count.load(Ordering::Relaxed), 7);
        let bound = aliases.lock().unwrap();
        assert_eq!(bound.len(), 8);
        for tid in 0..8u32 {
            assert_eq!(bound.get(&tid), Some(&k));
        }
        assert!(flight.inflight.lock().unwrap().is_empty());
    }

    #[test]
    fn leader_error_or_panic_wakes_waiter_to_retry() {
        let flight = Arc::new(PrecompileFlight::new());
        let k_err = key(0x22);
        let (entered_tx, entered_rx) = channel::<()>();
        let (release_tx, release_rx) = channel::<()>();
        let f_leader = Arc::clone(&flight);
        let leader = std::thread::spawn(move || {
            f_leader.run(
                k_err,
                || false,
                || {
                    entered_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                    Err::<FlightBuild, &'static str>("boom")
                },
            )
        });
        entered_rx.recv().unwrap();

        let waiter_compiles = Arc::new(AtomicUsize::new(0));
        let f_waiter = Arc::clone(&flight);
        let wc = Arc::clone(&waiter_compiles);
        let waiter = std::thread::spawn(move || {
            f_waiter.run(
                k_err,
                || false,
                || {
                    wc.fetch_add(1, Ordering::AcqRel);
                    Ok::<FlightBuild, &'static str>(FlightBuild {
                        compiled: true,
                        stored: true,
                    })
                },
            )
        });
        wait_for_waiter(&flight, k_err);
        release_tx.send(()).unwrap();

        assert_eq!(leader.join().unwrap(), Err("boom"));
        assert_eq!(waiter.join().unwrap(), Ok(FlightOutcome::Compiled { stored: true }));
        assert_eq!(waiter_compiles.load(Ordering::Acquire), 1);
        assert!(flight.inflight.lock().unwrap().is_empty());

        let k_panic = key(0x33);
        let (entered_tx, entered_rx) = channel::<()>();
        let (release_tx, release_rx) = channel::<()>();
        let f_leader = Arc::clone(&flight);
        let leader = std::thread::spawn(move || {
            let _ = f_leader.run(
                k_panic,
                || false,
                || -> Result<FlightBuild, ()> {
                    entered_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                    panic!("simulated leader panic");
                },
            );
        });
        entered_rx.recv().unwrap();

        let waiter_compiles = Arc::new(AtomicUsize::new(0));
        let f_waiter = Arc::clone(&flight);
        let wc = Arc::clone(&waiter_compiles);
        let waiter = std::thread::spawn(move || {
            f_waiter.run(
                k_panic,
                || false,
                || {
                    wc.fetch_add(1, Ordering::AcqRel);
                    Ok::<FlightBuild, ()>(FlightBuild {
                        compiled: true,
                        stored: true,
                    })
                },
            )
        });
        wait_for_waiter(&flight, k_panic);
        release_tx.send(()).unwrap();

        assert!(leader.join().is_err());
        assert_eq!(waiter.join().unwrap(), Ok(FlightOutcome::Compiled { stored: true }));
        assert_eq!(waiter_compiles.load(Ordering::Acquire), 1);
        assert!(flight.inflight.lock().unwrap().is_empty());
    }

    #[test]
    fn distinct_content_keys_compile_in_parallel() {
        let flight = Arc::new(PrecompileFlight::new());
        let compile_barrier = Arc::new(Barrier::new(2));

        let outcomes = std::thread::scope(|s| {
            let f1 = Arc::clone(&flight);
            let b1 = Arc::clone(&compile_barrier);
            let t1 = s.spawn(move || {
                f1.run(
                    key(0x41),
                    || false,
                    || {
                        b1.wait();
                        Ok::<FlightBuild, ()>(FlightBuild {
                            compiled: true,
                            stored: true,
                        })
                    },
                )
            });
            let f2 = Arc::clone(&flight);
            let b2 = Arc::clone(&compile_barrier);
            let t2 = s.spawn(move || {
                f2.run(
                    key(0x42),
                    || false,
                    || {
                        b2.wait();
                        Ok::<FlightBuild, ()>(FlightBuild {
                            compiled: true,
                            stored: true,
                        })
                    },
                )
            });
            (t1.join().unwrap(), t2.join().unwrap())
        });

        assert_eq!(outcomes.0, Ok(FlightOutcome::Compiled { stored: true }));
        assert_eq!(outcomes.1, Ok(FlightOutcome::Compiled { stored: true }));
        assert!(flight.inflight.lock().unwrap().is_empty());
    }

    #[test]
    fn already_stored_skips_compile_outside_inflight_lock() {
        let flight = PrecompileFlight::new();
        let lock_free = AtomicBool::new(false);
        let k = key(0x55);
        let outcome = flight
            .run(
                k,
                || {
                    lock_free.store(flight.inflight.try_lock().is_ok(), Ordering::Release);
                    true
                },
                || -> Result<FlightBuild, ()> {
                    panic!("compile must be skipped when already stored")
                },
            )
            .expect("already stored");
        assert!(lock_free.load(Ordering::Acquire));
        assert_eq!(outcome, FlightOutcome::AlreadyStored { stored: true });
        assert!(flight.inflight.lock().unwrap().is_empty());
    }

    #[test]
    fn restored_build_reports_already_stored_for_leader_and_waiters() {
        let flight = Arc::new(PrecompileFlight::new());
        let k = key(0x66);
        let (entered_tx, entered_rx) = channel::<()>();
        let (release_tx, release_rx) = channel::<()>();
        let f_leader = Arc::clone(&flight);
        let leader = std::thread::spawn(move || {
            f_leader.run(
                k,
                || false,
                || {
                    entered_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                    Ok::<FlightBuild, ()>(FlightBuild {
                        compiled: false,
                        stored: true,
                    })
                },
            )
        });
        entered_rx.recv().unwrap();

        let f_waiter = Arc::clone(&flight);
        let waiter = std::thread::spawn(move || {
            f_waiter.run(
                k,
                || false,
                || -> Result<FlightBuild, ()> { panic!("waiter must not compile") },
            )
        });
        wait_for_waiter(&flight, k);
        release_tx.send(()).unwrap();

        assert_eq!(leader.join().unwrap(), Ok(FlightOutcome::AlreadyStored { stored: true }));
        assert_eq!(waiter.join().unwrap(), Ok(FlightOutcome::AlreadyStored { stored: true }));
        assert!(flight.inflight.lock().unwrap().is_empty());

        let unstored = flight
            .run(
                key(0x67),
                || false,
                || {
                    Ok::<FlightBuild, ()>(FlightBuild {
                        compiled: false,
                        stored: false,
                    })
                },
            )
            .expect("unstored restore");
        assert_eq!(unstored, FlightOutcome::AlreadyStored { stored: false });
    }
}
