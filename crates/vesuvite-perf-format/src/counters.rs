use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::interner::Interner;
use crate::v1::{CounterDef, CounterKind, CounterSample};

#[derive(Clone, Debug)]
pub struct Counter(Arc<AtomicU64>);

impl Counter {
    pub fn add(&self, n: u64) {
        self.0.fetch_add(n, Ordering::Relaxed);
    }

    pub fn inc(&self) {
        self.add(1);
    }

    pub fn get(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }

    pub fn set(&self, value: u64) {
        self.0.store(value, Ordering::Relaxed);
    }
}

#[derive(Clone, Debug)]
pub struct Gauge(Arc<AtomicU64>);

impl Gauge {
    pub fn set(&self, value: u64) {
        self.0.store(value, Ordering::Relaxed);
    }

    pub fn get(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}

type Labels = Vec<(String, String)>;

struct Entry {
    name: String,
    labels: Labels,
    unit: String,
    kind: CounterKind,
    value: Arc<AtomicU64>,
}

#[derive(Default)]
struct Inner {
    entries: Vec<Entry>,
    index: HashMap<(String, Labels, i32), usize>,
}

#[derive(Default)]
pub struct Registry {
    inner: Mutex<Inner>,
}

impl Registry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn counter(&self, name: &str, labels: &[(&str, &str)]) -> Counter {
        self.counter_with_unit(name, labels, "")
    }

    pub fn counter_with_unit(&self, name: &str, labels: &[(&str, &str)], unit: &str) -> Counter {
        Counter(self.register(name, labels, unit, CounterKind::Counter))
    }

    pub fn gauge(&self, name: &str, labels: &[(&str, &str)]) -> Gauge {
        self.gauge_with_unit(name, labels, "")
    }

    pub fn gauge_with_unit(&self, name: &str, labels: &[(&str, &str)], unit: &str) -> Gauge {
        Gauge(self.register(name, labels, unit, CounterKind::Gauge))
    }

    pub fn len(&self) -> usize {
        self.lock().entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn register(
        &self,
        name: &str,
        labels: &[(&str, &str)],
        unit: &str,
        kind: CounterKind,
    ) -> Arc<AtomicU64> {
        let mut labels: Labels = labels
            .iter()
            .map(|&(k, v)| (k.to_owned(), v.to_owned()))
            .collect();
        labels.sort();
        let mut inner = self.lock();
        let key = (name.to_owned(), labels, kind as i32);
        if let Some(&i) = inner.index.get(&key) {
            return inner.entries[i].value.clone();
        }
        let value = Arc::new(AtomicU64::new(0));
        let i = inner.entries.len();
        inner.entries.push(Entry {
            name: key.0.clone(),
            labels: key.1.clone(),
            unit: unit.to_owned(),
            kind,
            value: value.clone(),
        });
        inner.index.insert(key, i);
        value
    }
}

pub struct CounterReport {
    pub defs: Vec<CounterDef>,
    pub sample: CounterSample,
}

#[derive(Default)]
pub struct CounterReporter {
    reported: usize,
}

impl CounterReporter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn report(
        &mut self,
        registry: &Registry,
        interner: &mut Interner,
        timestamp_ns: u64,
    ) -> CounterReport {
        let inner = registry.lock();
        let defs = inner.entries[self.reported..]
            .iter()
            .enumerate()
            .map(|(k, e)| CounterDef {
                id: (self.reported + k) as u32,
                name_id: interner.intern(&e.name),
                unit_id: interner.intern_opt(&e.unit),
                kind: e.kind as i32,
                labels: e.labels.iter().cloned().collect(),
            })
            .collect();
        self.reported = inner.entries.len();
        let raw_values = inner
            .entries
            .iter()
            .map(|e| e.value.load(Ordering::Relaxed))
            .collect();
        CounterReport {
            defs,
            sample: CounterSample {
                timestamp_ns,
                raw_values,
            },
        }
    }
}

pub fn registry() -> &'static Registry {
    static GLOBAL: OnceLock<Registry> = OnceLock::new();
    GLOBAL.get_or_init(Registry::new)
}

pub fn counter(name: &str, labels: &[(&str, &str)]) -> Counter {
    registry().counter(name, labels)
}

pub fn gauge(name: &str, labels: &[(&str, &str)]) -> Gauge {
    registry().gauge(name, labels)
}
