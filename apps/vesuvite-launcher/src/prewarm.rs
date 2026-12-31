use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::model::{
    LogLevel, LogLine, LogStream, PhaseCounts, PipelineScope, PrewarmPhase, PrewarmProgress,
    PrewarmSummary,
};

pub const MAX_LOG_RING: usize = 2_000;

pub struct PrewarmParser {
    progress: PrewarmProgress,
    summary: Option<PrewarmSummary>,
    finished: bool,
    finished_ms: Option<u64>,
    seq: u64,
    last_progress_phase: Option<usize>,
    phase_time_base_ms: u64,
    last_sample_ms: u64,
}

impl Default for PrewarmParser {
    fn default() -> Self {
        Self::new()
    }
}

impl PrewarmParser {
    pub fn new() -> Self {
        Self {
            progress: PrewarmProgress::default(),
            summary: None,
            finished: false,
            finished_ms: None,
            seq: 0,
            last_progress_phase: None,
            phase_time_base_ms: 0,
            last_sample_ms: 0,
        }
    }

    pub fn feed(&mut self, stream: LogStream, raw: &str, now_ms: u64) -> (LogLine, bool) {
        let trimmed = raw.trim_end_matches(['\r', '\n']);
        let text = strip_ansi(trimmed).into_owned();
        let level = match stream {
            LogStream::Stderr => level_of(&text),
            LogStream::Stdout => LogLevel::Plain,
        };
        let line = LogLine {
            stream,
            level,
            text,
        };
        if now_ms > 0 {
            let elapsed = Duration::from_millis(now_ms);
            if elapsed > self.progress.elapsed {
                self.progress.elapsed = elapsed;
            }
        }

        let changed = match stream {
            LogStream::Stdout => self.handle_stdout(&line.text),
            LogStream::Stderr => self.handle_stderr(&line.text, now_ms),
        };
        if changed {
            self.seq = self.seq.saturating_add(1);
        }
        (line, changed)
    }

    pub fn seq(&self) -> u64 {
        self.seq
    }

    pub fn is_finished(&self) -> bool {
        self.finished
            || self.summary.is_some()
            || self.finished_ms.is_some()
            || self.progress.current == Some(PrewarmPhase::Finishing)
    }

    pub fn progress(&self) -> &PrewarmProgress {
        &self.progress
    }

    pub fn set_v3_store_identity(&mut self, id: crate::model::StoreIdentity) {
        self.progress.v3_store_identity = Some(id);
    }

    pub fn summary(&self) -> Option<&PrewarmSummary> {
        self.summary.as_ref()
    }

    fn apply_failed_summary_counts(&mut self, summary: &PrewarmSummary) {
        let groups = [
            &summary.compute,
            &summary.pre_rast,
            &summary.frag,
            &summary.drawn,
        ];
        let mut prepared = 0u64;
        for (phase, group) in self.progress.phases.iter_mut().zip(groups) {
            if phase.total == 0 {
                phase.total = group.total;
            }
            let succeeded = group
                .compiled
                .saturating_add(group.aliased)
                .saturating_add(group.skipped)
                .min(phase.total);
            prepared = prepared.saturating_add(succeeded);
            phase.done = phase.done.max(succeeded).min(phase.total);
        }
        self.progress.prepared = Some(prepared);
    }

    fn handle_stdout(&mut self, text: &str) -> bool {
        if let Some((dir, prov)) = parse_pipelines_line(text) {
            self.progress.pipelines_line = Some((dir, prov));
            return true;
        }
        if let Some(mut summary) = parse_summary_line(text) {
            if self.finished_ms.is_some() {
                summary.ms = self.finished_ms;
            }
            if summary.failed == 0 {
                let totals = [
                    summary.compute.total,
                    summary.pre_rast.total,
                    summary.frag.total,
                    summary.drawn.total,
                ];
                for ((phase, bytes), total) in self
                    .progress
                    .phases
                    .iter_mut()
                    .zip(self.progress.phase_bytes.iter_mut())
                    .zip(totals)
                {
                    if phase.total == 0 {
                        phase.total = total;
                    }
                    phase.done = phase.total;
                    bytes.done = bytes.total;
                }
                self.progress.drawn_mono.done = self.progress.drawn_mono.total;
                let inferred_seal = self.progress.phases[3]
                    .total
                    .saturating_sub(self.progress.drawn_mono.total);
                self.progress.drawn_seal.total = self.progress.drawn_seal.total.max(inferred_seal);
                self.progress.drawn_seal.done = self.progress.drawn_seal.total;
                self.progress.drawn_seal_bytes.done = self.progress.drawn_seal_bytes.total;
            } else {
                self.apply_failed_summary_counts(&summary);
            }
            self.finished = true;
            self.progress.scheduled = true;
            self.progress.resolve.done = self.progress.resolve.total;
            self.progress.resolve_bytes.done = self.progress.resolve_bytes.total;
            self.progress.current = Some(PrewarmPhase::Finishing);
            if self.progress.pipelines_line.is_none() {
                self.progress.pipelines_line =
                    Some((summary.pipelines_dir.clone(), summary.provenance.clone()));
            }
            self.summary = Some(summary);
            return true;
        }
        false
    }

    fn handle_resolve_progress(&mut self, fields: &[(String, String)], now_ms: u64) -> bool {
        if self
            .progress
            .current
            .is_some_and(|cur| phase_rank(cur) > phase_rank(PrewarmPhase::ResolveShaders))
        {
            return false;
        }
        let (Some(done), Some(total)) = (field_u64(fields, "done"), field_u64(fields, "total")) else {
            return false;
        };
        let slot = &mut self.progress.resolve;
        if self.progress.current == Some(PrewarmPhase::ResolveShaders) && done < slot.done {
            return false;
        }
        slot.total = total.max(done);
        slot.done = done.max(slot.done).min(slot.total);
        if let (Some(done_bytes), Some(total_bytes)) = (
            field_u64(fields, "done_bytes"),
            field_u64(fields, "total_bytes"),
        ) {
            let bslot = &mut self.progress.resolve_bytes;
            bslot.total = total_bytes.max(done_bytes).max(bslot.total);
            bslot.done = done_bytes.max(bslot.done).min(bslot.total);
        }
        if slot.total > 0 && slot.done >= slot.total {
            self.progress.resolve_bytes.done = self.progress.resolve_bytes.total;
        }
        self.progress.current = Some(PrewarmPhase::ResolveShaders);
        if now_ms == 0 {
            let elapsed = Duration::from_millis(field_u64(fields, "elapsed_ms").unwrap_or(0));
            self.progress.elapsed = self.progress.elapsed.max(elapsed);
            self.last_sample_ms = self.last_sample_ms.max(elapsed.as_millis() as u64);
        }
        true
    }

    fn handle_stderr(&mut self, text: &str, now_ms: u64) -> bool {
        if text.contains("opened Vulkan pipeline binary store") {
            let fields = fields_after(text, "opened Vulkan pipeline binary store");
            if let Some(dir) = field_str(&fields, "dir")
                && !dir.is_empty()
            {
                let path = PathBuf::from(dir);
                if is_temp_shard_store_dir(&path) {
                    return false;
                }
                self.progress.v3_store_dir = Some(path);
                return true;
            }
            return false;
        }

        if text.contains("prepare-pipelines: scheduled") {
            let fields = fields_after(text, "prepare-pipelines: scheduled");
            let parsed_scope = parse_scope_field(&fields);
            if self.is_finished() {
                if self.progress.realized_scope.is_none()
                    && let Some(scope) = parsed_scope
                {
                    self.progress.realized_scope = Some(scope);
                    return true;
                }
                return false;
            }
            if let Some(scope) = parsed_scope {
                self.progress.realized_scope = Some(scope);
            }
            if let Some(v) = field_u64(&fields, "compute") {
                self.progress.phases[0].total = v.max(self.progress.phases[0].done);
            }
            if let Some(v) = field_u64(&fields, "pre_rast") {
                self.progress.phases[1].total = v.max(self.progress.phases[1].done);
            }
            if let Some(v) = field_u64(&fields, "frag") {
                self.progress.phases[2].total = v.max(self.progress.phases[2].done);
            }
            if let Some(v) = field_u64(&fields, "drawn") {
                self.progress.phases[3].total = v.max(self.progress.phases[3].done);
            }
            if let Some(v) = field_u64(&fields, "drawn_mono") {
                self.progress.drawn_mono.total = v.max(self.progress.drawn_mono.done);
            }
            self.progress.scheduled = true;
            self.progress.resolve.done = self.progress.resolve.total;
            self.progress.resolve_bytes.done = self.progress.resolve_bytes.total;
            if self
                .progress
                .current
                .is_none_or(|cur| phase_rank(cur) < phase_rank(PrewarmPhase::Compute))
            {
                let first_with_work = self
                    .progress
                    .phases
                    .iter()
                    .position(|p| p.total > 0)
                    .map_or(PrewarmPhase::Compute, |idx| PrewarmPhase::COMPILE[idx]);
                self.progress.current = Some(first_with_work);
            }
            return true;
        }

        if text.contains("prepare-pipelines: progress") {
            if self.is_finished() {
                return false;
            }
            let fields = fields_after(text, "prepare-pipelines: progress");
            let Some(phase_name) = field_str(&fields, "phase") else {
                return false;
            };
            if PrewarmPhase::ResolveShaders.engine_name() == Some(phase_name) {
                return self.handle_resolve_progress(&fields, now_ms);
            }
            let Some((phase_idx, phase)) = phase_by_engine_name(phase_name) else {
                return false;
            };
            if self
                .progress
                .current
                .is_some_and(|cur| phase_rank(phase) < phase_rank(cur))
            {
                return false;
            }
            let done_field = field_u64(&fields, "done");
            let is_gpl_seal = phase_name == "drawn-gpl-seal";
            let is_drawn_mono = phase_idx == 3 && !is_gpl_seal;
            if is_drawn_mono {
                if self.progress.drawn_seal.total > 0 {
                    return false;
                }
                if self.progress.current == Some(phase)
                    && done_field.is_some_and(|d| d < self.progress.drawn_mono.done)
                {
                    return false;
                }
            } else if is_gpl_seal {
                if self.progress.current == Some(phase)
                    && done_field.is_some_and(|d| d < self.progress.drawn_seal.done)
                {
                    return false;
                }
            } else if self.progress.current == Some(phase)
                && done_field.is_some_and(|d| d < self.progress.phases[phase_idx].done)
            {
                return false;
            }
            self.progress.resolve.done = self.progress.resolve.total;
            self.progress.resolve_bytes.done = self.progress.resolve_bytes.total;
            for (earlier, earlier_bytes) in self.progress.phases[..phase_idx]
                .iter_mut()
                .zip(self.progress.phase_bytes[..phase_idx].iter_mut())
            {
                earlier.done = earlier.total;
                earlier_bytes.done = earlier_bytes.total;
            }
            if is_drawn_mono {
                if let Some(total) = field_u64(&fields, "total") {
                    self.progress.drawn_mono.total = total.max(self.progress.drawn_mono.done);
                }
                if let Some(done) = done_field {
                    self.progress.drawn_mono.done = self.progress.drawn_mono.done.max(done);
                    if self.progress.drawn_mono.total < self.progress.drawn_mono.done {
                        self.progress.drawn_mono.total = self.progress.drawn_mono.done;
                    }
                }
                if let (Some(done_bytes), Some(total_bytes)) = (
                    field_u64(&fields, "done_bytes"),
                    field_u64(&fields, "total_bytes"),
                ) {
                    let bslot = &mut self.progress.phase_bytes[3];
                    bslot.total = total_bytes.max(done_bytes).max(bslot.total);
                    bslot.done = done_bytes.max(bslot.done).min(bslot.total);
                }
                if self.progress.drawn_mono.total > 0
                    && self.progress.drawn_mono.done >= self.progress.drawn_mono.total
                {
                    self.progress.phase_bytes[3].done = self.progress.phase_bytes[3].total;
                }
                let combined_total = self
                    .progress
                    .drawn_mono
                    .total
                    .saturating_add(self.progress.drawn_seal.total);
                self.progress.phases[3].total = self.progress.phases[3].total.max(combined_total);
                let combined_done = self
                    .progress
                    .drawn_mono
                    .done
                    .saturating_add(self.progress.drawn_seal.done);
                self.progress.phases[3].done = self
                    .progress
                    .phases[3]
                    .done
                    .max(combined_done)
                    .min(self.progress.phases[3].total);
            } else if is_gpl_seal {
                if self.progress.drawn_mono.total > 0 {
                    self.progress.drawn_mono.done = self.progress.drawn_mono.total;
                    self.progress.phase_bytes[3].done = self.progress.phase_bytes[3].total;
                }
                if let Some(total) = field_u64(&fields, "total") {
                    self.progress.drawn_seal.total = total.max(self.progress.drawn_seal.done);
                }
                if let Some(done) = done_field {
                    self.progress.drawn_seal.done = self.progress.drawn_seal.done.max(done);
                    if self.progress.drawn_seal.total < self.progress.drawn_seal.done {
                        self.progress.drawn_seal.total = self.progress.drawn_seal.done;
                    }
                }
                if let (Some(done_bytes), Some(total_bytes)) = (
                    field_u64(&fields, "done_bytes"),
                    field_u64(&fields, "total_bytes"),
                ) {
                    let bslot = &mut self.progress.drawn_seal_bytes;
                    bslot.total = total_bytes.max(done_bytes).max(bslot.total);
                    bslot.done = done_bytes.max(bslot.done).min(bslot.total);
                }
                if self.progress.drawn_seal.total > 0
                    && self.progress.drawn_seal.done >= self.progress.drawn_seal.total
                {
                    self.progress.drawn_seal_bytes.done = self.progress.drawn_seal_bytes.total;
                }
                let combined_total = self
                    .progress
                    .drawn_mono
                    .total
                    .saturating_add(self.progress.drawn_seal.total);
                self.progress.phases[3].total = self.progress.phases[3].total.max(combined_total);
                let combined_done = self
                    .progress
                    .drawn_mono
                    .done
                    .saturating_add(self.progress.drawn_seal.done);
                self.progress.phases[3].done = self
                    .progress
                    .phases[3]
                    .done
                    .max(combined_done)
                    .min(self.progress.phases[3].total);
            } else {
                if let Some(total) = field_u64(&fields, "total") {
                    let slot = &mut self.progress.phases[phase_idx];
                    slot.total = total.max(slot.done);
                }
                if let Some(done) = done_field {
                    let slot = &mut self.progress.phases[phase_idx];
                    slot.done = slot.done.max(done);
                    if slot.total < slot.done {
                        slot.total = slot.done;
                    }
                }
                if let (Some(done_bytes), Some(total_bytes)) = (
                    field_u64(&fields, "done_bytes"),
                    field_u64(&fields, "total_bytes"),
                ) {
                    let bslot = &mut self.progress.phase_bytes[phase_idx];
                    bslot.total = total_bytes.max(done_bytes).max(bslot.total);
                    bslot.done = done_bytes.max(bslot.done).min(bslot.total);
                }
                if self.progress.phases[phase_idx].total > 0
                    && self.progress.phases[phase_idx].done >= self.progress.phases[phase_idx].total
                {
                    self.progress.phase_bytes[phase_idx].done =
                        self.progress.phase_bytes[phase_idx].total;
                }
            }
            self.progress.scheduled = true;
            self.progress.current = Some(phase);

            let elapsed_ms = field_u64(&fields, "elapsed_ms").unwrap_or(0);
            let subphase_idx = if is_gpl_seal { 4 } else { phase_idx };
            let phase_changed = self.last_progress_phase != Some(subphase_idx);
            let sample_ms = if now_ms > 0 {
                now_ms
            } else {
                if phase_changed {
                    self.phase_time_base_ms = self.last_sample_ms;
                }
                self.phase_time_base_ms.saturating_add(elapsed_ms)
            };
            self.last_progress_phase = Some(subphase_idx);
            self.last_sample_ms = self.last_sample_ms.max(sample_ms);
            if now_ms == 0 && sample_ms > 0 {
                let elapsed = Duration::from_millis(sample_ms);
                if elapsed > self.progress.elapsed {
                    self.progress.elapsed = elapsed;
                }
            }
            return true;
        }

        if text.contains("prepare-pipelines: item panicked; continuing") {
            self.progress.panicked_items += 1;
            return true;
        }

        if text.contains("prepare-pipelines: finished") {
            let fields = fields_after(text, "prepare-pipelines: finished");
            let ms = field_u64(&fields, "ms");
            if let Some(scope) = parse_scope_field(&fields) {
                self.progress.realized_scope = Some(scope);
            }
            self.finished = true;
            self.finished_ms = ms;
            if let Some(summary) = self.summary.as_mut() {
                summary.ms = ms;
            }
            self.progress.current = Some(PrewarmPhase::Finishing);
            return true;
        }

        false
    }
}

fn phase_rank(phase: PrewarmPhase) -> u8 {
    match phase {
        PrewarmPhase::Loading => 0,
        PrewarmPhase::ResolveShaders => 1,
        PrewarmPhase::Compute => 2,
        PrewarmPhase::PreRast => 3,
        PrewarmPhase::Frag => 4,
        PrewarmPhase::DrawnMonolithic => 5,
        PrewarmPhase::Finishing => 6,
    }
}

pub fn is_temp_shard_store_dir(path: &Path) -> bool {
    const PREFIX: &str = ".prepare-shards-";
    path.components()
        .any(|c| c.as_os_str().to_string_lossy().starts_with(PREFIX))
        || path
            .to_string_lossy()
            .split(['/', '\\'])
            .any(|c| c.starts_with(PREFIX))
}

fn phase_by_engine_name(name: &str) -> Option<(usize, PrewarmPhase)> {
    if name == "drawn-gpl-seal" {
        return Some((3, PrewarmPhase::DrawnMonolithic));
    }
    PrewarmPhase::COMPILE
        .iter()
        .copied()
        .enumerate()
        .find(|(_, p)| p.engine_name() == Some(name))
}

fn field_str<'a>(fields: &'a [(String, String)], key: &str) -> Option<&'a str> {
    fields
        .iter()
        .rev()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

fn field_u64(fields: &[(String, String)], key: &str) -> Option<u64> {
    field_str(fields, key)?.parse::<u64>().ok()
}

fn parse_scope_field(fields: &[(String, String)]) -> Option<PipelineScope> {
    let raw = field_str(fields, "scope")?.trim().trim_matches('"').trim();
    if raw.eq_ignore_ascii_case("full") {
        Some(PipelineScope::Full)
    } else if raw.eq_ignore_ascii_case("bounded") {
        Some(PipelineScope::Bounded)
    } else {
        None
    }
}

pub fn strip_ansi(s: &str) -> Cow<'_, str> {
    let bytes = s.as_bytes();
    if !bytes.contains(&0x1B) {
        return Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    let mut seg_start = 0;
    while i < bytes.len() {
        if bytes[i] != 0x1B {
            i += 1;
            continue;
        }
        out.push_str(&s[seg_start..i]);
        i += 1;
        if i >= bytes.len() {
            seg_start = i;
            break;
        }
        match bytes[i] {
            b'[' => {
                i += 1;
                while i < bytes.len() && !(0x40..=0x7E).contains(&bytes[i]) {
                    i += 1;
                }
                if i < bytes.len() {
                    i += 1;
                }
            }
            b']' => {
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == 0x07 {
                        i += 1;
                        break;
                    }
                    if bytes[i] == 0x1B && i + 1 < bytes.len() && bytes[i + 1] == b'\\' {
                        i += 2;
                        break;
                    }
                    i += 1;
                }
            }
            b'(' | b')' | b'*' | b'+' => {
                i = (i + 2).min(bytes.len());
            }
            _ => {
                i += 1;
            }
        }
        seg_start = i;
    }
    if seg_start < bytes.len() {
        out.push_str(&s[seg_start..]);
    }
    Cow::Owned(out)
}

pub fn level_of(line: &str) -> LogLevel {
    let end = line
        .char_indices()
        .nth(48)
        .map_or(line.len(), |(idx, _)| idx);
    let head = &line[..end];
    if head.contains(" ERROR ") || head.starts_with("ERROR ") {
        LogLevel::Error
    } else if head.contains(" WARN ") || head.starts_with("WARN ") {
        LogLevel::Warn
    } else if head.contains(" INFO ") || head.starts_with("INFO ") {
        LogLevel::Info
    } else if head.contains(" DEBUG ")
        || head.starts_with("DEBUG ")
        || head.contains(" TRACE ")
        || head.starts_with("TRACE ")
    {
        LogLevel::Debug
    } else {
        LogLevel::Plain
    }
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-')
}

fn starts_with_key_eq(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.is_empty() || !is_ident_start(bytes[0]) {
        return None;
    }
    let mut i = 1;
    while i < bytes.len() && is_ident_char(bytes[i]) {
        i += 1;
    }
    (i < bytes.len() && bytes[i] == b'=').then_some(i)
}

pub fn fields_after(line: &str, message: &str) -> Vec<(String, String)> {
    let Some(pos) = line.find(message) else {
        return Vec::new();
    };
    let mut rest = line[pos + message.len()..].trim_start();
    let mut out = Vec::new();
    while !rest.is_empty() {
        let Some(eq_idx) = starts_with_key_eq(rest) else {
            break;
        };
        let key = rest[..eq_idx].to_owned();
        rest = &rest[eq_idx + 1..];
        if let Some(after_quote) = rest.strip_prefix('"') {
            let mut val = String::new();
            let mut chars = after_quote.char_indices();
            let mut consumed = after_quote.len();
            while let Some((idx, ch)) = chars.next() {
                if ch == '\\' {
                    if let Some((_, next_ch)) = chars.next() {
                        match next_ch {
                            'n' => val.push('\n'),
                            'r' => val.push('\r'),
                            't' => val.push('\t'),
                            '"' => val.push('"'),
                            '\\' => val.push('\\'),
                            other => {
                                val.push('\\');
                                val.push(other);
                            }
                        }
                    } else {
                        val.push('\\');
                    }
                } else if ch == '"' {
                    consumed = idx + 1;
                    break;
                } else {
                    val.push(ch);
                }
            }
            out.push((key, val));
            rest = after_quote[consumed..].trim_start();
        } else {
            let bytes = rest.as_bytes();
            let mut split_at = None;
            let mut next_start = rest.len();
            let mut i = 0;
            while i < bytes.len() {
                if bytes[i].is_ascii_whitespace() {
                    let mut j = i + 1;
                    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if j < bytes.len() && starts_with_key_eq(&rest[j..]).is_some() {
                        split_at = Some(i);
                        next_start = j;
                        break;
                    }
                    i = j;
                } else {
                    i += 1;
                }
            }
            let raw_val = match split_at {
                Some(idx) => &rest[..idx],
                None => rest,
            };
            out.push((key, raw_val.trim_end().to_owned()));
            rest = &rest[next_start..];
        }
    }
    out
}

fn parse_pipelines_line(line: &str) -> Option<(PathBuf, String)> {
    let trimmed = line.trim();
    let after_kw = trimmed.strip_prefix("pipelines")?;
    if !after_kw.starts_with(char::is_whitespace) {
        return None;
    }
    let rest = after_kw.trim_start().strip_prefix("kept in ")?;
    let body = rest.strip_suffix(')')?;
    let (dir, prov) = body.rsplit_once(" (from ")?;
    if dir.is_empty() || prov.is_empty() {
        return None;
    }
    Some((PathBuf::from(dir), prov.to_owned()))
}

fn parse_phase_group<'a>(s: &'a str, label: &str) -> Option<(PhaseCounts, &'a str)> {
    let s = s.strip_prefix(label)?.strip_prefix(' ')?;
    let (total_s, s) = s.split_once(" (")?;
    let (compiled_s, s) = s.split_once(" compiled, ")?;
    let (persisted_s, s) = s.split_once(" persisted, ")?;
    let (aliased_s, s) = s.split_once(" aliased, ")?;
    let (skipped_s, s) = s.split_once(" skipped), ")?;
    let counts = PhaseCounts {
        total: total_s.parse().ok()?,
        compiled: compiled_s.parse().ok()?,
        persisted: persisted_s.parse().ok()?,
        aliased: aliased_s.parse().ok()?,
        skipped: skipped_s.parse().ok()?,
    };
    Some((counts, s))
}

pub fn parse_summary_line(line: &str) -> Option<PrewarmSummary> {
    let clean = strip_ansi(line.trim());
    let rest = clean.strip_prefix("prepare-pipelines: ")?;
    let (compute, rest) = parse_phase_group(rest, "compute")?;
    let (pre_rast, rest) = parse_phase_group(rest, "pre-rast")?;
    let (frag, rest) = parse_phase_group(rest, "frag")?;
    let (stage_libs, rest) = parse_phase_group(rest, "stage libs")?;
    let (drawn, rest) = parse_phase_group(rest, "drawn monolithic")?;
    let rest = rest.strip_prefix("failed ")?;
    let (failed_s, tail) = rest.split_once(", pipelines ")?;
    let failed = failed_s.parse::<u64>().ok()?;
    let body = tail.strip_suffix(')')?;
    let (dir, prov) = body.rsplit_once(" (from ")?;
    if dir.is_empty() || prov.is_empty() {
        return None;
    }
    Some(PrewarmSummary {
        compute,
        pre_rast,
        frag,
        stage_libs,
        drawn,
        failed,
        pipelines_dir: PathBuf::from(dir),
        provenance: prov.to_owned(),
        ms: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::PhaseProgress;

    // format inferred from crates/vesuvite-gpu/src/pipeline/prepare.rs:294
    #[test]
    fn progress_line_with_timestamp_level_target() {
        let mut parser = PrewarmParser::new();
        let sched = "2026-12-10T12:00:00.100000Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: scheduled compute=10 pre_rast=20 frag=30 stage_libs=50 drawn=5 eds3_depth_clip=true eds3_polygon_mode=true";
        let (line, changed) = parser.feed(LogStream::Stderr, sched, 1000);
        assert_eq!(line.level, LogLevel::Info);
        assert!(changed);

        let prog = "2026-12-10T12:00:02.100000Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: progress phase=\"compute\" done=4 total=10 elapsed_ms=2000";
        let (line2, changed2) = parser.feed(LogStream::Stderr, prog, 3000);
        assert_eq!(line2.level, LogLevel::Info);
        assert!(changed2);
        assert_eq!(parser.progress().current, Some(PrewarmPhase::Compute));
        assert_eq!(parser.progress().phases[0].done, 4);
        assert_eq!(parser.progress().phases[0].total, 10);
        assert_eq!(parser.progress().done_total(), (4, 65));
    }

    // format inferred from crates/vesuvite-gpu/src/pipeline/prepare.rs:611-620
    #[test]
    fn scheduled_sets_totals() {
        let mut parser = PrewarmParser::new();
        let line = "2026-12-10T12:00:00Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: scheduled compute=12 pre_rast=34 frag=56 stage_libs=90 drawn=7";
        let (_, changed) = parser.feed(LogStream::Stderr, line, 500);
        assert!(changed);
        let p = parser.progress();
        assert!(p.scheduled);
        assert_eq!(p.current, Some(PrewarmPhase::Compute));
        assert_eq!(p.phases[0].total, 12);
        assert_eq!(p.phases[1].total, 34);
        assert_eq!(p.phases[2].total, 56);
        assert_eq!(p.phases[3].total, 7);
        assert_eq!(p.done_total(), (0, 109));
    }

    #[test]
    fn progress_marks_earlier_phases_complete() {
        let mut parser = PrewarmParser::new();
        parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:00Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: scheduled compute=10 pre_rast=20 frag=30 drawn=5",
            1000,
        );
        parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:02Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: progress phase=\"frag\" done=15 total=30 elapsed_ms=2000",
            3000,
        );
        let p = parser.progress();
        assert_eq!(p.phases[0].done, 10);
        assert_eq!(p.phases[1].done, 20);
        assert_eq!(p.phases[2].done, 15);
        assert_eq!(p.phases[3].done, 0);
        assert_eq!(p.current, Some(PrewarmPhase::Frag));
        assert_eq!(p.done_total(), (45, 65));
    }

    #[test]
    fn quoted_and_unquoted_fields() {
        let line = "2026-12-10T12:00:00Z  INFO target: msg phase=\"pre-rast\" note=\"a \\\"b\\\" c\" done=5 total=10";
        let fields = fields_after(line, "msg");
        assert_eq!(
            fields,
            vec![
                ("phase".to_owned(), "pre-rast".to_owned()),
                ("note".to_owned(), "a \"b\" c".to_owned()),
                ("done".to_owned(), "5".to_owned()),
                ("total".to_owned(), "10".to_owned()),
            ]
        );
    }

    // format inferred from crates/vesuvite-gpu-vk/src/pipeline/api.rs:638-643
    #[test]
    fn store_dir_with_spaces() {
        let mut parser = PrewarmParser::new();
        let line = "2026-12-10T12:00:00Z  INFO vesuvite_gpu_vk::pipeline::api: opened Vulkan pipeline binary store dir=/home/alex/My Cache/pipeline-binaries/0123456789abcdef compressed=false internal_cache_disabled=true";
        let (_, changed) = parser.feed(LogStream::Stderr, line, 100);
        assert!(changed);
        assert_eq!(
            parser.progress().v3_store_dir,
            Some(PathBuf::from(
                "/home/alex/My Cache/pipeline-binaries/0123456789abcdef"
            ))
        );
    }

    // format inferred from crates/vesuvite-gpu/src/pipeline/prepare.rs:278-284
    #[test]
    fn panicked_items_counted() {
        let mut parser = PrewarmParser::new();
        let line = "2026-12-10T12:00:01Z ERROR vesuvite_gpu::pipeline::prepare: prepare-pipelines: item panicked; continuing phase=\"frag\" idx=3 total=20 panic=\"boom\"";
        let (log, changed) = parser.feed(LogStream::Stderr, line, 1000);
        assert_eq!(log.level, LogLevel::Error);
        assert!(changed);
        assert_eq!(parser.progress().panicked_items, 1);
        parser.feed(LogStream::Stderr, line, 1100);
        assert_eq!(parser.progress().panicked_items, 2);
    }

    // format inferred from apps/vesuvite/src/translate/prepare.rs:34-66
    #[test]
    fn summary_line_parses_all_groups_and_path_with_spaces_and_parens_in_provenance() {
        let line = "prepare-pipelines: compute 4 (2 compiled, 1 persisted, 1 aliased, 1 skipped), pre-rast 3 (1 compiled, 1 persisted, 1 aliased, 1 skipped), frag 2 (1 compiled, 1 persisted, 0 aliased, 1 skipped), stage libs 5 (2 compiled, 2 persisted, 1 aliased, 2 skipped), drawn monolithic 1 (1 compiled, 1 persisted, 0 aliased, 0 skipped), failed 2, pipelines C:\\Program Files (x86)\\Vesuvite Cache\\pipelines (from pipeline_cache_dir in C:\\Users\\Test (Dev)\\settings.ini)";
        let summary = parse_summary_line(line).expect("summary parses");
        assert_eq!(
            summary.compute,
            PhaseCounts {
                total: 4,
                compiled: 2,
                persisted: 1,
                aliased: 1,
                skipped: 1
            }
        );
        assert_eq!(
            summary.pre_rast,
            PhaseCounts {
                total: 3,
                compiled: 1,
                persisted: 1,
                aliased: 1,
                skipped: 1
            }
        );
        assert_eq!(
            summary.frag,
            PhaseCounts {
                total: 2,
                compiled: 1,
                persisted: 1,
                aliased: 0,
                skipped: 1
            }
        );
        assert_eq!(
            summary.stage_libs,
            PhaseCounts {
                total: 5,
                compiled: 2,
                persisted: 2,
                aliased: 1,
                skipped: 2
            }
        );
        assert_eq!(
            summary.drawn,
            PhaseCounts {
                total: 1,
                compiled: 1,
                persisted: 1,
                aliased: 0,
                skipped: 0
            }
        );
        assert_eq!(summary.failed, 2);
        assert_eq!(
            summary.pipelines_dir,
            PathBuf::from(r"C:\Program Files (x86)\Vesuvite Cache\pipelines")
        );
        assert_eq!(
            summary.provenance,
            r"pipeline_cache_dir in C:\Users\Test (Dev)\settings.ini"
        );

        let mut parser = PrewarmParser::new();
        parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:10Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: finished failed=2 ms=9876",
            9876,
        );
        parser.feed(LogStream::Stdout, line, 9880);
        assert_eq!(parser.summary().and_then(|s| s.ms), Some(9876));
        assert_eq!(parser.progress().current, Some(PrewarmPhase::Finishing));
    }

    // format inferred from apps/vesuvite/src/vk_startup.rs:164-170
    #[test]
    fn pipelines_line_parses_from_settings_provenance() {
        let mut parser = PrewarmParser::new();
        let line = "pipelines      kept in /tmp/my pso (v3) (from pipeline_cache_dir in /tmp/data/CAFE1234/settings.ini)";
        let (log, changed) = parser.feed(LogStream::Stdout, line, 50);
        assert_eq!(log.level, LogLevel::Plain);
        assert!(changed);
        assert_eq!(
            parser.progress().pipelines_line,
            Some((
                PathBuf::from("/tmp/my pso (v3)"),
                "pipeline_cache_dir in /tmp/data/CAFE1234/settings.ini".to_owned()
            ))
        );
    }

    #[test]
    fn fraction_none_before_scheduled() {
        let parser = PrewarmParser::new();
        assert_eq!(parser.progress().fraction(), None);
        assert_eq!(parser.progress().percent(), None);
    }

    fn feed_progress(parser: &mut PrewarmParser, phase: &str, done: u64, total: u64, t: u64) {
        let line = format!(
            "2026-12-10T12:00:00Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: progress phase=\"{phase}\" done={done} total={total} elapsed_ms={t}"
        );
        parser.feed(LogStream::Stderr, &line, t);
    }

    #[test]
    fn progress_has_no_eta_and_elapsed_is_monotonic() {
        let mut parser = PrewarmParser::new();
        parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:00Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: scheduled compute=100 pre_rast=50 frag=50 drawn=10",
            1000,
        );
        let mut last_elapsed = parser.progress().elapsed;
        for i in 1..=12u64 {
            feed_progress(&mut parser, "compute", i * 8, 100, 1000 + i * 5_000);
            let elapsed = parser.progress().elapsed;
            assert!(elapsed >= last_elapsed, "elapsed regressed at i={i}");
            last_elapsed = elapsed;
        }
        feed_progress(&mut parser, "pre-rast", 1, 50, 1000 + 13 * 5_000);
        assert_eq!(parser.progress().current, Some(PrewarmPhase::PreRast));
        assert!(parser.progress().elapsed >= last_elapsed);
        assert_eq!(
            parser.progress().elapsed,
            Duration::from_millis(1000 + 13 * 5_000)
        );
    }

    #[test]
    fn weighted_fraction_edge_cases() {
        let mut p = PrewarmProgress::default();
        assert_eq!(p.fraction(), None);
        assert_eq!(p.percent(), None);

        p.scheduled = true;
        assert_eq!(p.percent(), None);

        p.phases[0].total = 1_000;
        p.phases[0].done = 10;
        assert_eq!(p.percent(), Some(1));
        p.phases[0].done = 500;
        assert_eq!(p.percent(), Some(50));
        p.phases[0].done = 2_000;
        assert_eq!(p.percent(), Some(100));
        assert_eq!(p.fraction(), Some(1.0));
    }

    #[test]
    fn scheduled_without_compute_starts_on_graphics() {
        let mut parser = PrewarmParser::new();
        parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:00Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: scheduled compute=0 pre_rast=34 frag=56 drawn=7",
            500,
        );
        assert_eq!(parser.progress().current, Some(PrewarmPhase::PreRast));

        let mut empty = PrewarmParser::new();
        empty.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:00Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: scheduled compute=0 pre_rast=0 frag=0 drawn=0",
            500,
        );
        assert_eq!(empty.progress().current, Some(PrewarmPhase::Compute));
    }

    #[test]
    fn ansi_is_stripped() {
        let plain = "no escapes here";
        assert!(matches!(strip_ansi(plain), Cow::Borrowed(_)));
        let colored =
            "\x1b[2m2026-12-10T12:00:00Z\x1b[0m \x1b[32m INFO\x1b[0m vesuvite: \x1b]0;title\x07hello";
        assert_eq!(
            strip_ansi(colored),
            "2026-12-10T12:00:00Z  INFO vesuvite: hello"
        );
    }

    #[test]
    fn unknown_lines_pass_through_as_plain() {
        let mut parser = PrewarmParser::new();
        let (log, changed) = parser.feed(LogStream::Stderr, "some random line", 10);
        assert_eq!(log.level, LogLevel::Plain);
        assert_eq!(log.text, "some random line");
        assert!(!changed);
    }

    #[test]
    fn full_multiphase_flow_and_summary_before_finished() {
        let mut parser = PrewarmParser::new();
        let (_, c0) = parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:00Z  INFO vesuvite_gpu_vk::instance: selected Vulkan physical device device=RTX 4090 vendor=0x10de",
            100,
        );
        assert!(!c0);
        parser.feed(
            LogStream::Stdout,
            "pipelines      kept in /tmp/pso (from default)",
            120,
        );
        parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:01Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: scheduled compute=2 pre_rast=2 frag=2 stage_libs=4 drawn=4",
            1000,
        );
        parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:03Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: progress phase=\"compute\" done=1 total=2 elapsed_ms=2000",
            3000,
        );
        let f1 = parser.progress().fraction().unwrap();
        parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:05Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: progress phase=\"drawn-monolithic\" done=2 total=4 elapsed_ms=2000",
            5000,
        );
        let f2 = parser.progress().fraction().unwrap();
        assert!(f2 > f1);
        assert_eq!(parser.progress().done_total(), (8, 10));

        let summary_line = "prepare-pipelines: compute 2 (2 compiled, 2 persisted, 0 aliased, 0 skipped), pre-rast 2 (2 compiled, 2 persisted, 0 aliased, 0 skipped), frag 2 (2 compiled, 2 persisted, 0 aliased, 0 skipped), stage libs 4 (4 compiled, 4 persisted, 0 aliased, 0 skipped), drawn monolithic 4 (4 compiled, 4 persisted, 0 aliased, 0 skipped), failed 0, pipelines /tmp/pso (from default)";
        parser.feed(LogStream::Stdout, summary_line, 6000);
        parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:06Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: finished failed=0 ms=6010",
            6010,
        );
        assert_eq!(parser.progress().done_total(), (10, 10));
        assert_eq!(parser.summary().and_then(|s| s.ms), Some(6010));
    }

    #[test]
    fn failed_summary_does_not_force_phases_to_complete() {
        let mut parser = PrewarmParser::new();
        parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:01Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: scheduled compute=4 pre_rast=2 frag=2 stage_libs=4 drawn=4",
            1000,
        );
        parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:03Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: progress phase=\"compute\" done=3 total=4 elapsed_ms=2000",
            3000,
        );
        let summary_line = "prepare-pipelines: compute 4 (3 compiled, 3 persisted, 0 aliased, 0 skipped), pre-rast 2 (0 compiled, 0 persisted, 0 aliased, 0 skipped), frag 2 (0 compiled, 0 persisted, 0 aliased, 0 skipped), stage libs 4 (0 compiled, 0 persisted, 0 aliased, 0 skipped), drawn monolithic 4 (0 compiled, 0 persisted, 0 aliased, 0 skipped), failed 3, pipelines /tmp/pso (from default)";
        parser.feed(LogStream::Stdout, summary_line, 4000);
        assert!(parser.is_finished());
        let (done, total) = parser.progress().done_total();
        assert_eq!(total, 12);
        assert!(done < total, "done={done} total={total}");
        assert_eq!(done, 3);
        assert_ne!(parser.progress().fraction(), Some(1.0));
    }

    #[test]
    fn failed_summary_never_lowers_percent_and_prepared_counts_successes() {
        let mut parser = PrewarmParser::new();
        parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:01Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: scheduled compute=2 pre_rast=2 frag=2 drawn=2",
            1000,
        );
        for phase in ["compute", "pre-rast", "frag", "drawn-monolithic"] {
            feed_progress(&mut parser, phase, 2, 2, 3000);
        }
        let before = parser.progress().percent();
        assert_eq!(before, Some(100));
        let summary_line = "prepare-pipelines: compute 2 (2 compiled, 2 persisted, 0 aliased, 0 skipped), pre-rast 2 (2 compiled, 2 persisted, 0 aliased, 0 skipped), frag 2 (2 compiled, 2 persisted, 0 aliased, 0 skipped), stage libs 4 (4 compiled, 4 persisted, 0 aliased, 0 skipped), drawn monolithic 2 (1 compiled, 1 persisted, 0 aliased, 0 skipped), failed 1, pipelines /tmp/pso (from default)";
        parser.feed(LogStream::Stdout, summary_line, 4000);
        assert_eq!(parser.progress().percent(), before);
        assert_eq!(parser.progress().done_total(), (8, 8));
        assert_eq!(parser.progress().prepared_total(), (7, 8));
    }

    #[test]
    fn failed_summary_does_not_cap_attempted_done_when_every_phase_reported_complete() {
        let mut parser = PrewarmParser::new();
        parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:01Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: scheduled compute=2 pre_rast=2 frag=2 drawn=2",
            1000,
        );
        for phase in ["compute", "pre-rast", "frag", "drawn-monolithic"] {
            parser.feed(
                LogStream::Stderr,
                &format!("2026-12-10T12:00:03Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: progress phase=\"{phase}\" done=2 total=2 elapsed_ms=2000"),
                3000,
            );
        }
        let summary_line = "prepare-pipelines: compute 2 (2 compiled, 2 persisted, 0 aliased, 0 skipped), pre-rast 2 (2 compiled, 2 persisted, 0 aliased, 0 skipped), frag 2 (2 compiled, 2 persisted, 0 aliased, 0 skipped), stage libs 4 (4 compiled, 4 persisted, 0 aliased, 0 skipped), drawn monolithic 2 (2 compiled, 2 persisted, 0 aliased, 0 skipped), failed 1, pipelines /tmp/pso (from default)";
        parser.feed(LogStream::Stdout, summary_line, 4000);
        let (done, total) = parser.progress().done_total();
        assert_eq!((done, total), (8, 8));
        assert_eq!(parser.progress().prepared_total(), (8, 8));
    }

    #[test]
    fn late_stderr_after_summary_or_finished_cannot_regress_progress() {
        let mut parser = PrewarmParser::new();
        parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:01Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: scheduled compute=4 pre_rast=4 frag=4 drawn=4",
            1000,
        );
        parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:02Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: progress phase=\"frag\" done=2 total=4 elapsed_ms=1000",
            2000,
        );
        let seq_mid = parser.seq();
        let (_, earlier_changed) = parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:02Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: progress phase=\"compute\" done=1 total=4 elapsed_ms=500",
            2100,
        );
        assert!(!earlier_changed);
        assert_eq!(parser.seq(), seq_mid);
        assert_eq!(parser.progress().current, Some(PrewarmPhase::Frag));
        assert_eq!(parser.progress().done_total(), (10, 16));

        let summary_line = "prepare-pipelines: compute 4 (4 compiled, 4 persisted, 0 aliased, 0 skipped), pre-rast 4 (4 compiled, 4 persisted, 0 aliased, 0 skipped), frag 4 (4 compiled, 4 persisted, 0 aliased, 0 skipped), stage libs 8 (8 compiled, 8 persisted, 0 aliased, 0 skipped), drawn monolithic 4 (4 compiled, 4 persisted, 0 aliased, 0 skipped), failed 0, pipelines /tmp/pso (from default)";
        let (_, summary_changed) = parser.feed(LogStream::Stdout, summary_line, 5000);
        assert!(summary_changed);
        assert!(parser.is_finished());
        let seq_done = parser.seq();
        assert_eq!(parser.progress().current, Some(PrewarmPhase::Finishing));
        assert_eq!(parser.progress().fraction(), Some(1.0));

        let (_, late_prog) = parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:04Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: progress phase=\"frag\" done=3 total=4 elapsed_ms=3000",
            5100,
        );
        assert!(!late_prog);
        let (_, late_sched) = parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:01Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: scheduled compute=4 pre_rast=4 frag=4 drawn=4",
            5200,
        );
        assert!(!late_sched);
        assert_eq!(parser.seq(), seq_done);
        assert_eq!(parser.progress().current, Some(PrewarmPhase::Finishing));
        assert_eq!(parser.progress().done_total(), (16, 16));
        assert_eq!(parser.progress().fraction(), Some(1.0));
    }

    #[test]
    fn failed_summary_and_finished_marker_preserve_incomplete_counts_in_either_order() {
        let sched = "2026-12-10T12:00:01Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: scheduled compute=4 pre_rast=4 frag=0 drawn=0";
        let summary = "prepare-pipelines: compute 4 (0 compiled, 0 persisted, 0 aliased, 0 skipped), pre-rast 4 (0 compiled, 0 persisted, 0 aliased, 0 skipped), frag 0 (0 compiled, 0 persisted, 0 aliased, 0 skipped), stage libs 0 (0 compiled, 0 persisted, 0 aliased, 0 skipped), drawn monolithic 0 (0 compiled, 0 persisted, 0 aliased, 0 skipped), failed 1, pipelines /tmp/pso (from default)";
        let finished = "2026-12-10T12:00:05Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: finished ms=4000";

        let mut summary_first = PrewarmParser::new();
        summary_first.feed(LogStream::Stderr, sched, 1000);
        summary_first.feed(LogStream::Stdout, summary, 4000);
        summary_first.feed(LogStream::Stderr, finished, 5000);
        assert_eq!(summary_first.progress().done_total(), (0, 8));
        assert_eq!(summary_first.summary().map(|s| s.failed), Some(1));

        let mut finished_first = PrewarmParser::new();
        finished_first.feed(LogStream::Stderr, sched, 1000);
        finished_first.feed(LogStream::Stderr, finished, 4000);
        finished_first.feed(LogStream::Stdout, summary, 5000);
        assert_eq!(finished_first.progress().done_total(), (0, 8));
        assert_eq!(finished_first.summary().map(|s| s.failed), Some(1));
    }

    #[test]
    fn finished_marker_with_failures_never_inflates_observed_progress() {
        let mut parser = PrewarmParser::new();
        parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:01Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: scheduled compute=10 pre_rast=0 frag=0 drawn=0",
            1000,
        );
        parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:02Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: progress phase=\"compute\" done=3 total=10 elapsed_ms=1000",
            2000,
        );
        parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:03Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: finished failed=2 ms=2000",
            3000,
        );
        assert_eq!(parser.progress().done_total(), (3, 10));
    }

    #[test]
    fn failed_summary_and_progress_lines_produce_identical_counts_in_either_order() {
        let sched = "2026-12-10T12:00:01Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: scheduled compute=10 pre_rast=0 frag=0 drawn=0";
        let prog = "2026-12-10T12:00:02Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: progress phase=\"compute\" done=7 total=10 elapsed_ms=1000";
        let summary = "prepare-pipelines: compute 10 (7 compiled, 7 persisted, 0 aliased, 0 skipped), pre-rast 0 (0 compiled, 0 persisted, 0 aliased, 0 skipped), frag 0 (0 compiled, 0 persisted, 0 aliased, 0 skipped), stage libs 0 (0 compiled, 0 persisted, 0 aliased, 0 skipped), drawn monolithic 0 (0 compiled, 0 persisted, 0 aliased, 0 skipped), failed 3, pipelines /tmp/pso (from default)";

        let mut stderr_first = PrewarmParser::new();
        stderr_first.feed(LogStream::Stderr, sched, 1000);
        stderr_first.feed(LogStream::Stderr, prog, 2000);
        stderr_first.feed(LogStream::Stdout, summary, 3000);

        let mut stdout_first = PrewarmParser::new();
        stdout_first.feed(LogStream::Stderr, sched, 1000);
        stdout_first.feed(LogStream::Stdout, summary, 2000);
        stdout_first.feed(LogStream::Stderr, prog, 3000);

        assert_eq!(stderr_first.progress().done_total(), (7, 10));
        assert_eq!(stdout_first.progress().done_total(), (7, 10));
        assert_eq!(stdout_first.progress().current, Some(PrewarmPhase::Finishing));
    }

    #[test]
    fn failed_run_with_untranslated_jobs_uses_exact_success_counts() {
        let sched = "2026-12-10T12:00:01Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: scheduled compute=10 pre_rast=0 frag=0 drawn=0";
        let prog = "2026-12-10T12:00:02Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: progress phase=\"compute\" done=10 total=10 elapsed_ms=1000";
        let summary = "prepare-pipelines: compute 10 (5 compiled, 5 persisted, 0 aliased, 0 skipped), pre-rast 0 (0 compiled, 0 persisted, 0 aliased, 0 skipped), frag 0 (0 compiled, 0 persisted, 0 aliased, 0 skipped), stage libs 0 (0 compiled, 0 persisted, 0 aliased, 0 skipped), drawn monolithic 0 (0 compiled, 0 persisted, 0 aliased, 0 skipped), failed 1, pipelines /tmp/pso (from default)";

        let mut stderr_first = PrewarmParser::new();
        stderr_first.feed(LogStream::Stderr, sched, 1000);
        stderr_first.feed(LogStream::Stderr, prog, 2000);
        stderr_first.feed(LogStream::Stdout, summary, 3000);

        let mut stdout_first = PrewarmParser::new();
        stdout_first.feed(LogStream::Stderr, sched, 1000);
        stdout_first.feed(LogStream::Stdout, summary, 2000);
        stdout_first.feed(LogStream::Stderr, prog, 3000);

        assert_eq!(stderr_first.progress().prepared_total(), (5, 10));
        assert_eq!(stdout_first.progress().prepared_total(), (5, 10));
        assert_eq!(stderr_first.progress().done_total().1, 10);
    }

    #[test]
    fn short_failed_run_without_stderr_progress_uses_summary_success_counts() {
        let mut parser = PrewarmParser::new();
        let summary = "prepare-pipelines: compute 10 (5 compiled, 5 persisted, 0 aliased, 2 skipped), pre-rast 0 (0 compiled, 0 persisted, 0 aliased, 0 skipped), frag 0 (0 compiled, 0 persisted, 0 aliased, 0 skipped), stage libs 0 (0 compiled, 0 persisted, 0 aliased, 0 skipped), drawn monolithic 0 (0 compiled, 0 persisted, 0 aliased, 0 skipped), failed 3, pipelines /tmp/pso (from default)";
        parser.feed(LogStream::Stdout, summary, 500);
        assert_eq!(parser.progress().done_total(), (7, 10));
    }

    #[test]
    fn short_failed_run_without_stderr_progress_counts_aliased_items() {
        let mut parser = PrewarmParser::new();
        let summary = "prepare-pipelines: compute 6 (0 compiled, 0 persisted, 5 aliased, 0 skipped), pre-rast 0 (0 compiled, 0 persisted, 0 aliased, 0 skipped), frag 0 (0 compiled, 0 persisted, 0 aliased, 0 skipped), stage libs 0 (0 compiled, 0 persisted, 0 aliased, 0 skipped), drawn monolithic 0 (0 compiled, 0 persisted, 0 aliased, 0 skipped), failed 1, pipelines /tmp/pso (from default)";
        parser.feed(LogStream::Stdout, summary, 500);
        assert_eq!(parser.progress().done_total(), (5, 6));
    }

    const SCOPE_PREFIX: &str =
        "2026-12-10T12:00:01Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines:";

    fn scope_line(kind: &str, fields: &str) -> String {
        format!("{SCOPE_PREFIX} {kind} {fields}")
    }

    fn realized_after(lines: &[String]) -> Option<PipelineScope> {
        let mut parser = PrewarmParser::new();
        for (i, line) in lines.iter().enumerate() {
            parser.feed(LogStream::Stderr, line, 1000 + i as u64);
        }
        parser.progress().realized_scope
    }

    #[test]
    fn scheduled_scope_full_unquoted_and_quoted() {
        for value in ["full", "\"full\"", "FULL"] {
            let line = scope_line(
                "scheduled",
                &format!("compute=4 pre_rast=2 frag=2 drawn=2 scope={value}"),
            );
            assert_eq!(
                realized_after(&[line]),
                Some(PipelineScope::Full),
                "{value}"
            );
        }
        let mid = scope_line(
            "scheduled",
            "compute=4 scope=\"full\" pre_rast=2 frag=2 drawn=2",
        );
        let mut parser = PrewarmParser::new();
        parser.feed(LogStream::Stderr, &mid, 1000);
        assert_eq!(parser.progress().realized_scope, Some(PipelineScope::Full));
        assert_eq!(parser.progress().phases[1].total, 2);
    }

    #[test]
    fn scheduled_scope_bounded_unquoted_and_quoted() {
        for value in ["bounded", "\"bounded\""] {
            let line = scope_line(
                "scheduled",
                &format!("compute=4 pre_rast=2 frag=2 drawn=2 scope={value}"),
            );
            assert_eq!(
                realized_after(&[line]),
                Some(PipelineScope::Bounded),
                "{value}"
            );
        }
    }

    #[test]
    fn finished_scope_sets_realized_scope_when_scheduled_omitted_it() {
        let sched = scope_line("scheduled", "compute=4 pre_rast=2 frag=2 drawn=2");
        for (value, want) in [
            ("full", PipelineScope::Full),
            ("\"bounded\"", PipelineScope::Bounded),
        ] {
            let finished = scope_line("finished", &format!("failed=0 ms=4000 scope={value}"));
            let mut parser = PrewarmParser::new();
            parser.feed(LogStream::Stderr, &sched, 1000);
            assert_eq!(parser.progress().realized_scope, None);
            parser.feed(LogStream::Stderr, &finished, 5000);
            assert_eq!(parser.progress().realized_scope, Some(want), "{value}");
            assert!(parser.is_finished());
        }
    }

    #[test]
    fn finished_scope_updates_scheduled_scope() {
        let sched = scope_line(
            "scheduled",
            "compute=4 pre_rast=2 frag=2 drawn=2 scope=bounded",
        );
        let finished = scope_line("finished", "ms=4000 scope=full");
        assert_eq!(
            realized_after(&[sched, finished]),
            Some(PipelineScope::Full)
        );
    }

    #[test]
    fn unknown_scope_is_ignored_and_keeps_earlier_value() {
        let unknown_sched = scope_line(
            "scheduled",
            "compute=4 pre_rast=2 frag=2 drawn=2 scope=something_else",
        );
        let unknown_finished = scope_line("finished", "ms=4000 scope=\"\"");
        assert_eq!(
            realized_after(&[unknown_sched.clone(), unknown_finished.clone()]),
            None
        );

        let valid_sched = scope_line(
            "scheduled",
            "compute=4 pre_rast=2 frag=2 drawn=2 scope=full",
        );
        assert_eq!(
            realized_after(&[valid_sched, unknown_finished]),
            Some(PipelineScope::Full)
        );

        let valid_finished = scope_line("finished", "ms=4000 scope=bounded");
        assert_eq!(
            realized_after(&[unknown_sched, valid_finished]),
            Some(PipelineScope::Bounded)
        );
    }

    #[test]
    fn legacy_lines_without_scope_leave_realized_scope_none() {
        let sched = scope_line(
            "scheduled",
            "compute=4 pre_rast=2 frag=2 stage_libs=4 drawn=2",
        );
        let finished = scope_line("finished", "failed=0 ms=6010");
        let mut parser = PrewarmParser::new();
        parser.feed(LogStream::Stderr, &sched, 1000);
        assert_eq!(parser.progress().realized_scope, None);
        assert_eq!(parser.progress().done_total(), (0, 10));
        parser.feed(LogStream::Stderr, &finished, 7000);
        assert_eq!(parser.progress().realized_scope, None);
        assert_eq!(parser.progress().current, Some(PrewarmPhase::Finishing));
        assert!(parser.is_finished());
    }

    #[test]
    fn stdout_summary_does_not_touch_realized_scope() {
        let summary = "prepare-pipelines: compute 4 (4 compiled, 0 persisted, 0 aliased, 0 skipped), pre-rast 0 (0 compiled, 0 persisted, 0 aliased, 0 skipped), frag 0 (0 compiled, 0 persisted, 0 aliased, 0 skipped), stage libs 0 (0 compiled, 0 persisted, 0 aliased, 0 skipped), drawn monolithic 0 (0 compiled, 0 persisted, 0 aliased, 0 skipped), failed 0, pipelines /tmp/pso (from default)";
        let mut parser = PrewarmParser::new();
        parser.feed(
            LogStream::Stderr,
            &scope_line("scheduled", "compute=4 scope=full"),
            1000,
        );
        parser.feed(LogStream::Stdout, summary, 2000);
        assert!(parser.summary().is_some());
        assert_eq!(parser.progress().realized_scope, Some(PipelineScope::Full));
    }

    #[test]
    fn late_scheduled_after_stdout_summary_preserves_realized_scope() {
        let summary = "prepare-pipelines: compute 4 (4 compiled, 0 persisted, 0 aliased, 0 skipped), pre-rast 0 (0 compiled, 0 persisted, 0 aliased, 0 skipped), frag 0 (0 compiled, 0 persisted, 0 aliased, 0 skipped), stage libs 0 (0 compiled, 0 persisted, 0 aliased, 0 skipped), drawn monolithic 0 (0 compiled, 0 persisted, 0 aliased, 0 skipped), failed 0, pipelines /tmp/pso (from default)";
        let mut parser = PrewarmParser::new();
        parser.feed(LogStream::Stdout, summary, 1000);
        assert!(parser.is_finished());
        assert_eq!(parser.progress().realized_scope, None);

        let (_, changed) = parser.feed(
            LogStream::Stderr,
            &scope_line("scheduled", "compute=4 scope=bounded"),
            1010,
        );
        assert!(changed);
        assert_eq!(
            parser.progress().realized_scope,
            Some(PipelineScope::Bounded)
        );
        assert_eq!(parser.progress().current, Some(PrewarmPhase::Finishing));
        assert_eq!(parser.progress().done_total(), (4, 4));

        parser.feed(
            LogStream::Stderr,
            &scope_line("finished", "failed=0 ms=1015"),
            1015,
        );
        assert_eq!(
            parser.progress().realized_scope,
            Some(PipelineScope::Bounded)
        );

        let mut finished_first = PrewarmParser::new();
        finished_first.feed(
            LogStream::Stderr,
            &scope_line("finished", "failed=0 ms=1000 scope=full"),
            1000,
        );
        let (_, late_changed) = finished_first.feed(
            LogStream::Stderr,
            &scope_line("scheduled", "compute=4 scope=bounded"),
            1005,
        );
        assert!(!late_changed);
        assert_eq!(
            finished_first.progress().realized_scope,
            Some(PipelineScope::Full)
        );
    }

    const SCHEDULED: &str = "2026-12-10T12:00:00Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: scheduled compute=100 pre_rast=50 frag=50 drawn=10";

    #[test]
    fn resolve_shaders_progress_parses_with_real_percent_before_scheduled() {
        let line = "2026-12-10T12:00:02.100000Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: progress phase=\"resolve-shaders\" done=250 total=1000 elapsed_ms=2000";
        let mut parser = PrewarmParser::new();
        let (log, changed) = parser.feed(LogStream::Stderr, line, 3000);
        assert!(changed);
        assert_eq!(log.level, LogLevel::Info);
        let p = parser.progress();
        assert_eq!(p.current, Some(PrewarmPhase::ResolveShaders));
        assert_eq!(p.resolve, PhaseProgress { done: 250, total: 1000 });
        assert!(!p.scheduled);
        assert_eq!(p.percent(), Some(5));
        assert_eq!(p.done_total(), (0, 0));
    }

    #[test]
    fn percent_never_decreases_across_resolve_then_compile_totals() {
        let mut parser = PrewarmParser::new();
        let mut last = 0u8;
        let mut check = |parser: &PrewarmParser| {
            let pct = parser.progress().percent().expect("percent");
            assert!(pct >= last, "percent went {last} -> {pct}");
            last = pct;
        };
        for (i, done) in [0u64, 400, 999, 1000].into_iter().enumerate() {
            feed_progress(&mut parser, "resolve-shaders", done, 1000, 1000 * i as u64);
            check(&parser);
        }
        parser.feed(LogStream::Stderr, SCHEDULED, 9_000);
        check(&parser);
        assert_eq!(parser.progress().resolve.done, 1000);
        for (i, done) in [1u64, 50, 100].into_iter().enumerate() {
            feed_progress(&mut parser, "compute", done, 100, 10_000 + 1000 * i as u64);
            check(&parser);
        }
        feed_progress(&mut parser, "drawn-monolithic", 10, 10, 20_000);
        assert_eq!(parser.progress().percent(), Some(100));
    }

    #[test]
    fn scheduled_without_final_resolve_line_completes_the_resolve_band() {
        let mut parser = PrewarmParser::new();
        feed_progress(&mut parser, "resolve-shaders", 600, 1000, 2000);
        parser.feed(LogStream::Stderr, SCHEDULED, 5000);
        let p = parser.progress();
        assert_eq!(p.resolve.done, p.resolve.total);
        assert_eq!(p.percent(), Some(20));
    }

    #[test]
    fn older_engine_without_resolve_lines_keeps_compile_only_percent() {
        let mut parser = PrewarmParser::new();
        assert_eq!(parser.progress().percent(), None);
        parser.feed(LogStream::Stderr, SCHEDULED, 1000);
        assert_eq!(parser.progress().resolve, PhaseProgress::default());
        assert_eq!(parser.progress().percent(), Some(0));
        feed_progress(&mut parser, "compute", 100, 100, 3000);
        let (d, t) = parser.progress().weighted_done_total();
        assert_eq!(parser.progress().fraction(), Some(d as f32 / t as f32));
        assert_eq!(parser.progress().percent(), Some(((d * 100) / t) as u8));
    }

    #[test]
    fn stale_resolve_lines_after_compile_started_are_ignored() {
        let mut parser = PrewarmParser::new();
        parser.feed(LogStream::Stderr, SCHEDULED, 1000);
        feed_progress(&mut parser, "compute", 5, 100, 3000);
        let before = parser.progress().clone();
        feed_progress(&mut parser, "resolve-shaders", 1, 10, 4000);
        assert_eq!(parser.progress().current, before.current);
        assert_eq!(parser.progress().resolve, before.resolve);

        let mut regress = PrewarmParser::new();
        feed_progress(&mut regress, "resolve-shaders", 500, 1000, 2000);
        feed_progress(&mut regress, "resolve-shaders", 100, 1000, 4000);
        assert_eq!(regress.progress().resolve.done, 500);
    }

    #[test]
    fn resolve_line_missing_counts_is_rejected() {
        let mut parser = PrewarmParser::new();
        let (_, changed) = parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:00Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: progress phase=\"resolve-shaders\" elapsed_ms=2000",
            2000,
        );
        assert!(!changed);
        assert_eq!(parser.progress().current, None);
    }

    #[test]
    fn engine_progress_cadence_lines_all_parse_and_accumulate() {
        let mut parser = PrewarmParser::new();
        let mut seq = parser.seq();
        for (i, done) in (0..=10u64).map(|i| (i, i * 100)) {
            feed_progress(&mut parser, "resolve-shaders", done, 1000, i * 2000);
            if i > 0 {
                assert!(parser.seq() > seq, "line {i} did not change state");
            }
            seq = parser.seq();
        }
        assert_eq!(parser.progress().resolve, PhaseProgress { done: 1000, total: 1000 });
        assert_eq!(parser.progress().elapsed, Duration::from_millis(20_000));
    }

    #[test]
    fn resolve_progress_with_unknown_clock_uses_engine_elapsed() {
        let mut parser = PrewarmParser::new();
        feed_progress(&mut parser, "resolve-shaders", 10, 100, 0);
        assert_eq!(parser.progress().elapsed, Duration::ZERO);
        let line = "prepare-pipelines: progress phase=\"resolve-shaders\" done=20 total=100 elapsed_ms=4000";
        parser.feed(LogStream::Stderr, line, 0);
        assert_eq!(parser.progress().elapsed, Duration::from_millis(4000));
    }

    #[test]
    fn resolve_and_compile_progress_parse_bytecode_weights_and_smooth_lpt_fraction() {
        let mut parser = PrewarmParser::new();
        let line = "2026-12-10T12:00:02.100000Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: progress phase=\"resolve-shaders\" done=28 total=1000 done_bytes=50000000 total_bytes=100000000 elapsed_ms=2000";
        let (_, changed) = parser.feed(LogStream::Stderr, line, 2000);
        assert!(changed);
        let p = parser.progress();
        assert_eq!(p.resolve, PhaseProgress { done: 28, total: 1000 });
        assert_eq!(p.resolve_bytes, PhaseProgress { done: 50_000_000, total: 100_000_000 });
        assert_eq!(p.percent(), Some(10), "50% of resolve bytes drives 10% overall instead of 0% from 2.8% count");

        parser.feed(LogStream::Stderr, SCHEDULED, 4000);
        assert_eq!(parser.progress().resolve_bytes.done, 100_000_000);
        assert_eq!(parser.progress().percent(), Some(20));

        let comp = "2026-12-10T12:00:06.000000Z  INFO vesuvite::translate::prepare: prepare-pipelines: progress phase=\"compute\" done=5 total=100 done_bytes=60000000 total_bytes=100000000 elapsed_ms=2000";
        parser.feed(LogStream::Stderr, comp, 6000);
        let p = parser.progress();
        assert_eq!(p.phase_bytes[0], PhaseProgress { done: 60_000_000, total: 100_000_000 });
        assert!(p.percent().unwrap() > 50, "byte-weighted compute progress moves smoothly past 50%: {:?}", p.percent());
    }

    #[test]
    fn temp_shard_store_dir_detection() {
        assert!(is_temp_shard_store_dir(Path::new(
            "/home/alex/.cache/vesuvite/.prepare-shards-1234/shard-0/store/pipeline-binaries/0123456789abcdef"
        )));
        assert!(is_temp_shard_store_dir(Path::new(
            r"C:\Users\alex\AppData\Local\vesuvite\.prepare-shards-99\shard-3\store\pipeline-binaries\0123456789abcdef"
        )));
        assert!(is_temp_shard_store_dir(Path::new(
            "Z:/cache/.prepare-shards-7/shard-1/store"
        )));
        assert!(!is_temp_shard_store_dir(Path::new(
            "/home/alex/.cache/vesuvite/pipeline-binaries/0123456789abcdef"
        )));
        assert!(!is_temp_shard_store_dir(Path::new(
            r"C:\Users\alex\AppData\Local\vesuvite\pipeline-binaries\0123456789abcdef"
        )));
        assert!(!is_temp_shard_store_dir(Path::new(
            "/home/alex/prepare-shards-1/pipeline-binaries/0123456789abcdef"
        )));
    }

    #[test]
    fn temp_shard_store_lines_never_replace_parent_store_dir() {
        let shard = "2026-12-10T12:00:00Z  INFO vesuvite_gpu_vk::pipeline::api: opened Vulkan pipeline binary store dir=/cache/.prepare-shards-42/shard-0/store/pipeline-binaries/0123456789abcdef compressed=false";
        let parent = "2026-12-10T12:00:00Z  INFO vesuvite_gpu_vk::pipeline::api: opened Vulkan pipeline binary store dir=/cache/pipeline-binaries/0123456789abcdef compressed=false";

        let mut only_shards = PrewarmParser::new();
        let (_, changed) = only_shards.feed(LogStream::Stderr, shard, 100);
        assert!(!changed);
        assert_eq!(only_shards.progress().v3_store_dir, None);

        let mut parser = PrewarmParser::new();
        parser.feed(LogStream::Stderr, shard, 100);
        let (_, changed) = parser.feed(LogStream::Stderr, parent, 200);
        assert!(changed);
        let (_, changed) = parser.feed(LogStream::Stderr, shard, 300);
        assert!(!changed);
        assert_eq!(
            parser.progress().v3_store_dir,
            Some(PathBuf::from("/cache/pipeline-binaries/0123456789abcdef"))
        );
    }

    #[test]
    fn drawn_gpl_seal_progress_maps_to_drawn_phase() {
        let mut parser = PrewarmParser::new();
        parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:00Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: scheduled compute=2 pre_rast=2 frag=2 drawn=10",
            1000,
        );
        feed_progress(&mut parser, "drawn-gpl-seal", 4, 10, 2000);
        let p = parser.progress();
        assert_eq!(p.current, Some(PrewarmPhase::DrawnMonolithic));
        assert_eq!(p.phases[3].done, 4);
        assert_eq!(p.phases[3].total, 10);
        assert_eq!(p.phases[2].done, 2);
        assert_eq!(
            phase_by_engine_name("drawn-gpl-seal"),
            Some((3, PrewarmPhase::DrawnMonolithic))
        );
    }

    #[test]
    fn drawn_gpl_seal_after_byte_weighted_drawn_monolithic_does_not_pin_at_100() {
        let mut parser = PrewarmParser::new();
        parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:00Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: scheduled compute=10 pre_rast=10 frag=10 drawn=100 drawn_mono=10",
            1000,
        );
        for (phase, total, bytes, t) in [
            ("compute", 10, 100_000, 2000),
            ("pre-rast", 10, 50_000, 3000),
            ("frag", 10, 50_000, 4000),
            ("drawn-monolithic", 10, 40_000, 5000),
        ] {
            let line = format!(
                "2026-12-10T12:00:05Z  INFO vesuvite::translate::prepare: prepare-pipelines: progress phase=\"{phase}\" done={total} total={total} done_bytes={bytes} total_bytes={bytes} elapsed_ms={t}"
            );
            parser.feed(LogStream::Stderr, &line, t);
        }
        let after_mono = parser.progress();
        assert_eq!(after_mono.phases[3], PhaseProgress { done: 10, total: 100 });
        assert_eq!(after_mono.drawn_mono, PhaseProgress { done: 10, total: 10 });
        let frac_after_mono = after_mono.fraction().expect("fraction");
        assert!(frac_after_mono < 0.99, "phase 3 must not pin at 100% before drawn-gpl-seal runs: {frac_after_mono}");
        assert!(after_mono.percent().unwrap() < 100);

        // Start of drawn-gpl-seal (done=0 < drawn_mono.done=10) must be accepted without byte fields.
        let (_, changed0) = parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:06Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: progress phase=\"drawn-gpl-seal\" done=0 total=90 elapsed_ms=0",
            6000,
        );
        assert!(changed0);
        assert_eq!(parser.progress().phases[3], PhaseProgress { done: 10, total: 100 });

        // Late drawn-monolithic line after drawn-gpl-seal started is ignored.
        let (_, late_mono) = parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:06Z  INFO vesuvite::translate::prepare: prepare-pipelines: progress phase=\"drawn-monolithic\" done=10 total=10 done_bytes=40000 total_bytes=40000 elapsed_ms=5100",
            6100,
        );
        assert!(!late_mono);

        feed_progress(&mut parser, "drawn-gpl-seal", 45, 90, 8000);
        let frac_mid = parser.progress().fraction().expect("fraction");
        assert_eq!(parser.progress().phases[3], PhaseProgress { done: 55, total: 100 });
        assert!(frac_mid > frac_after_mono && frac_mid < 0.99, "mid={frac_mid} after_mono={frac_after_mono}");

        feed_progress(&mut parser, "drawn-gpl-seal", 90, 90, 10_000);
        assert_eq!(parser.progress().phases[3], PhaseProgress { done: 100, total: 100 });
        assert_eq!(parser.progress().percent(), Some(100));
    }

    #[test]
    fn drawn_gpl_seal_with_byte_weights_and_legacy_scheduled_advances_smoothly() {
        let mut parser = PrewarmParser::new();
        // Legacy scheduled line omits drawn_mono; drawn=100 still prevents 10/10 drawn-monolithic from pinning at 100%.
        parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:00Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: scheduled compute=0 pre_rast=0 frag=0 drawn=100",
            1000,
        );
        parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:02Z  INFO vesuvite::translate::prepare: prepare-pipelines: progress phase=\"drawn-monolithic\" done=10 total=10 done_bytes=20000 total_bytes=20000 elapsed_ms=1000",
            2000,
        );
        assert_eq!(parser.progress().percent(), Some(10));

        parser.feed(
            LogStream::Stderr,
            "2026-12-10T12:00:04Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: progress phase=\"drawn-gpl-seal\" done=18 total=90 done_bytes=60000 total_bytes=120000 elapsed_ms=2000",
            4000,
        );
        // 10/100 mono (10%) + 90/100 seal at 50% bytes (45%) = 55%.
        assert_eq!(parser.progress().phases[3], PhaseProgress { done: 28, total: 100 });
        assert_eq!(parser.progress().percent(), Some(55));
    }
}
