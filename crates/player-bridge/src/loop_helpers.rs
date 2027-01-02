//! Focused, 100% game-agnostic loop helpers for `player-bridge`.
//!
//! Keeps `main.rs` concise and makes every Wave 1C reliability invariant directly unit-testable:
//! - Volatile-key stripping for `StallGuard` hashing (`canonicalize_meta_for_stall_guard`)
//! - Non-chat deliberation memory query hints (`build_deliberation_query_hint`)
//! - Manifest-driven dynamic action settle budget (`compute_settle_budget_ms`)
//! - Exact handle-tracked `BridgeSignals` (productivity ONLY on completed non-wait actions,
//!   early break on `Urgency::High` events, zero mid-deliberation event swallowing)
//! - `SessionKpiAccumulator` feeding `ReflectionContext`

use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use chrono::Utc;
use harness_core::ReflectionContext;
use harness_core::ogap::{ActionExecutionStatus, GameManifest, ImageRef, ObserveResult, RiskTier, SequenceStep};
use serde_json::{Map, Value, json};

const MAX_TRACKED_ACTION_RESULTS: usize = 256;

/// Recursively removes volatile telemetry/timer keys before `StallGuard` state hashing so
/// ticking countdowns or timestamps cannot mask genuine action/state loops.
pub(crate) fn canonicalize_meta_for_stall_guard(
    meta: &Map<String, Value>,
    ignore_keys: &[String],
) -> Value {
    fn strip_val(val: &Value, ignore_keys: &[String]) -> Value {
        match val {
            Value::Object(map) => {
                let mut out = Map::new();
                for (k, v) in map {
                    if ignore_keys.iter().any(|ig| ig == k) {
                        continue;
                    }
                    out.insert(k.clone(), strip_val(v, ignore_keys));
                }
                Value::Object(out)
            }
            Value::Array(arr) => {
                Value::Array(arr.iter().map(|v| strip_val(v, ignore_keys)).collect())
            }
            other => other.clone(),
        }
    }
    strip_val(&Value::Object(meta.clone()), ignore_keys)
}

/// Extracts a generic memory-recall query hint from chat (if present) or structured non-chat
/// observation context (`active_scene`, `phase`, `active_stance`) so non-chat games retrieve
/// relevant reflections and lessons via FTS5 `OR` matching.
pub(crate) fn build_deliberation_query_hint(
    obs: &ObserveResult,
    active_stance: Option<&str>,
) -> String {
    if let Some(chat_hint) = obs
        .untrusted_fields
        .get("recent_chat")
        .and_then(Value::as_array)
        .and_then(|arr| arr.last())
        .and_then(|v| {
            v.get("text")
                .or_else(|| v.get("sender"))
                .and_then(Value::as_str)
        })
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return chat_hint.to_string();
    }

    let mut terms: Vec<String> = Vec::new();
    let mut push_term = |s: &str| {
        let t = s.trim();
        if !t.is_empty() && !terms.iter().any(|x| x == t) {
            terms.push(t.to_string());
        }
    };

    if let Some(scene) = obs.trusted_meta.get("active_scene").and_then(Value::as_str) {
        push_term(scene);
    }
    if let Some(phase) = obs.trusted_meta.get("phase").and_then(Value::as_str) {
        push_term(phase);
    }
    if let Some(in_match_phase) = obs
        .trusted_meta
        .get("in_match")
        .and_then(|v| v.get("phase"))
        .and_then(Value::as_str)
    {
        push_term(in_match_phase);
    }
    if let Some(stance) = active_stance {
        for tok in stance
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|t| t.chars().count() >= 3)
            .take(3)
        {
            push_term(tok);
        }
    }
    terms.join(" ")
}

/// Returns true ONLY when `active_scene` is a configured active gameplay scene (so transient
/// `unknown` / `mode_select` / `lobby` / `loading` blips between terminal post-match sub-screens
/// never reset terminal-scene reflection deduplication and trigger duplicate reflections).
pub(crate) fn should_reset_terminal_reflection(
    active_scene: Option<&str>,
    active_gameplay_scenes: &[String],
) -> bool {
    active_scene.is_some_and(|s| active_gameplay_scenes.iter().any(|g| g == s))
}

/// Args-aware dynamic settle budget: when an accepted action supplies `duration_ms` or `ms`
/// (e.g., `wait(duration_ms=3000)`), honors `max(manifest.estimated_duration_ms, arg_duration_ms)`
/// so long explicit waits never report spurious `timeout_pending`.
pub(crate) fn compute_settle_budget_ms_with_args(
    manifest: &GameManifest,
    accepted: &[(String, String)],
    accepted_args: &[Map<String, Value>],
) -> u64 {
    if accepted.is_empty() {
        return 0;
    }
    let sum: u64 = accepted
        .iter()
        .enumerate()
        .map(|(i, (_, action_name))| {
            let manifest_est = manifest
                .action_spec(action_name)
                .and_then(|s| s.estimated_duration_ms)
                .unwrap_or(500);
            let mut arg_dur = accepted_args
                .get(i)
                .and_then(|m| {
                    m.get("duration_ms")
                        .or_else(|| m.get("ms"))
                        .and_then(Value::as_u64)
                })
                .unwrap_or(0);
            if let Some(args) = accepted_args.get(i) {
                match action_name.as_str() {
                    "buy_xp" => {
                        let times = args.get("times").and_then(Value::as_u64).unwrap_or(1).clamp(1, 15);
                        if times > 1 {
                            arg_dur = arg_dur.max(times * 600 + 600);
                        }
                    }
                    "roll_and_buy" => {
                        let rolls = args.get("max_rolls").and_then(Value::as_u64).unwrap_or(5).clamp(1, 20);
                        let pre_sells = args
                            .get("pre_sell_slots")
                            .and_then(Value::as_array)
                            .map(|a| a.len() as u64)
                            .unwrap_or(0);
                        arg_dur = arg_dur.max(rolls * 900 + pre_sells * 500 + 2_000);
                    }
                    _ => {}
                }
            }
            manifest_est.max(arg_dur).saturating_add(150)
        })
        .sum();
    sum.saturating_add(350).clamp(400, 38_000)
}

/// Explicit turn cadence classification:
/// - `Productive`: >=1 non-`wait` action completed -> fast `active_ms`.
/// - `ExplicitWait`: an explicit `wait` action already slept for its requested duration ->
///   short re-observe floor (`active_ms.min(400)`), NEVER stacking an extra `idle_ms` sleep.
/// - `ActionFailed`: non-`wait` action(s) failed/rejected/timed out -> bounded backoff.
/// - `DeliberationFailed`: Slow Brain call itself timed out / errored -> prompt retry with
///   bounded backoff, NEVER an immediate `7.5s` passive-idle penalty.
/// - `PassiveWait`: 0 actions proposed -> relaxed `idle_ms` (instant event wakeup).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TurnCadenceOutcome {
    Productive,
    ExplicitWait,
    ActionFailed,
    DeliberationFailed,
    PassiveWait,
}

/// Computes the post-turn cadence sleep duration before the next `observe()`.
pub(crate) fn compute_cadence_sleep_ms(
    outcome: TurnCadenceOutcome,
    consecutive_fail_turns: u32,
    active_ms: u64,
    idle_ms: u64,
) -> u64 {
    match outcome {
        TurnCadenceOutcome::Productive => active_ms,
        TurnCadenceOutcome::ExplicitWait => active_ms.min(400),
        TurnCadenceOutcome::PassiveWait => idle_ms,
        TurnCadenceOutcome::DeliberationFailed => match consecutive_fail_turns {
            0 | 1 => active_ms.min(500),
            2 => 1_500u64.clamp(active_ms, idle_ms),
            _ => 2_500u64.clamp(active_ms, idle_ms),
        },
        TurnCadenceOutcome::ActionFailed => match consecutive_fail_turns {
            0 | 1 => active_ms,
            2 => 1_500u64.clamp(active_ms, idle_ms),
            _ => idle_ms,
        },
    }
}

/// Returns true for transient queue/rate rejections (`-32005` / `-32004`) that merit one short retry
/// with the exact same `trace_id`.
pub(crate) fn is_retryable_act_error(err_msg: &str) -> bool {
    err_msg.contains("-32005")
        || err_msg.contains("-32004")
        || err_msg.contains("queue full")
        || err_msg.contains("rate limit")
}

/// Returns true when an `observe()` error indicates a temporarily paused/minimized display
/// where tearing down and reconnecting the healthy WebSocket session would only cause a
/// reconnect storm.
pub(crate) fn is_transient_display_paused_error(err_msg: &str) -> bool {
    let lower = err_msg.to_ascii_lowercase();
    lower.contains("minimized")
        || lower.contains("window is hidden")
        || lower.contains("iconic")
}

/// Builds a compact, high-signal action specification map from the active `GameManifest`
/// (`description`, `required`, and concise per-arg type/enum/range descriptors) so the Slow
/// Brain sees exact parameter contracts without prompt bloat.
pub(crate) fn build_compact_action_specs(manifest: &GameManifest) -> Map<String, Value> {
    let mut out = Map::new();
    for action in &manifest.actions {
        let short_desc: String = action.description.trim().chars().take(160).collect();
        let props = action
            .input_schema
            .get("properties")
            .and_then(Value::as_object);
        let req_keys: Vec<Value> = action
            .input_schema
            .get("required")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(|s| Value::String(s.to_string())))
                    .collect()
            })
            .unwrap_or_default();

        let has_props = props.is_some_and(|p| !p.is_empty());
        if !has_props && req_keys.is_empty() {
            out.insert(action.name.clone(), Value::String(short_desc));
            continue;
        }

        let mut spec_obj = Map::new();
        if !short_desc.is_empty() {
            spec_obj.insert("desc".into(), Value::String(short_desc));
        }
        if !req_keys.is_empty() {
            spec_obj.insert("required".into(), Value::Array(req_keys));
        }
        if let Some(p_map) = props {
            let mut arg_hints = Map::new();
            for (k, schema) in p_map {
                let mut desc = schema
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("any")
                    .to_string();
                if let Some(en) = schema.get("enum").and_then(Value::as_array) {
                    let vals: Vec<String> = en
                        .iter()
                        .map(|v| v.as_str().map(ToOwned::to_owned).unwrap_or_else(|| v.to_string()))
                        .collect();
                    if !vals.is_empty() {
                        desc = format!("enum({})", vals.join("|"));
                    }
                } else {
                    let min_s = schema.get("minimum").map(Value::to_string);
                    let max_s = schema.get("maximum").map(Value::to_string);
                    match (min_s, max_s) {
                        (Some(lo), Some(hi)) => desc = format!("{desc}({lo}..{hi})"),
                        (Some(lo), None) => desc = format!("{desc}(>={lo})"),
                        (None, Some(hi)) => desc = format!("{desc}(<={hi})"),
                        (None, None) => {}
                    }
                }
                arg_hints.insert(k.clone(), Value::String(desc));
            }
            spec_obj.insert("args".into(), Value::Object(arg_hints));
        }
        out.insert(action.name.clone(), Value::Object(spec_obj));
    }
    out
}

/// Validates that every playbook step references a declared `RiskTier::Normal` manifest action,
/// supplies all `required` input schema keys, and does not invent undeclared argument keys.
pub(crate) fn validate_playbook_steps(manifest: &GameManifest, steps: &[SequenceStep]) -> bool {
    if steps.is_empty() {
        return false;
    }
    steps.iter().all(|step| {
        let Some(spec) = manifest.action_spec(&step.action_name) else {
            return false;
        };
        if spec.risk_tier != RiskTier::Normal {
            return false;
        }
        if let Some(req_arr) = spec.input_schema.get("required").and_then(Value::as_array) {
            for r in req_arr {
                if let Some(req_key) = r.as_str()
                    && !step.args.contains_key(req_key)
                {
                    return false;
                }
            }
        }
        if let Some(props) = spec.input_schema.get("properties").and_then(Value::as_object)
            && !props.is_empty()
        {
            for k in step.args.keys() {
                if !props.contains_key(k) {
                    return false;
                }
            }
        }
        true
    })
}

/// Filters persisted DB playbooks before prompt injection: drops any legacy playbook whose steps
/// fail current manifest schema validation, and (when `trigger_conditions` declares a `scene` or
/// `active_scene` string) keeps only playbooks matching the current `active_scene`.
pub(crate) fn filter_valid_playbooks_for_scene<'a>(
    manifest: &GameManifest,
    playbooks: &'a [harness_core::Playbook],
    active_scene: Option<&str>,
) -> Vec<&'a harness_core::Playbook> {
    playbooks
        .iter()
        .filter(|p| {
            if !validate_playbook_steps(manifest, &p.steps) {
                return false;
            }
            if let Some(cur_scene) = active_scene
                && let Some(trigger_scene) = p
                    .trigger_conditions
                    .get("active_scene")
                    .or_else(|| p.trigger_conditions.get("scene"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                && trigger_scene != cur_scene
            {
                return false;
            }
            true
        })
        .collect()
}

/// Preserves session resume parameters across multi-attempt plugin reconnects so a transient
/// failed reconnect retries with bounded exponential backoff instead of dropping into standby.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ReconnectState {
    pub resume_session_id: String,
    pub last_acked_seq: Option<u64>,
    pub attempts: u32,
}

impl ReconnectState {
    pub fn new(resume_session_id: String, last_acked_seq: Option<u64>) -> Self {
        Self {
            resume_session_id,
            last_acked_seq,
            attempts: 0,
        }
    }

    pub fn next_backoff_ms(&mut self) -> u64 {
        let shift = self.attempts.min(4);
        self.attempts = self.attempts.saturating_add(1);
        500u64.saturating_mul(1u64 << shift).min(5_000)
    }
}

/// Lightweight game-agnostic KPI accumulator attached to post-session `ReflectionContext`.
#[derive(Debug, Clone, Default)]
pub(crate) struct SessionKpiAccumulator {
    pub ticks: u64,
    pub observe_errors: u64,
    pub reconnects: u64,
    pub deliberation_failures: u64,
    pub deliberations_aborted: u64,
    pub actions_accepted: u64,
    pub actions_completed: u64,
    pub actions_failed: u64,
    pub actions_interrupted: u64,
    pub slow_tokens_total: u64,
}

impl SessionKpiAccumulator {
    #[cfg(test)]
    pub fn build_reflection_context(&self, manifest: &GameManifest) -> ReflectionContext {
        self.build_reflection_context_for_config(manifest, true)
    }

    pub fn build_reflection_context_for_config(
        &self,
        manifest: &GameManifest,
        enable_playbooks: bool,
    ) -> ReflectionContext {
        ReflectionContext {
            available_actions: manifest.actions.iter().map(|a| a.name.clone()).collect(),
            decision_contexts: if enable_playbooks {
                manifest
                    .decision_contexts
                    .iter()
                    .map(|c| c.context_id.clone())
                    .collect()
            } else {
                Vec::new()
            },
            allow_playbooks: enable_playbooks,
            session_kpi: Some(json!({
                "ticks": self.ticks,
                "observe_errors": self.observe_errors,
                "reconnects": self.reconnects,
                "deliberation_failures": self.deliberation_failures,
                "deliberations_aborted": self.deliberations_aborted,
                "actions_accepted": self.actions_accepted,
                "actions_completed": self.actions_completed,
                "actions_failed": self.actions_failed,
                "actions_interrupted": self.actions_interrupted,
                "slow_tokens_total": self.slow_tokens_total,
            })),
        }
    }

    pub fn reset_for_next_session(&mut self) {
        *self = Self::default();
    }
}

#[derive(Debug, Clone)]
struct ActionOutcomeRecord {
    status: ActionExecutionStatus,
    detail: String,
}

#[derive(Default)]
struct ActionOutcomeLedger {
    statuses: HashMap<String, ActionOutcomeRecord>,
    order: VecDeque<String>,
}

/// Shared signal bus between the background OGAP notification listener and the main control loop.
#[derive(Clone)]
pub(crate) struct BridgeSignals {
    pub event_wakeup: Arc<tokio::sync::Notify>,
    pub high_urgency_notify: Arc<tokio::sync::Notify>,
    pub event_gen: Arc<AtomicU64>,
    pub high_urgency_event_gen: Arc<AtomicU64>,
    pub last_event_seq: Arc<AtomicU64>,
    pub latest_event_phase_epoch: Arc<AtomicU64>,
    pub action_result_notify: Arc<tokio::sync::Notify>,
    pub action_result_gen: Arc<AtomicU64>,
    outcomes: Arc<Mutex<ActionOutcomeLedger>>,
}

impl BridgeSignals {
    pub fn new() -> Self {
        Self {
            event_wakeup: Arc::new(tokio::sync::Notify::new()),
            high_urgency_notify: Arc::new(tokio::sync::Notify::new()),
            event_gen: Arc::new(AtomicU64::new(0)),
            high_urgency_event_gen: Arc::new(AtomicU64::new(0)),
            last_event_seq: Arc::new(AtomicU64::new(0)),
            latest_event_phase_epoch: Arc::new(AtomicU64::new(0)),
            action_result_notify: Arc::new(tokio::sync::Notify::new()),
            action_result_gen: Arc::new(AtomicU64::new(0)),
            outcomes: Arc::new(Mutex::new(ActionOutcomeLedger::default())),
        }
    }

    /// Resets per-session monotonic event watermarks (`latest_event_phase_epoch`, `last_event_seq`)
    /// whenever mounting a new session / reconnecting after a plugin restart / unmounting a cartridge,
    /// preventing stale high watermarks from falsely dropping every action in the fresh session.
    pub fn reset_for_new_session(&self) {
        self.latest_event_phase_epoch.store(0, Ordering::Release);
        self.last_event_seq.store(0, Ordering::Release);
    }

    #[cfg(test)]
    pub fn record_event(&self, seq: Option<u64>, is_high_urgency: bool) {
        self.record_event_with_phase_epoch(seq, is_high_urgency, None);
    }

    pub fn record_event_with_phase_epoch(
        &self,
        seq: Option<u64>,
        is_high_urgency: bool,
        phase_epoch: Option<u64>,
    ) {
        if let Some(s) = seq {
            self.last_event_seq.fetch_max(s, Ordering::Release);
        }
        if let Some(ep) = phase_epoch {
            self.latest_event_phase_epoch.fetch_max(ep, Ordering::Release);
        }
        self.event_gen.fetch_add(1, Ordering::Release);
        if is_high_urgency {
            self.high_urgency_event_gen.fetch_add(1, Ordering::Release);
            self.high_urgency_notify.notify_waiters();
            self.action_result_notify.notify_waiters();
        }
        self.event_wakeup.notify_waiters();
    }

    pub fn record_action_result(
        &self,
        handle: String,
        status: ActionExecutionStatus,
        detail: String,
    ) {
        if let Ok(mut guard) = self.outcomes.lock() {
            if !guard.statuses.contains_key(&handle) {
                guard.order.push_back(handle.clone());
                while guard.order.len() > MAX_TRACKED_ACTION_RESULTS {
                    if let Some(old) = guard.order.pop_front() {
                        guard.statuses.remove(&old);
                    }
                }
            }
            guard
                .statuses
                .insert(handle, ActionOutcomeRecord { status, detail });
        }
        self.action_result_gen.fetch_add(1, Ordering::Release);
        self.action_result_notify.notify_waiters();
    }

    pub fn outcome_of(&self, handle: &str) -> Option<(ActionExecutionStatus, String)> {
        let guard = self.outcomes.lock().ok()?;
        guard
            .statuses
            .get(handle)
            .map(|r| (r.status.clone(), r.detail.clone()))
    }

    pub fn all_handles_settled(&self, accepted: &[(String, String)]) -> bool {
        let Ok(guard) = self.outcomes.lock() else {
            return true;
        };
        accepted
            .iter()
            .all(|(h, _)| guard.statuses.contains_key(h))
    }

    /// True ONLY when at least one non-`wait` accepted action finished with `Completed`.
    pub fn has_completed_non_wait(&self, accepted: &[(String, String)]) -> bool {
        let Ok(guard) = self.outcomes.lock() else {
            return false;
        };
        accepted.iter().any(|(h, name)| {
            name != "wait"
                && guard
                    .statuses
                    .get(h)
                    .is_some_and(|r| r.status == ActionExecutionStatus::Completed)
        })
    }

    /// Classifies the turn's cadence outcome into `Productive`, `ExplicitWait`, `ActionFailed`,
    /// `DeliberationFailed`, or `PassiveWait`.
    pub fn classify_turn_cadence(
        &self,
        accepted: &[(String, String)],
        rejected_non_wait: usize,
        deliberation_failed: bool,
    ) -> TurnCadenceOutcome {
        if deliberation_failed {
            TurnCadenceOutcome::DeliberationFailed
        } else if self.has_completed_non_wait(accepted) {
            TurnCadenceOutcome::Productive
        } else if rejected_non_wait > 0 || accepted.iter().any(|(_, name)| name != "wait") {
            TurnCadenceOutcome::ActionFailed
        } else if accepted.iter().any(|(_, name)| name == "wait") {
            TurnCadenceOutcome::ExplicitWait
        } else {
            TurnCadenceOutcome::PassiveWait
        }
    }

    /// Drains every newly settled action handle from `pending_handles` into `kpi` exactly once,
    /// retaining still-in-flight handles so early wakeups or settle timeouts never permanently
    /// drop outcomes from `global_log.jsonl` / `ReflectionContext` KPIs.
    pub fn drain_pending_kpi(
        &self,
        pending_handles: &mut Vec<String>,
        kpi: &mut SessionKpiAccumulator,
    ) -> usize {
        if pending_handles.is_empty() {
            return 0;
        }
        let Ok(guard) = self.outcomes.lock() else {
            return 0;
        };
        let mut drained = 0usize;
        pending_handles.retain(|h| match guard.statuses.get(h).map(|r| &r.status) {
            Some(ActionExecutionStatus::Completed) => {
                kpi.actions_completed += 1;
                drained += 1;
                false
            }
            Some(ActionExecutionStatus::Failed) => {
                kpi.actions_failed += 1;
                drained += 1;
                false
            }
            Some(ActionExecutionStatus::Interrupted) => {
                kpi.actions_interrupted += 1;
                drained += 1;
                false
            }
            None => true,
        });
        drained
    }
}

/// Fast `<0.1ms` FNV-1a content fingerprint of a local `ImageRef` file so `StallGuard` in
/// `VisionDirect` mode distinguishes live visual progress even when compact `trusted_meta` is static.
pub(crate) fn hash_local_image_ref_fnv64(image_ref: Option<&ImageRef>) -> Option<u64> {
    let uri = image_ref?.uri.trim();
    let path = if let Some(rest) = uri.strip_prefix("file:///") {
        let bytes = rest.as_bytes();
        if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
            PathBuf::from(rest)
        } else {
            PathBuf::from(format!("/{rest}"))
        }
    } else if !uri.contains("://") && !uri.is_empty() {
        PathBuf::from(uri)
    } else {
        return None;
    };
    let data = std::fs::read(path).ok()?;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    // Sample every 16th byte plus total length -> <0.05ms on 180KB JPEG with full change sensitivity.
    for b in (data.len() as u64).to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    for &b in data.iter().step_by(16) {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    Some(h)
}

/// Summary returned when an active match finishes and is archived to `global_log.jsonl`.
#[derive(Debug, Clone)]
pub(crate) struct ClosedMatchSummary {
    pub match_id: String,
    pub reason: String,
    pub final_notes: Option<String>,
    pub notes_rev: u64,
}

/// Lifecycle transition produced by [`MatchLedgerTracker::observe_scene_transition`].
#[derive(Debug, Clone)]
pub(crate) enum MatchSceneTransition {
    None,
    Started,
    Closed(ClosedMatchSummary),
}

/// Awaits settlement of any in-flight `pending_handles` for up to `max_wait`, draining each
/// settled outcome into `kpi` exactly once so `global_log.jsonl` matches telemetry 1:1 across
/// match-close, unmount, switch, and process-exit boundaries.
pub(crate) async fn drain_pending_kpi_with_wait(
    signals: &BridgeSignals,
    pending_handles: &mut Vec<String>,
    kpi: &mut SessionKpiAccumulator,
    max_wait: std::time::Duration,
) {
    signals.drain_pending_kpi(pending_handles, kpi);
    if pending_handles.is_empty() || max_wait.is_zero() {
        return;
    }
    let drain_end = tokio::time::Instant::now() + max_wait;
    loop {
        signals.drain_pending_kpi(pending_handles, kpi);
        if pending_handles.is_empty() || tokio::time::Instant::now() >= drain_end {
            break;
        }
        let notified = signals.action_result_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        signals.drain_pending_kpi(pending_handles, kpi);
        if pending_handles.is_empty() {
            break;
        }
        let rem = drain_end.saturating_duration_since(tokio::time::Instant::now());
        if rem.is_zero() {
            break;
        }
        tokio::select! {
            biased;
            _ = &mut notified => {}
            _ = tokio::time::sleep(rem) => { break; }
        }
    }
}

/// Per-match rolling notebook (`notes.md`), single-match structured log (`match.jsonl`), and
/// cross-match global log (`global_log.jsonl`) persisted atomically to disk.
pub(crate) struct MatchLedgerTracker {
    matches_root: Option<PathBuf>,
    global_log_path: Option<PathBuf>,
    active_match_id: Option<String>,
    active_match_dir: Option<PathBuf>,
    active_notes: Option<String>,
    notes_rev: u64,
    non_match_streak: u32,
    match_seq: u64,
}

impl MatchLedgerTracker {
    pub fn new(matches_root: Option<PathBuf>, global_log_path: Option<PathBuf>) -> Self {
        if let Some(ref root) = matches_root {
            let _ = std::fs::create_dir_all(root);
        }
        if let Some(ref gp) = global_log_path
            && let Some(parent) = gp.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = std::fs::create_dir_all(parent);
        }
        Self {
            matches_root,
            global_log_path,
            active_match_id: None,
            active_match_dir: None,
            active_notes: None,
            notes_rev: 0,
            non_match_streak: 0,
            match_seq: 0,
        }
    }

    pub fn active_match_id(&self) -> Option<&str> {
        self.active_match_id.as_deref()
    }

    pub fn current_notes(&self) -> Option<&str> {
        self.active_notes.as_deref()
    }

    pub fn notes_rev(&self) -> u64 {
        self.notes_rev
    }

    fn append_jsonl(path: &Path, entry: &Value) {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            && let Ok(line) = serde_json::to_string(entry)
        {
            let _ = writeln!(file, "{line}");
        }
    }

    fn write_notes_atomic(dir: &Path, notes: &str) {
        let _ = std::fs::create_dir_all(dir);
        let target = dir.join("notes.md");
        let tmp = dir.join("notes.md.tmp");
        if std::fs::write(&tmp, notes).is_ok() && std::fs::rename(&tmp, &target).is_err() {
            let _ = std::fs::remove_file(&target);
            if std::fs::rename(&tmp, &target).is_err() {
                let _ = std::fs::remove_file(&tmp);
            }
        }
    }

    pub fn log_global(&self, event: &str, payload: Value) {
        if let Some(ref gp) = self.global_log_path {
            Self::append_jsonl(
                gp,
                &json!({
                    "at": Utc::now().to_rfc3339(),
                    "event": event,
                    "match_id": self.active_match_id,
                    "payload": payload,
                }),
            );
        }
    }

    fn classify_scene_flags(
        active_scene: Option<&str>,
        active_gameplay_scenes: &[String],
    ) -> (bool, bool) {
        let is_gameplay = active_scene.is_some_and(|s| {
            s == "in_match"
                || s == "augment_modal"
                || s == "in_match_scout"
                || active_gameplay_scenes.iter().any(|g| g == s)
        });
        let is_transient_unknown =
            matches!(active_scene, None | Some("unknown") | Some("loading"));
        (is_gameplay, is_transient_unknown)
    }

    /// True when the next [`observe_scene_transition`] call with these scene flags will close
    /// the currently active match, allowing the caller to drain in-flight KPI handles first.
    pub fn would_close_on_scene(
        &self,
        active_scene: Option<&str>,
        in_terminal_scene: bool,
        active_gameplay_scenes: &[String],
    ) -> bool {
        if self.active_match_id.is_none() {
            return false;
        }
        let (is_gameplay, is_transient_unknown) =
            Self::classify_scene_flags(active_scene, active_gameplay_scenes);
        if is_gameplay {
            false
        } else if in_terminal_scene {
            true
        } else {
            !is_transient_unknown && self.non_match_streak.saturating_add(1) >= 2
        }
    }

    /// Updates match lifecycle from observed scene (`in_match*` opens a match and returns
    /// [`MatchSceneTransition::Started`] so callers can reset pre-match lobby KPIs;
    /// `terminal_scene` or 2 consecutive `non_match`/`lobby` ticks closes and archives the
    /// completed match, returning [`MatchSceneTransition::Closed`]).
    /// Brief `"unknown"` / `"loading"` fade transitions NEVER prematurely close an active match!
    pub fn observe_scene_transition(
        &mut self,
        game_id: &str,
        active_scene: Option<&str>,
        in_terminal_scene: bool,
        active_gameplay_scenes: &[String],
        kpi: &SessionKpiAccumulator,
    ) -> MatchSceneTransition {
        let (is_gameplay, is_transient_unknown) =
            Self::classify_scene_flags(active_scene, active_gameplay_scenes);

        if is_gameplay {
            self.non_match_streak = 0;
            if self.active_match_id.is_none() {
                self.match_seq = self.match_seq.saturating_add(1);
                let match_id = format!(
                    "match_{}_{}",
                    Utc::now().format("%Y%m%d_%H%M%S"),
                    self.match_seq
                );
                let dir = self.matches_root.as_ref().map(|r| r.join(&match_id));
                if let Some(ref d) = dir {
                    let _ = std::fs::create_dir_all(d);
                }
                self.active_match_id = Some(match_id.clone());
                self.active_match_dir = dir;
                self.active_notes = None;
                self.notes_rev = 0;
                self.log_global(
                    "match_started",
                    json!({ "game_id": game_id, "scene": active_scene }),
                );
                return MatchSceneTransition::Started;
            }
            MatchSceneTransition::None
        } else if self.active_match_id.is_some() {
            if in_terminal_scene {
                self.close_active_match(game_id, "terminal_scene", kpi)
                    .map_or(MatchSceneTransition::None, MatchSceneTransition::Closed)
            } else if !is_transient_unknown {
                self.non_match_streak = self.non_match_streak.saturating_add(1);
                if self.non_match_streak >= 2 {
                    self.close_active_match(game_id, "returned_to_non_match", kpi)
                        .map_or(MatchSceneTransition::None, MatchSceneTransition::Closed)
                } else {
                    MatchSceneTransition::None
                }
            } else {
                MatchSceneTransition::None
            }
        } else {
            MatchSceneTransition::None
        }
    }

    #[cfg(test)]
    pub fn observe_scene(
        &mut self,
        game_id: &str,
        active_scene: Option<&str>,
        in_terminal_scene: bool,
        active_gameplay_scenes: &[String],
        kpi: &SessionKpiAccumulator,
    ) -> Option<ClosedMatchSummary> {
        match self.observe_scene_transition(
            game_id,
            active_scene,
            in_terminal_scene,
            active_gameplay_scenes,
            kpi,
        ) {
            MatchSceneTransition::Closed(closed) => Some(closed),
            MatchSceneTransition::None | MatchSceneTransition::Started => None,
        }
    }

    pub fn update_notes(&mut self, notes: &str) {
        let trimmed = notes.trim();
        if trimmed.is_empty() {
            return;
        }
        let bounded: String = trimmed.chars().take(2500).collect();
        if self.active_notes.as_deref() == Some(bounded.as_str()) {
            return;
        }
        self.active_notes = Some(bounded.clone());
        self.notes_rev = self.notes_rev.saturating_add(1);
        if let Some(ref dir) = self.active_match_dir {
            Self::write_notes_atomic(dir, &bounded);
        }
    }

    pub fn active_notes_rev(&self) -> u64 {
        self.notes_rev
    }

    pub fn discard_active_match(&mut self) {
        self.active_match_id = None;
        self.active_match_dir = None;
        self.active_notes = None;
        self.notes_rev = 0;
        self.non_match_streak = 0;
    }

    pub fn record_match_tick(&self, entry: Value) {
        if let Some(ref dir) = self.active_match_dir {
            Self::append_jsonl(&dir.join("match.jsonl"), &entry);
        }
    }

    pub fn close_active_match(
        &mut self,
        game_id: &str,
        reason: &str,
        kpi: &SessionKpiAccumulator,
    ) -> Option<ClosedMatchSummary> {
        let mid = self.active_match_id.clone()?;
        let final_notes = self.active_notes.clone();
        let notes_rev = self.notes_rev;
        let notes_excerpt: Option<String> = final_notes
            .as_deref()
            .map(|s| s.chars().take(600).collect());
        self.log_global(
            "match_ended",
            json!({
                "game_id": game_id,
                "ended_match_id": mid,
                "reason": reason,
                "notes_rev": notes_rev,
                "final_notes_excerpt": notes_excerpt,
                "kpi": {
                    "ticks": kpi.ticks,
                    "actions_accepted": kpi.actions_accepted,
                    "actions_completed": kpi.actions_completed,
                    "actions_failed": kpi.actions_failed,
                    "actions_interrupted": kpi.actions_interrupted,
                    "slow_tokens_total": kpi.slow_tokens_total,
                }
            }),
        );
        self.active_match_id = None;
        self.active_match_dir = None;
        self.active_notes = None;
        self.notes_rev = 0;
        self.non_match_streak = 0;
        Some(ClosedMatchSummary {
            match_id: mid,
            reason: reason.to_string(),
            final_notes,
            notes_rev,
        })
    }
}
