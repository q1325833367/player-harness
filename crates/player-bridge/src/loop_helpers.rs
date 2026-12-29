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
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use harness_core::ReflectionContext;
use harness_core::ogap::{ActionExecutionStatus, GameManifest, ObserveResult, RiskTier, SequenceStep};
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
            let arg_dur = accepted_args
                .get(i)
                .and_then(|m| {
                    m.get("duration_ms")
                        .or_else(|| m.get("ms"))
                        .and_then(Value::as_u64)
                })
                .unwrap_or(0);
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

    pub fn tally_outcomes(&self, accepted: &[(String, String)], kpi: &mut SessionKpiAccumulator) {
        let Ok(guard) = self.outcomes.lock() else {
            return;
        };
        for (h, _) in accepted {
            match guard.statuses.get(h).map(|r| &r.status) {
                Some(ActionExecutionStatus::Completed) => kpi.actions_completed += 1,
                Some(ActionExecutionStatus::Failed) => kpi.actions_failed += 1,
                Some(ActionExecutionStatus::Interrupted) => kpi.actions_interrupted += 1,
                None => {}
            }
        }
    }
}
