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
use harness_core::ogap::{ActionExecutionStatus, GameManifest, ObserveResult};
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

/// Computes a dynamic post-dispatch settle timeout by summing manifest `estimated_duration_ms`
/// across accepted actions (+350ms slack), clamped to `[400ms, 15_000ms]`.
pub(crate) fn compute_settle_budget_ms(
    manifest: &GameManifest,
    accepted: &[(String, String)],
) -> u64 {
    if accepted.is_empty() {
        return 0;
    }
    let sum: u64 = accepted
        .iter()
        .map(|(_, action_name)| {
            manifest
                .action_spec(action_name)
                .and_then(|s| s.estimated_duration_ms)
                .unwrap_or(500)
                .saturating_add(150)
        })
        .sum();
    sum.saturating_add(350).clamp(400, 15_000)
}

/// Returns true for transient queue/rate rejections (`-32005` / `-32004`) that merit one short retry
/// with the exact same `trace_id`.
pub(crate) fn is_retryable_act_error(err_msg: &str) -> bool {
    err_msg.contains("-32005")
        || err_msg.contains("-32004")
        || err_msg.contains("queue full")
        || err_msg.contains("rate limit")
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
    pub actions_accepted: u64,
    pub actions_completed: u64,
    pub actions_failed: u64,
    pub actions_interrupted: u64,
    pub slow_tokens_total: u64,
}

impl SessionKpiAccumulator {
    pub fn build_reflection_context(&self, manifest: &GameManifest) -> ReflectionContext {
        ReflectionContext {
            available_actions: manifest.actions.iter().map(|a| a.name.clone()).collect(),
            decision_contexts: manifest
                .decision_contexts
                .iter()
                .map(|c| c.context_id.clone())
                .collect(),
            session_kpi: Some(json!({
                "ticks": self.ticks,
                "observe_errors": self.observe_errors,
                "reconnects": self.reconnects,
                "deliberation_failures": self.deliberation_failures,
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

#[derive(Default)]
struct ActionOutcomeLedger {
    statuses: HashMap<String, ActionExecutionStatus>,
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
            action_result_notify: Arc::new(tokio::sync::Notify::new()),
            action_result_gen: Arc::new(AtomicU64::new(0)),
            outcomes: Arc::new(Mutex::new(ActionOutcomeLedger::default())),
        }
    }

    pub fn record_event(&self, seq: Option<u64>, is_high_urgency: bool) {
        if let Some(s) = seq {
            self.last_event_seq.fetch_max(s, Ordering::Release);
        }
        self.event_gen.fetch_add(1, Ordering::Release);
        if is_high_urgency {
            self.high_urgency_event_gen.fetch_add(1, Ordering::Release);
            self.high_urgency_notify.notify_waiters();
            self.action_result_notify.notify_waiters();
        }
        self.event_wakeup.notify_waiters();
    }

    pub fn record_action_result(&self, handle: String, status: ActionExecutionStatus) {
        if let Ok(mut guard) = self.outcomes.lock() {
            if !guard.statuses.contains_key(&handle) {
                guard.order.push_back(handle.clone());
                while guard.order.len() > MAX_TRACKED_ACTION_RESULTS {
                    if let Some(old) = guard.order.pop_front() {
                        guard.statuses.remove(&old);
                    }
                }
            }
            guard.statuses.insert(handle, status);
        }
        self.action_result_gen.fetch_add(1, Ordering::Release);
        self.action_result_notify.notify_waiters();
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
            name != "wait" && guard.statuses.get(h) == Some(&ActionExecutionStatus::Completed)
        })
    }

    pub fn tally_outcomes(&self, accepted: &[(String, String)], kpi: &mut SessionKpiAccumulator) {
        let Ok(guard) = self.outcomes.lock() else {
            return;
        };
        for (h, _) in accepted {
            match guard.statuses.get(h) {
                Some(ActionExecutionStatus::Completed) => kpi.actions_completed += 1,
                Some(ActionExecutionStatus::Failed) => kpi.actions_failed += 1,
                Some(ActionExecutionStatus::Interrupted) => kpi.actions_interrupted += 1,
                None => {}
            }
        }
    }
}
