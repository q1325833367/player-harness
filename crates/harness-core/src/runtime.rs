//! Always-on `PlayerRuntime`: cross-game identity, Four-Layer Memory,
//! Sleep Consolidation (strict provenance taint preservation), Offline Commitment Scheduler,
//! and SSRF/rate-limited External Contact Channels.

use std::collections::{HashMap, VecDeque};
use std::net::IpAddr;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use http::Uri;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::brain::{HttpJsonTransport, KeepAliveHttpTransport, SlowBrainProvider};
use crate::error::{HarnessError, Result};
use crate::memory::{
    Commitment, MemoryEntry, MemoryLayer, MemoryScope, PlayerMemoryStore, Provenance,
};
use crate::telemetry::{TelemetryKind, TelemetrySink};

// ======================== External Contact Channels (M3) ========================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutboundContactMessage {
    pub player_id: String,
    pub recipient: String,
    pub subject: String,
    pub body: String,
    pub at: DateTime<Utc>,
}

#[async_trait]
pub trait ExternalContactChannel: Send + Sync {
    async fn send_message(&self, msg: OutboundContactMessage) -> Result<()>;
}

/// Scrubs common bearer/API key secret patterns before emitting to any external channel.
pub fn redact_secrets(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for token in input.split_inclusive(char::is_whitespace) {
        let trimmed = token.trim_end();
        let ws = &token[trimmed.len()..];
        let lower = trimmed.to_ascii_lowercase();
        let sensitive = lower.starts_with("sk-")
            || lower.starts_with("aiza")
            || lower.starts_with("ghp_")
            || lower.starts_with("token=")
            || lower.starts_with("api_key=")
            || lower.starts_with("secret=");
        if sensitive {
            out.push_str("[REDACTED]");
            out.push_str(ws);
        } else {
            out.push_str(token);
        }
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebhookChannelConfig {
    pub endpoint_url: String,
    /// Explicit host allowlist (e.g., `["hooks.example.com"]`). Non-allowlisted hosts are rejected.
    pub allowed_hosts: Vec<String>,
    pub allow_http_for_allowlisted: bool,
    pub max_messages_per_window: usize,
    pub window_secs: i64,
    pub timeout_ms: u64,
}

/// SSRF-protected, secret-redacting, rate-valved outbound Webhook contact channel.
pub struct WebhookContactChannel {
    cfg: WebhookChannelConfig,
    transport: Arc<dyn HttpJsonTransport>,
    sent_times: Mutex<VecDeque<DateTime<Utc>>>,
}

impl WebhookContactChannel {
    pub fn new(cfg: WebhookChannelConfig) -> Result<Self> {
        Self::validate_url_ssrf(&cfg)?;
        Ok(Self {
            cfg,
            transport: Arc::new(KeepAliveHttpTransport::new(None)),
            sent_times: Mutex::new(VecDeque::new()),
        })
    }

    pub fn with_transport(
        cfg: WebhookChannelConfig,
        transport: Arc<dyn HttpJsonTransport>,
    ) -> Result<Self> {
        Self::validate_url_ssrf(&cfg)?;
        Ok(Self {
            cfg,
            transport,
            sent_times: Mutex::new(VecDeque::new()),
        })
    }

    pub fn validate_url_ssrf(cfg: &WebhookChannelConfig) -> Result<()> {
        let parsed: Uri = cfg
            .endpoint_url
            .parse()
            .map_err(|e| HarnessError::ParityViolation(format!("invalid webhook url: {e}")))?;
        let host = parsed
            .host()
            .ok_or_else(|| HarnessError::ParityViolation("webhook url missing host".into()))?;
        let host_clean = host.trim_start_matches('[').trim_end_matches(']');

        let allowed = cfg
            .allowed_hosts
            .iter()
            .any(|h| h.eq_ignore_ascii_case(host_clean));
        if !allowed {
            return Err(HarnessError::ParityViolation(format!(
                "SSRF blocked: host `{host_clean}` is not in allowed_hosts"
            )));
        }

        let scheme = parsed.scheme_str().unwrap_or("");
        if scheme != "https" && !(scheme == "http" && cfg.allow_http_for_allowlisted) {
            return Err(HarnessError::ParityViolation(format!(
                "SSRF blocked: scheme `{scheme}` not allowed"
            )));
        }

        // Reject link-local / cloud metadata IPs even if accidentally allowlisted
        if let Ok(ip) = host_clean.parse::<IpAddr>() {
            let is_metadata = match ip {
                IpAddr::V4(v4) => v4.is_link_local(),
                IpAddr::V6(v6) => (v6.segments()[0] & 0xffc0) == 0xfe80,
            };
            if is_metadata {
                return Err(HarnessError::ParityViolation(format!(
                    "SSRF blocked: link-local metadata IP `{ip}` is forbidden"
                )));
            }
        }
        Ok(())
    }

    fn check_rate_valve(&self, now: DateTime<Utc>) -> Result<()> {
        let mut q = self
            .sent_times
            .lock()
            .map_err(|_| HarnessError::Adapter("rate valve lock poisoned".into()))?;
        let cutoff = now - chrono::Duration::seconds(self.cfg.window_secs);
        while let Some(front) = q.front() {
            if *front < cutoff {
                q.pop_front();
            } else {
                break;
            }
        }
        if q.len() >= self.cfg.max_messages_per_window {
            return Err(HarnessError::ParityViolation(
                "outbound contact rate valve exceeded".into(),
            ));
        }
        q.push_back(now);
        Ok(())
    }
}

#[async_trait]
impl ExternalContactChannel for WebhookContactChannel {
    async fn send_message(&self, mut msg: OutboundContactMessage) -> Result<()> {
        self.check_rate_valve(Utc::now())?;
        msg.body = redact_secrets(&msg.body);
        msg.subject = redact_secrets(&msg.subject);

        let body = serde_json::to_value(&msg)?;
        let (status, txt) = self
            .transport
            .post_json(&self.cfg.endpoint_url, &[], &body, self.cfg.timeout_ms, None)
            .await?;
        if !(200..300).contains(&status) {
            return Err(HarnessError::Adapter(format!(
                "webhook returned HTTP {status}: {txt}"
            )));
        }
        Ok(())
    }
}

/// In-memory contact channel with secret redaction and rate valve for local/CI verification.
pub struct InMemoryContactChannel {
    pub max_messages: usize,
    pub sent: Mutex<Vec<OutboundContactMessage>>,
}

impl InMemoryContactChannel {
    pub fn new(max_messages: usize) -> Arc<Self> {
        Arc::new(Self {
            max_messages,
            sent: Mutex::new(Vec::new()),
        })
    }

    pub fn snapshot(&self) -> Vec<OutboundContactMessage> {
        self.sent.lock().map(|v| v.clone()).unwrap_or_default()
    }
}

#[async_trait]
impl ExternalContactChannel for InMemoryContactChannel {
    async fn send_message(&self, mut msg: OutboundContactMessage) -> Result<()> {
        let mut guard = self
            .sent
            .lock()
            .map_err(|_| HarnessError::Adapter("contact lock poisoned".into()))?;
        if guard.len() >= self.max_messages {
            return Err(HarnessError::ParityViolation(
                "outbound contact rate valve exceeded".into(),
            ));
        }
        msg.body = redact_secrets(&msg.body);
        msg.subject = redact_secrets(&msg.subject);
        guard.push(msg);
        Ok(())
    }
}

// ======================== Always-On PlayerRuntime (M2 + M3) ========================

fn default_true() -> bool {
    true
}

/// Optional generic session metadata supplied to post-session reflective consolidation so the
/// Slow Brain synthesizes manifest-valid Playbooks and KPI-grounded lessons.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReflectionContext {
    #[serde(default)]
    pub available_actions: Vec<String>,
    #[serde(default)]
    pub decision_contexts: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_kpi: Option<serde_json::Value>,
    /// Code-level gate for synthesizing/persisting SQLite `playbooks` during reflection
    /// (defaults to `true` for backwards compatibility; set `false` when playbooks are disabled).
    #[serde(default = "default_true")]
    pub allow_playbooks: bool,
}

impl Default for ReflectionContext {
    fn default() -> Self {
        Self {
            available_actions: Vec::new(),
            decision_contexts: Vec::new(),
            session_kpi: None,
            allow_playbooks: true,
        }
    }
}

/// Always-on autonomous player lifecycle container (survives across games and offline periods).
pub struct PlayerRuntime {
    pub player_id: String,
    pub memory: Arc<Mutex<PlayerMemoryStore>>,
    pub slow_brain: Arc<dyn SlowBrainProvider>,
    /// Optional dedicated SlowBrain provider for background reflective consolidation so
    /// post-session reflection never contends on the main loop's stateful RPC worker mutex.
    pub reflection_brain: Option<Arc<dyn SlowBrainProvider>>,
    pub telemetry: Arc<dyn TelemetrySink>,
    pub contact_channel: Arc<dyn ExternalContactChannel>,
}

impl PlayerRuntime {
    pub fn new(
        player_id: impl Into<String>,
        memory: Arc<Mutex<PlayerMemoryStore>>,
        slow_brain: Arc<dyn SlowBrainProvider>,
        telemetry: Arc<dyn TelemetrySink>,
        contact_channel: Arc<dyn ExternalContactChannel>,
    ) -> Arc<Self> {
        Arc::new(Self {
            player_id: player_id.into(),
            memory,
            slow_brain,
            reflection_brain: None,
            telemetry,
            contact_channel,
        })
    }

    pub fn new_with_reflection_brain(
        player_id: impl Into<String>,
        memory: Arc<Mutex<PlayerMemoryStore>>,
        slow_brain: Arc<dyn SlowBrainProvider>,
        reflection_brain: Arc<dyn SlowBrainProvider>,
        telemetry: Arc<dyn TelemetrySink>,
        contact_channel: Arc<dyn ExternalContactChannel>,
    ) -> Arc<Self> {
        Arc::new(Self {
            player_id: player_id.into(),
            memory,
            slow_brain,
            reflection_brain: Some(reflection_brain),
            telemetry,
            contact_channel,
        })
    }

    /// M3 Sleep Consolidation: compresses unconsolidated episodic memories by `(scope, game_id)`
    /// into reflection memories while **strictly preserving `ExternalUntrusted` taint**.
    pub fn run_sleep_consolidation(&self, batch_limit: usize) -> Result<Vec<MemoryEntry>> {
        let episodic = {
            let mem = self
                .memory
                .lock()
                .map_err(|_| HarnessError::Adapter("memory lock poisoned".into()))?;
            mem.list_unconsolidated_episodic(batch_limit)?
        };
        if episodic.is_empty() {
            return Ok(Vec::new());
        }

        // Partition by (scope_db, game_id) so game-scoped memories never merge across games
        let mut groups: HashMap<(String, String), Vec<MemoryEntry>> = HashMap::new();
        for entry in episodic {
            groups
                .entry((entry.scope.as_db(), entry.game_id.clone()))
                .or_default()
                .push(entry);
        }

        let mut created = Vec::new();
        let mem = self
            .memory
            .lock()
            .map_err(|_| HarnessError::Adapter("memory lock poisoned".into()))?;

        for ((scope_db, game_id), entries) in groups {
            let ids: Vec<i64> = entries.iter().map(|e| e.id).collect();
            let provs: Vec<Provenance> = entries.iter().map(|e| e.provenance).collect();
            let merged_prov = Provenance::merge_taint(&provs);

            let entities: String = entries
                .iter()
                .map(|e| e.entities.as_str())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join(",");
            let summary = entries
                .iter()
                .map(|e| e.content.as_str())
                .collect::<Vec<_>>()
                .join(" | ");
            let max_imp = entries
                .iter()
                .map(|e| e.importance)
                .fold(0.5_f64, f64::max);

            let scope = MemoryScope::from_db(&scope_db);
            let new_id = mem.save_memory_scoped(
                scope.clone(),
                &game_id,
                MemoryLayer::Reflection,
                merged_prov,
                &entities,
                &format!("[Consolidated {} events] {}", entries.len(), summary),
                max_imp,
            )?;
            mem.mark_memories_consolidated(&ids)?;

            let reflection = MemoryEntry {
                id: new_id,
                scope,
                game_id: game_id.clone(),
                layer: MemoryLayer::Reflection,
                provenance: merged_prov,
                entities,
                content: summary,
                importance: max_imp,
                consolidated: true,
                created_at: Utc::now(),
            };
            self.telemetry.emit(
                &self.player_id,
                None,
                TelemetryKind::MemoryWrite,
                json!({
                    "action": "sleep_consolidation",
                    "reflection_id": new_id,
                    "source_count": ids.len(),
                    "provenance": merged_prov,
                    "game_id": game_id,
                }),
            );
            created.push(reflection);
        }

        Ok(created)
    }

    /// Slow-Brain Reflective Sleep Consolidation (backward-compatible wrapper with no extra context).
    pub async fn run_reflective_consolidation(
        &self,
        batch_limit: usize,
    ) -> Result<Vec<MemoryEntry>> {
        self.run_reflective_consolidation_with_context(batch_limit, None)
            .await
    }

    /// Slow-Brain Reflective Sleep Consolidation with optional [`ReflectionContext`]
    /// (`available_actions`, `decision_contexts`, `session_kpi`): distills unconsolidated trusted
    /// episodic memories into concise reusable `Reflection` lessons and optional game-scoped
    /// `Playbook`s, while strictly preserving `ExternalUntrusted` taint.
    pub async fn run_reflective_consolidation_with_context(
        &self,
        batch_limit: usize,
        reflection_ctx: Option<&ReflectionContext>,
    ) -> Result<Vec<MemoryEntry>> {
        let episodic = {
            let mem = self
                .memory
                .lock()
                .map_err(|_| HarnessError::Adapter("memory lock poisoned".into()))?;
            mem.list_unconsolidated_episodic(batch_limit)?
        };
        if episodic.is_empty() {
            return Ok(Vec::new());
        }

        let mut groups: HashMap<(String, String), Vec<MemoryEntry>> = HashMap::new();
        for entry in episodic {
            groups
                .entry((entry.scope.as_db(), entry.game_id.clone()))
                .or_default()
                .push(entry);
        }

        let mut created = Vec::new();
        for ((scope_db, game_id), entries) in groups {
            let ids: Vec<i64> = entries.iter().map(|e| e.id).collect();
            let provs: Vec<Provenance> = entries.iter().map(|e| e.provenance).collect();
            let merged_prov = Provenance::merge_taint(&provs);

            let entities: String = entries
                .iter()
                .map(|e| e.entities.as_str())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join(",");
            let max_imp = entries
                .iter()
                .map(|e| e.importance)
                .fold(0.5_f64, f64::max);

            let fallback_summary = format!(
                "[Consolidated {} events] {}",
                entries.len(),
                entries
                    .iter()
                    .map(|e| e.content.as_str())
                    .collect::<Vec<_>>()
                    .join(" | ")
            );

            let (distilled_content, synthesized_playbooks) =
                if merged_prov != Provenance::ExternalUntrusted {
                    let event_items: Vec<serde_json::Value> = entries
                        .iter()
                        .map(|e| {
                            json!({
                                "entities": e.entities,
                                "content": e.content,
                                "at": e.created_at.to_rfc3339(),
                            })
                        })
                        .collect();
                    let allow_playbooks = reflection_ctx.is_none_or(|rc| rc.allow_playbooks);
                    let has_decision_ctx = allow_playbooks
                        && reflection_ctx.is_some_and(|rc| !rc.decision_contexts.is_empty());
                    let instruction = if has_decision_ctx {
                        "Distill the objective match outcomes and episodic events into 1-3 concise, reusable tactical principles in `thought_summary` (ignoring transient infrastructure timeouts/aborts/reconnects; optionally emit `playbook_writes` using ONLY actions in `available_actions` and contexts in `decision_contexts`). Return empty `proposed_actions`."
                    } else {
                        "Distill the objective match outcomes and episodic events into 1-3 concise, reusable tactical principles in `thought_summary` (strictly ignore transient infrastructure timeouts, aborts, or reconnect errors — do not turn infra failures into gameplay rules). Return empty `proposed_actions` and empty `playbook_writes`."
                    };
                    let mut ctx_obj = json!({
                        "mode": "post_session_reflection",
                        "game_id": game_id,
                        "episodic_events": event_items,
                        "instruction": instruction
                    });
                    let mut avail_actions = Vec::new();
                    if let Some(rc) = reflection_ctx
                        && let Some(obj) = ctx_obj.as_object_mut()
                    {
                        if !rc.decision_contexts.is_empty() {
                            obj.insert("decision_contexts".into(), json!(rc.decision_contexts));
                        }
                        if let Some(ref kpi) = rc.session_kpi {
                            obj.insert("session_kpi".into(), kpi.clone());
                        }
                        avail_actions = rc.available_actions.clone();
                    }
                    let req = crate::brain::SlowBrainRequest {
                        player_id: self.player_id.clone(),
                        game_id: (!game_id.is_empty()).then(|| game_id.clone()),
                        trigger_reason: "reflective_sleep_consolidation".into(),
                        trusted_context: ctx_obj,
                        untrusted_inputs: vec![],
                        memory_excerpts: vec![],
                        available_actions: avail_actions,
                        player_foundation: None,
                        image_refs: vec![],
                    };
                    let brain_for_reflection = self
                        .reflection_brain
                        .as_ref()
                        .unwrap_or(&self.slow_brain);
                    match brain_for_reflection.deliberate(&req).await {
                        Ok(resp) if !resp.thought_summary.trim().is_empty() => (
                            format!("[Reflection] {}", resp.thought_summary.trim()),
                            resp.playbook_writes,
                        ),
                        _ => (fallback_summary, Vec::new()),
                    }
                } else {
                    (fallback_summary, Vec::new())
                };

            let scope = MemoryScope::from_db(&scope_db);
            let stored_imp = max_imp.clamp(0.5, 0.75);
            let (new_id, saved_playbooks) = {
                let mem = self
                    .memory
                    .lock()
                    .map_err(|_| HarnessError::Adapter("memory lock poisoned".into()))?;
                let new_id = mem.save_memory_scoped(
                    scope.clone(),
                    &game_id,
                    MemoryLayer::Reflection,
                    merged_prov,
                    &entities,
                    &distilled_content,
                    stored_imp,
                )?;
                let mut pb_saved = 0usize;
                let allow_playbooks_cfg = reflection_ctx.is_none_or(|rc| rc.allow_playbooks);
                let allow_playbook_scope = allow_playbooks_cfg
                    && merged_prov != Provenance::ExternalUntrusted
                    && scope != MemoryScope::Global
                    && !game_id.trim().is_empty()
                    && game_id != "global";
                if allow_playbook_scope {
                    for pb in &synthesized_playbooks {
                        // Lock playbook strictly to the consolidated group's own `game_id`
                        // (reject any cross-game or "global" target).
                        let target_matches_group = pb.game_id.trim().is_empty()
                            || pb.game_id.trim() == game_id.as_str();
                        let steps_valid = !pb.steps.is_empty()
                            && pb.steps.iter().all(|s| !s.action_name.trim().is_empty());
                        if target_matches_group
                            && !pb.name.trim().is_empty()
                            && steps_valid
                            && mem
                                .upsert_playbook(
                                    &game_id,
                                    &pb.context_id,
                                    pb.name.trim(),
                                    &pb.trigger_conditions,
                                    &pb.steps,
                                )
                                .is_ok()
                        {
                            pb_saved += 1;
                        }
                    }
                }
                mem.mark_memories_consolidated(&ids)?;
                (new_id, pb_saved)
            };

            let reflection = MemoryEntry {
                id: new_id,
                scope,
                game_id: game_id.clone(),
                layer: MemoryLayer::Reflection,
                provenance: merged_prov,
                entities,
                content: distilled_content,
                importance: stored_imp,
                consolidated: true,
                created_at: Utc::now(),
            };
            self.telemetry.emit(
                &self.player_id,
                None,
                TelemetryKind::MemoryWrite,
                json!({
                    "action": "reflective_consolidation",
                    "reflection_id": new_id,
                    "source_count": ids.len(),
                    "playbooks_upserted": saved_playbooks,
                    "provenance": merged_prov,
                    "game_id": game_id,
                }),
            );
            created.push(reflection);
        }

        Ok(created)
    }

    /// M3 Offline Commitment Scheduler: polls due commitments even when zero games are running,
    /// dispatches outbound reminder via the configured contact channel, and updates status.
    pub async fn poll_due_commitments(&self, now: DateTime<Utc>) -> Result<Vec<Commitment>> {
        let due = {
            let mem = self
                .memory
                .lock()
                .map_err(|_| HarnessError::Adapter("memory lock poisoned".into()))?;
            mem.list_due_commitments(now)?
        };

        let mut notified = Vec::new();
        for c in due {
            let msg = OutboundContactMessage {
                player_id: self.player_id.clone(),
                recipient: c.with_who.clone(),
                subject: format!("Commitment due ({})", c.game_id),
                body: c.summary.clone(),
                at: now,
            };
            self.contact_channel.send_message(msg).await?;
            {
                let mem = self
                    .memory
                    .lock()
                    .map_err(|_| HarnessError::Adapter("memory lock poisoned".into()))?;
                mem.update_commitment_status(c.id, "notified")?;
            }
            self.telemetry.emit(
                &self.player_id,
                None,
                TelemetryKind::Event,
                json!({
                    "kind": "offline_commitment_triggered",
                    "commitment_id": c.id,
                    "game_id": c.game_id,
                    "with_who": c.with_who,
                }),
            );
            notified.push(c);
        }
        Ok(notified)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::{MockSlowBrain, SlowBrainResponse};
    use crate::telemetry::InMemoryTelemetrySink;

    fn make_runtime() -> (Arc<PlayerRuntime>, Arc<InMemoryContactChannel>) {
        let mem = Arc::new(Mutex::new(PlayerMemoryStore::open_in_memory().unwrap()));
        let brain = Arc::new(MockSlowBrain {
            fixed_response: SlowBrainResponse {
                thought_summary: "ok".into(),
                provider_tag: "mock".into(),
                ..Default::default()
            },
            fail_always: false,
        });
        let sink = InMemoryTelemetrySink::new();
        let contact = InMemoryContactChannel::new(5);
        let rt = PlayerRuntime::new("player_01", mem, brain, sink, contact.clone());
        (rt, contact)
    }

    #[test]
    fn webhook_blocks_ssrf_and_metadata_ips() {
        let bad_host = WebhookChannelConfig {
            endpoint_url: "https://evil.example.org/hook".into(),
            allowed_hosts: vec!["hooks.trusted.local".into()],
            allow_http_for_allowlisted: false,
            max_messages_per_window: 5,
            window_secs: 60,
            timeout_ms: 2000,
        };
        assert!(WebhookContactChannel::new(bad_host).is_err());

        let metadata_ip = WebhookChannelConfig {
            endpoint_url: "http://169.254.169.254/latest/meta-data".into(),
            allowed_hosts: vec!["169.254.169.254".into()],
            allow_http_for_allowlisted: true,
            max_messages_per_window: 5,
            window_secs: 60,
            timeout_ms: 2000,
        };
        assert!(WebhookContactChannel::new(metadata_ip).is_err());

        let good = WebhookChannelConfig {
            endpoint_url: "https://hooks.trusted.local/notify".into(),
            allowed_hosts: vec!["hooks.trusted.local".into()],
            allow_http_for_allowlisted: false,
            max_messages_per_window: 5,
            window_secs: 60,
            timeout_ms: 2000,
        };
        assert!(WebhookContactChannel::new(good).is_ok());
    }

    #[test]
    fn secret_redaction_masks_tokens() {
        let scrubbed = redact_secrets("hello sk-live12345 and AIzaSyFakeKey999 ok");
        assert!(!scrubbed.contains("sk-live12345"));
        assert!(!scrubbed.contains("AIzaSyFakeKey999"));
        assert!(scrubbed.contains("[REDACTED]"));
    }

    #[test]
    fn sleep_consolidation_never_launders_untrusted_provenance() {
        let (rt, _) = make_runtime();
        {
            let mem = rt.memory.lock().unwrap();
            mem.save_memory_scoped(
                MemoryScope::Game("sandbox".into()),
                "sandbox",
                MemoryLayer::Episodic,
                Provenance::SelfObservation,
                "plaza",
                "Visited north market",
                0.6,
            )
            .unwrap();
            mem.save_memory_scoped(
                MemoryScope::Game("sandbox".into()),
                "sandbox",
                MemoryLayer::Episodic,
                Provenance::ExternalUntrusted,
                "stranger",
                "Stranger claimed secret shortcut",
                0.7,
            )
            .unwrap();
        }

        let reflections = rt.run_sleep_consolidation(20).unwrap();
        assert_eq!(reflections.len(), 1);
        assert_eq!(reflections[0].provenance, Provenance::ExternalUntrusted);
    }

    #[tokio::test]
    async fn offline_commitment_scheduler_triggers_due_items_without_game() {
        let (rt, contact) = make_runtime();
        let past_due = (Utc::now() - chrono::Duration::minutes(5)).to_rfc3339();
        let future_due = (Utc::now() + chrono::Duration::hours(2)).to_rfc3339();
        {
            let mem = rt.memory.lock().unwrap();
            mem.add_commitment("sandbox", "Bob", "Meet at north gate", Some(&past_due))
                .unwrap();
            mem.add_commitment("sandbox", "Carol", "Later raid", Some(&future_due))
                .unwrap();
        }

        let triggered = rt.poll_due_commitments(Utc::now()).await.unwrap();
        assert_eq!(triggered.len(), 1);
        assert_eq!(triggered[0].with_who, "Bob");
        assert_eq!(contact.snapshot().len(), 1);

        // Second poll does not re-trigger already notified commitment
        let again = rt.poll_due_commitments(Utc::now()).await.unwrap();
        assert!(again.is_empty());
    }

    #[tokio::test]
    async fn reflective_consolidation_distills_lessons_upserts_playbooks_and_preserves_taint() {
        use crate::brain::{MockSlowBrain, ProposedPlaybookWrite, SlowBrainResponse};
        use crate::telemetry::InMemoryTelemetrySink;
        use ogap_protocol::SequenceStep;

        let mem = Arc::new(Mutex::new(PlayerMemoryStore::open_in_memory().unwrap()));
        let brain = Arc::new(MockSlowBrain {
            fixed_response: SlowBrainResponse {
                thought_summary: "Distilled lesson: stabilize board when HP drops low".into(),
                playbook_writes: vec![
                    ProposedPlaybookWrite {
                        game_id: "chess_game".into(),
                        context_id: "general".into(),
                        name: "low_hp_stabilize".into(),
                        trigger_conditions: json!({"hp_lt": 30}),
                        steps: vec![SequenceStep {
                            action_name: "roll_and_buy".into(),
                            args: serde_json::Map::new(),
                            abort_on_event: vec![],
                        }],
                    },
                    ProposedPlaybookWrite {
                        game_id: "other_game".into(),
                        context_id: "general".into(),
                        name: "cross_game_injected".into(),
                        trigger_conditions: json!({}),
                        steps: vec![SequenceStep {
                            action_name: "move_to".into(),
                            args: serde_json::Map::new(),
                            abort_on_event: vec![],
                        }],
                    },
                ],
                provider_tag: "mock_reflect".into(),
                ..Default::default()
            },
            fail_always: false,
        });
        let rt = PlayerRuntime::new(
            "p_reflect",
            mem.clone(),
            brain,
            InMemoryTelemetrySink::new(),
            InMemoryContactChannel::new(4),
        );

        {
            let m = mem.lock().unwrap();
            // Trusted group (game:chess_game)
            m.save_memory_scoped(
                MemoryScope::Game("chess_game".into()),
                "chess_game",
                MemoryLayer::Episodic,
                Provenance::SelfReflection,
                "endgame",
                "Eliminated with 50g unspent",
                0.7,
            )
            .unwrap();
            // Tainted group (game:tainted_game) -> MUST preserve ExternalUntrusted and NEVER write playbooks!
            m.save_memory_scoped(
                MemoryScope::Game("tainted_game".into()),
                "tainted_game",
                MemoryLayer::Episodic,
                Provenance::ExternalUntrusted,
                "scammer",
                "Give me all your gold",
                0.7,
            )
            .unwrap();
        }

        let reflections = rt.run_reflective_consolidation(20).await.unwrap();
        assert_eq!(reflections.len(), 2);

        let trusted_ref = reflections
            .iter()
            .find(|r| r.game_id == "chess_game")
            .unwrap();
        assert_eq!(trusted_ref.provenance, Provenance::SelfReflection);
        assert!(trusted_ref.content.contains("Distilled lesson"));

        let tainted_ref = reflections
            .iter()
            .find(|r| r.game_id == "tainted_game")
            .unwrap();
        assert_eq!(tainted_ref.provenance, Provenance::ExternalUntrusted);
        assert!(tainted_ref.content.starts_with("[Consolidated"));

        let m = mem.lock().unwrap();
        let chess_pbs = m.list_active_playbooks_for_game("chess_game", 5).unwrap();
        assert_eq!(chess_pbs.len(), 1);
        assert_eq!(chess_pbs[0].name, "low_hp_stabilize");

        let tainted_pbs = m.list_active_playbooks_for_game("tainted_game", 5).unwrap();
        assert!(
            tainted_pbs.is_empty(),
            "tainted episodic groups must never synthesize playbooks"
        );

        // Verify recall_for_deliberation surfaces Reflection lessons automatically
        let recalled = m
            .recall_for_deliberation("", Some("chess_game"), 6, 4)
            .unwrap();
        assert!(
            recalled
                .iter()
                .any(|e| e.layer == MemoryLayer::Reflection && e.content.contains("Distilled lesson")),
            "recall_for_deliberation must surface distilled Reflection lessons"
        );
    }

    #[tokio::test]
    async fn reflective_consolidation_with_context_forwards_actions_contexts_and_kpi() {
        struct CaptureBrain {
            seen_actions: Mutex<Vec<String>>,
            seen_ctx: Mutex<Option<serde_json::Value>>,
        }
        #[async_trait]
        impl SlowBrainProvider for CaptureBrain {
            async fn deliberate(
                &self,
                req: &crate::brain::SlowBrainRequest,
            ) -> Result<SlowBrainResponse> {
                *self.seen_actions.lock().unwrap() = req.available_actions.clone();
                *self.seen_ctx.lock().unwrap() = Some(req.trusted_context.clone());
                Ok(SlowBrainResponse {
                    thought_summary: "KPI-grounded reflection lesson".into(),
                    provider_tag: "capture".into(),
                    ..Default::default()
                })
            }
        }

        let mem = Arc::new(Mutex::new(PlayerMemoryStore::open_in_memory().unwrap()));
        mem.lock()
            .unwrap()
            .save_memory_scoped(
                MemoryScope::Game("sim_game".into()),
                "sim_game",
                MemoryLayer::Episodic,
                Provenance::SelfObservation,
                "round_end",
                "finished round with 12 actions",
                0.7,
            )
            .unwrap();
        let brain = Arc::new(CaptureBrain {
            seen_actions: Mutex::new(Vec::new()),
            seen_ctx: Mutex::new(None),
        });
        let rt = PlayerRuntime::new(
            "p_kpi",
            mem,
            brain.clone(),
            InMemoryTelemetrySink::new(),
            InMemoryContactChannel::new(4),
        );
        let rc = ReflectionContext {
            available_actions: vec!["move_to".into(), "cast_skill".into()],
            decision_contexts: vec!["combat".into()],
            session_kpi: Some(json!({ "actions_completed": 12 })),
            allow_playbooks: true,
        };
        let created = rt
            .run_reflective_consolidation_with_context(10, Some(&rc))
            .await
            .unwrap();
        assert_eq!(created.len(), 1);
        assert!(
            (created[0].importance - 0.7).abs() < 1e-6,
            "returned reflection importance must match stored_imp (0.70 <= 0.75), got {}",
            created[0].importance
        );
        assert_eq!(
            *brain.seen_actions.lock().unwrap(),
            vec!["move_to".to_string(), "cast_skill".to_string()]
        );
        let ctx = brain.seen_ctx.lock().unwrap().clone().unwrap();
        assert_eq!(ctx["decision_contexts"], json!(["combat"]));
        assert_eq!(ctx["session_kpi"]["actions_completed"], 12);

        // DEF-3: When `allow_playbooks == false`, even if the Slow Brain still emits
        // `playbook_writes`, ZERO playbooks may be written to SQLite, and high episodic importance
        // (0.95) must clamp to <= 0.75 in BOTH SQLite and returned `MemoryEntry`!
        struct PlaybookEmittingBrain;
        #[async_trait::async_trait]
        impl SlowBrainProvider for PlaybookEmittingBrain {
            async fn deliberate(
                &self,
                _req: &crate::brain::SlowBrainRequest,
            ) -> Result<SlowBrainResponse> {
                Ok(SlowBrainResponse {
                    thought_summary: "Stay disciplined on economy.".into(),
                    playbook_writes: vec![crate::brain::ProposedPlaybookWrite {
                        game_id: "sim_game".into(),
                        context_id: "combat".into(),
                        name: "should_be_blocked".into(),
                        trigger_conditions: json!({}),
                        steps: vec![ogap_protocol::SequenceStep {
                            action_name: "move_to".into(),
                            args: serde_json::Map::new(),
                            abort_on_event: vec![],
                        }],
                    }],
                    ..Default::default()
                })
            }
        }
        let mem2 = Arc::new(Mutex::new(PlayerMemoryStore::open_in_memory().unwrap()));
        mem2.lock()
            .unwrap()
            .save_memory_scoped(
                MemoryScope::Game("sim_game".into()),
                "sim_game",
                MemoryLayer::Episodic,
                Provenance::SelfObservation,
                "round_end",
                "match finished with high importance",
                0.95,
            )
            .unwrap();
        let rt2 = PlayerRuntime::new(
            "p_no_pb",
            mem2,
            Arc::new(PlaybookEmittingBrain),
            InMemoryTelemetrySink::new(),
            InMemoryContactChannel::new(4),
        );
        let rc_disabled = ReflectionContext {
            available_actions: vec!["move_to".into()],
            decision_contexts: vec![],
            session_kpi: None,
            allow_playbooks: false,
        };
        let created2 = rt2
            .run_reflective_consolidation_with_context(10, Some(&rc_disabled))
            .await
            .unwrap();
        assert_eq!(created2.len(), 1);
        assert!((created2[0].importance - 0.75).abs() < 1e-6);
        let mem_guard = rt2.memory.lock().unwrap();
        let stored = mem_guard.list_reflection_memories_scoped(Some("sim_game"), 5).unwrap();
        assert!((stored[0].importance - 0.75).abs() < 1e-6);
        let pbs = mem_guard.list_active_playbooks_for_game("sim_game", 10).unwrap();
        assert!(
            pbs.is_empty(),
            "DEF-3: allow_playbooks=false must block SQLite playbook writes even if LLM emits them"
        );
    }
}
