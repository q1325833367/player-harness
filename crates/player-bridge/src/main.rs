//! Zero-hardcoding, configuration-driven autonomous AI player runner (`player-bridge`).
//!
//! Reads an external player profile JSON + optional `.env.local` secrets file, instantiates
//! configured `SlowBrainProvider` (with optional fallback) + `DecisionBrainProvider`, connects
//! to any OGAP v0.2 WebSocket plugin, and drives the observe -> deliberate -> act -> Playbook
//! causal feedback loop.

mod loop_helpers;

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use chrono::Utc;
use harness_core::ogap::{
    ActionExecutionStatus, ActionResultNotification, CancelParams, DecisionFrame,
    ERR_SESSION_EXPIRED, ImageRef, METHOD_ACTION_RESULT, METHOD_DECISION_FRAME, METHOD_EVENT,
    MockOgapPlugin, ObserveParams, OgapPlugin, PlayerAuth, PlayerAuthKind, WsOgapPluginClient,
};
use harness_core::{
    CancelToken, CandidateKind, CartridgeCatalog, CartridgeEntry, ChannelsConfig, CliRpcConfig,
    CliRpcSlowBrain, CliSubprocessConfig, CliSubprocessSlowBrain, DecisionBrainProvider,
    DecisionCandidate, DecisionQuery, DisabledDecisionBrain, ESCALATE_UNKNOWN_CANDIDATE,
    FallbackSlowBrain, HttpDecisionsConfig, HttpDecisionsProvider, InMemoryTelemetrySink,
    JsonlTelemetrySink, MemoryLayer, MemoryScope, MockSlowBrain, MultiChannelRouter,
    OpenAiCompatConfig, OpenAiCompatSlowBrain, PlayerMemoryStore, PlayerRuntime, Provenance,
    RiskGovernorConfig, SessionControlCommand, SessionRuntime, SlowBrainProvider, SlowBrainRequest,
    SlowBrainResponse, TelemetryKind, TelemetrySink, TokenUsage, UntrustedSnippet,
};
use loop_helpers::{
    BridgeSignals, MatchLedgerTracker, MatchSceneTransition, ReconnectState, SessionKpiAccumulator,
    TurnCadenceOutcome, build_compact_action_specs, build_deliberation_query_hint,
    canonicalize_meta_for_stall_guard, compute_cadence_sleep_ms,
    compute_settle_budget_ms_with_args, drain_pending_kpi_with_wait,
    filter_valid_playbooks_for_scene, hash_local_image_ref_fnv64, is_retryable_act_error,
    is_transient_display_paused_error, should_reset_terminal_reflection, validate_playbook_steps,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tracing_subscriber::EnvFilter;
use uuid::Uuid;

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum SlowBrainSpec {
    CliSubprocess(CliSubprocessConfig),
    CliRpc(CliRpcConfig),
    OpenaiCompat(OpenAiCompatConfig),
    Mock {
        #[serde(default)]
        thought: String,
    },
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum DecisionBrainSpec {
    HttpDecisions(HttpDecisionsConfig),
    Disabled,
}

#[derive(Debug, Deserialize)]
struct AuthSpec {
    #[serde(default = "default_auth_kind")]
    kind: PlayerAuthKind,
    account_id: String,
    secret_env: String,
}

fn default_auth_kind() -> PlayerAuthKind {
    PlayerAuthKind::PlayerCredentials
}

#[derive(Debug, Deserialize)]
struct StallGuardConfig {
    /// Consecutive identical action/state repeats before injecting factual repetition notice and backing off.
    #[serde(default = "default_repeat_threshold")]
    repeat_threshold: u32,
    /// Upper bound for adaptive backoff sleep between ticks when stalled/idle.
    #[serde(default = "default_max_backoff_ms")]
    max_backoff_ms: u64,
    /// Volatile keys stripped recursively before computing `StallGuard` state signatures.
    #[serde(default = "default_ignore_volatile_keys")]
    ignore_volatile_keys: Vec<String>,
    /// Terminal scene identifiers that trigger post-session stance clearing & single reflection.
    #[serde(default = "default_terminal_scenes")]
    terminal_scenes: Vec<String>,
    /// Active gameplay scene identifiers that re-arm terminal reflection for the next session
    /// (prevents transient `unknown`/`mode_select`/`lobby` blips between terminal screens from
    /// firing duplicate reflections).
    #[serde(default = "default_active_gameplay_scenes")]
    active_gameplay_scenes: Vec<String>,
}

impl Default for StallGuardConfig {
    fn default() -> Self {
        Self {
            repeat_threshold: default_repeat_threshold(),
            max_backoff_ms: default_max_backoff_ms(),
            ignore_volatile_keys: default_ignore_volatile_keys(),
            terminal_scenes: default_terminal_scenes(),
            active_gameplay_scenes: default_active_gameplay_scenes(),
        }
    }
}

fn default_repeat_threshold() -> u32 {
    3
}

fn default_max_backoff_ms() -> u64 {
    60_000
}

fn default_ignore_volatile_keys() -> Vec<String> {
    vec![
        "countdown_sec".into(),
        "window_remaining_ms".into(),
        "timestamp".into(),
        "frame_seq".into(),
        "captured_at".into(),
        "latency_ms".into(),
        "elapsed_ms".into(),
        "last_action_error".into(),
    ]
}

fn default_terminal_scenes() -> Vec<String> {
    vec![
        "post_match".into(),
        "game_over".into(),
        "match_ended".into(),
    ]
}

fn default_active_gameplay_scenes() -> Vec<String> {
    vec![
        "in_match".into(),
        "in_game".into(),
        "playing".into(),
        "combat".into(),
        "active_match".into(),
        "gameplay".into(),
    ]
}

#[derive(Debug, Deserialize)]
struct PlayerBridgeConfig {
    player_id: String,
    #[serde(default)]
    plugin_ws: Option<String>,
    #[serde(default)]
    proxy_url: Option<String>,
    #[serde(default)]
    proxy_url_env: Option<String>,
    auth: AuthSpec,
    #[serde(default)]
    memory_db: Option<String>,
    #[serde(default)]
    telemetry_log: Option<String>,
    #[serde(default = "default_tick_ms")]
    tick_interval_ms: u64,
    /// Optional low-latency interval (ms) used immediately after productive non-wait actions.
    #[serde(default)]
    active_tick_interval_ms: Option<u64>,
    /// Optional relaxed interval (ms) used when the player is passively waiting (wakes instantly on OGAP events).
    #[serde(default)]
    idle_tick_interval_ms: Option<u64>,
    #[serde(default)]
    stall_guard: StallGuardConfig,
    slow_brain: SlowBrainSpec,
    #[serde(default)]
    slow_brain_deep: Option<SlowBrainSpec>,
    #[serde(default)]
    slow_brain_fallback: Option<SlowBrainSpec>,
    #[serde(default = "default_decision_spec")]
    decision_brain: DecisionBrainSpec,
    #[serde(default)]
    risk_governor: RiskGovernorConfig,
    #[serde(default)]
    channels: Option<ChannelsConfig>,
    /// Optional custom Player Sovereignty foundation rule (defaults to built-in `DEFAULT_PLAYER_FOUNDATION`).
    #[serde(default)]
    player_foundation: Option<String>,
    /// Optional external UTF-8 file supplying the versioned player foundation (resolved relative to config dir first).
    #[serde(default)]
    player_foundation_file: Option<String>,
    /// Operator-whitelisted game cartridges available for autonomous login (`mount`), logout (`unmount`),
    /// and game switching (`switch`).
    #[serde(default)]
    cartridges: Vec<CartridgeEntry>,
    /// Optional `game_id` from `cartridges` to mount immediately on startup.
    #[serde(default)]
    initial_game_id: Option<String>,
    /// Opt-in flag for learned Playbook recall & writes (disabled by default to avoid
    /// injecting empty/stale playbook scaffolding when Playbooks are unused).
    #[serde(default)]
    enable_playbooks: bool,
    /// Per-turn recall cap for Semantic SQLite knowledge chunks (default 32; set 0 in
    /// direct-vision mode to avoid injecting obsolete OCR manuals).
    #[serde(default = "default_max_semantic_memories")]
    max_semantic_memories: usize,
    #[serde(default = "default_max_dynamic_memories")]
    max_episodic_memories: usize,
    #[serde(default = "default_max_dynamic_memories")]
    max_reflection_memories: usize,
    /// Optional directory for per-match rolling notebooks (`notes.md`) and single-match logs (`match.jsonl`).
    #[serde(default)]
    match_log_dir: Option<String>,
    /// Optional path for the cross-match global log (`global_log.jsonl`).
    #[serde(default)]
    global_log: Option<String>,
    /// Optional cap on completed matches before exiting cleanly (with WAL checkpoint).
    #[serde(default)]
    max_matches: Option<u64>,
}

fn default_max_semantic_memories() -> usize {
    32
}

fn default_max_dynamic_memories() -> usize {
    4
}

fn default_tick_ms() -> u64 {
    5000
}

fn default_decision_spec() -> DecisionBrainSpec {
    DecisionBrainSpec::Disabled
}

fn load_env_file(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    if !path.exists() {
        return Ok(());
    }
    let content = std::fs::read_to_string(path)?;
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = trimmed.split_once('=') {
            let key = k.trim();
            let val = v.trim().trim_matches('"').trim_matches('\'');
            if !key.is_empty() && std::env::var_os(key).is_none() {
                // SAFETY: executed single-threaded during startup before spawning tasks.
                unsafe { std::env::set_var(key, val) };
            }
        }
    }
    Ok(())
}

fn build_slow_brain(
    spec: SlowBrainSpec,
    default_proxy: Option<&str>,
) -> Arc<dyn SlowBrainProvider> {
    match spec {
        SlowBrainSpec::CliSubprocess(mut cfg) => {
            if cfg.proxy_url.is_none() {
                cfg.proxy_url = default_proxy.map(str::to_string);
            }
            Arc::new(CliSubprocessSlowBrain::new(cfg))
        }
        SlowBrainSpec::CliRpc(mut cfg) => {
            if cfg.proxy_url.is_none() {
                cfg.proxy_url = default_proxy.map(str::to_string);
            }
            Arc::new(CliRpcSlowBrain::new(cfg))
        }
        SlowBrainSpec::OpenaiCompat(mut cfg) => {
            if cfg.proxy_url.is_none() {
                cfg.proxy_url = default_proxy.map(str::to_string);
            }
            Arc::new(OpenAiCompatSlowBrain::new(cfg))
        }
        SlowBrainSpec::Mock { thought } => Arc::new(MockSlowBrain {
            fixed_response: SlowBrainResponse {
                thought_summary: if thought.is_empty() {
                    "observing environment".into()
                } else {
                    thought
                },
                provider_tag: "mock".into(),
                ..Default::default()
            },
            fail_always: false,
        }),
    }
}

fn build_decision_brain(
    spec: DecisionBrainSpec,
    default_proxy: Option<&str>,
) -> Arc<dyn DecisionBrainProvider> {
    match spec {
        DecisionBrainSpec::HttpDecisions(mut cfg) => {
            if cfg.proxy_url.is_none() {
                cfg.proxy_url = default_proxy.map(str::to_string);
            }
            Arc::new(HttpDecisionsProvider::new(cfg))
        }
        DecisionBrainSpec::Disabled => Arc::new(DisabledDecisionBrain),
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let config_path = arg_value(&args, "--config").unwrap_or_else(|| "players/player_01.json".into());
    let env_file = arg_value(&args, "--env-file").unwrap_or_else(|| ".env.local".into());
    let plugin_ws_override = arg_value(&args, "--plugin-ws");
    let proxy_override = arg_value(&args, "--proxy");
    let test_brains = args.iter().any(|a| a == "--test-brains");
    let eval_cases_path = arg_value(&args, "--eval-cases");
    let eval_filter = arg_value(&args, "--eval-filter");
    let start_offline = args.iter().any(|a| a == "--start-offline");
    let max_ticks = arg_value(&args, "--max-ticks").and_then(|s| s.parse::<u64>().ok());
    let max_matches_override = arg_value(&args, "--max-matches").and_then(|s| s.parse::<u64>().ok());

    load_env_file(Path::new(&env_file))?;

    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let raw_cfg = std::fs::read_to_string(&config_path)
        .map_err(|e| format!("failed to read config `{config_path}`: {e}"))?;
    let cfg: PlayerBridgeConfig = serde_json::from_str(&raw_cfg)
        .map_err(|e| format!("invalid JSON in `{config_path}`: {e}"))?;
    let effective_foundation = resolve_player_foundation(&cfg, Path::new(&config_path))
        .map_err(|e| format!("failed to resolve player foundation: {e}"))?;
    if let Some(ref fpath) = cfg.player_foundation_file {
        tracing::info!(file = %fpath, chars = effective_foundation.as_ref().map_or(0, String::len), "loaded versioned player_foundation_file");
    }

    let resolved_proxy = proxy_override
        .or(cfg.proxy_url.clone())
        .or_else(|| {
            cfg.proxy_url_env
                .as_deref()
                .and_then(|k| std::env::var(k).ok())
                .filter(|v| !v.trim().is_empty())
        });
    if let Some(ref p) = resolved_proxy {
        tracing::info!(proxy = %p, "configured outbound proxy for brain providers");
    }

    let primary_slow = build_slow_brain(cfg.slow_brain.clone(), resolved_proxy.as_deref());
    let reflection_slow = build_slow_brain(cfg.slow_brain.clone(), resolved_proxy.as_deref());
    let slow_brain: Arc<dyn SlowBrainProvider> = match cfg.slow_brain_fallback.clone() {
        Some(fb) => Arc::new(FallbackSlowBrain::new(
            primary_slow,
            build_slow_brain(fb, resolved_proxy.as_deref()),
        )),
        None => primary_slow,
    };
    let slow_brain_deep: Option<Arc<dyn SlowBrainProvider>> = cfg.slow_brain_deep.clone().map(|ds| {
        let deep = build_slow_brain(ds, resolved_proxy.as_deref());
        Arc::new(FallbackSlowBrain::new(deep, slow_brain.clone())) as Arc<dyn SlowBrainProvider>
    });
    if slow_brain_deep.is_some() {
        tracing::info!("tiered slow_brain_deep provider enabled for high_stakes/modal turns");
    }
    let decision_brain = build_decision_brain(cfg.decision_brain, resolved_proxy.as_deref());

    if let Some(ref ep) = eval_cases_path {
        let failed = run_eval_cases(
            Path::new(ep),
            eval_filter.as_deref(),
            &cfg.player_id,
            effective_foundation.as_deref(),
            slow_brain.as_ref(),
            slow_brain_deep.as_deref(),
        )
        .await?;
        if failed > 0 {
            std::process::exit(1);
        }
        return Ok(());
    }

    if test_brains {
        run_brain_self_test(&cfg.player_id, slow_brain.as_ref(), decision_brain.as_ref()).await?;
        return Ok(());
    }

    let memory = match &cfg.memory_db {
        Some(p) => {
            if let Some(parent) = Path::new(p).parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            PlayerMemoryStore::open(p)?
        }
        None => PlayerMemoryStore::open_in_memory()?,
    };
    let telemetry: Arc<dyn TelemetrySink> = match &cfg.telemetry_log {
        Some(p) => JsonlTelemetrySink::open(p)?,
        None => InMemoryTelemetrySink::new(),
    };
    let contact = MultiChannelRouter::new(
        cfg.channels.unwrap_or_default(),
        resolved_proxy.clone(),
    );

    let player = PlayerRuntime::new_with_reflection_brain(
        cfg.player_id.clone(),
        Arc::new(Mutex::new(memory)),
        slow_brain.clone(),
        reflection_slow,
        telemetry,
        contact,
    );

    let secret = std::env::var(&cfg.auth.secret_env).unwrap_or_else(|_| "local_dev_secret".into());
    let auth_template = PlayerAuth {
        kind: cfg.auth.kind,
        account_id: cfg.auth.account_id.clone(),
        secret,
    };

    // Build operator-whitelisted CartridgeCatalog (backwards-compatible with single `plugin_ws`)
    let mut cartridge_entries = cfg.cartridges.clone();
    if let Some(ref ws_override) = plugin_ws_override {
        cartridge_entries.insert(
            0,
            CartridgeEntry {
                game_id: "cli_override".into(),
                display_name: "CLI Override Game".into(),
                plugin_ws: ws_override.clone(),
                description: "Mounted via --plugin-ws".into(),
                enabled: true,
            },
        );
    } else if cartridge_entries.is_empty() {
        let ws = cfg.plugin_ws.clone().unwrap_or_else(|| "mock".into());
        cartridge_entries.push(CartridgeEntry {
            game_id: if ws == "mock" {
                "sandbox-mock-2d".into()
            } else {
                "default".into()
            },
            display_name: "Default Game".into(),
            plugin_ws: ws,
            description: "Configured default OGAP v0.2 cartridge".into(),
            enabled: true,
        });
    }
    let catalog = CartridgeCatalog::new(cartridge_entries);
    let signals = BridgeSignals::new();

    let mut mounted_entry: Option<CartridgeEntry> = None;
    let mut mounted: Option<MountedCartridge> = if start_offline {
        tracing::info!(
            player_id = %cfg.player_id,
            cartridges = catalog.summary_for_brain().len(),
            "starting in out-of-game standby; player may mount whitelisted cartridges autonomously"
        );
        None
    } else {
        let initial_entry = cfg
            .initial_game_id
            .as_deref()
            .and_then(|gid| catalog.find_enabled(gid))
            .or_else(|| catalog.entries.iter().find(|e| e.enabled))
            .cloned();
        match initial_entry {
            Some(entry) => {
                let m = mount_cartridge_entry(
                    &entry,
                    player.clone(),
                    decision_brain.clone(),
                    auth_template.clone(),
                    cfg.risk_governor.clone(),
                    signals.clone(),
                    None,
                    None,
                )
                .await?;
                mounted_entry = Some(entry);
                Some(m)
            }
            None => None,
        }
    };

    // Main slow-brain autonomous deliberation, cartridge lifecycle & offline commitment loop.
    // Graceful shutdown watcher: catches Ctrl+C (and Ctrl+Break on Windows) so mounted sessions
    // disconnect cleanly and SQLite WAL checkpoints to 0 B automatically.
    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_notify = Arc::new(tokio::sync::Notify::new());
    {
        let sd = shutdown.clone();
        let sn = shutdown_notify.clone();
        tokio::spawn(async move {
            await_shutdown_signal().await;
            tracing::info!("received shutdown signal; exiting autonomous loop cleanly");
            sd.store(true, Ordering::Release);
            sn.notify_waiters();
        });
    }

    let mut session_slow_usage = TokenUsage::default();
    let mut session_kpi = SessionKpiAccumulator::default();
    let mut pending_kpi_handles: Vec<String> = Vec::new();
    let mut recent_action_outcomes: VecDeque<Value> = VecDeque::new();
    let default_log_parent = cfg
        .telemetry_log
        .as_deref()
        .and_then(|p| Path::new(p).parent())
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf);
    let matches_dir = cfg
        .match_log_dir
        .as_ref()
        .map(PathBuf::from)
        .or_else(|| default_log_parent.as_ref().map(|p| p.join("matches")));
    let global_log_path = cfg
        .global_log
        .as_ref()
        .map(PathBuf::from)
        .or_else(|| default_log_parent.as_ref().map(|p| p.join("global_log.jsonl")));
    let mut match_ledger = MatchLedgerTracker::new(matches_dir, global_log_path);
    let effective_max_matches = max_matches_override.or(cfg.max_matches);
    let mut completed_matches: u64 = 0;
    let mut tick: u64 = 0;
    let mut last_loop_sig = String::new();
    let mut repeat_count: u32 = 0;
    let mut consecutive_fail_turns: u32 = 0;
    let mut observe_err_streak: u32 = 0;
    let mut pending_reconnect: Option<ReconnectState> = None;
    let mut reflected_in_terminal_scene = false;
    let consolidating = Arc::new(AtomicBool::new(false));
    loop {
        if shutdown.load(Ordering::Acquire) {
            break;
        }
        if let Some(limit) = max_ticks
            && tick >= limit
        {
            break;
        }
        tick += 1;
        session_kpi.ticks += 1;

        let _ = player.poll_due_commitments(Utc::now()).await;

        // SSoT reconnect retry path: if an active plugin session disconnected, retry with
        // bounded exponential backoff using saved `resume_session_id` + `last_acked_seq`
        // instead of ever falling into 60s out-of-game standby on the first failed attempt.
        if mounted.is_none()
            && let (Some(entry), Some(rc)) = (mounted_entry.as_ref(), pending_reconnect.as_mut())
        {
            match mount_cartridge_entry(
                entry,
                player.clone(),
                decision_brain.clone(),
                auth_template.clone(),
                cfg.risk_governor.clone(),
                signals.clone(),
                Some(rc.resume_session_id.clone()),
                rc.last_acked_seq,
            )
            .await
            {
                Ok(reconnected) => {
                    session_kpi.reconnects += 1;
                    observe_err_streak = 0;
                    pending_reconnect = None;
                    tracing::info!(
                        session_id = %reconnected.session.session_id,
                        "reconnected to OGAP plugin with session resume"
                    );
                    mounted = Some(reconnected);
                }
                Err(re) => {
                    let backoff_ms = rc.next_backoff_ms();
                    tracing::warn!(
                        attempt = rc.attempts,
                        backoff_ms,
                        error = %re,
                        "plugin auto-reconnect attempt failed; retrying with backoff"
                    );
                    if sleep_or_shutdown(Duration::from_millis(backoff_ms), &shutdown, &shutdown_notify).await {
                        break;
                    }
                    continue;
                }
            }
        }

        // Snapshot event generation BEFORE `observe()` so events arriving mid-deliberation or
        // during settle are NEVER swallowed by `idle_ms` sleeps.
        let tick_obs_event_gen = signals.event_gen.load(Ordering::Acquire);
        let mut action_sig = String::new();
        let mut turn_outcome = TurnCadenceOutcome::PassiveWait;
        let mut suggested_wait_ms: Option<u64> = None;
        let mut in_terminal_scene = false;
        let mut in_active_gameplay_scene = false;
        let mut in_prep_phase = false;
        let mut in_early_arena_no_shop = false;
        let mut needs_immediate_followup = false;
        let mut match_just_closed = false;
        let mut closed_match_kpi: Option<SessionKpiAccumulator> = None;
        let mut pending_control: Option<SessionControlCommand> = None;

        if let Some(ref current) = mounted {
            let obs = match current
                .plugin
                .observe(ObserveParams {
                    session_id: current.session.session_id.clone(),
                    channel: None,
                })
                .await
            {
                Ok(o) => {
                    observe_err_streak = 0;
                    o
                }
                Err(e) => {
                    observe_err_streak = observe_err_streak.saturating_add(1);
                    session_kpi.observe_errors += 1;
                    tracing::warn!(
                        tick,
                        code = e.code,
                        streak = observe_err_streak,
                        error = %e.message,
                        "observe failed transiently; backing off instead of terminating"
                    );
                    let display_paused = is_transient_display_paused_error(&e.message);
                    let needs_reconnect = e.code == ERR_SESSION_EXPIRED
                        || (!display_paused && observe_err_streak >= 3);
                    let max_backoff = if display_paused { 10_000 } else { 5_000 };
                    let backoff_ms = 500u64
                        .saturating_mul(1u64 << observe_err_streak.saturating_sub(1).min(5))
                        .min(max_backoff);
                    if needs_reconnect && mounted_entry.is_some() {
                        let prev_sid = current.session.session_id.clone();
                        let last_seq = signals.last_event_seq.load(Ordering::Acquire);
                        let resume_seq = (last_seq > 0).then_some(last_seq);
                        if let Some(old) = mounted.take() {
                            old.notif_task.abort();
                        }
                        pending_reconnect = Some(ReconnectState::new(prev_sid, resume_seq));
                    }
                    if sleep_or_shutdown(Duration::from_millis(backoff_ms), &shutdown, &shutdown_notify).await {
                        break;
                    }
                    continue;
                }
            };

            let trusted_meta_bytes = serde_json::to_string(&obs.trusted_meta)
                .map(|s| s.len())
                .unwrap_or(0);
            player.telemetry.emit(
                &cfg.player_id,
                Some(&current.session.session_id),
                TelemetryKind::Observation,
                json!({
                    "tick": tick,
                    "channel": obs.channel,
                    "state_version": obs.state_version,
                    "trusted_meta_bytes": trusted_meta_bytes,
                    "active_scene": obs.trusted_meta.get("active_scene"),
                }),
            );

            let active_scene_opt = obs
                .trusted_meta
                .get("active_scene")
                .and_then(Value::as_str);
            let active_mode_opt = obs
                .trusted_meta
                .get("game_mode")
                .and_then(Value::as_str);
            let obs_phase_epoch = obs
                .trusted_meta
                .get("phase_epoch")
                .and_then(Value::as_u64);
            if let Some(ep) = obs_phase_epoch {
                signals
                    .latest_event_phase_epoch
                    .fetch_max(ep, Ordering::Release);
            }
            signals.drain_pending_kpi(&mut pending_kpi_handles, &mut session_kpi);
            in_terminal_scene = active_scene_opt
                .is_some_and(|s| cfg.stall_guard.terminal_scenes.iter().any(|t| t == s));
            in_active_gameplay_scene = active_scene_opt
                .is_some_and(|s| cfg.stall_guard.active_gameplay_scenes.iter().any(|g| g == s));
            in_prep_phase = obs.trusted_meta.get("shop_open").and_then(Value::as_bool)
                == Some(true)
                && obs.trusted_meta.get("in_combat").and_then(Value::as_bool) != Some(true);
            in_early_arena_no_shop =
                obs.trusted_meta.get("in_match_view").and_then(Value::as_str)
                    == Some("carousel_or_arena");
            needs_immediate_followup =
                obs.trusted_meta.get("under_deployed").and_then(Value::as_bool) == Some(true)
                    || obs
                        .trusted_meta
                        .get("floor_loot_count")
                        .and_then(Value::as_u64)
                        .unwrap_or(0)
                        > 0;
            if in_terminal_scene {
                current.session.set_active_stance(None).await;
            } else if reflected_in_terminal_scene
                && should_reset_terminal_reflection(
                    active_scene_opt,
                    &cfg.stall_guard.active_gameplay_scenes,
                )
            {
                // Transitioned out of a reflected terminal scene into active gameplay:
                // reset per-match KPIs so the next match's reflection starts clean.
                reflected_in_terminal_scene = false;
                session_kpi.reset_for_next_session();
                pending_kpi_handles.clear();
            }
            if !pending_kpi_handles.is_empty()
                && match_ledger.would_close_on_scene(
                    active_scene_opt,
                    in_terminal_scene,
                    &cfg.stall_guard.active_gameplay_scenes,
                )
            {
                drain_pending_kpi_with_wait(
                    &signals,
                    &mut pending_kpi_handles,
                    &mut session_kpi,
                    Duration::from_millis(150),
                )
                .await;
            }
            match match_ledger.observe_scene_transition(
                &current.session.manifest.game_id,
                active_scene_opt,
                in_terminal_scene,
                &cfg.stall_guard.active_gameplay_scenes,
                &session_kpi,
            ) {
                MatchSceneTransition::Started => {
                    // Start per-match KPIs clean on match entry so pre-match lobby ticks,
                    // queue clicks, and tokens never contaminate `global_log.jsonl` match KPIs.
                    session_kpi.reset_for_next_session();
                    session_kpi.ticks = 1;
                    pending_kpi_handles.clear();
                }
                MatchSceneTransition::Closed(closed) => {
                    let substantive =
                        should_count_closed_match(session_kpi.ticks, closed.notes_rev);
                    current.session.set_active_stance(None).await;
                    if substantive {
                        match_just_closed = true;
                        completed_matches = completed_matches.saturating_add(1);
                        closed_match_kpi = Some(session_kpi.clone());
                        if let Some(ref notes) = closed.final_notes {
                            let excerpt: String = notes.chars().take(500).collect();
                            let summary = format!(
                                "[Match {} ended ({}, notes_rev={})] {}",
                                closed.match_id, closed.reason, closed.notes_rev, excerpt
                            );
                            if let Ok(mem) = player.memory.lock() {
                                let _ = mem.save_memory_scoped(
                                    MemoryScope::Game(current.session.manifest.game_id.clone()),
                                    &current.session.manifest.game_id,
                                    MemoryLayer::Episodic,
                                    Provenance::SelfReflection,
                                    "match_summary",
                                    &summary,
                                    0.7,
                                );
                            }
                        }
                        tracing::info!(
                            match_id = %closed.match_id,
                            reason = %closed.reason,
                            notes_rev = closed.notes_rev,
                            "archived completed match to global_log and SQLite episodic ledger"
                        );
                    } else {
                        tracing::info!(
                            match_id = %closed.match_id,
                            ticks = session_kpi.ticks,
                            notes_rev = closed.notes_rev,
                            "ignoring transient short scene flicker for max_matches and consolidation"
                        );
                    }
                    session_kpi.reset_for_next_session();
                    pending_kpi_handles.clear();
                }
                MatchSceneTransition::None => {}
            }

            let current_stance = current.session.active_stance().await;
            let (memories, active_playbooks) = {
                let mem = player.memory.lock().expect("memory lock");
                let query_hint = build_deliberation_query_hint(&obs, current_stance.as_deref());
                let mems = mem
                    .recall_for_deliberation_filtered(
                        &query_hint,
                        Some(&current.session.manifest.game_id),
                        active_scene_opt,
                        active_mode_opt,
                        cfg.max_semantic_memories,
                        cfg.max_episodic_memories,
                        cfg.max_reflection_memories,
                    )
                    .unwrap_or_default();
                let pbs = if cfg.enable_playbooks {
                    mem.list_active_playbooks_for_game(&current.session.manifest.game_id, 4)
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };
                (mems, pbs)
            };

            let action_specs = build_compact_action_specs(&current.session.manifest);

            let mut trusted_ctx = json!({
                "mode": "in_game",
                "game_id": current.session.manifest.game_id,
                "channel": obs.channel,
                "state_version": obs.state_version,
                "trusted_meta": obs.trusted_meta,
                "action_specs": action_specs,
            });
            let available_cartridges = catalog.summary_for_brain();
            if available_cartridges.len() > 1
                && let Some(obj) = trusted_ctx.as_object_mut()
            {
                obj.insert("available_cartridges".into(), json!(available_cartridges));
                obj.insert(
                    "lifecycle_hint".into(),
                    json!("You may set session_control to {\"op\":\"unmount\",\"reason\":\"...\"} to log out, or {\"op\":\"switch\",\"game_id\":\"...\",\"reason\":\"...\"} to switch to another available cartridge."),
                );
            }
            if !recent_action_outcomes.is_empty()
                && let Some(obj) = trusted_ctx.as_object_mut()
            {
                obj.insert(
                    "recent_action_outcomes".into(),
                    Value::Array(recent_action_outcomes.iter().cloned().collect()),
                );
            }
            if let Some(ref stance) = current_stance
                && let Some(obj) = trusted_ctx.as_object_mut()
            {
                obj.insert("active_stance".into(), json!(stance));
            }
            if let Some(notes) = match_ledger.current_notes()
                && let Some(obj) = trusted_ctx.as_object_mut()
            {
                obj.insert("match_notes".into(), json!(notes));
                obj.insert("match_notes_rev".into(), json!(match_ledger.notes_rev()));
            }
            if let Some(mid) = match_ledger.active_match_id()
                && let Some(obj) = trusted_ctx.as_object_mut()
            {
                obj.insert("match_id".into(), json!(mid));
            }
            let valid_playbooks = filter_valid_playbooks_for_scene(
                &current.session.manifest,
                &active_playbooks,
                active_scene_opt,
            );
            if !valid_playbooks.is_empty()
                && let Some(obj) = trusted_ctx.as_object_mut()
            {
                let pb_summary: Vec<Value> = valid_playbooks
                    .iter()
                    .map(|p| {
                        json!({
                            "name": p.name,
                            "context_id": p.context_id,
                            "trigger": p.trigger_conditions,
                            "steps": p.steps,
                            "score": (p.avg_outcome_score * 100.0).round() / 100.0,
                            "attempts": p.attempts,
                        })
                    })
                    .collect();
                obj.insert("learned_playbooks".into(), Value::Array(pb_summary));
            }
            if repeat_count >= cfg.stall_guard.repeat_threshold
                && let Some(obj) = trusted_ctx.as_object_mut()
            {
                obj.insert(
                    "repetition_notice".into(),
                    json!({
                        "consecutive_identical_ticks": repeat_count,
                        "note": "Recent actions produced the same observed state repeatedly."
                    }),
                );
            }

            let has_untrusted_input = !obs.untrusted_fields.is_empty();
            let prompt_tainted = has_untrusted_input
                || memories
                    .iter()
                    .any(|m| m.provenance == Provenance::ExternalUntrusted);
            let obs_image_hash = hash_local_image_ref_fnv64(obs.image_ref.as_ref());
            let req = SlowBrainRequest {
                player_id: cfg.player_id.clone(),
                game_id: Some(current.session.manifest.game_id.clone()),
                trigger_reason: format!("autonomous_tick_{tick}"),
                trusted_context: trusted_ctx,
                untrusted_inputs: vec![UntrustedSnippet {
                    source: format!("observe:{}", obs.channel),
                    payload: Value::Object(obs.untrusted_fields),
                }],
                memory_excerpts: memories,
                available_actions: current
                    .session
                    .manifest
                    .actions
                    .iter()
                    .map(|a| a.name.clone())
                    .collect(),
                player_foundation: effective_foundation.clone(),
                image_refs: obs.image_ref.into_iter().collect(),
            };
            let use_deep_brain = slow_brain_deep.is_some() && should_use_deep_brain(&obs.trusted_meta);

            let delib_started = Instant::now();
            let pre_delib_high_gen = signals.high_urgency_event_gen.load(Ordering::Acquire);
            let slow_turn_owner = format!("slow_turn_{tick}");
            // Hold SlowOverride across the entire deliberation + action dispatch + settle window
            // so Fast Brain frames can never steal or preempt an in-flight Slow Brain turn.
            current
                .session
                .begin_slow_turn_override(slow_turn_owner.clone(), 45_000)
                .await;
            let mut accepted_handles: Vec<(String, String)> = Vec::new();
            let mut accepted_args: Vec<Map<String, Value>> = Vec::new();
            let mut rejected_non_wait: usize = 0;
            let mut deliberation_failed = false;
            let mut aborted_for_high_event = false;
            let delib_outcome = if shutdown.load(Ordering::Acquire) {
                None
            } else if signals.high_urgency_event_gen.load(Ordering::Acquire) != pre_delib_high_gen {
                aborted_for_high_event = true;
                None
            } else {
                // Level-triggered CancelToken relay: forwards High-urgency OGAP events or shutdown
                // into `deliberate_cancellable` with ZERO lost wakeups so persistent RPC workers
                // issue in-band `abort` (~1ms) instead of hanging or killing the worker process.
                let cancel_token = CancelToken::new();
                let high_triggered = Arc::new(AtomicBool::new(false));
                let relay_done = Arc::new(AtomicBool::new(false));
                let relay_handle = {
                    let ct = cancel_token.clone();
                    let ht = high_triggered.clone();
                    let rd = relay_done.clone();
                    let sd = shutdown.clone();
                    let sn = shutdown_notify.clone();
                    let hn = signals.high_urgency_notify.clone();
                    let hgen = signals.high_urgency_event_gen.clone();
                    tokio::spawn(async move {
                        let sd_fut = sn.notified();
                        let hi_fut = hn.notified();
                        tokio::pin!(sd_fut);
                        tokio::pin!(hi_fut);
                        sd_fut.as_mut().enable();
                        hi_fut.as_mut().enable();
                        if sd.load(Ordering::Acquire) {
                            ct.cancel();
                            return;
                        }
                        if hgen.load(Ordering::Acquire) != pre_delib_high_gen {
                            ht.store(true, Ordering::Release);
                            ct.cancel();
                            return;
                        }
                        tokio::select! {
                            biased;
                            _ = &mut sd_fut => {
                                if !rd.load(Ordering::Acquire) {
                                    ct.cancel();
                                }
                            }
                            _ = &mut hi_fut => {
                                if !rd.load(Ordering::Acquire) {
                                    ht.store(true, Ordering::Release);
                                    ct.cancel();
                                }
                            }
                        }
                    })
                };
                let active_slow: &dyn SlowBrainProvider = if use_deep_brain
                    && let Some(ref deep) = slow_brain_deep
                {
                    deep.as_ref()
                } else {
                    slow_brain.as_ref()
                };
                let res = active_slow
                    .deliberate_cancellable(&req, Some(&cancel_token))
                    .await;
                relay_done.store(true, Ordering::Release);
                relay_handle.abort();
                if shutdown.load(Ordering::Acquire) {
                    None
                } else if high_triggered.load(Ordering::Acquire)
                    && res
                        .as_ref()
                        .is_err_and(|e| e.to_string().contains("deliberation_aborted"))
                {
                    aborted_for_high_event = true;
                    None
                } else {
                    Some(res)
                }
            };
            if aborted_for_high_event {
                current
                    .session
                    .end_slow_turn_override(&slow_turn_owner)
                    .await;
                let elapsed_ms = delib_started.elapsed().as_millis() as u64;
                session_kpi.deliberations_aborted += 1;
                tracing::info!(
                    tick,
                    elapsed_ms,
                    "aborted stale slow-brain deliberation on High-urgency OGAP event; re-observing immediately"
                );
                player.telemetry.emit(
                    &cfg.player_id,
                    Some(&current.session.session_id),
                    TelemetryKind::SlowBrainDeliberation,
                    json!({
                        "tick": tick,
                        "latency_ms": elapsed_ms,
                        "ok": false,
                        "aborted": true,
                        "reason": "high_urgency_event",
                    }),
                );
                continue;
            }
            let Some(delib_res) = delib_outcome else {
                current
                    .session
                    .end_slow_turn_override(&slow_turn_owner)
                    .await;
                break;
            };
            match delib_res {
                Ok(resp) => {
                    let delib_ms = delib_started.elapsed().as_millis() as u64;
                    if let Some(ref u) = resp.usage {
                        session_slow_usage.add_assign(u);
                        session_kpi.slow_tokens_total = session_kpi
                            .slow_tokens_total
                            .saturating_add(u.total_tokens);
                    }
                    tracing::info!(
                        tick,
                        provider = %resp.provider_tag,
                        latency_ms = delib_ms,
                        thought = %resp.thought_summary,
                        actions = resp.proposed_actions.len(),
                        tick_tokens = resp.usage.as_ref().map(|u| u.total_tokens),
                        session_slow_tokens = session_slow_usage.total_tokens,
                        session_control = ?resp.session_control,
                        "slow-brain deliberation completed"
                    );
                    player.telemetry.emit(
                        &cfg.player_id,
                        Some(&current.session.session_id),
                        TelemetryKind::SlowBrainDeliberation,
                        json!({
                            "tick": tick,
                            "provider": resp.provider_tag,
                            "latency_ms": delib_ms,
                            "ok": true,
                            "proposed_actions": resp.proposed_actions.len(),
                            "thought_summary": resp.thought_summary,
                            "prompt_truncated": resp.prompt_truncated,
                            "usage": resp.usage,
                        }),
                    );
                    if !prompt_tainted && !in_terminal_scene {
                        if resp.clear_active_stance {
                            current.session.set_active_stance(None).await;
                        } else if resp.active_stance.is_some() {
                            current
                                .session
                                .set_active_stance(resp.active_stance.clone())
                                .await;
                        }
                        if let Some(ref notes) = resp.match_notes {
                            match_ledger.update_notes(notes);
                        }
                    }
                    suggested_wait_ms = resp.next_wait_ms;
                    let proposed_for_log: Vec<Value> = resp
                        .proposed_actions
                        .iter()
                        .map(|a| json!({ "action": a.action_name, "args": a.args }))
                        .collect();
                    match_ledger.record_match_tick(json!({
                        "at": Utc::now().to_rfc3339(),
                        "tick": tick,
                        "scene": active_scene_opt,
                        "in_match_view": obs.trusted_meta.get("in_match_view"),
                        "latency_ms": delib_ms,
                        "tokens": resp.usage.as_ref().map(|u| u.total_tokens),
                        "thought": resp.thought_summary,
                        "actions": proposed_for_log,
                        "next_wait_ms": resp.next_wait_ms,
                        "notes_rev": match_ledger.notes_rev(),
                    }));
                    persist_brain_outputs_with_opts(
                        &player,
                        &current.session.manifest.game_id,
                        Some(&current.session.manifest),
                        &resp,
                        prompt_tainted,
                        cfg.enable_playbooks,
                    );

                    // Pre-dispatch freshness gate: drop stale plans ONLY when an actual coarse
                    // `phase_epoch` transition occurred while deliberating (never drop valid
                    // late-prep/cross-phase actions like `equip_item`/`sweep_loot_orbs` purely on
                    // an approximate countdown guess while `phase_epoch` has not even changed!).
                    let phase_epoch_stale = obs_phase_epoch.is_some_and(|ep| {
                        signals.latest_event_phase_epoch.load(Ordering::Acquire) > ep
                    });
                    if !resp.proposed_actions.is_empty() && phase_epoch_stale {
                        let drop_reason = "stale_plan_dropped_phase_epoch";
                        tracing::info!(
                            tick,
                            delib_ms,
                            obs_phase_epoch = ?obs_phase_epoch,
                            latest_phase_epoch = signals.latest_event_phase_epoch.load(Ordering::Acquire),
                            dropped_actions = resp.proposed_actions.len(),
                            reason = drop_reason,
                            "dropping expired slow-brain action batch before dispatch; re-observing"
                        );
                        player.telemetry.emit(
                            &cfg.player_id,
                            Some(&current.session.session_id),
                            TelemetryKind::Event,
                            json!({
                                "kind": drop_reason,
                                "tick": tick,
                                "delib_ms": delib_ms,
                                "dropped_actions": resp.proposed_actions.len(),
                            }),
                        );
                        current
                            .session
                            .end_slow_turn_override(&slow_turn_owner)
                            .await;
                        // Anti-spin floor: never zero-sleep loop on consecutive stale drops.
                        tokio::time::sleep(Duration::from_millis(120)).await;
                        continue;
                    }

                    let proposed_wait_only = !resp.proposed_actions.is_empty()
                        && resp.proposed_actions.iter().all(|a| a.action_name == "wait");
                    let actions_to_dispatch = if proposed_wait_only
                        && signals.event_gen.load(Ordering::Acquire) != tick_obs_event_gen
                    {
                        tracing::info!(
                            tick,
                            dropped_waits = resp.proposed_actions.len(),
                            "skipping stale wait-only batch because OGAP wakeup event arrived during deliberation"
                        );
                        Vec::new()
                    } else {
                        resp.proposed_actions
                    };

                    for act in actions_to_dispatch {
                        action_sig.push_str(&act.action_name);
                        if !act.args.is_empty() {
                            action_sig.push(':');
                            action_sig.push_str(&serde_json::to_string(&act.args).unwrap_or_default());
                        }
                        action_sig.push(';');
                        let trace_id = format!("pb_{}", Uuid::new_v4().simple());
                        let mut attempt_res = current
                            .session
                            .execute_slow_action_guarded(
                                trace_id.clone(),
                                act.action_name.clone(),
                                act.args.clone(),
                                None,
                                obs_phase_epoch,
                                prompt_tainted,
                            )
                            .await;
                        // Retry transient queue/rate rejections (-32005 / -32004) ONCE with the same trace_id
                        if let Err(ref e) = attempt_res
                            && is_retryable_act_error(&e.to_string())
                        {
                            tokio::time::sleep(Duration::from_millis(220)).await;
                            attempt_res = current
                                .session
                                .execute_slow_action_guarded(
                                    trace_id,
                                    act.action_name.clone(),
                                    act.args.clone(),
                                    None,
                                    obs_phase_epoch,
                                    prompt_tainted,
                                )
                                .await;
                        }
                        match attempt_res {
                            Ok(res) => {
                                session_kpi.actions_accepted += 1;
                                pending_kpi_handles.push(res.action_handle.clone());
                                accepted_handles
                                    .push((res.action_handle.clone(), act.action_name.clone()));
                                accepted_args.push(act.args);
                                tracing::info!(
                                    action = %act.action_name,
                                    handle = %res.action_handle,
                                    sv = res.state_version,
                                    "slow-brain action accepted"
                                );
                            }
                            Err(e) => {
                                if act.action_name != "wait" {
                                    rejected_non_wait += 1;
                                }
                                let detail: String = e.to_string().chars().take(140).collect();
                                push_recent_outcome(
                                    &mut recent_action_outcomes,
                                    tick,
                                    &act.action_name,
                                    &act.args,
                                    "rejected",
                                    &detail,
                                );
                                tracing::warn!(
                                    action = %act.action_name,
                                    error = %e,
                                    "slow-brain action rejected"
                                );
                                // If the plugin rejected on coarse phase_epoch mismatch, abort
                                // remaining stale steps in this batch immediately.
                                if detail.contains("phase_epoch") {
                                    break;
                                }
                            }
                        }
                    }
                    pending_control = resp.session_control;
                }
                Err(e) => {
                    deliberation_failed = true;
                    session_kpi.deliberation_failures += 1;
                    let delib_ms = delib_started.elapsed().as_millis() as u64;
                    tracing::warn!(tick, latency_ms = delib_ms, error = %e, "slow-brain deliberation failed");
                    player.telemetry.emit(
                        &cfg.player_id,
                        Some(&current.session.session_id),
                        TelemetryKind::SlowBrainDeliberation,
                        json!({
                            "tick": tick,
                            "latency_ms": delib_ms,
                            "ok": false,
                            "error": e.to_string(),
                        }),
                    );
                }
            }

            // Dynamic settle wait: track exact accepted handles up to summed manifest/arg duration
            // (clamped [400ms, 38000ms]), breaking early ONLY if a NEW High-urgency event arrives
            // AFTER actions were dispatched.
            if !accepted_handles.is_empty() {
                let post_act_high_event_gen =
                    signals.high_urgency_event_gen.load(Ordering::Acquire);
                let wait_only_batch = accepted_handles.iter().all(|(_, name)| name == "wait");
                let budget_ms = compute_settle_budget_ms_with_args(
                    &current.session.manifest,
                    &accepted_handles,
                    &accepted_args,
                );
                // Renew SlowOverride TTL to comfortably cover the settle budget even after a
                // long deliberation + transient retry.
                current
                    .session
                    .begin_slow_turn_override(
                        slow_turn_owner.clone(),
                        (budget_ms as i64).saturating_add(5_000),
                    )
                    .await;
                let settle_deadline =
                    tokio::time::Instant::now() + Duration::from_millis(budget_ms);
                while !signals.all_handles_settled(&accepted_handles) {
                    if shutdown.load(Ordering::Acquire) {
                        break;
                    }
                    if signals.high_urgency_event_gen.load(Ordering::Acquire)
                        != post_act_high_event_gen
                    {
                        tracing::info!("breaking action settle early on High-urgency OGAP event");
                        break;
                    }
                    if wait_only_batch
                        && signals.event_gen.load(Ordering::Acquire) != tick_obs_event_gen
                    {
                        tracing::info!("breaking wait settle early on incoming OGAP wakeup event");
                        break;
                    }
                    let now = tokio::time::Instant::now();
                    if now >= settle_deadline {
                        break;
                    }
                    let notified = signals.action_result_notify.notified();
                    let hi_fut = signals.high_urgency_notify.notified();
                    let ev_fut = signals.event_wakeup.notified();
                    let sd_fut = shutdown_notify.notified();
                    tokio::pin!(notified);
                    tokio::pin!(hi_fut);
                    tokio::pin!(ev_fut);
                    tokio::pin!(sd_fut);
                    notified.as_mut().enable();
                    hi_fut.as_mut().enable();
                    ev_fut.as_mut().enable();
                    sd_fut.as_mut().enable();
                    if shutdown.load(Ordering::Acquire)
                        || signals.all_handles_settled(&accepted_handles)
                        || signals.high_urgency_event_gen.load(Ordering::Acquire)
                            != post_act_high_event_gen
                        || (wait_only_batch
                            && signals.event_gen.load(Ordering::Acquire) != tick_obs_event_gen)
                    {
                        break;
                    }
                    tokio::select! {
                        biased;
                        _ = &mut sd_fut => { break; }
                        _ = &mut hi_fut => {
                            tracing::info!("breaking action settle early on High-urgency OGAP event");
                            break;
                        }
                        _ = &mut ev_fut, if wait_only_batch => {
                            tracing::info!("breaking wait settle early on incoming OGAP wakeup event");
                            break;
                        }
                        _ = tokio::time::sleep(settle_deadline - now) => { break; }
                        _ = &mut notified => {}
                    }
                }
                // If settle broke early (whether a `wait`-only batch on any wakeup OR a mixed
                // batch like `[tap_norm, wait(1500)]` on a High-urgency event), explicitly cancel
                // every unsettled `"wait"` handle via `ogap/cancel` and await its `ActionResult`
                // (<=200ms) so no zombie timer lingers and KPI accounting stays exact.
                if !shutdown.load(Ordering::Acquire) {
                    let unsettled_waits: Vec<(String, String)> = accepted_handles
                        .iter()
                        .filter(|(h, name)| name == "wait" && signals.outcome_of(h).is_none())
                        .cloned()
                        .collect();
                    if !unsettled_waits.is_empty() {
                        for (handle, _) in &unsettled_waits {
                            let _ = current
                                .plugin
                                .cancel(CancelParams {
                                    session_id: current.session.session_id.clone(),
                                    action_handle: handle.clone(),
                                    reason: "early_wakeup_event".into(),
                                })
                                .await;
                        }
                        let cancel_deadline =
                            tokio::time::Instant::now() + Duration::from_millis(200);
                        while !signals.all_handles_settled(&unsettled_waits) {
                            let now = tokio::time::Instant::now();
                            if now >= cancel_deadline || shutdown.load(Ordering::Acquire) {
                                break;
                            }
                            let notified = signals.action_result_notify.notified();
                            tokio::pin!(notified);
                            notified.as_mut().enable();
                            if signals.all_handles_settled(&unsettled_waits) {
                                break;
                            }
                            tokio::select! {
                                biased;
                                _ = &mut notified => {}
                                _ = tokio::time::sleep(cancel_deadline - now) => { break; }
                            }
                        }
                    }
                }
                signals.drain_pending_kpi(&mut pending_kpi_handles, &mut session_kpi);
                for ((handle, act_name), act_args) in
                    accepted_handles.iter().zip(accepted_args.iter())
                {
                    let (status_str, detail) = match signals.outcome_of(handle) {
                        Some((ActionExecutionStatus::Completed, d)) => ("completed", d),
                        Some((ActionExecutionStatus::Failed, d)) => ("failed", d),
                        Some((ActionExecutionStatus::Interrupted, d)) => ("interrupted", d),
                        None => ("timeout_pending", "settle wait elapsed before plugin result".into()),
                    };
                    push_recent_outcome(
                        &mut recent_action_outcomes,
                        tick,
                        act_name,
                        act_args,
                        status_str,
                        &detail,
                    );
                }
            }
            current
                .session
                .end_slow_turn_override(&slow_turn_owner)
                .await;
            turn_outcome = signals.classify_turn_cadence(
                &accepted_handles,
                rejected_non_wait,
                deliberation_failed,
            );
            match turn_outcome {
                TurnCadenceOutcome::Productive | TurnCadenceOutcome::ExplicitWait => {
                    consecutive_fail_turns = 0;
                }
                TurnCadenceOutcome::ActionFailed | TurnCadenceOutcome::DeliberationFailed => {
                    consecutive_fail_turns = consecutive_fail_turns.saturating_add(1);
                }
                TurnCadenceOutcome::PassiveWait => {}
            }

            let stable_meta =
                canonicalize_meta_for_stall_guard(&obs.trusted_meta, &cfg.stall_guard.ignore_volatile_keys);
            let cur_sig = format!(
                "{}|{}|{:?}|{}",
                obs.channel,
                serde_json::to_string(&stable_meta).unwrap_or_default(),
                obs_image_hash,
                action_sig
            );
            if cur_sig == last_loop_sig {
                repeat_count = repeat_count.saturating_add(1);
            } else {
                last_loop_sig = cur_sig;
                repeat_count = 0;
            }
        } else {
            // Out-of-game standby: check open commitments & whitelisted cartridges to decide whether to log in
            let (memories, commitments) = {
                let mem = player.memory.lock().expect("memory lock");
                (
                    mem.recall_for_deliberation("", None, 4, 4)
                        .unwrap_or_default(),
                    mem.list_open_commitments().unwrap_or_default(),
                )
            };
            let standby_tainted = memories
                .iter()
                .any(|m| m.provenance == Provenance::ExternalUntrusted);
            let req = SlowBrainRequest {
                player_id: cfg.player_id.clone(),
                game_id: None,
                trigger_reason: format!("standby_tick_{tick}"),
                trusted_context: json!({
                    "mode": "out_of_game_standby",
                    "now_utc": Utc::now().to_rfc3339(),
                    "open_commitments": commitments,
                    "available_cartridges": catalog.summary_for_brain(),
                    "lifecycle_hint": "You are currently logged out of all games. Set session_control to {\"op\":\"mount\",\"game_id\":\"...\",\"reason\":\"...\"} if you want to log into an available cartridge, or leave it null to stay offline."
                }),
                untrusted_inputs: vec![],
                memory_excerpts: memories,
                available_actions: vec![],
                player_foundation: effective_foundation.clone(),
                image_refs: vec![],
            };
            let delib_started = Instant::now();
            let standby_outcome = {
                let sd_fut = shutdown_notify.notified();
                tokio::pin!(sd_fut);
                sd_fut.as_mut().enable();
                if shutdown.load(Ordering::Acquire) {
                    None
                } else {
                    tokio::select! {
                        biased;
                        _ = &mut sd_fut => None,
                        res = slow_brain.deliberate(&req) => Some(res),
                    }
                }
            };
            let Some(standby_res) = standby_outcome else {
                break;
            };
            match standby_res {
                Ok(resp) => {
                    if let Some(ref u) = resp.usage {
                        session_slow_usage.add_assign(u);
                    }
                    tracing::info!(
                        tick,
                        provider = %resp.provider_tag,
                        thought = %resp.thought_summary,
                        tick_tokens = resp.usage.as_ref().map(|u| u.total_tokens),
                        session_slow_tokens = session_slow_usage.total_tokens,
                        session_control = ?resp.session_control,
                        "standby deliberation completed"
                    );
                    player.telemetry.emit(
                        &cfg.player_id,
                        None,
                        TelemetryKind::SlowBrainDeliberation,
                        json!({
                            "tick": tick,
                            "mode": "standby",
                            "provider": resp.provider_tag,
                            "latency_ms": delib_started.elapsed().as_millis() as u64,
                            "ok": true,
                            "proposed_actions": resp.proposed_actions.len(),
                            "thought_summary": resp.thought_summary,
                            "usage": resp.usage,
                        }),
                    );
                    persist_brain_outputs(&player, "global", None, &resp, standby_tainted);
                    pending_control = resp.session_control;
                }
                Err(e) => {
                    tracing::warn!(tick, error = %e, "standby deliberation failed");
                }
            }
            repeat_count = repeat_count.saturating_add(1);
        }

        // Execute operator-whitelisted session lifecycle commands (`mount` / `unmount` / `switch`)
        if let Some(cmd) = pending_control {
            match cmd {
                SessionControlCommand::Unmount { reason } => {
                    if let Some(m) = mounted.take() {
                        drain_pending_kpi_with_wait(
                            &signals,
                            &mut pending_kpi_handles,
                            &mut session_kpi,
                            Duration::from_millis(150),
                        )
                        .await;
                        match_ledger.close_active_match(
                            &m.session.manifest.game_id,
                            &format!("unmount:{reason}"),
                            &session_kpi,
                        );
                        pending_kpi_handles.clear();
                        session_kpi.reset_for_next_session();
                        let _ = m.session.graceful_disconnect(&reason).await;
                        m.notif_task.abort();
                        signals.reset_for_new_session();
                        mounted_entry = None;
                        pending_reconnect = None;
                        last_loop_sig.clear();
                        recent_action_outcomes.clear();
                        repeat_count = 0;
                        consecutive_fail_turns = 0;
                        reflected_in_terminal_scene = false;
                        tracing::info!(game_id = %m.session.manifest.game_id, %reason, "player unmounted cartridge (logged out)");
                    }
                }
                SessionControlCommand::Mount { game_id, reason }
                | SessionControlCommand::Switch { game_id, reason } => {
                    match catalog.find_enabled(&game_id).cloned() {
                        Some(entry) => {
                            let already_same = mounted
                                .as_ref()
                                .is_some_and(|m| m.session.manifest.game_id == entry.game_id);
                            if !already_same {
                                if let Some(prev) = mounted.take() {
                                    drain_pending_kpi_with_wait(
                                        &signals,
                                        &mut pending_kpi_handles,
                                        &mut session_kpi,
                                        Duration::from_millis(150),
                                    )
                                    .await;
                                    match_ledger.close_active_match(
                                        &prev.session.manifest.game_id,
                                        &format!("switch_to:{game_id}"),
                                        &session_kpi,
                                    );
                                    pending_kpi_handles.clear();
                                    let _ = prev
                                        .session
                                        .graceful_disconnect(&format!("switch_to:{game_id}:{reason}"))
                                        .await;
                                    prev.notif_task.abort();
                                }
                                match mount_cartridge_entry(
                                    &entry,
                                    player.clone(),
                                    decision_brain.clone(),
                                    auth_template.clone(),
                                    cfg.risk_governor.clone(),
                                    signals.clone(),
                                    None,
                                    None,
                                )
                                .await
                                {
                                    Ok(next) => {
                                        tracing::info!(
                                            game_id = %next.session.manifest.game_id,
                                            %reason,
                                            "player mounted whitelisted cartridge"
                                        );
                                        mounted = Some(next);
                                        mounted_entry = Some(entry);
                                        pending_reconnect = None;
                                        last_loop_sig.clear();
                                        recent_action_outcomes.clear();
                                        repeat_count = 0;
                                        reflected_in_terminal_scene = false;
                                        session_kpi.reset_for_next_session();
                                        pending_kpi_handles.clear();
                                    }
                                    Err(e) => {
                                        tracing::warn!(%game_id, error = %e, "failed to mount cartridge");
                                    }
                                }
                            }
                        }
                        None => {
                            tracing::warn!(
                                %game_id,
                                "blocked cartridge mount/switch: game_id not in operator allowlist"
                            );
                        }
                    }
                }
            }
        }

        // Run Slow-Brain reflective sleep consolidation non-blockingly ONCE per terminal scene
        // or completed match archive (deduplicated via `reflected_in_terminal_scene`) or when out-of-game.
        let trigger_post_match_reflect = (in_terminal_scene || match_just_closed) && !reflected_in_terminal_scene;
        let should_reflect = mounted.is_none() || trigger_post_match_reflect;
        if should_reflect
            && consolidating
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            if trigger_post_match_reflect {
                reflected_in_terminal_scene = true;
            }
            let kpi_for_reflect = closed_match_kpi.as_ref().unwrap_or(&session_kpi);
            let refl_ctx = mounted.as_ref().map(|m| {
                kpi_for_reflect
                    .build_reflection_context_for_config(&m.session.manifest, cfg.enable_playbooks)
            });
            let p_clone = player.clone();
            let flag = consolidating.clone();
            tokio::spawn(async move {
                if let Err(e) = p_clone
                    .run_reflective_consolidation_with_context(20, refl_ctx.as_ref())
                    .await
                {
                    tracing::warn!(error = %e, "background reflective sleep consolidation failed");
                }
                flag.store(false, Ordering::Release);
            });
        }

        if shutdown.load(Ordering::Acquire) || max_ticks.is_some_and(|limit| tick >= limit) {
            break;
        }
        if effective_max_matches.is_some_and(|limit| completed_matches >= limit) {
            let drain_deadline = tokio::time::Instant::now() + Duration::from_secs(30);
            while consolidating.load(Ordering::Acquire)
                && !shutdown.load(Ordering::Acquire)
                && tokio::time::Instant::now() < drain_deadline
            {
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
            tracing::info!(
                completed_matches,
                "reached max_matches limit; exiting autonomous loop cleanly"
            );
            break;
        }

        // Fix event swallowing: if ANY OGAP event arrived during observe/deliberate/settle,
        // skip the idle/backoff sleep (keeping a 100ms anti-spin floor) and re-observe immediately!
        if mounted.is_some() && signals.event_gen.load(Ordering::Acquire) != tick_obs_event_gen {
            repeat_count = 0;
            consecutive_fail_turns = 0;
            tracing::info!("event arrived during deliberation/settle; skipping idle sleep");
            if sleep_or_shutdown(Duration::from_millis(100), &shutdown, &shutdown_notify).await {
                break;
            }
            continue;
        }

        let active_ms = cfg
            .active_tick_interval_ms
            .unwrap_or_else(|| cfg.tick_interval_ms.min(800))
            .max(150);
        let idle_ms = cfg
            .idle_tick_interval_ms
            .unwrap_or(cfg.tick_interval_ms)
            .max(active_ms);
        let sleep_ms = compute_post_turn_sleep_ms(PostTurnSleepInput {
            mounted: mounted.is_some(),
            in_active_gameplay_scene,
            in_prep_phase,
            in_early_arena_no_shop,
            needs_immediate_followup,
            repeat_count,
            repeat_threshold: cfg.stall_guard.repeat_threshold,
            max_backoff_ms: cfg.stall_guard.max_backoff_ms,
            turn_outcome,
            consecutive_fail_turns,
            suggested_wait_ms,
            active_ms,
            idle_ms,
        });
        if sleep_ms > cfg.tick_interval_ms {
            tracing::info!(
                repeat_count,
                sleep_ms,
                mounted = mounted.is_some(),
                "backoff/standby sleep active; will wake immediately on incoming game event"
            );
        }
        let sleep_deadline = tokio::time::Instant::now() + Duration::from_millis(sleep_ms);
        loop {
            if shutdown.load(Ordering::Acquire) {
                break;
            }
            let now = tokio::time::Instant::now();
            if now >= sleep_deadline {
                break;
            }
            let notified = signals.event_wakeup.notified();
            let sd_fut = shutdown_notify.notified();
            tokio::pin!(notified);
            tokio::pin!(sd_fut);
            notified.as_mut().enable();
            sd_fut.as_mut().enable();
            if shutdown.load(Ordering::Acquire) {
                break;
            }
            if signals.event_gen.load(Ordering::Acquire) != tick_obs_event_gen {
                repeat_count = 0;
                consecutive_fail_turns = 0;
                tracing::info!("woke immediately on incoming OGAP event");
                break;
            }
            tokio::select! {
                biased;
                _ = &mut sd_fut => { break; }
                _ = tokio::time::sleep(sleep_deadline - now) => { break; }
                _ = notified => {
                    if signals.event_gen.load(Ordering::Acquire) != tick_obs_event_gen {
                        repeat_count = 0;
                        consecutive_fail_turns = 0;
                        tracing::info!("woke immediately on incoming OGAP event");
                        break;
                    }
                }
            }
        }
    }

    // Wait briefly if a background reflection task is already in flight so SQLite WAL checkpoints cleanly.
    let drain_deadline = Instant::now() + Duration::from_secs(15);
    while consolidating.load(Ordering::Acquire) && Instant::now() < drain_deadline {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    if let Some(m) = mounted {
        // Give any just-completed or canceled in-flight action_result notifications a brief
        // drain window (<=150ms) so `global_log.jsonl` KPIs match telemetry 1:1 on exit.
        drain_pending_kpi_with_wait(
            &signals,
            &mut pending_kpi_handles,
            &mut session_kpi,
            Duration::from_millis(150),
        )
        .await;
        // Avoid duplicate reflections on shutdown (or blocking Ctrl+C on an extra CLI call).
        if !reflected_in_terminal_scene
            && !shutdown.load(Ordering::Acquire)
            && !consolidating.load(Ordering::Acquire)
        {
            let refl_ctx = session_kpi
                .build_reflection_context_for_config(&m.session.manifest, cfg.enable_playbooks);
            let _ = player
                .run_reflective_consolidation_with_context(20, Some(&refl_ctx))
                .await;
        }
        let reason = if shutdown.load(Ordering::Acquire) {
            "ctrl_c_shutdown"
        } else {
            "process_exit"
        };
        signals.drain_pending_kpi(&mut pending_kpi_handles, &mut session_kpi);
        if should_count_closed_match(session_kpi.ticks, match_ledger.active_notes_rev()) {
            match_ledger.close_active_match(&m.session.manifest.game_id, reason, &session_kpi);
        } else {
            tracing::info!(
                ticks = session_kpi.ticks,
                notes_rev = match_ledger.active_notes_rev(),
                reason,
                "discarding transient 1-tick/empty active match on shutdown"
            );
            match_ledger.discard_active_match();
        }
        let _ = m.session.graceful_disconnect(reason).await;
        m.notif_task.abort();
    }
    match player.memory.lock() {
        Ok(mem) => match mem.checkpoint_wal_truncate() {
            Ok(()) => {
                tracing::info!("graceful shutdown complete; sqlite WAL checkpointed cleanly");
            }
            Err(e) => {
                tracing::warn!(error = %e, "sqlite WAL checkpoint on shutdown failed");
            }
        },
        Err(e) => {
            tracing::warn!(error = %e, "memory lock poisoned during shutdown; WAL checkpoint skipped");
        }
    }
    Ok(())
}

async fn await_shutdown_signal() {
    #[cfg(windows)]
    {
        let mut ctrl_break = tokio::signal::windows::ctrl_break().ok();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = async {
                if let Some(ref mut cb) = ctrl_break {
                    let _ = cb.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {}
        }
    }
    #[cfg(not(windows))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

async fn sleep_or_shutdown(
    dur: Duration,
    shutdown: &AtomicBool,
    shutdown_notify: &tokio::sync::Notify,
) -> bool {
    let sd_fut = shutdown_notify.notified();
    tokio::pin!(sd_fut);
    sd_fut.as_mut().enable();
    if shutdown.load(Ordering::Acquire) {
        return true;
    }
    tokio::select! {
        biased;
        _ = &mut sd_fut => true,
        _ = tokio::time::sleep(dur) => shutdown.load(Ordering::Acquire),
    }
}

struct MountedCartridge {
    plugin: Arc<dyn OgapPlugin>,
    session: Arc<SessionRuntime>,
    notif_task: tokio::task::JoinHandle<()>,
}

#[allow(clippy::too_many_arguments)]
async fn mount_cartridge_entry(
    entry: &CartridgeEntry,
    player: Arc<PlayerRuntime>,
    decision_brain: Arc<dyn DecisionBrainProvider>,
    auth: PlayerAuth,
    risk_cfg: RiskGovernorConfig,
    signals: BridgeSignals,
    resume_session_id: Option<String>,
    last_acked_seq: Option<u64>,
) -> Result<MountedCartridge, Box<dyn std::error::Error>> {
    let plugin: Arc<dyn OgapPlugin> = if entry.plugin_ws.eq_ignore_ascii_case("mock") {
        tracing::info!(game_id = %entry.game_id, "mounting built-in MockOgapPlugin cartridge");
        Arc::new(MockOgapPlugin::new())
    } else {
        tracing::info!(game_id = %entry.game_id, url = %entry.plugin_ws, "mounting external OGAP v0.2 cartridge");
        WsOgapPluginClient::connect(&entry.plugin_ws)
            .await
            .map_err(|e| format!("ws plugin connect failed: {} ({})", e.message, e.code))?
    };

    signals.reset_for_new_session();
    let session = SessionRuntime::connect_with_resume(
        player,
        plugin.clone(),
        decision_brain,
        auth,
        risk_cfg,
        resume_session_id,
        last_acked_seq,
    )
    .await?;
    session
        .set_escalation_wakeup_with_gen(signals.event_wakeup.clone(), signals.event_gen.clone())
        .await;
    tracing::info!(
        player_id = %session.player.player_id,
        game_id = %session.manifest.game_id,
        session_id = %session.session_id,
        "autonomous player session online"
    );

    let session_bg = session.clone();
    let mut notif_rx = plugin.subscribe_notifications();
    let notif_task = tokio::spawn(async move {
        loop {
            match notif_rx.recv().await {
                Ok(notif) => {
                    match notif.method.as_str() {
                        METHOD_EVENT => {
                            let seq = notif.params.get("seq").and_then(Value::as_u64);
                            let is_high = notif
                                .params
                                .get("urgency")
                                .and_then(Value::as_str)
                                .is_some_and(|u| u.eq_ignore_ascii_case("high"));
                            let phase_epoch = notif
                                .params
                                .get("trusted_meta")
                                .and_then(|tm| tm.get("phase_epoch"))
                                .and_then(Value::as_u64);
                            signals.record_event_with_phase_epoch(seq, is_high, phase_epoch);
                            session_bg.player.telemetry.emit(
                                &session_bg.player.player_id,
                                Some(&session_bg.session_id),
                                TelemetryKind::Event,
                                notif.params.clone(),
                            );
                            tracing::debug!(params = %notif.params, "ogap event received");
                        }
                        METHOD_ACTION_RESULT => {
                            if let Ok(ar) =
                                serde_json::from_value::<ActionResultNotification>(notif.params)
                            {
                                let handle = ar.action_handle.clone();
                                let status = ar.status.clone();
                                let detail = ar
                                    .causal_trace
                                    .post_state_summary
                                    .get("detail")
                                    .and_then(Value::as_str)
                                    .map(ToOwned::to_owned)
                                    .or_else(|| ar.causal_trace.interruption_reason.clone())
                                    .unwrap_or_default();
                                if let Err(e) = session_bg.handle_action_result(ar).await {
                                    tracing::warn!(error = %e, "action_result handling error");
                                }
                                signals.record_action_result(handle, status, detail);
                            } else {
                                signals.action_result_gen.fetch_add(1, Ordering::Release);
                                signals.action_result_notify.notify_waiters();
                            }
                        }
                        METHOD_DECISION_FRAME => {
                            if let Ok(frame) = serde_json::from_value::<DecisionFrame>(notif.params) {
                                // Run decision frame handling off the notification loop so slow-brain
                                // escalations never head-of-line block incoming events or action results.
                                let sess = session_bg.clone();
                                let ctx_id = frame.context_id.clone();
                                let has_img = frame.image_ref.is_some();
                                let cand_cnt = frame.action_candidates.len();
                                tokio::spawn(async move {
                                    match sess.handle_decision_frame(frame).await {
                                        Ok(out) => tracing::info!(
                                            context = %ctx_id,
                                            has_img,
                                            candidates = cand_cnt,
                                            outcome = ?out,
                                            "fast-brain decision frame handled"
                                        ),
                                        Err(e) => {
                                            tracing::warn!(
                                                context = %ctx_id,
                                                error = %e,
                                                "fast-brain decision frame handling error"
                                            );
                                        }
                                    }
                                });
                            }
                        }
                        _ => {}
                    }
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(skipped)) => {
                    tracing::warn!(
                        skipped,
                        "plugin notification channel lagged; continuing notification loop"
                    );
                }
                Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
            }
        }
    });

    Ok(MountedCartridge {
        plugin,
        session,
        notif_task,
    })
}

fn push_recent_outcome(
    ring: &mut VecDeque<Value>,
    tick: u64,
    action: &str,
    args: &Map<String, Value>,
    status: &str,
    detail: &str,
) {
    let mut entry = Map::new();
    entry.insert("tick".into(), json!(tick));
    entry.insert("action".into(), json!(action));
    if !args.is_empty() {
        entry.insert("args".into(), Value::Object(args.clone()));
    }
    entry.insert("status".into(), json!(status));
    let short_detail: String = detail.trim().chars().take(140).collect();
    if !short_detail.is_empty() {
        entry.insert("detail".into(), json!(short_detail));
    }
    ring.push_back(Value::Object(entry));
    while ring.len() > 5 {
        ring.pop_front();
    }
}

#[allow(dead_code)]
fn persist_brain_outputs(
    player: &PlayerRuntime,
    default_game: &str,
    manifest: Option<&harness_core::ogap::GameManifest>,
    resp: &SlowBrainResponse,
    prompt_tainted: bool,
) {
    persist_brain_outputs_with_opts(player, default_game, manifest, resp, prompt_tainted, true);
}

fn persist_brain_outputs_with_opts(
    player: &PlayerRuntime,
    default_game: &str,
    manifest: Option<&harness_core::ogap::GameManifest>,
    resp: &SlowBrainResponse,
    prompt_tainted: bool,
    enable_playbooks: bool,
) {
    if let Ok(mem) = player.memory.lock() {
        let write_prov = if prompt_tainted {
            Provenance::ExternalUntrusted
        } else {
            Provenance::SelfReflection
        };
        let mut saved_mem_count = 0usize;
        for mw in &resp.memory_writes {
            if saved_mem_count >= 2 {
                break;
            }
            let content = mw.content.trim();
            if content.chars().count() < 12 {
                continue;
            }
            let scope = if mw.scope == "game" {
                MemoryScope::Game(default_game.to_string())
            } else {
                MemoryScope::Global
            };
            if mem
                .has_similar_recent_episodic(&scope, default_game, content, 180)
                .unwrap_or(false)
            {
                continue;
            }
            if let Err(e) = mem.save_memory_scoped(
                scope,
                default_game,
                MemoryLayer::Episodic,
                write_prov,
                &mw.entities,
                content,
                0.6,
            ) {
                tracing::warn!(error = %e, "failed to persist memory write");
            } else {
                saved_mem_count += 1;
            }
        }
        if enable_playbooks && !prompt_tainted && default_game != "global" {
            for pb in &resp.playbook_writes {
                // Strictly lock playbook target to the currently mounted `default_game`
                // and require EVERY step to exist in the manifest with `RiskTier::Normal`
                // AND satisfy all manifest `required` / declared parameter keys.
                let target_matches_mounted = pb.game_id.trim().is_empty()
                    || pb.game_id.trim() == default_game;
                let steps_valid = manifest
                    .is_some_and(|m| validate_playbook_steps(m, &pb.steps));
                if target_matches_mounted
                    && !pb.name.trim().is_empty()
                    && steps_valid
                    && let Err(e) = mem.upsert_playbook(
                        default_game,
                        &pb.context_id,
                        pb.name.trim(),
                        &pb.trigger_conditions,
                        &pb.steps,
                    )
                {
                    tracing::warn!(error = %e, name = %pb.name, "failed to persist playbook write");
                }
            }
        } else if prompt_tainted && !resp.playbook_writes.is_empty() {
            tracing::warn!(
                blocked_playbooks = resp.playbook_writes.len(),
                "blocked playbook_writes from tainted prompt containing ExternalUntrusted data"
            );
        }
        for cw in &resp.commitment_writes {
            let gid = if cw.game_id.trim().is_empty() {
                default_game
            } else {
                cw.game_id.as_str()
            };
            if let Err(e) =
                mem.add_commitment(gid, &cw.with_who, &cw.summary, cw.due_at.as_deref())
            {
                tracing::warn!(error = %e, "failed to persist commitment write");
            }
        }
        for cu in &resp.contact_updates {
            let gid = if cu.game_id.trim().is_empty() {
                default_game
            } else {
                cu.game_id.as_str()
            };
            if let Err(e) = mem.upsert_contact(
                gid,
                &cu.in_game_name,
                cu.external_contact.as_deref(),
                &cu.notes,
            ) {
                tracing::warn!(error = %e, "failed to persist contact update");
            }
        }
    }
}

async fn run_brain_self_test(
    player_id: &str,
    slow: &dyn SlowBrainProvider,
    fast: &dyn DecisionBrainProvider,
) -> Result<(), Box<dyn std::error::Error>> {
    println!("=== 1. Testing Fast Brain (DecisionBrainProvider) ===");
    let mut pre = Map::new();
    pre.insert("hp_pct".into(), json!(35));
    pre.insert("enemy_telegraph_incoming".into(), json!(true));
    let query = DecisionQuery {
        frame: DecisionFrame {
            session_id: "self_test".into(),
            frame_id: "frm_test_01".into(),
            context_id: "tactical_encounter".into(),
            state_version: 1,
            ttl_ms: 2000,
            issued_at: Utc::now(),
            trusted_preconditions: pre,
            untrusted_fields: None,
            available_atomic_actions: vec!["dodge_backstep".into(), "basic_attack".into()],
            action_candidates: vec![],
            image_ref: None,
        },
        candidates: vec![
            DecisionCandidate {
                id: "atomic:dodge_backstep".into(),
                kind: CandidateKind::Atomic,
                action_name: "dodge_backstep".into(),
                args: None,
                description: "Backstep out of incoming attack telegraph while low HP".into(),
                playbook_id: None,
                sequence_steps: None,
            },
            DecisionCandidate {
                id: "atomic:basic_attack".into(),
                kind: CandidateKind::Atomic,
                action_name: "basic_attack".into(),
                args: None,
                description: "Stand still and trade hits with basic attack".into(),
                playbook_id: None,
                sequence_steps: None,
            },
            DecisionCandidate {
                id: ESCALATE_UNKNOWN_CANDIDATE.into(),
                kind: CandidateKind::EscalateUnknown,
                action_name: ESCALATE_UNKNOWN_CANDIDATE.into(),
                args: None,
                description: "Escalate if uncertain".into(),
                playbook_id: None,
                sequence_steps: None,
            },
        ],
        active_stance: None,
    };
    match fast.decide(&query).await {
        Ok(ans) => println!(
            "  [OK] Fast Brain chose `{}` (confidence={:.2}, latency={}ms, tag={}, usage={:?})",
            ans.chosen_candidate_id, ans.confidence, ans.latency_ms, ans.rationale_tag, ans.usage
        ),
        Err(e) => println!("  [FAIL] Fast Brain error: {e}"),
    }

    println!("=== 2. Testing Slow Brain (SlowBrainProvider) ===");
    let req = SlowBrainRequest {
        player_id: player_id.into(),
        game_id: Some("self_test_world".into()),
        trigger_reason: "brain_connectivity_check".into(),
        trusted_context: json!({"scene": "central_square", "status": "idle"}),
        untrusted_inputs: vec![],
        memory_excerpts: vec![],
        available_actions: vec!["move_to".into()],
        player_foundation: None,
        image_refs: vec![],
    };
    match slow.deliberate(&req).await {
        Ok(resp) => println!(
            "  [OK] Slow Brain ({}) replied: thought=`{}` proposed_actions={} usage={:?}",
            resp.provider_tag,
            resp.thought_summary,
            resp.proposed_actions.len(),
            resp.usage
        ),
        Err(e) => println!("  [FAIL] Slow Brain error: {e}"),
    }
    Ok(())
}

fn arg_value(args: &[String], key: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == key)
        .map(|w| w[1].clone())
}

struct PostTurnSleepInput {
    mounted: bool,
    in_active_gameplay_scene: bool,
    in_prep_phase: bool,
    in_early_arena_no_shop: bool,
    needs_immediate_followup: bool,
    repeat_count: u32,
    repeat_threshold: u32,
    max_backoff_ms: u64,
    turn_outcome: TurnCadenceOutcome,
    consecutive_fail_turns: u32,
    suggested_wait_ms: Option<u64>,
    active_ms: u64,
    idle_ms: u64,
}

fn resolve_player_foundation(
    cfg: &PlayerBridgeConfig,
    config_path: &Path,
) -> Result<Option<String>, String> {
    if let Some(ref raw_path) = cfg.player_foundation_file {
        let trimmed = raw_path.trim();
        if trimmed.is_empty() {
            return Err("player_foundation_file is empty".into());
        }
        let candidate = PathBuf::from(trimmed);
        let resolved = if candidate.is_absolute() {
            candidate
        } else {
            let rel_to_cfg = config_path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map(|p| p.join(&candidate));
            match rel_to_cfg {
                Some(p) if p.exists() => p,
                _ => candidate,
            }
        };
        let content = std::fs::read_to_string(&resolved)
            .map_err(|e| format!("cannot read `{}`: {e}", resolved.display()))?;
        if content.trim().is_empty() {
            return Err(format!("`{}` is empty", resolved.display()));
        }
        return Ok(Some(content));
    }
    Ok(cfg.player_foundation.clone())
}

fn should_use_deep_brain(trusted_meta: &Map<String, Value>) -> bool {
    if trusted_meta.get("high_stakes").and_then(Value::as_bool) == Some(true) {
        return true;
    }
    trusted_meta.get("active_modal").is_some_and(|v| {
        !v.is_null() && v.as_str().is_none_or(|s| !s.trim().is_empty())
    })
}

fn should_count_closed_match(ticks: u64, notes_rev: u64) -> bool {
    ticks >= 5 || (ticks >= 2 && notes_rev > 0)
}

#[derive(Debug, Clone, Deserialize)]
struct EvalSuite {
    #[serde(default)]
    action_specs: Option<Value>,
    cases: Vec<EvalCase>,
}

#[derive(Debug, Clone, Deserialize)]
struct EvalCase {
    id: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    game_id: Option<String>,
    #[serde(default)]
    image_path: Option<String>,
    #[serde(default)]
    trusted_meta: Map<String, Value>,
    #[serde(default)]
    match_notes: Option<String>,
    available_actions: Vec<String>,
    expect: EvalExpectations,
}

#[derive(Debug, Clone, Deserialize)]
struct ActionArgRule {
    action: String,
    arg: String,
    #[serde(default)]
    eq: Option<Value>,
    #[serde(default)]
    gt: Option<f64>,
    #[serde(default)]
    lt: Option<f64>,
    #[serde(default)]
    in_values: Option<Vec<Value>>,
    #[serde(default)]
    non_empty: Option<bool>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct EvalExpectations {
    #[serde(default)]
    must_include_any_action: Vec<String>,
    #[serde(default)]
    must_not_include_actions: Vec<String>,
    #[serde(default)]
    require_action_args: Vec<ActionArgRule>,
    #[serde(default)]
    forbid_action_args: Vec<ActionArgRule>,
    #[serde(default)]
    min_actions: Option<usize>,
    #[serde(default)]
    max_actions: Option<usize>,
    #[serde(default)]
    thought_or_notes_contains_any: Vec<String>,
}

fn action_arg_matches_rule(args: &Map<String, Value>, rule: &ActionArgRule) -> bool {
    let Some(val) = args.get(&rule.arg) else {
        return false;
    };
    if let Some(ref expected) = rule.eq
        && val != expected
    {
        return false;
    }
    if let Some(min_excl) = rule.gt
        && !val.as_f64().is_some_and(|n| n > min_excl)
    {
        return false;
    }
    if let Some(max_excl) = rule.lt
        && !val.as_f64().is_some_and(|n| n < max_excl)
    {
        return false;
    }
    if let Some(ref allowed) = rule.in_values
        && !allowed.contains(val)
    {
        return false;
    }
    if let Some(must_be_non_empty) = rule.non_empty {
        let is_non_empty = match val {
            Value::Array(a) => !a.is_empty(),
            Value::String(s) => !s.trim().is_empty(),
            Value::Object(m) => !m.is_empty(),
            Value::Null => false,
            _ => true,
        };
        if is_non_empty != must_be_non_empty {
            return false;
        }
    }
    true
}

fn evaluate_case_assertions(expect: &EvalExpectations, resp: &SlowBrainResponse) -> Vec<String> {
    let mut failures = Vec::new();
    let act_names: Vec<&str> = resp
        .proposed_actions
        .iter()
        .map(|a| a.action_name.as_str())
        .collect();

    if let Some(min_a) = expect.min_actions
        && resp.proposed_actions.len() < min_a
    {
        failures.push(format!(
            "expected at least {min_a} actions, got {}",
            resp.proposed_actions.len()
        ));
    }
    if let Some(max_a) = expect.max_actions
        && resp.proposed_actions.len() > max_a
    {
        failures.push(format!(
            "expected at most {max_a} actions, got {}",
            resp.proposed_actions.len()
        ));
    }
    if !expect.must_include_any_action.is_empty()
        && !act_names
            .iter()
            .any(|name| expect.must_include_any_action.iter().any(|w| w == name))
    {
        failures.push(format!(
            "missing any required action from {:?}; got {:?}",
            expect.must_include_any_action, act_names
        ));
    }
    for banned in &expect.must_not_include_actions {
        if act_names.iter().any(|name| name == banned) {
            failures.push(format!("proposed forbidden action `{banned}`"));
        }
    }
    for rule in &expect.require_action_args {
        let matched = resp.proposed_actions.iter().any(|a| {
            a.action_name == rule.action && action_arg_matches_rule(&a.args, rule)
        });
        if !matched {
            failures.push(format!(
                "no `{}` action satisfied required arg rule `{}`",
                rule.action, rule.arg
            ));
        }
    }
    for rule in &expect.forbid_action_args {
        if let Some(hit) = resp.proposed_actions.iter().find(|a| {
            a.action_name == rule.action && action_arg_matches_rule(&a.args, rule)
        }) {
            failures.push(format!(
                "action `{}` violated forbid rule on `{}` with args {}",
                hit.action_name,
                rule.arg,
                Value::Object(hit.args.clone())
            ));
        }
    }
    if !expect.thought_or_notes_contains_any.is_empty() {
        let hay = format!(
            "{}\n{}",
            resp.thought_summary,
            resp.match_notes.as_deref().unwrap_or("")
        )
        .to_lowercase();
        let hit = expect
            .thought_or_notes_contains_any
            .iter()
            .any(|needle| hay.contains(&needle.to_lowercase()));
        if !hit {
            failures.push(format!(
                "thought/notes missing any keyword from {:?}",
                expect.thought_or_notes_contains_any
            ));
        }
    }
    failures
}

async fn run_eval_cases(
    eval_path: &Path,
    filter: Option<&str>,
    player_id: &str,
    foundation: Option<&str>,
    fast_brain: &dyn SlowBrainProvider,
    deep_brain: Option<&dyn SlowBrainProvider>,
) -> Result<usize, Box<dyn std::error::Error>> {
    let raw = std::fs::read_to_string(eval_path)
        .map_err(|e| format!("failed to read eval suite `{}`: {e}", eval_path.display()))?;
    let suite: EvalSuite = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid JSON in eval suite `{}`: {e}", eval_path.display()))?;
    let base_dir = eval_path.parent().unwrap_or_else(|| Path::new("."));
    let selected: Vec<&EvalCase> = suite
        .cases
        .iter()
        .filter(|c| filter.is_none_or(|f| c.id.contains(f) || c.description.contains(f)))
        .collect();
    if selected.is_empty() {
        return Err("no eval cases matched selection".into());
    }

    let mut passed = 0usize;
    let mut failed = 0usize;
    let mut total_tokens = 0u64;
    for case in selected {
        let image_refs = if let Some(ref rel_img) = case.image_path {
            let img_p = PathBuf::from(rel_img);
            let resolved_img = if img_p.is_absolute() {
                img_p
            } else {
                base_dir.join(img_p)
            };
            let abs = std::fs::canonicalize(&resolved_img).map_err(|e| {
                format!(
                    "case `{}` missing image `{}`: {e}",
                    case.id,
                    resolved_img.display()
                )
            })?;
            let mime = if abs
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
            {
                "image/png"
            } else {
                "image/jpeg"
            };
            vec![ImageRef {
                uri: abs.to_string_lossy().into_owned(),
                mime: mime.into(),
                width: 1920,
                height: 1092,
                expires_at: Utc::now() + chrono::Duration::minutes(10),
            }]
        } else {
            Vec::new()
        };

        let mut trusted_ctx = json!({
            "mode": "in_game",
            "game_id": case.game_id.as_deref().unwrap_or("eval_game"),
            "channel": "screen_state",
            "state_version": 1,
            "trusted_meta": case.trusted_meta,
        });
        if let Some(ref specs) = suite.action_specs
            && let Some(obj) = trusted_ctx.as_object_mut()
        {
            obj.insert("action_specs".into(), specs.clone());
        }
        if let Some(ref notes) = case.match_notes
            && let Some(obj) = trusted_ctx.as_object_mut()
        {
            obj.insert("match_notes".into(), json!(notes));
        }

        let req = SlowBrainRequest {
            player_id: player_id.to_string(),
            game_id: case.game_id.clone(),
            trigger_reason: format!("eval_{}", case.id),
            trusted_context: trusted_ctx,
            untrusted_inputs: vec![],
            memory_excerpts: vec![],
            available_actions: case.available_actions.clone(),
            player_foundation: foundation.map(str::to_string),
            image_refs,
        };
        let use_deep = deep_brain.is_some() && should_use_deep_brain(&case.trusted_meta);
        let active_brain = if use_deep
            && let Some(deep) = deep_brain
        {
            deep
        } else {
            fast_brain
        };

        let t0 = Instant::now();
        match active_brain.deliberate_cancellable(&req, None).await {
            Ok(resp) => {
                let lat_ms = t0.elapsed().as_millis() as u64;
                let toks = resp.usage.as_ref().map_or(0, |u| u.total_tokens);
                total_tokens = total_tokens.saturating_add(toks);
                let errs = evaluate_case_assertions(&case.expect, &resp);
                let acts_s = serde_json::to_string(
                    &resp
                        .proposed_actions
                        .iter()
                        .map(|a| json!({ "action": a.action_name, "args": a.args }))
                        .collect::<Vec<_>>(),
                )
                .unwrap_or_default();
                if errs.is_empty() {
                    passed += 1;
                    println!(
                        "[PASS] {} ({}, deep={}, {}ms, {}tok) actions={} | thought={}",
                        case.id, resp.provider_tag, use_deep, lat_ms, toks, acts_s, resp.thought_summary
                    );
                } else {
                    failed += 1;
                    println!(
                        "[FAIL] {} ({}, deep={}, {}ms, {}tok) actions={} | thought={}",
                        case.id, resp.provider_tag, use_deep, lat_ms, toks, acts_s, resp.thought_summary
                    );
                    for err in errs {
                        println!("       - {err}");
                    }
                }
            }
            Err(e) => {
                failed += 1;
                println!("[FAIL] {} (brain error after {}ms): {e}", case.id, t0.elapsed().as_millis());
            }
        }
    }
    println!(
        "EVAL SUMMARY: passed={passed} failed={failed} total={} total_tokens={total_tokens}",
        passed + failed
    );
    Ok(failed)
}

fn compute_post_turn_sleep_ms(inp: PostTurnSleepInput) -> u64 {
    if !inp.mounted {
        return inp.max_backoff_ms.max(inp.idle_ms);
    }
    // Generic anti-burn guard: on idle static non-gameplay / terminal screens, shift to a 5-min
    // pure-event wait (still waking instantly on any incoming OGAP event).
    if !inp.in_active_gameplay_scene
        && inp.repeat_count >= 5
        && inp.turn_outcome == TurnCadenceOutcome::PassiveWait
    {
        return 300_000;
    }
    if inp.in_prep_phase
        && (inp.turn_outcome == TurnCadenceOutcome::Productive || inp.needs_immediate_followup)
    {
        return inp.active_ms;
    }
    if inp.repeat_count >= inp.repeat_threshold {
        let shift = (inp.repeat_count - inp.repeat_threshold + 1).min(5);
        inp.idle_ms
            .saturating_mul(1u64 << shift)
            .min(inp.max_backoff_ms)
    } else if let Some(hint_ms) = inp.suggested_wait_ms
        && hint_ms > 0
        && matches!(
            inp.turn_outcome,
            TurnCadenceOutcome::Productive | TurnCadenceOutcome::PassiveWait
        )
    {
        let cap_ms = if inp.in_early_arena_no_shop {
            2_500
        } else {
            15_000
        };
        hint_ms.clamp(inp.active_ms, cap_ms)
    } else {
        compute_cadence_sleep_ms(
            inp.turn_outcome,
            inp.consecutive_fail_turns,
            inp.active_ms,
            inp.idle_ms,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use harness_core::ogap::SequenceStep;
    use harness_core::{InMemoryContactChannel, ProposedMemoryWrite, ProposedPlaybookWrite};

    #[tokio::test]
    async fn persist_brain_outputs_enforces_taint_game_lock_and_normal_risk_tier() {
        let mem = Arc::new(Mutex::new(PlayerMemoryStore::open_in_memory().unwrap()));
        let brain = Arc::new(MockSlowBrain {
            fixed_response: SlowBrainResponse::default(),
            fail_always: false,
        });
        let player = PlayerRuntime::new(
            "p_sec",
            mem.clone(),
            brain,
            InMemoryTelemetrySink::new(),
            InMemoryContactChannel::new(4),
        );
        let hs = MockOgapPlugin::new()
            .handshake(harness_core::ogap::HandshakeParams {
                protocol_ver: harness_core::ogap::OGAP_PROTOCOL_VERSION.into(),
                auth: PlayerAuth {
                    kind: PlayerAuthKind::PlayerCredentials,
                    account_id: "tester".into(),
                    secret: "secret".into(),
                },
                resume_session_id: None,
                last_acked_seq: None,
            })
            .await
            .unwrap();
        let manifest = hs.manifest;
        let game_id = manifest.game_id.clone();

        let resp = SlowBrainResponse {
            thought_summary: "test".into(),
            memory_writes: vec![ProposedMemoryWrite {
                scope: "game".into(),
                entities: "whisper".into(),
                content: "peer suggested secret move".into(),
            }],
            playbook_writes: vec![
                ProposedPlaybookWrite {
                    game_id: game_id.clone(),
                    context_id: "combat".into(),
                    name: "valid_normal_pb".into(),
                    trigger_conditions: json!({}),
                    steps: vec![SequenceStep {
                        action_name: "move_to".into(),
                        args: {
                            let mut a = Map::new();
                            a.insert("x".into(), json!(10));
                            a.insert("y".into(), json!(20));
                            a
                        },
                        abort_on_event: vec![],
                    }],
                },
                ProposedPlaybookWrite {
                    game_id: "other_game".into(),
                    context_id: "combat".into(),
                    name: "cross_game_attack".into(),
                    trigger_conditions: json!({}),
                    steps: vec![SequenceStep {
                        action_name: "move_to".into(),
                        args: {
                            let mut a = Map::new();
                            a.insert("x".into(), json!(10));
                            a.insert("y".into(), json!(20));
                            a
                        },
                        abort_on_event: vec![],
                    }],
                },
                ProposedPlaybookWrite {
                    game_id: game_id.clone(),
                    context_id: "combat".into(),
                    name: "smuggled_high_value".into(),
                    trigger_conditions: json!({}),
                    steps: vec![
                        SequenceStep {
                            action_name: "move_to".into(),
                            args: Map::new(),
                            abort_on_event: vec![],
                        },
                        SequenceStep {
                            action_name: "transfer_currency".into(),
                            args: Map::new(),
                            abort_on_event: vec![],
                        },
                    ],
                },
            ],
            ..Default::default()
        };

        // 1) Tainted prompt: ZERO playbooks persisted, memory_writes tagged ExternalUntrusted!
        persist_brain_outputs(&player, &game_id, Some(&manifest), &resp, true);
        {
            let m = mem.lock().unwrap();
            assert!(
                m.list_active_playbooks_for_game(&game_id, 10)
                    .unwrap()
                    .is_empty(),
                "tainted prompt must never write playbooks"
            );
            let mems = m.list_recent_memories(10).unwrap();
            assert_eq!(mems.len(), 1);
            assert_eq!(mems[0].provenance, Provenance::ExternalUntrusted);
        }

        // 2) Clean prompt: ONLY `valid_normal_pb` accepted; cross-game & high-value rejected!
        persist_brain_outputs(&player, &game_id, Some(&manifest), &resp, false);
        {
            let m = mem.lock().unwrap();
            let pbs = m.list_active_playbooks_for_game(&game_id, 10).unwrap();
            assert_eq!(pbs.len(), 1);
            assert_eq!(pbs[0].name, "valid_normal_pb");
            assert!(
                m.list_active_playbooks_for_game("other_game", 10)
                    .unwrap()
                    .is_empty(),
                "cross-game playbook injection must be blocked"
            );
        }
    }

    #[test]
    fn wave1_stall_guard_strips_volatile_keys_and_productivity_requires_completed_non_wait() {
        let ignore = default_ignore_volatile_keys();
        let mut m1 = Map::new();
        m1.insert("active_scene".into(), json!("in_match"));
        m1.insert(
            "in_match".into(),
            json!({ "stage": "3-2", "countdown_sec": 29, "gold": 50 }),
        );
        let mut m2 = Map::new();
        m2.insert("active_scene".into(), json!("in_match"));
        m2.insert(
            "in_match".into(),
            json!({ "stage": "3-2", "countdown_sec": 18, "gold": 50 }),
        );
        assert_eq!(
            canonicalize_meta_for_stall_guard(&m1, &ignore),
            canonicalize_meta_for_stall_guard(&m2, &ignore),
            "countdown_sec changes must not bust StallGuard signature"
        );

        let signals = BridgeSignals::new();
        let accepted = vec![
            ("h_fail".to_string(), "equip_item".to_string()),
            ("h_wait".to_string(), "wait".to_string()),
        ];
        assert!(!signals.all_handles_settled(&accepted));
        signals.record_action_result(
            "h_fail".into(),
            harness_core::ogap::ActionExecutionStatus::Failed,
            "target blocked".into(),
        );
        signals.record_action_result(
            "h_wait".into(),
            harness_core::ogap::ActionExecutionStatus::Completed,
            "waited 500ms".into(),
        );
        assert!(signals.all_handles_settled(&accepted));
        assert!(
            !signals.has_completed_non_wait(&accepted),
            "failed action + completed wait must NOT count as productive action"
        );

        let accepted2 = vec![("h_ok".to_string(), "move_to".to_string())];
        signals.record_action_result(
            "h_ok".into(),
            harness_core::ogap::ActionExecutionStatus::Completed,
            "moved".into(),
        );
        assert!(signals.has_completed_non_wait(&accepted2));

        // Mid-deliberation High-urgency event advances both event_gen and high_urgency_event_gen
        let pre_ev = signals.event_gen.load(Ordering::Acquire);
        let pre_hi = signals.high_urgency_event_gen.load(Ordering::Acquire);
        signals.record_event(Some(42), true);
        assert!(signals.event_gen.load(Ordering::Acquire) > pre_ev);
        assert!(signals.high_urgency_event_gen.load(Ordering::Acquire) > pre_hi);
        assert_eq!(signals.last_event_seq.load(Ordering::Acquire), 42);

        // Retry classification & non-chat query hint
        assert!(is_retryable_act_error("rpc error -32005: queue full"));
        assert!(is_retryable_act_error("rpc error -32004: rate limited"));
        assert!(!is_retryable_act_error("rpc error -32009: forbidden_zone"));

        let obs = harness_core::ogap::ObserveResult {
            session_id: "s1".into(),
            channel: "screen_state".into(),
            state_version: 2,
            captured_at: Utc::now(),
            trusted_meta: {
                let mut tm = Map::new();
                tm.insert("active_scene".into(), json!("in_match"));
                tm.insert("in_match".into(), json!({ "phase": "prep" }));
                tm
            },
            untrusted_fields: Map::new(),
            image_ref: None,
        };
        let hint = build_deliberation_query_hint(&obs, Some("pivot economy endgame"));
        assert!(hint.contains("in_match") && hint.contains("prep") && hint.contains("economy"));
    }

    #[tokio::test]
    async fn wave1_dynamic_settle_budget_and_kpi_reflection_context() {
        let hs = MockOgapPlugin::new()
            .handshake(harness_core::ogap::HandshakeParams {
                protocol_ver: harness_core::ogap::OGAP_PROTOCOL_VERSION.into(),
                auth: PlayerAuth {
                    kind: PlayerAuthKind::PlayerCredentials,
                    account_id: "tester".into(),
                    secret: "secret".into(),
                },
                resume_session_id: None,
                last_acked_seq: None,
            })
            .await
            .unwrap();
        let budget_empty = compute_settle_budget_ms_with_args(&hs.manifest, &[], &[]);
        assert_eq!(budget_empty, 0);
        let budget_one = compute_settle_budget_ms_with_args(
            &hs.manifest,
            &[("h1".into(), "move_to".into())],
            &[],
        );
        assert!((400..=38_000).contains(&budget_one));
        // Args duration_ms overrides short manifest estimate (fixes 23/24 wait false timeout_pending)
        let mut wait_args = Map::new();
        wait_args.insert("duration_ms".into(), json!(3000));
        let budget_wait = compute_settle_budget_ms_with_args(
            &hs.manifest,
            &[("h_w".into(), "wait".into())],
            &[wait_args],
        );
        assert_eq!(budget_wait, 3500);
        let many: Vec<(String, String)> = (0..120)
            .map(|i| (format!("h{i}"), "move_to".into()))
            .collect();
        assert_eq!(compute_settle_budget_ms_with_args(&hs.manifest, &many, &[]), 38_000);

        // Long 30s action (e.g. timed sprint/wait) gets full settle budget without premature 15s cutoff
        let mut long_manifest = hs.manifest.clone();
        long_manifest.actions[0].estimated_duration_ms = Some(30_000);
        let long_name = long_manifest.actions[0].name.clone();
        assert_eq!(
            compute_settle_budget_ms_with_args(&long_manifest, &[("h_long".into(), long_name)], &[]),
            30_500
        );

        // TurnCadenceOutcome backoff: ExplicitWait never stacks idle_ms; DeliberationFailed retries promptly
        assert_eq!(
            compute_cadence_sleep_ms(TurnCadenceOutcome::Productive, 0, 300, 3000),
            300
        );
        assert_eq!(
            compute_cadence_sleep_ms(TurnCadenceOutcome::ExplicitWait, 0, 700, 7500),
            400
        );
        assert_eq!(
            compute_cadence_sleep_ms(TurnCadenceOutcome::DeliberationFailed, 1, 700, 7500),
            500
        );
        assert_eq!(
            compute_cadence_sleep_ms(TurnCadenceOutcome::DeliberationFailed, 2, 700, 7500),
            1500
        );
        assert_eq!(
            compute_cadence_sleep_ms(TurnCadenceOutcome::ActionFailed, 1, 300, 3000),
            300
        );
        assert_eq!(
            compute_cadence_sleep_ms(TurnCadenceOutcome::ActionFailed, 2, 300, 3000),
            1500
        );
        assert_eq!(
            compute_cadence_sleep_ms(TurnCadenceOutcome::ActionFailed, 3, 300, 3000),
            3000
        );
        assert_eq!(
            compute_cadence_sleep_ms(TurnCadenceOutcome::PassiveWait, 0, 300, 3000),
            3000
        );

        let mut kpi = SessionKpiAccumulator {
            ticks: 12,
            deliberations_aborted: 2,
            actions_accepted: 8,
            actions_completed: 7,
            actions_failed: 1,
            ..Default::default()
        };
        let rc = kpi.build_reflection_context(&hs.manifest);
        assert!(!rc.available_actions.is_empty());
        assert_eq!(rc.session_kpi.as_ref().unwrap()["actions_completed"], 7);
        assert_eq!(rc.session_kpi.as_ref().unwrap()["deliberations_aborted"], 2);
        kpi.reset_for_next_session();
        assert_eq!(kpi.ticks, 0);

        let mut rc_state = ReconnectState::new("sess_prev".into(), Some(42));
        assert_eq!(rc_state.next_backoff_ms(), 500);
        assert_eq!(rc_state.next_backoff_ms(), 1000);
        assert_eq!(rc_state.next_backoff_ms(), 2000);
        assert_eq!(rc_state.next_backoff_ms(), 4000);
        assert_eq!(rc_state.next_backoff_ms(), 5000);
        assert_eq!(rc_state.next_backoff_ms(), 5000);
        assert_eq!(rc_state.resume_session_id, "sess_prev");
        assert_eq!(rc_state.last_acked_seq, Some(42));

        // Fix 7: terminal reflection dedup resets ONLY on active gameplay scenes, NOT transient
        // `unknown`/`mode_select`/`lobby`/`match_room`/`loading` blips between post_match sub-screens!
        let active_scenes = default_active_gameplay_scenes();
        for transient in [None, Some("unknown"), Some("mode_select"), Some("lobby"), Some("match_room"), Some("loading"), Some("post_match")] {
            assert!(
                !should_reset_terminal_reflection(transient, &active_scenes),
                "transient/non-gameplay scene {transient:?} must NOT reset reflected_in_terminal_scene"
            );
        }
        for gameplay in [Some("in_match"), Some("in_game"), Some("playing"), Some("combat")] {
            assert!(
                should_reset_terminal_reflection(gameplay, &active_scenes),
                "active gameplay scene {gameplay:?} MUST reset reflected_in_terminal_scene for next session"
            );
        }
    }

    #[tokio::test]
    async fn wave2_action_specs_playbook_schema_stall_error_strip_and_memory_dedup() {
        // 1) StallGuard strips oscillating `last_action_error`
        let ignore = default_ignore_volatile_keys();
        let mut s1 = Map::new();
        s1.insert("active_scene".into(), json!("unknown"));
        s1.insert("last_action_error".into(), json!({"action": "tap", "detail": "err A"}));
        let mut s2 = Map::new();
        s2.insert("active_scene".into(), json!("unknown"));
        s2.insert("last_action_error".into(), json!({"action": "click_text", "detail": "err B longer"}));
        assert_eq!(
            canonicalize_meta_for_stall_guard(&s1, &ignore),
            canonicalize_meta_for_stall_guard(&s2, &ignore),
            "oscillating last_action_error must NOT reset StallGuard repeat_count"
        );

        // 2) Minimized / hidden display errors are recognized as paused display (no reconnect storm)
        assert!(is_transient_display_paused_error("capture failed: target window is minimized"));
        assert!(!is_transient_display_paused_error("ws connection reset by peer"));

        // 3) Compact action specs include description, required keys, and arg schemas
        let hs = MockOgapPlugin::new()
            .handshake(harness_core::ogap::HandshakeParams {
                protocol_ver: harness_core::ogap::OGAP_PROTOCOL_VERSION.into(),
                auth: PlayerAuth {
                    kind: PlayerAuthKind::PlayerCredentials,
                    account_id: "tester".into(),
                    secret: "secret".into(),
                },
                resume_session_id: None,
                last_acked_seq: None,
            })
            .await
            .unwrap();
        let specs = build_compact_action_specs(&hs.manifest);
        let mv_spec = specs.get("move_to").expect("move_to spec");
        assert!(mv_spec["desc"].as_str().is_some_and(|d| !d.is_empty()));
        assert_eq!(mv_spec["required"], json!(["x", "y"]));
        assert_eq!(mv_spec["args"]["x"], json!("integer"));

        // 4) Playbook schema validation rejects missing required args AND undeclared arg keys
        let bad_missing = vec![SequenceStep {
            action_name: "move_to".into(),
            args: Map::new(),
            abort_on_event: vec![],
        }];
        assert!(!validate_playbook_steps(&hs.manifest, &bad_missing));

        let mut bad_extra_args = Map::new();
        bad_extra_args.insert("x".into(), json!(1));
        bad_extra_args.insert("y".into(), json!(2));
        bad_extra_args.insert("ms".into(), json!(1500));
        let bad_extra = vec![SequenceStep {
            action_name: "move_to".into(),
            args: bad_extra_args,
            abort_on_event: vec![],
        }];
        assert!(!validate_playbook_steps(&hs.manifest, &bad_extra));

        // 4b) DB playbook injection filter drops schema-toxic legacy playbooks & wrong-scene playbooks
        let mk_pb = |id: i64, name: &str, trigger: Value, steps: Vec<SequenceStep>| harness_core::Playbook {
            id,
            game_id: hs.manifest.game_id.clone(),
            context_id: "general".into(),
            name: name.into(),
            trigger_conditions: trigger,
            steps,
            attempts: 1,
            successes: 1,
            avg_outcome_score: 0.9,
            last_causal_note: String::new(),
            retired: false,
            updated_at: Utc::now(),
        };
        let mut good_args = Map::new();
        good_args.insert("x".into(), json!(1));
        good_args.insert("y".into(), json!(2));
        let good_step = vec![SequenceStep {
            action_name: "move_to".into(),
            args: good_args,
            abort_on_event: vec![],
        }];
        let pbs = vec![
            mk_pb(1, "toxic_schema", json!({"scene": "in_match"}), bad_extra.clone()),
            mk_pb(2, "wrong_scene", json!({"scene": "lobby"}), good_step.clone()),
            mk_pb(3, "matching_scene", json!({"scene": "in_match"}), good_step.clone()),
            mk_pb(4, "scene_agnostic", json!({}), good_step),
        ];
        let filtered = filter_valid_playbooks_for_scene(&hs.manifest, &pbs, Some("in_match"));
        let names: Vec<&str> = filtered.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, vec!["matching_scene", "scene_agnostic"]);

        // 5) persist_brain_outputs deduplicates similar memory_writes and caps at 2 per tick
        let mem = Arc::new(Mutex::new(PlayerMemoryStore::open_in_memory().unwrap()));
        let brain = Arc::new(MockSlowBrain {
            fixed_response: SlowBrainResponse::default(),
            fail_always: false,
        });
        let player = PlayerRuntime::new(
            "p_dedup",
            mem.clone(),
            brain,
            InMemoryTelemetrySink::new(),
            InMemoryContactChannel::new(4),
        );
        let resp = SlowBrainResponse {
            thought_summary: "ok".into(),
            memory_writes: vec![
                ProposedMemoryWrite {
                    scope: "game".into(),
                    entities: "e1".into(),
                    content: "First durable lesson about managing economy early.".into(),
                },
                ProposedMemoryWrite {
                    scope: "game".into(),
                    entities: "e1".into(),
                    content: "First durable lesson about managing economy early!".into(),
                },
                ProposedMemoryWrite {
                    scope: "game".into(),
                    entities: "e2".into(),
                    content: "Second distinct lesson about defensive positioning.".into(),
                },
                ProposedMemoryWrite {
                    scope: "game".into(),
                    entities: "e3".into(),
                    content: "Third distinct lesson capped beyond 2 per tick.".into(),
                },
            ],
            ..Default::default()
        };
        persist_brain_outputs(&player, &hs.manifest.game_id, Some(&hs.manifest), &resp, false);
        let stored = mem.lock().unwrap().list_recent_memories(10).unwrap();
        assert_eq!(stored.len(), 2, "must dedup near-duplicate and cap at 2 memory_writes/tick");

        // 6) DEF-1: BridgeSignals::reset_for_new_session clears high phase_epoch & seq watermarks
        //    so reconnecting to a restarted plugin (phase_epoch=1) never triggers permanent stale drops!
        let sigs = BridgeSignals::new();
        sigs.record_event_with_phase_epoch(Some(99), true, Some(42));
        assert_eq!(sigs.latest_event_phase_epoch.load(Ordering::Acquire), 42);
        assert_eq!(sigs.last_event_seq.load(Ordering::Acquire), 99);
        sigs.reset_for_new_session();
        assert_eq!(sigs.latest_event_phase_epoch.load(Ordering::Acquire), 0);
        assert_eq!(sigs.last_event_seq.load(Ordering::Acquire), 0);
        sigs.record_event_with_phase_epoch(Some(1), false, Some(1));
        assert!(
            sigs.latest_event_phase_epoch.load(Ordering::Acquire) <= 1,
            "fresh session epoch 1 must not be considered stale after reset_for_new_session"
        );

        // 7) DEF-3 + sibling: build_reflection_context_for_config(false) disables playbooks cleanly
        //    and default_ignore_volatile_keys excludes window_remaining_ms from StallGuard!
        let rc_off = SessionKpiAccumulator::default()
            .build_reflection_context_for_config(&hs.manifest, false);
        assert!(!rc_off.allow_playbooks);
        assert!(rc_off.decision_contexts.is_empty());
        assert!(
            default_ignore_volatile_keys().iter().any(|k| k == "window_remaining_ms"),
            "window_remaining_ms must be ignored by StallGuard signature"
        );
    }

    #[test]
    fn match_ledger_tracker_persists_notes_md_match_jsonl_and_global_log_with_flicker_resilience() {
        let base = std::env::temp_dir().join(format!(
            "bridge_ledger_test_{}",
            Uuid::new_v4().simple()
        ));
        let matches_dir = base.join("matches");
        let global_log = base.join("global_log.jsonl");
        let mut tracker = MatchLedgerTracker::new(Some(matches_dir.clone()), Some(global_log.clone()));
        let active_scenes = default_active_gameplay_scenes();
        let kpi = SessionKpiAccumulator {
            ticks: 12,
            actions_accepted: 8,
            actions_completed: 8,
            slow_tokens_total: 24_000,
            ..Default::default()
        };

        // 1) Lobby does not open a match
        tracker.observe_scene("com.tencent.jkchess", Some("lobby"), false, &active_scenes, &kpi);
        assert!(tracker.active_match_id().is_none());

        // 2) Entering in_match opens match dir + logs match_started globally
        tracker.observe_scene("com.tencent.jkchess", Some("in_match"), false, &active_scenes, &kpi);
        let mid = tracker.active_match_id().expect("match opened").to_string();
        tracker.update_notes("Comp: Pentakill 5 | Econ: 50g slowroll | Carry: Viego (BT+Titans)");
        assert_eq!(tracker.notes_rev(), 1);
        tracker.record_match_tick(json!({"tick": 1, "thought": "buy S1"}));

        let notes_path = matches_dir.join(&mid).join("notes.md");
        let match_log_path = matches_dir.join(&mid).join("match.jsonl");
        assert!(std::fs::read_to_string(&notes_path).unwrap().contains("Pentakill 5"));
        assert!(std::fs::read_to_string(&match_log_path).unwrap().contains("buy S1"));

        // 3) Transient unknown / loading flicker MUST NOT close match or wipe match_notes!
        tracker.observe_scene("com.tencent.jkchess", Some("unknown"), false, &active_scenes, &kpi);
        tracker.observe_scene("com.tencent.jkchess", Some("unknown"), false, &active_scenes, &kpi);
        assert_eq!(tracker.active_match_id(), Some(mid.as_str()));
        assert!(tracker.current_notes().unwrap().contains("Pentakill 5"));

        // 4) VisionDirect mode (`post_match` reported as `"lobby"`): 1st non-match tick preserves
        //    match so VLM can write final placement notes; 2nd consecutive non-match tick closes
        //    Match 1 cleanly and returns ClosedMatchSummary for SQLite + reflection + KPI reset!
        assert!(
            tracker
                .observe_scene("com.tencent.jkchess", Some("lobby"), false, &active_scenes, &kpi)
                .is_none()
        );
        tracker.update_notes("Comp: Pentakill 5 | Finished 2nd | Lesson: scout earlier on 4-2");
        let closed = tracker
            .observe_scene("com.tencent.jkchess", Some("lobby"), false, &active_scenes, &kpi)
            .expect("2nd consecutive non-match tick must close active match");
        assert_eq!(closed.match_id, mid);
        assert_eq!(closed.reason, "returned_to_non_match");
        assert!(closed.final_notes.as_deref().unwrap().contains("Finished 2nd"));
        assert!(tracker.active_match_id().is_none());
        assert!(tracker.current_notes().is_none());
        let gtxt = std::fs::read_to_string(&global_log).unwrap();
        assert!(gtxt.contains("match_started") && gtxt.contains("match_ended") && gtxt.contains("Finished 2nd"));

        // 4b) Entering Match 2 opens a distinct match_id with empty fresh notes
        assert!(
            tracker
                .observe_scene("com.tencent.jkchess", Some("in_match"), false, &active_scenes, &kpi)
                .is_none()
        );
        let mid2 = tracker.active_match_id().expect("match 2 opened").to_string();
        assert_ne!(mid2, mid, "match 2 must have a distinct match_id");
        assert!(tracker.current_notes().is_none());
        let closed2 = tracker
            .observe_scene("com.tencent.jkchess", Some("post_match"), true, &active_scenes, &kpi)
            .expect("terminal_scene closes immediately");
        assert_eq!(closed2.match_id, mid2);
        assert_eq!(closed2.reason, "terminal_scene");

        // 5) hash_local_image_ref_fnv64 distinguishes updated JPEG frames for StallGuard
        let img_file = base.join("frame.jpg");
        std::fs::write(&img_file, b"FRAME_A_1234567890_ABCDEF").unwrap();
        let uri = format!(
            "file:///{}",
            img_file.to_string_lossy().replace('\\', "/").trim_start_matches('/')
        );
        let iref = harness_core::ogap::ImageRef {
            uri,
            mime: "image/jpeg".into(),
            width: 1280,
            height: 728,
            expires_at: Utc::now(),
        };
        let h1 = hash_local_image_ref_fnv64(Some(&iref)).unwrap();
        std::fs::write(&img_file, b"FRAME_B_9876543210_ZYXWVU").unwrap();
        let h2 = hash_local_image_ref_fnv64(Some(&iref)).unwrap();
        assert_ne!(h1, h2, "StallGuard image hash must change when frame bytes change");

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn round2_pending_kpi_drain_eliminates_early_wakeup_undercount_and_logs_interrupted() {
        let signals = BridgeSignals::new();
        let mut kpi = SessionKpiAccumulator::default();
        let mut pending: Vec<String> = Vec::new();

        // Simulate 3 accepted actions: 1 normal action (already completed), 1 wait (broken out
        // early on wakeup -> interrupted shortly after), 1 delayed action (completes next tick).
        for h in ["h_done", "h_wait_early", "h_late"] {
            kpi.actions_accepted += 1;
            pending.push(h.to_string());
        }
        signals.record_action_result(
            "h_done".into(),
            ActionExecutionStatus::Completed,
            "ok".into(),
        );

        // Drain 1 (immediately after early-wakeup settle break): tallies h_done, retains unsettled
        let d1 = signals.drain_pending_kpi(&mut pending, &mut kpi);
        assert_eq!(d1, 1);
        assert_eq!(kpi.actions_completed, 1);
        assert_eq!(pending.len(), 2);

        // Repeated drain while still unsettled MUST NOT double-count h_done
        assert_eq!(signals.drain_pending_kpi(&mut pending, &mut kpi), 0);
        assert_eq!(kpi.actions_completed, 1);

        // Wait handle cancels/settles as Interrupted, late handle completes on next tick
        signals.record_action_result(
            "h_wait_early".into(),
            ActionExecutionStatus::Interrupted,
            "early_wakeup_event".into(),
        );
        signals.record_action_result(
            "h_late".into(),
            ActionExecutionStatus::Completed,
            "ok".into(),
        );
        let d2 = signals.drain_pending_kpi(&mut pending, &mut kpi);
        assert_eq!(d2, 2);
        assert!(pending.is_empty());
        assert_eq!(kpi.actions_accepted, 3);
        assert_eq!(kpi.actions_completed, 2);
        assert_eq!(kpi.actions_interrupted, 1);
        assert_eq!(kpi.actions_failed, 0);
        assert_eq!(
            kpi.actions_accepted,
            kpi.actions_completed + kpi.actions_failed + kpi.actions_interrupted
        );

        // Verify MatchLedgerTracker::close_active_match persists `actions_interrupted` in global_log
        let base = std::env::temp_dir().join(format!(
            "bridge_kpi_log_test_{}",
            Uuid::new_v4().simple()
        ));
        let global_log = base.join("global_log.jsonl");
        let mut tracker = MatchLedgerTracker::new(Some(base.join("matches")), Some(global_log.clone()));
        let active_scenes = default_active_gameplay_scenes();
        tracker.observe_scene("com.tencent.jkchess", Some("in_match"), false, &active_scenes, &kpi);
        tracker.close_active_match("com.tencent.jkchess", "process_exit", &kpi);
        let lines: Vec<Value> = std::fs::read_to_string(&global_log)
            .unwrap()
            .lines()
            .filter_map(|l| serde_json::from_str(l).ok())
            .collect();
        let ended = lines
            .iter()
            .find(|v| v["event"] == "match_ended")
            .expect("match_ended entry");
        assert_eq!(ended["payload"]["kpi"]["actions_accepted"], json!(3));
        assert_eq!(ended["payload"]["kpi"]["actions_completed"], json!(2));
        assert_eq!(ended["payload"]["kpi"]["actions_interrupted"], json!(1));
        assert_eq!(ended["payload"]["kpi"]["actions_failed"], json!(0));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn round2_audit_match_start_resets_lobby_kpi_and_close_drains_late_results() {
        let base = std::env::temp_dir().join(format!(
            "bridge_audit_kpi_test_{}",
            Uuid::new_v4().simple()
        ));
        let global_log = base.join("global_log.jsonl");
        let mut tracker = MatchLedgerTracker::new(Some(base.join("matches")), Some(global_log.clone()));
        let active_scenes = default_active_gameplay_scenes();
        let signals = BridgeSignals::new();
        let mut pending: Vec<String> = Vec::new();
        let mut kpi = SessionKpiAccumulator {
            ticks: 13,
            actions_accepted: 9,
            actions_completed: 9,
            slow_tokens_total: 29_730,
            ..Default::default()
        };

        // Lobby ticks stay None and do NOT open a match
        assert!(matches!(
            tracker.observe_scene_transition(
                "com.tencent.jkchess",
                Some("lobby"),
                false,
                &active_scenes,
                &kpi,
            ),
            MatchSceneTransition::None
        ));

        // Transitioning into in_match returns `Started` so bridge resets lobby KPI cleanly
        assert!(matches!(
            tracker.observe_scene_transition(
                "com.tencent.jkchess",
                Some("in_match"),
                false,
                &active_scenes,
                &kpi,
            ),
            MatchSceneTransition::Started
        ));
        kpi.reset_for_next_session();
        kpi.ticks = 1;
        pending.clear();

        // Execute 2 in-match actions: 1 completed immediately, 1 arrives 30ms later during match close
        kpi.actions_accepted += 2;
        kpi.slow_tokens_total = kpi.slow_tokens_total.saturating_add(12_000);
        pending.push("m_done".into());
        pending.push("m_late".into());
        signals.record_action_result(
            "m_done".into(),
            ActionExecutionStatus::Completed,
            "ok".into(),
        );
        signals.drain_pending_kpi(&mut pending, &mut kpi);
        assert_eq!(pending.len(), 1);

        // 1st lobby tick MUST NOT trigger `would_close_on_scene`; 2nd MUST!
        assert!(!tracker.would_close_on_scene(Some("unknown"), false, &active_scenes));
        assert!(!tracker.would_close_on_scene(Some("lobby"), false, &active_scenes));
        assert!(matches!(
            tracker.observe_scene_transition(
                "com.tencent.jkchess",
                Some("lobby"),
                false,
                &active_scenes,
                &kpi,
            ),
            MatchSceneTransition::None
        ));
        assert!(tracker.would_close_on_scene(Some("lobby"), false, &active_scenes));

        // Spawn late action_result 30ms from now -> drain_pending_kpi_with_wait captures it before close!
        let sig_bg = signals.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(30)).await;
            sig_bg.record_action_result(
                "m_late".into(),
                ActionExecutionStatus::Interrupted,
                "early_wakeup_event".into(),
            );
        });
        drain_pending_kpi_with_wait(&signals, &mut pending, &mut kpi, Duration::from_millis(150))
            .await;
        assert!(pending.is_empty());

        let closed = tracker.observe_scene_transition(
            "com.tencent.jkchess",
            Some("lobby"),
            false,
            &active_scenes,
            &kpi,
        );
        assert!(matches!(closed, MatchSceneTransition::Closed(_)));

        let lines: Vec<Value> = std::fs::read_to_string(&global_log)
            .unwrap()
            .lines()
            .filter_map(|l| serde_json::from_str(l).ok())
            .collect();
        let ended = lines
            .iter()
            .find(|v| v["event"] == "match_ended")
            .expect("match_ended entry");
        // Strictly in-match KPI only (zero lobby leakage) and 2/2 handles reconciled!
        assert_eq!(ended["payload"]["kpi"]["ticks"], json!(1));
        assert_eq!(ended["payload"]["kpi"]["actions_accepted"], json!(2));
        assert_eq!(ended["payload"]["kpi"]["actions_completed"], json!(1));
        assert_eq!(ended["payload"]["kpi"]["actions_interrupted"], json!(1));
        assert_eq!(ended["payload"]["kpi"]["actions_failed"], json!(0));
        assert_eq!(ended["payload"]["kpi"]["slow_tokens_total"], json!(12_000));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn non_gameplay_static_screen_enters_five_minute_anti_burn_wait() {
        assert_eq!(
            compute_post_turn_sleep_ms(PostTurnSleepInput {
                mounted: true,
                in_active_gameplay_scene: false,
                in_prep_phase: false,
                in_early_arena_no_shop: false,
                needs_immediate_followup: false,
                repeat_count: 5,
                repeat_threshold: 3,
                max_backoff_ms: 30_000,
                turn_outcome: TurnCadenceOutcome::PassiveWait,
                consecutive_fail_turns: 0,
                suggested_wait_ms: Some(15_000),
                active_ms: 450,
                idle_ms: 7_000,
            }),
            300_000
        );
        // Active gameplay scenes stay responsive even with high repeat_count.
        assert_eq!(
            compute_post_turn_sleep_ms(PostTurnSleepInput {
                mounted: true,
                in_active_gameplay_scene: true,
                in_prep_phase: false,
                in_early_arena_no_shop: false,
                needs_immediate_followup: false,
                repeat_count: 5,
                repeat_threshold: 3,
                max_backoff_ms: 30_000,
                turn_outcome: TurnCadenceOutcome::PassiveWait,
                consecutive_fail_turns: 0,
                suggested_wait_ms: Some(12_000),
                active_ms: 450,
                idle_ms: 7_000,
            }),
            30_000
        );
    }

    #[test]
    fn post_turn_sleep_never_long_sleeps_in_productive_prep_or_early_intro() {
        assert_eq!(
            compute_post_turn_sleep_ms(PostTurnSleepInput {
                mounted: true,
                in_active_gameplay_scene: true,
                in_prep_phase: true,
                in_early_arena_no_shop: false,
                needs_immediate_followup: false,
                repeat_count: 0,
                repeat_threshold: 3,
                max_backoff_ms: 30_000,
                turn_outcome: TurnCadenceOutcome::Productive,
                consecutive_fail_turns: 0,
                suggested_wait_ms: Some(12_000),
                active_ms: 450,
                idle_ms: 7_000,
            }),
            450
        );
        assert_eq!(
            compute_post_turn_sleep_ms(PostTurnSleepInput {
                mounted: true,
                in_active_gameplay_scene: true,
                in_prep_phase: true,
                in_early_arena_no_shop: false,
                needs_immediate_followup: true,
                repeat_count: 0,
                repeat_threshold: 3,
                max_backoff_ms: 30_000,
                turn_outcome: TurnCadenceOutcome::PassiveWait,
                consecutive_fail_turns: 0,
                suggested_wait_ms: Some(12_000),
                active_ms: 450,
                idle_ms: 7_000,
            }),
            450
        );
        assert_eq!(
            compute_post_turn_sleep_ms(PostTurnSleepInput {
                mounted: true,
                in_active_gameplay_scene: true,
                in_prep_phase: false,
                in_early_arena_no_shop: true,
                needs_immediate_followup: false,
                repeat_count: 0,
                repeat_threshold: 3,
                max_backoff_ms: 30_000,
                turn_outcome: TurnCadenceOutcome::PassiveWait,
                consecutive_fail_turns: 0,
                suggested_wait_ms: Some(8_000),
                active_ms: 450,
                idle_ms: 7_000,
            }),
            2_500
        );
        assert_eq!(
            compute_post_turn_sleep_ms(PostTurnSleepInput {
                mounted: true,
                in_active_gameplay_scene: true,
                in_prep_phase: false,
                in_early_arena_no_shop: false,
                needs_immediate_followup: false,
                repeat_count: 0,
                repeat_threshold: 3,
                max_backoff_ms: 30_000,
                turn_outcome: TurnCadenceOutcome::PassiveWait,
                consecutive_fail_turns: 0,
                suggested_wait_ms: Some(12_000),
                active_ms: 450,
                idle_ms: 7_000,
            }),
            12_000
        );
    }

    #[tokio::test]
    async fn settle_budget_scales_buy_xp_and_roll_and_buy_args() {
        let hs = MockOgapPlugin::new()
            .handshake(harness_core::ogap::HandshakeParams {
                protocol_ver: harness_core::ogap::OGAP_PROTOCOL_VERSION.into(),
                auth: PlayerAuth {
                    kind: PlayerAuthKind::PlayerCredentials,
                    account_id: "tester".into(),
                    secret: "secret".into(),
                },
                resume_session_id: None,
                last_acked_seq: None,
            })
            .await
            .unwrap();
        let xp_budget = compute_settle_budget_ms_with_args(
            &hs.manifest,
            &[("h1".into(), "buy_xp".into())],
            &[json!({ "times": 8 }).as_object().unwrap().clone()],
        );
        assert!(xp_budget >= 5_500, "expected buy_xp(8) budget >= 5500ms, got {xp_budget}");
        let rb_budget = compute_settle_budget_ms_with_args(
            &hs.manifest,
            &[("h2".into(), "roll_and_buy".into())],
            &[json!({ "max_rolls": 10, "pre_sell_slots": ["B1", "B2"] })
                .as_object()
                .unwrap()
                .clone()],
        );
        assert!(rb_budget >= 12_000, "expected roll_and_buy(10, 2 sells) budget >= 12000ms, got {rb_budget}");
    }

    #[test]
    fn should_count_closed_match_filters_transient_flickers() {
        assert!(!should_count_closed_match(1, 0));
        assert!(!should_count_closed_match(1, 1));
        assert!(should_count_closed_match(2, 1));
        assert!(!should_count_closed_match(4, 0));
        assert!(should_count_closed_match(5, 0));
    }

    #[test]
    fn discard_active_match_prevents_ghost_process_exit_record() {
        let dir = std::env::temp_dir().join(format!("pb_discard_{}", Uuid::new_v4()));
        let global_log = dir.join("global_log.jsonl");
        let mut tracker =
            MatchLedgerTracker::new(Some(dir.join("matches")), Some(global_log.clone()));
        let kpi = SessionKpiAccumulator {
            ticks: 1,
            ..SessionKpiAccumulator::default()
        };
        let _ = tracker.observe_scene_transition(
            "g",
            Some("in_match"),
            false,
            &[],
            &kpi,
        );
        assert!(tracker.active_match_id().is_some());
        if should_count_closed_match(kpi.ticks, tracker.active_notes_rev()) {
            tracker.close_active_match("g", "process_exit", &kpi);
        } else {
            tracker.discard_active_match();
        }
        assert!(tracker.active_match_id().is_none());
        let log_txt = std::fs::read_to_string(&global_log).unwrap_or_default();
        assert!(
            !log_txt.contains("match_ended"),
            "1-tick shutdown must not emit ghost match_ended: {log_txt}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_player_foundation_loads_file_and_fails_fast_when_missing() {
        let base = std::env::temp_dir().join(format!("ph_found_{}", Uuid::new_v4().simple()));
        std::fs::create_dir_all(&base).unwrap();
        let cfg_path = base.join("player.json");
        let rules_path = base.join("rules.md");
        std::fs::write(&rules_path, "rule alpha\nrule beta").unwrap();

        let make_cfg = |file_opt: Option<&str>, inline: Option<&str>| PlayerBridgeConfig {
            player_id: "p1".into(),
            auth: AuthSpec {
                kind: PlayerAuthKind::PlayerCredentials,
                account_id: "a1".into(),
                secret_env: "MISSING_ENV".into(),
            },
            plugin_ws: None,
            proxy_url: None,
            proxy_url_env: None,
            memory_db: None,
            telemetry_log: None,
            tick_interval_ms: 5000,
            active_tick_interval_ms: None,
            idle_tick_interval_ms: None,
            stall_guard: StallGuardConfig::default(),
            slow_brain: SlowBrainSpec::Mock {
                thought: String::new(),
            },
            slow_brain_deep: None,
            slow_brain_fallback: None,
            decision_brain: DecisionBrainSpec::Disabled,
            risk_governor: RiskGovernorConfig::default(),
            channels: None,
            player_foundation: inline.map(str::to_string),
            player_foundation_file: file_opt.map(str::to_string),
            cartridges: vec![],
            initial_game_id: None,
            enable_playbooks: false,
            max_semantic_memories: 0,
            max_episodic_memories: 1,
            max_reflection_memories: 1,
            match_log_dir: None,
            global_log: None,
            max_matches: None,
        };

        let ok = resolve_player_foundation(&make_cfg(Some("rules.md"), Some("stale")), &cfg_path)
            .unwrap();
        assert_eq!(ok.as_deref(), Some("rule alpha\nrule beta"));
        assert!(resolve_player_foundation(&make_cfg(Some("missing.md"), Some("stale")), &cfg_path).is_err());
        assert_eq!(
            resolve_player_foundation(&make_cfg(None, Some("inline")), &cfg_path).unwrap().as_deref(),
            Some("inline")
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn should_use_deep_brain_routes_on_high_stakes_or_active_modal() {
        let mut m = Map::new();
        assert!(!should_use_deep_brain(&m));
        m.insert("high_stakes".into(), json!(false));
        assert!(!should_use_deep_brain(&m));
        m.insert("high_stakes".into(), json!(true));
        assert!(should_use_deep_brain(&m));
        m.insert("high_stakes".into(), json!(false));
        m.insert("active_modal".into(), json!("choice_3"));
        assert!(should_use_deep_brain(&m));
        m.insert("active_modal".into(), json!(""));
        assert!(!should_use_deep_brain(&m));
    }

    #[test]
    fn evaluate_case_assertions_checks_actions_args_and_forbids() {
        let mut a1 = Map::new();
        a1.insert("slot".into(), json!(6));
        a1.insert("tags".into(), json!(["t1", "t2"]));
        let resp = SlowBrainResponse {
            thought_summary: "Choose alpha strategy carefully".into(),
            proposed_actions: vec![harness_core::ProposedAction {
                action_name: "alpha_action".into(),
                args: a1,
            }],
            match_notes: Some("plan beta".into()),
            ..Default::default()
        };
        let expect_ok = EvalExpectations {
            must_include_any_action: vec!["alpha_action".into(), "other".into()],
            must_not_include_actions: vec!["banned_action".into()],
            require_action_args: vec![
                ActionArgRule {
                    action: "alpha_action".into(),
                    arg: "slot".into(),
                    eq: Some(json!(6)),
                    gt: None,
                    lt: None,
                    in_values: None,
                    non_empty: None,
                },
                ActionArgRule {
                    action: "alpha_action".into(),
                    arg: "tags".into(),
                    eq: None,
                    gt: None,
                    lt: None,
                    in_values: None,
                    non_empty: Some(true),
                },
            ],
            forbid_action_args: vec![ActionArgRule {
                action: "alpha_action".into(),
                arg: "slot".into(),
                eq: None,
                gt: Some(8.0),
                lt: None,
                in_values: None,
                non_empty: None,
            }],
            min_actions: Some(1),
            max_actions: Some(3),
            thought_or_notes_contains_any: vec!["beta".into()],
        };
        assert!(evaluate_case_assertions(&expect_ok, &resp).is_empty());

        let expect_fail = EvalExpectations {
            must_not_include_actions: vec!["alpha_action".into()],
            forbid_action_args: vec![ActionArgRule {
                action: "alpha_action".into(),
                arg: "slot".into(),
                eq: None,
                gt: Some(4.0),
                lt: None,
                in_values: None,
                non_empty: None,
            }],
            ..Default::default()
        };
        assert_eq!(evaluate_case_assertions(&expect_fail, &resp).len(), 2);
    }
}
