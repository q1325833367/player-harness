//! Strictly read-only, append-only Observer Telemetry & Replay Bus.
//!
//! By architectural invariant, observer consumers subscribe to a read-only broadcast stream
//! or tail an append-only JSONL replay file. No write-back or command-injection path exists.

use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::broadcast;

use crate::error::Result;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TelemetryKind {
    Handshake,
    Observation,
    Event,
    ActIssued,
    ActAccepted,
    ActRejected,
    ActionResult,
    SlowBrainDeliberation,
    DecisionFrame,
    DecisionReply,
    CancelIssued,
    LeaseTransition,
    MemoryWrite,
    ParityAudit,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetryRecord {
    pub seq: u64,
    pub at: DateTime<Utc>,
    pub player_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    pub kind: TelemetryKind,
    pub payload: Value,
}

/// Write-side trait used internally by `PlayerRuntime` and `SessionRuntime`.
pub trait TelemetrySink: Send + Sync {
    fn emit(&self, player_id: &str, session_id: Option<&str>, kind: TelemetryKind, payload: Value);
    fn subscribe_readonly(&self) -> broadcast::Receiver<TelemetryRecord>;
}

/// Append-only NDJSON observer file sink + read-only live broadcast stream.
/// Sequence assignment and file append share a single mutex so concurrent emitters
/// can never flush out-of-order `seq` numbers to disk.
pub struct JsonlTelemetrySink {
    writer: Mutex<(u64, File)>,
    tx: broadcast::Sender<TelemetryRecord>,
}

impl JsonlTelemetrySink {
    pub fn open(path: impl AsRef<Path>) -> Result<Arc<Self>> {
        let p = path.as_ref();
        if let Some(parent) = p.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let initial_seq = Self::read_last_seq(p);
        let file = OpenOptions::new().create(true).append(true).open(p)?;
        let (tx, _) = broadcast::channel(512);
        Ok(Arc::new(Self {
            writer: Mutex::new((initial_seq, file)),
            tx,
        }))
    }

    fn read_last_seq(path: &Path) -> u64 {
        let Ok(f) = File::open(path) else {
            return 0;
        };
        let mut max_seq = 0u64;
        for line in BufReader::new(f).lines().map_while(std::result::Result::ok) {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<Value>(trimmed)
                && let Some(s) = v.get("seq").and_then(Value::as_u64)
            {
                max_seq = max_seq.max(s);
            }
        }
        max_seq
    }
}

impl TelemetrySink for JsonlTelemetrySink {
    fn emit(&self, player_id: &str, session_id: Option<&str>, kind: TelemetryKind, payload: Value) {
        let rec_opt = if let Ok(mut guard) = self.writer.lock() {
            guard.0 = guard.0.saturating_add(1);
            let rec = TelemetryRecord {
                seq: guard.0,
                at: Utc::now(),
                player_id: player_id.to_string(),
                session_id: session_id.map(str::to_string),
                kind,
                payload,
            };
            if let Ok(line) = serde_json::to_string(&rec) {
                let _ = writeln!(guard.1, "{line}");
                let _ = guard.1.flush();
            }
            Some(rec)
        } else {
            None
        };
        if let Some(rec) = rec_opt {
            let _ = self.tx.send(rec);
        }
    }

    fn subscribe_readonly(&self) -> broadcast::Receiver<TelemetryRecord> {
        self.tx.subscribe()
    }
}

/// In-memory strictly read-only telemetry sink for tests and deterministic replay verification.
pub struct InMemoryTelemetrySink {
    state: Mutex<(u64, Vec<TelemetryRecord>)>,
    tx: broadcast::Sender<TelemetryRecord>,
}

impl InMemoryTelemetrySink {
    pub fn new() -> Arc<Self> {
        let (tx, _) = broadcast::channel(512);
        Arc::new(Self {
            state: Mutex::new((0, Vec::new())),
            tx,
        })
    }

    pub fn snapshot(&self) -> Vec<TelemetryRecord> {
        self.state
            .lock()
            .map(|g| g.1.clone())
            .unwrap_or_default()
    }
}

impl Default for InMemoryTelemetrySink {
    fn default() -> Self {
        let (tx, _) = broadcast::channel(512);
        Self {
            state: Mutex::new((0, Vec::new())),
            tx,
        }
    }
}

impl TelemetrySink for InMemoryTelemetrySink {
    fn emit(&self, player_id: &str, session_id: Option<&str>, kind: TelemetryKind, payload: Value) {
        let rec_opt = if let Ok(mut guard) = self.state.lock() {
            guard.0 = guard.0.saturating_add(1);
            let rec = TelemetryRecord {
                seq: guard.0,
                at: Utc::now(),
                player_id: player_id.to_string(),
                session_id: session_id.map(str::to_string),
                kind,
                payload,
            };
            guard.1.push(rec.clone());
            Some(rec)
        } else {
            None
        };
        if let Some(rec) = rec_opt {
            let _ = self.tx.send(rec);
        }
    }

    fn subscribe_readonly(&self) -> broadcast::Receiver<TelemetryRecord> {
        self.tx.subscribe()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn telemetry_seq_is_strictly_monotonic_and_readonly() {
        let sink = InMemoryTelemetrySink::new();
        let mut rx = sink.subscribe_readonly();
        sink.emit("p1", Some("s1"), TelemetryKind::Handshake, json!({"ok": true}));
        sink.emit("p1", Some("s1"), TelemetryKind::ActIssued, json!({"action": "move_to"}));

        let snap = sink.snapshot();
        assert_eq!(snap.len(), 2);
        assert_eq!(snap[0].seq, 1);
        assert_eq!(snap[1].seq, 2);
        let first = rx.try_recv().unwrap();
        assert_eq!(first.seq, 1);
        assert_eq!(first.kind, TelemetryKind::Handshake);
    }

    #[test]
    fn jsonl_sink_resumes_monotonic_seq_across_reopen() {
        let path = std::env::temp_dir().join(format!(
            "harness_telemetry_resume_{}.jsonl",
            uuid::Uuid::new_v4().simple()
        ));
        {
            let sink = JsonlTelemetrySink::open(&path).unwrap();
            sink.emit("p1", Some("s1"), TelemetryKind::Handshake, json!({}));
            sink.emit(
                "p1",
                Some("s1"),
                TelemetryKind::ActRejected,
                json!({"code": -32005}),
            );
        }
        {
            let sink2 = JsonlTelemetrySink::open(&path).unwrap();
            sink2.emit(
                "p1",
                Some("s1"),
                TelemetryKind::SlowBrainDeliberation,
                json!({"ok": true}),
            );
        }
        let content = std::fs::read_to_string(&path).unwrap();
        let seqs: Vec<u64> = content
            .lines()
            .filter_map(|l| serde_json::from_str::<TelemetryRecord>(l).ok())
            .map(|r| r.seq)
            .collect();
        let _ = std::fs::remove_file(&path);
        assert_eq!(seqs, vec![1, 2, 3]);
    }

    #[test]
    fn concurrent_emit_preserves_strict_seq_order_on_jsonl_and_memory_sinks() {
        let path = std::env::temp_dir().join(format!(
            "harness_telemetry_concurrent_{}.jsonl",
            uuid::Uuid::new_v4().simple()
        ));
        let jsonl = JsonlTelemetrySink::open(&path).unwrap();
        let mem = InMemoryTelemetrySink::new();
        let mut handles = Vec::new();
        for t in 0..4usize {
            let j = jsonl.clone();
            let m = mem.clone();
            handles.push(std::thread::spawn(move || {
                for i in 0..40usize {
                    let payload = json!({"thread": t, "iter": i});
                    j.emit("p1", Some("s1"), TelemetryKind::Event, payload.clone());
                    m.emit("p1", Some("s1"), TelemetryKind::Event, payload);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let content = std::fs::read_to_string(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let file_seqs: Vec<u64> = content
            .lines()
            .filter_map(|l| serde_json::from_str::<TelemetryRecord>(l).ok())
            .map(|r| r.seq)
            .collect();
        let mem_seqs: Vec<u64> = mem.snapshot().into_iter().map(|r| r.seq).collect();
        let expected: Vec<u64> = (1..=160).collect();
        assert_eq!(file_seqs, expected, "JSONL sink must preserve strictly monotonic seq order under concurrency");
        assert_eq!(mem_seqs, expected, "In-memory sink must preserve strictly monotonic seq order under concurrency");
    }
}
