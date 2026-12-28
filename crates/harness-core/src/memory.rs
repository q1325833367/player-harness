//! Four-Layer Scoped Player Memory with Provenance Tainting and Generic Evolvable Playbooks.
//!
//! Architecture invariants:
//! - Player memory lives outside any single game (`PlayerRuntime`).
//! - Game-scoped memories and `Playbook`s are isolated by `game_id` (never leak across games).
//! - Every persisted memory carries `Provenance`: `ExternalUntrusted` data can NEVER be
//!   laundered into `SelfObservation` or `SelfReflection` during sleep consolidation.

use std::path::Path;

use chrono::{DateTime, Utc};
use ogap_protocol::SequenceStep;
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{HarnessError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Provenance {
    SelfObservation,
    SelfReflection,
    ExternalUntrusted,
}

impl Provenance {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::SelfObservation => "self_observation",
            Self::SelfReflection => "self_reflection",
            Self::ExternalUntrusted => "external_untrusted",
        }
    }

    pub fn from_db(s: &str) -> Self {
        match s {
            "self_observation" => Self::SelfObservation,
            "self_reflection" => Self::SelfReflection,
            _ => Self::ExternalUntrusted,
        }
    }

    /// Taint-preserving merge rule: if ANY input is untrusted, output remains `ExternalUntrusted`.
    pub fn merge_taint(inputs: &[Provenance]) -> Self {
        if inputs.contains(&Self::ExternalUntrusted) {
            Self::ExternalUntrusted
        } else {
            Self::SelfReflection
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryLayer {
    Episodic,
    Semantic,
    Reflection,
}

impl MemoryLayer {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Episodic => "episodic",
            Self::Semantic => "semantic",
            Self::Reflection => "reflection",
        }
    }

    pub fn from_db(s: &str) -> Self {
        match s {
            "semantic" => Self::Semantic,
            "reflection" => Self::Reflection,
            _ => Self::Episodic,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryScope {
    Global,
    Game(String),
}

impl MemoryScope {
    pub fn as_db(&self) -> String {
        match self {
            Self::Global => "global".to_string(),
            Self::Game(g) => format!("game:{g}"),
        }
    }

    pub fn from_db(s: &str) -> Self {
        if let Some(g) = s.strip_prefix("game:") {
            Self::Game(g.to_string())
        } else {
            Self::Global
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryEntry {
    pub id: i64,
    pub scope: MemoryScope,
    pub game_id: String,
    pub layer: MemoryLayer,
    pub provenance: Provenance,
    pub entities: String,
    pub content: String,
    pub importance: f64,
    pub consolidated: bool,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Contact {
    pub id: i64,
    pub game_id: String,
    pub in_game_name: String,
    pub external_contact: Option<String>,
    pub notes: String,
    pub provenance: Provenance,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Commitment {
    pub id: i64,
    pub game_id: String,
    pub with_who: String,
    pub summary: String,
    pub due_at: Option<String>,
    pub status: String,
    pub provenance: Provenance,
    pub created_at: DateTime<Utc>,
}

/// Persisted bidirectional offline chat message across Web DM and external IM channels.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub id: i64,
    pub channel: String,
    pub peer_id: String,
    pub peer_name: String,
    /// `"inbound"` (from human/external peer) or `"outbound"` (from AI player)
    pub direction: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thought_summary: Option<String>,
    pub provenance: Provenance,
    pub created_at: DateTime<Utc>,
}

/// Generic, game-scoped evolvable multi-step action pattern (never hardcoded to one game).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Playbook {
    pub id: i64,
    pub game_id: String,
    pub context_id: String,
    pub name: String,
    pub trigger_conditions: Value,
    pub steps: Vec<SequenceStep>,
    pub attempts: u32,
    pub successes: u32,
    pub avg_outcome_score: f64,
    pub last_causal_note: String,
    pub retired: bool,
    pub updated_at: DateTime<Utc>,
}

/// Game-agnostic entity tag filter supporting optional `scene:<name>` and `mode:<name>` scopes
/// inside a memory row's comma/whitespace-separated `entities` string.
pub(crate) fn entities_matches_scene_and_mode(
    entities: &str,
    active_scene: Option<&str>,
    active_mode: Option<&str>,
) -> bool {
    let mut scene_tags: Vec<&str> = Vec::new();
    let mut mode_tags: Vec<&str> = Vec::new();
    for raw_tok in entities.split([',', ';', '|', ' ', '\t', '\n']) {
        let tok = raw_tok.trim();
        if let Some(sc) = tok.strip_prefix("scene:") {
            let sc = sc.trim();
            if !sc.is_empty() {
                scene_tags.push(sc);
            }
        } else if let Some(md) = tok.strip_prefix("mode:") {
            let md = md.trim();
            if !md.is_empty() {
                mode_tags.push(md);
            }
        }
    }
    if !scene_tags.is_empty()
        && let Some(cur_scene) = active_scene.map(str::trim).filter(|s| !s.is_empty())
        && !scene_tags
            .iter()
            .any(|t| t.eq_ignore_ascii_case("all") || t.eq_ignore_ascii_case(cur_scene))
    {
        return false;
    }
    if !mode_tags.is_empty()
        && let Some(cur_mode) = active_mode.map(str::trim).filter(|s| !s.is_empty())
        && !mode_tags
            .iter()
            .any(|t| t.eq_ignore_ascii_case("all") || t.eq_ignore_ascii_case(cur_mode))
    {
        return false;
    }
    true
}

fn normalize_memory_content(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Cross-game player memory, friend graph, commitments, and game-scoped Playbooks.
pub struct PlayerMemoryStore {
    conn: Connection,
}

impl PlayerMemoryStore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let conn = Connection::open(path)?;
        let store = Self { conn };
        store.init_schema()?;
        Ok(store)
    }

    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        let store = Self { conn };
        store.init_schema()?;
        Ok(store)
    }

    fn init_schema(&self) -> Result<()> {
        self.conn.execute_batch(
            r#"
            PRAGMA journal_mode = WAL;

            CREATE TABLE IF NOT EXISTS identities (
                game_id TEXT NOT NULL,
                account_name TEXT NOT NULL,
                character_name TEXT,
                created_at TEXT NOT NULL,
                PRIMARY KEY (game_id, account_name)
            );

            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scope TEXT NOT NULL DEFAULT 'global',
                game_id TEXT NOT NULL,
                layer TEXT NOT NULL DEFAULT 'episodic',
                provenance TEXT NOT NULL DEFAULT 'self_observation',
                entities TEXT NOT NULL DEFAULT '',
                content TEXT NOT NULL,
                importance REAL NOT NULL DEFAULT 0.5,
                consolidated INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                content,
                entities,
                content='memories',
                content_rowid='id',
                tokenize='trigram'
            );

            CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
                INSERT INTO memories_fts(rowid, content, entities)
                VALUES (new.id, new.content, new.entities);
            END;

            CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
                INSERT INTO memories_fts(memories_fts, rowid, content, entities)
                VALUES ('delete', old.id, old.content, old.entities);
            END;

            CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE OF content, entities ON memories BEGIN
                INSERT INTO memories_fts(memories_fts, rowid, content, entities)
                VALUES ('delete', old.id, old.content, old.entities);
                INSERT INTO memories_fts(rowid, content, entities)
                VALUES (new.id, new.content, new.entities);
            END;

            CREATE TABLE IF NOT EXISTS contacts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                game_id TEXT NOT NULL,
                in_game_name TEXT NOT NULL,
                external_contact TEXT,
                notes TEXT NOT NULL DEFAULT '',
                provenance TEXT NOT NULL DEFAULT 'external_untrusted',
                updated_at TEXT NOT NULL,
                UNIQUE(game_id, in_game_name)
            );

            CREATE TABLE IF NOT EXISTS commitments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                game_id TEXT NOT NULL,
                with_who TEXT NOT NULL,
                summary TEXT NOT NULL,
                due_at TEXT,
                status TEXT NOT NULL DEFAULT 'open',
                provenance TEXT NOT NULL DEFAULT 'self_observation',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS playbooks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                game_id TEXT NOT NULL,
                context_id TEXT NOT NULL,
                name TEXT NOT NULL,
                trigger_conditions TEXT NOT NULL DEFAULT '{}',
                steps_json TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                successes INTEGER NOT NULL DEFAULT 0,
                avg_outcome_score REAL NOT NULL DEFAULT 0.5,
                last_causal_note TEXT NOT NULL DEFAULT '',
                retired INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL,
                UNIQUE(game_id, context_id, name)
            );

            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                channel TEXT NOT NULL,
                peer_id TEXT NOT NULL,
                peer_name TEXT NOT NULL,
                direction TEXT NOT NULL,
                content TEXT NOT NULL,
                thought_summary TEXT,
                provenance TEXT NOT NULL DEFAULT 'external_untrusted',
                created_at TEXT NOT NULL
            );
            "#,
        )?;
        Ok(())
    }

    /// Runs `PRAGMA wal_checkpoint(TRUNCATE)` so file-backed SQLite databases leave `0 B` WAL
    /// on disk after graceful shutdown, failing explicitly if SQLite reports `busy != 0`.
    pub fn checkpoint_wal_truncate(&self) -> Result<()> {
        let (busy, log, checkpointed): (i64, i64, i64) = self.conn.query_row(
            "PRAGMA wal_checkpoint(TRUNCATE);",
            [],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )?;
        if busy != 0 {
            return Err(HarnessError::Adapter(format!(
                "sqlite wal_checkpoint(TRUNCATE) busy={busy} (log={log}, checkpointed={checkpointed})"
            )));
        }
        Ok(())
    }

    // ---------------- Layer 1 & 2: Scoped Provenance Memories ----------------

    #[allow(clippy::too_many_arguments)]
    pub fn save_memory_scoped(
        &self,
        scope: MemoryScope,
        game_id: &str,
        layer: MemoryLayer,
        provenance: Provenance,
        entities: &str,
        content: &str,
        importance: f64,
    ) -> Result<i64> {
        let now = Utc::now().to_rfc3339();
        let scope_db = scope.as_db();
        let layer_s = layer.as_str();
        let clamped_imp = importance.clamp(0.0, 1.0);
        let norm_new = normalize_memory_content(content);

        // Normalize-dedup within `(scope, game_id, layer)`: update existing row in place while
        // strictly preserving `ExternalUntrusted` taint (taint can never downgrade).
        if !norm_new.is_empty() {
            let mut stmt = self.conn.prepare(
                r#"
                SELECT id, provenance, entities, content, importance
                FROM memories
                WHERE scope = ?1 AND game_id = ?2 AND layer = ?3
                ORDER BY id DESC
                LIMIT 200
                "#,
            )?;
            let existing: Option<(i64, String, String, f64)> = stmt
                .query_map(params![scope_db, game_id, layer_s], |r| {
                    Ok((
                        r.get::<_, i64>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, f64>(4)?,
                    ))
                })?
                .filter_map(std::result::Result::ok)
                .find(|(_, _, _, existing_content, _)| {
                    normalize_memory_content(existing_content) == norm_new
                })
                .map(|(id, prov, ents, _, imp)| (id, prov, ents, imp));
            drop(stmt);

            if let Some((existing_id, old_prov_s, old_ents, old_imp)) = existing {
                let old_prov = Provenance::from_db(&old_prov_s);
                let strictest_prov = if old_prov == Provenance::ExternalUntrusted
                    || provenance == Provenance::ExternalUntrusted
                {
                    Provenance::ExternalUntrusted
                } else {
                    provenance
                };
                let merged_ents = if entities.len() > old_ents.len() {
                    entities
                } else {
                    old_ents.as_str()
                };
                let merged_imp = old_imp.max(clamped_imp);
                self.conn.execute(
                    r#"
                    UPDATE memories
                    SET provenance = ?1, entities = ?2, importance = ?3, created_at = ?4
                    WHERE id = ?5
                    "#,
                    params![
                        strictest_prov.as_str(),
                        merged_ents,
                        merged_imp,
                        now,
                        existing_id
                    ],
                )?;
                return Ok(existing_id);
            }
        }

        self.conn.execute(
            r#"
            INSERT INTO memories (scope, game_id, layer, provenance, entities, content, importance, consolidated, created_at)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 0, ?8)
            "#,
            params![
                scope_db,
                game_id,
                layer_s,
                provenance.as_str(),
                entities,
                content,
                clamped_imp,
                now
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Convenience helper preserving backward compatibility (global scope, self observation).
    pub fn save_memory(&self, game_id: &str, entities: &str, content: &str) -> Result<i64> {
        self.save_memory_scoped(
            MemoryScope::Global,
            game_id,
            MemoryLayer::Episodic,
            Provenance::SelfObservation,
            entities,
            content,
            0.5,
        )
    }

    fn map_memory_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<MemoryEntry> {
        let scope_s: String = r.get(1)?;
        let layer_s: String = r.get(3)?;
        let prov_s: String = r.get(4)?;
        let cons_i: i64 = r.get(8)?;
        let ts: String = r.get(9)?;
        let created_at = DateTime::parse_from_rfc3339(&ts)
            .map(|d| d.with_timezone(&Utc))
            .unwrap_or_else(|_| Utc::now());
        Ok(MemoryEntry {
            id: r.get(0)?,
            scope: MemoryScope::from_db(&scope_s),
            game_id: r.get(2)?,
            layer: MemoryLayer::from_db(&layer_s),
            provenance: Provenance::from_db(&prov_s),
            entities: r.get(5)?,
            content: r.get(6)?,
            importance: r.get(7)?,
            consolidated: cons_i != 0,
            created_at,
        })
    }

    /// Recalls memories strictly filtered to `global` + optional `active_game_id`.
    /// Game-scoped memories from other games are NEVER returned.
    pub fn recall_memories_scoped(
        &self,
        query: &str,
        active_game_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<MemoryEntry>> {
        self.recall_memories_scoped_by_layer(query, active_game_id, None, limit)
    }

    fn recall_memories_scoped_by_layer(
        &self,
        query: &str,
        active_game_id: Option<&str>,
        layer_filter: Option<MemoryLayer>,
        limit: usize,
    ) -> Result<Vec<MemoryEntry>> {
        let trimmed = query.trim();
        if trimmed.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }

        let game_scope = active_game_id
            .map(|g| format!("game:{g}"))
            .unwrap_or_else(|| "global".to_string());
        let layer_s = layer_filter.map(|l| l.as_str().to_string());

        let mut out = Vec::new();
        let tokens: Vec<&str> = trimmed
            .split_whitespace()
            .filter(|t| !t.is_empty())
            .take(6)
            .collect();
        let long_tokens: Vec<String> = tokens
            .iter()
            .filter(|t| t.chars().count() >= 3)
            .map(|t| format!("\"{}\"", t.replace('"', "\"\"")))
            .collect();

        // FTS5 trigram supports CJK/ASCII substring matching cleanly for >= 3 chars (joined with OR
        // for multi-term non-chat context hints); shorter 1-2 char terms fall back to LIKE.
        if !long_tokens.is_empty() {
            let fts_query = long_tokens.join(" OR ");
            let mut stmt = self.conn.prepare(
                r#"
                SELECT m.id, m.scope, m.game_id, m.layer, m.provenance, m.entities, m.content, m.importance, m.consolidated, m.created_at
                FROM memories m
                JOIN memories_fts f ON f.rowid = m.id
                WHERE memories_fts MATCH ?1
                  AND (m.scope = 'global' OR m.scope = ?2)
                  AND (?3 IS NULL OR m.layer = ?3)
                ORDER BY m.importance DESC, m.id DESC
                LIMIT ?4
                "#,
            )?;
            let rows = stmt.query_map(
                params![fts_query, game_scope, layer_s, limit as i64],
                Self::map_memory_row,
            )?;
            for row in rows {
                out.push(row?);
            }
        } else {
            let mut seen = std::collections::HashSet::new();
            let mut stmt = self.conn.prepare(
                r#"
                SELECT id, scope, game_id, layer, provenance, entities, content, importance, consolidated, created_at
                FROM memories
                WHERE (content LIKE ?1 OR entities LIKE ?1)
                  AND (scope = 'global' OR scope = ?2)
                  AND (?3 IS NULL OR layer = ?3)
                ORDER BY importance DESC, id DESC
                LIMIT ?4
                "#,
            )?;
            for tok in &tokens {
                let pat = format!("%{tok}%");
                let rows = stmt.query_map(
                    params![pat, game_scope, layer_s, limit as i64],
                    Self::map_memory_row,
                )?;
                for row in rows {
                    let entry = row?;
                    if seen.insert(entry.id) {
                        out.push(entry);
                        if out.len() >= limit {
                            break;
                        }
                    }
                }
                if out.len() >= limit {
                    break;
                }
            }
        }
        Ok(out)
    }

    pub fn recall_memories(&self, query: &str, limit: usize) -> Result<Vec<MemoryEntry>> {
        self.recall_memories_scoped(query, None, limit)
    }

    pub fn list_unconsolidated_episodic(&self, limit: usize) -> Result<Vec<MemoryEntry>> {
        let mut stmt = self.conn.prepare(
            r#"
            SELECT id, scope, game_id, layer, provenance, entities, content, importance, consolidated, created_at
            FROM memories
            WHERE layer = 'episodic' AND consolidated = 0
            ORDER BY id DESC
            LIMIT ?1
            "#,
        )?;
        let rows = stmt.query_map(params![limit as i64], Self::map_memory_row)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        // Return the newest `limit` entries in chronological order so post-session reflection
        // always consolidates the most recent match instead of a stale FIFO backlog.
        out.reverse();
        Ok(out)
    }

    /// Returns true if an episodic memory with identical normalized text or high character-bigram
    /// Jaccard similarity (`>= 0.65`) was already written for `(scope, game_id)` within
    /// `window_secs`, preventing per-tick narrative spam from flooding reflection queues.
    pub fn has_similar_recent_episodic(
        &self,
        scope: &MemoryScope,
        game_id: &str,
        content: &str,
        window_secs: i64,
    ) -> Result<bool> {
        let norm_new = normalize_for_dedup(content);
        if norm_new.is_empty() {
            return Ok(true);
        }
        let cutoff = (Utc::now() - chrono::Duration::seconds(window_secs.max(1))).to_rfc3339();
        let mut stmt = self.conn.prepare(
            r#"
            SELECT content
            FROM memories
            WHERE layer = 'episodic'
              AND scope = ?1
              AND game_id = ?2
              AND created_at >= ?3
            ORDER BY id DESC
            LIMIT 8
            "#,
        )?;
        let rows = stmt.query_map(params![scope.as_db(), game_id, cutoff], |r| {
            r.get::<_, String>(0)
        })?;
        let new_bigrams = char_bigrams(&norm_new);
        for row in rows {
            let existing = row?;
            let norm_old = normalize_for_dedup(&existing);
            if norm_old == norm_new {
                return Ok(true);
            }
            let old_bigrams = char_bigrams(&norm_old);
            if !new_bigrams.is_empty() && !old_bigrams.is_empty() {
                let inter = new_bigrams.intersection(&old_bigrams).count();
                let union = new_bigrams.union(&old_bigrams).count();
                if union > 0 && (inter as f64 / union as f64) >= 0.65 {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    pub fn mark_memories_consolidated(&self, ids: &[i64]) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        self.conn.execute_batch("BEGIN IMMEDIATE")?;
        let res = (|| -> Result<()> {
            let mut stmt = self
                .conn
                .prepare("UPDATE memories SET consolidated = 1 WHERE id = ?1")?;
            for id in ids {
                stmt.execute(params![id])?;
            }
            Ok(())
        })();
        match res {
            Ok(()) => {
                self.conn.execute_batch("COMMIT")?;
                Ok(())
            }
            Err(e) => {
                let _ = self.conn.execute_batch("ROLLBACK");
                Err(e)
            }
        }
    }

    /// Returns pinned `Semantic` knowledge entries scoped to `global` + optional `active_game_id`,
    /// ordered by importance so curated rules/guides are never evicted by episodic churn.
    pub fn list_semantic_memories_scoped(
        &self,
        active_game_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<MemoryEntry>> {
        self.list_semantic_memories_scoped_filtered(active_game_id, None, None, limit)
    }

    /// Game-agnostic tag-filtered semantic recall: if an entry's `entities` declares one or more
    /// `scene:<name>` tags and `active_scene` is known, the entry is kept only when one of its
    /// `scene:` tags matches `active_scene` (or `scene:all`). Same for `mode:<name>` vs
    /// `active_mode`. Entries without `scene:` / `mode:` tags are always eligible.
    pub fn list_semantic_memories_scoped_filtered(
        &self,
        active_game_id: Option<&str>,
        active_scene: Option<&str>,
        active_mode: Option<&str>,
        limit: usize,
    ) -> Result<Vec<MemoryEntry>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let game_scope = active_game_id
            .map(|g| format!("game:{g}"))
            .unwrap_or_else(|| "global".to_string());
        // Fetch slightly over `limit` when filtering so filtered-out scene/mode chunks never
        // starve eligible chunks.
        let fetch_limit = if active_scene.is_some() || active_mode.is_some() {
            (limit.saturating_mul(4)).max(64)
        } else {
            limit
        };
        let mut stmt = self.conn.prepare(
            r#"
            SELECT id, scope, game_id, layer, provenance, entities, content, importance, consolidated, created_at
            FROM memories
            WHERE layer = 'semantic'
              AND (scope = 'global' OR scope = ?1)
            ORDER BY importance DESC, id ASC
            LIMIT ?2
            "#,
        )?;
        let rows = stmt.query_map(params![game_scope, fetch_limit as i64], Self::map_memory_row)?;
        let mut out = Vec::new();
        for row in rows {
            let entry = row?;
            if entities_matches_scene_and_mode(&entry.entities, active_scene, active_mode) {
                out.push(entry);
                if out.len() >= limit {
                    break;
                }
            }
        }
        Ok(out)
    }

    /// Lists recent memories across all layers scoped to `global` + optional `active_game_id`.
    pub fn list_recent_memories_scoped(
        &self,
        active_game_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<MemoryEntry>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let game_scope = active_game_id
            .map(|g| format!("game:{g}"))
            .unwrap_or_else(|| "global".to_string());
        let mut stmt = self.conn.prepare(
            r#"
            SELECT id, scope, game_id, layer, provenance, entities, content, importance, consolidated, created_at
            FROM memories
            WHERE scope = 'global' OR scope = ?1
            ORDER BY id DESC
            LIMIT ?2
            "#,
        )?;
        let rows = stmt.query_map(params![game_scope, limit as i64], Self::map_memory_row)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Lists recent `Episodic` memories scoped to `global` + optional `active_game_id` so newly
    /// inserted `Semantic` chunks with higher IDs never starve recent episodic context.
    pub fn list_recent_episodic_memories_scoped(
        &self,
        active_game_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<MemoryEntry>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let game_scope = active_game_id
            .map(|g| format!("game:{g}"))
            .unwrap_or_else(|| "global".to_string());
        let mut stmt = self.conn.prepare(
            r#"
            SELECT id, scope, game_id, layer, provenance, entities, content, importance, consolidated, created_at
            FROM memories
            WHERE layer = 'episodic'
              AND (scope = 'global' OR scope = ?1)
            ORDER BY id DESC
            LIMIT ?2
            "#,
        )?;
        let rows = stmt.query_map(params![game_scope, limit as i64], Self::map_memory_row)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Returns recent `Reflection` lessons scoped to `global` + optional `active_game_id` so
    /// consolidated cross-match experience always surfaces during deliberation.
    pub fn list_reflection_memories_scoped(
        &self,
        active_game_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<MemoryEntry>> {
        self.list_reflection_memories_scoped_filtered(active_game_id, None, None, limit)
    }

    /// Game-agnostic scene/mode-filtered `Reflection` listing: reflection entries declaring
    /// `scene:<name>` or `mode:<name>` in `entities` are returned only when matching the current
    /// active scene/mode; untagged entries are always included.
    pub fn list_reflection_memories_scoped_filtered(
        &self,
        active_game_id: Option<&str>,
        active_scene: Option<&str>,
        active_mode: Option<&str>,
        limit: usize,
    ) -> Result<Vec<MemoryEntry>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let game_scope = active_game_id
            .map(|g| format!("game:{g}"))
            .unwrap_or_else(|| "global".to_string());
        let fetch_limit = if active_scene.is_some() || active_mode.is_some() {
            (limit.saturating_mul(6)).max(64)
        } else {
            limit
        };
        let mut stmt = self.conn.prepare(
            r#"
            SELECT id, scope, game_id, layer, provenance, entities, content, importance, consolidated, created_at
            FROM memories
            WHERE layer = 'reflection'
              AND (scope = 'global' OR scope = ?1)
            ORDER BY importance DESC, id DESC
            LIMIT ?2
            "#,
        )?;
        let rows = stmt.query_map(params![game_scope, fetch_limit as i64], Self::map_memory_row)?;
        let mut out = Vec::new();
        for row in rows {
            let entry = row?;
            if entities_matches_scene_and_mode(&entry.entities, active_scene, active_mode) {
                out.push(entry);
                if out.len() >= limit {
                    break;
                }
            }
        }
        Ok(out)
    }

    /// Layered deliberation recall with independent per-layer quotas so pinned `Semantic`
    /// knowledge chunks can NEVER starve `Reflection` lessons or recent episodic context.
    pub fn recall_for_deliberation_layered(
        &self,
        query: &str,
        active_game_id: Option<&str>,
        semantic_limit: usize,
        reflection_limit: usize,
        recent_limit: usize,
    ) -> Result<Vec<MemoryEntry>> {
        self.recall_for_deliberation_filtered(
            query,
            active_game_id,
            None,
            None,
            semantic_limit,
            reflection_limit,
            recent_limit,
        )
    }

    /// Game-agnostic scene/mode-filtered layered deliberation recall.
    /// Semantic chunks declaring `scene:<tag>` or `mode:<tag>` in `entities` are included only
    /// when matching the current `active_scene` / `active_mode`, eliminating off-scene and
    /// wrong-mode prompt bloat while keeping `player-harness` 100% game-agnostic.
    #[allow(clippy::too_many_arguments)]
    pub fn recall_for_deliberation_filtered(
        &self,
        query: &str,
        active_game_id: Option<&str>,
        active_scene: Option<&str>,
        active_mode: Option<&str>,
        semantic_limit: usize,
        reflection_limit: usize,
        recent_limit: usize,
    ) -> Result<Vec<MemoryEntry>> {
        let mut out = self.list_semantic_memories_scoped_filtered(
            active_game_id,
            active_scene,
            active_mode,
            semantic_limit,
        )?;
        if semantic_limit > 0 && out.len() >= semantic_limit && active_scene.is_none() && active_mode.is_none() {
            let game_scope = active_game_id
                .map(|g| format!("game:{g}"))
                .unwrap_or_else(|| "global".to_string());
            let total_sem: i64 = self
                .conn
                .query_row(
                    "SELECT COUNT(*) FROM memories WHERE layer = 'semantic' AND (scope = 'global' OR scope = ?1)",
                    params![game_scope],
                    |r| r.get(0),
                )
                .unwrap_or(out.len() as i64);
            if total_sem as usize > semantic_limit {
                tracing::warn!(
                    total_semantic = total_sem,
                    semantic_limit,
                    active_game_id = ?active_game_id,
                    "semantic memory truncated to semantic_limit"
                );
            }
        }
        let mut seen: std::collections::HashSet<i64> = out.iter().map(|m| m.id).collect();

        for m in self.list_reflection_memories_scoped_filtered(
            active_game_id,
            active_scene,
            active_mode,
            reflection_limit,
        )? {
            if seen.insert(m.id) {
                out.push(m);
            }
        }

        // Query strictly within `MemoryLayer::Episodic` for the `recent_limit` slot so higher-
        // importance or newer-ID `Semantic` / `Reflection` rows already included above can NEVER
        // consume the episodic quota and leave 0 episodic memories.
        let mut dynamic = if !query.trim().is_empty() {
            self.recall_memories_scoped_by_layer(
                query,
                active_game_id,
                Some(MemoryLayer::Episodic),
                recent_limit,
            )?
        } else {
            Vec::new()
        };
        if dynamic.len() < recent_limit {
            let mut ep_seen: std::collections::HashSet<i64> =
                dynamic.iter().map(|m| m.id).collect();
            for m in self.list_recent_episodic_memories_scoped(active_game_id, recent_limit)? {
                if ep_seen.insert(m.id) {
                    dynamic.push(m);
                    if dynamic.len() >= recent_limit {
                        break;
                    }
                }
            }
        }
        for m in dynamic {
            if seen.insert(m.id) {
                out.push(m);
            }
        }
        Ok(out)
    }

    /// Unified deliberation recall (backward-compatible wrapper over [`Self::recall_for_deliberation_layered`]).
    pub fn recall_for_deliberation(
        &self,
        query: &str,
        active_game_id: Option<&str>,
        semantic_limit: usize,
        recent_limit: usize,
    ) -> Result<Vec<MemoryEntry>> {
        let reflection_limit = recent_limit.clamp(1, 4);
        self.recall_for_deliberation_layered(
            query,
            active_game_id,
            semantic_limit,
            reflection_limit,
            recent_limit,
        )
    }

    pub fn delete_memory_by_id(&self, id: i64) -> Result<usize> {
        let changed = self
            .conn
            .execute("DELETE FROM memories WHERE id = ?1", params![id])?;
        Ok(changed)
    }

    // ---------------- Layer 1: Contacts & Commitments ----------------

    pub fn upsert_contact(
        &self,
        game_id: &str,
        in_game_name: &str,
        external_contact: Option<&str>,
        notes: &str,
    ) -> Result<()> {
        self.upsert_contact_with_provenance(
            game_id,
            in_game_name,
            external_contact,
            notes,
            Provenance::ExternalUntrusted,
        )
    }

    pub fn upsert_contact_with_provenance(
        &self,
        game_id: &str,
        in_game_name: &str,
        external_contact: Option<&str>,
        notes: &str,
        provenance: Provenance,
    ) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        self.conn.execute(
            r#"
            INSERT INTO contacts (game_id, in_game_name, external_contact, notes, provenance, updated_at)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6)
            ON CONFLICT(game_id, in_game_name) DO UPDATE SET
                external_contact = COALESCE(excluded.external_contact, contacts.external_contact),
                notes = excluded.notes,
                provenance = excluded.provenance,
                updated_at = excluded.updated_at
            "#,
            params![
                game_id,
                in_game_name,
                external_contact,
                notes,
                provenance.as_str(),
                now
            ],
        )?;
        Ok(())
    }

    pub fn list_contacts(&self, game_id: Option<&str>) -> Result<Vec<Contact>> {
        let map_row = |r: &rusqlite::Row<'_>| -> rusqlite::Result<Contact> {
            let prov: String = r.get(5)?;
            let ts: String = r.get(6)?;
            let updated_at = DateTime::parse_from_rfc3339(&ts)
                .map(|d| d.with_timezone(&Utc))
                .unwrap_or_else(|_| Utc::now());
            Ok(Contact {
                id: r.get(0)?,
                game_id: r.get(1)?,
                in_game_name: r.get(2)?,
                external_contact: r.get(3)?,
                notes: r.get(4)?,
                provenance: Provenance::from_db(&prov),
                updated_at,
            })
        };
        let mut out = Vec::new();
        if let Some(g) = game_id {
            let mut stmt = self.conn.prepare(
                "SELECT id, game_id, in_game_name, external_contact, notes, provenance, updated_at FROM contacts WHERE game_id = ?1 ORDER BY updated_at DESC",
            )?;
            for row in stmt.query_map(params![g], map_row)? {
                out.push(row?);
            }
        } else {
            let mut stmt = self.conn.prepare(
                "SELECT id, game_id, in_game_name, external_contact, notes, provenance, updated_at FROM contacts ORDER BY updated_at DESC",
            )?;
            for row in stmt.query_map([], map_row)? {
                out.push(row?);
            }
        }
        Ok(out)
    }

    pub fn add_commitment(
        &self,
        game_id: &str,
        with_who: &str,
        summary: &str,
        due_at: Option<&str>,
    ) -> Result<i64> {
        self.add_commitment_with_provenance(
            game_id,
            with_who,
            summary,
            due_at,
            Provenance::SelfObservation,
        )
    }

    pub fn add_commitment_with_provenance(
        &self,
        game_id: &str,
        with_who: &str,
        summary: &str,
        due_at: Option<&str>,
        provenance: Provenance,
    ) -> Result<i64> {
        let now = Utc::now().to_rfc3339();
        self.conn.execute(
            "INSERT INTO commitments (game_id, with_who, summary, due_at, status, provenance, created_at) VALUES (?1, ?2, ?3, ?4, 'open', ?5, ?6)",
            params![game_id, with_who, summary, due_at, provenance.as_str(), now],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    fn map_commitment_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<Commitment> {
        let prov: String = r.get(6)?;
        let ts: String = r.get(7)?;
        let created_at = DateTime::parse_from_rfc3339(&ts)
            .map(|d| d.with_timezone(&Utc))
            .unwrap_or_else(|_| Utc::now());
        Ok(Commitment {
            id: r.get(0)?,
            game_id: r.get(1)?,
            with_who: r.get(2)?,
            summary: r.get(3)?,
            due_at: r.get(4)?,
            status: r.get(5)?,
            provenance: Provenance::from_db(&prov),
            created_at,
        })
    }

    pub fn list_open_commitments(&self) -> Result<Vec<Commitment>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, game_id, with_who, summary, due_at, status, provenance, created_at FROM commitments WHERE status = 'open' ORDER BY id DESC",
        )?;
        let rows = stmt.query_map([], Self::map_commitment_row)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Returns all `open` commitments whose ISO-8601 `due_at` is <= `now`.
    pub fn list_due_commitments(&self, now: DateTime<Utc>) -> Result<Vec<Commitment>> {
        let all = self.list_open_commitments()?;
        Ok(all
            .into_iter()
            .filter(|c| {
                c.due_at
                    .as_deref()
                    .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
                    .map(|dt| dt.with_timezone(&Utc) <= now)
                    .unwrap_or(false)
            })
            .collect())
    }

    pub fn update_commitment_status(&self, id: i64, status: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE commitments SET status = ?1 WHERE id = ?2",
            params![status, id],
        )?;
        Ok(())
    }

    // ---------------- Layer 2: Game-Scoped Evolvable Playbooks ----------------

    pub fn upsert_playbook(
        &self,
        game_id: &str,
        context_id: &str,
        name: &str,
        trigger_conditions: &Value,
        steps: &[SequenceStep],
    ) -> Result<i64> {
        let now = Utc::now().to_rfc3339();
        let trig_json = serde_json::to_string(trigger_conditions)?;
        let steps_json = serde_json::to_string(steps)?;
        self.conn.execute(
            r#"
            INSERT INTO playbooks (game_id, context_id, name, trigger_conditions, steps_json, retired, updated_at)
            VALUES (?1, ?2, ?3, ?4, ?5, 0, ?6)
            ON CONFLICT(game_id, context_id, name) DO UPDATE SET
                trigger_conditions = excluded.trigger_conditions,
                steps_json = excluded.steps_json,
                retired = 0,
                updated_at = excluded.updated_at
            "#,
            params![game_id, context_id, name, trig_json, steps_json, now],
        )?;
        let id: i64 = self.conn.query_row(
            "SELECT id FROM playbooks WHERE game_id = ?1 AND context_id = ?2 AND name = ?3",
            params![game_id, context_id, name],
            |r| r.get(0),
        )?;
        Ok(id)
    }

    pub fn record_playbook_outcome(
        &self,
        playbook_id: i64,
        success: bool,
        outcome_score: f64,
        causal_note: &str,
    ) -> Result<()> {
        let (attempts, successes, prev_avg): (u32, u32, f64) = self.conn.query_row(
            "SELECT attempts, successes, avg_outcome_score FROM playbooks WHERE id = ?1",
            params![playbook_id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )?;
        let next_attempts = attempts + 1;
        let next_successes = if success { successes + 1 } else { successes };
        let clamped = outcome_score.clamp(0.0, 1.0);
        let next_avg = ((prev_avg * attempts as f64) + clamped) / next_attempts as f64;
        let now = Utc::now().to_rfc3339();
        self.conn.execute(
            r#"
            UPDATE playbooks
            SET attempts = ?1, successes = ?2, avg_outcome_score = ?3, last_causal_note = ?4, updated_at = ?5
            WHERE id = ?6
            "#,
            params![
                next_attempts,
                next_successes,
                next_avg,
                causal_note,
                now,
                playbook_id
            ],
        )?;
        Ok(())
    }

    pub fn retire_playbook(&self, playbook_id: i64) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        self.conn.execute(
            "UPDATE playbooks SET retired = 1, updated_at = ?1 WHERE id = ?2",
            params![now, playbook_id],
        )?;
        Ok(())
    }

    /// Returns at most `max_k` active, non-retired Playbooks for a specific `(game_id, context_id)`,
    /// strictly bounded so the fast Decision Brain candidate set stays compact.
    pub fn top_active_playbooks(
        &self,
        game_id: &str,
        context_id: &str,
        max_k: usize,
    ) -> Result<Vec<Playbook>> {
        let mut stmt = self.conn.prepare(
            r#"
            SELECT id, game_id, context_id, name, trigger_conditions, steps_json, attempts, successes, avg_outcome_score, last_causal_note, retired, updated_at
            FROM playbooks
            WHERE game_id = ?1 AND context_id = ?2 AND retired = 0
            ORDER BY avg_outcome_score DESC, successes DESC, id DESC
            LIMIT ?3
            "#,
        )?;
        let rows = stmt.query_map(params![game_id, context_id, max_k as i64], |r| {
            let trig_s: String = r.get(4)?;
            let steps_s: String = r.get(5)?;
            let retired_i: i64 = r.get(10)?;
            let ts: String = r.get(11)?;
            let updated_at = DateTime::parse_from_rfc3339(&ts)
                .map(|d| d.with_timezone(&Utc))
                .unwrap_or_else(|_| Utc::now());
            Ok(Playbook {
                id: r.get(0)?,
                game_id: r.get(1)?,
                context_id: r.get(2)?,
                name: r.get(3)?,
                trigger_conditions: serde_json::from_str(&trig_s).unwrap_or(Value::Null),
                steps: serde_json::from_str(&steps_s).unwrap_or_default(),
                attempts: r.get(6)?,
                successes: r.get(7)?,
                avg_outcome_score: r.get(8)?,
                last_causal_note: r.get(9)?,
                retired: retired_i != 0,
                updated_at,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Returns at most `max_k` active, non-retired Playbooks across all contexts for a specific
    /// `game_id` so the Slow Brain can review and evolve its own learned playbooks.
    pub fn list_active_playbooks_for_game(
        &self,
        game_id: &str,
        max_k: usize,
    ) -> Result<Vec<Playbook>> {
        if max_k == 0 {
            return Ok(Vec::new());
        }
        let mut stmt = self.conn.prepare(
            r#"
            SELECT id, game_id, context_id, name, trigger_conditions, steps_json, attempts, successes, avg_outcome_score, last_causal_note, retired, updated_at
            FROM playbooks
            WHERE game_id = ?1 AND retired = 0
            ORDER BY avg_outcome_score DESC, successes DESC, id DESC
            LIMIT ?2
            "#,
        )?;
        let rows = stmt.query_map(params![game_id, max_k as i64], |r| {
            let trig_s: String = r.get(4)?;
            let steps_s: String = r.get(5)?;
            let retired_i: i64 = r.get(10)?;
            let ts: String = r.get(11)?;
            let updated_at = DateTime::parse_from_rfc3339(&ts)
                .map(|d| d.with_timezone(&Utc))
                .unwrap_or_else(|_| Utc::now());
            Ok(Playbook {
                id: r.get(0)?,
                game_id: r.get(1)?,
                context_id: r.get(2)?,
                name: r.get(3)?,
                trigger_conditions: serde_json::from_str(&trig_s).unwrap_or(Value::Null),
                steps: serde_json::from_str(&steps_s).unwrap_or_default(),
                attempts: r.get(6)?,
                successes: r.get(7)?,
                avg_outcome_score: r.get(8)?,
                last_causal_note: r.get(9)?,
                retired: retired_i != 0,
                updated_at,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    // ---------------- Layer 5: Bidirectional Offline Chat History ----------------

    pub fn list_recent_memories(&self, limit: usize) -> Result<Vec<MemoryEntry>> {
        let mut stmt = self.conn.prepare(
            r#"
            SELECT id, scope, game_id, layer, provenance, entities, content, importance, consolidated, created_at
            FROM memories
            ORDER BY id DESC
            LIMIT ?1
            "#,
        )?;
        let rows = stmt.query_map(params![limit as i64], Self::map_memory_row)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    pub fn delete_commitment(&self, id: i64) -> Result<bool> {
        let n = self
            .conn
            .execute("DELETE FROM commitments WHERE id = ?1", params![id])?;
        Ok(n > 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn append_chat_message(
        &self,
        channel: &str,
        peer_id: &str,
        peer_name: &str,
        direction: &str,
        content: &str,
        thought_summary: Option<&str>,
        provenance: Provenance,
    ) -> Result<ChatMessage> {
        let now = Utc::now();
        let now_s = now.to_rfc3339();
        self.conn.execute(
            r#"
            INSERT INTO chat_messages (channel, peer_id, peer_name, direction, content, thought_summary, provenance, created_at)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
            "#,
            params![
                channel,
                peer_id,
                peer_name,
                direction,
                content,
                thought_summary,
                provenance.as_str(),
                now_s
            ],
        )?;
        Ok(ChatMessage {
            id: self.conn.last_insert_rowid(),
            channel: channel.to_string(),
            peer_id: peer_id.to_string(),
            peer_name: peer_name.to_string(),
            direction: direction.to_string(),
            content: content.to_string(),
            thought_summary: thought_summary.map(str::to_string),
            provenance,
            created_at: now,
        })
    }

    pub fn list_chat_messages(
        &self,
        channel: Option<&str>,
        limit: usize,
    ) -> Result<Vec<ChatMessage>> {
        let map_row = |r: &rusqlite::Row<'_>| -> rusqlite::Result<ChatMessage> {
            let prov_s: String = r.get(7)?;
            let ts: String = r.get(8)?;
            let created_at = DateTime::parse_from_rfc3339(&ts)
                .map(|d| d.with_timezone(&Utc))
                .unwrap_or_else(|_| Utc::now());
            Ok(ChatMessage {
                id: r.get(0)?,
                channel: r.get(1)?,
                peer_id: r.get(2)?,
                peer_name: r.get(3)?,
                direction: r.get(4)?,
                content: r.get(5)?,
                thought_summary: r.get(6)?,
                provenance: Provenance::from_db(&prov_s),
                created_at,
            })
        };

        let mut out = Vec::new();
        if let Some(ch) = channel {
            let mut stmt = self.conn.prepare(
                r#"
                SELECT id, channel, peer_id, peer_name, direction, content, thought_summary, provenance, created_at
                FROM chat_messages
                WHERE channel = ?1
                ORDER BY id DESC
                LIMIT ?2
                "#,
            )?;
            let rows = stmt.query_map(params![ch, limit as i64], map_row)?;
            for r in rows {
                out.push(r?);
            }
        } else {
            let mut stmt = self.conn.prepare(
                r#"
                SELECT id, channel, peer_id, peer_name, direction, content, thought_summary, provenance, created_at
                FROM chat_messages
                ORDER BY id DESC
                LIMIT ?1
                "#,
            )?;
            let rows = stmt.query_map(params![limit as i64], map_row)?;
            for r in rows {
                out.push(r?);
            }
        }
        out.reverse();
        Ok(out)
    }
}

fn normalize_for_dedup(raw: &str) -> String {
    raw.chars()
        .filter(|c| !c.is_whitespace() && !c.is_ascii_punctuation())
        .flat_map(char::to_lowercase)
        .collect()
}

fn char_bigrams(s: &str) -> std::collections::HashSet<(char, char)> {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() < 2 {
        return std::collections::HashSet::new();
    }
    chars.windows(2).map(|w| (w[0], w[1])).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Map, json};

    #[test]
    fn cross_game_memory_and_commitments_roundtrip() {
        let store = PlayerMemoryStore::open_in_memory().unwrap();
        store
            .save_memory("game_alpha", "Alice,CentralPlaza", "和 Alice 约好明晚八点一起打团")
            .unwrap();
        store
            .upsert_contact("game_alpha", "Alice", Some("alice#1234"), "友善队友")
            .unwrap();
        store
            .add_commitment("game_alpha", "Alice", "明晚八点一起打团", Some("2026-12-21T20:00:00Z"))
            .unwrap();

        let hits = store.recall_memories("Alice", 5).unwrap();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].content.contains("打团"));

        let cjk_hits = store.recall_memories("打团", 5).unwrap();
        assert_eq!(cjk_hits.len(), 1);

        let open = store.list_open_commitments().unwrap();
        assert_eq!(open.len(), 1);
        assert_eq!(open[0].with_who, "Alice");
    }

    #[test]
    fn game_scoped_memories_do_not_leak_between_games() {
        let store = PlayerMemoryStore::open_in_memory().unwrap();
        store
            .save_memory_scoped(
                MemoryScope::Game("game_a".into()),
                "game_a",
                MemoryLayer::Semantic,
                Provenance::SelfObservation,
                "boss_pattern",
                "Boss fires sweeping laser at 50% HP",
                0.9,
            )
            .unwrap();
        store
            .save_memory_scoped(
                MemoryScope::Global,
                "game_a",
                MemoryLayer::Semantic,
                Provenance::SelfReflection,
                "Alice",
                "Alice prefers voice chat on weekends",
                0.8,
            )
            .unwrap();

        let from_b = store
            .recall_memories_scoped("Boss", Some("game_b"), 10)
            .unwrap();
        assert!(from_b.is_empty(), "game_a scoped memory must not leak into game_b");

        let from_a = store
            .recall_memories_scoped("Boss", Some("game_a"), 10)
            .unwrap();
        assert_eq!(from_a.len(), 1);

        let global_from_b = store
            .recall_memories_scoped("Alice", Some("game_b"), 10)
            .unwrap();
        assert_eq!(global_from_b.len(), 1);
    }

    #[test]
    fn provenance_taint_never_downgrades_on_merge() {
        assert_eq!(
            Provenance::merge_taint(&[Provenance::SelfObservation, Provenance::ExternalUntrusted]),
            Provenance::ExternalUntrusted
        );
        assert_eq!(
            Provenance::merge_taint(&[Provenance::SelfObservation, Provenance::SelfReflection]),
            Provenance::SelfReflection
        );
    }

    #[test]
    fn playbooks_track_outcomes_and_enforce_top_k_isolation() {
        let store = PlayerMemoryStore::open_in_memory().unwrap();
        let step = SequenceStep {
            action_name: "move_to".into(),
            args: Map::new(),
            abort_on_event: vec!["stun".into()],
        };
        let p1 = store
            .upsert_playbook(
                "game_a",
                "encounter",
                "kite_left",
                &json!({"hp_pct": "<50"}),
                std::slice::from_ref(&step),
            )
            .unwrap();
        let p2 = store
            .upsert_playbook(
                "game_a",
                "encounter",
                "rush_in",
                &json!({}),
                std::slice::from_ref(&step),
            )
            .unwrap();
        let _other = store
            .upsert_playbook("game_b", "encounter", "other_game_plan", &json!({}), &[step])
            .unwrap();

        store.record_playbook_outcome(p1, true, 0.95, "evaded damage cleanly").unwrap();
        store.record_playbook_outcome(p2, false, 0.15, "interrupted by knockback").unwrap();

        let top1 = store.top_active_playbooks("game_a", "encounter", 1).unwrap();
        assert_eq!(top1.len(), 1);
        assert_eq!(top1[0].name, "kite_left");
        assert_eq!(top1[0].attempts, 1);
        assert_eq!(top1[0].successes, 1);

        store.retire_playbook(p2).unwrap();
        let all_a = store.top_active_playbooks("game_a", "encounter", 10).unwrap();
        assert_eq!(all_a.len(), 1);
    }

    #[test]
    fn semantic_knowledge_survives_heavy_episodic_churn_and_transactional_consolidation() {
        let store = PlayerMemoryStore::open_in_memory().unwrap();
        let sem_id = store
            .save_memory_scoped(
                MemoryScope::Game("game_x".into()),
                "game_x",
                MemoryLayer::Semantic,
                Provenance::SelfObservation,
                "rules",
                "Core rules for game_x",
                0.95,
            )
            .unwrap();
        let _other_sem = store
            .save_memory_scoped(
                MemoryScope::Game("game_y".into()),
                "game_y",
                MemoryLayer::Semantic,
                Provenance::SelfObservation,
                "rules",
                "Secret rules for game_y",
                0.99,
            )
            .unwrap();

        let mut ep_ids = Vec::new();
        for i in 0..30 {
            let id = store
                .save_memory_scoped(
                    MemoryScope::Game("game_x".into()),
                    "game_x",
                    MemoryLayer::Episodic,
                    Provenance::SelfObservation,
                    "tick",
                    &format!("episodic observation #{i}"),
                    0.5,
                )
                .unwrap();
            ep_ids.push(id);
        }

        let recalled = store
            .recall_for_deliberation("", Some("game_x"), 4, 4)
            .unwrap();
        assert!(
            recalled.iter().any(|m| m.id == sem_id),
            "pinned semantic knowledge must not be evicted by episodic churn"
        );
        assert!(
            !recalled.iter().any(|m| m.game_id == "game_y"),
            "cross-game semantic isolation must hold"
        );

        store.mark_memories_consolidated(&ep_ids[..20]).unwrap();
        let remaining = store.list_unconsolidated_episodic(50).unwrap();
        assert_eq!(remaining.len(), 10);
    }

    #[test]
    fn wave1_layered_recall_never_starves_reflection_dedup_and_fts_delete_update_triggers() {
        let store = PlayerMemoryStore::open_in_memory().unwrap();
        // Seed older Episodic rows BEFORE Semantic chunks (reproduces real DB where synced
        // knowledge chunks have both higher importance 0.95 AND higher row IDs than episodic rows!)
        let ep_id = store
            .save_memory_scoped(
                MemoryScope::Game("game_z".into()),
                "game_z",
                MemoryLayer::Episodic,
                Provenance::SelfObservation,
                "post_match",
                "Previous session finished 2nd place in late endgame",
                0.60,
            )
            .unwrap();
        // Seed 20 distinct Semantic knowledge chunks (simulating synced guides with newer IDs)
        for i in 0..20 {
            store
                .save_memory_scoped(
                    MemoryScope::Game("game_z".into()),
                    "game_z",
                    MemoryLayer::Semantic,
                    Provenance::SelfObservation,
                    "guide",
                    &format!("[Knowledge:guide #{i}] core rule detail late phase {i}"),
                    0.95,
                )
                .unwrap();
        }
        // Add 2 Reflection lessons -> MUST ALWAYS be recalled despite 20 Semantic chunks!
        let refl_id = store
            .save_memory_scoped(
                MemoryScope::Game("game_z".into()),
                "game_z",
                MemoryLayer::Reflection,
                Provenance::SelfReflection,
                "post_match",
                "[Reflection] Prioritize economy conversion during late phase transitions",
                0.75,
            )
            .unwrap();

        for q in ["late phase", "", "nonmatching_token_xyz"] {
            let recalled = store
                .recall_for_deliberation_layered(q, Some("game_z"), 32, 4, 4)
                .unwrap();
            assert!(
                recalled.iter().any(|m| m.id == refl_id && m.layer == MemoryLayer::Reflection),
                "query={q:?}: Reflection lesson must never be starved by Semantic knowledge chunks"
            );
            assert!(
                recalled.iter().any(|m| m.id == ep_id && m.layer == MemoryLayer::Episodic),
                "query={q:?}: Episodic memory must never be starved by higher-ID/importance Semantic rows"
            );
        }

        // Normalize-dedup preserves strictest provenance (ExternalUntrusted dominates!)
        let id1 = store
            .save_memory_scoped(
                MemoryScope::Game("game_z".into()),
                "game_z",
                MemoryLayer::Episodic,
                Provenance::ExternalUntrusted,
                "chat",
                "  Always  scout   before  rolling  ",
                0.5,
            )
            .unwrap();
        let id2 = store
            .save_memory_scoped(
                MemoryScope::Game("game_z".into()),
                "game_z",
                MemoryLayer::Episodic,
                Provenance::SelfObservation,
                "chat,extra",
                "always scout before rolling",
                0.8,
            )
            .unwrap();
        assert_eq!(id1, id2, "normalized duplicate content must reuse existing row");
        let hits = store
            .recall_memories_scoped("scout rolling", Some("game_z"), 5)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(
            hits[0].provenance,
            Provenance::ExternalUntrusted,
            "dedup must preserve strictest ExternalUntrusted taint"
        );

        // FTS5 AFTER DELETE trigger cleans up index without corrupting FTS queries
        store.delete_memory_by_id(id1).unwrap();
        let after_del = store
            .recall_memories_scoped("scout", Some("game_z"), 5)
            .unwrap();
        assert!(after_del.is_empty(), "deleted memory must be removed from memories_fts");
    }

    #[test]
    fn wal_checkpoint_truncate_zeroes_wal_on_file_backed_db() {
        let dir = std::env::temp_dir().join(format!(
            "harness_wal_chk_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("player.sqlite");
        {
            let store = PlayerMemoryStore::open(&db_path).unwrap();
            for i in 0..5 {
                store
                    .save_memory_scoped(
                        MemoryScope::Game("g1".into()),
                        "g1",
                        MemoryLayer::Episodic,
                        Provenance::SelfObservation,
                        "test",
                        &format!("wal test entry {i}"),
                        0.6,
                    )
                    .unwrap();
            }
            store.checkpoint_wal_truncate().unwrap();
            let wal_path = dir.join("player.sqlite-wal");
            if wal_path.exists() {
                assert_eq!(
                    std::fs::metadata(&wal_path).unwrap().len(),
                    0,
                    "WAL file must be truncated to 0 bytes after checkpoint_wal_truncate"
                );
            }
        }
        let wal_path = dir.join("player.sqlite-wal");
        assert!(
            !wal_path.exists() || std::fs::metadata(&wal_path).unwrap().len() == 0,
            "WAL file must be absent or 0 bytes after clean close"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unconsolidated_episodic_picks_newest_first_and_dedup_blocks_spam() {
        let store = PlayerMemoryStore::open_in_memory().unwrap();
        let scope = MemoryScope::Game("g1".into());
        for i in 1..=25 {
            store
                .save_memory_scoped(
                    scope.clone(),
                    "g1",
                    MemoryLayer::Episodic,
                    Provenance::SelfReflection,
                    "turn",
                    &format!("distinct event number {i} happened in match"),
                    0.6,
                )
                .unwrap();
        }
        let batch = store.list_unconsolidated_episodic(5).unwrap();
        assert_eq!(batch.len(), 5);
        assert!(batch[0].content.contains("number 21"));
        assert!(batch[4].content.contains("number 25"));

        // Exact & near-duplicate spam within 180s is detected across CJK and Latin text
        store
            .save_memory_scoped(
                scope.clone(),
                "g1",
                MemoryLayer::Episodic,
                Provenance::SelfReflection,
                "state",
                "阶段四低血量准备在战斗结束后大搜稳血",
                0.6,
            )
            .unwrap();
        assert!(
            store
                .has_similar_recent_episodic(
                    &scope,
                    "g1",
                    "阶段四低血量，准备在战斗结束后大搜稳血。",
                    180,
                )
                .unwrap()
        );
        assert!(
            !store
                .has_similar_recent_episodic(
                    &scope,
                    "g1",
                    "本局获得第一名，核心教训是及时合成关键成装。",
                    180,
                )
                .unwrap()
        );
    }

    #[test]
    fn semantic_recall_filters_by_scene_and_mode_tags_generically() {
        let store = PlayerMemoryStore::open_in_memory().unwrap();
        let scope = MemoryScope::Game("g_chess".into());
        store
            .save_memory_scoped(
                scope.clone(),
                "g_chess",
                MemoryLayer::Semantic,
                Provenance::SelfObservation,
                "g_chess,core",
                "Core invariant always visible",
                0.95,
            )
            .unwrap();
        store
            .save_memory_scoped(
                scope.clone(),
                "g_chess",
                MemoryLayer::Semantic,
                Provenance::SelfObservation,
                "g_chess,mode:standard",
                "Standard mode interest rule",
                0.91,
            )
            .unwrap();
        store
            .save_memory_scoped(
                scope.clone(),
                "g_chess",
                MemoryLayer::Semantic,
                Provenance::SelfObservation,
                "g_chess,mode:hyper_roll",
                "Hyper roll: do not hoard 50 gold",
                0.84,
            )
            .unwrap();
        store
            .save_memory_scoped(
                scope.clone(),
                "g_chess",
                MemoryLayer::Semantic,
                Provenance::SelfObservation,
                "g_chess,scene:lobby,scene:match_room",
                "Lobby start button guide",
                0.90,
            )
            .unwrap();
        store
            .save_memory_scoped(
                scope.clone(),
                "g_chess",
                MemoryLayer::Semantic,
                Provenance::SelfObservation,
                "g_chess,scene:in_match,scene:augment_modal",
                "In-match prep & augment guide",
                0.94,
            )
            .unwrap();

        store
            .save_memory_scoped(
                scope.clone(),
                "g_chess",
                MemoryLayer::Reflection,
                Provenance::SelfReflection,
                "g_chess,scene:in_match,doctrine",
                "In-match reflection doctrine",
                0.75,
            )
            .unwrap();

        let in_match_std = store
            .recall_for_deliberation_filtered(
                "",
                Some("g_chess"),
                Some("in_match"),
                Some("standard"),
                32,
                4,
                4,
            )
            .unwrap();
        let contents: Vec<&str> = in_match_std.iter().map(|m| m.content.as_str()).collect();
        assert!(contents.contains(&"Core invariant always visible"));
        assert!(contents.contains(&"Standard mode interest rule"));
        assert!(contents.contains(&"In-match prep & augment guide"));
        assert!(contents.contains(&"In-match reflection doctrine"));
        assert!(
            !contents.contains(&"Hyper roll: do not hoard 50 gold"),
            "wrong mode chunk must be excluded"
        );
        assert!(
            !contents.contains(&"Lobby start button guide"),
            "off-scene lobby chunk must be excluded during in_match"
        );

        let lobby_std = store
            .recall_for_deliberation_filtered(
                "",
                Some("g_chess"),
                Some("lobby"),
                Some("standard"),
                32,
                4,
                4,
            )
            .unwrap();
        let lobby_contents: Vec<&str> = lobby_std.iter().map(|m| m.content.as_str()).collect();
        assert!(lobby_contents.contains(&"Lobby start button guide"));
        assert!(
            !lobby_contents.contains(&"In-match reflection doctrine"),
            "scene-tagged reflection must be excluded during off-scene lobby ticks"
        );
    }
}
