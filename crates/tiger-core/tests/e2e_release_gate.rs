#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use tiger_core::filter::{apply_post_filters, simplified_to_traditional};
use tiger_core::{Engine, Session, SessionPool, MAX_ACTIVE_SESSIONS};
use tiger_types::{
    AppProfile, CandidateView, DecodeConfig, KeyAction, SpanDebug, SpanKind, UserSyncSnapshot,
};

static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "{prefix}_{}_{}_{}",
            std::process::id(),
            nanos,
            seq
        ));
        fs::create_dir_all(&path).expect("failed creating temp directory");
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn repo_data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data")
}

const GATE_TIGRESS_YAML: &str = "\
name: tigress
version: \"2026.08.14\"
sort: by_weight
columns:
  - text
  - weight
  - code
  - stem
...
的\t10359470\tu\tun
一\t4346343\tf\tfi
是\t3240478\to\tot
我\t2302420\tt\ttu
我\t256\ttupg
人\t2289348\tj\tjr
人\t256\tjr
仅\t92355\tjr
大\t1442576\tm\tmd
大\t256\tmd
启\t22157\tmd
用\t607554\tty
写\t109315\twf
码\t19839\tmn
测\t42054\tko
试\t72771\tsp
库\t28520\txyc
仓\t11533\tjzj
";

const GATE_EN_TSV: &str = "\
# lower_key\tsurface\tlog_prob\tis_tech
rust\tRust\t-7.2\t1
github\tGitHub\t-7.1\t1
review\treview\t-6.9\t1
";

const GATE_ZH_LM_TSV: &str = "\
U\t我\t-3.5
U\t用\t-4.1
U\t写\t-4.3
U\t码\t-4.5
U\t测\t-4.6
U\t试\t-4.6
U\t仓\t-4.8
U\t库\t-4.7
U\t人\t-3.6
U\t仅\t-5.1
U\t大\t-3.8
U\t启\t-5.2
B\t写\t码\t-2.4
B\t测\t试\t-2.1
B\t仓\t库\t-2.2
";

fn type_sequence(engine: &Engine, session: &mut Session, keys: &str) -> tiger_types::SessionSnapshot {
    let mut snap = session.reset(false, engine);
    for ch in keys.chars() {
        let action = if ch == ' ' {
            KeyAction::Space
        } else {
            KeyAction::Char { ch }
        };
        snap = session.handle_key(engine, action);
    }
    snap
}

fn percentile_sorted(sorted: &[u64], pct: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let rank = ((pct / 100.0) * sorted.len() as f64).ceil() as usize;
    let idx = rank.saturating_sub(1).min(sorted.len() - 1);
    sorted[idx]
}

// ---------------------------------------------------------------------------
// Gate 1: Legacy DecodeConfig backward-compatible migration
// ---------------------------------------------------------------------------

#[test]
fn gate_config_backward_compat_migration() {
    // Legacy JSON predating M1/M2 fields (`freeze_min_score_gap`, `enable_post_filters`,
    // `traditional_output`, `config_version`) and optional learning/punctuation fields.
    let legacy_json = r#"{
        "redundant3_penalty": 2.1,
        "redundant4_penalty": 2.7,
        "rare4_protection_bonus": 0.9,
        "rank_penalty_beta": 0.75,
        "cs_gate_2letter": 3.5,
        "cs_gate_3letter": 1.4,
        "cs_gate_4letter": 0.8,
        "cs_bonus_5plus": 0.65,
        "char_reward": 1.7,
        "freeze_horizon_keys": 10,
        "beam_width": 64,
        "enable_1jian_stem2": true,
        "pangu_spacing": false,
        "english_typo_correct": false,
        "app_profile": "general"
    }"#;

    let migrated: DecodeConfig =
        serde_json::from_str(legacy_json).expect("legacy DecodeConfig JSON must deserialize");
    let defaults = DecodeConfig::default();

    // User-set legacy fields are preserved verbatim.
    assert!((migrated.redundant3_penalty - 2.1).abs() < 1e-9);
    assert!((migrated.redundant4_penalty - 2.7).abs() < 1e-9);
    assert!((migrated.rare4_protection_bonus - 0.9).abs() < 1e-9);
    assert_eq!(migrated.freeze_horizon_keys, 10);
    assert_eq!(migrated.beam_width, 64);
    assert!(migrated.enable_1jian_stem2);
    assert!(!migrated.pangu_spacing);
    assert!(!migrated.english_typo_correct);
    assert_eq!(migrated.app_profile, AppProfile::General);

    // Newly added M1/M2 fields populate cleanly with defaults.
    assert!((migrated.freeze_min_score_gap - defaults.freeze_min_score_gap).abs() < 1e-9);
    assert_eq!(migrated.enable_post_filters, defaults.enable_post_filters);
    assert_eq!(migrated.traditional_output, defaults.traditional_output);
    assert_eq!(migrated.config_version, defaults.config_version);
    assert_eq!(migrated.smart_punctuation, defaults.smart_punctuation);
    assert_eq!(migrated.enable_user_learning, defaults.enable_user_learning);
    assert!((migrated.user_learning_scale - defaults.user_learning_scale).abs() < 1e-9);
    assert_eq!(
        migrated.quick_symbol_auto_commit,
        defaults.quick_symbol_auto_commit
    );
}

// ---------------------------------------------------------------------------
// Gate 2: Compiled core.tigerdict mmap roundtrip vs text load
// ---------------------------------------------------------------------------

#[test]
fn gate_compiled_tigerdict_mmap_roundtrip() {
    let data_dir = repo_data_dir();
    assert!(
        data_dir.join("tigress.dict.yaml").is_file(),
        "real data/ directory must exist at {}",
        data_dir.display()
    );

    let src_dir = TempDirGuard::new("tiger_gate_text_src");
    for name in [
        "tigress.dict.yaml",
        "tigress_ci.dict.yaml",
        "en_lexicon.tsv",
        "zh_lm.tsv",
        "pinyin_lookup.tsv",
        "quick_symbols.tsv",
        "tiger_roots.tsv",
    ] {
        let src = data_dir.join(name);
        if src.is_file() {
            fs::copy(&src, src_dir.path.join(name)).expect("copy text asset for roundtrip gate");
        }
    }

    let text_engine = Engine::load_from_dir(&src_dir.path).expect("load isolated text data/");
    let text_stats = text_engine.stats();

    let temp_dir = TempDirGuard::new("tiger_gate_mmap");
    let compiled_path = temp_dir.path.join("core.tigerdict");
    let compiled_stats = text_engine
        .compile_to_file(&compiled_path)
        .expect("compile_to_file must succeed");
    assert!(compiled_stats.file_bytes > 28);
    assert_eq!(compiled_stats.tiger_chars, text_stats.tiger_char_count);
    assert_eq!(compiled_stats.en_words, text_stats.en_word_count);
    assert_eq!(compiled_stats.zh_bigrams, text_stats.zh_bigram_count);
    assert_eq!(compiled_stats.zh_trigrams, text_stats.zh_trigram_count);
    assert_eq!(compiled_stats.zh_phrases, text_stats.zh_phrase_count);

    let mmap_engine =
        Engine::load_from_dir(&temp_dir.path).expect("reload compiled core.tigerdict via mmap");
    let mmap_stats = mmap_engine.stats();

    assert_eq!(mmap_stats.tiger_char_count, text_stats.tiger_char_count);
    assert_eq!(mmap_stats.tiger_code_entries, text_stats.tiger_code_entries);
    assert_eq!(mmap_stats.en_word_count, text_stats.en_word_count);
    assert_eq!(mmap_stats.zh_bigram_count, text_stats.zh_bigram_count);
    assert_eq!(mmap_stats.zh_trigram_count, text_stats.zh_trigram_count);
    assert_eq!(mmap_stats.zh_phrase_count, text_stats.zh_phrase_count);

    let cfg = DecodeConfig {
        enable_user_learning: false,
        ..DecodeConfig::default()
    };
    let sentence_keys = "attupgreviewvujggithubjzjxyc";

    let mut s_text = Session::new(cfg.clone());
    let snap_text = type_sequence(&text_engine, &mut s_text, sentence_keys);

    let mut s_mmap = Session::new(cfg);
    let snap_mmap = type_sequence(&mmap_engine, &mut s_mmap, sentence_keys);

    assert!(!snap_text.candidates.is_empty());
    let text_top5: Vec<&str> = snap_text
        .candidates
        .iter()
        .take(5)
        .map(|c| c.text.as_str())
        .collect();
    let mmap_top5: Vec<&str> = snap_mmap
        .candidates
        .iter()
        .take(5)
        .map(|c| c.text.as_str())
        .collect();
    assert_eq!(
        mmap_top5, text_top5,
        "mmap reload must produce identical top-5 decode output"
    );
}

// ---------------------------------------------------------------------------
// Gate 3: SessionPool LRU eviction, secure_input passthrough, sync_context & live entities
// ---------------------------------------------------------------------------

#[test]
fn gate_session_pool_lru_secure_input_and_sync_context() {
    let engine =
        Engine::from_parts(GATE_TIGRESS_YAML, GATE_EN_TSV, GATE_ZH_LM_TSV).expect("engine");
    let mut pool = SessionPool::new();
    let cfg = DecodeConfig::default();

    // 1. Create MAX_ACTIVE_SESSIONS + 5 sessions and verify LRU bound.
    let mut created_ids = Vec::new();
    for i in 0..(MAX_ACTIVE_SESSIONS + 5) {
        let id = pool.create_session(Some(format!("app.{i}")), cfg.clone());
        created_ids.push(id);
    }
    assert_eq!(pool.active_session_count(), MAX_ACTIVE_SESSIONS);
    for evicted_id in &created_ids[..5] {
        assert!(
            pool.get_session(*evicted_id).is_none(),
            "oldest session {evicted_id} must be evicted"
        );
    }
    let active_id = *created_ids.last().unwrap();
    assert!(pool.get_session(active_id).is_some());

    // 2. Secure input passthrough: zero preedit mutation, zero committed history mutation, zero DB writes.
    pool.process_key(&engine, active_id, KeyAction::Char { ch: 'w' }, false)
        .expect("normal key w");
    let before_secure = pool
        .process_key(&engine, active_id, KeyAction::Char { ch: 'f' }, false)
        .expect("normal key f");
    assert_eq!(before_secure.raw_display, "wf");
    assert!(before_secure.committed_history.is_empty());

    let secure_char = pool
        .process_key(&engine, active_id, KeyAction::Char { ch: 'j' }, true)
        .expect("secure char");
    let secure_space = pool
        .process_key(&engine, active_id, KeyAction::Space, true)
        .expect("secure space");
    let secure_bs = pool
        .process_key(&engine, active_id, KeyAction::Backspace, true)
        .expect("secure backspace");

    for snap in [&secure_char, &secure_space, &secure_bs] {
        assert_eq!(snap.committed, None);
        assert!(snap.raw_display.is_empty());
        assert!(snap.committed_history.is_empty());
    }
    let after_secure = pool
        .get_session(active_id)
        .expect("active session must still exist")
        .snapshot(&engine);
    assert_eq!(
        after_secure.raw_display, before_secure.raw_display,
        "secure_input must not mutate uncommitted preedit"
    );
    assert_eq!(
        after_secure.committed_history, before_secure.committed_history,
        "secure_input must not mutate committed history"
    );
    assert_eq!(
        engine.user_store_summary().habit_count,
        0,
        "secure_input must never record SQLite habits"
    );

    // 3. sync_context updates left context without altering uncommitted preedit.
    assert!(pool.sync_context(active_id, "前面已经有测试"));
    let after_sync = pool
        .process_key(&engine, active_id, KeyAction::Char { ch: 'm' }, false)
        .expect("key after sync");
    assert_eq!(after_sync.committed_history, "前面已经有测试");
    assert_eq!(after_sync.raw_display, "wfm");

    // 4. ingest_live_context_text boosts ephemeral entities.
    let live_sid = pool.create_session(Some("app.live".to_string()), cfg);
    pool.process_key(&engine, live_sid, KeyAction::Char { ch: 'j' }, false)
        .unwrap();
    let baseline = pool
        .process_key(&engine, live_sid, KeyAction::Char { ch: 'r' }, false)
        .unwrap();
    let base_score = baseline
        .candidates
        .iter()
        .find(|c| c.text == "仅")
        .map(|c| c.score)
        .expect("baseline candidate 仅");

    // Reset preedit on live_sid and ingest live context containing 仅 + an ASCII identifier.
    let ingested = pool.ingest_live_context_text("仅此一次 TigerMixedIme_v2");
    assert!(ingested >= 2);
    assert!(pool.live_entity_count() >= 2);

    pool.get_session_mut(live_sid)
        .unwrap()
        .reset(true, &engine);
    pool.process_key(&engine, live_sid, KeyAction::Char { ch: 'j' }, false)
        .unwrap();
    let boosted = pool
        .process_key(&engine, live_sid, KeyAction::Char { ch: 'r' }, false)
        .unwrap();
    let boosted_score = boosted
        .candidates
        .iter()
        .find(|c| c.text == "仅")
        .map(|c| c.score)
        .expect("boosted candidate 仅");
    assert!(
        boosted_score >= base_score,
        "ephemeral live entity ingestion should not lower candidate score ({boosted_score} vs {base_score})"
    );
}

// ---------------------------------------------------------------------------
// Gate 4: Post-decode Traditional Chinese filter & deduplication
// ---------------------------------------------------------------------------

#[test]
fn gate_post_decode_traditional_filter_and_dedup() {
    let engine =
        Engine::from_parts(GATE_TIGRESS_YAML, GATE_EN_TSV, GATE_ZH_LM_TSV).expect("engine");

    // Decode "写码测试" (`wfmnkosp`) in Simplified vs Traditional mode.
    let simp_cfg = DecodeConfig {
        enable_user_learning: false,
        enable_post_filters: true,
        traditional_output: false,
        ..DecodeConfig::default()
    };
    let mut s_simp = Session::new(simp_cfg);
    let snap_simp = type_sequence(&engine, &mut s_simp, "wfmnkosp");
    assert!(!snap_simp.candidates.is_empty());
    let simp_top1 = &snap_simp.candidates[0].text;
    assert_eq!(simp_top1, "写码测试");

    let trad_cfg = DecodeConfig {
        enable_user_learning: false,
        enable_post_filters: true,
        traditional_output: true,
        ..DecodeConfig::default()
    };
    let mut s_trad = Session::new(trad_cfg.clone());
    let snap_trad = type_sequence(&engine, &mut s_trad, "wfmnkosp");
    assert!(!snap_trad.candidates.is_empty());
    assert_eq!(snap_trad.candidates[0].text, "寫碼測試");
    assert_eq!(
        snap_trad.candidates[0].text,
        simplified_to_traditional(simp_top1)
    );

    // Verify spans were also converted, ordering is preserved, and zero duplicates remain.
    for span in &snap_trad.candidates[0].spans {
        assert_eq!(span.surface, simplified_to_traditional(&span.surface));
    }
    let mut seen = HashSet::new();
    for pair in snap_trad.candidates.windows(2) {
        assert!(
            pair[0].score >= pair[1].score - 1e-9,
            "candidate ordering must remain descending by score"
        );
    }
    for cand in &snap_trad.candidates {
        assert!(
            seen.insert(cand.text.clone()),
            "duplicate candidate '{}' found after post-filter",
            cand.text
        );
    }

    // Verify direct deduplication when two distinct pre-filter texts collapse to the same Traditional text.
    let make_cand = |text: &str, score: f64| CandidateView {
        text: text.to_string(),
        score,
        confidence: 0.5,
        comment: None,
        spans: vec![SpanDebug {
            raw_code: "wf".to_string(),
            surface: text.to_string(),
            kind: SpanKind::Primary2,
            dict_rank: 1,
            locked_rank: None,
            is_frozen: false,
            lm_score: score,
            tier_delta: 0.0,
            rank_penalty: 0.0,
            cs_delta: 0.0,
            user_delta: 0.0,
            annotation: None,
            total_span_score: score,
        }],
        consumed_keys: 2,
    };
    let deduped = apply_post_filters(
        vec![
            make_cand("写码", -1.0),
            make_cand("寫碼", -2.5),
            make_cand("测试", -3.0),
        ],
        &trad_cfg,
    );
    assert_eq!(deduped.len(), 2);
    assert_eq!(deduped[0].text, "寫碼");
    assert!((deduped[0].score - (-1.0)).abs() < 1e-9);
    assert_eq!(deduped[1].text, "測試");
}

// ---------------------------------------------------------------------------
// Gate 5: Paired negative feedback, per-app affinity isolation & .tigersync tombstone
// ---------------------------------------------------------------------------

#[test]
fn gate_paired_negative_feedback_app_affinity_and_tigersync() {
    let engine_a =
        Engine::from_parts(GATE_TIGRESS_YAML, GATE_EN_TSV, GATE_ZH_LM_TSV).expect("engine_a");
    let cfg = DecodeConfig {
        enable_user_learning: true,
        ..DecodeConfig::default()
    };

    // Part A: End-to-end backspace -> re-select paired correction (`jr`: 人 -> 仅).
    // Commit a 2-char sequence `wfjr` ("写人"), backspace once to delete "人" (leaving "写" and
    // keeping `last_commit_info` active with negative feedback applied), then re-type `jr` and
    // select "仅".
    let mut sess = Session::with_app_id(cfg.clone(), Some("com.apple.Terminal".to_string()));
    for ch in "wfjr".chars() {
        sess.handle_key(&engine_a, KeyAction::Char { ch });
    }
    let committed_first = sess.handle_key(&engine_a, KeyAction::Space);
    assert_eq!(committed_first.committed.as_deref(), Some("写人"));
    let after_bs = sess.handle_key(&engine_a, KeyAction::Backspace);
    assert_eq!(after_bs.committed_history, "写");

    sess.handle_key(&engine_a, KeyAction::Char { ch: 'j' });
    let snap_retype = sess.handle_key(&engine_a, KeyAction::Char { ch: 'r' });
    let alt_idx = snap_retype
        .candidates
        .iter()
        .position(|c| c.text == "仅")
        .expect("re-typed `jr` must offer '仅'")
        + 1;
    let reselected = sess.handle_key(&engine_a, KeyAction::SelectCandidate { index: alt_idx });
    assert_eq!(reselected.committed.as_deref(), Some("仅"));

    // Part B: Per-app affinity isolation across two distinct `app_id`s.
    let mut term_sess = Session::with_app_id(cfg.clone(), Some("com.apple.Terminal".to_string()));
    for _ in 0..3 {
        term_sess.handle_key(&engine_a, KeyAction::Char { ch: 'w' });
        term_sess.handle_key(&engine_a, KeyAction::Char { ch: 'f' });
        term_sess.handle_key(&engine_a, KeyAction::Space);
    }

    let mut chat_sess =
        Session::with_app_id(cfg.clone(), Some("com.tencent.xinWeChat".to_string()));
    for _ in 0..3 {
        chat_sess.handle_key(&engine_a, KeyAction::Char { ch: 'k' });
        chat_sess.handle_key(&engine_a, KeyAction::Char { ch: 'o' });
        chat_sess.handle_key(&engine_a, KeyAction::Space);
    }

    let snapshot_a = engine_a.export_sync_snapshot();
    assert!(
        snapshot_a.negative_feedback.iter().any(|nf| {
            nf.raw_code == "jr"
                && nf.rejected_surface == "人"
                && nf.preferred_surface == "仅"
                && nf.count >= 1
        }),
        "paired negative feedback (jr: 人 -> 仅) must be exported in .tigersync snapshot"
    );

    assert!(snapshot_a
        .app_affinity
        .iter()
        .any(|a| a.app_id == "com.apple.Terminal" && a.surface == "写"));
    assert!(!snapshot_a
        .app_affinity
        .iter()
        .any(|a| a.app_id == "com.apple.Terminal" && a.surface == "测"));
    assert!(snapshot_a
        .app_affinity
        .iter()
        .any(|a| a.app_id == "com.tencent.xinWeChat" && a.surface == "测"));
    assert!(!snapshot_a
        .app_affinity
        .iter()
        .any(|a| a.app_id == "com.tencent.xinWeChat" && a.surface == "写"));

    // Verify per-app user_delta isolation when decoding `wf` in Terminal vs WeChat.
    term_sess.reset(true, &engine_a);
    term_sess.handle_key(&engine_a, KeyAction::Char { ch: 'w' });
    let term_wf = term_sess.handle_key(&engine_a, KeyAction::Char { ch: 'f' });
    chat_sess.reset(true, &engine_a);
    chat_sess.handle_key(&engine_a, KeyAction::Char { ch: 'w' });
    let chat_wf = chat_sess.handle_key(&engine_a, KeyAction::Char { ch: 'f' });
    let term_delta = term_wf.candidates[0].spans[0].user_delta;
    let chat_delta = chat_wf.candidates[0].spans[0].user_delta;
    assert!(
        term_delta > chat_delta,
        "Terminal session should get higher app affinity boost for '写' than WeChat ({term_delta} vs {chat_delta})"
    );

    // Part C: `.tigersync` JSON roundtrip import + tombstone non-resurrection.
    let json = serde_json::to_string(&snapshot_a).expect("serialize UserSyncSnapshot");
    let decoded_snapshot: UserSyncSnapshot =
        serde_json::from_str(&json).expect("deserialize UserSyncSnapshot");
    assert_eq!(decoded_snapshot, snapshot_a);

    let engine_b =
        Engine::from_parts(GATE_TIGRESS_YAML, GATE_EN_TSV, GATE_ZH_LM_TSV).expect("engine_b");
    let report = engine_b
        .import_sync_snapshot(&decoded_snapshot)
        .expect("import_sync_snapshot must succeed");
    assert!(report.habits_merged > 0);
    assert!(report.app_affinity_merged > 0);
    assert!(report.negative_feedback_merged > 0);

    // Clear habits on engine_b -> sets `cleared_before_epoch` tombstone.
    engine_b
        .clear_user_habits(false, false)
        .expect("clear_user_habits must succeed");
    let cleared_snap = engine_b.export_sync_snapshot();
    assert!(cleared_snap.cleared_before_epoch > 0);
    assert!(cleared_snap.habits.is_empty());
    assert!(cleared_snap.negative_feedback.is_empty());

    // Simulate re-importing a stale snapshot exported strictly before the tombstone epoch.
    let mut stale_snapshot = decoded_snapshot.clone();
    let stale_ts = cleared_snap.cleared_before_epoch.saturating_sub(60);
    for h in &mut stale_snapshot.habits {
        h.updated_at = stale_ts;
    }
    for b in &mut stale_snapshot.bigrams {
        b.updated_at = stale_ts;
    }
    for a in &mut stale_snapshot.app_affinity {
        a.updated_at = stale_ts;
    }
    for nf in &mut stale_snapshot.negative_feedback {
        nf.updated_at = stale_ts;
    }

    let stale_report = engine_b
        .import_sync_snapshot(&stale_snapshot)
        .expect("stale import should succeed cleanly as no-op");
    assert_eq!(stale_report.habits_merged, 0);
    assert_eq!(stale_report.app_affinity_merged, 0);
    assert_eq!(stale_report.negative_feedback_merged, 0);

    let after_stale = engine_b.export_sync_snapshot();
    assert!(
        after_stale.habits.is_empty(),
        "tombstone must prevent resurrection of cleared habits"
    );
    assert!(
        after_stale.negative_feedback.is_empty(),
        "tombstone must prevent resurrection of cleared negative feedback"
    );
    assert!(
        after_stale.app_affinity.is_empty(),
        "tombstone must prevent resurrection of cleared app affinity"
    );
}

// ---------------------------------------------------------------------------
// Gate 6: Realistic 20+ key mixed sentence per-keystroke latency budget
// ---------------------------------------------------------------------------

#[test]
fn gate_keystroke_latency_budget() {
    let data_dir = repo_data_dir();
    let engine = Engine::load_from_dir(&data_dir).expect("load real data/");
    let cfg = DecodeConfig {
        enable_user_learning: false,
        ..DecodeConfig::default()
    };
    let mut session = Session::new(cfg);

    // 39-key realistic Tiger + English mixed sentence:
    // "我们在 macOS 上用 Rust 开发虎码输入法"
    let mixed_keys = "tupgjanggtmacosyftyrustflsrzhhmnyjvjukg";
    assert!(mixed_keys.len() >= 20);

    let mut latencies_us = Vec::with_capacity(mixed_keys.len());
    let mut final_snap = None;
    for ch in mixed_keys.chars() {
        let t0 = Instant::now();
        let snap = session.handle_key(&engine, KeyAction::Char { ch });
        let elapsed_us = t0.elapsed().as_micros() as u64;
        latencies_us.push(elapsed_us.max(snap.decode_us));
        final_snap = Some(snap);
    }

    latencies_us.sort_unstable();
    let p50 = percentile_sorted(&latencies_us, 50.0);
    let p95 = percentile_sorted(&latencies_us, 95.0);
    let p99 = percentile_sorted(&latencies_us, 99.0);

    println!(
        "gate_keystroke_latency_budget ({} keys): p50={} us, p95={} us, p99={} us",
        mixed_keys.len(),
        p50,
        p95,
        p99
    );

    let snap = final_snap.expect("final snapshot");
    assert!(!snap.candidates.is_empty());
    assert!(
        p99 < 50_000,
        "p99 per-keystroke decode latency {} us exceeded 50_000 us CI budget",
        p99
    );
}
