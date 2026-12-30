#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use tiger_core::filter::{apply_post_filters, simplified_to_traditional};
use tiger_core::{load_persisted_config, AsyncEngineHost, Engine, Session, SessionPool, MAX_ACTIVE_SESSIONS};
use tiger_types::{
    CandidateView, DecodeConfig, InputMode, KeyAction, SessionSnapshot, SpanDebug, SpanKind,
    UserSyncSnapshot,
};

static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let path = std::env::temp_dir().join(format!("{prefix}_{}_{nanos}_{seq}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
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

const GATE_TIGRESS_YAML: &str = concat!(
    "name: tigress\nversion: \"2026.08.14\"\nsort: by_weight\ncolumns:\n  - text\n  - weight\n  - code\n  - stem\n...\n",
    "的\t10359470\tu\tun\n一\t4346343\tf\tfi\n是\t3240478\to\tot\n我\t2302420\tt\ttu\n我\t256\ttupg\n",
    "人\t2289348\tj\tjr\n人\t256\tjr\n仅\t92355\tjr\n大\t1442576\tm\tmd\n大\t256\tmd\n启\t22157\tmd\n",
    "用\t607554\tty\n写\t109315\twf\n码\t19839\tmn\n测\t42054\tko\n试\t72771\tsp\n库\t28520\txyc\n仓\t11533\tjzj\n",
);

const GATE_EN_TSV: &str = "rust\tRust\t-7.2\t1\ngithub\tGitHub\t-7.1\t1\nreview\treview\t-6.9\t1\n";

const GATE_ZH_LM_TSV: &str = concat!(
    "U\t我\t-3.5\nU\t用\t-4.1\nU\t写\t-4.3\nU\t码\t-4.5\nU\t测\t-4.6\nU\t试\t-4.6\n",
    "U\t仓\t-4.8\nU\t库\t-4.7\nU\t人\t-3.6\nU\t仅\t-5.1\nU\t大\t-3.8\nU\t启\t-5.2\n",
    "B\t写\t码\t-2.4\nB\t测\t试\t-2.1\nB\t仓\t库\t-2.2\n",
);

fn gate_engine() -> Engine {
    Engine::from_parts(GATE_TIGRESS_YAML, GATE_EN_TSV, GATE_ZH_LM_TSV).unwrap()
}

fn type_sequence(engine: &Engine, session: &mut Session, keys: &str) -> SessionSnapshot {
    let mut snap = session.reset(false, engine);
    for ch in keys.chars() {
        snap = session.handle_key(
            engine,
            if ch == ' ' { KeyAction::Space } else { KeyAction::Char { ch } },
        );
    }
    snap
}

fn percentile_sorted(sorted: &[u64], pct: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let rank = ((pct / 100.0) * sorted.len() as f64).ceil() as usize;
    sorted[rank.saturating_sub(1).min(sorted.len() - 1)]
}

#[test]
fn gate_config_backward_compat_migration() {
    let legacy_json = r#"{
        "redundant3_penalty": 2.1, "redundant4_penalty": 2.7, "rare4_protection_bonus": 0.9,
        "rank_penalty_beta": 0.75, "cs_gate_2letter": 3.5, "cs_gate_3letter": 1.4,
        "cs_gate_4letter": 0.8, "cs_bonus_5plus": 0.65, "char_reward": 1.7,
        "freeze_horizon_keys": 10, "freeze_min_score_gap": 1.5,
        "beam_width": 64, "enable_1jian_stem2": true,
        "pangu_spacing": false, "english_typo_correct": false, "app_profile": "general"
    }"#;

    let migrated: DecodeConfig = serde_json::from_str(legacy_json).unwrap();
    let defaults = DecodeConfig::default();

    assert!((migrated.redundant3_penalty - 2.1).abs() < 1e-9);
    assert!((migrated.redundant4_penalty - 2.7).abs() < 1e-9);
    assert!((migrated.rare4_protection_bonus - 0.9).abs() < 1e-9);
    assert_eq!(migrated.beam_width, 64);
    assert!(!migrated.pangu_spacing);

    assert!((migrated.user_learning_scale - defaults.user_learning_scale).abs() < 1e-9);
    assert_eq!(migrated.config_version, 1);
    assert_eq!(defaults.config_version, 1);
    assert_eq!(
        (
            migrated.enable_post_filters,
            migrated.traditional_output,
            migrated.smart_punctuation,
            migrated.enable_user_learning,
            migrated.quick_symbol_auto_commit,
        ),
        (
            defaults.enable_post_filters,
            defaults.traditional_output,
            defaults.smart_punctuation,
            defaults.enable_user_learning,
            defaults.quick_symbol_auto_commit,
        )
    );

    let tmp_legacy = TempDirGuard::new("tiger_gate_cfg_legacy");
    fs::write(tmp_legacy.path.join("config.json"), legacy_json).unwrap();
    let loaded = load_persisted_config(&tmp_legacy.path);
    assert_eq!((loaded.beam_width, loaded.pangu_spacing), (64, false));
}

#[test]
fn gate_compiled_only_android_bundle_loads_without_yaml() {
    let data_dir = repo_data_dir();
    assert!(data_dir.join("tigress.dict.yaml").is_file());

    let text_engine = Engine::load_text_only_for_compile(&data_dir).unwrap();
    let bundle_dir = TempDirGuard::new("tiger_gate_android_bundle");
    let compiled_path = bundle_dir.path.join("core.tigerdict");
    text_engine.compile_to_file(&compiled_path).unwrap();

    // 1. Slimmed v5 compiled-only bundle: ONLY core.tigerdict, ZERO .tsv files on disk.
    assert!(!bundle_dir.path.join("tigress.dict.yaml").exists());
    assert!(!bundle_dir.path.join("tiger.dict.yaml").exists());
    assert!(!bundle_dir.path.join("pinyin_lookup.tsv").exists());
    assert!(!bundle_dir.path.join("quick_symbols.tsv").exists());
    assert!(!bundle_dir.path.join("tiger_roots.tsv").exists());

    let slim_engine = Engine::load_from_dir(&bundle_dir.path).unwrap();
    let ss = slim_engine.stats();
    assert!(ss.tiger_char_count > 50_000, "unexpected tiger_char_count={}", ss.tiger_char_count);
    assert!(ss.pinyin_entry_count > 0, "expected non-zero embedded pinyin_entry_count");
    assert!(ss.quick_symbol_count >= 700, "expected embedded quick symbols");

    let cfg = DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() };
    let slim_decode = type_sequence(&slim_engine, &mut Session::new(cfg.clone()), "attupgreviewvujggithubjzjxyc");
    assert!(!slim_decode.candidates.is_empty());
    assert!(slim_decode.candidates[0].text.contains("GitHub"));

    let slim_lookup = type_sequence(&slim_engine, &mut Session::new(cfg.clone()), "`nihao");
    assert_eq!(slim_lookup.mode, InputMode::ReverseLookup);
    assert!(!slim_lookup.candidates.is_empty());
    assert!(!slim_lookup.candidates[0].comment.as_deref().unwrap_or("").is_empty());

    let slim_root = slim_engine.lookup_chars("虎", false);
    assert_eq!(slim_root.len(), 1);
    assert!(!slim_root[0].root_split.is_empty());

    // WASM / in-memory bytes path with empty TSV strings must also mount embedded v5 companion tables.
    let compiled_bytes = fs::read(&compiled_path).unwrap();
    let bytes_engine = Engine::from_compiled_bytes(&compiled_bytes, "", "", "").unwrap();
    assert_eq!(bytes_engine.stats().pinyin_entry_count, ss.pinyin_entry_count);
    assert_eq!(bytes_engine.lookup_chars("虎", false)[0].root_split, slim_root[0].root_split);

    // 1b. Re-compiling from a slim v5 Engine (no TSVs in source_dir) must preserve embedded TGRCMP01.
    let recompiled_dir = TempDirGuard::new("tiger_gate_slim_recompile");
    let recompiled_path = recompiled_dir.path.join("core.tigerdict");
    slim_engine.compile_to_file(&recompiled_path).unwrap();
    let recompiled_engine = Engine::load_from_dir(&recompiled_dir.path).unwrap();
    assert_eq!(recompiled_engine.stats().pinyin_entry_count, ss.pinyin_entry_count);
    assert_eq!(recompiled_engine.stats().quick_symbol_count, ss.quick_symbol_count);
    assert_eq!(recompiled_engine.lookup_chars("虎", false)[0].root_split, slim_root[0].root_split);

    // 1c. Orphaned v4 user_dir/core.tigerdict is pruned when data_dir/core.tigerdict loads cleanly.
    let stale_user_dir = TempDirGuard::new("tiger_gate_stale_user_v4");
    let mut fake_v4 = compiled_bytes[..128].to_vec();
    fake_v4[8..12].copy_from_slice(&4u32.to_le_bytes());
    let stale_user_cache = stale_user_dir.path.join("core.tigerdict");
    fs::write(&stale_user_cache, &fake_v4).unwrap();
    assert!(stale_user_cache.is_file());
    let upgraded_engine = Engine::load_from_dir_with_user_dir(&bundle_dir.path, Some(&stale_user_dir.path)).unwrap();
    assert_eq!(upgraded_engine.stats().pinyin_entry_count, ss.pinyin_entry_count);
    assert!(!stale_user_cache.exists(), "stale v4 user_dir/core.tigerdict should have been pruned");

    // 2. Partial disk override: only pinyin_lookup.tsv on disk overrides pinyin while keeping embedded roots.
    let partial_dir = TempDirGuard::new("tiger_gate_partial_override");
    fs::copy(&compiled_path, partial_dir.path.join("core.tigerdict")).unwrap();
    fs::write(partial_dir.path.join("pinyin_lookup.tsv"), "ni\t你\t100\nhao\t好\t100\n").unwrap();
    let partial_engine = Engine::load_from_dir(&partial_dir.path).unwrap();
    assert_eq!(partial_engine.stats().pinyin_entry_count, 2);
    assert_eq!(partial_engine.lookup_chars("虎", false)[0].root_split, slim_root[0].root_split);

    // 2b. Same-byte-length in-place edit to a disk TSV override must invalidate companion_fingerprint
    // even when all 3 TSVs exist with identical byte sizes, no YAML sources exist, and mtime is older.
    let same_len_dir = TempDirGuard::new("tiger_gate_same_len_override");
    let same_len_compiled = same_len_dir.path.join("core.tigerdict");
    fs::copy(&compiled_path, &same_len_compiled).unwrap();
    let older_mtime = fs::metadata(&same_len_compiled).and_then(|m| m.modified()).unwrap()
        - std::time::Duration::from_secs(60);
    for name in ["tiger_roots.tsv", "pinyin_lookup.tsv"] {
        let dst = same_len_dir.path.join(name);
        fs::copy(data_dir.join(name), &dst).unwrap();
        let _ = fs::OpenOptions::new().write(true).open(&dst).and_then(|f| f.set_modified(older_mtime));
    }
    let orig_qs = fs::read_to_string(data_dir.join("quick_symbols.tsv")).unwrap();
    assert!(orig_qs.contains(";a\t！"));
    let edited_qs = orig_qs.replacen(";a\t！", ";a\t？", 1);
    assert_eq!(edited_qs.len(), orig_qs.len());
    let qs_dst = same_len_dir.path.join("quick_symbols.tsv");
    fs::write(&qs_dst, &edited_qs).unwrap();
    let _ = fs::OpenOptions::new().write(true).open(&qs_dst).and_then(|f| f.set_modified(older_mtime));
    let same_len_engine = Engine::load_from_dir(&same_len_dir.path).unwrap();
    let sym_snap = type_sequence(&same_len_engine, &mut Session::new(cfg.clone()), ";a");
    assert_eq!(sym_snap.committed.as_deref(), Some("？"));
    assert_eq!(same_len_engine.lookup_chars("虎", false)[0].root_split, slim_root[0].root_split);

    // 3. Full companion TSV copy alongside core.tigerdict (with newer mtimes) + subsequent override.
    let compiled_mtime = fs::metadata(&compiled_path).and_then(|m| m.modified()).unwrap();
    let fresh_mtime = compiled_mtime + std::time::Duration::from_secs(60);
    for name in ["pinyin_lookup.tsv", "quick_symbols.tsv", "tiger_roots.tsv"] {
        let src = data_dir.join(name);
        assert!(src.is_file(), "missing companion file {name}");
        let dst = bundle_dir.path.join(name);
        fs::copy(&src, &dst).unwrap();
        let _ = fs::OpenOptions::new().write(true).open(&dst).and_then(|f| f.set_modified(fresh_mtime));
    }

    let bundle_engine = Engine::load_from_dir(&bundle_dir.path).unwrap();
    let bs = bundle_engine.stats();
    assert!(bs.tiger_char_count > 50_000, "unexpected tiger_char_count={}", bs.tiger_char_count);
    assert!(bs.pinyin_entry_count > 0, "expected non-zero pinyin_entry_count");

    let decode_snap = type_sequence(&bundle_engine, &mut Session::new(cfg.clone()), "attupgreviewvujggithubjzjxyc");
    assert!(!decode_snap.candidates.is_empty());
    assert!(decode_snap.candidates[0].text.contains("GitHub"));

    let lookup_snap = type_sequence(&bundle_engine, &mut Session::new(cfg), "`nihao");
    assert_eq!(lookup_snap.mode, InputMode::ReverseLookup);
    assert!(!lookup_snap.candidates.is_empty());

    let root_info = bundle_engine.lookup_chars("虎", false);
    assert_eq!(root_info.len(), 1);
    assert!(!root_info[0].root_split.is_empty());

    // Companion count changes must still be reflected without requiring YAML sources.
    fs::write(bundle_dir.path.join("pinyin_lookup.tsv"), "ni\t你\t100\nhao\t好\t100\n").unwrap();
    let updated_engine = Engine::load_from_dir(&bundle_dir.path).unwrap();
    assert_eq!(updated_engine.stats().pinyin_entry_count, 2);
}

#[test]
fn gate_compiled_tigerdict_mmap_roundtrip() {
    let data_dir = repo_data_dir();
    assert!(data_dir.join("tigress.dict.yaml").is_file());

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
            fs::copy(&src, src_dir.path.join(name)).unwrap();
        }
    }

    let text_engine = Engine::load_from_dir(&src_dir.path).unwrap();
    let ts = text_engine.stats();

    let temp_dir = TempDirGuard::new("tiger_gate_mmap");
    let cs = text_engine.compile_to_file(&temp_dir.path.join("core.tigerdict")).unwrap();
    assert!(cs.file_bytes > 28);
    assert_eq!(
        (cs.tiger_chars, cs.en_words, cs.zh_bigrams, cs.zh_trigrams, cs.zh_phrases),
        (ts.tiger_char_count, ts.en_word_count, ts.zh_bigram_count, ts.zh_trigram_count, ts.zh_phrase_count)
    );

    let mmap_engine = Engine::load_from_dir(&temp_dir.path).unwrap();
    let ms = mmap_engine.stats();
    assert_eq!(
        (ms.tiger_char_count, ms.tiger_code_entries, ms.en_word_count, ms.zh_bigram_count, ms.zh_trigram_count, ms.zh_phrase_count),
        (ts.tiger_char_count, ts.tiger_code_entries, ts.en_word_count, ts.zh_bigram_count, ts.zh_trigram_count, ts.zh_phrase_count)
    );

    let cfg = DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() };
    let keys = "attupgreviewvujggithubjzjxyc";
    let snap_text = type_sequence(&text_engine, &mut Session::new(cfg.clone()), keys);
    let snap_mmap = type_sequence(&mmap_engine, &mut Session::new(cfg), keys);
    assert!(!snap_text.candidates.is_empty());
    let top5 = |s: &SessionSnapshot| s.candidates.iter().take(5).map(|c| c.text.clone()).collect::<Vec<_>>();
    assert_eq!(top5(&snap_mmap), top5(&snap_text));
}

#[test]
fn gate_session_pool_lru_secure_input_and_sync_context() {
    let engine = gate_engine();
    let mut pool = SessionPool::new();
    let cfg = DecodeConfig::default();

    let created_ids: Vec<u64> = (0..(MAX_ACTIVE_SESSIONS + 5)).map(|_| pool.create_session(cfg.clone())).collect();
    assert_eq!(pool.active_session_count(), MAX_ACTIVE_SESSIONS);
    for &evicted_id in &created_ids[..5] {
        assert!(pool.get_session(evicted_id).is_none());
    }
    let active_id = *created_ids.last().unwrap();
    assert!(pool.get_session(active_id).is_some());

    pool.process_key(&engine, active_id, KeyAction::Char { ch: 'w' }, false).unwrap();
    let before = pool.process_key(&engine, active_id, KeyAction::Char { ch: 'f' }, false).unwrap();
    assert!(before.raw_display == "wf" && before.committed_history.is_empty());

    for act in [KeyAction::Char { ch: 'j' }, KeyAction::Space, KeyAction::Backspace] {
        let snap = pool.process_key(&engine, active_id, act, true).unwrap();
        assert!(snap.committed.is_none() && snap.raw_display.is_empty() && snap.committed_history.is_empty());
    }
    let after = pool.get_session(active_id).unwrap().snapshot(&engine);
    assert_eq!((after.raw_display, after.committed_history), (before.raw_display, before.committed_history));
    assert_eq!(engine.user_store_summary().habit_count, 0);

    assert!(pool.sync_context(active_id, "前面已经有测试"));
    let after_sync = pool.process_key(&engine, active_id, KeyAction::Char { ch: 'm' }, false).unwrap();
    assert_eq!((after_sync.committed_history.as_str(), after_sync.raw_display.as_str()), ("前面已经有测试", "wfm"));

    let live_sid = pool.create_session(cfg);
    pool.process_key(&engine, live_sid, KeyAction::Char { ch: 'j' }, false).unwrap();
    let baseline = pool.process_key(&engine, live_sid, KeyAction::Char { ch: 'r' }, false).unwrap();
    let base_score = baseline.candidates.iter().find(|c| c.text == "仅").unwrap().score;

    assert!(pool.ingest_live_context_text("仅此一次 TigerMixedIme_v2") >= 2 && pool.live_entity_count() >= 2);
    pool.get_session_mut(live_sid).unwrap().reset(true, &engine);
    pool.process_key(&engine, live_sid, KeyAction::Char { ch: 'j' }, false).unwrap();
    let boosted = pool.process_key(&engine, live_sid, KeyAction::Char { ch: 'r' }, false).unwrap();
    let boosted_score = boosted.candidates.iter().find(|c| c.text == "仅").unwrap().score;
    assert!(boosted_score >= base_score);
}

#[test]
fn gate_post_decode_traditional_filter_and_dedup() {
    let engine = gate_engine();
    let simp_cfg = DecodeConfig { enable_user_learning: false, enable_post_filters: true, traditional_output: false, ..DecodeConfig::default() };
    let snap_simp = type_sequence(&engine, &mut Session::new(simp_cfg), "wfmnkosp");
    assert_eq!(snap_simp.candidates[0].text, "写码测试");

    let trad_cfg = DecodeConfig { enable_user_learning: false, enable_post_filters: true, traditional_output: true, ..DecodeConfig::default() };
    let snap_trad = type_sequence(&engine, &mut Session::new(trad_cfg.clone()), "wfmnkosp");
    assert_eq!(snap_trad.candidates[0].text, "寫碼測試");
    assert_eq!(snap_trad.candidates[0].text, simplified_to_traditional(&snap_simp.candidates[0].text));
    assert_eq!(snap_trad.preedit_segments.iter().map(|s| s.display.as_str()).collect::<Vec<_>>(), vec!["wf", "mn", "ko", "sp"]);
    assert_eq!(snap_trad.candidates[0].spans.iter().map(|s| s.surface.as_str()).collect::<String>(), "写码测试");

    for pair in snap_trad.candidates.windows(2) {
        assert!(pair[0].score >= pair[1].score - 1e-9);
    }
    let mut seen = HashSet::new();
    for cand in &snap_trad.candidates {
        assert!(seen.insert(cand.text.clone()));
    }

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
            lm_score: score,
            tier_delta: 0.0,
            rank_penalty: 0.0,
            cs_delta: 0.0,
            user_delta: 0.0,
            annotation: None,
            total_span_score: score,
        }],
        consumed_keys: 2,
        diff_ranges: Vec::new(),
        amend_span_index: None,
        is_regime_fallback: false,
        genuine_score: None,
    };
    let deduped = apply_post_filters(vec![make_cand("写码", -1.0), make_cand("寫碼", -2.5), make_cand("测试", -3.0)], &trad_cfg);
    assert_eq!(deduped.len(), 2);
    assert!(deduped[0].text == "寫碼" && (deduped[0].score - (-1.0)).abs() < 1e-9 && deduped[1].text == "測試");
}

#[test]
fn gate_paired_negative_feedback_and_tigersync() {
    let engine_a = gate_engine();
    let mut sess = Session::new(DecodeConfig { enable_user_learning: true, ..DecodeConfig::default() });
    let committed_first = type_sequence(&engine_a, &mut sess, "wfgithub ");
    assert_eq!(committed_first.committed.as_deref(), Some("写 GitHub"));
    for _ in 0..committed_first.committed_history.chars().count() {
        sess.handle_key(&engine_a, KeyAction::Backspace);
    }
    assert!(sess.snapshot(&engine_a).committed_history.is_empty());

    for ch in "wf'github'".chars() {
        sess.handle_key(&engine_a, KeyAction::Char { ch });
    }
    let reselected = sess.handle_key(&engine_a, KeyAction::Space);
    assert_eq!(reselected.committed.as_deref(), Some("写 github"));

    let snapshot_a = engine_a.export_sync_snapshot();
    assert!(snapshot_a.negative_feedback.iter().any(|nf| {
        nf.raw_code == "github" && nf.rejected_surface == "GitHub" && nf.preferred_surface == "github" && nf.count >= 1
    }));

    let decoded: UserSyncSnapshot = serde_json::from_str(&serde_json::to_string(&snapshot_a).unwrap()).unwrap();
    assert_eq!(decoded, snapshot_a);

    let engine_b = gate_engine();
    let report = engine_b.import_sync_snapshot(&decoded).unwrap();
    assert!(report.habits_merged > 0 && report.negative_feedback_merged > 0);

    engine_b.clear_user_habits(false, false).unwrap();
    let cleared = engine_b.export_sync_snapshot();
    assert!(cleared.cleared_before_epoch > 0 && cleared.habits.is_empty() && cleared.negative_feedback.is_empty());

    let mut stale = decoded;
    let stale_ts = cleared.cleared_before_epoch.saturating_sub(60);
    for h in &mut stale.habits { h.updated_at = stale_ts; }
    for b in &mut stale.bigrams { b.updated_at = stale_ts; }
    for nf in &mut stale.negative_feedback { nf.updated_at = stale_ts; }

    let stale_report = engine_b.import_sync_snapshot(&stale).unwrap();
    assert_eq!((stale_report.habits_merged, stale_report.negative_feedback_merged), (0, 0));
    let after_stale = engine_b.export_sync_snapshot();
    assert!(after_stale.habits.is_empty() && after_stale.negative_feedback.is_empty());
}

#[test]
fn gate_keystroke_latency_budget() {
    let user_dir = TempDirGuard::new("tiger_gate_latency_user");
    let engine = Engine::load_from_dir_with_user_dir(&repo_data_dir(), Some(&user_dir.path)).unwrap();
    let mut session = Session::new(DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() });
    let mixed_keys = "tupgjanggtmacosyftyrustflsrzhhmnyjvjukg";
    assert!(mixed_keys.len() >= 20);

    let mut latencies_us = Vec::with_capacity(mixed_keys.len());
    let mut final_snap = None;
    for ch in mixed_keys.chars() {
        let t0 = Instant::now();
        let snap = session.handle_key(&engine, KeyAction::Char { ch });
        latencies_us.push((t0.elapsed().as_micros() as u64).max(snap.decode_us));
        final_snap = Some(snap);
    }
    latencies_us.sort_unstable();
    let (p50, p95, p99) = (
        percentile_sorted(&latencies_us, 50.0),
        percentile_sorted(&latencies_us, 95.0),
        percentile_sorted(&latencies_us, 99.0),
    );
    println!("gate_keystroke_latency_budget ({} keys): p50={p50} us, p95={p95} us, p99={p99} us", mixed_keys.len());
    assert!(!final_snap.unwrap().candidates.is_empty() && p99 < 50_000, "p99 {p99} us exceeded 50_000 us");
}

#[test]
fn gate_developer_pack_discovery_hot_toggle_and_async_host_sync() {
    let user_dir = TempDirGuard::new("tiger_gate_packs_user");
    let host = AsyncEngineHost::from_dirs(repo_data_dir(), Some(user_dir.path.clone())).unwrap();

    let packs = host.engine().list_packs();
    let dev = packs.iter().find(|p| p.id == "developer").unwrap();
    assert!(!dev.enabled && dev.en_word_count >= 1030 && dev.zh_phrase_count >= 76);

    let mut cfg = host.default_config();
    cfg.enabled_packs = vec!["developer".to_string()];
    host.update_default_config(cfg).unwrap();
    assert_eq!(host.engine().enabled_packs(), vec!["developer".to_string()]);

    let sid = host.create_session_default();
    let mut snap = None;
    for ch in "tutyrustwfzhmnxhgj".chars() {
        snap = host.process_key(sid, KeyAction::Char { ch }, false);
    }
    let top1 = &snap.unwrap().candidates[0].text;
    assert!(top1 == "我用 Rust 写虎码整句" || top1 == "我用 rust 写虎码整句", "got {top1}");

    let reloaded = AsyncEngineHost::from_dirs(repo_data_dir(), Some(user_dir.path.clone())).unwrap();
    assert_eq!(reloaded.engine().enabled_packs(), vec!["developer".to_string()]);
}
