#![forbid(unsafe_code)]

mod common;

use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::time::{Duration, Instant, SystemTime};

use common::{repo_data_dir, TempDirGuard};
use tiger_core::filter::{apply_post_filters, simplified_to_traditional};
use tiger_core::{load_persisted_config, AsyncEngineHost, Engine, Session, SessionPool, MAX_ACTIVE_SESSIONS};
use tiger_types::{
    CandidateView, DecodeConfig, InputMode, KeyAction, SessionSnapshot, SpanDebug, SpanKind,
    UserSyncSnapshot,
};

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
        snap = session.handle_key(engine, if ch == ' ' { KeyAction::Space } else { KeyAction::Char { ch } });
    }
    snap
}

fn set_mtime(path: &Path, t: SystemTime) {
    let _ = fs::OpenOptions::new().write(true).open(path).and_then(|f| f.set_modified(t));
}

fn percentile_sorted(sorted: &[u64], pct: f64) -> u64 {
    if sorted.is_empty() { return 0; }
    let rank = ((pct / 100.0) * sorted.len() as f64).ceil() as usize;
    sorted[rank.saturating_sub(1).min(sorted.len() - 1)]
}

#[test]
fn gate_config_backward_compat_migration() {
    let legacy_json = r#"{"redundant3_penalty":2.1,"redundant4_penalty":2.7,"rare4_protection_bonus":0.9,"rank_penalty_beta":0.75,"cs_gate_2letter":3.5,"cs_gate_3letter":1.4,"cs_gate_4letter":0.8,"cs_bonus_5plus":0.65,"char_reward":1.7,"freeze_horizon_keys":10,"freeze_min_score_gap":1.5,"beam_width":64,"enable_1jian_stem2":true,"pangu_spacing":false,"english_typo_correct":false,"app_profile":"general"}"#;
    let m: DecodeConfig = serde_json::from_str(legacy_json).unwrap();
    let d = DecodeConfig::default();

    for (got, exp) in [(m.redundant3_penalty, 2.1), (m.redundant4_penalty, 2.7), (m.rare4_protection_bonus, 0.9), (m.user_learning_scale, d.user_learning_scale)] {
        assert!((got - exp).abs() < 1e-9);
    }
    assert_eq!((m.beam_width, m.pangu_spacing, m.config_version, d.config_version), (64, false, 1, 1));
    assert_eq!(
        (m.enable_post_filters, m.traditional_output, m.smart_punctuation, m.enable_user_learning, m.quick_symbol_auto_commit),
        (d.enable_post_filters, d.traditional_output, d.smart_punctuation, d.enable_user_learning, d.quick_symbol_auto_commit),
    );

    let tmp = TempDirGuard::new("gate_cfg_legacy");
    fs::write(tmp.0.join("config.json"), legacy_json).unwrap();
    let loaded = load_persisted_config(&tmp.0);
    assert_eq!((loaded.beam_width, loaded.pangu_spacing), (64, false));
}

#[test]
fn gate_compiled_only_android_bundle_loads_without_yaml() {
    let data_dir = repo_data_dir();
    assert!(data_dir.join("tigress.dict.yaml").is_file());
    let text_engine = Engine::load_text_only_for_compile(&data_dir).unwrap();
    let bundle_dir = TempDirGuard::new("gate_android_bundle");
    let compiled_path = bundle_dir.0.join("core.tigerdict");
    text_engine.compile_to_file(&compiled_path).unwrap();

    // 1. Slimmed v5 compiled-only bundle: ONLY core.tigerdict, ZERO .yaml/.tsv files on disk.
    for f in ["tigress.dict.yaml", "tiger.dict.yaml", "pinyin_lookup.tsv", "quick_symbols.tsv", "tiger_roots.tsv"] {
        assert!(!bundle_dir.0.join(f).exists());
    }
    let cfg = DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() };
    let assert_bundle_works = |eng: &Engine| -> String {
        let s = eng.stats();
        assert!(s.tiger_char_count > 50_000 && s.pinyin_entry_count > 0 && s.quick_symbol_count >= 700);
        let dec = type_sequence(eng, &mut Session::new(cfg.clone()), "attupgreviewvujggithubjzjxyc");
        assert!(dec.candidates.first().is_some_and(|c| c.text.contains("GitHub")));
        let rev = type_sequence(eng, &mut Session::new(cfg.clone()), "`nihao");
        assert!(rev.mode == InputMode::ReverseLookup && !rev.candidates.is_empty());
        assert!(!rev.candidates[0].comment.as_deref().unwrap_or("").is_empty());
        let root = eng.lookup_chars("虎", false);
        assert!(root.len() == 1 && !root[0].root_split.is_empty());
        root[0].root_split.clone()
    };

    let slim_engine = Engine::load_from_dir(&bundle_dir.0).unwrap();
    let ss = slim_engine.stats();
    let slim_root = assert_bundle_works(&slim_engine);

    // WASM / in-memory bytes path with empty TSVs + slim-to-slim recompile must preserve TGRCMP01.
    let compiled_bytes = fs::read(&compiled_path).unwrap();
    let bytes_engine = Engine::from_compiled_bytes(&compiled_bytes, "", "", "").unwrap();
    assert_eq!(bytes_engine.stats().pinyin_entry_count, ss.pinyin_entry_count);
    assert_eq!(bytes_engine.lookup_chars("虎", false)[0].root_split, slim_root);

    let recompiled_dir = TempDirGuard::new("gate_slim_recompile");
    slim_engine.compile_to_file(&recompiled_dir.0.join("core.tigerdict")).unwrap();
    let recompiled = Engine::load_from_dir(&recompiled_dir.0).unwrap();
    assert_eq!((recompiled.stats().pinyin_entry_count, recompiled.stats().quick_symbol_count), (ss.pinyin_entry_count, ss.quick_symbol_count));
    assert_eq!(recompiled.lookup_chars("虎", false)[0].root_split, slim_root);

    // Orphaned v4 user_dir/core.tigerdict is pruned when data_dir/core.tigerdict loads cleanly.
    let stale_user_dir = TempDirGuard::new("gate_stale_user_v4");
    let mut fake_v4 = compiled_bytes[..128].to_vec();
    fake_v4[8..12].copy_from_slice(&4u32.to_le_bytes());
    let stale_cache = stale_user_dir.0.join("core.tigerdict");
    fs::write(&stale_cache, &fake_v4).unwrap();
    let upgraded = Engine::load_from_dir_with_user_dir(&bundle_dir.0, Some(&stale_user_dir.0)).unwrap();
    assert_eq!(upgraded.stats().pinyin_entry_count, ss.pinyin_entry_count);
    assert!(!stale_cache.exists());

    // 2. Partial disk override keeps embedded roots.
    let partial_dir = TempDirGuard::new("gate_partial_override");
    fs::copy(&compiled_path, partial_dir.0.join("core.tigerdict")).unwrap();
    fs::write(partial_dir.0.join("pinyin_lookup.tsv"), "ni\t你\t100\nhao\t好\t100\n").unwrap();
    let partial = Engine::load_from_dir(&partial_dir.0).unwrap();
    assert_eq!(partial.stats().pinyin_entry_count, 2);
    assert_eq!(partial.lookup_chars("虎", false)[0].root_split, slim_root);

    // 2b. Same-byte-length in-place edit with older mtime invalidates companion_fingerprint.
    let same_len_dir = TempDirGuard::new("gate_same_len_override");
    let same_len_compiled = same_len_dir.0.join("core.tigerdict");
    fs::copy(&compiled_path, &same_len_compiled).unwrap();
    let older = fs::metadata(&same_len_compiled).and_then(|m| m.modified()).unwrap() - Duration::from_secs(60);
    for name in ["tiger_roots.tsv", "pinyin_lookup.tsv"] {
        let dst = same_len_dir.0.join(name);
        fs::copy(data_dir.join(name), &dst).unwrap();
        set_mtime(&dst, older);
    }
    let orig_qs = fs::read_to_string(data_dir.join("quick_symbols.tsv")).unwrap();
    let edited_qs = orig_qs.replacen(";a\t！", ";a\t？", 1);
    assert!(orig_qs.contains(";a\t！") && edited_qs.len() == orig_qs.len());
    let qs_dst = same_len_dir.0.join("quick_symbols.tsv");
    fs::write(&qs_dst, &edited_qs).unwrap();
    set_mtime(&qs_dst, older);
    let same_len = Engine::load_from_dir(&same_len_dir.0).unwrap();
    assert_eq!(type_sequence(&same_len, &mut Session::new(cfg.clone()), ";a").committed.as_deref(), Some("？"));
    assert_eq!(same_len.lookup_chars("虎", false)[0].root_split, slim_root);

    // 3. Full companion TSV copy with newer mtime + subsequent override without YAML sources.
    let fresh = fs::metadata(&compiled_path).and_then(|m| m.modified()).unwrap() + Duration::from_secs(60);
    for name in ["pinyin_lookup.tsv", "quick_symbols.tsv", "tiger_roots.tsv"] {
        let dst = bundle_dir.0.join(name);
        fs::copy(data_dir.join(name), &dst).unwrap();
        set_mtime(&dst, fresh);
    }
    assert_bundle_works(&Engine::load_from_dir(&bundle_dir.0).unwrap());

    fs::write(bundle_dir.0.join("pinyin_lookup.tsv"), "ni\t你\t100\nhao\t好\t100\n").unwrap();
    assert_eq!(Engine::load_from_dir(&bundle_dir.0).unwrap().stats().pinyin_entry_count, 2);
}

#[test]
fn gate_compiled_tigerdict_mmap_roundtrip() {
    let data_dir = repo_data_dir();
    assert!(data_dir.join("tigress.dict.yaml").is_file());
    let src_dir = TempDirGuard::new("gate_text_src");
    for name in ["tigress.dict.yaml", "tigress_ci.dict.yaml", "en_lexicon.tsv", "zh_lm.tsv", "pinyin_lookup.tsv", "quick_symbols.tsv", "tiger_roots.tsv"] {
        if data_dir.join(name).is_file() {
            fs::copy(data_dir.join(name), src_dir.0.join(name)).unwrap();
        }
    }
    let text_engine = Engine::load_from_dir(&src_dir.0).unwrap();
    let ts = text_engine.stats();
    let temp_dir = TempDirGuard::new("gate_mmap");
    let cs = text_engine.compile_to_file(&temp_dir.0.join("core.tigerdict")).unwrap();
    assert!(cs.file_bytes > 28);
    assert_eq!((cs.tiger_chars, cs.en_words, cs.zh_bigrams, cs.zh_trigrams, cs.zh_phrases), (ts.tiger_char_count, ts.en_word_count, ts.zh_bigram_count, ts.zh_trigram_count, ts.zh_phrase_count));

    let mmap_engine = Engine::load_from_dir(&temp_dir.0).unwrap();
    let ms = mmap_engine.stats();
    assert_eq!((ms.tiger_char_count, ms.tiger_code_entries, ms.en_word_count, ms.zh_bigram_count, ms.zh_trigram_count, ms.zh_phrase_count), (ts.tiger_char_count, ts.tiger_code_entries, ts.en_word_count, ts.zh_bigram_count, ts.zh_trigram_count, ts.zh_phrase_count));

    let cfg = DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() };
    let keys = "attupgreviewvujggithubjzjxyc";
    let (s_text, s_mmap) = (type_sequence(&text_engine, &mut Session::new(cfg.clone()), keys), type_sequence(&mmap_engine, &mut Session::new(cfg), keys));
    let top5 = |s: &SessionSnapshot| s.candidates.iter().take(5).map(|c| c.text.clone()).collect::<Vec<_>>();
    assert!(!s_text.candidates.is_empty() && top5(&s_mmap) == top5(&s_text));
}

#[test]
fn gate_session_pool_lru_secure_input_and_sync_context() {
    let engine = gate_engine();
    let mut pool = SessionPool::new();
    let cfg = DecodeConfig::default();

    let ids: Vec<u64> = (0..(MAX_ACTIVE_SESSIONS + 5)).map(|_| pool.create_session(cfg.clone())).collect();
    assert_eq!(pool.active_session_count(), MAX_ACTIVE_SESSIONS);
    assert!(ids[..5].iter().all(|&id| pool.get_session(id).is_none()));
    let active_id = *ids.last().unwrap();
    assert!(pool.get_session(active_id).is_some());

    pool.process_key(&engine, active_id, KeyAction::Char { ch: 'w' }, false).unwrap();
    let before = pool.process_key(&engine, active_id, KeyAction::Char { ch: 'f' }, false).unwrap();
    assert!(before.raw_display == "wf" && before.committed_history.is_empty());

    for act in [KeyAction::Char { ch: 'j' }, KeyAction::Space, KeyAction::Backspace] {
        let snap = pool.process_key(&engine, active_id, act, true).unwrap();
        assert!(snap.committed.is_none() && snap.raw_display.is_empty() && snap.committed_history.is_empty());
    }
    let after = pool.get_session(active_id).unwrap().snapshot(&engine);
    assert_eq!((after.raw_display, after.committed_history, engine.user_store_summary().habit_count), (before.raw_display, before.committed_history, 0));

    assert!(pool.sync_context(active_id, "前面已经有测试"));
    let synced = pool.process_key(&engine, active_id, KeyAction::Char { ch: 'm' }, false).unwrap();
    assert_eq!((synced.committed_history.as_str(), synced.raw_display.as_str()), ("前面已经有测试", "wfm"));

    let live_sid = pool.create_session(cfg);
    let score_jin = |pool: &mut SessionPool| {
        pool.process_key(&engine, live_sid, KeyAction::Char { ch: 'j' }, false).unwrap();
        pool.process_key(&engine, live_sid, KeyAction::Char { ch: 'r' }, false).unwrap()
            .candidates.iter().find(|c| c.text == "仅").unwrap().score
    };
    let base_score = score_jin(&mut pool);
    assert!(pool.ingest_live_context_text("仅此一次 TigerMixedIme_v2") >= 2 && pool.live_entity_count() >= 2);
    pool.get_session_mut(live_sid).unwrap().reset(true, &engine);
    assert!(score_jin(&mut pool) >= base_score);
}

#[test]
fn gate_post_decode_traditional_filter_and_dedup() {
    let engine = gate_engine();
    let cfg = |trad| DecodeConfig { enable_user_learning: false, enable_post_filters: true, traditional_output: trad, ..DecodeConfig::default() };
    let snap_simp = type_sequence(&engine, &mut Session::new(cfg(false)), "wfmnkosp");
    let trad_cfg = cfg(true);
    let snap_trad = type_sequence(&engine, &mut Session::new(trad_cfg.clone()), "wfmnkosp");

    assert_eq!((snap_simp.candidates[0].text.as_str(), snap_trad.candidates[0].text.as_str()), ("写码测试", "寫碼測試"));
    assert_eq!(snap_trad.candidates[0].text, simplified_to_traditional(&snap_simp.candidates[0].text));
    assert_eq!(snap_trad.preedit_segments.iter().map(|s| s.display.as_str()).collect::<Vec<_>>(), vec!["wf", "mn", "ko", "sp"]);
    assert_eq!(snap_trad.candidates[0].spans.iter().map(|s| s.surface.as_str()).collect::<String>(), "写码测试");
    assert!(snap_trad.candidates.windows(2).all(|p| p[0].score >= p[1].score - 1e-9));
    let mut seen = HashSet::new();
    assert!(snap_trad.candidates.iter().all(|c| seen.insert(c.text.clone())));

    let mk = |text: &str, score: f64| CandidateView {
        text: text.into(), score, confidence: 0.5, comment: None, consumed_keys: 2,
        diff_ranges: Vec::new(), amend_span_index: None, is_regime_fallback: false, genuine_score: None, is_synthetic_draft: false,
        spans: vec![SpanDebug {
            raw_code: "wf".into(), surface: text.into(), kind: SpanKind::Primary2, dict_rank: 1,
            lm_score: score, tier_delta: 0.0, rank_penalty: 0.0, cs_delta: 0.0, user_delta: 0.0,
            annotation: None, total_span_score: score,
        }],
    };
    let deduped = apply_post_filters(vec![mk("写码", -1.0), mk("寫碼", -2.5), mk("测试", -3.0)], &trad_cfg);
    assert!(deduped.len() == 2 && deduped[0].text == "寫碼" && (deduped[0].score + 1.0).abs() < 1e-9 && deduped[1].text == "測試");
}

#[test]
fn gate_paired_negative_feedback_and_tigersync() {
    let engine_a = gate_engine();
    let mut sess = Session::new(DecodeConfig { enable_user_learning: true, ..DecodeConfig::default() });
    let first = type_sequence(&engine_a, &mut sess, "wfgithub ");
    assert_eq!(first.committed.as_deref(), Some("写 GitHub"));
    for _ in 0..first.committed_history.chars().count() { sess.handle_key(&engine_a, KeyAction::Backspace); }
    assert!(sess.snapshot(&engine_a).committed_history.is_empty());

    for ch in "wf'github'".chars() { sess.handle_key(&engine_a, KeyAction::Char { ch }); }
    assert_eq!(sess.handle_key(&engine_a, KeyAction::Space).committed.as_deref(), Some("写 github"));

    let snap_a = engine_a.export_sync_snapshot();
    assert!(snap_a.negative_feedback.iter().any(|nf| nf.raw_code == "github" && nf.rejected_surface == "GitHub" && nf.preferred_surface == "github" && nf.count >= 1));
    let decoded: UserSyncSnapshot = serde_json::from_str(&serde_json::to_string(&snap_a).unwrap()).unwrap();
    assert_eq!(decoded, snap_a);

    let engine_b = gate_engine();
    let rep = engine_b.import_sync_snapshot(&decoded).unwrap();
    assert!(rep.habits_merged > 0 && rep.negative_feedback_merged > 0);

    engine_b.clear_user_habits(false, false).unwrap();
    let cleared = engine_b.export_sync_snapshot();
    assert!(cleared.cleared_before_epoch > 0 && cleared.habits.is_empty() && cleared.negative_feedback.is_empty());

    let mut stale = decoded;
    let ts = cleared.cleared_before_epoch.saturating_sub(60);
    stale.habits.iter_mut().for_each(|h| h.updated_at = ts);
    stale.bigrams.iter_mut().for_each(|b| b.updated_at = ts);
    stale.negative_feedback.iter_mut().for_each(|nf| nf.updated_at = ts);
    let stale_rep = engine_b.import_sync_snapshot(&stale).unwrap();
    let after = engine_b.export_sync_snapshot();
    assert_eq!((stale_rep.habits_merged, stale_rep.negative_feedback_merged), (0, 0));
    assert!(after.habits.is_empty() && after.negative_feedback.is_empty());
}

#[test]
fn gate_keystroke_latency_budget() {
    let user_dir = TempDirGuard::new("gate_latency_user");
    let engine = Engine::load_from_dir_with_user_dir(&repo_data_dir(), Some(&user_dir.0)).unwrap();
    let mut session = Session::new(DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() });
    let keys = "tupgjanggtmacosyftyrustflsrzhhmnyjvjukg";
    assert!(keys.len() >= 20);

    let mut lat_us = Vec::with_capacity(keys.len());
    let mut last = None;
    for ch in keys.chars() {
        let t0 = Instant::now();
        let snap = session.handle_key(&engine, KeyAction::Char { ch });
        lat_us.push((t0.elapsed().as_micros() as u64).max(snap.decode_us));
        last = Some(snap);
    }
    lat_us.sort_unstable();
    let (p50, p95, p99) = (percentile_sorted(&lat_us, 50.0), percentile_sorted(&lat_us, 95.0), percentile_sorted(&lat_us, 99.0));
    println!("gate_keystroke_latency_budget ({} keys): p50={p50} us, p95={p95} us, p99={p99} us", keys.len());
    assert!(!last.unwrap().candidates.is_empty() && p99 < 50_000, "p99 {p99} us exceeded 50_000 us");
}

#[test]
fn gate_developer_pack_discovery_hot_toggle_and_async_host_sync() {
    let user_dir = TempDirGuard::new("gate_packs_user");
    let host = AsyncEngineHost::from_dirs(repo_data_dir(), Some(user_dir.0.clone())).unwrap();
    let packs = host.engine().list_packs();
    let dev = packs.iter().find(|p| p.id == "developer").unwrap();
    assert!(!dev.enabled && dev.en_word_count >= 1030 && dev.zh_phrase_count >= 76);

    let mut cfg = host.default_config();
    cfg.enabled_packs = vec!["developer".into()];
    host.update_default_config(cfg).unwrap();
    assert_eq!(host.engine().enabled_packs(), vec!["developer"]);

    let sid = host.create_session_default();
    let snap = "tutyrustwfzhmnxhgj".chars().filter_map(|ch| host.process_key(sid, KeyAction::Char { ch }, false)).last().unwrap();
    assert!(matches!(snap.candidates[0].text.as_str(), "我用 Rust 写虎码整句" | "我用 rust 写虎码整句"), "got {}", snap.candidates[0].text);

    let reloaded = AsyncEngineHost::from_dirs(repo_data_dir(), Some(user_dir.0.clone())).unwrap();
    assert_eq!(reloaded.engine().enabled_packs(), vec!["developer"]);
}
