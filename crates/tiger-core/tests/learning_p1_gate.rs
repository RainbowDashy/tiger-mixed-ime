#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use tiger_core::{
    AmendCorrection, AsyncEngineHost, Engine, FastPhraseTable, LearningWriteGate, ModelSelection,
    Session,
};
use tiger_store::{CommitSpanRecord, DraftWriteMode, UserStore, MOHU_ZRM_CODE_PREFIX};
use tiger_types::{
    CandidateOverrideKind, DecodeConfig, InputScheme, KeyAction, LearningPrivacyMode,
    SessionSnapshot, SpanDebug, SpanKind, UserSyncHabit, UserSyncPersonalEntity,
};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path = std::env::temp_dir().join(format!(
            "tiger_p1_gate_{prefix}_{}_{nanos}_{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn type_keys(session: &mut Session, engine: &Engine, keys: &str) -> SessionSnapshot {
    let mut snap = session.snapshot(engine);
    for ch in keys.chars() {
        snap = session.handle_key(engine, KeyAction::Char { ch });
    }
    snap
}

fn repo_data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data")
}

const SYNTH_TIGER_YAML: &str = "\
---
columns:
  - text
  - weight
  - code
  - stem
...
你\t2000000\tjx\n您\t800000\tjxyh\n代\t249263\tjp\n码\t19839\tmn\n测\t42054\tko\n试\t72771\tsp\n\
人\t2289348\tj\tjr\n仅\t92355\tjr\n今\t500000\tjr\n巾\t40000\tjr\n进\t30000\tjr\n\
我\t2302420\tt\ttu\n写\t109315\twf\n";

const SYNTH_MOHU_YAML: &str = "\
---
columns:
  - text
  - weight
  - code
...
请\t900000\tqyyc\n晴\t200000\tqyoq\n清\t400000\tqysd\n跟\t800000\tgfzg\n打\t900000\tdasd\n\
代\t900000\tdadr\n码\t900000\tmass\n马\t800000\tmaaa\n标\t800000\tbcms\n表\t900000\tbcfe\n\
我\t950000\twopd\n给\t900000\tgejs\n今\t900000\tjbri\n天\t900000\ttmhd\n\
车\t1000\tcecg\n车\t1\tjuab\n具\t800000\tjuba\n体\t800000\ttidr\n\
饕\t50000\ttctu\n";

const SYNTH_LM_TSV: &str = "\
U\t你\t-3.0\nU\t您\t-4.5\nU\t代\t-4.0\nU\t码\t-4.0\nU\t测\t-4.2\nU\t试\t-4.2\n\
U\t人\t-3.2\nU\t仅\t-4.8\nU\t今\t-3.6\nU\t巾\t-6.5\nU\t进\t-4.2\nU\t我\t-2.8\nU\t写\t-4.2\n\
U\t请\t-3.2\nU\t晴\t-5.8\nU\t清\t-4.5\nU\t跟\t-3.8\nU\t打\t-3.5\nU\t马\t-4.0\nU\t标\t-4.2\nU\t表\t-4.0\n\
U\t给\t-3.4\nU\t天\t-3.5\nU\t车\t-4.0\nU\t具\t-6.5\nU\t体\t-4.0\nU\t饕\t-9.0\n\
B\t代码\t-0.9\nB\t测试\t-0.9\nB\t请跟\t-2.0\nB\t跟打\t-1.6\nB\t码表\t-1.2\nB\t具体\t-4.0\nB\t今天\t-1.3\n\
W\t代码\t2.2\nW\t测试\t2.2\nW\t跟打\t2.0\nW\t码表\t2.4\nW\t今天\t2.5\n";

fn dual_scheme_engine() -> Engine {
    Engine::from_parts(SYNTH_TIGER_YAML, "rust\tRust\t-7.5\t1\n", SYNTH_LM_TSV)
        .unwrap()
        .with_mohu_zrm_yaml(SYNTH_MOHU_YAML)
        .unwrap()
}

/// P1-3: Dual-point Hide interception (pre-Stage-2 + post-FastPhrase/pre-OpenCC), MohuZrm global
/// wildcard Hide (`*`), two-stage Pin-at-N placement without displacing other Pins, Pin overriding
/// FastPhrase, un-recalled Pin synthesis with valid `SpanDebug` + preedit update, and Pin lifting Hide.
#[test]
fn p1_3_pin_hide_dual_point_interception_fastphrase_override_and_synthesis() {
    let mut eng = dual_scheme_engine();
    eng.set_fast_phrases_for_scheme(
        InputScheme::Tiger,
        FastPhraseTable::from_tsv_for_scheme("jpmn\t快词代码\n", InputScheme::Tiger),
    );
    eng.set_fast_phrases_for_scheme(
        InputScheme::MohuZrm,
        FastPhraseTable::from_tsv_for_scheme("mabc\t快词码表\n", InputScheme::MohuZrm),
    );

    let cfg_tiger = DecodeConfig {
        input_scheme: InputScheme::Tiger,
        enable_user_learning: true,
        enable_fast_phrases: true,
        ..DecodeConfig::default()
    };
    let mut sess = Session::new(cfg_tiger.clone());

    // Baseline: built-in FastPhrase is present on Tiger `jpmn`.
    let base = type_keys(&mut sess, &eng, "jpmn");
    assert!(
        base.candidates.iter().any(|c| c.text == "快词代码"),
        "expected FastPhrase '快词代码' before Hide"
    );

    // 1. Hide overrides built-in FastPhrase (post-FastPhrase interception).
    eng.hide_candidate(InputScheme::Tiger, Some("jpmn"), "快词代码").unwrap();
    sess.reset(true, &eng);
    let after_hide_fp = type_keys(&mut sess, &eng, "jpmn");
    assert!(
        after_hide_fp.candidates.iter().all(|c| c.text != "快词代码"),
        "Hide must override built-in FastPhrase"
    );

    // 2. Pin-at-N overrides FastPhrase & places multiple Pins at target slots without displacing
    //    each other, including synthesizing an un-recalled OOV candidate with valid SpanDebug.
    eng.unhide_candidate(InputScheme::Tiger, Some("jpmn"), "快词代码").unwrap();
    eng.pin_candidate_at(InputScheme::Tiger, "jpmn", "合成固顶", 1).unwrap();
    eng.pin_candidate_at(InputScheme::Tiger, "jpmn", "代码", 3).unwrap();
    // Colliding slot #1 must slide cleanly to slot #2 without displacing slot #1 or slot #3!
    eng.pin_candidate_at(InputScheme::Tiger, "jpmn", "次位固顶", 1).unwrap();

    sess.reset(true, &eng);
    let pinned = type_keys(&mut sess, &eng, "jpmn");
    // Most recent Pin on colliding slot #1 ("次位固顶") takes slot #1, sliding earlier slot #1 ("合成固顶")
    // cleanly to slot #2 without displacing slot #3 ("代码").
    assert_eq!(pinned.candidates[0].text, "次位固顶", "most recent colliding Pin #1 must take slot #1");
    assert!(!pinned.candidates[0].spans.is_empty(), "synthesized Pin must carry valid SpanDebug");
    assert_eq!(pinned.candidates[0].consumed_keys, 4);
    assert_eq!(
        pinned.preedit_segments.iter().map(|s| s.display.as_str()).collect::<Vec<_>>(),
        vec!["jpmn"],
        "preedit segments must rebuild to match new #1 span segmentation when Pin changes #1"
    );
    assert_eq!(pinned.candidates[1].text, "合成固顶", "earlier slot #1 Pin slides cleanly to #2");
    assert!(!pinned.candidates[1].spans.is_empty(), "slid synthesized Pin must carry valid SpanDebug");
    assert_eq!(pinned.candidates[2].text, "代码", "Pin #3 must remain undisturbed at slot #3");

    // 3. Pinning a hidden candidate explicitly lifts the Hide.
    eng.hide_candidate(InputScheme::Tiger, Some("jpmn"), "代码").unwrap();
    sess.reset(true, &eng);
    let hidden_dm = type_keys(&mut sess, &eng, "jpmn");
    assert!(hidden_dm.candidates.iter().all(|c| c.text != "代码"));
    eng.pin_candidate_at(InputScheme::Tiger, "jpmn", "代码", 1).unwrap();
    sess.reset(true, &eng);
    let lifted = type_keys(&mut sess, &eng, "jpmn");
    assert_eq!(lifted.candidates[0].text, "代码", "explicit Pin must lift prior Hide");

    // 4. Wildcard Hide rules: forbidden on Tiger & forbidden for single chars on MohuZrm;
    //    allowed on MohuZrm multi-char phrases, overriding FastPhrase AND filtering sub-phrases in sentences!
    assert!(eng.hide_candidate(InputScheme::Tiger, None, "代码").is_err());
    assert!(eng.hide_candidate(InputScheme::Tiger, Some("*"), "代码").is_err());
    assert!(eng.hide_candidate(InputScheme::MohuZrm, Some("*"), "请").is_err());
    assert!(eng.hide_candidate(InputScheme::MohuZrm, None, "请").is_err());

    let cfg_mohu = DecodeConfig {
        input_scheme: InputScheme::MohuZrm,
        enable_user_learning: true,
        enable_fast_phrases: true,
        ..DecodeConfig::default()
    };
    let mut msess = Session::new(cfg_mohu);
    let m_fp_base = type_keys(&mut msess, &eng, "mabc");
    assert!(m_fp_base.candidates.iter().any(|c| c.text == "快词码表"));
    eng.hide_candidate(InputScheme::MohuZrm, Some("mabc"), "快词码表").unwrap();
    msess.reset(true, &eng);
    let m_fp_after = type_keys(&mut msess, &eng, "mabc");
    assert!(m_fp_after.candidates.iter().all(|c| c.text != "快词码表"), "MohuZrm exact Hide overrides FastPhrase");

    msess.reset(true, &eng);
    let m_base = type_keys(&mut msess, &eng, "qygfda");
    assert!(m_base.candidates.iter().any(|c| c.text == "请跟打"));

    eng.hide_candidate(InputScheme::MohuZrm, None, "请跟打").unwrap();
    msess.reset(true, &eng);
    let m_after = type_keys(&mut msess, &eng, "qygfda");
    assert!(m_after.candidates.iter().all(|c| c.text != "请跟打"), "MohuZrm global wildcard Hide removes standalone match");

    // Sentence containing hidden multi-char phrase ("我给请跟打") must also be suppressed by global wildcard Hide!
    msess.reset(true, &eng);
    let m_sent = type_keys(&mut msess, &eng, "wogeqygfda");
    assert!(
        m_sent.candidates.iter().all(|c| !c.text.contains("请跟打")),
        "MohuZrm global wildcard Hide must suppress hidden phrase inside longer sentences, got {:?}",
        m_sent.candidates.iter().map(|c| &c.text).collect::<Vec<_>>()
    );
}

/// P1-3: Hide never-resurrect iron rule across `LearningWriteGate`, `UserStore`, and `.tigersync` v5,
/// plus `.tigersync` v5 LWW tombstones & SQLite cold-reopen persistence.
#[test]
fn p1_3_hide_never_resurrect_across_gate_and_sync_v5_tombstones() {
    let dir_a = TempDirGuard::new("sync_a");
    let dir_b = TempDirGuard::new("sync_b");
    let db_a = dir_a.0.join("user_habits.db");
    let db_b = dir_b.0.join("user_habits.db");

    // 1. Seed all learning tables for ("mohu_zrm:qygfda", "请跟打") on Device A, then Hide it.
    {
        let mut eng_a = dual_scheme_engine();
        eng_a.reopen_user_store(Some(&dir_a.0)).unwrap();
        let store_a = eng_a.user_store();
        let key = format!("{MOHU_ZRM_CODE_PREFIX}qygfda");
        store_a.record_personal_entity(&key, "请跟打", Some(4.0));
        store_a.record_draft_or_promote_with_half_life_ticks(&key, "请跟打", Some(3.0), 10_000);
        store_a.record_paired_correction(&key, "清跟打", "请跟打");
        store_a.record_commit(
            &[CommitSpanRecord {
                prev_char: None,
                raw_code: key.clone(),
                surface: "请跟打".into(),
                beaten_top1_surface: Some("清跟打".into()),
                is_active_override: true,
                is_modality_or_case_override: false,
                is_standalone_single_cjk: false,
                margin_jump_nats: Some(2.0),
            }],
            "请跟打",
        );
        assert!(!store_a.lookup_personal_entities_with_half_life_ticks(&key, 10_000).is_empty());

        // Hide purges residual learning rows immediately.
        eng_a.hide_candidate(InputScheme::MohuZrm, Some("qygfda"), "请跟打").unwrap();
        assert!(store_a.is_candidate_hidden(InputScheme::MohuZrm, "qygfda", "请跟打"));
        assert!(store_a.lookup_personal_entities_with_half_life_ticks(&key, 10_000).is_empty());
        assert!(store_a.lookup_draft_phrases(&key).is_empty());

        // Attempt resurrection through every LearningWriteGate pathway: all MUST be blocked!
        let gate = LearningWriteGate::for_engine(
            &eng_a,
            InputScheme::MohuZrm,
            None,
            LearningPrivacyMode::ReadWrite,
            10_000,
        );
        let dummy_spans = vec![
            SpanDebug { raw_code: "qy".into(), surface: "请".into(), kind: SpanKind::Primary2, dict_rank: 1, lm_score: -3.0, tier_delta: 0.0, rank_penalty: 0.0, cs_delta: 0.0, user_delta: 0.0, annotation: None, total_span_score: -3.0 },
            SpanDebug { raw_code: "gf".into(), surface: "跟".into(), kind: SpanKind::Primary2, dict_rank: 1, lm_score: -3.0, tier_delta: 0.0, rank_penalty: 0.0, cs_delta: 0.0, user_delta: 0.0, annotation: None, total_span_score: -3.0 },
            SpanDebug { raw_code: "da".into(), surface: "打".into(), kind: SpanKind::Primary2, dict_rank: 1, lm_score: -3.0, tier_delta: 0.0, rank_penalty: 0.0, cs_delta: 0.0, user_delta: 0.0, annotation: None, total_span_score: -3.0 },
        ];
        assert!(
            gate.plan_diverging_slice("qygfda", "清跟打", "请跟打", Some(&dummy_spans), Some(3.0), 0, true, true, false).is_empty(),
            "LearningWriteGate::plan_diverging_slice must block hidden surface"
        );
        assert!(
            gate.plan_paired_correction_only("qygfda", "清跟打", "请跟打").is_empty(),
            "LearningWriteGate::plan_paired_correction_only must block hidden preferred surface"
        );
        assert!(
            gate.plan_draft_or_promote_with_rejections(
                "qygfda", "请跟打", &["清跟打"], &["清跟打"], Some(3.0), 0, DraftWriteMode::StageOrPromote,
            ).is_empty(),
            "LearningWriteGate::plan_draft_or_promote_with_rejections must block hidden surface"
        );
        let amend = AmendCorrection {
            scheme: InputScheme::MohuZrm,
            bare_code: "qygfda".into(),
            rejected_surface: "清跟打".into(),
            preferred_surface: "请跟打".into(),
            span_range: 0..3,
            score_gap: Some(3.0),
            regime_tag: 0,
            aux_len: 1,
            left_cjk: None,
        };
        assert!(
            gate.record_amend_correction(&amend, &dummy_spans, 1).is_empty(),
            "LearningWriteGate::record_amend_correction must block hidden preferred surface"
        );

        // Even direct UserStore writes must enforce defense-in-depth Hide never-resurrect!
        assert!(store_a.record_personal_entity(&key, "请跟打", Some(5.0)).is_empty());
        assert!(store_a.record_paired_correction(&key, "清跟打", "请跟打").is_empty());
        store_a.flush_checked().unwrap();
    }

    // 2. Cold-reopen Device A from SQLite: Hide persists, and sync import carrying learning rows
    //    for "请跟打" MUST NOT resurrect it!
    let store_a = UserStore::open(&db_a).unwrap();
    assert!(store_a.is_candidate_hidden(InputScheme::MohuZrm, "qygfda", "请跟打"));
    let mut foreign_snap = store_a.export_sync_snapshot();
    assert_eq!(foreign_snap.version, 5);
    assert!(foreign_snap.candidate_overrides.iter().any(|o| o.surface == "请跟打" && o.op_kind == 2));

    let future_ts = foreign_snap.exported_at_secs + 100;
    foreign_snap.personal_entities.push(UserSyncPersonalEntity {
        raw_code: format!("{MOHU_ZRM_CODE_PREFIX}qygfda"),
        surface: "请跟打".into(),
        effective_weight: 5.0,
        confirmations: 5,
        updated_at: future_ts,
        write_gen: 999,
        orig_weight: Some(5.0),
    });
    foreign_snap.habits.push(UserSyncHabit {
        raw_code: format!("{MOHU_ZRM_CODE_PREFIX}qygfda"),
        context_prev: String::new(),
        surface: "请跟打".into(),
        pos_hits: 5,
        locked_hits: 0,
        neg_hits: 0,
        updated_at: future_ts,
        effective_weight: Some(3.0),
        write_gen: 999,
        orig_weight: Some(3.0),
    });
    store_a.import_sync_snapshot(&foreign_snap).unwrap();
    let key = format!("{MOHU_ZRM_CODE_PREFIX}qygfda");
    assert!(
        store_a.lookup_personal_entities_with_half_life_ticks(&key, 10_000).is_empty(),
        "sync import must NEVER resurrect a hidden personal_entity"
    );

    // 3. Cross-device `.tigersync` v5 tombstone convergence:
    //    Device A pins + hides -> syncs to Device B -> Device A unpins + unhides (creating tombstones)
    //    -> syncs to Device B -> Device B removes both -> re-importing OLD snapshot does NOT resurrect!
    store_a.pin_candidate_at(InputScheme::Tiger, "jpmn", "代码", 2).unwrap();
    let snap_v1 = store_a.export_sync_snapshot();
    let store_b = UserStore::open(&db_b).unwrap();
    let rep1 = store_b.import_sync_snapshot(&snap_v1).unwrap();
    assert!(rep1.candidate_overrides_merged >= 2);
    assert!(store_b.is_candidate_pinned(InputScheme::Tiger, "jpmn", "代码"));
    assert!(store_b.is_candidate_hidden(InputScheme::MohuZrm, "qygfda", "请跟打"));

    assert!(store_a.unpin_candidate(InputScheme::Tiger, "jpmn", "代码").unwrap());
    assert!(store_a.unhide_candidate(InputScheme::MohuZrm, Some("qygfda"), "请跟打").unwrap());
    let snap_tomb = store_a.export_sync_snapshot();
    assert!(snap_tomb.candidate_overrides.iter().any(|o| o.surface == "代码" && o.op_kind == 0));
    assert!(snap_tomb.candidate_overrides.iter().any(|o| o.surface == "请跟打" && o.op_kind == 0));

    store_b.import_sync_snapshot(&snap_tomb).unwrap();
    assert!(!store_b.is_candidate_pinned(InputScheme::Tiger, "jpmn", "代码"));
    assert!(!store_b.is_candidate_hidden(InputScheme::MohuZrm, "qygfda", "请跟打"));

    // Re-importing stale snap_v1 must NOT resurrect tombstoned Pin or Hide!
    store_b.import_sync_snapshot(&snap_v1).unwrap();
    assert!(!store_b.is_candidate_pinned(InputScheme::Tiger, "jpmn", "代码"));
    assert!(!store_b.is_candidate_hidden(InputScheme::MohuZrm, "qygfda", "请跟打"));
    store_b.flush_checked().unwrap();

    // Cold-reopen Device B confirms tombstones persisted to SQLite!
    drop(store_b);
    let store_b2 = UserStore::open(&db_b).unwrap();
    store_b2.import_sync_snapshot(&snap_v1).unwrap();
    assert!(!store_b2.is_candidate_pinned(InputScheme::Tiger, "jpmn", "代码"));
    assert!(!store_b2.is_candidate_hidden(InputScheme::MohuZrm, "qygfda", "请跟打"));
}

/// P1-3: S/T consistency (`traditional_to_simplified` surface normalization) on `Engine` & `AsyncEngineHost`.
#[test]
fn p1_3_simplified_traditional_consistency_and_async_host_api() {
    let eng = Arc::new(dual_scheme_engine());
    let host = AsyncEngineHost::new(Arc::clone(&eng));

    // Pin using Traditional "測試" -> stored canonically as Simplified "测试".
    let pinned = host.pin_candidate_at(InputScheme::Tiger, "jpmn", "測試", 1).unwrap();
    assert_eq!(pinned.surface, "测试");
    assert_eq!(pinned.kind, CandidateOverrideKind::Pin);
    assert_eq!(pinned.pin_slot, 1);

    // Hide using Traditional "代碼" -> stored canonically as Simplified "代码".
    let hidden = host.hide_candidate(InputScheme::Tiger, Some("jpmn"), "代碼").unwrap();
    assert_eq!(hidden.surface, "代码");
    assert_eq!(hidden.kind, CandidateOverrideKind::Hide);
    assert_eq!(host.list_candidate_overrides(Some(InputScheme::Tiger)).len(), 2);

    // Verify in Simplified mode (traditional_output = false).
    let sid_s = host.create_session(DecodeConfig {
        input_scheme: InputScheme::Tiger,
        traditional_output: false,
        ..DecodeConfig::default()
    });
    let mut snap_s = None;
    for ch in "jpmn".chars() {
        snap_s = host.process_key(sid_s, KeyAction::Char { ch }, false);
    }
    let snap_s = snap_s.unwrap();
    assert_eq!(snap_s.candidates[0].text, "测试");
    assert!(snap_s.candidates.iter().all(|c| c.text != "代码"));

    // Verify in Traditional mode (traditional_output = true): Pin renders as "測試", Hide hides "代碼"!
    let sid_t = host.create_session(DecodeConfig {
        input_scheme: InputScheme::Tiger,
        traditional_output: true,
        ..DecodeConfig::default()
    });
    let mut snap_t = None;
    for ch in "jpmn".chars() {
        snap_t = host.process_key(sid_t, KeyAction::Char { ch }, false);
    }
    let snap_t = snap_t.unwrap();
    assert_eq!(snap_t.candidates[0].text, "測試", "Pin stored in Simplified must render in Traditional mode");
    assert!(
        snap_t.candidates.iter().all(|c| c.text != "代碼"),
        "Hide stored in Simplified must also hide '代碼' in Traditional mode"
    );

    // Unpin & unhide using Traditional inputs removes canonical Simplified overrides cleanly.
    assert!(host.unpin_candidate(InputScheme::Tiger, "jpmn", "測試").unwrap());
    assert!(host.unhide_candidate(InputScheme::Tiger, Some("jpmn"), "代碼").unwrap());
    assert!(host.list_candidate_overrides(None).is_empty());

    // After unhide, "代碼" reappears immediately on the live session without stale cache!
    let refreshed_t = host.snapshot(sid_t).unwrap();
    assert!(refreshed_t.candidates.iter().any(|c| c.text == "代碼"));
}

/// P1-4a: Three-gate lattice admission rescue:
/// - Gate 1: confirmed (`!is_draft`) entity aligns through `cruise_only_prefix` (preserving `Tiger jx:您` rejection)
/// - Gate 2: `slot_caps` rescue scans past `scan_limit` & survives `take_limit` without evicting regular slots
/// - Gate 3: rescued single chars are exempt from `edge_node_limit` `dict_rank` throttling (full & `fast_preedit`).
#[test]
fn p1_4a_three_gate_lattice_rescue_and_jx_nin_guard() {
    // Gate 1: MohuZrm `车` has `cecg` (w=900000) and rare reading `juab` (w=1 -> cruise_only_prefix).
    let eng = dual_scheme_engine();
    let cfg_mohu = DecodeConfig {
        input_scheme: InputScheme::MohuZrm,
        enable_user_learning: true,
        enable_fast_phrases: false,
        ..DecodeConfig::default()
    };
    let mut sess = Session::new(cfg_mohu);

    // Before learning (and as 1-hit unconfirmed draft), `juti` MUST NOT surface `车体` via cruise_only_prefix.
    let key_juti = format!("{MOHU_ZRM_CODE_PREFIX}juti");
    eng.user_store()
        .record_draft_or_promote_with_half_life_ticks(&key_juti, "车体", Some(4.0), 10_000);
    let snap_draft = type_keys(&mut sess, &eng, "juti");
    assert!(
        snap_draft.candidates.iter().all(|c| c.text != "车体"),
        "1-hit unconfirmed draft must NOT bypass cruise_only_prefix"
    );

    // Once confirmed (2nd hit -> `!is_draft` personal_entity), Gate 1 aligns `车` through `cruise_only_prefix`!
    eng.user_store()
        .record_draft_or_promote_with_half_life_ticks(&key_juti, "车体", Some(8.5), 10_000);
    sess.reset(true, &eng);
    let snap_conf = type_keys(&mut sess, &eng, "juti");
    assert!(
        snap_conf.candidates.iter().any(|c| c.text == "车体"),
        "P1-4a Gate 1: confirmed personal entity must align through cruise_only_prefix, got {:?}",
        snap_conf.candidates.iter().take(5).map(|c| (&c.text, c.score)).collect::<Vec<_>>()
    );
    assert_eq!(
        snap_conf.candidates[0].text, "车体",
        "P1-4a Gate 1: confirmed personal entity with sufficient standalone jump must surface at #1"
    );

    // Gate 1 Iron Guard: Tiger `jx:您` MUST stay strictly rejected even if seeded as confirmed entity!
    eng.user_store().record_personal_entity("jxjpmn", "您代码", Some(6.0));
    eng.user_store().record_personal_entity("jxjpmn", "您代码", Some(6.0));
    let mut tsess = Session::new(DecodeConfig {
        input_scheme: InputScheme::Tiger,
        enable_user_learning: true,
        enable_fast_phrases: false,
        ..DecodeConfig::default()
    });
    let snap_jx = type_keys(&mut tsess, &eng, "jxjpmn");
    assert_eq!(
        snap_jx.candidates[0].text, "你代码",
        "Tiger `jx:您` must NEVER bypass nin_demotion / alignment rejection even as confirmed entity"
    );

    // Gate 2 & Gate 3: Build a 140-entry MohuZrm bucket on `ba` (exceeding take_limit=64 AND scan_limit=128)
    // where rare char `䶮` sits at rank ~138 (`dict_rank > 64` and `> 48` edge_node_limit).
    let mut big_yaml = String::from("---\ncolumns:\n  - text\n  - weight\n  - code\n...\n");
    let mut big_lm = String::from("U\t我\t-2.8\nU\t䶮\t-2.5\nB\t我䶮\t-0.5\n");
    big_yaml.push_str("我\t950000\twopd\n");
    let start_cp = 0x4E00u32;
    for idx in 0..136u32 {
        let ch = char::from_u32(start_cp + idx).unwrap();
        if ch == '我' {
            continue;
        }
        let w = 900_000 - idx * 1000;
        let a = (b'a' + (idx % 26) as u8) as char;
        let b = (b'a' + ((idx / 26) % 26) as u8) as char;
        big_yaml.push_str(&format!("{ch}\t{w}\tba{a}{b}\n"));
        big_lm.push_str(&format!("U\t{ch}\t-5.5\n"));
    }
    big_yaml.push_str("䶮\t50\tbazz\n");
    let big_eng = Engine::from_parts_for_scheme(&big_yaml, "", &big_lm, InputScheme::MohuZrm).unwrap();
    let cfg_big = DecodeConfig {
        input_scheme: InputScheme::MohuZrm,
        enable_user_learning: true,
        enable_fast_phrases: false,
        ..DecodeConfig::default()
    };
    let mut big_sess = Session::new(cfg_big);

    // Before learning: rank-138 `䶮` is truncated by `slot_caps` (64) & `edge_node_limit`.
    let before = type_keys(&mut big_sess, &big_eng, "woba");
    assert!(
        before.candidates.iter().all(|c| !c.text.contains('䶮')),
        "before learning, rank-138 char should be truncated by slot_caps"
    );
    let regular_top1 = before.candidates[0].text.clone();

    // Seed high positive ctx_habit for ('我', "mohu_zrm:ba", "䶮") -> Gate 2 rescues it past scan_limit=128
    // without evicting regular top slots, and Gate 3 exempts it from `edge_node_limit`!
    let key_ba = format!("{MOHU_ZRM_CODE_PREFIX}ba");
    for _ in 0..3 {
        big_eng.user_store().record_commit(
            &[CommitSpanRecord {
                prev_char: Some('我'),
                raw_code: key_ba.clone(),
                surface: "䶮".into(),
                beaten_top1_surface: None,
                is_active_override: true,
                is_modality_or_case_override: false,
                is_standalone_single_cjk: false,
                margin_jump_nats: Some(3.0),
            }],
            "我䶮",
        );
    }
    big_sess.reset(true, &big_eng);
    let after = type_keys(&mut big_sess, &big_eng, "woba");
    assert!(
        after.candidates.iter().any(|c| c.text == "我䶮"),
        "P1-4a Gate 2+3: rescued rank-138 char must survive slot_caps AND edge_node_limit, got {:?}",
        after.candidates.iter().take(5).map(|c| &c.text).collect::<Vec<_>>()
    );
    assert!(
        after.candidates.iter().any(|c| c.text == regular_top1),
        "Gate 2 rescue must NOT evict regular top candidates"
    );
}

/// P1-4a: MohuZrm Pass-1 single-char fallback candidates carry `is_regime_fallback == true`,
/// and selecting one records a conservative fixed jump (`<= 2.2` nats) rather than cross-regime score delta.
#[test]
fn p1_4a_mohu_pass1_fallback_is_regime_fallback_conservative_jump() {
    let cfg = DecodeConfig {
        input_scheme: InputScheme::MohuZrm,
        enable_user_learning: true,
        enable_fast_phrases: false,
        page_size: 9,
        ..DecodeConfig::default()
    };
    let mut sess = Session::new(cfg);

    // `tctu` is a 4-key MohuZrm single char `饕` (Pass-1 Primary4), while `tc` + `tu` doesn't exist
    // Wait: let's use a 4-key code that has BOTH valid Pass-2 `2+2` (e.g. `dama` -> `代码`) AND a
    // Pass-1 Primary4 single char (`饕` on `dama`) so Pass-1 fallback splices into Pass-2!
    let yaml = concat!(
        "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
        "代\t900000\tdadr\n码\t900000\tmass\n打\t800000\tdasd\n马\t800000\tmaaa\n",
        "饕\t50000\tdama\n"
    );
    let lm_tsv = concat!(
        "U\t代\t-3.5\nU\t码\t-3.5\nU\t打\t-4.0\nU\t马\t-4.0\nU\t饕\t-9.0\n",
        "B\t代码\t-0.9\nW\t代码\t2.4\n"
    );
    let fb_eng = Engine::from_parts_for_scheme(yaml, "", lm_tsv, InputScheme::MohuZrm).unwrap();
    let snap = type_keys(&mut sess, &fb_eng, "dama");
    assert_eq!(snap.candidates[0].text, "代码");
    let fb_idx = snap
        .candidates
        .iter()
        .position(|c| c.text == "饕")
        .expect("Pass-1 Primary4 fallback '饕' must surface in Pass-2 candidates");
    assert!(
        snap.candidates[fb_idx].is_regime_fallback,
        "MohuZrm Pass-1 fallback candidate must set is_regime_fallback = true"
    );
    assert!(
        !snap.candidates[0].is_regime_fallback,
        "Primary Pass-2 candidate must keep is_regime_fallback = false"
    );

    // Selecting the regime-fallback candidate commits cleanly without exploding habit weights.
    let comm = sess.handle_key(&fb_eng, KeyAction::SelectCandidate { index: fb_idx + 1 });
    assert_eq!(comm.committed.as_deref(), Some("饕"));
    let summary = fb_eng.user_store_summary();
    for h in &summary.top_habits {
        assert!(
            h.net_delta <= 3.0,
            "is_regime_fallback selection must cap jump conservatively (<= 2.2 base), got {:?}",
            h
        );
    }
}

/// P1-4b: Real `TGRLM06-Max + TGRNN03-10L` end-to-end 3-4 char OOV proper noun flip & PrefixReuse parity.
/// Auto-discovers model assets from `TIGER_FIVEGRAM_BIN` / `TIGER_NEURAL_BIN` or `data/`; skips cleanly
/// on bare checkouts without external weights.
#[test]
fn p1_4b_real_tgrnn03_10l_oov_proper_noun_flip_and_prefix_reuse_parity() {
    let data_dir = repo_data_dir();
    if !data_dir.join("mohu_zrm.dict.yaml").is_file() {
        eprintln!("[skip] mohu_zrm.dict.yaml not found");
        return;
    }
    let fg_path = std::env::var("TIGER_FIVEGRAM_BIN")
        .ok()
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| {
            let p = data_dir.join("tiger-fivegram-tgrlm06-max.bin");
            p.is_file().then_some(p)
        });
    let nn_path = std::env::var("TIGER_NEURAL_BIN")
        .ok()
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| {
            let p = data_dir.join("tiger-qwen3-tgrnn03-10l.tgrnn");
            p.is_file().then_some(p)
        });
    let (Some(fg_path), Some(nn_path)) = (fg_path, nn_path) else {
        eprintln!("[skip] TGRLM06-Max or TGRNN03-10L weights not present in data/ or env");
        return;
    };

    let tmp_user = TempDirGuard::new("real_tgrnn03_10l");
    let eng = Engine::load_from_dir_with_options(
        &data_dir,
        Some(&tmp_user.0),
        ModelSelection::Path(&fg_path),
        &[],
        ModelSelection::Path(&nn_path),
        &[],
    )
    .expect("load real TGRLM06-Max + TGRNN03-10L");
    assert!(eng.has_fivegram() && eng.has_neural());

    let cfg = DecodeConfig {
        input_scheme: InputScheme::MohuZrm,
        enable_user_learning: true,
        enable_fast_phrases: false,
        ..DecodeConfig::default()
    };

    // Confirm two real 3-4 char OOV proper nouns (`晴跟打` and `奇蛋物语`, confirmations >= 2).
    let k1 = format!("{MOHU_ZRM_CODE_PREFIX}qygfda");
    let k2 = format!("{MOHU_ZRM_CODE_PREFIX}qidjwuyu");
    for _ in 0..2 {
        eng.user_store().record_personal_entity(&k1, "晴跟打", Some(5.0));
        eng.user_store().record_personal_entity(&k2, "奇蛋物语", Some(5.5));
    }

    // 1. Standalone 3-char & 4-char OOV proper nouns must flip cleanly to #1 under TGRNN03-10L.
    for (keys, expected) in [("qygfda", "晴跟打"), ("qidjwuyu", "奇蛋物语")] {
        let mut s_inc = Session::new(cfg.clone());
        let inc = type_keys(&mut s_inc, &eng, keys);
        let mut s_cold = Session::new(cfg.clone());
        let cold = s_cold.handle_sequence_fast(&eng, keys);
        assert_eq!(inc.candidates[0].text, expected, "TGRNN03-10L standalone OOV flip failed for {keys}");
        assert_eq!(cold.candidates[0].text, expected, "cold decode mismatch for {keys}");
        assert!(
            (inc.candidates[0].score - cold.candidates[0].score).abs() < 1e-6,
            "PrefixReuse parity diverged on {keys}: inc={} cold={}",
            inc.candidates[0].score,
            cold.candidates[0].score
        );
    }

    // 2. Full sentence embedding BOTH OOV proper nouns: `wogzqygfdatvjmleqidjwuyu` -> `我给晴跟打推荐了奇蛋物语`
    //    must flip to #1 under TGRLM06-Max + TGRNN03-10L with 0 PrefixReuse divergence!
    let sent_keys = "wogzqygfdatvjmleqidjwuyu";
    let mut s_inc = Session::new(cfg.clone());
    let inc = type_keys(&mut s_inc, &eng, sent_keys);
    let mut s_cold = Session::new(cfg);
    let cold = s_cold.handle_sequence_fast(&eng, sent_keys);
    assert_eq!(
        inc.candidates[0].text, "我给晴跟打推荐了奇蛋物语",
        "P1-4b real TGRNN03-10L dual-OOV sentence flip failed: got {:?}",
        inc.candidates.iter().take(3).map(|c| (&c.text, c.score)).collect::<Vec<_>>()
    );
    assert_eq!(inc.candidates[0].text, cold.candidates[0].text);
    assert!(
        (inc.candidates[0].score - cold.candidates[0].score).abs() < 1e-6,
        "PrefixReuse score parity diverged on full dual-OOV sentence: inc={} cold={}",
        inc.candidates[0].score,
        cold.candidates[0].score
    );
}

/// Review regression matrix covering P1 findings #1, #2, #3, #4, #5, #6, #7, #9:
/// - #1 Traditional dict/FastPhrase candidates cannot bypass Hide
/// - #2 Direct `record_commit` & `record_negative_feedback` cannot resurrect purged habits
/// - #3 `unpin_candidate` exposing MohuZrm wildcard Hide purges learning in memory/SQLite/sync
/// - #4 Scoped multi-char Hide (`jpmn -> 代码`) intercepts contiguous span windows inside `jxjpmn`
/// - #5 Smart Amend filters hidden candidates & blocks stale hidden constraints
/// - #6 Hidden high-scoring inline custom phrases do not starve materialization budget
/// - #7 Colliding Pins (`甲甲@1, 乙乙@1, 丙丙@2`) reserve requested slot #2 for `丙丙`
/// - #9 Gate-2 rescued entries never evict ordinary rank-64 dictionary slots
#[test]
fn p1_review_regressions_t2s_direct_writes_unpin_windows_amend_budget_pins_and_rescue() {
    use tiger_store::DEFAULT_HABIT_HALF_LIFE_TICKS;
    use tiger_types::UpsertPhraseRequest;

    // --- #1: Traditional dict char (`車`) and Traditional FastPhrase (`代碼`) cannot bypass Hide ---
    let mut trad_eng = Engine::from_parts(
        "...\n车\t500000\tjuyc\n車\t400000\tjuyc\n巨\t300000\tjuyc\n代\t200000\tjp\n码\t200000\tmn\n马\t150000\tmn\n",
        "rust\trust\t-7.6\t1\n",
        "U\t车\t-4.0\nU\t車\t-4.2\nU\t巨\t-5.0\nU\t代\t-5.0\nU\t码\t-5.0\nU\t马\t-5.5\n",
    )
    .unwrap()
    .with_mohu_zrm_yaml("...\n车\t500000\tjuyc\n車\t400000\tjuyc\n巨\t300000\tjuyc\n")
    .unwrap();
    trad_eng.set_fast_phrases_for_scheme(
        InputScheme::Tiger,
        FastPhraseTable::from_tsv_for_scheme("jpmn\t代碼\n", InputScheme::Tiger),
    );
    // Hide Mohu `juyc -> 車` (stored canonical `车`): BOTH `车` and `車` must be filtered out!
    trad_eng
        .hide_candidate(InputScheme::MohuZrm, Some("juyc"), "車")
        .unwrap();
    let mohu_cfg = DecodeConfig {
        input_scheme: InputScheme::MohuZrm,
        enable_user_learning: true,
        enable_fast_phrases: false,
        ..DecodeConfig::default()
    };
    let mut s_mohu = Session::new(mohu_cfg);
    let snap_juyc = type_keys(&mut s_mohu, &trad_eng, "juyc");
    assert!(
        !snap_juyc.candidates.iter().any(|c| c.text == "车" || c.text == "車"),
        "#1: hiding Mohu juyc->車 must filter BOTH 车 and 車, got {:?}",
        snap_juyc.candidates.iter().map(|c| &c.text).collect::<Vec<_>>()
    );
    assert_eq!(snap_juyc.candidates[0].text, "巨");

    // Hide Tiger `jpmn -> 代码`: Traditional FastPhrase `代碼` must also be filtered out!
    trad_eng
        .hide_candidate(InputScheme::Tiger, Some("jpmn"), "代码")
        .unwrap();
    let tiger_fp_cfg = DecodeConfig {
        input_scheme: InputScheme::Tiger,
        enable_user_learning: true,
        enable_fast_phrases: true,
        ..DecodeConfig::default()
    };
    let mut s_fp = Session::new(tiger_fp_cfg);
    let snap_fp = type_keys(&mut s_fp, &trad_eng, "jpmn");
    assert!(
        !snap_fp.candidates.iter().any(|c| c.text == "代码" || c.text == "代碼"),
        "#1: hiding Tiger jpmn->代码 must filter Traditional FastPhrase 代碼, got {:?}",
        snap_fp.candidates.iter().map(|c| &c.text).collect::<Vec<_>>()
    );

    // --- #2 & #3: Direct store writes cannot resurrect hidden habits; unpin exposing wildcard Hide purges learning ---
    let db_dir = TempDirGuard::new("review_store_p1_2_3");
    let db_path = db_dir.0.join("habits.db");
    let mohu_rc = format!("{MOHU_ZRM_CODE_PREFIX}qygfda");
    {
        let store = UserStore::open(&db_path).unwrap();
        store.hide_candidate(InputScheme::MohuZrm, Some("qygfda"), "请跟打").unwrap();
        // #2: direct record_commit and record_negative_feedback MUST NOT resurrect hidden rows.
        let rec = CommitSpanRecord {
            prev_char: Some('我'),
            raw_code: mohu_rc.clone(),
            surface: "请跟打".to_string(),
            beaten_top1_surface: Some("清跟打".to_string()),
            is_active_override: true,
            is_modality_or_case_override: false,
            is_standalone_single_cjk: false,
            margin_jump_nats: Some(2.5),
        };
        let _ = store.record_commit(&[rec], "我请跟打");
        store.record_negative_feedback_with_half_life_ticks(
            &[(Some('我'), mohu_rc.clone(), "请跟打".to_string())],
            DEFAULT_HABIT_HALF_LIFE_TICKS,
        );
        assert_eq!(store.query_span_delta(Some('我'), &mohu_rc, "请跟打"), 0.0);
        assert_eq!(store.query_span_delta(None, &mohu_rc, "请跟打"), 0.0);
        store.flush_checked().unwrap();
        let snap = store.export_sync_snapshot();
        assert!(
            !snap.habits.iter().any(|h| h.raw_code == mohu_rc && h.surface == "请跟打"),
            "#2: direct writes must not export hidden habits"
        );
        store.unhide_candidate(InputScheme::MohuZrm, Some("qygfda"), "请跟打").unwrap();

        // #3: Global wildcard Hide + exact Pin -> learn entity -> Unpin exposes wildcard Hide -> MUST purge!
        store.hide_candidate(InputScheme::MohuZrm, None, "请跟打").unwrap();
        store.pin_candidate_at(InputScheme::MohuZrm, "qygfda", "请跟打", 1).unwrap();
        assert!(!store.record_personal_entity(&mohu_rc, "请跟打", Some(4.0)).is_empty());
        assert!(
            !store
                .lookup_personal_entities_with_half_life_ticks(&mohu_rc, DEFAULT_HABIT_HALF_LIFE_TICKS)
                .is_empty()
        );

        assert!(store.unpin_candidate(InputScheme::MohuZrm, "qygfda", "请跟打").unwrap());
        assert!(
            store
                .lookup_personal_entities_with_half_life_ticks(&mohu_rc, DEFAULT_HABIT_HALF_LIFE_TICKS)
                .is_empty(),
            "#3: unpin exposing wildcard Hide must purge personal_entities in hot cache"
        );
        let export_after = store.export_sync_snapshot();
        assert!(
            !export_after.personal_entities.iter().any(|e| e.raw_code == mohu_rc && e.surface == "请跟打"),
            "#3: unpin exposing wildcard Hide must not export purged entity"
        );
        store.flush_checked().unwrap();
    }
    // Verify SQLite persistence after cold reopen: zero resurrected rows!
    let reopened = UserStore::open(&db_path).unwrap();
    assert!(
        reopened
            .lookup_personal_entities_with_half_life_ticks(&mohu_rc, DEFAULT_HABIT_HALF_LIFE_TICKS)
            .is_empty(),
        "#3: SQLite reopen must not resurrect entity purged on unpin"
    );

    // --- #4: Scoped multi-char Hide (`jpmn -> 代码`) leaks inside `jxjpmn` ---
    let eng4 = dual_scheme_engine();
    eng4.hide_candidate(InputScheme::Tiger, Some("jpmn"), "代码").unwrap();
    let tiger_cfg = DecodeConfig {
        input_scheme: InputScheme::Tiger,
        enable_user_learning: true,
        enable_fast_phrases: false,
        ..DecodeConfig::default()
    };
    let mut s4 = Session::new(tiger_cfg.clone());
    let snap4 = type_keys(&mut s4, &eng4, "jxjpmn");
    assert!(
        !snap4.candidates.iter().any(|c| c.text.contains("代码")),
        "#4: scoped Hide Tiger jpmn->代码 must filter aligned subphrase inside jxjpmn, got {:?}",
        snap4.candidates.iter().map(|c| &c.text).collect::<Vec<_>>()
    );
    assert!(
        !snap4.candidates.is_empty(),
        "#4: other non-hidden jxjpmn readings must survive"
    );

    // --- #5: Smart Amend must not reintroduce hidden candidates ---
    let eng5 = Engine::from_parts(
        "...\n人\t2289348\tjr\n仅\t92355\tjr\n任\t50000\tjr\n",
        "rust\trust\t-7.6\t1\n",
        "U\t人\t-4.7\nU\t仅\t-6.0\nU\t任\t-6.5\n",
    )
    .unwrap();
    eng5.hide_candidate(InputScheme::Tiger, Some("jr"), "仅").unwrap();
    let amend_cfg = DecodeConfig {
        input_scheme: InputScheme::Tiger,
        enable_user_learning: true,
        enable_fast_phrases: false,
        enable_smart_amend: true,
        ..DecodeConfig::default()
    };
    let mut s5 = Session::new(amend_cfg);
    let _ = type_keys(&mut s5, &eng5, "jr");
    let left_snap = s5.handle_key(&eng5, KeyAction::Left);
    assert!(
        !left_snap.candidates.iter().any(|c| c.text == "仅"),
        "#5: Smart Amend LockedFocus must filter hidden '仅', got {:?}",
        left_snap.candidates.iter().map(|c| &c.text).collect::<Vec<_>>()
    );
    assert!(left_snap.candidates.iter().any(|c| c.text == "任"));
    // Also verify concurrent Hide after entering LockedFocus blocks stale constraint creation!
    eng5.hide_candidate(InputScheme::Tiger, Some("jr"), "任").unwrap();
    let idx_ren = left_snap.candidates.iter().position(|c| c.text == "任").unwrap();
    let after_stale = s5.handle_key(&eng5, KeyAction::SelectCandidate { index: idx_ren + 1 });
    assert!(
        !after_stale.candidates.is_empty() && !after_stale.candidates.iter().any(|c| c.text == "任"),
        "#5: selecting a concurrently hidden Amend char must not empty candidate bar or admit '任'"
    );

    // --- #6: Hidden high-scoring inline custom phrases must not starve materialization budget ---
    let eng6 = dual_scheme_engine();
    for (i, ch) in ['一', '二', '三', '四', '五', '六', '七', '八'].iter().enumerate() {
        eng6.user_store()
            .upsert_phrase(UpsertPhraseRequest {
                id: None,
                code: format!("{MOHU_ZRM_CODE_PREFIX}qy"),
                content: format!("测试{ch}"),
                comment: String::new(),
                sort_order: i as i32,
                enabled: true,
                input_scheme: Some(InputScheme::MohuZrm),
            })
            .unwrap();
    }
    eng6.hide_candidate(InputScheme::MohuZrm, None, "测试").unwrap();
    let mut s6 = Session::new(DecodeConfig {
        input_scheme: InputScheme::MohuZrm,
        enable_user_learning: true,
        enable_fast_phrases: false,
        page_size: 8,
        ..DecodeConfig::default()
    });
    let snap6 = type_keys(&mut s6, &eng6, "qy");
    assert!(
        snap6.candidates.iter().any(|c| c.text == "请"),
        "#6: globally hidden custom phrases must not exhaust materialization budget, got {:?}",
        snap6.candidates.iter().map(|c| &c.text).collect::<Vec<_>>()
    );
    assert!(!snap6.candidates.iter().any(|c| c.text.contains("测试")));

    // --- #7: Colliding Pins (`甲甲@1, 乙乙@1, 丙丙@2`) must keep `丙丙` at requested slot #2 ---
    let eng7 = dual_scheme_engine();
    eng7.pin_candidate_at(InputScheme::Tiger, "jpmn", "甲甲", 1).unwrap();
    eng7.pin_candidate_at(InputScheme::Tiger, "jpmn", "乙乙", 1).unwrap();
    eng7.pin_candidate_at(InputScheme::Tiger, "jpmn", "丙丙", 2).unwrap();
    let mut s7 = Session::new(tiger_cfg);
    let snap7 = type_keys(&mut s7, &eng7, "jpmn");
    assert_eq!(snap7.candidates[0].text, "乙乙", "#7: newest slot-1 Pin must win #1");
    assert_eq!(snap7.candidates[1].text, "丙丙", "#7: explicit slot-2 Pin must NOT be displaced by slot-1 collision");
    assert_eq!(snap7.candidates[2].text, "甲甲", "#7: displaced slot-1 collision moves to first remaining vacancy #3");

    // --- #9: Gate-2 rescued entries must NEVER evict regular rank-64 dictionary slots ---
    let mut mohu_yaml = String::from("...\n");
    let mut lm_tsv = String::new();
    let mut chars_136: Vec<char> = Vec::with_capacity(136);
    for i in 0..136u32 {
        let ch = char::from_u32(0x4E00 + i).unwrap();
        chars_136.push(ch);
        let w = 200_000u64 - (i as u64) * 1_000;
        mohu_yaml.push_str(&format!("{ch}\t{w}\tba\n"));
        // Give ordinary rank 64 (idx = 63) the strongest LM unigram so eviction is directly observable!
        let u = if i == 63 { -1.0 } else { -8.0 };
        lm_tsv.push_str(&format!("U\t{ch}\t{u}\n"));
    }
    let eng9 = Engine::from_parts("...\n一\t100000\tba\n", "rust\trust\t-7.6\t1\n", &lm_tsv)
        .unwrap()
        .with_mohu_zrm_yaml(&mohu_yaml)
        .unwrap();
    let rank2_ch = chars_136[1];
    let rank64_ch = chars_136[63];
    let rank129_ch = chars_136[128];
    let ba_mohu = format!("{MOHU_ZRM_CODE_PREFIX}ba");
    // Seed global +0.35 modality habits on ranks 2 and 129.
    for ch in [rank2_ch, rank129_ch] {
        eng9.user_store().record_commit(
            &[CommitSpanRecord {
                prev_char: None,
                raw_code: ba_mohu.clone(),
                surface: ch.to_string(),
                beaten_top1_surface: None,
                is_active_override: true,
                is_modality_or_case_override: true,
                is_standalone_single_cjk: false,
                margin_jump_nats: Some(0.35),
            }],
            &ch.to_string(),
        );
    }
    let mut s9 = Session::new(DecodeConfig {
        input_scheme: InputScheme::MohuZrm,
        enable_user_learning: true,
        enable_fast_phrases: false,
        page_size: 80,
        ..DecodeConfig::default()
    });
    let snap9 = type_keys(&mut s9, &eng9, "ba");
    assert_eq!(
        snap9.candidates[0].text,
        rank64_ch.to_string(),
        "#9: regular rank-64 char (strongest LM unigram) must NOT be evicted by rescued rank-129"
    );
    assert!(
        snap9.candidates.iter().any(|c| c.text == rank129_ch.to_string()),
        "#9: rescued rank-129 must still be unioned into the lattice alongside regular slots"
    );
}

/// Round-2 review regression matrix covering R2-#3, R2-#4, R2-#5, R2-#6, R2-#7:
/// - R2-#3 Traditional FastPhrase (`代碼`) moved into explicit Pin-at-N slot under Traditional output
/// - R2-#4 Traditional learning rows purged in cache/SQLite and blocked from direct writes & sync import
/// - R2-#5 Sync-imported Traditional Pin canonicalized so subsequent Hide overrides it cleanly
/// - R2-#6 Scoped multi-span Hide (`wfrust -> 写 rust`) intercepts Pangu-spaced mixed sentences (`jrwfrust`)
/// - R2-#7 Smart Amend carries auxiliary code (`qyo -> 晴`) during commit revalidation and aborts without committing baseline
#[test]
fn p1_review_round2_trad_pin_store_purge_sync_pangu_and_amend_aux() {
    use tiger_store::DEFAULT_HABIT_HALF_LIFE_TICKS;
    use tiger_types::{UserSyncCandidateOverride, UserSyncSnapshot};

    // --- R2-#3: Traditional FastPhrase (`代碼`) respects Pin-at-2 under Traditional output ---
    let mut eng3 = Engine::from_parts(
        "...\n代\t200000\tjp\n码\t200000\tmn\n马\t150000\tmn\n",
        "rust\trust\t-7.6\t1\n",
        "U\t代\t-5.0\nU\t码\t-5.0\nU\t马\t-5.5\n",
    )
    .unwrap();
    eng3.set_fast_phrases_for_scheme(
        InputScheme::Tiger,
        FastPhraseTable::from_tsv_for_scheme("jpmn\t代碼\n", InputScheme::Tiger),
    );
    eng3.pin_candidate_at(InputScheme::Tiger, "jpmn", "代码", 2).unwrap();
    let mut s3 = Session::new(DecodeConfig {
        input_scheme: InputScheme::Tiger,
        enable_user_learning: true,
        enable_fast_phrases: true,
        traditional_output: true,
        ..DecodeConfig::default()
    });
    let snap3 = type_keys(&mut s3, &eng3, "jpmn");
    assert_eq!(snap3.candidates[0].text, "代馬", "R2-#3: slot 1 must hold non-pinned '代馬'");
    assert_eq!(snap3.candidates[1].text, "代碼", "R2-#3: pinned '代碼' must land at requested slot #2 (not stay at #1)");
    assert_eq!(
        snap3.candidates.iter().filter(|c| c.text == "代碼").count(),
        1,
        "R2-#3: no duplicate '代碼' after OpenCC S->T"
    );

    // --- R3-#4: Unpinned Traditional duplicate FastPhrases must not shift an independent Pin slot ---
    let mut eng3b = dual_scheme_engine();
    eng3b.set_fast_phrases_for_scheme(
        InputScheme::Tiger,
        FastPhraseTable::from_tsv_for_scheme("jpmn\t代碼\njpmn\t代码\n", InputScheme::Tiger),
    );
    eng3b.pin_candidate_at(InputScheme::Tiger, "jpmn", "测试", 3).unwrap();
    let mut s3b = Session::new(DecodeConfig {
        input_scheme: InputScheme::Tiger,
        enable_user_learning: true,
        enable_fast_phrases: true,
        traditional_output: true,
        ..DecodeConfig::default()
    });
    let snap3b = type_keys(&mut s3b, &eng3b, "jpmn");
    assert_eq!(
        snap3b.candidates.get(2).map(|c| c.text.as_str()),
        Some("測試"),
        "R3-#4: deduplicating unpinned Traditional duplicates before Pin placement must keep '測試' at slot #3, got {:?}",
        snap3b.candidates.iter().map(|c| &c.text).collect::<Vec<_>>()
    );
    assert_eq!(
        snap3b.candidates.iter().filter(|c| c.text == "代碼").count(),
        1,
        "R3-#4: unpinned '代碼'/'代码' must collapse to a single '代碼' entry"
    );

    // --- R2-#4 & R2-#5: Traditional learning rows & sync-imported Traditional Pin canonicalized ---
    let db_dir = TempDirGuard::new("review_r2_4_5");
    let db_path = db_dir.0.join("user_habits.db");
    {
        let mut eng45 = dual_scheme_engine();
        eng45.reopen_user_store(Some(&db_dir.0)).unwrap();
        let store = eng45.user_store();

        // Seed a pre-existing Traditional personal entity ("代碼") BEFORE hiding "代碼".
        assert!(!store.record_personal_entity("jpmn", "代碼", Some(4.0)).is_empty());
        store.flush_checked().unwrap();

        // Hide "代碼" (stored canonical "代码"): MUST purge pre-existing Traditional entity in cache & SQLite!
        eng45.hide_candidate(InputScheme::Tiger, Some("jpmn"), "代碼").unwrap();
        assert!(
            store
                .lookup_personal_entities_with_half_life_ticks("jpmn", DEFAULT_HABIT_HALF_LIFE_TICKS)
                .is_empty(),
            "R2-#4: Hide must purge pre-existing Traditional learning rows in HotCache"
        );
        // Direct write of Traditional entity while Hide is active MUST be blocked!
        assert!(
            store.record_personal_entity("jpmn", "代碼", Some(4.0)).is_empty(),
            "R2-#4: direct Traditional write must be blocked by canonical Hide"
        );
        // Sync import of Traditional entity from peer MUST be blocked!
        let peer_ent_snap = UserSyncSnapshot {
            version: 5,
            exported_at_secs: 1_900_000_000,
            personal_entities: vec![UserSyncPersonalEntity {
                raw_code: "jpmn".into(),
                surface: "代碼".into(),
                confirmations: 3,
                effective_weight: 4.5,
                orig_weight: Some(4.5),
                updated_at: 1_900_000_000,
                write_gen: 1,
            }],
            ..UserSyncSnapshot::default()
        };
        assert_eq!(store.import_sync_snapshot(&peer_ent_snap).unwrap().personal_entities_merged, 0);
        store.flush_checked().unwrap();

        // R2-#5: Import v5 snapshot with Traditional Pin ("jpmn", "代碼", Pin@1), then Hide "代碼" via Engine.
        eng45.unhide_candidate(InputScheme::Tiger, Some("jpmn"), "代碼").unwrap();
        let peer_pin_snap = UserSyncSnapshot {
            version: 5,
            exported_at_secs: 1_900_000_010,
            candidate_overrides: vec![UserSyncCandidateOverride {
                scheme_code: "jpmn".into(),
                surface: "代碼".into(),
                op_kind: 1,
                pin_slot: 1,
                updated_at: 1_900_000_010,
                write_gen: 1,
            }],
            ..UserSyncSnapshot::default()
        };
        assert_eq!(store.import_sync_snapshot(&peer_pin_snap).unwrap().candidate_overrides_merged, 1);
        // Subsequent Engine::hide_candidate("代碼") must cleanly replace the canonicalized Pin!
        eng45.hide_candidate(InputScheme::Tiger, Some("jpmn"), "代碼").unwrap();
        let mut s5 = Session::new(DecodeConfig {
            input_scheme: InputScheme::Tiger,
            enable_user_learning: true,
            enable_fast_phrases: false,
            ..DecodeConfig::default()
        });
        let snap5 = type_keys(&mut s5, &eng45, "jpmn");
        assert!(
            !snap5.candidates.iter().any(|c| c.text == "代码" || c.text == "代碼"),
            "R2-#5: sync-imported Traditional Pin must NOT resurrect hidden candidate, got {:?}",
            snap5.candidates.iter().map(|c| &c.text).collect::<Vec<_>>()
        );
        store.flush_checked().unwrap();
    }
    // Cold SQLite reopen confirms Traditional entity was purged on disk too (`user_habits.db`).
    assert!(db_path.exists(), "R3-#5: reopen_user_store must have persisted user_habits.db");
    let reopened = UserStore::open(&db_path).unwrap();
    assert!(
        reopened
            .lookup_personal_entities_with_half_life_ticks("jpmn", DEFAULT_HABIT_HALF_LIFE_TICKS)
            .is_empty(),
        "R2-#4: SQLite cold reopen must not resurrect purged Traditional learning row"
    );
    assert!(
        reopened.export_sync_snapshot().personal_entities.is_empty(),
        "R2-#4: cold reopen sync export must not contain purged Traditional learning row"
    );

    // --- R2-#6: Scoped multi-span Hide (`wfrust -> 写 rust`) intercepts Pangu-spaced `jrwfrust` ---
    let eng6 = dual_scheme_engine();
    eng6.hide_candidate(InputScheme::Tiger, Some("wfrust"), "写 Rust").unwrap();
    let mut s6 = Session::new(DecodeConfig {
        input_scheme: InputScheme::Tiger,
        enable_user_learning: true,
        enable_fast_phrases: false,
        pangu_spacing: true,
        ..DecodeConfig::default()
    });
    let snap6 = type_keys(&mut s6, &eng6, "jrwfrust");
    assert!(
        !snap6.candidates.iter().any(|c| c.text.contains("写 Rust")),
        "R2-#6: scoped Hide wfrust->'写 Rust' must filter aligned Pangu-spaced suffix in jrwfrust, got {:?}",
        snap6.candidates.iter().map(|c| &c.text).collect::<Vec<_>>()
    );

    // --- R2-#7: Smart Amend carries aux code (`qyo -> 晴`) and aborts without committing baseline ---
    let eng7 = dual_scheme_engine();
    let mut s7 = Session::new(DecodeConfig {
        input_scheme: InputScheme::MohuZrm,
        enable_user_learning: true,
        enable_fast_phrases: false,
        enable_smart_amend: true,
        ..DecodeConfig::default()
    });
    let _ = type_keys(&mut s7, &eng7, "qy");
    let _ = s7.handle_key(&eng7, KeyAction::Left);
    let aux_snap = s7.handle_key(&eng7, KeyAction::Char { ch: 'o' });
    assert_eq!(aux_snap.candidates[0].text, "晴");

    // Hide specifically via the auxiliary code `qyo -> 晴` BEFORE pressing Space!
    eng7.hide_candidate(InputScheme::MohuZrm, Some("qyo"), "晴").unwrap();
    let sp_snap = s7.handle_key(&eng7, KeyAction::Space);
    assert_eq!(
        sp_snap.committed, None,
        "R2-#7: hiding aux-code target `qyo -> 晴` before Space must abort without committing '晴' or baseline '请'"
    );
    assert_eq!(sp_snap.active_key_count, 2, "R2-#7: preedit 'qy' must remain intact after blocked Amend commit");

    // Also verify hiding base code `qy -> 晴` aborts without committing baseline!
    let eng7b = dual_scheme_engine();
    let mut s7b = Session::new(DecodeConfig {
        input_scheme: InputScheme::MohuZrm,
        enable_user_learning: true,
        enable_fast_phrases: false,
        enable_smart_amend: true,
        ..DecodeConfig::default()
    });
    let _ = type_keys(&mut s7b, &eng7b, "qy");
    let _ = s7b.handle_key(&eng7b, KeyAction::Left);
    let _ = s7b.handle_key(&eng7b, KeyAction::Char { ch: 'o' });
    eng7b.hide_candidate(InputScheme::MohuZrm, Some("qy"), "晴").unwrap();
    let sp_snap_b = s7b.handle_key(&eng7b, KeyAction::Space);
    assert_eq!(
        sp_snap_b.committed, None,
        "R2-#7: hiding base-code target `qy -> 晴` before Space must abort without committing baseline"
    );
    assert_eq!(sp_snap_b.active_key_count, 2);
}
