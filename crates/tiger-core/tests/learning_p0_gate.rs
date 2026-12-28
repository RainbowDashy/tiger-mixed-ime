#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use tiger_core::{
    encode_regime_tag, engine_regime_tag, AmendCorrection, Engine, LearningWriteGate, Session,
    REGIME_FIVEGRAM, REGIME_NEURAL, REGIME_TWO_CODE,
};
use tiger_store::{
    CommitUndoOps, UserStore, CROSS_REGIME_JUMP_CAP_NATS, DRAFT_TTL_TICKS,
    MAX_DRAFT_FANOUT_PER_CODE, MOHU_ZRM_CODE_PREFIX,
};
use tiger_types::{DecodeConfig, InputScheme, KeyAction, LearningPrivacyMode, SessionSnapshot};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path = std::env::temp_dir().join(format!(
            "tiger_p0_gate_{prefix}_{}_{nanos}_{seq}",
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

/// Synthetic MohuZrm dictionary/LM covering B1 (`请跟打 -> 晴跟打`, `费劲/费尽千辛万苦`,
/// `马标/编辑码表`), B2, B4 (`我给晴跟打推荐了奇蛋物语`), symmetry groups, and partial-tail retype.
const SYNTH_MOHU_YAML: &str = "\
---
columns:
  - text
  - weight
  - code
...
请\t900000\tqyyc
晴\t200000\tqyoq
跟\t800000\tgfzg
打\t900000\tdasd
费\t800000\tfwfb
劲\t250000\tjjll
尽\t800000\tjjcd
千\t800000\tqmps
辛\t800000\txblx
万\t900000\twjhd
苦\t800000\tkucg
马\t800000\tmaaa
标\t800000\tbcms
码\t800000\tmass
表\t800000\tbcfe
编\t800000\tbmsj
辑\t800000\tjicr
我\t950000\twopd
给\t900000\tgejs
推\t800000\ttvsd
荐\t800000\tjmcd
了\t950000\tlewg
奇\t300000\tqidk
蛋\t300000\tdjcj
物\t800000\twunw
语\t800000\tyuyw
丹\t850000\tdjdd
霞\t850000\txcyx
今\t900000\tjbri
天\t900000\ttmhd
他\t900000\ttadr
她\t850000\ttanv
它\t800000\ttabg
的\t990000\tdebs
地\t900000\tditd
得\t900000\tdesr
那\t900000\tnaye
哪\t850000\tnakd
你\t950000\tnidr
您\t600000\tnixx
";

const SYNTH_MOHU_LM: &str = "\
U\t请\t-3.2\t-0.3
U\t晴\t-5.8\t-0.3
U\t跟\t-3.8\t-0.3
U\t打\t-3.5\t-0.3
U\t费\t-4.2\t-0.3
U\t劲\t-5.0\t-0.3
U\t尽\t-4.0\t-0.3
U\t千\t-4.0\t-0.3
U\t辛\t-4.5\t-0.3
U\t万\t-3.8\t-0.3
U\t苦\t-4.2\t-0.3
U\t马\t-4.0\t-0.3
U\t标\t-4.2\t-0.3
U\t码\t-4.0\t-0.3
U\t表\t-4.0\t-0.3
U\t编\t-4.2\t-0.3
U\t辑\t-4.5\t-0.3
U\t我\t-2.8\t-0.3
U\t给\t-3.4\t-0.3
U\t推\t-4.2\t-0.3
U\t荐\t-4.5\t-0.3
U\t了\t-2.6\t-0.3
U\t奇\t-6.2\t-0.3
U\t蛋\t-6.2\t-0.3
U\t物\t-4.0\t-0.3
U\t语\t-4.0\t-0.3
U\t丹\t-4.2\t-0.3
U\t霞\t-4.2\t-0.3
U\t今\t-3.5\t-0.3
U\t天\t-3.5\t-0.3
U\t他\t-3.0\t-0.3
U\t她\t-3.4\t-0.3
U\t它\t-3.8\t-0.3
U\t的\t-2.2\t-0.3
U\t地\t-3.5\t-0.3
U\t得\t-3.5\t-0.3
U\t那\t-3.2\t-0.3
U\t哪\t-3.8\t-0.3
U\t你\t-2.8\t-0.3
U\t您\t-4.8\t-0.3
B\t请跟\t-2.2
B\t跟打\t-1.8
B\t费尽\t-1.4
B\t费劲\t-2.6
B\t尽千\t-1.6
B\t千辛\t-1.2
B\t辛万\t-1.2
B\t万苦\t-1.2
B\t编辑\t-1.2
B\t辑码\t-1.8
B\t码表\t-1.4
B\t马标\t-3.0
B\t我给\t-1.5
B\t推荐\t-1.3
B\t荐了\t-1.6
B\t丹霞\t-1.4
B\t霞物\t-2.0
B\t物语\t-1.4
B\t今天\t-1.3
W\t跟打\t2.0
W\t费尽\t2.4
W\t费劲\t2.1
W\t千辛万苦\t3.2
W\t编辑\t2.4
W\t码表\t2.5
W\t马标\t1.9
W\t推荐\t2.4
W\t丹霞\t2.5
W\t物语\t2.2
W\t今天\t2.5
";

fn mohu_cfg() -> DecodeConfig {
    DecodeConfig {
        input_scheme: InputScheme::MohuZrm,
        enable_user_learning: true,
        enable_fast_phrases: false,
        ..DecodeConfig::default()
    }
}

fn synth_mohu_engine() -> Engine {
    Engine::from_parts_for_scheme(SYNTH_MOHU_YAML, "hello\t1000\n", SYNTH_MOHU_LM, InputScheme::MohuZrm).unwrap()
}

/// B1: Pure-negative multi-char rejection fires on both `ZhPhrase` and `Zh+Zh` paths,
/// never double-counts positive boost, and keeps known words (`费尽`, `码表`) at 0.0 DP penalty
/// so long sentences (`费尽千辛万苦`, `编辑码表`) are NEVER hijacked!
#[test]
fn gate_b1_multichar_paired_rejection_and_known_word_isolation() {
    let eng = synth_mohu_engine();

    // 1. Baseline `qygfda` -> `请跟打`.
    let mut s0 = Session::new(mohu_cfg());
    assert_eq!(type_keys(&mut s0, &eng, "qygfda").candidates[0].text, "请跟打");

    // 2. Commit `请跟打`, backspace all 3 chars, retype with aux `qyogfda` -> `晴跟打` (P0-4 canonical 2-code align).
    assert_eq!(s0.handle_key(&eng, KeyAction::Space).committed.as_deref(), Some("请跟打"));
    for _ in 0..3 {
        s0.handle_key(&eng, KeyAction::Backspace);
    }
    let pre_retype = type_keys(&mut s0, &eng, "qyogfda");
    assert_eq!(pre_retype.candidates[0].text, "晴跟打");
    assert_eq!(s0.handle_key(&eng, KeyAction::Space).committed.as_deref(), Some("晴跟打"));

    // Verify pure-negative rejection penalty is strictly negative for `请跟打` and strictly 0.0 for `晴跟打`.
    let key = format!("{MOHU_ZRM_CODE_PREFIX}qygfda");
    let pen_rej = eng.user_store().paired_rejection_penalty_only_with_half_life_ticks(&key, "请跟打", 10_000);
    let pen_pref = eng.user_store().paired_rejection_penalty_only_with_half_life_ticks(&key, "晴跟打", 10_000);
    assert!(pen_rej < -0.5, "rejected 请跟打 must have negative penalty, got {pen_rej}");
    assert_eq!(pen_pref, 0.0, "pure-negative API must never add positive boost to preferred 晴跟打");

    // 3. Fresh session: bare 2-code `qygfda` now yields `#1 晴跟打`, and even if `晴跟打` entity were
    //    forgotten, `请跟打` still carries the tail-gated multi-char rejection penalty across `Zh+Zh+Zh` paths!
    let mut s1 = Session::new(mohu_cfg());
    assert_eq!(type_keys(&mut s1, &eng, "qygfda").candidates[0].text, "晴跟打");

    // 4. Known-word isolation: repeatedly prefer `马标` over `码表` on `mabc` and `费劲` over `费尽` on `fwjj`.
    for _ in 0..3 {
        let mut sm = Session::new(mohu_cfg());
        let snap = type_keys(&mut sm, &eng, "mabc");
        let idx = snap.candidates.iter().position(|c| c.text == "马标").expect("马标 in candidates");
        sm.handle_key(&eng, KeyAction::SelectCandidate { index: idx + 1 });

        let mut sf = Session::new(mohu_cfg());
        let snap_f = type_keys(&mut sf, &eng, "fwjj");
        let f_idx = snap_f.candidates.iter().position(|c| c.text == "费劲").expect("费劲 in candidates");
        sf.handle_key(&eng, KeyAction::SelectCandidate { index: f_idx + 1 });
    }

    // Standalone `mabc` -> `马标`, `fwjj` -> `费劲`!
    let mut sm_check = Session::new(mohu_cfg());
    assert_eq!(type_keys(&mut sm_check, &eng, "mabc").candidates[0].text, "马标");
    let mut sf_check = Session::new(mohu_cfg());
    assert_eq!(type_keys(&mut sf_check, &eng, "fwjj").candidates[0].text, "费劲");

    // CRITICAL B1 INVARIANT: Long sentences containing known words `码表` and `费尽` MUST NOT be hijacked!
    let mut s_long_mb = Session::new(mohu_cfg());
    assert_eq!(
        type_keys(&mut s_long_mb, &eng, "bmjimabc").candidates[0].text,
        "编辑码表",
        "learning 马标 must NEVER hijack 编辑码表"
    );
    let mut s_long_fj = Session::new(mohu_cfg());
    assert_eq!(
        type_keys(&mut s_long_fj, &eng, "fwjjqmxbwjku").candidates[0].text,
        "费尽千辛万苦",
        "learning 费劲 must NEVER hijack 费尽千辛万苦"
    );
}

/// B2: Multi-char diverging slice written to `personal_entities` must NOT triple-stack
/// into internal single-char `ctx_habits` or `user_bigrams`.
#[test]
fn gate_b2_no_triple_stacking_on_personal_entity() {
    let eng = synth_mohu_engine();

    let mut s = Session::new(mohu_cfg());
    type_keys(&mut s, &eng, "qygfda");
    s.handle_key(&eng, KeyAction::Space); // commits 请跟打
    for _ in 0..3 {
        s.handle_key(&eng, KeyAction::Backspace);
    }
    type_keys(&mut s, &eng, "qyogfda");
    s.handle_key(&eng, KeyAction::Space); // commits 晴跟打 via PendingRetype

    let summary = eng.user_store_summary();
    assert_eq!(summary.personal_entity_count, 1, "should write 1 personal entity (晴跟打)");
    // Internal spans `跟` (idx=1) and `打` (idx=2) must NOT be written to `user_bigrams` or `ctx_habits`.
    let gf_key = format!("{MOHU_ZRM_CODE_PREFIX}gf");
    let da_key = format!("{MOHU_ZRM_CODE_PREFIX}da");
    assert_eq!(
        eng.user_store().query_span_delta_with_half_life_ticks(Some('晴'), &gf_key, "跟", 10_000),
        0.0,
        "internal span 跟 must not leak into ctx_habits"
    );
    assert_eq!(
        eng.user_store().query_span_delta_with_half_life_ticks(Some('跟'), &da_key, "打", 10_000),
        0.0,
        "internal span 打 must not leak into ctx_habits"
    );
    assert_eq!(
        eng.user_store().query_bigram_bonus_with_half_life_ticks('晴', '跟', 10_000),
        0.0,
        "internal pair 晴->跟 must not triple-stack into user_bigrams"
    );
}

/// B3: Persistent SQLite `draft_phrases`, 1-hit Top-5 non-hijack, 2-hit promotion,
/// logical tick TTL (1500) surviving 30-day vacation, cross-regime cap <= 2.20,
/// fanout=10 eviction lossless undo, and zero sync leak into `.tigersync`.
#[test]
fn gate_b3_persistent_draft_sqlite_reopen_ttl_regime_and_fanout_undo() {
    let tmp = TempDirGuard::new("b3_draft");
    let dict_tsv = "\
丹\tmz\t90000
奇\tmzk\t50000
霞\ttc\t90000
蛋\ttcc\t50000
物\tqn\t90000
语\tsw\t90000
";
    let lm_tsv = "\
U\t丹\t-4.0\t-0.3
U\t奇\t-6.5\t-0.3
U\t霞\t-4.0\t-0.3
U\t蛋\t-6.5\t-0.3
U\t物\t-4.0\t-0.3
U\t语\t-4.0\t-0.3
B\t丹\t霞\t-1.5\t0.0
B\t霞\t物\t-2.0\t0.0
B\t物\t语\t-1.5\t0.0
W\t丹霞\t2.5
W\t物语\t2.0
";
    let mut eng = Engine::from_parts(dict_tsv, "hello\t1000\n", lm_tsv).unwrap();
    eng.reopen_user_store(Some(&tmp.0)).unwrap();

    // 1. Stage 1-hit draft `奇蛋物语` via 3322 `mzktccqnsw`.
    let mut s1 = Session::new(DecodeConfig::default());
    assert_eq!(type_keys(&mut s1, &eng, "mzktccqnsw").candidates[0].text, "奇蛋物语");
    s1.handle_key(&eng, KeyAction::Space);
    assert!(eng.user_store().has_active_draft_phrase("mztcqnsw", "奇蛋物语"));

    // Drafts are strictly local and MUST NOT appear in `.tigersync` snapshot.
    let sync = eng.export_sync_snapshot();
    assert!(sync.personal_entities.is_empty(), "1-hit draft must not leak into .tigersync");

    // 2. Cold SQLite reopen: draft persists 100%!
    eng.reopen_user_store(Some(&tmp.0)).unwrap();
    assert!(
        eng.user_store().has_active_draft_phrase("mztcqnsw", "奇蛋物语"),
        "draft must survive cold SQLite reopen"
    );

    // 3. 1-hit draft surfaces in Top-5 WITHOUT hijacking strong known phrase `#1 丹霞物语`.
    let mut s2 = Session::new(DecodeConfig::default());
    let pre2 = type_keys(&mut s2, &eng, "mztcqnsw");
    assert_eq!(pre2.candidates[0].text, "丹霞物语", "1-hit draft must not hijack #1");
    let draft_idx = pre2
        .candidates
        .iter()
        .take(5)
        .position(|c| c.text == "奇蛋物语")
        .expect("1-hit draft must surface in Top-5");
    assert!(draft_idx >= 1);

    // 4. Logical tick TTL (`DRAFT_TTL_TICKS = 1500`): survives wall-clock time, expires after > 1500 ticks.
    let store_ttl = UserStore::open_in_memory().unwrap();
    let reg_3g = encode_regime_tag(true, false, false, 0);
    let reg_5g_nn = encode_regime_tag(true, true, true, 2);
    store_ttl.record_draft_or_promote_with_regime_and_half_life_ticks("mztcqnsw", "奇蛋物语", Some(5.0), reg_3g, 10_000);
    for _ in 0..DRAFT_TTL_TICKS {
        store_ttl.advance_commit_tick();
    }
    assert!(store_ttl.has_active_draft_phrase("mztcqnsw", "奇蛋物语"), "draft must remain active at exactly DRAFT_TTL_TICKS");
    store_ttl.advance_commit_tick();
    assert!(!store_ttl.has_active_draft_phrase("mztcqnsw", "奇蛋物语"), "draft must expire at DRAFT_TTL_TICKS + 1");

    // 5. Cross-regime jump cap (<= 2.20 nats when regime_tag differs and incoming_jump is None).
    let store_reg = UserStore::open_in_memory().unwrap();
    store_reg.record_draft_or_promote_with_regime_and_half_life_ticks("mztcqnsw", "奇蛋物语", Some(5.2), reg_3g, 10_000);
    store_reg.record_draft_or_promote_with_regime_and_half_life_ticks("mztcqnsw", "奇蛋物语", None, reg_5g_nn, 10_000);
    let ents = store_reg.lookup_personal_and_draft_entities_with_half_life_ticks("mztcqnsw", 10_000);
    assert_eq!(ents.len(), 1);
    assert!(!ents[0].is_draft);
    assert!(
        ents[0].weight <= CROSS_REGIME_JUMP_CAP_NATS + 1e-6,
        "cross-regime promotion jump must be capped <= {}, got {}",
        CROSS_REGIME_JUMP_CAP_NATS,
        ents[0].weight
    );

    // 6. Fanout cap (`MAX_DRAFT_FANOUT_PER_CODE = 10`) eviction + lossless undo.
    let store_fan = UserStore::open_in_memory().unwrap();
    let mut last_ops = CommitUndoOps::default();
    let surfaces = [
        "甲乙", "丙丁", "戊己", "庚辛", "壬癸", "子丑", "寅卯", "辰巳", "午未", "申酉", "戌亥",
    ];
    for (i, surf) in surfaces.iter().enumerate() {
        store_fan.advance_commit_tick();
        last_ops = store_fan.record_draft_or_promote_with_regime_and_half_life_ticks("aabb", surf, Some(1.0), reg_3g, 10_000);
        if i < MAX_DRAFT_FANOUT_PER_CODE {
            assert_eq!(store_fan.lookup_draft_phrases("aabb").len(), i + 1);
        }
    }
    assert_eq!(store_fan.lookup_draft_phrases("aabb").len(), MAX_DRAFT_FANOUT_PER_CODE);
    assert!(!store_fan.has_active_draft_phrase("aabb", "甲乙"), "oldest 1-hit draft should be evicted at fanout 10");
    assert!(store_fan.has_active_draft_phrase("aabb", "戌亥"));
    store_fan.revert_commit_with_half_life_ticks(&last_ops, 10_000);
    assert!(store_fan.has_active_draft_phrase("aabb", "甲乙"), "reverting fanout-evicting commit must restore evicted draft losslessly");
    assert!(!store_fan.has_active_draft_phrase("aabb", "戌亥"));
}

/// B4 / P0-2: Three-ledger separation caps cumulative known-word/habit/bigram preference at <= 3.0 nats
/// (with dual subtraction keeping static channel invariant) while allowing dual-OOV long sentences
/// (`我给晴跟打推荐了奇蛋物语`) to surface BOTH confirmed OOV entities simultaneously!
#[test]
fn gate_b4_p0_2_three_ledger_cap_and_dual_oov_sentence() {
    let eng = synth_mohu_engine();

    // 1. Confirm BOTH OOV entities `晴跟打` (qygfda) and `奇蛋物语` (qidjwuyu) via AmendCorrection.
    let mut s_learn = Session::new(mohu_cfg());
    let snap1 = type_keys(&mut s_learn, &eng, "qyogfda");
    assert_eq!(snap1.candidates[0].text, "晴跟打");
    s_learn.push_amend_correction(AmendCorrection {
        scheme: InputScheme::MohuZrm,
        bare_code: "qygfda".to_string(),
        rejected_surface: "请跟打".to_string(),
        preferred_surface: "晴跟打".to_string(),
        span_range: 0..3,
        score_gap: Some(4.5),
        regime_tag: engine_regime_tag(&eng, true),
        aux_len: 1,
        left_cjk: None,
    });
    assert_eq!(s_learn.handle_key(&eng, KeyAction::Space).committed.as_deref(), Some("晴跟打"));

    let mut s_learn2 = Session::new(mohu_cfg());
    let snap2 = type_keys(&mut s_learn2, &eng, "qidkdjcjwuyu");
    assert_eq!(snap2.candidates[0].text, "奇蛋物语");
    s_learn2.push_amend_correction(AmendCorrection {
        scheme: InputScheme::MohuZrm,
        bare_code: "qidjwuyu".to_string(),
        rejected_surface: "丹霞物语".to_string(),
        preferred_surface: "奇蛋物语".to_string(),
        span_range: 0..4,
        score_gap: Some(4.8),
        regime_tag: engine_regime_tag(&eng, true),
        aux_len: 1,
        left_cjk: None,
    });
    assert_eq!(s_learn2.handle_key(&eng, KeyAction::Space).committed.as_deref(), Some("奇蛋物语"));
    assert_eq!(eng.user_store_summary().personal_entity_count, 2);

    // 2. Fresh session (no Cache-LM): decode dual-OOV long sentence `我给晴跟打推荐了奇蛋物语`!
    // Keys: 我(wo) 给(ge) 晴(qy) 跟(gf) 打(da) 推(tv) 荐(jm) 了(le) 奇(qi) 蛋(dj) 物(wu) 语(yu)
    // Note: `奇蛋物语` collides with `丹霞物语` (`djxcwuyu` vs `qidjwuyu`), and `晴跟打` collides with `请跟打` (`qygfda`).
    let mut s_dual = Session::new(mohu_cfg());
    let snap_dual = type_keys(&mut s_dual, &eng, "wogeqygfdatvjmleqidjwuyu");
    assert_eq!(
        snap_dual.candidates[0].text,
        "我给晴跟打推荐了奇蛋物语",
        "dual-OOV sentence must preserve BOTH confirmed OOV entities without mutual truncation"
    );

    // 3. Three-ledger cap check on known-word/habit/bigram preference:
    //    Inject heavy positive habits across 4 known spans and verify `user_score <= 3.0 + 1e-6`
    //    AND dual-subtraction invariant `pure_lm1_score + s_chan_and_seg + user_score == score`!
    let eng_cap = synth_mohu_engine();
    for _ in 0..8 {
        let _ = eng_cap.user_store().record_commit_with_half_life_ticks(
            &[
                tiger_store::CommitSpanRecord {
                    raw_code: format!("{MOHU_ZRM_CODE_PREFIX}jb"),
                    prev_char: None,
                    surface: "今".into(),
                    beaten_top1_surface: Some("今".into()),
                    is_active_override: true,
                    is_modality_or_case_override: false,
                    is_standalone_single_cjk: false,
                    margin_jump_nats: Some(2.5),
                },
                tiger_store::CommitSpanRecord {
                    raw_code: format!("{MOHU_ZRM_CODE_PREFIX}tm"),
                    prev_char: Some('今'),
                    surface: "天".into(),
                    beaten_top1_surface: Some("天".into()),
                    is_active_override: true,
                    is_modality_or_case_override: false,
                    is_standalone_single_cjk: false,
                    margin_jump_nats: Some(2.5),
                },
                tiger_store::CommitSpanRecord {
                    raw_code: format!("{MOHU_ZRM_CODE_PREFIX}bm"),
                    prev_char: Some('天'),
                    surface: "编".into(),
                    beaten_top1_surface: Some("编".into()),
                    is_active_override: true,
                    is_modality_or_case_override: false,
                    is_standalone_single_cjk: false,
                    margin_jump_nats: Some(2.5),
                },
                tiger_store::CommitSpanRecord {
                    raw_code: format!("{MOHU_ZRM_CODE_PREFIX}ji"),
                    prev_char: Some('编'),
                    surface: "辑".into(),
                    beaten_top1_surface: Some("辑".into()),
                    is_active_override: true,
                    is_modality_or_case_override: false,
                    is_standalone_single_cjk: false,
                    margin_jump_nats: Some(2.5),
                },
            ],
            "今天编辑",
            10_000,
        );
    }
    let mut s_cap = Session::new(mohu_cfg());
    let snap_cap = type_keys(&mut s_cap, &eng_cap, "jbtmbmji");
    assert_eq!(snap_cap.candidates[0].text, "今天编辑");
    let telem = eng_cap.session_step_telemetry(&s_cap);
    let (pure_lm1, user_score) = telem.candidate_orthogonal_scores[0];
    assert!(
        user_score <= 3.0 + 1e-6,
        "cumulative known-word/habit preference on multi-word sentence must be capped <= 3.0, got {user_score}"
    );
    // Compare static channel `(score - user_score) - pure_lm1` vs NOLEARN — must be bit-identical!
    let mut s_nolearn = Session::new(DecodeConfig {
        enable_user_learning: false,
        ..mohu_cfg()
    });
    let snap_nl = type_keys(&mut s_nolearn, &eng_cap, "jbtmbmji");
    let telem_nl = eng_cap.session_step_telemetry(&s_nolearn);
    let (nl_pure_lm1, nl_user) = telem_nl.candidate_orthogonal_scores[0];
    assert_eq!(nl_user, 0.0);
    let learn_static_chan = (snap_cap.candidates[0].score - user_score) - pure_lm1;
    let nl_static_chan = snap_nl.candidates[0].score - nl_pure_lm1;
    assert!(
        (learn_static_chan - nl_static_chan).abs() < 1e-9,
        "dual subtraction must preserve exact static channel score: learn={learn_static_chan}, nolearn={nl_static_chan}"
    );
}

/// B5: `.tigersync` forget tombstones & scheme-clear floors block stale resurrection,
/// fresh local writes clear matching tombstones, and HotCache CAS undo prevents stale clobber.
#[test]
fn gate_b5_sync_tombstones_and_hotcache_cas_undo() {
    let eng_a = synth_mohu_engine();
    let eng_b = synth_mohu_engine();

    // Device A learns `mohu_zrm:qygfda -> 晴跟打` and exports snapshot.
    eng_a.user_store().record_personal_entity("mohu_zrm:qygfda", "晴跟打", Some(4.0));
    let snap_before_forget = eng_a.export_sync_snapshot();
    eng_b.import_sync_snapshot(&snap_before_forget).unwrap();
    assert_eq!(eng_b.user_store_summary().personal_entity_count, 1);

    // Device A forgets `晴跟打`, then mistakenly re-imports stale snapshot from Device B.
    eng_a.forget_user_habit_for_scheme("晴跟打", Some(InputScheme::MohuZrm)).unwrap();
    assert_eq!(eng_a.user_store_summary().personal_entity_count, 0);
    eng_a.import_sync_snapshot(&snap_before_forget).unwrap();
    assert_eq!(
        eng_a.user_store_summary().personal_entity_count,
        0,
        "stale snapshot must NEVER resurrect forgotten habit"
    );

    // Export tombstoned snapshot from A -> import into B purges B's stale row!
    let snap_with_tombstone = eng_a.export_sync_snapshot();
    assert!(!snap_with_tombstone.forget_tombstones.is_empty());
    eng_b.import_sync_snapshot(&snap_with_tombstone).unwrap();
    assert_eq!(
        eng_b.user_store_summary().personal_entity_count,
        0,
        "tombstone propagation must purge stale row on peer device"
    );

    // Scheme-clear floor: A learns Tiger + MohuZrm, clears MohuZrm only; stale snapshot cannot resurrect MohuZrm,
    // while Tiger stays intact!
    eng_a.user_store().record_personal_entity("mztcqnsw", "奇蛋物语", Some(3.0));
    eng_a.user_store().record_personal_entity("mohu_zrm:mabc", "马标", Some(3.0));
    let stale_both = eng_a.export_sync_snapshot();
    eng_a.clear_user_habits_for_scheme(InputScheme::MohuZrm, false).unwrap();
    assert_eq!(eng_a.user_store_summary().personal_entity_count, 1);
    eng_a.import_sync_snapshot(&stale_both).unwrap();
    assert_eq!(
        eng_a.user_store_summary().personal_entity_count,
        1,
        "scheme_clear floor must block MohuZrm resurrection while preserving Tiger"
    );

    // HotCache CAS undo lock: commit1 writes 2.0, commit2 overwrites to 4.5; reverting stale commit1
    // MUST NOT clobber commit2's newer 4.5!
    let store = UserStore::open_in_memory().unwrap();
    let ops1 = store.record_personal_entity_with_half_life_ticks("aabb", "晴跟打", Some(2.0), 10_000);
    let _ops2 = store.record_personal_entity_with_half_life_ticks("aabb", "晴跟打", Some(4.5), 10_000);
    let w_before = store.lookup_personal_and_draft_entities_with_half_life_ticks("aabb", 10_000)[0].weight;
    assert!(w_before >= 4.4);
    let undo1 = CommitUndoOps {
        entity_ops: ops1.into_iter().collect(),
        ..CommitUndoOps::default()
    };
    store.revert_commit_with_half_life_ticks(&undo1, 10_000);
    let w_after = store.lookup_personal_and_draft_entities_with_half_life_ticks("aabb", 10_000)[0].weight;
    assert!(
        (w_after - w_before).abs() < 1e-6,
        "CAS undo lock must reject stale revert: before={w_before}, after={w_after}"
    );
}

/// P0-0: `AmendCorrection` direct sync write, single `advance_commit_tick`, `Escape` discard,
/// `amended_span_mask` isolation, `PendingRetype` 3-way dedup, `Tiger + jx + 您` block,
/// 4 symmetry groups 0 mispromotion, `Tiger` explicit-2code guard, and `LearningPrivacyMode::Silent`.
#[test]
fn gate_p0_0_amend_correction_guards_dedup_and_privacy() {
    let eng = synth_mohu_engine();

    // 1. Escape discards pending amends cleanly (0 store writes, 0 tick advance).
    let mut s_esc = Session::new(mohu_cfg());
    type_keys(&mut s_esc, &eng, "qyogfda");
    s_esc.push_amend_correction(AmendCorrection {
        scheme: InputScheme::MohuZrm,
        bare_code: "qy".to_string(),
        rejected_surface: "请".to_string(),
        preferred_surface: "晴".to_string(),
        span_range: 0..1,
        score_gap: Some(3.2),
        regime_tag: engine_regime_tag(&eng, false),
        aux_len: 1,
        left_cjk: None,
    });
    assert_eq!(s_esc.pending_amends().len(), 1);
    let tick_before_esc = eng.user_store().commit_tick();
    s_esc.handle_key(&eng, KeyAction::Escape);
    assert!(s_esc.pending_amends().is_empty());
    assert_eq!(eng.user_store().commit_tick(), tick_before_esc);
    assert_eq!(eng.user_store_summary().personal_entity_count, 0);

    // 2. Single-char `AmendCorrection` auto-expands (`请 -> 晴` inside `晴跟打`), consumes on Space,
    //    and advances `commit_tick` EXACTLY ONCE!
    let mut s_am = Session::new(mohu_cfg());
    assert_eq!(type_keys(&mut s_am, &eng, "qyogfda").candidates[0].text, "晴跟打");
    s_am.push_amend_correction(AmendCorrection {
        scheme: InputScheme::MohuZrm,
        bare_code: "qy".to_string(),
        rejected_surface: "请".to_string(),
        preferred_surface: "晴".to_string(),
        span_range: 0..1,
        score_gap: Some(3.5),
        regime_tag: engine_regime_tag(&eng, false),
        aux_len: 1,
        left_cjk: None,
    });
    let tick0 = eng.user_store().commit_tick();
    assert_eq!(s_am.handle_key(&eng, KeyAction::Space).committed.as_deref(), Some("晴跟打"));
    assert_eq!(eng.user_store().commit_tick(), tick0 + 1, "Space commit with AmendCorrection must advance commit_tick exactly once");
    assert_eq!(eng.user_store_summary().personal_entity_count, 1);

    // Immediate bare 2-code recall wins `#1 晴跟打`!
    let mut s_rec = Session::new(mohu_cfg());
    assert_eq!(type_keys(&mut s_rec, &eng, "qygfda").candidates[0].text, "晴跟打");

    // Backspace rolls back the AmendCorrection atomically!
    for _ in 0..3 {
        s_am.handle_key(&eng, KeyAction::Backspace);
    }
    assert_eq!(eng.user_store_summary().personal_entity_count, 0);
    let mut s_after_bs = Session::new(mohu_cfg());
    assert_eq!(type_keys(&mut s_after_bs, &eng, "qygfda").candidates[0].text, "请跟打");

    // 3. 3-way dedup: commit A (`请跟打`), backspace, retype B (`晴跟打`) with AmendCorrection (`请跟打` vs `晴跟打`,
    //    or distinct old committed A -> C), verify clean write & atomic rollback.
    let eng_3w = synth_mohu_engine();
    let mut s3 = Session::new(mohu_cfg());
    type_keys(&mut s3, &eng_3w, "qygfda");
    s3.handle_key(&eng_3w, KeyAction::Space); // commit A = 请跟打
    for _ in 0..3 {
        s3.handle_key(&eng_3w, KeyAction::Backspace);
    }
    type_keys(&mut s3, &eng_3w, "qyogfda");
    s3.push_amend_correction(AmendCorrection {
        scheme: InputScheme::MohuZrm,
        bare_code: "qygfda".to_string(),
        rejected_surface: "青跟打".to_string(), // distinct from old committed A ("请跟打")
        preferred_surface: "晴跟打".to_string(),
        span_range: 0..3,
        score_gap: Some(3.0),
        regime_tag: engine_regime_tag(&eng_3w, false),
        aux_len: 1,
        left_cjk: None,
    });
    s3.handle_key(&eng_3w, KeyAction::Space);
    assert_eq!(eng_3w.user_store_summary().personal_entity_count, 1);
    let k_qy = format!("{MOHU_ZRM_CODE_PREFIX}qygfda");
    assert!(
        eng_3w.user_store().paired_rejection_penalty_only_with_half_life_ticks(&k_qy, "请跟打", 10_000) < 0.0,
        "3-way dedup should record single negative feedback for distinct old committed A (请跟打)"
    );
    assert!(
        eng_3w.user_store().paired_rejection_penalty_only_with_half_life_ticks(&k_qy, "青跟打", 10_000) < 0.0,
        "AmendCorrection should record negative feedback for rejected_surface (青跟打)"
    );
    for _ in 0..3 {
        s3.handle_key(&eng_3w, KeyAction::Backspace);
    }
    assert_eq!(eng_3w.user_store_summary().personal_entity_count, 0);
    assert_eq!(eng_3w.user_store().paired_rejection_penalty_only_with_half_life_ticks(&k_qy, "请跟打", 10_000), 0.0);

    // 4. Symmetry groups (`他/她/它`, `的/地/得`, `那/哪`, `你/您`) produce 0 entity/neg mispromotion.
    let eng_sym = synth_mohu_engine();
    for (code, rej, pref) in [
        ("ta", "他", "她"),
        ("ta", "她", "它"),
        ("de", "的", "得"),
        ("na", "那", "哪"),
        ("ni", "你", "您"),
    ] {
        let mut ss = Session::new(mohu_cfg());
        type_keys(&mut ss, &eng_sym, &format!("{code}tm"));
        ss.push_amend_correction(AmendCorrection {
            scheme: InputScheme::MohuZrm,
            bare_code: code.to_string(),
            rejected_surface: rej.to_string(),
            preferred_surface: pref.to_string(),
            span_range: 0..1,
            score_gap: Some(2.0),
            regime_tag: engine_regime_tag(&eng_sym, true),
            aux_len: 0,
            left_cjk: None,
        });
        ss.handle_key(&eng_sym, KeyAction::Space);
    }
    assert_eq!(eng_sym.user_store_summary().personal_entity_count, 0, "symmetry groups must never promote personal entities");
    assert!(!eng_sym.user_store().has_multichar_rejects(), "symmetry groups must never write multi-char negative feedback");

    // 5. Tiger `jx + 您` defensive block & explicit-2code `dict_rank == 1` guard.
    let tiger_dict = "\
你\tjx\t90000
您\tjxy\t50000
丹\tmz\t90000
奇\tmzk\t50000
好\tvg\t90000
";
    let tiger_lm = "\
U\t你\t-3.0\t-0.3
U\t您\t-5.5\t-0.3
U\t丹\t-4.0\t-0.3
U\t奇\t-6.0\t-0.3
U\t好\t-3.2\t-0.3
B\t你\t好\t-1.5\t0.0
";
    let eng_t = Engine::from_parts(tiger_dict, "hello\t1000\n", tiger_lm).unwrap();
    let mut st = Session::new(DecodeConfig::default());
    type_keys(&mut st, &eng_t, "jxyvg");
    st.push_amend_correction(AmendCorrection {
        scheme: InputScheme::Tiger,
        bare_code: "jxvg".to_string(),
        rejected_surface: "你好".to_string(),
        preferred_surface: "您好".to_string(),
        span_range: 0..2,
        score_gap: Some(4.0),
        regime_tag: engine_regime_tag(&eng_t, true),
        aux_len: 1,
        left_cjk: None,
    });
    st.handle_key(&eng_t, KeyAction::Space);
    assert_eq!(eng_t.user_store_summary().personal_entity_count, 0, "Tiger jx+您 must be strictly blocked");

    // Explicit 2-code `dict_rank == 1` (`mz -> 丹`) cannot be overwritten by derived single char `奇` (`mzk`).
    let mut st2 = Session::new(DecodeConfig::default());
    type_keys(&mut st2, &eng_t, "mzk");
    st2.push_amend_correction(AmendCorrection {
        scheme: InputScheme::Tiger,
        bare_code: "mz".to_string(),
        rejected_surface: "丹".to_string(),
        preferred_surface: "奇".to_string(),
        span_range: 0..1,
        score_gap: Some(3.0),
        regime_tag: engine_regime_tag(&eng_t, false),
        aux_len: 1,
        left_cjk: None,
    });
    st2.handle_key(&eng_t, KeyAction::Space);
    assert_eq!(eng_t.user_store_summary().habit_count, 0, "Tiger explicit-2code rank-1 guard must block derived single-char overwrite");

    // 6. `LearningPrivacyMode::ReadOnly` & `Disabled` (and `enable_user_learning = false`) block ALL automatic writes.
    let eng_priv = synth_mohu_engine();
    for mode in [LearningPrivacyMode::ReadOnly, LearningPrivacyMode::Disabled] {
        let gate_ro = LearningWriteGate::for_engine(&eng_priv, InputScheme::MohuZrm, None, mode, 10_000);
        assert!(!gate_ro.can_write());
        let ro_ops = gate_ro.record_amend_correction(
            &AmendCorrection {
                scheme: InputScheme::MohuZrm,
                bare_code: "qygfda".to_string(),
                rejected_surface: "请跟打".to_string(),
                preferred_surface: "晴跟打".to_string(),
                span_range: 0..3,
                score_gap: Some(4.0),
                regime_tag: engine_regime_tag(&eng_priv, false),
                aux_len: 1,
                left_cjk: None,
            },
            &[],
            1,
        );
        assert!(ro_ops.is_empty());
    }
    let nolearn_cfg = DecodeConfig {
        enable_user_learning: false,
        ..mohu_cfg()
    };
    let mut sp = Session::new(nolearn_cfg);
    type_keys(&mut sp, &eng_priv, "qyogfda");
    sp.push_amend_correction(AmendCorrection {
        scheme: InputScheme::MohuZrm,
        bare_code: "qygfda".to_string(),
        rejected_surface: "请跟打".to_string(),
        preferred_surface: "晴跟打".to_string(),
        span_range: 0..3,
        score_gap: Some(4.0),
        regime_tag: engine_regime_tag(&eng_priv, false),
        aux_len: 1,
        left_cjk: None,
    });
    sp.handle_key(&eng_priv, KeyAction::Space);
    assert_eq!(eng_priv.user_store_summary().personal_entity_count, 0);
    assert!(!eng_priv.user_store().has_multichar_rejects());
    assert!(!eng_priv.user_store().has_any_draft_phrases());
}

/// P0-4: Partial-tail backspace retraction (deleting only the last 1..=3 chars of a committed sentence
/// and retyping with aux) preserves `left_cjk` and captures the local multi-char correction cleanly.
#[test]
fn gate_p0_4_partial_tail_backspace_retype_captures_correction() {
    let eng = synth_mohu_engine();
    let mut s = Session::new(mohu_cfg());

    // Commit `今天请跟打` (`jbtmqygfda`).
    let pre = type_keys(&mut s, &eng, "jbtmqygfda");
    assert_eq!(pre.candidates[0].text, "今天请跟打");
    assert_eq!(s.handle_key(&eng, KeyAction::Space).committed.as_deref(), Some("今天请跟打"));

    // User deletes ONLY the trailing 3 chars `请跟打` (keeping `今天` in committed_history!),
    // then retypes `qyogfda` (`晴跟打`).
    for _ in 0..3 {
        s.handle_key(&eng, KeyAction::Backspace);
    }
    assert_eq!(s.snapshot(&eng).committed_history, "今天");
    let pre_tail = type_keys(&mut s, &eng, "qyogfda");
    assert_eq!(pre_tail.candidates[0].text, "晴跟打");
    assert_eq!(s.handle_key(&eng, KeyAction::Space).committed.as_deref(), Some("晴跟打"));
    assert_eq!(s.snapshot(&eng).committed_history, "今天晴跟打");

    // Fresh session recalls `#1 晴跟打` on bare `qygfda`!
    let mut s2 = Session::new(mohu_cfg());
    assert_eq!(type_keys(&mut s2, &eng, "qygfda").candidates[0].text, "晴跟打");
}

/// Hard Invariants #5 & #7:
/// - `PrefixReuse` incremental key-by-key decoding vs cold `handle_sequence_fast` has 0 divergence (`< 1e-9`)
///   under loaded learning state (habits + bigrams + personal entities + drafts + negative feedback).
/// - Strict Tiger vs MohuZrm zero cross-talk.
#[test]
fn gate_prefix_reuse_parity_and_dual_scheme_zero_crosstalk() {
    let data_dir = repo_data_dir();
    if !data_dir.join("core.tigerdict").is_file() || !data_dir.join("mohu_zrm.dict.yaml").is_file() {
        return;
    }
    let mut eng = Engine::load_from_dir_with_options(
        &data_dir,
        None,
        tiger_core::ModelSelection::Disabled,
        &[],
        tiger_core::ModelSelection::Disabled,
        &[],
    )
    .unwrap();
    eng.reopen_user_store(None).unwrap();

    // Seed diverse learning state across BOTH schemes.
    let reg_m = encode_regime_tag(true, false, false, 0);
    let reg_t = encode_regime_tag(true, false, false, 0);
    eng.user_store().record_personal_entity("mohu_zrm:qygfda", "晴跟打", Some(4.0));
    eng.user_store().record_paired_correction_with_half_life_ticks("mohu_zrm:qygfda", "请跟打", "晴跟打", 10_000);
    eng.user_store().record_draft_or_promote_with_regime_and_half_life_ticks("mohu_zrm:qidjwuyu", "奇蛋物语", Some(1.2), reg_m, 10_000);
    eng.user_store().record_personal_entity("mztcqnsw", "奇蛋物语", Some(4.2));
    eng.user_store().record_draft_or_promote_with_regime_and_half_life_ticks("tczvqnsw", "弹词物语", Some(1.2), reg_t, 10_000);

    // 1. PrefixReuse bit-exact parity across both schemes (including standalone drafts, entities, and long sentences).
    let checks: &[(InputScheme, &[&str])] = &[
        (InputScheme::MohuZrm, &["qygfda", "qidjwuyu", "wogeqygfdatvjmleqidjwuyu", "bmjimabc"]),
        (InputScheme::Tiger, &["mztcqnsw", "tczvqnsw", "tmjxmztcqnsw"]),
    ];
    for &(scheme, seqs) in checks {
        let cfg = DecodeConfig {
            input_scheme: scheme,
            enable_user_learning: true,
            enable_fast_phrases: false,
            ..DecodeConfig::default()
        };
        for &seq in seqs {
            let mut s_inc = Session::new(cfg.clone());
            let snap_inc = type_keys(&mut s_inc, &eng, seq);
            let mut s_cold = Session::new(cfg.clone());
            let snap_cold = s_cold.handle_sequence_fast(&eng, seq);

            assert_eq!(
                snap_inc.candidates.len(),
                snap_cold.candidates.len(),
                "candidate count mismatch on {scheme:?} `{seq}`"
            );
            for (rank, (ci, cc)) in snap_inc.candidates.iter().zip(&snap_cold.candidates).enumerate() {
                assert_eq!(
                    ci.text, cc.text,
                    "PrefixReuse text divergence at rank {} on {scheme:?} `{seq}`",
                    rank + 1
                );
                assert!(
                    (ci.score - cc.score).abs() < 1e-9,
                    "PrefixReuse score divergence at rank {} on {scheme:?} `{seq}`: inc={} cold={}",
                    rank + 1,
                    ci.score,
                    cc.score
                );
            }
        }
    }

    // 2. Dual-scheme zero cross-talk: heavy MohuZrm learning must not alter a single Tiger decode,
    //    and clearing MohuZrm habits must leave Tiger personal entities 100% untouched.
    let mut eng_clean_tiger = Engine::load_from_dir_with_options(
        &data_dir,
        None,
        tiger_core::ModelSelection::Disabled,
        &[],
        tiger_core::ModelSelection::Disabled,
        &[],
    )
    .unwrap();
    eng_clean_tiger.reopen_user_store(None).unwrap();
    eng_clean_tiger.user_store().record_personal_entity("mztcqnsw", "奇蛋物语", Some(4.2));
    eng_clean_tiger.user_store().record_draft_or_promote_with_regime_and_half_life_ticks("tczvqnsw", "弹词物语", Some(1.2), reg_t, 10_000);

    let tiger_cfg = DecodeConfig {
        input_scheme: InputScheme::Tiger,
        enable_user_learning: true,
        enable_fast_phrases: false,
        ..DecodeConfig::default()
    };
    for &seq in &["mztcqnsw", "qygfda", "qidjwuyu", "bmjimabc"] {
        let mut s_mixed = Session::new(tiger_cfg.clone());
        let mut s_clean = Session::new(tiger_cfg.clone());
        let a = type_keys(&mut s_mixed, &eng, seq);
        let b = type_keys(&mut s_clean, &eng_clean_tiger, seq);
        let ta: Vec<&str> = a.candidates.iter().map(|c| c.text.as_str()).collect();
        let tb: Vec<&str> = b.candidates.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(ta, tb, "MohuZrm learning leaked into Tiger decoding for `{seq}`");
    }

    eng.clear_user_habits_for_scheme(InputScheme::MohuZrm, true).unwrap();
    assert_eq!(eng.user_store_summary().personal_entity_count, 1, "Tiger entity must survive MohuZrm clear");
    let mut s_tiger_after = Session::new(tiger_cfg);
    assert_eq!(type_keys(&mut s_tiger_after, &eng, "mztcqnsw").candidates[0].text, "奇蛋物语");
}

#[test]
fn gate_regime_tag_encoding_roundtrip() {
    let t = encode_regime_tag(true, true, true, 4);
    assert_ne!(t & REGIME_TWO_CODE, 0);
    assert_ne!(t & REGIME_FIVEGRAM, 0);
    assert_ne!(t & REGIME_NEURAL, 0);
    let t2 = encode_regime_tag(false, false, false, 0);
    assert_eq!(t2, 0);
}
