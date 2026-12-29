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
    CommitUndoOps, DraftWriteMode, LearningCommitBatch, UserStore, CROSS_REGIME_JUMP_CAP_NATS,
    DRAFT_TTL_TICKS, MAX_DRAFT_FANOUT_PER_CODE, MOHU_ZRM_CODE_PREFIX,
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

    // 0. Rejection-alone proof across `Zh`, `ZhPhrase`, `ZhCompound2`, and known-word isolation
    //    (ZERO personal_entities / code_habits / user_bigrams seeded!).
    {
        // (a) `Zh` tail (`请跟` inside `今天请跟`): pure-negative rejection fires on `Zh` edge
        //     without boosting `晴跟`!
        let eng_zh = synth_mohu_engine();
        let mut s_b = Session::new(mohu_cfg());
        let before = type_keys(&mut s_b, &eng_zh, "jbtmqygf");
        let rej_before = before.candidates.iter().find(|c| c.text == "今天请跟").expect("今天请跟 baseline").score;
        let pref_before = before.candidates.iter().find(|c| c.text == "今天晴跟").map(|c| c.score);

        eng_zh.user_store().record_paired_correction_with_half_life_ticks(
            &format!("{MOHU_ZRM_CODE_PREFIX}qygf"),
            "请跟",
            "晴跟",
            10_000,
        );
        let mut s_a = Session::new(mohu_cfg());
        let after = type_keys(&mut s_a, &eng_zh, "jbtmqygf");
        let rej_after = after.candidates.iter().find(|c| c.text == "今天请跟").expect("今天请跟 after").score;
        assert!(
            rej_after < rej_before - 0.5,
            "rejection-alone must penalize `Zh` tail path 请跟: before={rej_before}, after={rej_after}"
        );
        if let (Some(pb), Some(pa)) = (pref_before, after.candidates.iter().find(|c| c.text == "今天晴跟").map(|c| c.score)) {
            assert!(
                (pa - pb).abs() < 1e-9,
                "pure-negative rejection must add 0.0 positive boost to 晴跟: before={pb}, after={pa}"
            );
        }

        // (b) `ZhPhrase` tail (`请跟打` inside `今天请跟打`, where `跟打` is a `W` phrase).
        let eng_ph = synth_mohu_engine();
        let mut sp_b = Session::new(mohu_cfg());
        let ph_before = type_keys(&mut sp_b, &eng_ph, "jbtmqygfda")
            .candidates.iter().find(|c| c.text == "今天请跟打").expect("今天请跟打 baseline").score;
        eng_ph.user_store().record_paired_correction_with_half_life_ticks(
            &format!("{MOHU_ZRM_CODE_PREFIX}qygfda"),
            "请跟打",
            "晴跟打",
            10_000,
        );
        let mut sp_a = Session::new(mohu_cfg());
        let ph_after = type_keys(&mut sp_a, &eng_ph, "jbtmqygfda")
            .candidates.iter().find(|c| c.text == "今天请跟打").expect("今天请跟打 after").score;
        assert!(
            ph_after < ph_before - 0.5,
            "rejection-alone must penalize `ZhPhrase` tail path 请跟打: before={ph_before}, after={ph_after}"
        );

        // (c) `ZhCompound2` tail: build a minimal Tiger 2-code engine where `戊` has active 2-code
        //     dict_rank == 4 and `W\t戊己\t2.4` indexes `戊己` into `compound2`, then seed ONLY
        //     rejection on non-known 3-char `甲戊己` (`aabbcc`) inside `天甲戊己` (`ddaabbcc`).
        let c2_dict = "\
天\tdd\t90000
甲\taa\t90000
乙\tbb\t90000
丙\tbb\t80000
丁\tbb\t70000
戊\tbb\t60000
己\tcc\t90000
";
        let c2_lm = "\
U\t天\t-3.2\t-0.3
U\t甲\t-3.5\t-0.3
U\t乙\t-3.5\t-0.3
U\t丙\t-4.0\t-0.3
U\t丁\t-4.2\t-0.3
U\t戊\t-4.5\t-0.3
U\t己\t-3.5\t-0.3
B\t天\t甲\t-1.6\t0.0
B\t甲\t戊\t-1.6\t0.0
B\t戊\t己\t-1.2\t0.0
W\t戊己\t2.4
";
        let eng_c2 = Engine::from_parts(c2_dict, "hello\t1000\n", c2_lm).unwrap();
        let mut sc_b = Session::new(DecodeConfig::default());
        let c2_before = type_keys(&mut sc_b, &eng_c2, "ddaabbcc")
            .candidates.iter().find(|c| c.text == "天甲戊己").expect("天甲戊己 baseline").score;
        eng_c2.user_store().record_paired_correction_with_half_life_ticks("aabbcc", "甲戊己", "甲乙己", 10_000);
        let mut sc_a = Session::new(DecodeConfig::default());
        let c2_after = type_keys(&mut sc_a, &eng_c2, "ddaabbcc")
            .candidates.iter().find(|c| c.text == "天甲戊己").expect("天甲戊己 after").score;
        assert!(
            c2_after < c2_before - 0.5,
            "rejection-alone must penalize `ZhCompound2` tail path 甲戊己: before={c2_before}, after={c2_after}"
        );

        // (d) Known-word isolation under rejection-alone: standalone `mabc` penalizes `码表`,
        //     while embedded `bmjimabc` (`编辑码表`) receives strictly 0.0 DP penalty!
        let eng_kw = synth_mohu_engine();
        let mut sk_s0 = Session::new(mohu_cfg());
        let kw_stand_b = type_keys(&mut sk_s0, &eng_kw, "mabc")
            .candidates.iter().find(|c| c.text == "码表").expect("码表 standalone baseline").score;
        let mut sk_l0 = Session::new(mohu_cfg());
        let kw_long_b = type_keys(&mut sk_l0, &eng_kw, "bmjimabc")
            .candidates.iter().find(|c| c.text == "编辑码表").expect("编辑码表 baseline").score;
        eng_kw.user_store().record_paired_correction_with_half_life_ticks(
            &format!("{MOHU_ZRM_CODE_PREFIX}mabc"),
            "码表",
            "马标",
            10_000,
        );
        let mut sk_s1 = Session::new(mohu_cfg());
        let kw_stand_a = type_keys(&mut sk_s1, &eng_kw, "mabc")
            .candidates.iter().find(|c| c.text == "码表").expect("码表 standalone after").score;
        let mut sk_l1 = Session::new(mohu_cfg());
        let kw_long_a = type_keys(&mut sk_l1, &eng_kw, "bmjimabc")
            .candidates.iter().find(|c| c.text == "编辑码表").expect("编辑码表 after").score;
        assert!(
            kw_stand_a < kw_stand_b - 0.5,
            "standalone known-word rejection must penalize 码表: before={kw_stand_b}, after={kw_stand_a}"
        );
        assert!(
            (kw_long_a - kw_long_b).abs() < 1e-9,
            "known-word rejection must NOT penalize embedded 编辑码表: before={kw_long_b}, after={kw_long_a}"
        );
    }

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
        eng.user_store().query_bigram_bonus_for_scheme_with_half_life_ticks(InputScheme::MohuZrm, '晴', '跟', 10_000),
        0.0,
        "internal pair 晴->跟 must not triple-stack into user_bigrams"
    );

    // 2. Same-code multi-character selection (`mabc`: `#1 码表` -> select `马标`, where BOTH
    //    internal chars `马` and `标` diverge from `#1` and WOULD otherwise write ctx_habits + user_bigrams).
    let eng_sel = synth_mohu_engine();
    let mut s_sel = Session::new(mohu_cfg());
    let snap_sel = type_keys(&mut s_sel, &eng_sel, "mabc");
    assert_eq!(snap_sel.candidates[0].text, "码表");
    let mb_idx = snap_sel.candidates.iter().position(|c| c.text == "马标").expect("马标 candidate");
    assert_eq!(
        s_sel.handle_key(&eng_sel, KeyAction::SelectCandidate { index: mb_idx + 1 }).committed.as_deref(),
        Some("马标")
    );
    assert_eq!(eng_sel.user_store_summary().personal_entity_count, 1, "should admit personal entity 马标");
    assert_eq!(
        eng_sel.user_store().query_span_delta_with_half_life_ticks(None, &format!("{MOHU_ZRM_CODE_PREFIX}ma"), "马", 10_000),
        0.0,
        "internal char 马 must not triple-stack into ctx_habits"
    );
    assert_eq!(
        eng_sel.user_store().query_span_delta_with_half_life_ticks(Some('马'), &format!("{MOHU_ZRM_CODE_PREFIX}bc"), "标", 10_000),
        0.0,
        "internal char 标 must not triple-stack into ctx_habits"
    );
    assert_eq!(
        eng_sel.user_store().query_bigram_bonus_for_scheme_with_half_life_ticks(InputScheme::MohuZrm, '马', '标', 10_000),
        0.0,
        "internal pair 马->标 must not triple-stack into user_bigrams"
    );

    // 3. B12 Partial-tail override: commit `fwjj -> 费尽`, backspace 1 char (`尽`), retype `jj`,
    //    and explicitly select `劲` (`#2` on `jj`). Partial-tail expansion creates entity `费劲`,
    //    and MUST suppress per-span contextual habit `(费, jj) -> 劲` AND bigram `费 -> 劲`!
    let eng_pt = synth_mohu_engine();
    let mut s_pt = Session::new(mohu_cfg());
    assert_eq!(type_keys(&mut s_pt, &eng_pt, "fwjj").candidates[0].text, "费尽");
    assert_eq!(s_pt.handle_key(&eng_pt, KeyAction::Space).committed.as_deref(), Some("费尽"));
    s_pt.handle_key(&eng_pt, KeyAction::Backspace); // delete ONLY `尽`, leaving `费`
    let snap_jj = type_keys(&mut s_pt, &eng_pt, "jj");
    let jin_idx = snap_jj.candidates.iter().position(|c| c.text == "劲").expect("劲 on jj");
    assert!(jin_idx >= 1, "劲 must be an active non-#1 override on jj");
    assert_eq!(
        s_pt.handle_key(&eng_pt, KeyAction::SelectCandidate { index: jin_idx + 1 }).committed.as_deref(),
        Some("劲")
    );
    assert_eq!(eng_pt.user_store_summary().personal_entity_count, 1, "partial-tail override should admit 费劲");
    assert_eq!(
        eng_pt.user_store().query_span_delta_with_half_life_ticks(Some('费'), &format!("{MOHU_ZRM_CODE_PREFIX}jj"), "劲", 10_000),
        0.0,
        "B12: partial-tail expanded internal member 劲 must NOT triple-stack into ctx_habits"
    );
    assert_eq!(
        eng_pt.user_store().query_bigram_bonus_for_scheme_with_half_life_ticks(InputScheme::MohuZrm, '费', '劲', 10_000),
        0.0,
        "B12: partial-tail expanded pair 费->劲 must NOT triple-stack into user_bigrams"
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

    // 5. Tiger `jx + 您` defensive block (with non-symmetry positive control) &
    //    embedded explicit-2code `dict_rank == 1` guard (M7, with positive control).
    let tiger_dict = "\
你\tjx\t90000
基\tjx\t60000
计\tjxk\t55000
您\tjxy\t50000
丹\tmz\t90000
奇\tmzk\t50000
甲\tqpa\t60000
乙\tqpb\t55000
好\tvg\t90000
";
    let tiger_lm = "\
U\t你\t-3.0\t-0.3
U\t基\t-4.2\t-0.3
U\t计\t-4.5\t-0.3
U\t您\t-5.5\t-0.3
U\t丹\t-4.0\t-0.3
U\t奇\t-6.0\t-0.3
U\t甲\t-4.2\t-0.3
U\t乙\t-4.5\t-0.3
U\t好\t-3.2\t-0.3
B\t你\t好\t-1.5\t0.0
B\t基\t好\t-2.0\t0.0
";
    let eng_t = Engine::from_parts(tiger_dict, "hello\t1000\n", tiger_lm).unwrap();
    // (a) `基好 -> 您好` bypasses symmetry (基/您 are NOT a symmetry pair), exercising the dedicated
    //     Tiger `jx + 您` defensive guard directly!
    let mut st = Session::new(DecodeConfig::default());
    assert_eq!(type_keys(&mut st, &eng_t, "jxyvg").candidates[0].text, "您好");
    st.push_amend_correction(AmendCorrection {
        scheme: InputScheme::Tiger,
        bare_code: "jxvg".to_string(),
        rejected_surface: "基好".to_string(),
        preferred_surface: "您好".to_string(),
        span_range: 0..2,
        score_gap: Some(4.0),
        regime_tag: engine_regime_tag(&eng_t, true),
        aux_len: 1,
        left_cjk: None,
    });
    st.handle_key(&eng_t, KeyAction::Space);
    assert_eq!(eng_t.user_store_summary().personal_entity_count, 0, "Tiger jx+您 must be strictly blocked even outside symmetry pairs");

    // Positive control for (a): `基好 -> 计好` on the exact same `jxvg` bare code succeeds!
    let eng_t_pos = Engine::from_parts(tiger_dict, "hello\t1000\n", tiger_lm).unwrap();
    let mut st_pos = Session::new(DecodeConfig::default());
    assert_eq!(type_keys(&mut st_pos, &eng_t_pos, "jxkvg").candidates[0].text, "计好");
    st_pos.push_amend_correction(AmendCorrection {
        scheme: InputScheme::Tiger,
        bare_code: "jxvg".to_string(),
        rejected_surface: "基好".to_string(),
        preferred_surface: "计好".to_string(),
        span_range: 0..2,
        score_gap: Some(4.0),
        regime_tag: engine_regime_tag(&eng_t_pos, true),
        aux_len: 1,
        left_cjk: None,
    });
    st_pos.handle_key(&eng_t_pos, KeyAction::Space);
    assert_eq!(eng_t_pos.user_store_summary().personal_entity_count, 1, "positive control 基好->计好 on jxvg must succeed");

    // (b) M7 + R-B9 Embedded explicit-2code `dict_rank == 1` guard: `mz -> 丹` is explicit 2-code rank 1,
    //     while `奇` is derived 3-code `mzk`. Amending `丹 -> 奇` inside `奇好` (`mzkvg`) MUST be
    //     blocked BEFORE single-char expansion turns it into `mzvg -> 奇好`, for BOTH accepted code
    //     representations (`bare_code = "mz"` AND 3-key `bare_code = "mzk"`)!
    for bad_code in ["mz", "mzk"] {
        let mut st2 = Session::new(DecodeConfig::default());
        assert_eq!(type_keys(&mut st2, &eng_t, "mzkvg").candidates[0].text, "奇好");
        st2.push_amend_correction(AmendCorrection {
            scheme: InputScheme::Tiger,
            bare_code: bad_code.to_string(),
            rejected_surface: "丹".to_string(),
            preferred_surface: "奇".to_string(),
            span_range: 0..1,
            score_gap: Some(3.0),
            regime_tag: engine_regime_tag(&eng_t, false),
            aux_len: 1,
            left_cjk: None,
        });
        st2.handle_key(&eng_t, KeyAction::Space);
        assert_eq!(
            eng_t.user_store_summary().personal_entity_count,
            0,
            "M7/R-B9: embedded explicit-2code rank-1 guard must block bare_code=`{bad_code}` 丹->奇 inside 奇好"
        );
        assert_eq!(eng_t.user_store_summary().habit_count, 0);
    }

    // Positive control for (b): `qp` has NO explicit 2-code (`甲=qpa`, `乙=qpb` are both derived 3-code),
    // so amending `甲 -> 乙` inside `乙好` (`qpbvg`) expands to `qpvg -> 乙好` and SUCCEEDS for BOTH
    // 2-key `bare_code = "qp"` and 3-key `bare_code = "qpb"`!
    for ok_code in ["qp", "qpb"] {
        let eng_ok = Engine::from_parts(tiger_dict, "hello\t1000\n", tiger_lm).unwrap();
        let mut st2_pos = Session::new(DecodeConfig::default());
        assert_eq!(type_keys(&mut st2_pos, &eng_ok, "qpbvg").candidates[0].text, "乙好");
        st2_pos.push_amend_correction(AmendCorrection {
            scheme: InputScheme::Tiger,
            bare_code: ok_code.to_string(),
            rejected_surface: "甲".to_string(),
            preferred_surface: "乙".to_string(),
            span_range: 0..1,
            score_gap: Some(3.0),
            regime_tag: engine_regime_tag(&eng_ok, false),
            aux_len: 1,
            left_cjk: None,
        });
        st2_pos.handle_key(&eng_ok, KeyAction::Space);
        assert_eq!(
            eng_ok.user_store_summary().personal_entity_count,
            1,
            "positive control: non-explicit-short bare_code=`{ok_code}` 甲->乙 inside 乙好 must expand and succeed"
        );
    }

    // 6. `LearningPrivacyMode::ReadOnly` & `Disabled` block ALL writes even with VALID `committed_spans`,
    //    while `ReadWrite` with the exact same AmendCorrection & `committed_spans` succeeds (positive control).
    let eng_priv = synth_mohu_engine();
    let mut s_spans = Session::new(mohu_cfg());
    let valid_spans = type_keys(&mut s_spans, &eng_priv, "qyogfda").candidates[0].spans.clone();
    assert_eq!(valid_spans.len(), 3, "expected 3 valid spans for 晴跟打");
    let valid_amend = AmendCorrection {
        scheme: InputScheme::MohuZrm,
        bare_code: "qygfda".to_string(),
        rejected_surface: "请跟打".to_string(),
        preferred_surface: "晴跟打".to_string(),
        span_range: 0..3,
        score_gap: Some(4.0),
        regime_tag: engine_regime_tag(&eng_priv, false),
        aux_len: 1,
        left_cjk: None,
    };
    for mode in [LearningPrivacyMode::ReadOnly, LearningPrivacyMode::Disabled] {
        let gate_ro = LearningWriteGate::for_engine(&eng_priv, InputScheme::MohuZrm, None, mode, 10_000);
        assert!(!gate_ro.can_write());
        let ro_ops = gate_ro.record_amend_correction(&valid_amend, &valid_spans, 1);
        assert!(ro_ops.is_empty(), "{mode:?} must produce empty ops even with valid spans");
        assert_eq!(eng_priv.user_store_summary().personal_entity_count, 0);
    }
    let nolearn_cfg = DecodeConfig {
        enable_user_learning: false,
        ..mohu_cfg()
    };
    let mut sp = Session::new(nolearn_cfg);
    type_keys(&mut sp, &eng_priv, "qyogfda");
    sp.push_amend_correction(valid_amend.clone());
    sp.handle_key(&eng_priv, KeyAction::Space);
    assert_eq!(eng_priv.user_store_summary().personal_entity_count, 0);
    assert!(!eng_priv.user_store().has_multichar_rejects());
    assert!(!eng_priv.user_store().has_any_draft_phrases());

    // Positive control: `LearningPrivacyMode::ReadWrite` with the exact same `valid_amend` & `valid_spans` writes!
    let gate_rw = LearningWriteGate::for_engine(&eng_priv, InputScheme::MohuZrm, None, LearningPrivacyMode::ReadWrite, 10_000);
    assert!(gate_rw.can_write());
    let rw_ops = gate_rw.record_amend_correction(&valid_amend, &valid_spans, 1);
    assert!(!rw_ops.is_empty(), "ReadWrite positive control must produce non-empty CommitUndoOps");
    assert_eq!(eng_priv.user_store_summary().personal_entity_count, 1);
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
    // R-M12: Permit compiling from tracked dictionary sources on clean checkouts instead of
    // requiring untracked `core.tigerdict`, and isolate user_dir from initial construction so the
    // real `data/user_habits.db` is never opened or mutated.
    assert!(
        data_dir.join("core.tigerdict").is_file()
            || data_dir.join("tigress.dict.yaml").is_file()
            || data_dir.join("tiger.dict.yaml").is_file(),
        "required Tiger dictionary asset missing in {}",
        data_dir.display()
    );
    assert!(
        data_dir.join("mohu_zrm.dict.yaml").is_file(),
        "required asset mohu_zrm.dict.yaml missing in {}",
        data_dir.display()
    );
    let tmp_eng = TempDirGuard::new("parity_main");
    let mut eng = Engine::load_from_dir_with_options(
        &data_dir,
        Some(&tmp_eng.0),
        tiger_core::ModelSelection::Disabled,
        &[],
        tiger_core::ModelSelection::Disabled,
        &[],
    )
    .unwrap();
    eng.reopen_user_store(None).unwrap();

    // Drive REAL MohuZrm gestures via `Session` to populate ALL learning tables under `mohu_zrm:`:
    // personal_entities, negative_feedback, draft_phrases, code_habits, AND scheme-namespaced user_bigrams!
    let reg_m = encode_regime_tag(true, false, false, 0);
    let reg_t = encode_regime_tag(true, false, false, 0);
    // 1) Contextual 2-char single-span selection in MohuZrm -> writes `mohu_zrm:` `code_habits` + `user_bigrams`!
    let mut s_m_ctx = Session::new(mohu_cfg());
    let snap_fw = type_keys(&mut s_m_ctx, &eng, "fzto");
    assert_eq!(snap_fw.candidates[0].text, "费", "4-code fzto must yield 费");
    s_m_ctx.handle_key(&eng, KeyAction::Space);
    let snap_jj = type_keys(&mut s_m_ctx, &eng, "jn");
    let jin_idx = snap_jj
        .candidates
        .iter()
        .enumerate()
        .skip(1)
        .find(|(_, c)| c.text.chars().count() == 1)
        .map(|(i, _)| i)
        .expect("non-#1 single CJK char on Mohu jn");
    let learned_second_char = snap_jj.candidates[jin_idx].text.chars().next().unwrap();
    s_m_ctx.handle_key(&eng, KeyAction::SelectCandidate { index: jin_idx + 1 });
    assert!(
        eng.user_store().query_bigram_bonus_for_scheme_with_half_life_ticks(
            InputScheme::MohuZrm,
            '费',
            learned_second_char,
            10_000,
        ) > 0.0,
        "MohuZrm contextual gesture must populate MohuZrm user_bigram 费->{learned_second_char}"
    );
    assert_eq!(
        eng.user_store().query_bigram_bonus_for_scheme_with_half_life_ticks(
            InputScheme::Tiger,
            '费',
            learned_second_char,
            10_000,
        ),
        0.0,
        "B6: MohuZrm bigram must NOT bleed into Tiger bigram query"
    );

    // 2) Real MohuZrm retype + draft + Tiger entity/draft.
    let mut s_m_ret = Session::new(mohu_cfg());
    type_keys(&mut s_m_ret, &eng, "qygfda");
    s_m_ret.handle_key(&eng, KeyAction::Space);
    for _ in 0..3 {
        s_m_ret.handle_key(&eng, KeyAction::Backspace);
    }
    type_keys(&mut s_m_ret, &eng, "qyogfda");
    s_m_ret.handle_key(&eng, KeyAction::Space);
    eng.user_store().record_draft_or_promote_with_regime_and_half_life_ticks("mohu_zrm:qidjwuyu", "奇蛋物语", Some(1.2), reg_m, 10_000);
    eng.user_store().record_personal_entity("mztcqnsw", "奇蛋物语", Some(4.2));
    eng.user_store().record_draft_or_promote_with_regime_and_half_life_ticks("tczvqnsw", "弹词物语", Some(1.2), reg_t, 10_000);
    assert!(eng.user_store_summary().habit_count > 0 && eng.user_store_summary().bigram_count > 0);

    // 1. PrefixReuse bit-exact parity across both schemes (including standalone drafts, entities, habits, bigrams, and long sentences).
    let checks: &[(InputScheme, &[&str])] = &[
        (InputScheme::MohuZrm, &["qygfda", "qidjwuyu", "fwjj", "wogeqygfdatvjmleqidjwuyu", "bmjimabc"]),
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

    // 2. Dual-scheme zero cross-talk: heavy MohuZrm learning (including real `费->{learned_second_char}`
    //    bigram) must not alter Tiger candidate TEXT OR SCORES (`< 1e-9`)!
    let tmp_clean = TempDirGuard::new("parity_clean");
    let mut eng_clean_tiger = Engine::load_from_dir_with_options(
        &data_dir,
        Some(&tmp_clean.0),
        tiger_core::ModelSelection::Disabled,
        &[],
        tiger_core::ModelSelection::Disabled,
        &[],
    )
    .unwrap();
    eng_clean_tiger.reopen_user_store(None).unwrap();
    eng_clean_tiger.user_store().record_personal_entity("mztcqnsw", "奇蛋物语", Some(4.2));
    eng_clean_tiger.user_store().record_draft_or_promote_with_regime_and_half_life_ticks("tczvqnsw", "弹词物语", Some(1.2), reg_t, 10_000);

    // Encode `费{learned_second_char}` in Tiger so the exact MohuZrm bigram pair is evaluated by Tiger!
    let tiger_bigram_word = format!("费{learned_second_char}");
    let tiger_bigram_keys = eng.encode_sentence_hint_for_scheme(&tiger_bigram_word, false, InputScheme::Tiger);
    assert!(!tiger_bigram_keys.is_empty());

    let tiger_cfg = DecodeConfig {
        input_scheme: InputScheme::Tiger,
        enable_user_learning: true,
        enable_fast_phrases: false,
        ..DecodeConfig::default()
    };
    let tiger_seqs = [
        "mztcqnsw",
        "qygfda",
        "qidjwuyu",
        "bmjimabc",
        tiger_bigram_keys.as_str(),
    ];
    for &seq in &tiger_seqs {
        let mut s_mixed = Session::new(tiger_cfg.clone());
        let mut s_clean = Session::new(tiger_cfg.clone());
        let a = type_keys(&mut s_mixed, &eng, seq);
        let b = type_keys(&mut s_clean, &eng_clean_tiger, seq);
        assert_eq!(a.candidates.len(), b.candidates.len(), "candidate count diverged on Tiger `{seq}`");
        for (rank, (ca, cb)) in a.candidates.iter().zip(&b.candidates).enumerate() {
            assert_eq!(ca.text, cb.text, "MohuZrm leaked into Tiger text at rank {} on `{seq}`", rank + 1);
            assert!(
                (ca.score - cb.score).abs() < 1e-9,
                "B6: MohuZrm leaked into Tiger score at rank {} on `{seq}`: mixed={} clean={}",
                rank + 1,
                ca.score,
                cb.score
            );
        }
    }

    // 3. `.tigersync` roundtrip preserves scheme isolation for bigrams/habits/entities!
    let snap_sync = eng.export_sync_snapshot();
    let tmp_imp = TempDirGuard::new("parity_imp");
    let mut eng_imported = Engine::load_from_dir_with_options(
        &data_dir,
        Some(&tmp_imp.0),
        tiger_core::ModelSelection::Disabled,
        &[],
        tiger_core::ModelSelection::Disabled,
        &[],
    )
    .unwrap();
    eng_imported.reopen_user_store(None).unwrap();
    eng_imported.import_sync_snapshot(&snap_sync).unwrap();
    assert!(
        eng_imported.user_store().query_bigram_bonus_for_scheme_with_half_life_ticks(
            InputScheme::MohuZrm,
            '费',
            learned_second_char,
            10_000,
        ) > 0.0
    );
    assert_eq!(
        eng_imported.user_store().query_bigram_bonus_for_scheme_with_half_life_ticks(
            InputScheme::Tiger,
            '费',
            learned_second_char,
            10_000,
        ),
        0.0
    );
    // Tiger scores on imported engine match clean Tiger (modulo non-synced local Tiger draft `tczvqnsw`).
    let mut s_imp_bg = Session::new(tiger_cfg.clone());
    let mut s_cln_bg = Session::new(tiger_cfg.clone());
    let a_bg = type_keys(&mut s_imp_bg, &eng_imported, &tiger_bigram_keys);
    let b_bg = type_keys(&mut s_cln_bg, &eng_clean_tiger, &tiger_bigram_keys);
    for (ca, cb) in a_bg.candidates.iter().zip(&b_bg.candidates) {
        assert_eq!(ca.text, cb.text);
        assert!((ca.score - cb.score).abs() < 1e-9, "sync import leaked MohuZrm bigram into Tiger score");
    }

    // 4. Clearing MohuZrm removes MohuZrm bigrams, habits, entities, drafts, and rejects while leaving Tiger untouched!
    let cleared = eng.clear_user_habits_for_scheme(InputScheme::MohuZrm, true).unwrap();
    assert!(cleared >= 3, "MohuZrm clear should report removed records across tables, got {cleared}");
    assert_eq!(eng.user_store_summary().bigram_count, 0, "MohuZrm bigrams must be cleared");
    assert_eq!(eng.user_store_summary().personal_entity_count, 1, "Tiger entity must survive MohuZrm clear");
    let mut s_tiger_after = Session::new(tiger_cfg);
    assert_eq!(type_keys(&mut s_tiger_after, &eng, "mztcqnsw").candidates[0].text, "奇蛋物语");
}

/// B7: Advancing logical `commit_tick` without mutating `store_revision` (e.g. via ordinary
/// passive Top-1 Space commits on Session B) MUST invalidate exact & prefix caches on Session A
/// so an expired draft disappears immediately and matches cold decode bit-for-bit.
#[test]
fn gate_b7_tick_advance_invalidates_exact_and_prefix_cache() {
    let eng = synth_mohu_engine();
    let reg = encode_regime_tag(true, false, false, 0);
    eng.user_store().record_draft_or_promote_with_regime_and_half_life_ticks(
        &format!("{MOHU_ZRM_CODE_PREFIX}qygfda"),
        "晴跟打",
        Some(1.2),
        reg,
        10_000,
    );

    // Session A decodes `qygfda` and caches the active draft in its exact/prefix caches.
    let mut sa = Session::new(mohu_cfg());
    let pre_active = type_keys(&mut sa, &eng, "qygfda");
    assert!(
        pre_active.candidates.iter().take(5).any(|c| c.text == "晴跟打"),
        "active 1-hit draft must surface in Top-5 before TTL expiry"
    );
    let rev_before = eng.user_store().revision();

    // Advance commit_tick past `DRAFT_TTL_TICKS` via passive commits (without changing `store_revision`!).
    for _ in 0..=DRAFT_TTL_TICKS {
        eng.user_store().advance_commit_tick();
    }
    assert_eq!(eng.user_store().revision(), rev_before, "pure tick advance keeps store_revision unchanged");
    assert!(!eng.user_store().has_active_draft_phrase(&format!("{MOHU_ZRM_CODE_PREFIX}qygfda"), "晴跟打"));

    // Session A re-evaluates via `PageNext`/`PagePrev` AND incremental typing; stale cached draft MUST be gone!
    let refreshed = sa.handle_key(&eng, KeyAction::PagePrev);
    let mut s_cold = Session::new(mohu_cfg());
    let cold = s_cold.handle_sequence_fast(&eng, "qygfda");
    assert_eq!(refreshed.candidates.len(), cold.candidates.len());
    for (a, b) in refreshed.candidates.iter().zip(&cold.candidates) {
        assert_eq!(a.text, b.text, "B7: stale cached draft survived tick expiry");
        assert!((a.score - b.score).abs() < 1e-9);
    }
}

/// B8: Per-step positive persistent preference is capped `<= 1.0` on ordinary `Zh` steps
/// (preventing `+7.4` bursts on 2-char paths), and terminal cumulative positive preference
/// is capped `<= 3.0` independently of negative rejection penalties.
#[test]
fn gate_b8_per_step_and_terminal_preference_cap() {
    let eng = synth_mohu_engine();
    for _ in 0..10 {
        let _ = eng.user_store().record_commit_with_half_life_ticks(
            &[
                tiger_store::CommitSpanRecord {
                    raw_code: format!("{MOHU_ZRM_CODE_PREFIX}jb"),
                    prev_char: None,
                    surface: "今".into(),
                    beaten_top1_surface: Some("今".into()),
                    is_active_override: true,
                    is_modality_or_case_override: false,
                    is_standalone_single_cjk: false,
                    margin_jump_nats: Some(3.0),
                },
                tiger_store::CommitSpanRecord {
                    raw_code: format!("{MOHU_ZRM_CODE_PREFIX}tm"),
                    prev_char: Some('今'),
                    surface: "天".into(),
                    beaten_top1_surface: Some("天".into()),
                    is_active_override: true,
                    is_modality_or_case_override: false,
                    is_standalone_single_cjk: false,
                    margin_jump_nats: Some(3.0),
                },
            ],
            "今天",
            10_000,
        );
    }
    let mut s2 = Session::new(mohu_cfg());
    let snap2 = type_keys(&mut s2, &eng, "jbtm");
    assert_eq!(snap2.candidates[0].text, "今天");
    let (_, u2) = eng.session_step_telemetry(&s2).candidate_orthogonal_scores[0];
    assert!(
        u2 <= 2.0 + 1e-6,
        "B8: 2-char path with heavy habits + bigram must be capped <= 1.0/step (<= 2.0 total), got {u2}"
    );

    // R-M11: 4-char path (`今天请跟`) preceded by committed history `我` (`prev_char: Some('我')` on `今`)
    // so ALL FOUR steps (`我->今`, `今->天`, `天->请`, `请->跟`) genuinely earn >= +1.0 (uncapped +4.0!)
    // AND negative rejection (-1.8 on `请跟`): terminal positive cap (<= 3.0) MUST still clip >= 1.0 nat
    // independently of the negative rejection penalty!
    let eng4 = synth_mohu_engine();
    for _ in 0..10 {
        let _ = eng4.user_store().record_commit_with_half_life_ticks(
            &[
                tiger_store::CommitSpanRecord { raw_code: format!("{MOHU_ZRM_CODE_PREFIX}jb"), prev_char: Some('我'), surface: "今".into(), beaten_top1_surface: Some("今".into()), is_active_override: true, is_modality_or_case_override: false, is_standalone_single_cjk: false, margin_jump_nats: Some(3.0) },
                tiger_store::CommitSpanRecord { raw_code: format!("{MOHU_ZRM_CODE_PREFIX}tm"), prev_char: Some('今'), surface: "天".into(), beaten_top1_surface: Some("天".into()), is_active_override: true, is_modality_or_case_override: false, is_standalone_single_cjk: false, margin_jump_nats: Some(3.0) },
                tiger_store::CommitSpanRecord { raw_code: format!("{MOHU_ZRM_CODE_PREFIX}qy"), prev_char: Some('天'), surface: "请".into(), beaten_top1_surface: Some("请".into()), is_active_override: true, is_modality_or_case_override: false, is_standalone_single_cjk: false, margin_jump_nats: Some(3.0) },
                tiger_store::CommitSpanRecord { raw_code: format!("{MOHU_ZRM_CODE_PREFIX}gf"), prev_char: Some('请'), surface: "跟".into(), beaten_top1_surface: Some("跟".into()), is_active_override: true, is_modality_or_case_override: false, is_standalone_single_cjk: false, margin_jump_nats: Some(3.0) },
            ],
            "今天请跟",
            10_000,
        );
    }
    // Control check: prove ALL FOUR steps individually saturate >= 1.0 (uncapped sum >= 4.0 > 3.0)!
    for (prev, code, surf) in [('我', "jb", "今"), ('今', "tm", "天"), ('天', "qy", "请"), ('请', "gf", "跟")] {
        let d = eng4.user_store().query_span_delta_with_half_life_ticks(
            Some(prev),
            &format!("{MOHU_ZRM_CODE_PREFIX}{code}"),
            surf,
            10_000,
        );
        assert!(d >= 1.0, "R-M11 control: step {prev}->{surf} must saturate >= 1.0, got {d}");
    }
    eng4.user_store().record_paired_correction_with_half_life_ticks(
        &format!("{MOHU_ZRM_CODE_PREFIX}qygf"),
        "请跟",
        "晴跟",
        10_000,
    );
    let rej_pen = eng4.user_store().paired_rejection_penalty_only_with_half_life_ticks(
        &format!("{MOHU_ZRM_CODE_PREFIX}qygf"),
        "请跟",
        10_000,
    );
    assert!(rej_pen < -0.5);
    let mut s4 = Session::new(mohu_cfg());
    s4.sync_context("我");
    let snap4 = type_keys(&mut s4, &eng4, "jbtmqygf");
    let pos4 = snap4.candidates.iter().position(|c| c.text == "今天请跟").expect("今天请跟");
    let (_, u4) = eng4.session_step_telemetry(&s4).candidate_orthogonal_scores[pos4];
    let eff_rej = rej_pen.max(-1.8);
    let expected_max_u4 = 3.0 + eff_rej + 1e-6;
    assert!(
        u4 <= expected_max_u4 && u4 < 3.5 + eff_rej,
        "B8/R-M11: 4 saturated steps (uncapped +4.0) with negative rejection {eff_rej} must clip to <= {expected_max_u4}, got u4={u4}"
    );
}

/// B9 + M3 + M4 + M5:
/// - A 1-hit draft trailing `#1` by `< 1.2` nats CANNOT overtake `#1` and CANNOT passively promote on Space;
/// - Explicit selection of a 1-hit draft under `traditional_output = true` promotes it AND stores
///   the canonical SIMPLIFIED rejected surface (`物语`, not `物語`);
/// - An unrelated active draft never distorts `margin_jump_nats` on normal selections (M4).
#[test]
fn gate_b9_m3_m4_m5_draft_non_hijack_no_passive_promote_and_trad_key() {
    // Close-margin synthetic dict where `丹霞物语` beats `奇蛋物语` by only ~0.4 nats (< 1.2!).
    let close_dict = "\
丹\tmz\t90000
奇\tmzk\t85000
霞\ttc\t90000
蛋\ttcc\t85000
物\tqn\t90000
语\tsw\t90000
甲\taa\t90000
乙\taa\t80000
丙\tbb\t90000
丁\tbb\t80000
";
    let close_lm = "\
U\t丹\t-4.0\t-0.3
U\t奇\t-4.2\t-0.3
U\t霞\t-4.0\t-0.3
U\t蛋\t-4.2\t-0.3
U\t物\t-4.0\t-0.3
U\t语\t-4.0\t-0.3
U\t甲\t-4.0\t-0.3
U\t乙\t-4.3\t-0.3
U\t丙\t-4.0\t-0.3
U\t丁\t-4.3\t-0.3
B\t丹\t霞\t-1.8\t0.0
B\t奇\t蛋\t-2.0\t0.0
B\t霞\t物\t-2.0\t0.0
B\t蛋\t物\t-2.0\t0.0
B\t物\t语\t-1.5\t0.0
B\t甲\t丙\t-1.8\t0.0
B\t乙\t丁\t-2.0\t0.0
";
    let eng = Engine::from_parts(close_dict, "hello\t1000\n", close_lm).unwrap();

    // Baseline check: `丹霞物语` wins narrowly over `奇蛋物语` (< 1.0 nat gap).
    let mut s_base = Session::new(DecodeConfig::default());
    let base_snap = type_keys(&mut s_base, &eng, "mztcqnsw");
    assert_eq!(base_snap.candidates[0].text, "丹霞物语");

    // Stage 1-hit draft `奇蛋物语` on `mztcqnsw`.
    let reg = encode_regime_tag(true, false, false, 0);
    eng.user_store().record_draft_or_promote_with_regime_and_half_life_ticks("mztcqnsw", "奇蛋物语", Some(1.2), reg, 10_000);
    assert!(eng.user_store().has_active_draft_phrase("mztcqnsw", "奇蛋物语"));

    // B9+M3: On bare `mztcqnsw`, `#1` MUST remain `丹霞物语` (1-hit draft strictly `< #1` in Top-5)!
    let mut s_chk = Session::new(DecodeConfig::default());
    let snap_chk = type_keys(&mut s_chk, &eng, "mztcqnsw");
    assert_eq!(snap_chk.candidates[0].text, "丹霞物语", "B9: 1-hit draft must NEVER hijack narrow #1 winner");
    let d_pos = snap_chk.candidates.iter().take(5).position(|c| c.text == "奇蛋物语").expect("draft surfaced in Top-5");
    assert!(d_pos >= 1 && snap_chk.candidates[d_pos].score < snap_chk.candidates[0].score);

    // B9 + R-M11: Passive Top-1 Space committing the EXACT staged draft surface (`丹霞物语`, which
    // naturally wins `#1` on bare 2-code `mztcqnsw`) MUST NOT promote that draft!
    {
        let eng_passive = Engine::from_parts(close_dict, "hello\t1000\n", close_lm).unwrap();
        eng_passive.user_store().record_draft_or_promote_with_regime_and_half_life_ticks(
            "mztcqnsw",
            "丹霞物语",
            Some(1.2),
            reg,
            10_000,
        );
        assert!(eng_passive.user_store().has_active_draft_phrase("mztcqnsw", "丹霞物语"));
        let mut s_pass = Session::new(DecodeConfig::default());
        let pre_p = type_keys(&mut s_pass, &eng_passive, "mztcqnsw");
        assert_eq!(pre_p.candidates[0].text, "丹霞物语", "control: staged draft surface must naturally win #1");
        let commit_p = s_pass.handle_key(&eng_passive, KeyAction::Space);
        assert_eq!(commit_p.committed.as_deref(), Some("丹霞物语"));
        assert_eq!(
            eng_passive.user_store_summary().personal_entity_count,
            0,
            "B9/R-M11: passive Top-1 Space on exact staged draft surface must NOT promote draft"
        );
        assert!(eng_passive.user_store().has_active_draft_phrase("mztcqnsw", "丹霞物语"));
    }

    // M5: Under `traditional_output = true`, explicitly selecting the surfaced 1-hit draft promotes it
    //     and records canonical SIMPLIFIED rejected surface `丹霞物语` (NOT `丹霞物語`)!
    let trad_cfg = DecodeConfig {
        traditional_output: true,
        ..DecodeConfig::default()
    };
    let mut s_trad = Session::new(trad_cfg);
    let snap_trad = type_keys(&mut s_trad, &eng, "mztcqnsw");
    let trad_draft_idx = snap_trad
        .candidates
        .iter()
        .position(|c| c.text.contains('奇') && c.text.contains('蛋'))
        .expect("trad draft surfaced");
    assert!(trad_draft_idx >= 1);
    s_trad.handle_key(&eng, KeyAction::SelectCandidate { index: trad_draft_idx + 1 });
    assert_eq!(eng.user_store_summary().personal_entity_count, 1, "explicit selection promotes draft");
    assert!(
        eng.user_store().paired_rejection_penalty_only_with_half_life_ticks("mztcqnsw", "丹霞物语", 10_000) < 0.0,
        "M5: rejected surface on traditional_output promotion must be canonical simplified `丹霞物语`"
    );
    assert_eq!(
        eng.user_store().paired_rejection_penalty_only_with_half_life_ticks("mztcqnsw", "丹霞物語", 10_000),
        0.0,
        "M5: traditional form `丹霞物語` must NOT be stored as rejection key"
    );

    // M4: An unrelated active draft in the store must NOT distort `margin_jump_nats` on normal `aabb` selection!
    let eng_m4_a = Engine::from_parts(close_dict, "hello\t1000\n", close_lm).unwrap();
    let eng_m4_b = Engine::from_parts(close_dict, "hello\t1000\n", close_lm).unwrap();
    eng_m4_b.user_store().record_draft_or_promote_with_regime_and_half_life_ticks("mztcqnsw", "奇蛋物语", Some(1.2), reg, 10_000);
    for e in [&eng_m4_a, &eng_m4_b] {
        let mut s = Session::new(DecodeConfig::default());
        let sn = type_keys(&mut s, e, "aabb");
        let idx = sn.candidates.iter().position(|c| c.text == "乙丁").expect("乙丁");
        s.handle_key(e, KeyAction::SelectCandidate { index: idx + 1 });
    }
    let wa = eng_m4_a.user_store().lookup_personal_and_draft_entities_with_half_life_ticks("aabb", 10_000)[0].weight;
    let wb = eng_m4_b.user_store().lookup_personal_and_draft_entities_with_half_life_ticks("aabb", 10_000)[0].weight;
    assert!(
        (wa - wb).abs() < 1e-6,
        "M4: unrelated active draft must NOT distort margin_jump_nats: without_draft={wa}, with_draft={wb}"
    );
}

/// M6: Bare 2-code rejection (`qygfda -> 请跟打`) MUST NOT leak into explicit longer codes (`qyycgfda`).
#[test]
fn gate_m6_exact_rejection_key_does_not_leak_to_longer_code() {
    let eng = synth_mohu_engine();
    let mut s_nl = Session::new(DecodeConfig {
        enable_user_learning: false,
        ..mohu_cfg()
    });
    let base_score = type_keys(&mut s_nl, &eng, "qyycgfda")
        .candidates.iter().find(|c| c.text == "请跟打").expect("请跟打 on qyycgfda").score;

    eng.user_store().record_paired_correction_with_half_life_ticks(
        &format!("{MOHU_ZRM_CODE_PREFIX}qygfda"),
        "请跟打",
        "晴跟打",
        10_000,
    );

    let mut s_bare = Session::new(mohu_cfg());
    let bare_after = type_keys(&mut s_bare, &eng, "qygfda")
        .candidates.iter().find(|c| c.text == "请跟打").expect("请跟打 on bare qygfda").score;
    let mut s_bare_nl = Session::new(DecodeConfig { enable_user_learning: false, ..mohu_cfg() });
    let bare_before = type_keys(&mut s_bare_nl, &eng, "qygfda")
        .candidates.iter().find(|c| c.text == "请跟打").expect("请跟打 bare nl").score;
    assert!(bare_after < bare_before - 0.5, "bare 2-code qygfda must receive exact rejection");

    let mut s_long = Session::new(mohu_cfg());
    let long_after = type_keys(&mut s_long, &eng, "qyycgfda")
        .candidates.iter().find(|c| c.text == "请跟打").expect("请跟打 on explicit qyycgfda").score;
    assert!(
        (long_after - base_score).abs() < 1e-9,
        "M6: bare qygfda rejection must NOT leak into explicit 4-code qyycgfda: before={base_score}, after={long_after}"
    );
}

/// B10 + B11 + B13 + M8:
/// - B10: Deleting preedit to empty invalidates queued `AmendCorrection` so unrelated compositions never apply it;
/// - B11: 3-way dedup aligns to expanded range `qygfda` (never writes malformed bare single-char `qy` rejection for `请跟打`);
/// - B13: Retype + non-#1 selection of a 3rd candidate C increments C's confirmation count ONLY ONCE while recording both rejections;
/// - M8: Single-span CustomPhrase selection records bidirectional `paired_correction_delta` and rolls back on Backspace.
#[test]
fn gate_b10_b11_b13_m8_amend_lifecycle_dedup_and_custom_phrase_pair() {
    // B10: Stale queued AmendCorrection is cleared when preedit is deleted to empty.
    let eng_b10 = synth_mohu_engine();
    let mut s10 = Session::new(mohu_cfg());
    type_keys(&mut s10, &eng_b10, "qyogfda");
    s10.push_amend_correction(AmendCorrection {
        scheme: InputScheme::MohuZrm,
        bare_code: "qygfda".to_string(),
        rejected_surface: "请跟打".to_string(),
        preferred_surface: "晴跟打".to_string(),
        span_range: 0..3,
        score_gap: Some(3.5),
        regime_tag: engine_regime_tag(&eng_b10, false),
        aux_len: 1,
        left_cjk: None,
    });
    for _ in 0..7 {
        s10.handle_key(&eng_b10, KeyAction::Backspace);
    }
    assert!(s10.pending_amends().is_empty(), "B10: clearing preedit via Backspace must drop stale pending amends");
    type_keys(&mut s10, &eng_b10, "bmjida");
    s10.handle_key(&eng_b10, KeyAction::Space);
    assert_eq!(eng_b10.user_store_summary().personal_entity_count, 0, "B10: unrelated commit must not consume stale amend");

    // B11: Single-char amend (`青 -> 晴` at 0..1) inside retyped `晴跟打` after deleting `请跟打`
    //      MUST align 3-way rejection to expanded key `mohu_zrm:qygfda` (`请跟打`), NOT `mohu_zrm:qy`!
    let eng_b11 = synth_mohu_engine();
    let mut s11 = Session::new(mohu_cfg());
    type_keys(&mut s11, &eng_b11, "qygfda");
    s11.handle_key(&eng_b11, KeyAction::Space); // commits 请跟打
    for _ in 0..3 {
        s11.handle_key(&eng_b11, KeyAction::Backspace);
    }
    type_keys(&mut s11, &eng_b11, "qyogfda");
    s11.push_amend_correction(AmendCorrection {
        scheme: InputScheme::MohuZrm,
        bare_code: "qy".to_string(),
        rejected_surface: "青".to_string(),
        preferred_surface: "晴".to_string(),
        span_range: 0..1,
        score_gap: Some(3.0),
        regime_tag: engine_regime_tag(&eng_b11, false),
        aux_len: 1,
        left_cjk: None,
    });
    s11.handle_key(&eng_b11, KeyAction::Space);
    let k_exp = format!("{MOHU_ZRM_CODE_PREFIX}qygfda");
    let k_bad = format!("{MOHU_ZRM_CODE_PREFIX}qy");
    assert!(
        eng_b11.user_store().paired_rejection_penalty_only_with_half_life_ticks(&k_exp, "请跟打", 10_000) < 0.0,
        "B11: expanded key qygfda must record rejection for old committed 请跟打"
    );
    assert!(
        eng_b11.user_store().paired_rejection_penalty_only_with_half_life_ticks(&k_exp, "青跟打", 10_000) < 0.0,
        "B11: expanded key qygfda must record rejection for expanded 青跟打"
    );
    assert_eq!(
        eng_b11.user_store().paired_rejection_penalty_only_with_half_life_ticks(&k_bad, "请跟打", 10_000),
        0.0,
        "B11: malformed single-char key qy must NOT receive 3-char rejection 请跟打"
    );

    // B13: Single gesture with BOTH `PendingRetype` (A=`马标`) AND non-#1 selection (B=`码表` -> C=`马表`)
    //      must reinforce C's personal entity ONLY ONCE while recording both distinct rejections!
    let eng_b13 = synth_mohu_engine();
    let mut s13 = Session::new(mohu_cfg());
    let sn_first = type_keys(&mut s13, &eng_b13, "mabc");
    let a_idx = sn_first.candidates.iter().position(|c| c.text == "马标").expect("马标");
    s13.handle_key(&eng_b13, KeyAction::SelectCandidate { index: a_idx + 1 }); // commits A = 马标
    for _ in 0..2 {
        s13.handle_key(&eng_b13, KeyAction::Backspace); // deletes A (reverts A's learning, arms PendingRetype(A=马标))
    }
    let sn_second = type_keys(&mut s13, &eng_b13, "mabc");
    assert_eq!(sn_second.candidates[0].text, "码表", "top1 B must be 码表");
    let c_idx = sn_second.candidates.iter().position(|c| c.text == "马表").expect("3rd candidate C = 马表");
    assert!(c_idx >= 1);
    s13.handle_key(&eng_b13, KeyAction::SelectCandidate { index: c_idx + 1 }); // selects C = 马表
    let k_mb = format!("{MOHU_ZRM_CODE_PREFIX}mabc");
    let ents = eng_b13.user_store().lookup_personal_and_draft_entities_with_half_life_ticks(&k_mb, 10_000);
    let c_ent = ents.iter().find(|e| e.surface == "马表").expect("C = 马表 recorded");
    assert_eq!(c_ent.confirmations, 1, "B13: single gesture must increment C confirmations exactly ONCE, got {}", c_ent.confirmations);
    assert!(
        eng_b13.user_store().paired_rejection_penalty_only_with_half_life_ticks(&k_mb, "码表", 10_000) < 0.0,
        "B13: rejection for #1 B (码表) must be recorded"
    );
    assert!(
        eng_b13.user_store().paired_rejection_penalty_only_with_half_life_ticks(&k_mb, "马标", 10_000) < 0.0,
        "B13: rejection for retracted A (马标) must be recorded"
    );

    // M8: Single-span CustomPhrase selection records bidirectional `paired_correction_delta` + Backspace undo!
    let eng_m8 = synth_mohu_engine();
    eng_m8
        .upsert_custom_phrase(tiger_types::UpsertPhraseRequest {
            id: None,
            code: format!("{MOHU_ZRM_CODE_PREFIX}wf"),
            content: "工具箱".into(),
            comment: String::new(),
            sort_order: 1,
            enabled: true,
            input_scheme: None,
        })
        .unwrap();
    eng_m8
        .upsert_custom_phrase(tiger_types::UpsertPhraseRequest {
            id: None,
            code: format!("{MOHU_ZRM_CODE_PREFIX}wf"),
            content: "代码库".into(),
            comment: String::new(),
            sort_order: 2,
            enabled: true,
            input_scheme: None,
        })
        .unwrap();
    let mut s_m8 = Session::new(mohu_cfg());
    let sn_wf = type_keys(&mut s_m8, &eng_m8, "wf");
    assert_eq!(sn_wf.candidates[0].text, "工具箱");
    let dmk_idx = sn_wf.candidates.iter().position(|c| c.text == "代码库").expect("代码库");
    s_m8.handle_key(&eng_m8, KeyAction::SelectCandidate { index: dmk_idx + 1 });
    let k_wf = format!("{MOHU_ZRM_CODE_PREFIX}wf");
    let p_pref = eng_m8.user_store().paired_correction_delta_with_half_life_ticks(&k_wf, "代码库", 10_000);
    let p_rej = eng_m8.user_store().paired_correction_delta_with_half_life_ticks(&k_wf, "工具箱", 10_000);
    assert!(p_pref > 0.0, "M8: single-span CustomPhrase preferred pair must be positive, got {p_pref}");
    assert!(p_rej < 0.0, "M8: single-span CustomPhrase rejected pair must be negative, got {p_rej}");
    for _ in 0..3 {
        s_m8.handle_key(&eng_m8, KeyAction::Backspace);
    }
    assert_eq!(
        eng_m8.user_store().paired_correction_delta_with_half_life_ticks(&k_wf, "代码库", 10_000),
        0.0,
        "M8: Backspace must roll back CustomPhrase paired correction"
    );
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

/// Round-2 regression gates covering R-B6, R-B7, R-B8, R-M5, R-M6, R-M7, and R-N2.
#[test]
fn gate_round2_amend_dedup_retype_symmetry_oov_cap_draft_order_and_readonly() {
    // R-B6: Overlapping single-char amendments on `晴|跟|劲` (`请->晴` at 0..1 AND `尽->劲` at 2..3)
    // both expand to `0..3` (`mohu_zrm:qygfjj -> 晴跟劲`) and MUST increment confirmations ONLY ONCE!
    {
        let eng = synth_mohu_engine();
        let mut s = Session::new(mohu_cfg());
        let pre = type_keys(&mut s, &eng, "qyogfjjl");
        assert_eq!(pre.candidates[0].text, "晴跟劲");
        let reg = engine_regime_tag(&eng, false);
        s.push_amend_correction(AmendCorrection {
            scheme: InputScheme::MohuZrm,
            bare_code: "qy".into(),
            rejected_surface: "请".into(),
            preferred_surface: "晴".into(),
            span_range: 0..1,
            score_gap: Some(3.0),
            regime_tag: reg,
            aux_len: 1,
            left_cjk: None,
        });
        s.push_amend_correction(AmendCorrection {
            scheme: InputScheme::MohuZrm,
            bare_code: "jj".into(),
            rejected_surface: "尽".into(),
            preferred_surface: "劲".into(),
            span_range: 2..3,
            score_gap: Some(3.0),
            regime_tag: reg,
            aux_len: 1,
            left_cjk: None,
        });
        s.handle_key(&eng, KeyAction::Space);
        let k = format!("{MOHU_ZRM_CODE_PREFIX}qygfjj");
        let ents = eng.user_store().lookup_personal_entities_with_half_life_ticks(&k, 10_000);
        let ent = ents.iter().find(|e| e.0 == "晴跟劲").expect("晴跟劲 entity");
        assert_eq!(ent.2, 1, "R-B6: overlapping amendments must confirm entity exactly ONCE, got {}", ent.2);
    }

    // R-B7: Deleting `请跟尽` (`qygfjj`) and aux-retyping `晴跟劲` (`qyogfjjl`) must reject the ACTUAL
    // deleted phrase `请跟尽`, NEVER fabricate phantom `请跟劲`/`晴跟尽`, and confirm `晴跟劲` once.
    {
        let eng = synth_mohu_engine();
        let mut s = Session::new(mohu_cfg());
        assert_eq!(type_keys(&mut s, &eng, "qygfjj").candidates[0].text, "请跟尽");
        assert_eq!(s.handle_key(&eng, KeyAction::Space).committed.as_deref(), Some("请跟尽"));
        for _ in 0..3 {
            s.handle_key(&eng, KeyAction::Backspace);
        }
        assert_eq!(type_keys(&mut s, &eng, "qyogfjjl").candidates[0].text, "晴跟劲");
        assert_eq!(s.handle_key(&eng, KeyAction::Space).committed.as_deref(), Some("晴跟劲"));

        let k = format!("{MOHU_ZRM_CODE_PREFIX}qygfjj");
        let ents = eng.user_store().lookup_personal_entities_with_half_life_ticks(&k, 10_000);
        let ent = ents.iter().find(|e| e.0 == "晴跟劲").expect("晴跟劲 entity");
        assert_eq!(ent.2, 1, "R-B7: coalesced aux retype must confirm once");
        assert!(
            eng.user_store().paired_rejection_penalty_only_with_half_life_ticks(&k, "请跟尽", 10_000) < 0.0,
            "R-B7: actual deleted phrase `请跟尽` must receive negative feedback"
        );
        assert_eq!(
            eng.user_store().paired_rejection_penalty_only_with_half_life_ticks(&k, "请跟劲", 10_000),
            0.0,
            "R-B7: phantom phrase `请跟劲` must NOT be recorded"
        );
        assert_eq!(
            eng.user_store().paired_rejection_penalty_only_with_half_life_ticks(&k, "晴跟尽", 10_000),
            0.0,
            "R-B7: phantom phrase `晴跟尽` must NOT be recorded"
        );
    }

    // R-B8: Active 1-hit draft `请她打` must NOT be promoted when explicitly selected against `#1 请他打`,
    // NOR when deleting `请他打` and retyping `请她打` (both bare selection and aux retype).
    {
        let reg = encode_regime_tag(true, false, false, 0);
        let k = format!("{MOHU_ZRM_CODE_PREFIX}qytada");

        // (a) Explicit selection against `#1 请他打`.
        let eng_sel = synth_mohu_engine();
        eng_sel.user_store().record_draft_or_promote_with_regime_and_half_life_ticks(&k, "请她打", Some(1.2), reg, 10_000);
        let mut s_sel = Session::new(mohu_cfg());
        let sn = type_keys(&mut s_sel, &eng_sel, "qytada");
        assert_eq!(sn.candidates[0].text, "请他打");
        let she_idx = sn.candidates.iter().position(|c| c.text == "请她打").expect("请她打 surfaced");
        assert!(she_idx >= 1);
        s_sel.handle_key(&eng_sel, KeyAction::SelectCandidate { index: she_idx + 1 });
        assert_eq!(
            eng_sel.user_store_summary().personal_entity_count,
            0,
            "R-B8: explicit selection of symmetry-only draft `请她打` vs `请他打` must NOT promote"
        );

        // (b) Retype confirmation (`请他打` -> Backspace -> aux retype `qytanvda` `请她打`).
        let eng_ret = synth_mohu_engine();
        eng_ret.user_store().record_draft_or_promote_with_regime_and_half_life_ticks(&k, "请她打", Some(1.2), reg, 10_000);
        let mut s_ret = Session::new(mohu_cfg());
        assert_eq!(type_keys(&mut s_ret, &eng_ret, "qytada").candidates[0].text, "请他打");
        s_ret.handle_key(&eng_ret, KeyAction::Space);
        for _ in 0..3 {
            s_ret.handle_key(&eng_ret, KeyAction::Backspace);
        }
        let sn_aux = type_keys(&mut s_ret, &eng_ret, "qytanvda");
        assert_eq!(sn_aux.candidates[0].text, "请她打");
        s_ret.handle_key(&eng_ret, KeyAction::Space);
        assert_eq!(
            eng_ret.user_store_summary().personal_entity_count,
            0,
            "R-B8: aux retype of symmetry-only draft `请她打` after deleting `请他打` must NOT promote"
        );
    }

    // R-M5: Amendment context must NEVER skip across an English span (`费|Rust|劲` must NOT write
    // `费->劲`), and any stale supplied `Some(left_cjk)` must be recomputed to the true adjacent char.
    {
        let eng = synth_mohu_engine();
        let mut s = Session::new(mohu_cfg());
        let pre = type_keys(&mut s, &eng, "fwfbRust'jjll");
        let spans = &pre.candidates[0].spans;
        let jin_idx = spans.iter().position(|sp| sp.surface == "劲").expect("劲 span after Rust");
        assert!(jin_idx >= 2 && spans[jin_idx - 1].surface == "Rust", "expected Rust immediately before 劲, got {:?}", spans);
        s.push_amend_correction(AmendCorrection {
            scheme: InputScheme::MohuZrm,
            bare_code: "jjll".into(),
            rejected_surface: "尽".into(),
            preferred_surface: "劲".into(),
            span_range: jin_idx..jin_idx + 1,
            score_gap: Some(2.5),
            regime_tag: engine_regime_tag(&eng, false),
            aux_len: 2,
            left_cjk: Some('费'), // Stale caller-supplied left_cjk across EN boundary MUST be overwritten!
        });
        s.handle_key(&eng, KeyAction::Space);
        assert_eq!(
            eng.user_store().query_span_delta_with_half_life_ticks(
                Some('费'),
                &format!("{MOHU_ZRM_CODE_PREFIX}jjll"),
                "劲",
                10_000,
            ),
            0.0,
            "R-M5: amendment after EN span `Rust` must NOT bind contextual habit to `费`"
        );
    }

    // R-M6: Two confirmed 2-char OOV entities (`+1.0` each) + two saturated ordinary habit steps (`+1.0` each)
    // must keep full `+4.0` (true 2-char OOV stays OUTSIDE the 3.0-nat known-word budget!).
    {
        let oov2_dict = "\
甲\taa\t90000
乙\tbb\t90000
丙\tcc\t90000
丁\tdd\t90000
戊\tee\t90000
己\tff\t90000
";
        let oov2_lm = "\
U\t甲\t-4.0\t-0.3
U\t乙\t-4.0\t-0.3
U\t丙\t-4.0\t-0.3
U\t丁\t-4.0\t-0.3
U\t戊\t-4.0\t-0.3
U\t己\t-4.0\t-0.3
";
        let eng = Engine::from_parts(oov2_dict, "hello\t1000\n", oov2_lm).unwrap();
        // Two 2-char OOV entities: `aabb -> 甲乙` (+1.0 DP cap), `ccdd -> 丙丁` (+1.0 DP cap).
        eng.user_store().record_personal_entity("aabb", "甲乙", Some(3.0));
        eng.user_store().record_personal_entity("ccdd", "丙丁", Some(3.0));
        // Two saturated ordinary habit steps: `丁->戊` (+1.0), `戊->己` (+1.0).
        for _ in 0..8 {
            eng.user_store().record_commit_with_half_life_ticks(
                &[
                    tiger_store::CommitSpanRecord { raw_code: "ee".into(), prev_char: Some('丁'), surface: "戊".into(), beaten_top1_surface: Some("戊".into()), is_active_override: true, is_modality_or_case_override: false, is_standalone_single_cjk: false, margin_jump_nats: Some(3.0) },
                    tiger_store::CommitSpanRecord { raw_code: "ff".into(), prev_char: Some('戊'), surface: "己".into(), beaten_top1_surface: Some("己".into()), is_active_override: true, is_modality_or_case_override: false, is_standalone_single_cjk: false, margin_jump_nats: Some(3.0) },
                ],
                "戊己",
                10_000,
            );
        }
        let mut s = Session::new(DecodeConfig::default());
        let snap = type_keys(&mut s, &eng, "aabbccddeeff");
        assert_eq!(snap.candidates[0].text, "甲乙丙丁戊己");
        let (_, u_total) = eng.session_step_telemetry(&s).candidate_orthogonal_scores[0];
        assert!(
            u_total >= 3.9,
            "R-M6: two 2-char OOV entities (+2.0) + two ordinary habits (+2.0) must not lose a nat to the 3.0 known-word cap, got {u_total}"
        );
    }

    // R-N2: Narrow top-2 gap (< 1e-4) AND exact floating-point tie preserve monotonic non-increasing
    // candidate scores when surfacing a 1-hit draft into Top-5!
    {
        let tie_dict = "\
甲\taa\t90000
乙\taa\t90000
丙\tbb\t90000
丁\tbb\t90000
戊\taac\t50000
己\tbbc\t50000
";
        let tie_lm = "\
U\t甲\t-4.0\t-0.3
U\t乙\t-4.0\t-0.3
U\t丙\t-4.0\t-0.3
U\t丁\t-4.0\t-0.3
U\t戊\t-6.0\t-0.3
U\t己\t-6.0\t-0.3
B\t甲\t丙\t-1.5\t0.0
B\t乙\t丁\t-1.5\t0.0
";
        let eng = Engine::from_parts(tie_dict, "hello\t1000\n", tie_lm).unwrap();
        let reg = encode_regime_tag(true, false, false, 0);
        eng.user_store().record_draft_or_promote_with_regime_and_half_life_ticks("aabb", "戊己", Some(1.2), reg, 10_000);
        let mut s = Session::new(DecodeConfig::default());
        let snap = type_keys(&mut s, &eng, "aabb");
        assert!(snap.candidates.iter().take(5).any(|c| c.text == "戊己"), "draft must surface in Top-5");
        assert_ne!(snap.candidates[0].text, "戊己", "draft must not overtake #1");
        for win in snap.candidates.windows(2) {
            assert!(
                win[0].score >= win[1].score,
                "R-N2: candidate scores must remain monotonically non-increasing: {:?} vs {:?}",
                (win[0].text.as_str(), win[0].score),
                (win[1].text.as_str(), win[1].score),
            );
        }
    }

    // R-M7: Read-only probe session on embedded-space input (`Hello World`) must NEVER mutate
    // `scoring_revision()` or `commit_tick()`.
    {
        let eng = synth_mohu_engine();
        let reg = encode_regime_tag(true, false, false, 0);
        eng.user_store().record_draft_or_promote_with_regime_and_half_life_ticks(
            &format!("{MOHU_ZRM_CODE_PREFIX}qygfda"),
            "晴跟打",
            Some(1.2),
            reg,
            10_000,
        );
        let rev_before = eng.user_store().scoring_revision();
        let tick_before = eng.user_store().commit_tick();
        let mut ro = Session::new_readonly(mohu_cfg());
        let _ = ro.handle_sequence_fast(&eng, "Hello World");
        assert_eq!(eng.user_store().scoring_revision(), rev_before, "R-M7: readonly probe must not change scoring_revision");
        assert_eq!(eng.user_store().commit_tick(), tick_before, "R-M7: readonly probe must not advance commit_tick");
    }
}

#[test]
fn round3_core_b4_b5_b6_b7_m4_m5_regressions() {
    // B4: Known-word standalone top-up MUST survive beam deduplication against ordinary `Zh+Zh`
    // and `ZhCompound2` paths even when a supporting positive contextual habit makes the split path
    // score higher inside DP, while keeping `standalone_topup` completely out of reusable prefix snapshots!
    {
        let b4_dict = "\
丙\taa\t90000
甲\taa\t80000
丁\tbb\t90000
乙\tbb\t80000
戊\tcc\t90000
";
        let b4_lm = "\
U\t丙\t-3.5\t-0.3
U\t甲\t-4.5\t-0.3
U\t丁\t-3.5\t-0.3
U\t乙\t-4.5\t-0.3
U\t戊\t-3.5\t-0.3
B\t丙\t丁\t-1.0\t-0.2
B\t甲\t乙\t-2.2\t-0.2
B\t丁\t戊\t-1.0\t-0.2
B\t乙\t戊\t-2.2\t-0.2
W\t丙丁\t2.5
W\t甲乙\t1.8
";
        let eng = Engine::from_parts(b4_dict, "hello\t1000\n", b4_lm).unwrap();
        // Confirmed known-word personal entity `aabb -> 甲乙` (weight 6.5 -> dp_boost=0.0, standalone_topup=6.5).
        eng.user_store().record_personal_entity("aabb", "甲乙", Some(6.5));
        // Add supporting positive contextual habit `甲 -> bb:乙` (+1.0 on ordinary `Zh+Zh` path!).
        for _ in 0..6 {
            eng.user_store().record_commit_with_half_life_ticks(
                &[tiger_store::CommitSpanRecord {
                    raw_code: "bb".into(),
                    prev_char: Some('甲'),
                    surface: "乙".into(),
                    beaten_top1_surface: Some("丁".into()),
                    is_active_override: true,
                    is_modality_or_case_override: false,
                    is_standalone_single_cjk: false,
                    margin_jump_nats: Some(3.0),
                }],
                "甲乙",
                10_000,
            );
        }
        assert!(eng.user_store().query_span_delta_with_half_life_ticks(Some('甲'), "bb", "乙", 10_000) > 1.0);

        // Incremental typing `aabb`: standalone `甲乙` MUST receive its +6.5 standalone_topup and win #1!
        let mut s_inc = Session::new(DecodeConfig::default());
        let snap_4_inc = type_keys(&mut s_inc, &eng, "aabb");
        assert_eq!(snap_4_inc.candidates[0].text, "甲乙", "B4: known-word standalone_topup must not be lost to Zh+Zh habit dedup");
        let (_, u_standalone) = eng.session_step_telemetry(&s_inc).candidate_orthogonal_scores[0];
        assert!(u_standalone >= 6.0, "B4: standalone_topup should deliver ~6.5 nats, got {u_standalone}");

        // Cold decode parity on `aabb`.
        let mut s_cold4 = Session::new_readonly(DecodeConfig::default());
        let snap_4_cold = s_cold4.handle_sequence_fast(&eng, "aabb");
        assert_eq!(snap_4_inc.candidates[0].text, snap_4_cold.candidates[0].text);
        assert!((snap_4_inc.candidates[0].score - snap_4_cold.candidates[0].score).abs() < 1e-9);

        // Extend incrementally to `aabbcc`: `standalone_topup` must NOT leak from prefix snapshot!
        let snap_6_inc = type_keys(&mut s_inc, &eng, "cc");
        let mut s_cold6 = Session::new_readonly(DecodeConfig::default());
        let snap_6_cold = s_cold6.handle_sequence_fast(&eng, "aabbcc");
        assert_eq!(snap_6_inc.candidates[0].text, "丙丁戊", "B4: long sentence must NOT inherit standalone_topup");
        assert_eq!(snap_6_inc.candidates[0].text, snap_6_cold.candidates[0].text);
        assert!(
            (snap_6_inc.candidates[0].score - snap_6_cold.candidates[0].score).abs() < 1e-9,
            "B4: PrefixReuse parity must hold across standalone -> extended sentence"
        );
    }

    // B5: Symmetry veto MUST propagate to Step 4 even when the phrase is OOV with an internal
    // transition < -6.5 (so Step 4's OOV staging condition would otherwise fire and promote!).
    {
        let sym_oov_dict = "\
请\tqy\t80000
他\tta\t90000
她\tta\t70000
她\ttanv\t70000
打\tda\t80000
";
        let sym_oov_lm = "\
U\t请\t-4.0\t-0.3
U\t他\t-3.5\t-0.3
U\t她\t-7.5\t-0.3
U\t打\t-7.2\t-0.3
B\t请\t他\t-2.0\t-0.2
B\t他\t打\t-2.0\t-0.2
";
        let mk_eng = || {
            Engine::from_parts("的\ta\t1000\n", "hello\t1000\n", sym_oov_lm)
                .unwrap()
                .with_mohu_zrm_yaml(sym_oov_dict)
                .unwrap()
        };
        let k = format!("{MOHU_ZRM_CODE_PREFIX}qytada");
        let reg = encode_regime_tag(true, false, false, 0);

        // (a) Active 1-hit draft `请她打` + delete `请他打` + aux-retype `qytanvda` (OOV, lm_score < -6.5):
        //     Step 1b rejects symmetry, Step 4 MUST ALSO reject AND `StageOnly` atomically blocks promotion!
        let eng_a = mk_eng();
        eng_a.user_store().record_draft_or_promote_with_regime_and_half_life_ticks(&k, "请她打", Some(1.2), reg, 10_000);
        let mut sa = Session::new(mohu_cfg());
        assert_eq!(type_keys(&mut sa, &eng_a, "qytada").candidates[0].text, "请他打");
        sa.handle_key(&eng_a, KeyAction::Space);
        for _ in 0..3 {
            sa.handle_key(&eng_a, KeyAction::Backspace);
        }
        let sn = type_keys(&mut sa, &eng_a, "qytanvda");
        assert_eq!(sn.candidates[0].text, "请她打");
        assert!(
            sn.candidates[0].spans[1..].iter().any(|sp| sp.lm_score < -6.5),
            "test fixture must trigger Step 4's < -6.5 OOV transition gate, got {:?}",
            sn.candidates[0].spans
        );
        sa.handle_key(&eng_a, KeyAction::Space);
        assert_eq!(
            eng_a.user_store_summary().personal_entity_count,
            0,
            "B5: Step 4 must NEVER promote an active symmetry-vetoed draft"
        );
        assert!(eng_a.user_store().has_active_draft_phrase(&k, "请她打"));

        // (b) No prior draft: symmetry-only aux-retype `请他打 -> 请她打` must not even stage a new draft!
        let eng_b = mk_eng();
        let mut sb = Session::new(mohu_cfg());
        assert_eq!(type_keys(&mut sb, &eng_b, "qytada").candidates[0].text, "请他打");
        sb.handle_key(&eng_b, KeyAction::Space);
        for _ in 0..3 {
            sb.handle_key(&eng_b, KeyAction::Backspace);
        }
        assert_eq!(type_keys(&mut sb, &eng_b, "qytanvda").candidates[0].text, "请她打");
        sb.handle_key(&eng_b, KeyAction::Space);
        assert_eq!(eng_b.user_store_summary().personal_entity_count, 0);
        assert!(
            !eng_b.user_store().has_active_draft_phrase(&k, "请她打"),
            "B5: symmetry-only aux-retype must not stage a draft via Step 4"
        );
    }

    // B6: Multi-span `AmendCorrection` (`span_range = 0..2`, `bare_code = "mzvg"`, `丹好 -> 奇好`)
    // MUST enforce explicit Tiger 2-code `dict_rank == 1` protection identically to singleton `0..1`,
    // while keeping positive controls (`jxvg: 基好 -> 计好`, `qpvg: 甲好 -> 乙好`) passing!
    {
        let tiger_dict = "\
你\tjx\t90000
基\tjx\t60000
计\tjxk\t55000
丹\tmz\t90000
奇\tmzk\t50000
甲\tqpa\t60000
乙\tqpb\t55000
好\tvg\t90000
";
        let tiger_lm = "\
U\t你\t-3.0\t-0.3
U\t基\t-4.2\t-0.3
U\t计\t-4.5\t-0.3
U\t丹\t-4.0\t-0.3
U\t奇\t-6.0\t-0.3
U\t甲\t-4.2\t-0.3
U\t乙\t-4.5\t-0.3
U\t好\t-3.2\t-0.3
";
        // (1) Singleton representation (`0..1`, `mz` / `mzk`, `丹 -> 奇`) blocked.
        for bad_code in ["mz", "mzk"] {
            let eng = Engine::from_parts(tiger_dict, "hello\t1000\n", tiger_lm).unwrap();
            let mut st = Session::new(DecodeConfig::default());
            assert_eq!(type_keys(&mut st, &eng, "mzkvg").candidates[0].text, "奇好");
            st.push_amend_correction(AmendCorrection {
                scheme: InputScheme::Tiger,
                bare_code: bad_code.into(),
                rejected_surface: "丹".into(),
                preferred_surface: "奇".into(),
                span_range: 0..1,
                score_gap: Some(3.0),
                regime_tag: engine_regime_tag(&eng, false),
                aux_len: 1,
                left_cjk: None,
            });
            st.handle_key(&eng, KeyAction::Space);
            assert_eq!(eng.user_store_summary().personal_entity_count, 0, "B6 singleton `{bad_code}` must be blocked");
            assert!(!eng.user_store().has_multichar_rejects());
        }

        // (2) Multi-span representation (`0..2`, `mzvg`, `丹好 -> 奇好`) ALSO blocked!
        {
            let eng = Engine::from_parts(tiger_dict, "hello\t1000\n", tiger_lm).unwrap();
            let mut st = Session::new(DecodeConfig::default());
            assert_eq!(type_keys(&mut st, &eng, "mzkvg").candidates[0].text, "奇好");
            st.push_amend_correction(AmendCorrection {
                scheme: InputScheme::Tiger,
                bare_code: "mzvg".into(),
                rejected_surface: "丹好".into(),
                preferred_surface: "奇好".into(),
                span_range: 0..2,
                score_gap: Some(3.0),
                regime_tag: engine_regime_tag(&eng, true),
                aux_len: 1,
                left_cjk: None,
            });
            st.handle_key(&eng, KeyAction::Space);
            assert_eq!(eng.user_store_summary().personal_entity_count, 0, "B6 multi-span `mzvg: 丹好->奇好` must be blocked");
            assert!(!eng.user_store().has_multichar_rejects(), "B6 multi-span must not record paired rejection");
        }

        // (3) Positive controls (`jxvg: 基好->计好` and `qpvg: 甲好->乙好` in 0..2) succeed!
        for (keys, code, rej, pref) in [
            ("jxkvg", "jxvg", "基好", "计好"),
            ("qpbvg", "qpvg", "甲好", "乙好"),
        ] {
            let eng = Engine::from_parts(tiger_dict, "hello\t1000\n", tiger_lm).unwrap();
            let mut st = Session::new(DecodeConfig::default());
            assert_eq!(type_keys(&mut st, &eng, keys).candidates[0].text, pref);
            st.push_amend_correction(AmendCorrection {
                scheme: InputScheme::Tiger,
                bare_code: code.into(),
                rejected_surface: rej.into(),
                preferred_surface: pref.into(),
                span_range: 0..2,
                score_gap: Some(3.5),
                regime_tag: engine_regime_tag(&eng, true),
                aux_len: 1,
                left_cjk: None,
            });
            st.handle_key(&eng, KeyAction::Space);
            assert_eq!(eng.user_store_summary().personal_entity_count, 1, "B6 positive control `{code}: {rej}->{pref}` must succeed");
        }
    }

    // B7: Read-only sessions MUST NOT mutate reverse-lookup notebook OR revert live learning on Backspace
    // (verified in-memory AND across SQLite flush + reopen!).
    {
        let tmp_dir = std::env::temp_dir().join(format!(
            "tiger_p0_b7_readonly_{}_{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let data_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        {
            let eng = Engine::load_from_dir_with_user_dir(&data_dir, Some(&tmp_dir)).unwrap();
            assert_eq!(eng.user_store_summary().notebook_count, 0);

            // (a) `Session::new_readonly` selecting reverse-lookup candidate MUST NOT mutate notebook!
            let mut ro = Session::new_readonly(DecodeConfig::default());
            let snap = type_keys(&mut ro, &eng, "`taotie");
            assert!(!snap.candidates.is_empty(), "expected pinyin reverse-lookup candidates for `taotie");
            ro.handle_key(&eng, KeyAction::SelectCandidate { index: 1 });
            assert_eq!(
                eng.user_store_summary().notebook_count,
                0,
                "B7: readonly session must NOT write reverse-lookup notebook"
            );

            // (b) Make a learned commit via read-write session (MohuZrm `mabn` -> select non-#1),
            //     switch to readonly, press Backspace -> live learned records MUST stay untouched!
            let mut rw = Session::new(mohu_cfg());
            let pre = type_keys(&mut rw, &eng, "mabn");
            let pick_idx = pre
                .candidates
                .iter()
                .enumerate()
                .skip(1)
                .find(|(_, c)| c.consumed_keys == pre.active_key_count && c.text.chars().count() >= 2)
                .map(|(i, _)| i + 1)
                .expect("expected non-#1 multi-char full candidate on MohuZrm mabn");
            rw.handle_key(&eng, KeyAction::SelectCandidate { index: pick_idx });
            let summary_before_bs = eng.user_store_summary();
            assert!(
                summary_before_bs.habit_count > 0 || summary_before_bs.personal_entity_count > 0,
                "expected learned write before readonly backspace, got {summary_before_bs:?}"
            );
            rw.set_readonly_store(true);
            for _ in 0..4 {
                rw.handle_key(&eng, KeyAction::Backspace);
            }
            let summary_after_bs = eng.user_store_summary();
            assert_eq!(
                (summary_after_bs.habit_count, summary_after_bs.personal_entity_count, summary_after_bs.bigram_count),
                (summary_before_bs.habit_count, summary_before_bs.personal_entity_count, summary_before_bs.bigram_count),
                "B7: readonly Backspace must NOT revert live learning state"
            );
            eng.user_store().flush_checked().unwrap();
        }
        // Reopen SQLite from disk and verify BOTH notebook == 0 AND learned state still persisted!
        let reopened = Engine::load_from_dir_with_user_dir(&data_dir, Some(&tmp_dir)).unwrap();
        let rs = reopened.user_store_summary();
        assert_eq!(rs.notebook_count, 0, "B7 SQLite reopen: notebook must remain empty");
        assert!(
            rs.habit_count > 0 || rs.personal_entity_count > 0,
            "B7 SQLite reopen: live learning must not have been reverted by readonly Backspace"
        );
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    // M4 + N1: Draft surfacing preserves Top-5 budget AND strict `< #1` score inequality even under
    // 6 literally equal leaders (`rank_penalty_beta = 0.0`, asserting 6-way tie precondition AND
    // that the tail-clamping fallback branch actually executes) and when an existing clean draft sits at rank 5!
    {
        // 6 distinct combinations with identical weights & unigram/bigram scores + rank_penalty_beta=0.0 -> 6 equal leaders!
        let tie6_dict = "\
甲\taa\t90000
乙\taa\t90000
丙\taa\t90000
丁\tbb\t90000
戊\tbb\t90000
己\taac\t50000
庚\tbbc\t50000
辛\taad\t50000
壬\tbbd\t50000
";
        let tie6_lm = "\
U\t甲\t-4.0\t-0.3
U\t乙\t-4.0\t-0.3
U\t丙\t-4.0\t-0.3
U\t丁\t-4.0\t-0.3
U\t戊\t-4.0\t-0.3
U\t己\t-6.5\t-0.3
U\t庚\t-6.5\t-0.3
U\t辛\t-6.5\t-0.3
U\t壬\t-6.5\t-0.3
B\t甲\t丁\t-1.5\t0.0
B\t甲\t戊\t-1.5\t0.0
B\t乙\t丁\t-1.5\t0.0
B\t乙\t戊\t-1.5\t0.0
B\t丙\t丁\t-1.5\t0.0
B\t丙\t戊\t-1.5\t0.0
";
        let tie_cfg = DecodeConfig { rank_penalty_beta: 0.0, ..DecodeConfig::default() };
        let eng = Engine::from_parts(tie6_dict, "hello\t1000\n", tie6_lm).unwrap();
        let reg = encode_regime_tag(true, false, false, 0);

        // N1: Explicitly verify the 6-way tie precondition BEFORE inserting any draft!
        let mut s_pre = Session::new(tie_cfg.clone());
        let pre_snap = type_keys(&mut s_pre, &eng, "aabb");
        assert!(pre_snap.candidates.len() >= 6, "N1: expected >= 6 baseline leaders");
        for i in 1..6 {
            assert!(
                (pre_snap.candidates[i].score - pre_snap.candidates[0].score).abs() < 1e-12,
                "N1: baseline must have 6 literally equal leaders, idx {i} got {} vs {}",
                pre_snap.candidates[i].score,
                pre_snap.candidates[0].score
            );
        }

        // (a) 6 equal leaders + 1 draft (`己庚`): must appear in Top-5 with STRICT `score < #1`,
        //     monotonic list, AND verify the tie-clamping fallback branch actually executed!
        eng.user_store().record_draft_or_promote_with_regime_and_half_life_ticks("aabb", "己庚", Some(1.2), reg, 10_000);
        let mut s1 = Session::new(tie_cfg.clone());
        let snap1 = type_keys(&mut s1, &eng, "aabb");
        let d1_pos = snap1.candidates.iter().position(|c| c.text == "己庚").expect("M4(a): draft must appear");
        assert!((1..5).contains(&d1_pos), "M4(a): draft must be in Top-5 (ranks 2..=5), got idx {d1_pos}");
        assert!(
            snap1.candidates[d1_pos].score < snap1.candidates[0].score,
            "M4(a): draft score must be STRICTLY < #1 ({} vs {})",
            snap1.candidates[d1_pos].score,
            snap1.candidates[0].score
        );
        // N1: Verify the tail-clamping fallback branch ran: tied leader placed after the draft was
        // clamped down to `floor_score == draft.score < top0_score` and its genuine score was recorded.
        let clamped_tail = &snap1.candidates[d1_pos + 1];
        assert!(
            (clamped_tail.score - snap1.candidates[d1_pos].score).abs() < 1e-12
                && clamped_tail.score < pre_snap.candidates[0].score,
            "N1: tied tail leader after inserted draft must be clamped by fallback branch"
        );
        let fb_gen = &eng.session_step_telemetry(&s1).fallback_genuine_scores;
        assert!(
            fb_gen.iter().any(|(t, sc)| t == &clamped_tail.text && (*sc - pre_snap.candidates[0].score).abs() < 1e-12),
            "N1: fallback_genuine_scores must record genuine pre-clamp score for clamped tied leader '{}', got {:?}",
            clamped_tail.text,
            fb_gen
        );
        for win in snap1.candidates.windows(2) {
            assert!(win[0].score >= win[1].score, "M4(a): scores must stay monotonic: {:?} vs {:?}", win[0].score, win[1].score);
        }

        // (b) Existing clean draft at rank 5 (`idx = 4`) + second missing draft (`辛壬`):
        //     BOTH drafts MUST stay inside Top-5 with strict `< #1` and monotonic descending scores!
        let eng2 = Engine::from_parts(tie6_dict, "hello\t1000\n", tie6_lm).unwrap();
        let mut s_base = Session::new(tie_cfg.clone());
        let base_snap = type_keys(&mut s_base, &eng2, "aabb");
        let existing_r5 = base_snap.candidates[4].text.clone();
        eng2.user_store().record_draft_or_promote_with_regime_and_half_life_ticks("aabb", &existing_r5, Some(1.2), reg, 10_000);
        eng2.user_store().record_draft_or_promote_with_regime_and_half_life_ticks("aabb", "辛壬", Some(1.2), reg, 10_000);
        let mut s2 = Session::new(tie_cfg);
        let snap2 = type_keys(&mut s2, &eng2, "aabb");
        let pos_existing = snap2.candidates.iter().position(|c| c.text == existing_r5).expect("M4(b): existing rank-5 draft missing");
        let pos_new = snap2.candidates.iter().position(|c| c.text == "辛壬").expect("M4(b): new draft missing");
        assert!((1..5).contains(&pos_existing), "M4(b): existing rank-5 draft pushed out of Top-5 to idx {pos_existing}");
        assert!((1..5).contains(&pos_new), "M4(b): new draft not in Top-5, got idx {pos_new}");
        assert!(snap2.candidates[pos_existing].score < snap2.candidates[0].score, "M4(b): existing draft score must be strictly < #1");
        assert!(snap2.candidates[pos_new].score < snap2.candidates[0].score, "M4(b): new draft score must be strictly < #1");
        for win in snap2.candidates.windows(2) {
            assert!(win[0].score >= win[1].score, "M4(b): scores must stay monotonic: {:?} vs {:?}", win[0].score, win[1].score);
        }
    }

    // M5: Embedded-space `"Hello World"` decode produces committed `"Hello "` + active `"World"` -> `"Hello World"`
    // cleanly under `Session::new_readonly` with zero store/notebook mutation.
    {
        let eng = synth_mohu_engine();
        let rev0 = eng.user_store().scoring_revision();
        let tick0 = eng.user_store().commit_tick();
        let nb0 = eng.user_store_summary().notebook_count;
        let mut ro = Session::new_readonly(mohu_cfg());
        let snap = ro.handle_sequence_fast(&eng, "Hello World");
        let active_top1 = snap.candidates.first().map(|c| c.text.as_str()).unwrap_or("");
        let agg = format!("{}{}", snap.committed_history, active_top1);
        assert_eq!(agg.replace(' ', ""), "HelloWorld", "M5: embedded-space aggregation must reconstruct HelloWorld, got '{agg}'");
        assert_eq!(eng.user_store().scoring_revision(), rev0);
        assert_eq!(eng.user_store().commit_tick(), tick0);
        assert_eq!(eng.user_store_summary().notebook_count, nb0);
    }

    // N2: Parameterize low-gap (< 2.0) standalone 2-char known-word selection (`历史 -> 历时` on `liui`)
    // across BOTH `InputScheme::Tiger` and `InputScheme::MohuZrm` (mounting the miniature Mohu dict and
    // verifying scheme-namespaced habits/bigrams stay 0.0 while standalone flips and long sentence holds).
    {
        let known2_dict = "\
历\tli\t100000
史\tui\t100000
时\tui\t90000
经\tjy\t100000
验\tyj\t100000
";
        let known2_lm = "\
U\t历\t-4.5
U\t史\t-4.5
U\t时\t-4.6
U\t经\t-4.5
U\t验\t-4.5
B\t历史\t-2.55
B\t历时\t-3.35
B\t史经\t-5.00
B\t时经\t-5.00
B\t经验\t-1.20
W\t历史\t1.38
W\t历时\t0.82
W\t经验\t2.00
";
        for scheme in [InputScheme::Tiger, InputScheme::MohuZrm] {
            let eng = Engine::from_parts(known2_dict, "hello\t1000\n", known2_lm)
                .unwrap()
                .with_mohu_zrm_yaml(known2_dict)
                .unwrap();
            let cfg = DecodeConfig {
                enable_user_learning: true,
                enable_fast_phrases: false,
                input_scheme: scheme,
                ..DecodeConfig::default()
            };
            let ui_key = match scheme {
                InputScheme::Tiger => "ui".to_string(),
                InputScheme::MohuZrm => format!("{MOHU_ZRM_CODE_PREFIX}ui"),
            };

            // Baseline: `liui` -> `历史` with low gap (< 2.0), `liuijyyj` -> `历史经验`.
            let base_short = type_keys(&mut Session::new(cfg.clone()), &eng, "liui");
            assert_eq!(base_short.candidates[0].text, "历史", "N2({scheme:?}): baseline #1 must be 历史");
            let idx_ls = base_short.candidates.iter().position(|c| c.text == "历时").expect("历时 candidate");
            let gap = base_short.candidates[0].score - base_short.candidates[idx_ls].score;
            assert!(gap > 0.0 && gap < 2.0, "N2({scheme:?}): fixture must exercise low-gap (<2.0) override, got {gap}");
            assert_eq!(type_keys(&mut Session::new(cfg.clone()), &eng, "liuijyyj").candidates[0].text, "历史经验");

            // User explicitly selects `历时` twice standalone.
            for _ in 0..2 {
                let mut s = Session::new(cfg.clone());
                let pre = type_keys(&mut s, &eng, "liui");
                let pos = pre.candidates.iter().position(|c| c.text == "历时").unwrap();
                s.handle_key(&eng, KeyAction::SelectCandidate { index: pos + 1 });
            }

            // Must route through `personal_entities` (NOT raw scheme-namespaced `ctx_habits` or `user_bigrams`).
            assert_eq!(eng.user_store_summary().personal_entity_count, 1, "N2({scheme:?}): must admit personal_entity");
            assert_eq!(
                eng.user_store().query_span_delta_with_half_life_ticks(Some('历'), &ui_key, "时", 10_000),
                0.0,
                "N2({scheme:?}): must NOT leak ctx_habit (历, {ui_key})->时"
            );
            assert_eq!(
                eng.user_store().query_bigram_bonus_for_scheme_with_half_life_ticks(scheme, '历', '时', 10_000),
                0.0,
                "N2({scheme:?}): must NOT leak user_bigram 历->时"
            );

            // Standalone `liui` immediately flips to `历时`, while long sentence `liuijyyj` stays `历史经验` with 0 hijack!
            assert_eq!(type_keys(&mut Session::new(cfg.clone()), &eng, "liui").candidates[0].text, "历时");
            let long_snap = type_keys(&mut Session::new(cfg), &eng, "liuijyyj");
            assert_eq!(
                long_snap.candidates[0].text,
                "历史经验",
                "N2({scheme:?}): known-word standalone preference must NOT hijack long sentence"
            );
        }
    }
}

/// Round-4 core regressions covering B3 (tail-first & head-first multi-amend Backspace undo + SQLite reopen),
/// B4 (multi-char aux-retype / override Tiger explicit 2-code protection with preserved positive controls & Step-4 staging),
/// B5 (simultaneous pending symmetry + non-symmetric aux baseline override cannot promote or stage vetoed canonical draft),
/// and M5 (complete pre-pagination `candidate_final_audit` covers ranks >= 9).
#[test]
fn gate_round4_core_b3_b4_b5_m5_regressions() {
    // 1. B3: Tail-first (`2..4` then `0..2`) AND head-first (`0..2` then `2..4`) duplicate-key `qpvg`
    //    amendments unwind cleanly across partial Backspace, complete Backspace, AND SQLite reopen!
    {
        let qp_dict = "\
甲\tqpa\t60000
乙\tqpb\t55000
好\tvg\t90000
";
        let qp_lm = "\
U\t甲\t-4.0\t-0.3
U\t乙\t-4.5\t-0.3
U\t好\t-3.2\t-0.3
";
        let mut commit_penalties: Vec<f64> = Vec::new();
        let mut partial_penalties: Vec<f64> = Vec::new();
        let mut partial_disk_penalties: Vec<f64> = Vec::new();
        for (label, first_range, second_range) in [
            ("tail_first", 2..4, 0..2),
            ("head_first", 0..2, 2..4),
        ] {
            let tmp = TempDirGuard::new(&format!("r4_b3_{label}"));
            let mut eng = Engine::from_parts(qp_dict, "hello\t1000\n", qp_lm).unwrap();
            eng.reopen_user_store(Some(&tmp.0)).unwrap();
            let reg = engine_regime_tag(&eng, true);

            let mut s = Session::new(DecodeConfig::default());
            assert_eq!(type_keys(&mut s, &eng, "qpbvgqpbvg").candidates[0].text, "乙好乙好");
            for range in [first_range.clone(), second_range.clone()] {
                s.push_amend_correction(AmendCorrection {
                    scheme: InputScheme::Tiger,
                    bare_code: "qpvg".into(),
                    rejected_surface: "甲好".into(),
                    preferred_surface: "乙好".into(),
                    span_range: range,
                    score_gap: Some(3.5),
                    regime_tag: reg,
                    aux_len: 1,
                    left_cjk: None,
                });
            }
            assert_eq!(s.handle_key(&eng, KeyAction::Space).committed.as_deref(), Some("乙好乙好"));
            let ents_after_commit = eng.user_store().lookup_personal_and_draft_entities_with_half_life_ticks("qpvg", 10_000);
            assert_eq!(ents_after_commit.len(), 1, "B3({label}): expected 1 entity");
            assert_eq!(ents_after_commit[0].confirmations, 2, "B3({label}): expected 2 confirmations from disjoint ranges");
            let pen_commit = eng.user_store().paired_rejection_penalty_only("qpvg", "甲好");
            assert!(pen_commit < -0.5, "B3({label}): expected paired rejection penalty after commit, got {pen_commit}");
            commit_penalties.push(pen_commit);

            // Partial Backspace: delete tail `乙好` (2 chars), preserving head `乙好` (`confirmations == 1`)
            // AND preserving the shared paired rejection penalty regardless of arrival order (Round-5 B3)!
            s.handle_key(&eng, KeyAction::Backspace);
            s.handle_key(&eng, KeyAction::Backspace);
            let ents_partial = eng.user_store().lookup_personal_and_draft_entities_with_half_life_ticks("qpvg", 10_000);
            assert_eq!(ents_partial.len(), 1, "B3({label}): partial backspace must preserve head entity");
            assert_eq!(
                ents_partial[0].confirmations, 1,
                "B3({label}): partial backspace must revert tail confirmation (2 -> 1)"
            );
            let pen_partial = eng.user_store().paired_rejection_penalty_only("qpvg", "甲好");
            assert!(
                (pen_partial - pen_commit).abs() < 1e-12,
                "Round-5 B3({label}): partial backspace must retain paired rejection for surviving head (got {pen_partial}, expected {pen_commit})"
            );
            partial_penalties.push(pen_partial);

            eng.user_store().flush_checked().unwrap();
            let mut reopened_mid = Engine::from_parts(qp_dict, "hello\t1000\n", qp_lm).unwrap();
            reopened_mid.reopen_user_store(Some(&tmp.0)).unwrap();
            let ents_mid_disk = reopened_mid.user_store().lookup_personal_and_draft_entities_with_half_life_ticks("qpvg", 10_000);
            assert_eq!(ents_mid_disk.len(), 1);
            assert_eq!(ents_mid_disk[0].confirmations, 1, "B3({label}): SQLite reopen after partial backspace must keep 1 confirmation");
            let pen_mid_disk = reopened_mid.user_store().paired_rejection_penalty_only("qpvg", "甲好");
            assert!(
                (pen_mid_disk - pen_partial).abs() < 1e-12,
                "Round-5 B3({label}): SQLite reopen after partial backspace must keep identical rejection penalty"
            );
            partial_disk_penalties.push(pen_mid_disk);

            // Complete Backspace: delete remaining head `乙好` (2 chars) -> ZERO phantom entity AND ZERO paired rejection!
            s.handle_key(&eng, KeyAction::Backspace);
            s.handle_key(&eng, KeyAction::Backspace);
            assert_eq!(
                eng.user_store_summary().personal_entity_count, 0,
                "B3({label}): complete backspace must leave 0 personal entities"
            );
            assert_eq!(eng.user_store().paired_rejection_penalty_only("qpvg", "甲好"), 0.0);
            assert!(!eng.user_store().has_multichar_rejects(), "B3({label}): complete backspace must clear rejects");

            // Cold SQLite reopen confirms zero persisted phantom entity and zero rejection!
            eng.user_store().flush_checked().unwrap();
            eng.reopen_user_store(Some(&tmp.0)).unwrap();
            assert_eq!(
                eng.user_store_summary().personal_entity_count, 0,
                "B3({label}): SQLite reopen after complete backspace must leave 0 entities"
            );
            assert_eq!(eng.user_store().paired_rejection_penalty_only("qpvg", "甲好"), 0.0);
            assert!(!eng.user_store().has_multichar_rejects(), "B3({label}): SQLite reopen must keep 0 rejects");
        }
        assert!((commit_penalties[0] - commit_penalties[1]).abs() < 1e-12);
        assert!((partial_penalties[0] - partial_penalties[1]).abs() < 1e-12);
        assert!((partial_disk_penalties[0] - partial_disk_penalties[1]).abs() < 1e-12);
    }

    // 2. B4: Multi-character auxiliary retyping (`mztcqnsw -> 丹霞物语`, Backspace 4,
    //    `mzktccqnsw -> 奇蛋物语`) MUST block permanent `mztc -> 奇蛋` entity & rejection,
    //    while preserving Step 4 standalone 1-hit draft staging (`mztcqnsw -> 奇蛋物语` non-hijacking)
    //    AND positive controls (`qpvg` / `jxvg`).
    {
        let dx_dict = "\
丹\tmz\t90000
奇\tmzk\t50000
霞\ttc\t90000
蛋\ttcc\t50000
物\tqn\t90000
语\tsw\t90000
甲\tqpa\t60000
乙\tqpb\t55000
好\tvg\t90000
";
        let dx_lm = "\
U\t丹\t-4.0\t-0.3
U\t奇\t-6.5\t-0.3
U\t霞\t-4.0\t-0.3
U\t蛋\t-6.5\t-0.3
U\t物\t-4.0\t-0.3
U\t语\t-4.0\t-0.3
U\t甲\t-4.0\t-0.3
U\t乙\t-4.5\t-0.3
U\t好\t-3.2\t-0.3
B\t丹\t霞\t-1.5\t0.0
B\t霞\t物\t-2.0\t0.0
B\t物\t语\t-1.5\t0.0
W\t丹霞\t2.5
W\t物语\t2.0
";
        let eng = Engine::from_parts(dx_dict, "hello\t1000\n", dx_lm).unwrap();
        let mut s = Session::new(DecodeConfig::default());
        assert_eq!(type_keys(&mut s, &eng, "mztcqnsw").candidates[0].text, "丹霞物语");
        assert_eq!(s.handle_key(&eng, KeyAction::Space).committed.as_deref(), Some("丹霞物语"));
        for _ in 0..4 {
            s.handle_key(&eng, KeyAction::Backspace);
        }
        assert_eq!(type_keys(&mut s, &eng, "mzktccqnsw").candidates[0].text, "奇蛋物语");
        assert_eq!(s.handle_key(&eng, KeyAction::Space).committed.as_deref(), Some("奇蛋物语"));

        assert_eq!(
            eng.user_store_summary().personal_entity_count, 0,
            "B4: aux retype `丹霞物语 -> 奇蛋物语` must NOT create permanent `mztc -> 奇蛋` entity"
        );
        assert!(
            !eng.user_store().has_multichar_rejects(),
            "B4: aux retype `丹霞物语 -> 奇蛋物语` must NOT create paired rejection against explicit 2-codes `丹霞`"
        );
        // Legitimate Step 4 standalone 1-hit draft staging is preserved and MUST NOT hijack `#1 丹霞物语`.
        assert!(
            eng.user_store().has_active_draft_phrase("mztcqnsw", "奇蛋物语"),
            "B4: legitimate Step 4 standalone 1-hit draft staging on `mztcqnsw` must remain active"
        );
        let check = type_keys(&mut Session::new(DecodeConfig::default()), &eng, "mztcqnsw");
        assert_eq!(check.candidates[0].text, "丹霞物语", "B4: 1-hit draft must never hijack explicit `#1 丹霞物语`");
        assert!(check.candidates.iter().take(5).any(|c| c.text == "奇蛋物语"));

        // Direct multi-char non-#1 selection override on `mztc` (`丹霞 -> 奇蛋`) is also blocked (N1: non-silent assertion).
        let eng_ov = Engine::from_parts(dx_dict, "hello\t1000\n", dx_lm).unwrap();
        let mut s_ov = Session::new(DecodeConfig::default());
        let pre_ov = type_keys(&mut s_ov, &eng_ov, "mztc");
        assert_eq!(pre_ov.candidates[0].text, "丹霞");
        let pos = pre_ov
            .candidates
            .iter()
            .position(|c| c.text == "奇蛋")
            .expect("N1: 奇蛋 must be visible in candidate list for mztc");
        assert!(pos >= 1, "N1: 奇蛋 must rank below #1 丹霞");
        let ov_commit = s_ov.handle_key(&eng_ov, KeyAction::SelectCandidate { index: pos + 1 });
        assert_eq!(ov_commit.committed.as_deref(), Some("奇蛋"), "N1: direct override must commit 奇蛋");
        assert_eq!(eng_ov.user_store_summary().personal_entity_count, 0, "B4: direct override `mztc: 丹霞->奇蛋` must be blocked");
        assert!(!eng_ov.user_store().has_multichar_rejects());

        // Positive control: `qpvg` (`甲好 -> 乙好` where neither is explicit 2-code) succeeds via aux retype!
        let eng_pos = Engine::from_parts(dx_dict, "hello\t1000\n", dx_lm).unwrap();
        let mut s_pos = Session::new(DecodeConfig::default());
        assert_eq!(type_keys(&mut s_pos, &eng_pos, "qpvg").candidates[0].text, "甲好");
        s_pos.handle_key(&eng_pos, KeyAction::Space);
        s_pos.handle_key(&eng_pos, KeyAction::Backspace);
        s_pos.handle_key(&eng_pos, KeyAction::Backspace);
        assert_eq!(type_keys(&mut s_pos, &eng_pos, "qpbvg").candidates[0].text, "乙好");
        s_pos.handle_key(&eng_pos, KeyAction::Space);
        assert_eq!(eng_pos.user_store_summary().personal_entity_count, 1, "B4 positive control: `qpvg` aux retype must succeed");
    }

    // 3. B5: Simultaneous pending symmetry (`请他打 -> 请她打`) AND non-symmetric auxiliary baseline
    //    override (`qytanvda` baseline `晴她答` -> explicit `#2 请她打`) MUST NOT promote or stage
    //    the symmetry-vetoed canonical draft `mohu_zrm:qytada -> 请她打`!
    {
        let b5_dict = "\
请\tqy\t85000
晴\tqy\t80000
他\tta\t90000
她\tta\t70000
她\ttanv\t70000
打\tda\t85000
答\tda\t80000
";
        let b5_lm = "\
U\t请\t-4.0
U\t晴\t-4.2
U\t他\t-3.5
U\t她\t-7.5
U\t打\t-7.2
U\t答\t-7.0
B\t请他\t-0.8
B\t他打\t-0.8
B\t晴他\t-6.0
B\t他答\t-6.0
B\t晴她\t-2.2
B\t她答\t-2.2
B\t请她\t-4.0
B\t她打\t-4.0
";
        let mk_eng = || {
            Engine::from_parts("的\ta\t1000\n", "hello\t1000\n", b5_lm)
                .unwrap()
                .with_mohu_zrm_yaml(b5_dict)
                .unwrap()
        };
        let canon_k = format!("{MOHU_ZRM_CODE_PREFIX}qytada");
        let reg = encode_regime_tag(true, false, false, 0);

        // (a) Pre-seeded active canonical draft `mohu_zrm:qytada -> 请她打` must NEVER be promoted by Step 2a!
        let eng_a = mk_eng();
        eng_a.user_store().record_draft_or_promote_with_regime_and_half_life_ticks(&canon_k, "请她打", Some(1.2), reg, 10_000);
        let mut sa = Session::new(mohu_cfg());
        assert_eq!(type_keys(&mut sa, &eng_a, "qytada").candidates[0].text, "请他打");
        sa.handle_key(&eng_a, KeyAction::Space);
        for _ in 0..3 {
            sa.handle_key(&eng_a, KeyAction::Backspace);
        }
        let pre_aux = type_keys(&mut sa, &eng_a, "qytanvda");
        assert_eq!(pre_aux.candidates[0].text, "晴她答", "B5 fixture: aux baseline must be non-symmetric 晴她答");
        let pick_idx = pre_aux.candidates.iter().position(|c| c.text == "请她打").expect("B5 fixture: 请她打 must be visible");
        assert!(pick_idx >= 1);
        assert_eq!(
            sa.handle_key(&eng_a, KeyAction::SelectCandidate { index: pick_idx + 1 }).committed.as_deref(),
            Some("请她打")
        );
        assert!(
            eng_a.user_store().lookup_personal_entities_with_half_life_ticks(&canon_k, 10_000).is_empty(),
            "B5: Step 2a MUST NOT promote symmetry-vetoed canonical draft `qytada -> 请她打`"
        );
        assert!(
            eng_a.user_store().has_active_draft_phrase(&canon_k, "请她打"),
            "B5: vetoed canonical draft should remain unpromoted"
        );

        // (b) Without any pre-existing draft, Step 2a must NOT stage a symmetry-vetoed canonical draft either!
        let eng_b = mk_eng();
        let mut sb = Session::new(mohu_cfg());
        assert_eq!(type_keys(&mut sb, &eng_b, "qytada").candidates[0].text, "请他打");
        sb.handle_key(&eng_b, KeyAction::Space);
        for _ in 0..3 {
            sb.handle_key(&eng_b, KeyAction::Backspace);
        }
        let pre_b = type_keys(&mut sb, &eng_b, "qytanvda");
        assert_eq!(pre_b.candidates[0].text, "晴她答");
        let pick_b = pre_b.candidates.iter().position(|c| c.text == "请她打").unwrap();
        sb.handle_key(&eng_b, KeyAction::SelectCandidate { index: pick_b + 1 });
        assert!(eng_b.user_store().lookup_personal_entities_with_half_life_ticks(&canon_k, 10_000).is_empty());
        assert!(
            !eng_b.user_store().has_active_draft_phrase(&canon_k, "请她打"),
            "B5: Step 2a must NOT stage a symmetry-vetoed canonical draft on `qytada`"
        );
    }

    // 4. M5: `DecodeStepTelemetry::candidate_final_audit` exposes ALL post-rerank candidates BEFORE
    //    pagination (covering ranks 9..=12+ even when `page_size = 8`).
    {
        let m5_dict = "\
甲\taa\t90000
乙\taa\t88000
丙\taa\t86000
丁\taa\t84000
戊\tbb\t90000
己\tbb\t88000
庚\tbb\t86000
";
        let m5_lm = "\
U\t甲\t-4.0\t-0.3
U\t乙\t-4.1\t-0.3
U\t丙\t-4.2\t-0.3
U\t丁\t-4.3\t-0.3
U\t戊\t-4.0\t-0.3
U\t己\t-4.1\t-0.3
U\t庚\t-4.2\t-0.3
";
        let eng = Engine::from_parts(m5_dict, "hello\t1000\n", m5_lm).unwrap();
        // Use page_size=4 so 12 candidates span 3 pages (ranks 1..=12).
        let cfg = DecodeConfig { page_size: 4, enable_fast_phrases: false, ..DecodeConfig::default() };
        let mut s = Session::new(cfg);
        let p0 = type_keys(&mut s, &eng, "aabb");
        let audit = eng.session_step_telemetry(&s).candidate_final_audit.clone();
        assert_eq!(p0.candidates.len(), 4, "M5: page 0 must be paginated to 4");
        assert!(audit.len() >= 8, "M5: candidate_final_audit must cover ranks beyond page 0, got {}", audit.len());
        for (c, (at, ak, asc)) in p0.candidates.iter().zip(&audit[..4]) {
            assert_eq!((&c.text, c.consumed_keys, c.score), (at, *ak, *asc));
        }
        let p1 = s.handle_key(&eng, KeyAction::PageNext);
        for (c, (at, ak, asc)) in p1.candidates.iter().zip(&audit[4..4 + p1.candidates.len()]) {
            assert_eq!((&c.text, c.consumed_keys, c.score), (at, *ak, *asc));
        }
    }
}

#[test]
fn round5_b1_b2_m1_core_regressions() {
    // 1. B1: Synthetic function-character singleton overrides colliding with known dictionary words
    //    (e.g. `公布 -> 公不`, `报道 -> 报到`, `不是 -> 不市`) MUST write ZERO contextual habit boosts
    //    AND ZERO beaten-candidate penalties, while preserving content-char contextual overrides (`看次 -> 看词`).
    {
        let syn_dict = "\
公\tgc\t85000
布\tbu\t80000
不\tbu\t90000
报\tbc\t85000
道\tdc\t80000
到\tdc\t90000
是\tui\t90000
市\tui\t80000
看\tkj\t85000
次\tci\t85000
词\tci\t80000
通\ttc\t85000
知\tvi\t85000
";
        let syn_lm = "\
U\t公\t-4.0
U\t布\t-4.2
U\t不\t-3.5
U\t报\t-4.0
U\t道\t-4.2
U\t到\t-3.6
U\t是\t-3.5
U\t市\t-4.5
U\t看\t-4.0
U\t次\t-4.0
U\t词\t-4.5
U\t通\t-4.0
U\t知\t-4.0
B\t公布\t-1.0
B\t公不\t-4.5
B\t报道\t-1.0
B\t报到\t-3.5
B\t不是\t-1.0
B\t不市\t-4.5
B\t看次\t-2.0
B\t看词\t-3.2
B\t布通\t-1.8
B\t不通\t-2.0
B\t通知\t-1.0
W\t公布\t2.4
W\t报道\t2.4
W\t不是\t2.4
W\t通知\t2.4
";
        let eng = Engine::from_parts("的\ta\t1000\n", "hello\t1000\n", syn_lm)
            .unwrap()
            .with_mohu_zrm_yaml(syn_dict)
            .unwrap();
        let mut s = Session::new(mohu_cfg());

        // (a) `公布` overridden by 1-shot `公不` (pref_ch = function char '不'):
        let pre1 = type_keys(&mut s, &eng, "gcbu");
        assert_eq!(pre1.candidates[0].text, "公布");
        let idx1 = pre1.candidates.iter().position(|c| c.text == "公不").expect("公不 must be visible");
        assert!(idx1 >= 1);
        assert_eq!(s.handle_key(&eng, KeyAction::SelectCandidate { index: idx1 + 1 }).committed.as_deref(), Some("公不"));
        assert_eq!(eng.user_store().query_span_delta(Some('公'), &format!("{MOHU_ZRM_CODE_PREFIX}bu"), "不"), 0.0, "B1: function char '不' must not receive 1-shot contextual boost vs known word 公布");
        assert_eq!(eng.user_store().query_span_delta(Some('公'), &format!("{MOHU_ZRM_CODE_PREFIX}bu"), "布"), 0.0, "B1: beaten '布' in known word 公布 must not be penalized");
        // Subsequent sentence `公布通知` MUST remain unhijacked!
        assert_eq!(type_keys(&mut Session::new(mohu_cfg()), &eng, "gcbutcvi").candidates[0].text, "公布通知");

        // (b) `报道` overridden by 1-shot `报到` (pref_ch = function char '到'):
        let pre2 = type_keys(&mut s, &eng, "bcdc");
        assert_eq!(pre2.candidates[0].text, "报道");
        let idx2 = pre2.candidates.iter().position(|c| c.text == "报到").expect("报到 must be visible");
        assert!(idx2 >= 1);
        assert_eq!(s.handle_key(&eng, KeyAction::SelectCandidate { index: idx2 + 1 }).committed.as_deref(), Some("报到"));
        assert_eq!(eng.user_store().query_span_delta(Some('报'), &format!("{MOHU_ZRM_CODE_PREFIX}dc"), "到"), 0.0, "B1: 报到 must not poison 报道");
        assert_eq!(eng.user_store().query_span_delta(Some('报'), &format!("{MOHU_ZRM_CODE_PREFIX}dc"), "道"), 0.0);

        // (c) `不是` overridden by 1-shot `不市` (prev/beaten = function chars '不'/'是'):
        let pre3 = type_keys(&mut s, &eng, "buui");
        assert_eq!(pre3.candidates[0].text, "不是");
        let idx3 = pre3.candidates.iter().position(|c| c.text == "不市").expect("不市 must be visible");
        assert!(idx3 >= 1);
        assert_eq!(s.handle_key(&eng, KeyAction::SelectCandidate { index: idx3 + 1 }).committed.as_deref(), Some("不市"));
        assert_eq!(eng.user_store().query_span_delta(Some('不'), &format!("{MOHU_ZRM_CODE_PREFIX}ui"), "市"), 0.0, "B1: 不市 must not poison 不是");
        assert_eq!(eng.user_store().query_span_delta(Some('不'), &format!("{MOHU_ZRM_CODE_PREFIX}ui"), "是"), 0.0);

        // (d) Positive control: non-function content override (`看次 -> 看词`) STILL learns!
        let pre4 = type_keys(&mut s, &eng, "kjci");
        assert_eq!(pre4.candidates[0].text, "看次");
        let idx4 = pre4.candidates.iter().position(|c| c.text == "看词").expect("看词 must be visible");
        assert!(idx4 >= 1);
        assert_eq!(s.handle_key(&eng, KeyAction::SelectCandidate { index: idx4 + 1 }).committed.as_deref(), Some("看词"));
        assert!(
            eng.user_store().query_span_delta(Some('看'), &format!("{MOHU_ZRM_CODE_PREFIX}ci"), "词") > 0.0
                || !eng.user_store().lookup_personal_entities_with_half_life_ticks(&format!("{MOHU_ZRM_CODE_PREFIX}kjci"), 10_000).is_empty(),
            "B1 positive control: content-char override 看次 -> 看词 must still be learned"
        );
    }

    // 2. B2: Reversed competitor roles with SAME bare raw code (`qytada`):
    //    Seed active 1-hit draft `mohu_zrm:qytada -> 请她打`, commit `晴她答` on `qytada`,
    //    Backspace 3, retype `qytada`, select `请她打` over baseline `请他打`.
    //    MUST NOT create permanent `PersonalEntity` under `mohu_zrm:qytada`, MUST NOT remove/promote
    //    the vetoed draft, and MUST NOT leak Step-3 `ctx_habits` biasing `请她打` over `请他打`,
    //    while legitimate auxiliary destination `mohu_zrm:qytanvda -> 请她打` still works!
    {
        let b2_dict = "\
请\tqy\t85000
晴\tqy\t80000
他\tta\t90000
她\tta\t70000
她\ttanv\t70000
打\tda\t85000
答\tda\t80000
";
        let b2_lm = "\
U\t请\t-4.0
U\t晴\t-4.2
U\t他\t-3.5
U\t她\t-7.5
U\t打\t-7.2
U\t答\t-7.0
B\t请他\t-0.8
B\t他打\t-0.8
B\t晴他\t-6.0
B\t他答\t-6.0
B\t晴她\t-2.2
B\t她答\t-2.2
B\t请她\t-4.0
B\t她打\t-4.0
";
        let eng = Engine::from_parts("的\ta\t1000\n", "hello\t1000\n", b2_lm)
            .unwrap()
            .with_mohu_zrm_yaml(b2_dict)
            .unwrap();
        let canon_k = format!("{MOHU_ZRM_CODE_PREFIX}qytada");
        let reg = encode_regime_tag(true, false, false, 0);
        eng.user_store().record_draft_or_promote_with_regime_and_half_life_ticks(&canon_k, "请她打", Some(1.2), reg, 10_000);

        let mut s = Session::new(mohu_cfg());
        let pre_del = type_keys(&mut s, &eng, "qytada");
        assert_eq!(pre_del.candidates[0].text, "请他打");
        let idx_wrong = pre_del.candidates.iter().position(|c| c.text == "晴她答").expect("B2 fixture: 晴她答 must be visible");
        assert!(idx_wrong >= 1);
        assert_eq!(s.handle_key(&eng, KeyAction::SelectCandidate { index: idx_wrong + 1 }).committed.as_deref(), Some("晴她答"));
        for _ in 0..3 {
            s.handle_key(&eng, KeyAction::Backspace);
        }
        let pre_retype = type_keys(&mut s, &eng, "qytada");
        assert_eq!(pre_retype.candidates[0].text, "请他打", "B2 fixture: retype baseline must be 请他打");
        let idx_ta = pre_retype.candidates.iter().position(|c| c.text == "请她打").expect("B2 fixture: 请她打 must be visible");
        assert!(idx_ta >= 1);
        assert_eq!(s.handle_key(&eng, KeyAction::SelectCandidate { index: idx_ta + 1 }).committed.as_deref(), Some("请她打"));

        assert!(
            eng.user_store().lookup_personal_entities_with_half_life_ticks(&canon_k, 10_000).is_empty(),
            "B2: reversed-competitor same-raw-code retype MUST NOT bypass symmetry veto to create PersonalEntity on `mohu_zrm:qytada`"
        );
        assert!(
            eng.user_store().has_active_draft_phrase(&canon_k, "请她打"),
            "B2: vetoed 1-hit draft must remain unpromoted and intact"
        );
        assert_eq!(
            eng.user_store().query_span_delta(Some('她'), &format!("{MOHU_ZRM_CODE_PREFIX}da"), "打"),
            0.0,
            "B2: Step-3 must not leak indirect contextual habit `('她', da, 打)` biasing 请她打 over 请他打"
        );
        assert_eq!(
            type_keys(&mut Session::new(mohu_cfg()), &eng, "qytada").candidates[0].text,
            "请他打",
            "B2: bare `qytada` must remain unhijacked at `#1 请他打`"
        );

        // Positive control: distinct auxiliary-code destination `mohu_zrm:qytanvda` STILL records legitimately
        // even when `mohu_zrm:qytada` is symmetry-vetoed (commit `请他打` -> Backspace 3 -> `qytanvda` pick `请她打` over `晴她答`)!
        let aux_k = format!("{MOHU_ZRM_CODE_PREFIX}qytanvda");
        let eng_aux = Engine::from_parts("的\ta\t1000\n", "hello\t1000\n", b2_lm)
            .unwrap()
            .with_mohu_zrm_yaml(b2_dict)
            .unwrap();
        eng_aux.user_store().record_draft_or_promote_with_regime_and_half_life_ticks(&canon_k, "请她打", Some(1.2), reg, 10_000);
        let mut s_aux = Session::new(mohu_cfg());
        assert_eq!(type_keys(&mut s_aux, &eng_aux, "qytada").candidates[0].text, "请他打");
        s_aux.handle_key(&eng_aux, KeyAction::Space);
        for _ in 0..3 {
            s_aux.handle_key(&eng_aux, KeyAction::Backspace);
        }
        let pre_aux = type_keys(&mut s_aux, &eng_aux, "qytanvda");
        assert_eq!(pre_aux.candidates[0].text, "晴她答");
        let idx_aux = pre_aux.candidates.iter().position(|c| c.text == "请她打").expect("B2 aux control: 请她打 visible");
        assert!(idx_aux >= 1);
        s_aux.handle_key(&eng_aux, KeyAction::SelectCandidate { index: idx_aux + 1 });
        assert!(
            eng_aux.user_store().lookup_personal_entities_with_half_life_ticks(&canon_k, 10_000).is_empty(),
            "B2 aux control: canonical `mohu_zrm:qytada` must remain symmetry-vetoed"
        );
        assert!(
            !eng_aux.user_store().lookup_personal_entities_with_half_life_ticks(&aux_k, 10_000).is_empty(),
            "B2 positive control: distinct aux destination `mohu_zrm:qytanvda` must still record PersonalEntity"
        );
    }

    // 3. M1: Barrier-controlled concurrent draft expiration AND concurrent forget regressions:
    //    when a planned `PromoteActiveOnly` + `dependent_rejections` batch races with tick expiration
    //    (age 1,499 -> 1,501) or concurrent `forget_habit_for_scheme`, ZERO orphaned rejections are written!
    {
        use std::sync::{Arc, Barrier};
        use std::thread;

        let m1_dict = "\
丹\tmz\t90000
奇\tmzk\t50000
霞\ttc\t90000
蛋\ttcc\t50000
物\tqn\t90000
语\tsw\t90000
";
        let m1_lm = "\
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
        // (a) Deterministic barrier-synchronized expiration race (`age 1,499` observed -> peer advances
        //     clock to `1,500` -> commit advances to `1,501` -> promotion returns None -> ZERO rejections!).
        for mode in ["expire", "forget"] {
            let eng = Arc::new(Engine::from_parts(m1_dict, "hello\t1000\n", m1_lm).unwrap());
            let reg = engine_regime_tag(&eng, true);
            eng.user_store().record_draft_or_promote_with_regime_and_half_life_ticks("mztcqnsw", "奇蛋物语", Some(1.5), reg, 10_000);
            if mode == "expire" {
                eng.user_store().advance_commit_ticks(DRAFT_TTL_TICKS - 1);
            }
            assert!(
                eng.user_store().has_active_draft_phrase_at_offset("mztcqnsw", "奇蛋物语", 1),
                "M1({mode}): Session A preview sees active draft at +1 offset"
            );
            let gate = LearningWriteGate::for_engine(&eng, InputScheme::Tiger, None, LearningPrivacyMode::ReadWrite, 10_000);
            let actions = gate.plan_draft_or_promote_with_rejections(
                "mztcqnsw",
                "奇蛋物语",
                &["丹霞物语"],
                &["丹霞物语"],
                Some(2.5),
                reg,
                DraftWriteMode::PromoteActiveOnly,
            );
            assert_eq!(actions.len(), 1, "M1({mode}): single conditional DraftOrPromote action");

            let b_start = Arc::new(Barrier::new(2));
            let b_done = Arc::new(Barrier::new(2));
            let eng_b = Arc::clone(&eng);
            let bs = Arc::clone(&b_start);
            let bd = Arc::clone(&b_done);
            let mode_s = mode.to_string();
            let peer = thread::spawn(move || {
                bs.wait();
                if mode_s == "expire" {
                    eng_b.user_store().advance_commit_tick();
                } else {
                    eng_b.user_store().forget_habit_for_scheme("mztcqnsw", Some(InputScheme::Tiger)).unwrap();
                }
                bd.wait();
            });
            b_start.wait();
            b_done.wait();
            peer.join().unwrap();

            let (_, undos) = eng.user_store().apply_learning_commit_batch_detailed(
                &LearningCommitBatch { advance_tick: true, actions },
                10_000,
            );
            assert!(undos.iter().all(|u| u.is_empty()), "M1({mode}): failed promotion must emit zero undo ops");
            assert!(
                eng.user_store().lookup_personal_entities_with_half_life_ticks("mztcqnsw", 10_000).is_empty(),
                "M1({mode}): draft must not promote after concurrent {mode}"
            );
            assert_eq!(
                eng.user_store().paired_rejection_penalty_only("mztcqnsw", "丹霞物语"),
                0.0,
                "M1({mode}): ZERO orphaned paired rejection may be written when promotion fails"
            );
        }
    }
}

/// Regression test for `PendingRetype` collateral-drift guard (Step 1b & Step 2b):
/// During a canonical aux-code retype (`pending_exact_raw == false`), adding aux keys on span A
/// turns off `two_code_pass` (disabling `ZhCompound2`) and can passively drift an unrelated,
/// untouched 2-key span B (`读取 -> 计取` on unchanged `snqr`). Without explicit user evidence
/// inside span B (changed raw keys or explicit non-Top1 candidate selection), Step 2b must NEVER
/// create a `PersonalEntity` or `NegativeFeedback` at span B and Step 1b must NEVER promote a
/// pre-existing 1-hit draft at span B, while the genuinely aux-modified span A is still learned.
#[test]
fn gate_pending_retype_collateral_drift_blocked() {
    let dict = "\
范\tlk\t90000
苔\tlkc\t60000
贝\tob\t90000
计\tsn\t95000
诚\tsnb\t80000
询\tsnc\t70000
辩\tsnd\t65000
读\tsnam\t60000
取\tqr\t90000
";
    // `读` has active 2-code `dict_rank >= 3` on `sn` and `W(读取) >= 1.05`, so `ZhCompound2`
    // indexes `snqr -> 读取` ONLY in pure 2-code pass (`lkobsnqr`). When the user backspaces
    // and adds aux key `'c'` ONLY on span 0 (`lkcobsnqr`), `two_code_pass` turns off, so span 2..4
    // (`snqr`, completely untouched!) passively drifts from `读取` to `计取`.
    // Use non-explicit-short `范`? Wait: give `范` a 3-code `lka` so `lk` has no rank-1 explicit
    // short code, letting span 0..2 (`lkob: 范贝 -> 苔贝`) serve as the positive control!
    let dict_pos_ctrl = dict.replace("范\tlk\t90000", "范\tlka\t90000");
    let lm = "\
U\t范\t-4.0\t-0.3
U\t苔\t-6.5\t-0.3
U\t贝\t-4.0\t-0.3
U\t计\t-3.5\t-0.3
U\t诚\t-6.5\t-0.3
U\t询\t-7.0\t-0.3
U\t辩\t-7.5\t-0.3
U\t读\t-7.8\t-0.3
U\t取\t-4.0\t-0.3
B\t范\t贝\t-1.5\t0.0
B\t苔\t贝\t-2.0\t0.0
B\t贝\t计\t-2.5\t0.0
B\t贝\t读\t-2.5\t0.0
B\t计\t取\t-1.8\t0.0
B\t读\t取\t-1.2\t0.0
W\t读取\t4.5
";

    let run_case = |pre_stage_draft: bool| {
        let eng = Engine::from_parts(&dict_pos_ctrl, "hello\t1000\n", lm).unwrap();
        let cfg = DecodeConfig {
            enable_user_learning: true,
            enable_fast_phrases: false,
            ..DecodeConfig::default()
        };
        if pre_stage_draft {
            let reg = engine_regime_tag(&eng, true);
            eng.user_store().record_draft_or_promote_with_regime_and_half_life_ticks(
                "snqr",
                "计取",
                Some(1.2),
                reg,
                10_000,
            );
        }
        let mut sess = Session::new(cfg);
        let s1 = type_keys(&mut sess, &eng, "lkobsnqr");
        assert_eq!(
            s1.candidates[0].text, "范贝读取",
            "precondition (draft={pre_stage_draft}): pure 2-code pass must decode `范贝读取` via ZhCompound2"
        );
        assert_eq!(sess.handle_key(&eng, KeyAction::Space).committed.as_deref(), Some("范贝读取"));
        for _ in 0..4 {
            sess.handle_key(&eng, KeyAction::Backspace);
        }

        // Retype adding aux key ONLY on span 0 (`lk -> lkc`); spans 1..4 (`obsnqr`) are untouched!
        let s2 = type_keys(&mut sess, &eng, "lkcobsnqr");
        assert_eq!(
            s2.candidates[0].text, "苔贝计取",
            "precondition (draft={pre_stage_draft}): aux pass must passively drift untouched `snqr` to `计取`"
        );
        assert_eq!(sess.handle_key(&eng, KeyAction::Space).committed.as_deref(), Some("苔贝计取"));

        // Negative control: untouched collateral-drift span `snqr` (`读取 -> 计取`) MUST NOT learn!
        assert!(
            eng.user_store().lookup_personal_entities_with_half_life_ticks("snqr", 10_000).is_empty(),
            "collateral-drift guard (draft={pre_stage_draft}): untouched `snqr -> 计取` must NOT become PersonalEntity"
        );
        assert_eq!(
            eng.user_store().paired_rejection_penalty_only("snqr", "读取"),
            0.0,
            "collateral-drift guard (draft={pre_stage_draft}): untouched `snqr: 读取` must NOT receive NegativeFeedback"
        );

        // Positive control: aux-modified span `lkob` (`范贝 -> 苔贝`) MUST still be learned!
        let lkob_ents = eng.user_store().lookup_personal_entities_with_half_life_ticks("lkob", 10_000);
        assert!(
            lkob_ents.iter().any(|e| e.0 == "苔贝"),
            "positive control (draft={pre_stage_draft}): aux-modified `lkob -> 苔贝` must still be learned, got {lkob_ents:?}"
        );
    };

    run_case(false);
    run_case(true);

    // Sub-case (b): Window expansion abutting an untouched collateral-drift span MUST trim
    // the drifted span instead of absorbing it into a 3-char phantom entity (e.g. `旧日之 -> 九日志`
    // when only `之 -> 志` had aux key `vi -> vig` and `旧 -> 九` was untouched `jq == jq`).
    {
        let dict_adj = "\
旧\tjqa\t60000
九\tjq\t95000
甲\tjqb\t80000
乙\tjqc\t70000
丙\tjqd\t65000
日\tri\t90000
之\tvia\t90000
志\tvig\t60000
目\tmu\t90000
";
        let lm_adj = "\
U\t旧\t-6.0\t-0.3
U\t九\t-3.5\t-0.3
U\t甲\t-7.0\t-0.3
U\t乙\t-7.2\t-0.3
U\t丙\t-7.4\t-0.3
U\t日\t-4.0\t-0.3
U\t之\t-4.0\t-0.3
U\t志\t-6.5\t-0.3
U\t目\t-4.0\t-0.3
B\t旧\t日\t-0.8\t0.0
B\t九\t日\t-2.5\t0.0
B\t日\t之\t-1.5\t0.0
B\t日\t志\t-1.2\t0.0
B\t之\t目\t-2.5\t0.0
B\t志\t目\t-2.5\t0.0
W\t旧日\t5.5
W\t九日\t1.2
W\t日志\t3.0
";
        let eng = Engine::from_parts(dict_adj, "hello\t1000\n", lm_adj).unwrap();
        let cfg = DecodeConfig {
            enable_user_learning: true,
            enable_fast_phrases: false,
            ..DecodeConfig::default()
        };
        let mut sess = Session::new(cfg);
        let s1 = type_keys(&mut sess, &eng, "jqrivimu");
        assert_eq!(s1.candidates[0].text, "旧日之目", "precondition: pure 2-code decodes 旧日之目 via ZhCompound2");
        assert_eq!(sess.handle_key(&eng, KeyAction::Space).committed.as_deref(), Some("旧日之目"));
        for _ in 0..4 {
            sess.handle_key(&eng, KeyAction::Backspace);
        }
        // Retype adding aux ONLY on span 2 (`vi -> vig`); span 0 (`jq`) is untouched and drifts `旧 -> 九`.
        let s2 = type_keys(&mut sess, &eng, "jqrivigmu");
        assert_eq!(s2.candidates[0].text, "九日志目", "precondition: aux pass drifts untouched jq to 九");
        assert_eq!(sess.handle_key(&eng, KeyAction::Space).committed.as_deref(), Some("九日志目"));

        // Must NEVER absorb collateral-drift span 0 (`九`) into a 3-char phantom entity `jqrivi -> 九日志`!
        assert!(
            eng.user_store().lookup_personal_entities_with_half_life_ticks("jqrivi", 10_000).is_empty(),
            "collateral-drift trim: must NOT absorb untouched `九` into `jqrivi -> 九日志`"
        );
        // Trimmed 2-char entity `rivi -> 日志` (only the anchored `日` + aux-modified `志`) IS learned cleanly!
        let rivi_ents = eng.user_store().lookup_personal_entities_with_half_life_ticks("rivi", 10_000);
        assert!(
            rivi_ents.iter().any(|e| e.0 == "日志"),
            "collateral-drift trim positive control: trimmed `rivi -> 日志` must still be learned, got {rivi_ents:?}"
        );
    }
}
