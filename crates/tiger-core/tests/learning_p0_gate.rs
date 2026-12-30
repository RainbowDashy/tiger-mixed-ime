#![forbid(unsafe_code)]

mod common;

use common::{
    make_amend, mohu_cfg, repo_data_dir, span_rec, tiger_cfg, type_keys, MiniDualSchemeFixture,
    TempDirGuard,
};
use tiger_core::{
    encode_regime_tag, engine_regime_tag, Engine, LearningWriteGate, Session, REGIME_FIVEGRAM,
    REGIME_NEURAL, REGIME_TWO_CODE,
};
use tiger_store::{DRAFT_TTL_TICKS, MOHU_ZRM_CODE_PREFIX};
use tiger_types::{DecodeConfig, InputScheme, KeyAction, LearningPrivacyMode, UpsertPhraseRequest};

fn find_score(snap: &tiger_types::SessionSnapshot, text: &str) -> f64 {
    snap.candidates.iter().find(|c| c.text == text).unwrap_or_else(|| panic!("missing candidate {text}")).score
}

/// B1 + M6: Pure-negative multi-char rejection fires on `Zh`, `ZhPhrase`, and `ZhCompound2` tails
/// without positive double-count, keeps known words (`码表`/`费尽`) isolated in long sentences,
/// and never leaks bare 2-code rejections into explicit longer codes (`qyycgfda`).
#[test]
fn gate_b1_m6_multichar_rejection_known_word_isolation_and_exact_key() {
    let k_qygf = format!("{MOHU_ZRM_CODE_PREFIX}qygf");
    let k_qygfda = format!("{MOHU_ZRM_CODE_PREFIX}qygfda");
    let k_mabc = format!("{MOHU_ZRM_CODE_PREFIX}mabc");

    // 1. Rejection-alone across `Zh` (`今天请跟`) and `ZhPhrase` (`今天请跟打`) tails.
    for (keys, target, pref, rej_key, rej_surf, pref_surf) in [
        ("jbtmqygf", "今天请跟", Some("今天晴跟"), k_qygf.as_str(), "请跟", "晴跟"),
        ("jbtmqygfda", "今天请跟打", None, k_qygfda.as_str(), "请跟打", "晴跟打"),
    ] {
        let eng = MiniDualSchemeFixture::mohu_engine();
        let b_snap = type_keys(&mut Session::new(mohu_cfg()), &eng, keys);
        let b_rej = find_score(&b_snap, target);
        let b_pref = pref.and_then(|p| b_snap.candidates.iter().find(|c| c.text == p).map(|c| c.score));
        eng.user_store().record_paired_correction_with_half_life_ticks(rej_key, rej_surf, pref_surf, 10_000);
        let a_snap = type_keys(&mut Session::new(mohu_cfg()), &eng, keys);
        assert!(find_score(&a_snap, target) < b_rej - 0.5, "rejection must penalize {target}");
        if let (Some(pb), Some(p_name)) = (b_pref, pref) {
            if let Some(pa) = a_snap.candidates.iter().find(|c| c.text == p_name).map(|c| c.score) {
                assert!((pa - pb).abs() < 1e-9, "pure-negative must add 0.0 boost to {p_name}");
            }
        }
    }

    // 2. `ZhCompound2` tail rejection (`天甲戊己` where `戊` has active 2-code rank 4 & `W 戊己 2.4`).
    let eng_c2 = Engine::from_parts(
        "天\tdd\t90000\n甲\taa\t90000\n乙\tbb\t90000\n丙\tbb\t80000\n丁\tbb\t70000\n戊\tbb\t60000\n己\tcc\t90000\n",
        "hello\t1000\n",
        "U\t天\t-3.2\t-0.3\nU\t甲\t-3.5\t-0.3\nU\t乙\t-3.5\t-0.3\nU\t丙\t-4.0\t-0.3\nU\t丁\t-4.2\t-0.3\n\
         U\t戊\t-4.5\t-0.3\nU\t己\t-3.5\t-0.3\nB\t天\t甲\t-1.6\t0.0\nB\t甲\t戊\t-1.6\t0.0\nB\t戊\t己\t-1.2\t0.0\nW\t戊己\t2.4\n",
    ).unwrap();
    let c2_b = find_score(&type_keys(&mut Session::new(DecodeConfig::default()), &eng_c2, "ddaabbcc"), "天甲戊己");
    eng_c2.user_store().record_paired_correction_with_half_life_ticks("aabbcc", "甲戊己", "甲乙己", 10_000);
    assert!(find_score(&type_keys(&mut Session::new(DecodeConfig::default()), &eng_c2, "ddaabbcc"), "天甲戊己") < c2_b - 0.5);

    // 3. Known-word rejection-alone isolation (`mabc -> 码表` penalized standalone, 0.0 inside `编辑码表`)
    //    + M6 exact-key isolation (`qygfda` bare rejection does not leak to 4-code `qyycgfda`).
    let eng_kw = MiniDualSchemeFixture::mohu_engine();
    let mb_b = find_score(&type_keys(&mut Session::new(mohu_cfg()), &eng_kw, "mabc"), "码表");
    let emb_b = find_score(&type_keys(&mut Session::new(mohu_cfg()), &eng_kw, "bmjimabc"), "编辑码表");
    let long_b = find_score(&type_keys(&mut Session::new(mohu_cfg()), &eng_kw, "qyycgfda"), "请跟打");
    eng_kw.user_store().record_paired_correction_with_half_life_ticks(&k_mabc, "码表", "马标", 10_000);
    eng_kw.user_store().record_paired_correction_with_half_life_ticks(&k_qygfda, "请跟打", "晴跟打", 10_000);
    assert!(find_score(&type_keys(&mut Session::new(mohu_cfg()), &eng_kw, "mabc"), "码表") < mb_b - 0.5);
    assert!((find_score(&type_keys(&mut Session::new(mohu_cfg()), &eng_kw, "bmjimabc"), "编辑码表") - emb_b).abs() < 1e-9);
    assert!((find_score(&type_keys(&mut Session::new(mohu_cfg()), &eng_kw, "qyycgfda"), "请跟打") - long_b).abs() < 1e-9);

    // 4. End-to-end retype `请跟打 -> 晴跟打` + repeated `马标`/`费劲` selections never hijack long sentences.
    let eng = MiniDualSchemeFixture::mohu_engine();
    let mut s = Session::new(mohu_cfg());
    assert_eq!(type_keys(&mut s, &eng, "qygfda").candidates[0].text, "请跟打");
    s.handle_key(&eng, KeyAction::Space);
    for _ in 0..3 { s.handle_key(&eng, KeyAction::Backspace); }
    assert_eq!(type_keys(&mut s, &eng, "qyogfda").candidates[0].text, "晴跟打");
    s.handle_key(&eng, KeyAction::Space);
    assert!(eng.user_store().paired_rejection_penalty_only_with_half_life_ticks(&k_qygfda, "请跟打", 10_000) < -0.5);
    assert_eq!(eng.user_store().paired_rejection_penalty_only_with_half_life_ticks(&k_qygfda, "晴跟打", 10_000), 0.0);
    assert_eq!(type_keys(&mut Session::new(mohu_cfg()), &eng, "qygfda").candidates[0].text, "晴跟打");

    for _ in 0..3 {
        for (keys, pick) in [("mabc", "马标"), ("fwjj", "费劲")] {
            let mut sm = Session::new(mohu_cfg());
            let snap = type_keys(&mut sm, &eng, keys);
            let idx = snap.candidates.iter().position(|c| c.text == pick).unwrap();
            sm.handle_key(&eng, KeyAction::SelectCandidate { index: idx + 1 });
        }
    }
    assert_eq!(type_keys(&mut Session::new(mohu_cfg()), &eng, "mabc").candidates[0].text, "马标");
    assert_eq!(type_keys(&mut Session::new(mohu_cfg()), &eng, "fwjj").candidates[0].text, "费劲");
    assert_eq!(type_keys(&mut Session::new(mohu_cfg()), &eng, "bmjimabc").candidates[0].text, "编辑码表");
    assert_eq!(type_keys(&mut Session::new(mohu_cfg()), &eng, "fwjjqmxbwjku").candidates[0].text, "费尽千辛万苦");
}

/// B2 + B10 + B11 + B12 + B13 + M8: No triple-stacking into internal `ctx_habits`/`user_bigrams` across
/// retype, same-code selection, and partial-tail override; stale Amend drop on Backspace; 3-way dedup;
/// single confirmation under retype+pick; and CustomPhrase paired correction + rollback.
#[test]
fn gate_b2_b10_b13_no_triple_stacking_amend_lifecycle_and_custom_phrase() {
    // 1. Retype (`请跟打 -> 晴跟打`), same-code selection (`码表 -> 马标`), and B12 partial-tail (`费尽 -> 费劲`).
    {
        let eng = MiniDualSchemeFixture::mohu_engine();
        let mut s = Session::new(mohu_cfg());
        type_keys(&mut s, &eng, "qygfda");
        s.handle_key(&eng, KeyAction::Space);
        for _ in 0..3 { s.handle_key(&eng, KeyAction::Backspace); }
        type_keys(&mut s, &eng, "qyogfda");
        s.handle_key(&eng, KeyAction::Space);
        assert_eq!(eng.user_store_summary().personal_entity_count, 1);
        assert_eq!(eng.user_store().query_span_delta_with_half_life_ticks(Some('晴'), &format!("{MOHU_ZRM_CODE_PREFIX}gf"), "跟", 10_000), 0.0);
        assert_eq!(eng.user_store().query_bigram_bonus_for_scheme_with_half_life_ticks(InputScheme::MohuZrm, '晴', '跟', 10_000), 0.0);
    }
    {
        let eng = MiniDualSchemeFixture::mohu_engine();
        let mut s = Session::new(mohu_cfg());
        let snap = type_keys(&mut s, &eng, "mabc");
        let idx = snap.candidates.iter().position(|c| c.text == "马标").unwrap();
        s.handle_key(&eng, KeyAction::SelectCandidate { index: idx + 1 });
        assert_eq!(eng.user_store_summary().personal_entity_count, 1);
        assert_eq!(eng.user_store().query_span_delta_with_half_life_ticks(Some('马'), &format!("{MOHU_ZRM_CODE_PREFIX}bc"), "标", 10_000), 0.0);
        assert_eq!(eng.user_store().query_bigram_bonus_for_scheme_with_half_life_ticks(InputScheme::MohuZrm, '马', '标', 10_000), 0.0);
    }
    {
        let eng = MiniDualSchemeFixture::mohu_engine();
        let mut s = Session::new(mohu_cfg());
        type_keys(&mut s, &eng, "fwjj");
        s.handle_key(&eng, KeyAction::Space);
        s.handle_key(&eng, KeyAction::Backspace);
        let snap = type_keys(&mut s, &eng, "jj");
        let idx = snap.candidates.iter().position(|c| c.text == "劲").unwrap();
        s.handle_key(&eng, KeyAction::SelectCandidate { index: idx + 1 });
        assert_eq!(eng.user_store_summary().personal_entity_count, 1);
        assert_eq!(eng.user_store().query_span_delta_with_half_life_ticks(Some('费'), &format!("{MOHU_ZRM_CODE_PREFIX}jj"), "劲", 10_000), 0.0);
        assert_eq!(eng.user_store().query_bigram_bonus_for_scheme_with_half_life_ticks(InputScheme::MohuZrm, '费', '劲', 10_000), 0.0);
    }

    // 2. B10: Deleting preedit to empty clears queued AmendCorrection.
    let eng10 = MiniDualSchemeFixture::mohu_engine();
    let mut s10 = Session::new(mohu_cfg());
    type_keys(&mut s10, &eng10, "qyogfda");
    s10.push_amend_correction(make_amend(InputScheme::MohuZrm, "qygfda", "请跟打", "晴跟打", 0..3, Some(3.5), engine_regime_tag(&eng10, false)));
    for _ in 0..7 { s10.handle_key(&eng10, KeyAction::Backspace); }
    assert!(s10.pending_amends().is_empty());
    type_keys(&mut s10, &eng10, "bmjida");
    s10.handle_key(&eng10, KeyAction::Space);
    assert_eq!(eng10.user_store_summary().personal_entity_count, 0);

    // 3. B11: Single-char amend during retype aligns 3-way rejection to expanded `qygfda`, NOT `qy`.
    let eng11 = MiniDualSchemeFixture::mohu_engine();
    let mut s11 = Session::new(mohu_cfg());
    type_keys(&mut s11, &eng11, "qygfda");
    s11.handle_key(&eng11, KeyAction::Space);
    for _ in 0..3 { s11.handle_key(&eng11, KeyAction::Backspace); }
    type_keys(&mut s11, &eng11, "qyogfda");
    s11.push_amend_correction(make_amend(InputScheme::MohuZrm, "qy", "青", "晴", 0..1, Some(3.0), engine_regime_tag(&eng11, false)));
    s11.handle_key(&eng11, KeyAction::Space);
    let (k_exp, k_bad) = (format!("{MOHU_ZRM_CODE_PREFIX}qygfda"), format!("{MOHU_ZRM_CODE_PREFIX}qy"));
    assert!(eng11.user_store().paired_rejection_penalty_only_with_half_life_ticks(&k_exp, "请跟打", 10_000) < 0.0);
    assert!(eng11.user_store().paired_rejection_penalty_only_with_half_life_ticks(&k_exp, "青跟打", 10_000) < 0.0);
    assert_eq!(eng11.user_store().paired_rejection_penalty_only_with_half_life_ticks(&k_bad, "请跟打", 10_000), 0.0);

    // 4. B13: Retype (A=`马标`) + non-#1 pick (B=`码表` -> C=`马表`) increments C confirmations once & rejects both.
    let eng13 = MiniDualSchemeFixture::mohu_engine();
    let mut s13 = Session::new(mohu_cfg());
    let sn1 = type_keys(&mut s13, &eng13, "mabc");
    let a_idx = sn1.candidates.iter().position(|c| c.text == "马标").unwrap();
    s13.handle_key(&eng13, KeyAction::SelectCandidate { index: a_idx + 1 });
    for _ in 0..2 { s13.handle_key(&eng13, KeyAction::Backspace); }
    let sn2 = type_keys(&mut s13, &eng13, "mabc");
    let c_idx = sn2.candidates.iter().position(|c| c.text == "马表").unwrap();
    s13.handle_key(&eng13, KeyAction::SelectCandidate { index: c_idx + 1 });
    let k_mb = format!("{MOHU_ZRM_CODE_PREFIX}mabc");
    let ents = eng13.user_store().lookup_personal_and_draft_entities_with_half_life_ticks(&k_mb, 10_000);
    assert_eq!(ents.iter().find(|e| e.surface == "马表").unwrap().confirmations, 1);
    assert!(eng13.user_store().paired_rejection_penalty_only_with_half_life_ticks(&k_mb, "码表", 10_000) < 0.0);
    assert!(eng13.user_store().paired_rejection_penalty_only_with_half_life_ticks(&k_mb, "马标", 10_000) < 0.0);

    // 5. M8: Single-span CustomPhrase selection records bidirectional paired correction + Backspace undo.
    let eng8 = MiniDualSchemeFixture::mohu_engine();
    for (so, content) in [(1, "工具箱"), (2, "代码库")] {
        eng8.upsert_custom_phrase(UpsertPhraseRequest {
            id: None, code: format!("{MOHU_ZRM_CODE_PREFIX}wf"), content: content.into(),
            comment: String::new(), sort_order: so, enabled: true, input_scheme: None,
        }).unwrap();
    }
    let mut s8 = Session::new(mohu_cfg());
    let sn_wf = type_keys(&mut s8, &eng8, "wf");
    let idx = sn_wf.candidates.iter().position(|c| c.text == "代码库").unwrap();
    s8.handle_key(&eng8, KeyAction::SelectCandidate { index: idx + 1 });
    let k_wf = format!("{MOHU_ZRM_CODE_PREFIX}wf");
    assert!(eng8.user_store().paired_correction_delta_with_half_life_ticks(&k_wf, "代码库", 10_000) > 0.0);
    assert!(eng8.user_store().paired_correction_delta_with_half_life_ticks(&k_wf, "工具箱", 10_000) < 0.0);
    for _ in 0..3 { s8.handle_key(&eng8, KeyAction::Backspace); }
    assert_eq!(eng8.user_store().paired_correction_delta_with_half_life_ticks(&k_wf, "代码库", 10_000), 0.0);
}

/// B3 + B7 + B9 + M3 + M4: Persistent SQLite draft reopen & zero `.tigersync` leak, 1-hit draft Top-5
/// non-hijack / no-passive-promote, Traditional canonical simplified reject, tie-clamping monotonicity,
/// and logical tick advance invalidating cached drafts.
#[test]
fn gate_b3_b7_b9_persistent_draft_non_hijack_trad_key_and_tick_cache() {
    // 1. SQLite reopen persistence + zero sync leak + close-margin B9 non-hijack + Trad canonical reject.
    let tmp = TempDirGuard::new("b3_b9_draft");
    let dict = "丹\tmz\t90000\n奇\tmzk\t50000\n霞\ttc\t90000\n蛋\ttcc\t50000\n物\tqn\t90000\n语\tsw\t90000\n";
    let lm = "U\t丹\t-6.2\t-0.3\nU\t奇\t-6.6\t-0.3\nU\t霞\t-6.2\t-0.3\nU\t蛋\t-6.6\t-0.3\n\
              U\t物\t-4.0\t-0.3\nU\t语\t-4.0\t-0.3\nB\t丹\t霞\t-1.5\t0.0\nB\t霞\t物\t-2.0\t0.0\n\
              B\t物\t语\t-1.5\t0.0\nW\t丹霞\t1.0\nW\t物语\t1.0\n";
    let mut eng = Engine::from_parts(dict, "hello\t1000\n", lm).unwrap();
    eng.reopen_user_store(Some(&tmp.0)).unwrap();

    let mut s1 = Session::new(tiger_cfg());
    assert_eq!(type_keys(&mut s1, &eng, "mzktccqnsw").candidates[0].text, "奇蛋物语");
    s1.handle_key(&eng, KeyAction::Space);
    assert!(eng.user_store().has_active_draft_phrase("mztcqnsw", "奇蛋物语"));
    assert!(eng.export_sync_snapshot().personal_entities.is_empty(), "draft must not leak into .tigersync");

    eng.reopen_user_store(Some(&tmp.0)).unwrap();
    assert!(eng.user_store().has_active_draft_phrase("mztcqnsw", "奇蛋物语"));

    // Close-margin bare `mztcqnsw`: 1-hit draft surfaces in Top-5 strictly below `#1 丹霞物语`.
    let pre2 = type_keys(&mut Session::new(tiger_cfg()), &eng, "mztcqnsw");
    assert_eq!(pre2.candidates[0].text, "丹霞物语");
    let d_idx = pre2.candidates.iter().take(5).position(|c| c.text == "奇蛋物语").unwrap();
    assert!(d_idx >= 1 && pre2.candidates[d_idx].score < pre2.candidates[0].score);

    // Passive Top-1 Space on staged draft surface never promotes it.
    let mut sp = Session::new(tiger_cfg());
    eng.user_store().record_draft_or_promote_with_half_life_ticks("mztcqnsw", "丹霞物语", Some(1.5), 10_000);
    type_keys(&mut sp, &eng, "mztcqnsw");
    sp.handle_key(&eng, KeyAction::Space);
    assert!(eng.user_store().has_active_draft_phrase("mztcqnsw", "丹霞物语"));
    assert_eq!(eng.user_store_summary().personal_entity_count, 0);

    // Selecting draft under `traditional_output = true` promotes it & stores SIMPLIFIED rejected `丹霞物语`.
    let mut st = Session::new(DecodeConfig { traditional_output: true, ..tiger_cfg() });
    let pret = type_keys(&mut st, &eng, "mztcqnsw");
    let td_idx = pret.candidates.iter().take(5).position(|c| c.text == "奇蛋物語").unwrap();
    assert_eq!(st.handle_key(&eng, KeyAction::SelectCandidate { index: td_idx + 1 }).committed.as_deref(), Some("奇蛋物語"));
    assert!(eng.user_store().paired_rejection_penalty_only_with_half_life_ticks("mztcqnsw", "丹霞物语", 10_000) < 0.0);
    assert_eq!(eng.user_store().paired_rejection_penalty_only_with_half_life_ticks("mztcqnsw", "丹霞物語", 10_000), 0.0);

    // 2. B7: Tick advance past `DRAFT_TTL_TICKS` invalidates Session A exact & prefix caches.
    let eng_b7 = MiniDualSchemeFixture::mohu_engine();
    let k_qy = format!("{MOHU_ZRM_CODE_PREFIX}qygfda");
    eng_b7.user_store().record_draft_or_promote_with_half_life_ticks(&k_qy, "晴跟打", Some(2.5), 10_000);
    let mut sa = Session::new(mohu_cfg());
    assert!(type_keys(&mut sa, &eng_b7, "qygfda").candidates.iter().take(5).any(|c| c.text == "晴跟打"));
    for _ in 0..=DRAFT_TTL_TICKS {
        eng_b7.user_store().advance_commit_tick();
    }
    let after_page = sa.handle_key(&eng_b7, KeyAction::PagePrev);
    assert!(after_page.candidates.iter().all(|c| c.text != "晴跟打") || after_page.candidates[0].text == "请跟打");
    sa.reset(true, &eng_b7);
    let inc = type_keys(&mut sa, &eng_b7, "qygfda");
    let cold = Session::new(mohu_cfg()).handle_sequence_fast(&eng_b7, "qygfda");
    assert!((inc.candidates[0].score - cold.candidates[0].score).abs() < 1e-9);

    // 3. Tie-clamping Top-5 budget & strict monotonicity with 6 equal leaders + 2 drafts.
    let tie_eng = Engine::from_parts(
        "甲\taa\t90000\n乙\taa\t90000\n丙\taa\t90000\n丁\tbb\t90000\n戊\tbb\t90000\n己\taak\t40000\n庚\tbbk\t40000\n辛\taaj\t40000\n壬\tbbj\t40000\n",
        "hello\t1000\n",
        "U\t甲\t-4.0\t-0.3\nU\t乙\t-4.0\t-0.3\nU\t丙\t-4.0\t-0.3\nU\t丁\t-4.0\t-0.3\nU\t戊\t-4.0\t-0.3\n\
         U\t己\t-5.0\t-0.3\nU\t庚\t-5.0\t-0.3\nU\t辛\t-5.0\t-0.3\nU\t壬\t-5.0\t-0.3\n",
    ).unwrap();
    let tie_cfg = DecodeConfig { rank_penalty_beta: 0.0, ..tiger_cfg() };
    let reg = encode_regime_tag(true, false, false, 0);
    assert_ne!(encode_regime_tag(true, true, true, 4) & (REGIME_TWO_CODE | REGIME_FIVEGRAM | REGIME_NEURAL), 0);
    tie_eng.user_store().record_draft_or_promote_with_regime_and_half_life_ticks("aabb", "己庚", Some(1.2), reg, 10_000);
    tie_eng.user_store().record_draft_or_promote_with_regime_and_half_life_ticks("aabb", "辛壬", Some(1.2), reg, 10_000);
    let snap_t = type_keys(&mut Session::new(tie_cfg), &tie_eng, "aabb");
    for d in ["己庚", "辛壬"] {
        let p = snap_t.candidates.iter().position(|c| c.text == d).unwrap();
        assert!((1..5).contains(&p) && snap_t.candidates[p].score < snap_t.candidates[0].score && snap_t.candidates[p].is_regime_fallback);
    }
    for win in snap_t.candidates.windows(2) {
        assert!(win[0].score >= win[1].score);
    }
}

/// B4 + B8 + R-M6: Dual-OOV long sentence preserves both confirmed OOV entities; cumulative known-word
/// habit/bigram preference is capped <= 3.0 independently of negative penalties while preserving exact
/// static channel via dual subtraction; known-word `standalone_topup` survives habit dedup without leaking.
#[test]
fn gate_b4_b8_three_ledger_cap_dual_oov_and_standalone_topup() {
    // 1. Dual-OOV sentence `我给晴跟打推荐了奇蛋物语`.
    let eng = MiniDualSchemeFixture::mohu_engine();
    for (keys, code, rej, pref, len) in [
        ("qyogfda", "qygfda", "请跟打", "晴跟打", 3),
        ("qidkdjcjwuyu", "qidjwuyu", "丹霞物语", "奇蛋物语", 4),
    ] {
        let mut s = Session::new(mohu_cfg());
        assert_eq!(type_keys(&mut s, &eng, keys).candidates[0].text, pref);
        s.push_amend_correction(make_amend(InputScheme::MohuZrm, code, rej, pref, 0..len, Some(4.6), engine_regime_tag(&eng, true)));
        s.handle_key(&eng, KeyAction::Space);
    }
    assert_eq!(type_keys(&mut Session::new(mohu_cfg()), &eng, "wogeqygfdatvjmleqidjwuyu").candidates[0].text, "我给晴跟打推荐了奇蛋物语");

    // 2. Per-step <= 1.0 & terminal <= 3.0 cap independent of negative penalty + dual subtraction parity.
    let eng_cap = MiniDualSchemeFixture::mohu_engine();
    let recs = [
        span_rec(Some('我'), &format!("{MOHU_ZRM_CODE_PREFIX}jb"), "今", Some("今"), Some(2.5)),
        span_rec(Some('今'), &format!("{MOHU_ZRM_CODE_PREFIX}tm"), "天", Some("天"), Some(2.5)),
        span_rec(Some('天'), &format!("{MOHU_ZRM_CODE_PREFIX}qy"), "请", Some("晴"), Some(2.5)),
        span_rec(Some('请'), &format!("{MOHU_ZRM_CODE_PREFIX}gf"), "跟", Some("跟"), Some(2.5)),
    ];
    for _ in 0..8 {
        let _ = eng_cap.user_store().record_commit_with_half_life_ticks(&recs, "今天请跟", 10_000);
    }
    eng_cap.user_store().record_paired_correction_with_half_life_ticks(&format!("{MOHU_ZRM_CODE_PREFIX}qygf"), "请跟", "晴跟", 10_000);
    let mut s_cap = Session::new(mohu_cfg());
    s_cap.seed_history_exact("我");
    let snap_cap = type_keys(&mut s_cap, &eng_cap, "jbtmqygf");
    let (_pure_lm1, user_score) = eng_cap.session_step_telemetry(&s_cap).candidate_orthogonal_scores[0];
    assert!(user_score <= 3.0 + 1e-6 && user_score < 2.5, "cap must apply independently of neg penalty, got {user_score}");

    let mut s_nl = Session::new(DecodeConfig { enable_user_learning: false, ..mohu_cfg() });
    s_nl.seed_history_exact("我");
    let snap_nl = type_keys(&mut s_nl, &eng_cap, "jbtmqygf");
    let (nl_lm, nl_u) = eng_cap.session_step_telemetry(&s_nl).candidate_orthogonal_scores[0];
    assert_eq!(nl_u, 0.0);
    let idx_c = snap_cap.candidates.iter().position(|c| c.text == snap_nl.candidates[0].text).unwrap();
    let (lm_c, u_c) = eng_cap.session_step_telemetry(&s_cap).candidate_orthogonal_scores[idx_c];
    assert!(((snap_cap.candidates[idx_c].score - u_c - lm_c) - (snap_nl.candidates[0].score - nl_lm)).abs() < 1e-9);

    // 3. B4: Known-word `standalone_topup` survives habit dedup on `aabb` and does NOT leak to `aabbcc`.
    let eng_st = Engine::from_parts(
        "甲\taa\t90000\n丙\taa\t90000\n乙\tbb\t90000\n丁\tbb\t90000\n戊\tcc\t90000\n",
        "hello\t1000\n",
        "U\t甲\t-4.5\t-0.3\nU\t丙\t-3.5\t-0.3\nU\t乙\t-4.5\t-0.3\nU\t丁\t-3.5\t-0.3\nU\t戊\t-3.5\t-0.3\n\
         B\t甲\t乙\t-2.5\t0.0\nB\t丙\t丁\t-1.0\t0.0\nB\t丁\t戊\t-1.0\t0.0\nB\t乙\t戊\t-2.5\t0.0\n\
         W\t甲乙\t1.5\nW\t丙丁\t2.4\nW\t丁戊\t2.4\n",
    ).unwrap();
    for _ in 0..2 {
        eng_st.user_store().record_personal_entity_with_half_life_ticks("aabb", "甲乙", Some(6.5), 10_000);
    }
    for _ in 0..4 {
        eng_st.user_store().record_commit_with_half_life_ticks(&[span_rec(Some('甲'), "bb", "乙", Some("丁"), Some(2.0))], "甲乙", 10_000);
    }
    let mut s_st = Session::new(tiger_cfg());
    let snap4 = type_keys(&mut s_st, &eng_st, "aabb");
    assert_eq!(snap4.candidates[0].text, "甲乙");
    assert!(eng_st.session_step_telemetry(&s_st).candidate_orthogonal_scores[0].1 >= 6.0);
    let snap6 = type_keys(&mut s_st, &eng_st, "cc");
    assert_eq!(snap6.candidates[0].text, "丙丁戊", "standalone_topup must not leak from prefix snapshot");
}

/// P0-0: Symmetry groups (table-driven across all 4 groups + draft/retype/override veto),
/// Tiger `jx+您` block + positive control, M7 explicit-2code rank-1 block + positive control,
/// `LearningPrivacyMode::ReadOnly`/`Disabled`, English span boundary (`费|Rust|劲`), and readonly `Hello World`.
#[test]
fn gate_p0_0_amend_guards_symmetry_short_code_privacy_and_context() {
    // 1. Escape discards pending amends; single-char Amend expands, advances tick once, & rolls back on Backspace.
    let eng = MiniDualSchemeFixture::mohu_engine();
    let tick0 = eng.user_store().commit_tick();
    let mut s = Session::new(mohu_cfg());
    type_keys(&mut s, &eng, "qyogfda");
    s.push_amend_correction(make_amend(InputScheme::MohuZrm, "qy", "请", "晴", 0..1, Some(3.0), engine_regime_tag(&eng, false)));
    s.handle_key(&eng, KeyAction::Escape);
    assert!(s.pending_amends().is_empty() && eng.user_store().commit_tick() == tick0);

    type_keys(&mut s, &eng, "qyogfda");
    s.push_amend_correction(make_amend(InputScheme::MohuZrm, "qy", "请", "晴", 0..1, Some(3.0), engine_regime_tag(&eng, false)));
    assert_eq!(s.handle_key(&eng, KeyAction::Space).committed.as_deref(), Some("晴跟打"));
    assert_eq!(eng.user_store().commit_tick(), tick0 + 1);
    assert_eq!(type_keys(&mut Session::new(mohu_cfg()), &eng, "qygfda").candidates[0].text, "晴跟打");
    for _ in 0..3 { s.handle_key(&eng, KeyAction::Backspace); }
    assert_eq!(type_keys(&mut Session::new(mohu_cfg()), &eng, "qygfda").candidates[0].text, "请跟打");

    // 2. Table-driven symmetry veto across all 4 groups (`他/她/它`, `的/地/得`, `那/哪`, `你/您`)
    //    plus draft/retype/override symmetry veto on `请他打 -> 请她打`.
    let eng_sym = MiniDualSchemeFixture::mohu_engine();
    for (keys, bare, rej, pref) in [
        ("qytanvda", "qytada", "请他打", "请她打"),
        ("qyditdda", "qydida", "请的打", "请地打"),
        ("qynakdda", "qynada", "请那打", "请哪打"),
        ("qynixxda", "qynida", "请你打", "请您打"),
    ] {
        let mut ss = Session::new(mohu_cfg());
        type_keys(&mut ss, &eng_sym, keys);
        ss.push_amend_correction(make_amend(InputScheme::MohuZrm, bare, rej, pref, 0..3, Some(3.0), engine_regime_tag(&eng_sym, true)));
        ss.handle_key(&eng_sym, KeyAction::Space);
    }
    assert_eq!(eng_sym.user_store_summary().personal_entity_count, 0);
    assert!(!eng_sym.user_store().has_multichar_rejects());

    // Pre-seeded active 1-hit draft `请她打` must NOT promote on selection OR aux-retype against `请他打`!
    let k_qytada = format!("{MOHU_ZRM_CODE_PREFIX}qytada");
    eng_sym.user_store().record_draft_or_promote_with_half_life_ticks(&k_qytada, "请她打", Some(1.5), 10_000);
    let mut sr = Session::new(mohu_cfg());
    type_keys(&mut sr, &eng_sym, "qytada");
    sr.handle_key(&eng_sym, KeyAction::Space);
    for _ in 0..3 { sr.handle_key(&eng_sym, KeyAction::Backspace); }
    assert_eq!(type_keys(&mut sr, &eng_sym, "qytanvda").candidates[0].text, "请她打");
    sr.handle_key(&eng_sym, KeyAction::Space);
    assert_eq!(eng_sym.user_store_summary().personal_entity_count, 0);
    assert!(eng_sym.user_store().has_active_draft_phrase(&k_qytada, "请她打"));

    // 3. Tiger `jx+您` block (+ positive control `基好->计好`) & M7 explicit-2code rank-1 `mz:丹->奇` (+ positive `qp:甲->乙`).
    let t_dict = "你\tjx\t90000\n基\tjx\t80000\n计\tjxk\t50000\n您\tjxy\t60000\n丹\tmz\t90000\n奇\tmzk\t50000\n\
                  甲\tqpa\t60000\n乙\tqpb\t50000\n好\tvg\t90000\n";
    let t_lm = "U\t你\t-3.0\nU\t基\t-4.5\nU\t计\t-4.8\nU\t您\t-4.5\nU\t丹\t-4.0\nU\t奇\t-5.5\nU\t甲\t-4.2\nU\t乙\t-4.8\nU\t好\t-3.2\n";
    for (keys, bare, rej, pref, range, exp_entities) in [
        ("jxyvg", "jxvg", "基好", "您好", 0..2, 0usize),
        ("jxkvg", "jxvg", "基好", "计好", 0..2, 1),
        ("mzkvg", "mz", "丹", "奇", 0..1, 0),
        ("mzkvg", "mzvg", "丹好", "奇好", 0..2, 0),
        ("qpbvg", "qp", "甲", "乙", 0..1, 1),
    ] {
        let et = Engine::from_parts(t_dict, "hello\t1000\n", t_lm).unwrap();
        let mut st = Session::new(tiger_cfg());
        type_keys(&mut st, &et, keys);
        st.push_amend_correction(make_amend(InputScheme::Tiger, bare, rej, pref, range, Some(3.0), engine_regime_tag(&et, true)));
        st.handle_key(&et, KeyAction::Space);
        assert_eq!(et.user_store_summary().personal_entity_count, exp_entities, "guard mismatch on {keys}/{bare}: {rej}->{pref}");
    }

    // 4. Privacy modes (`ReadOnly` & `Disabled` block; `ReadWrite` writes) + R-M5 EN boundary + R-M7 readonly `Hello World`.
    let valid_spans = type_keys(&mut Session::new(mohu_cfg()), &eng, "qyogfda").candidates[0].spans.clone();
    let valid_amend = make_amend(InputScheme::MohuZrm, "qygfda", "请跟打", "晴跟打", 0..3, Some(3.5), 0);
    for (mode, exp_some) in [(LearningPrivacyMode::ReadOnly, false), (LearningPrivacyMode::Disabled, false), (LearningPrivacyMode::ReadWrite, true)] {
        let gate = LearningWriteGate::for_engine(&eng, InputScheme::MohuZrm, None, mode, 10_000);
        assert_eq!(gate.plan_amend_correction_with_blocked_neighbors(&valid_amend, &valid_spans, &[]).is_some(), exp_some);
    }

    let eng_en = Engine::from_parts_for_scheme(
        "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n费\t800000\tfwfb\n劲\t250000\tjjll\n尽\t800000\tjjcd\n",
        "rust\tRust\t-5.0\t1\n",
        "U\t费\t-4.0\nU\t劲\t-5.0\nU\t尽\t-4.0\n",
        InputScheme::MohuZrm,
    ).unwrap();
    let mut s_en = Session::new(mohu_cfg());
    let sn_en = type_keys(&mut s_en, &eng_en, "fwRustjjll");
    let jin_idx = sn_en.candidates[0].spans.iter().position(|sp| sp.surface == "劲").unwrap();
    let mut am = make_amend(InputScheme::MohuZrm, "jj", "尽", "劲", jin_idx..jin_idx + 1, Some(3.0), 0);
    am.left_cjk = Some('费'); // stale supplied left_cjk across EN must be recomputed to None!
    s_en.push_amend_correction(am);
    s_en.handle_key(&eng_en, KeyAction::Space);
    assert_eq!(eng_en.user_store().query_bigram_bonus_for_scheme_with_half_life_ticks(InputScheme::MohuZrm, '费', '劲', 10_000), 0.0);

    let (rev0, tick0) = (eng.user_store().scoring_revision(), eng.user_store().commit_tick());
    let mut ro = Session::new_readonly(mohu_cfg());
    let ro_s = ro.handle_sequence_fast(&eng, "Hello World");
    let agg = format!("{}{}", ro_s.committed_history, ro_s.candidates.first().map_or("", |c| c.text.as_str()));
    assert_eq!(agg.replace(' ', ""), "HelloWorld");
    assert_eq!((eng.user_store().scoring_revision(), eng.user_store().commit_tick()), (rev0, tick0));
}

/// P0-4 + R5-B1 + Collateral-Drift: Partial-tail backspace retype captures multi-char correction;
/// function-char singleton overrides colliding with known words (`公布->公不`, `报道->报到`, `不是->不市`)
/// write zero habits while content override (`看次->看词`) still learns; untouched collateral-drift spans
/// during canonical aux retype never create phantom entities or get absorbed into expanded windows.
#[test]
fn gate_p0_4_partial_tail_retype_function_char_guard_and_collateral_drift() {
    // 1. Partial-tail backspace retype preserving `今天` in committed_history.
    let eng = MiniDualSchemeFixture::mohu_engine();
    let mut s = Session::new(mohu_cfg());
    assert_eq!(type_keys(&mut s, &eng, "jbtmqygfda").candidates[0].text, "今天请跟打");
    s.handle_key(&eng, KeyAction::Space);
    for _ in 0..3 { s.handle_key(&eng, KeyAction::Backspace); }
    assert_eq!(type_keys(&mut s, &eng, "qyogfda").candidates[0].text, "晴跟打");
    s.handle_key(&eng, KeyAction::Space);
    assert_eq!(type_keys(&mut Session::new(mohu_cfg()), &eng, "qygfda").candidates[0].text, "晴跟打");

    // 2. R5-B1: Function-char singleton overrides colliding with known words write zero habits; content override learns.
    let fn_eng = Engine::from_parts(
        "公\tgc\t85000\n布\tbu\t80000\n不\tbu\t90000\n报\tbc\t85000\n道\tdc\t80000\n到\tdc\t90000\n\
         是\tui\t90000\n市\tui\t80000\n看\tkj\t85000\n次\tci\t85000\n词\tci\t80000\n通\ttc\t85000\n知\tvi\t85000\n",
        "hello\t1000\n",
        "U\t公\t-4.0\nU\t布\t-4.2\nU\t不\t-3.5\nU\t报\t-4.0\nU\t道\t-4.2\nU\t到\t-3.6\nU\t是\t-3.5\nU\t市\t-4.5\n\
         U\t看\t-4.0\nU\t次\t-4.0\nU\t词\t-4.5\nU\t通\t-4.0\nU\t知\t-4.0\n\
         B\t公布\t-1.0\nB\t公不\t-4.5\nB\t报道\t-1.0\nB\t报到\t-3.5\nB\t不是\t-1.0\nB\t不市\t-4.5\nB\t看次\t-2.0\nB\t看词\t-3.2\n\
         W\t公布\t2.5\nW\t报道\t2.5\nW\t不是\t2.5\nW\t通知\t2.2\n",
    ).unwrap();
    for (keys, pick, expect_learned) in [("gcbu", "公不", false), ("bcdc", "报到", false), ("buui", "不市", false), ("kjci", "看词", true)] {
        let mut sf = Session::new(tiger_cfg());
        let sn = type_keys(&mut sf, &fn_eng, keys);
        let idx = sn.candidates.iter().position(|c| c.text == pick).unwrap();
        let before_h = fn_eng.user_store_summary().habit_count;
        sf.handle_key(&fn_eng, KeyAction::SelectCandidate { index: idx + 1 });
        if expect_learned {
            assert!(fn_eng.user_store_summary().habit_count > before_h || fn_eng.user_store_summary().personal_entity_count > 0);
        } else {
            assert_eq!(fn_eng.user_store_summary().habit_count, before_h, "function-char override {pick} must not write habit");
        }
    }
    assert_eq!(type_keys(&mut Session::new(tiger_cfg()), &fn_eng, "gcbubcvitc").candidates[0].text.starts_with("公布"), true);

    // 3. Collateral-drift guard: aux on span 0 (`lk -> lkc`) turns off `two_code_pass`, passively drifting
    //    untouched span `snqr` (`读取 -> 计取`) -> `snqr` MUST NOT learn while `lkob` (`范贝 -> 苔贝`) DOES!
    let cd_eng = Engine::from_parts(
        "范\tlka\t90000\n苔\tlkc\t70000\n贝\tob\t90000\n计\tsn\t95000\n诚\tsn\t90000\n询\tsn\t85000\n辩\tsn\t80000\n读\tsn\t50000\n取\tqr\t90000\n",
        "hello\t1000\n",
        "U\t范\t-4.0\t-0.3\nU\t苔\t-6.5\t-0.3\nU\t贝\t-4.0\t-0.3\nU\t计\t-3.5\t-0.3\nU\t诚\t-6.5\t-0.3\nU\t询\t-7.0\t-0.3\nU\t辩\t-7.5\t-0.3\nU\t读\t-7.8\t-0.3\nU\t取\t-4.0\t-0.3\n\
         B\t范\t贝\t-1.5\t0.0\nB\t苔\t贝\t-2.0\t0.0\nB\t贝\t计\t-2.5\t0.0\nB\t贝\t读\t-2.5\t0.0\nB\t读\t取\t-1.2\t0.0\nB\t计\t取\t-1.8\t0.0\nW\t读取\t4.5\n",
    ).unwrap();
    let mut sc = Session::new(tiger_cfg());
    assert_eq!(type_keys(&mut sc, &cd_eng, "lkobsnqr").candidates[0].text, "范贝读取");
    sc.handle_key(&cd_eng, KeyAction::Space);
    for _ in 0..4 { sc.handle_key(&cd_eng, KeyAction::Backspace); }
    assert_eq!(type_keys(&mut sc, &cd_eng, "lkcobsnqr").candidates[0].text, "苔贝计取");
    sc.handle_key(&cd_eng, KeyAction::Space);
    assert!(cd_eng.user_store().lookup_personal_entities_with_half_life_ticks("snqr", 10_000).is_empty());
    assert!(cd_eng.user_store().lookup_personal_entities_with_half_life_ticks("lkob", 10_000).iter().any(|(s, _, _)| s == "苔贝"));

    // Window expansion abutting collateral-drift span trims drifted span (`旧日之目 -> 九日志目` learns `rivi -> 日志`, not `jqrivi`).
    let trim_eng = Engine::from_parts(
        "旧\tjqa\t60000\n九\tjq\t95000\n甲\tjqb\t80000\n乙\tjqc\t70000\n丙\tjqd\t65000\n日\tri\t90000\n之\tvia\t90000\n志\tvig\t60000\n目\tmu\t90000\n",
        "hello\t1000\n",
        "U\t旧\t-6.0\t-0.3\nU\t九\t-3.5\t-0.3\nU\t甲\t-7.0\t-0.3\nU\t乙\t-7.2\t-0.3\nU\t丙\t-7.4\t-0.3\nU\t日\t-4.0\t-0.3\nU\t之\t-4.0\t-0.3\nU\t志\t-6.5\t-0.3\nU\t目\t-4.0\t-0.3\n\
         B\t旧\t日\t-0.8\t0.0\nB\t九\t日\t-2.5\t0.0\nB\t日\t之\t-1.5\t0.0\nB\t日\t志\t-1.2\t0.0\nB\t之\t目\t-2.5\t0.0\nB\t志\t目\t-2.5\t0.0\nW\t旧日\t5.5\nW\t九日\t1.2\nW\t日志\t3.0\n",
    ).unwrap();
    let mut st = Session::new(tiger_cfg());
    assert_eq!(type_keys(&mut st, &trim_eng, "jqrivimu").candidates[0].text, "旧日之目");
    st.handle_key(&trim_eng, KeyAction::Space);
    for _ in 0..4 { st.handle_key(&trim_eng, KeyAction::Backspace); }
    assert_eq!(type_keys(&mut st, &trim_eng, "jqrivigmu").candidates[0].text, "九日志目");
    st.handle_key(&trim_eng, KeyAction::Space);
    assert!(trim_eng.user_store().lookup_personal_entities_with_half_life_ticks("jqrivi", 10_000).is_empty());
    assert!(trim_eng.user_store().lookup_personal_entities_with_half_life_ticks("rivi", 10_000).iter().any(|(s, _, _)| s == "日志"));
}

/// Hard Invariants #5 & #7: `PrefixReuse` bit-exact parity (`< 1e-9`) under loaded learning state,
/// strict Tiger vs MohuZrm zero cross-talk, `.tigersync` scheme isolation, and per-scheme clear isolation.
#[test]
fn gate_prefix_reuse_parity_and_dual_scheme_zero_crosstalk() {
    let data_dir = repo_data_dir();
    if !data_dir.join("mohu_zrm.dict.yaml").is_file() || !data_dir.join("tigress.dict.yaml").is_file() {
        return;
    }
    let tmp = TempDirGuard::new("parity_isolation");
    let eng_clean = Engine::load_from_dir_with_user_dir(&data_dir, Some(&tmp.0)).unwrap();
    let tmp_l = TempDirGuard::new("parity_learned");
    let eng = Engine::load_from_dir_with_user_dir(&data_dir, Some(&tmp_l.0)).unwrap();

    // Seed MohuZrm learning via real Session gestures (`fzto -> 费`, then non-#1 `jn`) + Tiger entity.
    let mut sm = Session::new(mohu_cfg());
    assert_eq!(type_keys(&mut sm, &eng, "fzto").candidates[0].text, "费");
    sm.handle_key(&eng, KeyAction::Space);
    let sn = type_keys(&mut sm, &eng, "jn");
    let alt = sn.candidates.iter().enumerate().skip(1).find(|(_, c)| c.text.chars().count() == 1).map(|(i, _)| i).unwrap();
    let second_ch = sn.candidates[alt].text.chars().next().unwrap();
    sm.handle_key(&eng, KeyAction::SelectCandidate { index: alt + 1 });
    assert!(eng.user_store().query_bigram_bonus_for_scheme_with_half_life_ticks(InputScheme::MohuZrm, '费', second_ch, 10_000) > 0.0);
    assert_eq!(eng.user_store().query_bigram_bonus_for_scheme_with_half_life_ticks(InputScheme::Tiger, '费', second_ch, 10_000), 0.0);
    eng.user_store().record_personal_entity(&format!("{MOHU_ZRM_CODE_PREFIX}qygfda"), "晴跟打", Some(4.5));
    eng.user_store().record_draft_or_promote_with_half_life_ticks(&format!("{MOHU_ZRM_CODE_PREFIX}qidjwuyu"), "奇蛋物语", Some(3.0), 10_000);
    eng.user_store().record_personal_entity("tczvqnsw", "奇蛋物语", Some(4.0));

    // 1. PrefixReuse bit-exact parity across both schemes.
    for (cfg, seq) in [(mohu_cfg(), "wogzqygfdatvjmleqidjwuyu"), (mohu_cfg(), "fzjn"), (tiger_cfg(), "tczvqnsw")] {
        let mut s_inc = Session::new(cfg.clone());
        let inc = type_keys(&mut s_inc, &eng, seq);
        let cold = Session::new(cfg).handle_sequence_fast(&eng, seq);
        assert_eq!(inc.candidates[0].text, cold.candidates[0].text);
        assert!((inc.candidates[0].score - cold.candidates[0].score).abs() < 1e-9);
    }

    // 2. Dual-scheme zero cross-talk: MohuZrm learning must not alter Tiger scores (`< 1e-9`)!
    let t_clean = type_keys(&mut Session::new(tiger_cfg()), &eng_clean, "jpmn");
    let t_learned = type_keys(&mut Session::new(tiger_cfg()), &eng, "jpmn");
    assert_eq!(t_clean.candidates[0].text, t_learned.candidates[0].text);
    assert!((t_clean.candidates[0].score - t_learned.candidates[0].score).abs() < 1e-9);

    // 3. `.tigersync` roundtrip & clear_scheme_habits isolation.
    let snap = eng.export_sync_snapshot();
    let tmp_imp = TempDirGuard::new("parity_imp");
    let eng_imp = Engine::load_from_dir_with_user_dir(&data_dir, Some(&tmp_imp.0)).unwrap();
    eng_imp.import_sync_snapshot(&snap).unwrap();
    eng_imp.clear_user_habits_for_scheme(InputScheme::MohuZrm, false).unwrap();
    assert!(eng_imp.user_store().lookup_personal_entities_with_half_life_ticks(&format!("{MOHU_ZRM_CODE_PREFIX}qygfda"), 10_000).is_empty());
    assert!(!eng_imp.user_store().lookup_personal_entities_with_half_life_ticks("tczvqnsw", 10_000).is_empty());
}
