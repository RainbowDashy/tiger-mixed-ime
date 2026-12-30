#![forbid(unsafe_code)]

mod common;

use std::fs;
use std::sync::Arc;

use common::{
    build_test_tgrnn03, mohu_cfg, repo_data_dir, tiger_cfg, type_keys, AsyncHostDriver,
    MiniDualSchemeFixture, TempDirGuard, SYNTH_EN_TSV,
};
use tiger_core::neural::TinyTransformerLm;
use tiger_core::overrides_ui::{
    execute_override_op, plan_override_menu, CandidateOverrideTarget, OverrideMenuOp,
};
use tiger_core::{AsyncEngineHost, Engine, ModelSelection, Session};
use tiger_store::MOHU_ZRM_CODE_PREFIX;
use tiger_types::{
    AmendPhase, DecodeConfig, InputMode, InputScheme, KeyAction, PreeditFocusKind,
};

#[test]
fn test_amend_6x8_state_matrix_and_illegal_keys() {
    let engine = MiniDualSchemeFixture::amend_tiger_engine();
    let cfg = DecodeConfig { page_size: 4, enable_smart_amend: true, ..tiger_cfg() };

    let mut s = Session::new(cfg);
    for act in [KeyAction::Tab, KeyAction::Left, KeyAction::Right] {
        let snap = s.handle_key(&engine, act);
        assert_eq!(snap.mode, InputMode::Idle);
        assert!(snap.amend_ui.is_none());
    }

    // Normal -> Tab -> SlotEmpty + PreeditSegment.surface + AmendUiState.can_amend.
    let s0 = type_keys(&mut s, &engine, "kafazhho");
    assert_eq!(s0.candidates[0].text, "开发账号");
    assert_eq!(s0.preedit_segments.iter().map(|seg| seg.surface.as_str()).collect::<Vec<_>>(), vec!["开", "发", "账", "号"]);
    let slot = s.handle_key(&engine, KeyAction::Tab);
    let ui = slot.amend_ui.as_ref().expect("SlotEmpty amend_ui");
    assert_eq!((ui.phase, ui.digit_pins_only, ui.can_amend, slot.page_index), (AmendPhase::SlotEmpty, true, true, 0));
    assert!(slot.preedit_segments.iter().any(|seg| seg.focus_kind == PreeditFocusKind::SoftSuspect));

    // Illegal keys + out-of-range / usize::MAX selects stay safely in phase without committing.
    for ch in ['A', '0', '\'', '`', '/', '-', '='] {
        let r = s.handle_key(&engine, KeyAction::Char { ch });
        assert_eq!((r.amend_ui.as_ref().unwrap().phase, r.committed), (AmendPhase::SlotEmpty, None));
    }
    for idx in [9, usize::MAX] {
        assert_eq!(s.handle_key(&engine, KeyAction::SelectCandidate { index: idx }).amend_ui.as_ref().unwrap().phase, AmendPhase::SlotEmpty);
    }

    // Tab cycles to next suspect & upgrades to LockedFocus; Escape/Backspace return to Normal.
    let first_focus = ui.focus_span_index;
    let slot2 = s.handle_key(&engine, KeyAction::Tab);
    assert_eq!(slot2.amend_ui.as_ref().unwrap().phase, AmendPhase::LockedFocus);
    assert_ne!(slot2.amend_ui.as_ref().unwrap().focus_span_index, first_focus);
    let back = s.handle_key(&engine, KeyAction::Escape);
    assert!(back.amend_ui.as_ref().is_none_or(|u| u.phase == AmendPhase::Normal) && back.candidates[0].text == "开发账号");

    s.handle_key(&engine, KeyAction::Tab);
    assert!(s.handle_key(&engine, KeyAction::Backspace).amend_ui.as_ref().is_none_or(|u| u.phase == AmendPhase::Normal));

    // SlotEmpty -> Left -> LockedFocus -> Right exits past rightmost span.
    s.handle_key(&engine, KeyAction::Tab);
    let mut cur = s.handle_key(&engine, KeyAction::Left);
    assert_eq!(cur.amend_ui.as_ref().unwrap().phase, AmendPhase::LockedFocus);
    assert!(cur.preedit_segments.iter().any(|seg| seg.focus_kind == PreeditFocusKind::LockedSolid));
    for _ in 0..8 {
        if cur.amend_ui.as_ref().is_none_or(|u| u.phase == AmendPhase::Normal) { break; }
        cur = s.handle_key(&engine, KeyAction::Right);
    }
    assert!(cur.amend_ui.as_ref().is_none_or(|u| u.phase == AmendPhase::Normal));

    // SlotEmpty -> aux1 ('s') -> CapsuleAux1 -> Backspace -> SlotEmpty -> aux2 ('sw') -> Normal pinned.
    s.handle_key(&engine, KeyAction::Tab);
    let aux1 = s.handle_key(&engine, KeyAction::Char { ch: 's' });
    assert_eq!((aux1.amend_ui.as_ref().unwrap().phase, aux1.amend_ui.as_ref().unwrap().aux_keys.as_str()), (AmendPhase::CapsuleAux1, "s"));
    assert!(aux1.candidates.iter().any(|c| c.text == "开设账号"));
    assert!(aux1.preedit_segments.iter().any(|seg| seg.focus_kind == PreeditFocusKind::AmendPreview));
    for ch in ['Z', '0', '\'', '`', '/', '-', '='] {
        assert_eq!(s.handle_key(&engine, KeyAction::Char { ch }).amend_ui.as_ref().unwrap().phase, AmendPhase::CapsuleAux1);
    }
    assert_eq!(s.handle_key(&engine, KeyAction::Backspace).amend_ui.as_ref().unwrap().phase, AmendPhase::SlotEmpty);
    s.handle_key(&engine, KeyAction::Char { ch: 's' });
    let after_aux2 = s.handle_key(&engine, KeyAction::Char { ch: 'w' });
    assert_eq!((after_aux2.amend_ui.as_ref().unwrap().phase, after_aux2.amend_ui.as_ref().unwrap().pinned_count), (AmendPhase::Normal, 1));
    assert_eq!(after_aux2.candidates[0].text, "开设账号");
    assert_eq!(after_aux2.preedit_segments[1].focus_kind, PreeditFocusKind::Pinned);

    // Enter inside amend commits raw ASCII with 0 DB writes.
    let before = engine.user_store_summary();
    s.handle_key(&engine, KeyAction::Tab);
    let enter = s.handle_key(&engine, KeyAction::Enter);
    assert_eq!((enter.committed.as_deref(), enter.mode, enter.amend_ui.is_none()), (Some("kafazhho"), InputMode::Idle, true));
    assert_eq!((before.commit_tick, before.habit_count), (engine.user_store_summary().commit_tick, engine.user_store_summary().habit_count));
}

#[test]
fn test_amend_chaining_aux2_undo_physical_delete_4key_and_jx_guard() {
    let engine = MiniDualSchemeFixture::amend_tiger_engine();
    let cfg = DecodeConfig { enable_smart_amend: true, enable_user_learning: false, ..tiger_cfg() };
    let mut s = Session::new(cfg.clone());

    // 1. Multi-error chaining, Backspace/Escape aux2 undo, set_config clearing undo, and net-zero edit.
    type_keys(&mut s, &engine, "kafazhho");
    s.handle_key(&engine, KeyAction::Tab);
    s.handle_key(&engine, KeyAction::Char { ch: 's' });
    assert_eq!(s.handle_key(&engine, KeyAction::Char { ch: 'w' }).candidates[0].text, "开设账号");
    let rev = s.handle_key(&engine, KeyAction::Backspace);
    assert_eq!((rev.amend_ui.as_ref().unwrap().phase, rev.amend_ui.as_ref().unwrap().aux_keys.as_str()), (AmendPhase::CapsuleAux1, "s"));
    s.handle_key(&engine, KeyAction::Char { ch: 'w' });
    let esc_undo = s.handle_key(&engine, KeyAction::Escape);
    assert_eq!((esc_undo.mode, esc_undo.candidates[0].text.as_str()), (InputMode::DualTrack, "开发账号"));

    // Same-scheme set_config clears `last_closed_by_aux2` so Backspace does NOT resurrect capsule.
    s.handle_key(&engine, KeyAction::Tab);
    s.handle_key(&engine, KeyAction::Char { ch: 's' });
    s.handle_key(&engine, KeyAction::Char { ch: 'w' });
    s.set_config(&engine, DecodeConfig { page_size: 5, ..cfg.clone() });
    assert_eq!(s.handle_key(&engine, KeyAction::Backspace).amend_ui.as_ref().map(|u| u.phase).unwrap_or(AmendPhase::Normal), AmendPhase::Normal);

    // Chained dual patches + FocusAmendSpan O(1) reverting span 1 -> net-zero drops pin!
    s.reset(true, &engine);
    type_keys(&mut s, &engine, "kafazhho");
    for (a1, a2) in [('s', 'w'), ('r', 'v')] {
        s.handle_key(&engine, KeyAction::Tab);
        s.handle_key(&engine, KeyAction::Char { ch: a1 });
        s.handle_key(&engine, KeyAction::Char { ch: a2 });
    }
    let lk1 = s.handle_key(&engine, KeyAction::FocusAmendSpan { span_index: 1 });
    assert_eq!((lk1.amend_ui.as_ref().unwrap().phase, lk1.amend_ui.as_ref().unwrap().focus_span_index), (AmendPhase::LockedFocus, Some(1)));
    s.handle_key(&engine, KeyAction::Char { ch: 'b' });
    let back = s.handle_key(&engine, KeyAction::Char { ch: 'g' });
    assert_eq!((back.amend_ui.as_ref().unwrap().pinned_count, back.candidates[0].text.as_str()), (1, "开发长好"));
    assert_eq!(s.handle_key(&engine, KeyAction::Space).committed.as_deref(), Some("开发长好"));

    // 2. Cross-English atom delete preserves right-hand pin; 4-key & disabled guards; rare 0-weight escape hatch.
    s.reset(true, &engine);
    type_keys(&mut s, &engine, "'go'");
    let t_en = s.handle_key(&engine, KeyAction::Tab);
    assert_eq!((t_en.amend_ui.as_ref().unwrap().phase, t_en.amend_ui.as_ref().unwrap().can_amend), (AmendPhase::Normal, false));
    assert!(s.handle_key(&engine, KeyAction::Left).amend_ui.as_ref().unwrap().phase == AmendPhase::LockedFocus);
    assert!(s.handle_key(&engine, KeyAction::Char { ch: 'a' }).amend_ui.as_ref().unwrap().warning.is_some());

    s.reset(true, &engine);
    type_keys(&mut s, &engine, "tu'go'kafa");
    s.handle_key(&engine, KeyAction::Tab);
    s.handle_key(&engine, KeyAction::Char { ch: 's' });
    assert_eq!(s.handle_key(&engine, KeyAction::Char { ch: 'w' }).candidates[0].text, "我 go 开设");
    assert_eq!(s.handle_key(&engine, KeyAction::FocusAmendSpan { span_index: 0 }).amend_ui.as_ref().unwrap().focus_span_index, Some(0));
    let after_del = s.handle_key(&engine, KeyAction::Backspace);
    assert_eq!((after_del.amend_ui.as_ref().unwrap().phase, after_del.raw_display.as_str(), after_del.amend_ui.as_ref().unwrap().pinned_count), (AmendPhase::LockedFocus, "'go'kafa", 1));
    assert_eq!(s.handle_key(&engine, KeyAction::Escape).candidates[0].text, "go 开设");

    // 4-key guard + rare 0-weight char ('䶮' = kaxz) excluded from global scan, reachable in LockedFocus.
    s.reset(true, &engine);
    type_keys(&mut s, &engine, "tupgka");
    s.handle_key(&engine, KeyAction::FocusAmendSpan { span_index: 0 });
    assert!(s.handle_key(&engine, KeyAction::Char { ch: 'a' }).amend_ui.as_ref().unwrap().warning.is_some());
    s.reset(true, &engine);
    type_keys(&mut s, &engine, "kafa");
    s.handle_key(&engine, KeyAction::Tab);
    let gx = s.handle_key(&engine, KeyAction::Char { ch: 'x' });
    assert!(gx.candidates[0].text == "开发" && gx.amend_ui.as_ref().unwrap().warning.is_some());
    s.handle_key(&engine, KeyAction::FocusAmendSpan { span_index: 0 });
    s.handle_key(&engine, KeyAction::Char { ch: 'x' });
    assert_eq!(s.handle_key(&engine, KeyAction::Char { ch: 'z' }).candidates[0].text, "䶮发");

    // 3. `jx: 你 -> 您` allowed once via explicit `+y` (not empty-aux soft focus) with zero habit hijack.
    let mut sl = Session::new(DecodeConfig { enable_smart_amend: true, ..tiger_cfg() });
    type_keys(&mut sl, &engine, "jx");
    assert!(sl.handle_key(&engine, KeyAction::Tab).candidates.iter().all(|c| c.text != "您"));
    assert_eq!(sl.handle_key(&engine, KeyAction::Char { ch: 'y' }).candidates[0].text, "您");
    assert_eq!(sl.handle_key(&engine, KeyAction::Space).committed.as_deref(), Some("您"));
    sl.reset(true, &engine);
    assert_eq!((type_keys(&mut sl, &engine, "jx").candidates[0].text.as_str(), engine.user_store_summary().habit_count), ("你", 0));

    // 4. Disabled smart amend makes Tab a safe no-op.
    let mut s_off = Session::new(DecodeConfig { enable_smart_amend: false, ..cfg });
    type_keys(&mut s_off, &engine, "kafa");
    let off = s_off.handle_key(&engine, KeyAction::Tab);
    assert!(off.amend_ui.is_none() && off.candidates[0].text == "开发");
}

#[test]
fn test_amend_diff_ranges_learning_loop_oov_draft_and_symmetry_veto() {
    // 1. Ext-B Unicode scalar `diff_ranges`, Pangu spacing, Traditional output, and partial candidates.
    let engine = MiniDualSchemeFixture::amend_tiger_engine();
    let mut cfg = DecodeConfig { enable_smart_amend: true, enable_user_learning: false, pangu_spacing: true, ..tiger_cfg() };
    let mut s = Session::new(cfg.clone());
    let snap = type_keys(&mut s, &engine, "kafa");
    for c in snap.candidates.iter().skip(1) {
        if c.consumed_keys < snap.active_key_count {
            assert!(c.diff_ranges.is_empty());
        } else if c.text != snap.candidates[0].text {
            assert!(!c.diff_ranges.is_empty());
        }
    }
    s.reset(true, &engine);
    type_keys(&mut s, &engine, "ka'go'fa");
    s.handle_key(&engine, KeyAction::Tab);
    s.handle_key(&engine, KeyAction::Char { ch: 'z' });
    let ext = s.handle_key(&engine, KeyAction::Char { ch: 'b' });
    assert_eq!(ext.candidates[0].text, "𠮷 go 发");
    if let Some(alt) = ext.candidates.iter().find(|c| c.text == "𠮷 go 设") {
        assert_eq!((alt.diff_ranges[0].char_start, alt.diff_ranges[0].char_end), (5, 6));
    }
    cfg.traditional_output = true;
    let mut st = Session::new(cfg);
    let trad = type_keys(&mut st, &engine, "kafa");
    assert_eq!(trad.candidates[0].text, "開發");
    if let Some(alt) = trad.candidates.iter().find(|c| c.text == "開設") {
        assert_eq!((alt.diff_ranges[0].char_start, alt.diff_ranges[0].char_end), (1, 2));
    }

    // 2. Learning closed loop: multi-patch single tick, atomic rollback, 3-way dedup, and P1-8 no fabricated reject.
    let mut sl = Session::new(DecodeConfig { enable_smart_amend: true, ..tiger_cfg() });
    let sum0 = engine.user_store_summary();
    type_keys(&mut sl, &engine, "kafazhho");
    for (a1, a2) in [('s', 'w'), ('r', 'v')] {
        sl.handle_key(&engine, KeyAction::Tab);
        sl.handle_key(&engine, KeyAction::Char { ch: a1 });
        sl.handle_key(&engine, KeyAction::Char { ch: a2 });
    }
    assert_eq!(sl.handle_key(&engine, KeyAction::Space).committed.as_deref(), Some("开设长好"));
    assert_eq!(engine.user_store_summary().commit_tick, sum0.commit_tick + 1);
    for _ in 0..4 { sl.handle_key(&engine, KeyAction::Backspace); }
    let sum_u = engine.user_store_summary();
    assert_eq!((sum_u.habit_count, sum_u.bigram_count, sum_u.personal_entity_count), (sum0.habit_count, sum0.bigram_count, sum0.personal_entity_count));

    type_keys(&mut sl, &engine, "kafa");
    sl.handle_key(&engine, KeyAction::Tab);
    sl.handle_key(&engine, KeyAction::Char { ch: 's' });
    let norm = sl.handle_key(&engine, KeyAction::Char { ch: 'w' });
    if let Some(kan_idx) = norm.candidates.iter().position(|c| c.text == "看设") {
        sl.handle_key(&engine, KeyAction::SelectCandidate { index: kan_idx + 1 });
        assert!(engine.user_store().export_sync_snapshot().negative_feedback.iter().all(|nf| nf.rejected_surface != "看发"));
    }

    // 3. OOV draft stage -> undo -> 2-hit promote + symmetry veto (`他的 -> 她的`).
    let oov_eng = Engine::from_parts(
        concat!(
            "name: tigress\ncolumns:\n  - text\n  - weight\n  - code\n  - stem\n...\n",
            "林\t500000\tee\n林\t500000\teef\n二\t600000\tme\n砚\t40000\tmej\n砚\t40000\tmeje\n",
            "厂\t500000\txc\n秋\t300000\txcs\n秋\t300000\txcsa\n",
            "他\t900000\tta\n他\t900000\ttak\n她\t700000\tta\n她\t700000\ttan\n的\t950000\tde\n的\t950000\tded\n",
        ),
        SYNTH_EN_TSV,
        "U\t林\t-4.2\nU\t二\t-3.8\nU\t砚\t-8.5\nU\t厂\t-4.1\nU\t秋\t-4.8\nU\t他\t-3.2\nU\t她\t-3.5\nU\t的\t-2.5\n\
         B\t二厂\t-1.6\nW\t二厂\t1.5\nB\t砚秋\t-2.4\nB\t他的\t-1.0\nW\t他的\t2.2\nB\t她的\t-1.2\nW\t她的\t2.0\n",
    ).unwrap();
    let mut so = Session::new(DecodeConfig { enable_smart_amend: true, ..tiger_cfg() });
    assert_eq!(type_keys(&mut so, &oov_eng, "eemexc").candidates[0].text, "林二厂");
    so.handle_key(&oov_eng, KeyAction::Tab);
    so.handle_key(&oov_eng, KeyAction::Char { ch: 'j' });
    so.handle_key(&oov_eng, KeyAction::SelectCandidate { index: 1 });
    assert_eq!(so.handle_key(&oov_eng, KeyAction::Space).committed.as_deref(), Some("林砚秋"));
    assert!(oov_eng.user_store().has_any_draft_phrases() && oov_eng.user_store_summary().personal_entity_count == 0);
    for _ in 0..3 { so.handle_key(&oov_eng, KeyAction::Backspace); }
    assert!(!oov_eng.user_store().has_any_draft_phrases());

    for _ in 0..2 {
        so.reset(true, &oov_eng);
        type_keys(&mut so, &oov_eng, "eemexc");
        so.handle_key(&oov_eng, KeyAction::Tab);
        so.handle_key(&oov_eng, KeyAction::Char { ch: 'j' });
        so.handle_key(&oov_eng, KeyAction::SelectCandidate { index: 1 });
        so.handle_key(&oov_eng, KeyAction::Space);
    }
    so.reset(true, &oov_eng);
    assert_eq!(type_keys(&mut so, &oov_eng, "eemexc").candidates[0].text, "林砚秋");

    let sym0 = oov_eng.user_store_summary();
    so.reset(true, &oov_eng);
    type_keys(&mut so, &oov_eng, "tade");
    so.handle_key(&oov_eng, KeyAction::Tab);
    so.handle_key(&oov_eng, KeyAction::Char { ch: 'n' });
    assert_eq!(so.handle_key(&oov_eng, KeyAction::Space).committed.as_deref(), Some("她的"));
    assert_eq!(oov_eng.user_store_summary().habit_count, sym0.habit_count);
    assert!(!oov_eng.user_store().has_any_draft_phrases());
}

#[test]
fn test_amend_mohu_layer2_hold_async_fallback_and_unpolled_wysiwyg() {
    let mcfg = DecodeConfig { enable_smart_amend: true, enable_user_learning: false, ..mohu_cfg() };

    // 1. Synchronous Layer-2 CapsuleAux2Hold (both Stage-1 and post-Stage-2 cross-span low-LM flip).
    for with_nn in [false, true] {
        let eng = MiniDualSchemeFixture::mohu_aux2_hold_engine(with_nn);
        let mut s = Session::new(mcfg.clone());
        assert_eq!(type_keys(&mut s, &eng, "abcd").candidates[0].text, "甲乙");
        s.handle_key(&eng, KeyAction::Tab);
        let a1 = s.handle_key(&eng, KeyAction::Char { ch: 's' });
        assert_eq!((a1.amend_ui.as_ref().unwrap().phase, a1.candidates[0].text.as_str()), (AmendPhase::CapsuleAux1, "丙乙"));
        let hold = s.handle_key(&eng, KeyAction::Char { ch: 'w' });
        assert_eq!((hold.amend_ui.as_ref().unwrap().phase, hold.candidates[0].text.as_str(), hold.candidates[1].text.as_str()),
            (AmendPhase::CapsuleAux2Hold, "丙乙", "甲丁"));
        if !with_nn {
            assert_eq!(s.handle_key(&eng, KeyAction::Backspace).amend_ui.as_ref().unwrap().phase, AmendPhase::CapsuleAux1);
            s.handle_key(&eng, KeyAction::Char { ch: 'w' });
            assert_eq!(s.handle_key(&eng, KeyAction::Space).committed.as_deref(), Some("丙乙"));
            s.reset(true, &eng);
            type_keys(&mut s, &eng, "abcd");
            s.handle_key(&eng, KeyAction::Tab);
            s.handle_key(&eng, KeyAction::Char { ch: 's' });
            s.handle_key(&eng, KeyAction::Char { ch: 'w' });
            assert_eq!(s.handle_key(&eng, KeyAction::Right).candidates[0].text, "丙乙");
            s.reset(true, &eng);
            type_keys(&mut s, &eng, "abcd");
            s.handle_key(&eng, KeyAction::Tab);
            s.handle_key(&eng, KeyAction::Char { ch: 's' });
            s.handle_key(&eng, KeyAction::Char { ch: 'w' });
            let pick2 = s.handle_key(&eng, KeyAction::SelectCandidate { index: 2 });
            assert_eq!((pick2.amend_ui.as_ref().unwrap().phase, pick2.candidates[0].text.as_str()), (AmendPhase::Normal, "甲丁"));
        }
    }

    // 2. Async MohuZrm aux2: settles safely to aux1 (`丙乙`) in Normal without reopening modal,
    //    preserves carried-over `ef`, and keeps unpolled digit/continuation WYSIWYG.
    let host = Arc::new(AsyncEngineHost::new(Arc::new(MiniDualSchemeFixture::mohu_aux2_hold_engine(true))));
    let d1 = AsyncHostDriver::from_host(Arc::clone(&host), mcfg.clone());
    d1.type_fast("abcd");
    d1.key(KeyAction::Tab);
    let a1 = d1.key(KeyAction::Char { ch: 's' });
    let _ = d1.poll_until_refined(a1.revision, 500);
    let opt = d1.key(KeyAction::Char { ch: 'w' });
    assert_eq!(opt.amend_ui.as_ref().map(|u| u.phase), Some(AmendPhase::Normal));
    let ref_a2 = d1.poll_until_refined(opt.revision, 500).expect("async aux2 safe fallback");
    assert_eq!((ref_a2.amend_ui.as_ref().map(|u| u.phase), ref_a2.candidates[0].text.as_str()), (Some(AmendPhase::Normal), "丙乙"));

    // Carried-over `abcd<TAB>swef` preserves active_key_count == 6 and commits `丙乙己`.
    let d2 = AsyncHostDriver::from_host(Arc::clone(&host), mcfg.clone());
    d2.type_fast("abcd");
    d2.key(KeyAction::Tab);
    for ch in "swe".chars() { d2.key(KeyAction::Char { ch }); }
    let opt_ef = d2.key(KeyAction::Char { ch: 'f' });
    let ref_ef = d2.poll_until_refined(opt_ef.revision, 500).expect("carried-over refined");
    assert_eq!((ref_ef.raw_display.as_str(), ref_ef.active_key_count), ("abcdef", 6));
    assert_eq!(d2.key(KeyAction::Space).committed.as_deref(), Some("丙乙己"));

    // 3. Async CapsuleAux1 Stage-2 rerank + burst preemption + unpolled WYSIWYG digit pick.
    let mut nn_eng = MiniDualSchemeFixture::amend_tiger_engine();
    let nn_bytes = build_test_tgrnn03(&['开', '发', '设', '社', '账', '号'], &[('发', 8.0), ('社', 8.0)]);
    nn_eng.set_neural(TinyTransformerLm::from_bytes(nn_bytes).unwrap());
    let t_host = Arc::new(AsyncEngineHost::new(Arc::new(nn_eng)));
    let tcfg = DecodeConfig { enable_smart_amend: true, enable_user_learning: false, ..tiger_cfg() };

    let da = AsyncHostDriver::from_host(Arc::clone(&t_host), tcfg.clone());
    da.type_fast("kafazhho");
    da.key(KeyAction::Tab);
    let aux1_s = da.key(KeyAction::Char { ch: 's' });
    assert!(aux1_s.neural_pending);
    let ref_a1 = da.poll_until_refined(aux1_s.revision, 2000).expect("aux1 refined");
    assert_eq!(ref_a1.candidates[0].text, "开社账号");
    da.key(KeyAction::Escape);
    da.key(KeyAction::Tab);
    da.key(KeyAction::Char { ch: 's' });
    da.key(KeyAction::Char { ch: 'w' });
    assert_eq!(da.key(KeyAction::Space).committed.as_deref(), Some("开设账号"));

    // Unpolled WYSIWYG: Stage-2 finishes in background without poll_refined -> digit 1 pins displayed Stage-1 #1.
    let db = AsyncHostDriver::from_host(Arc::clone(&t_host), tcfg);
    db.type_fast("kafazhho");
    db.key(KeyAction::Tab);
    let s1_aux1 = db.key(KeyAction::Char { ch: 's' });
    assert_eq!(s1_aux1.candidates[0].text, "开设账号");
    std::thread::sleep(std::time::Duration::from_millis(50));
    assert_eq!(db.key(KeyAction::SelectCandidate { index: 1 }).candidates[0].text, "开设账号");

    // 4. Unpolled partial commit after background PendingAux2Resolve moved pin to later span leaves 0 pins on suffix.
    let mut p1_eng = Engine::from_parts(
        "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n开\t500000\tkaaa\n看\t420000\tkasw\n发\t500000\tfaaa\n社\t350000\tfasw\n",
        SYNTH_EN_TSV,
        "U\t开\t-3.5\nU\t看\t-4.0\nU\t发\t-3.5\nU\t社\t-5.0\nB\t开发\t-1.0\nW\t开发\t2.2\nB\t看发\t-1.4\nW\t看发\t1.5\nB\t开社\t-2.2\n",
    ).unwrap();
    let p1_nn = build_test_tgrnn03(&['开', '看', '发', '社'], &[('开', 12.0), ('看', 0.0), ('发', 12.0), ('社', 12.0)]);
    p1_eng.set_neural(TinyTransformerLm::from_bytes(p1_nn).unwrap());
    let dp = AsyncHostDriver::new(p1_eng, DecodeConfig { enable_smart_amend: true, enable_user_learning: false, ..tiger_cfg() });
    dp.type_fast("kafa");
    dp.key(KeyAction::Tab);
    dp.key(KeyAction::Char { ch: 's' });
    let opt_sw = dp.key(KeyAction::Char { ch: 'w' });
    let partial_idx = opt_sw.candidates.iter().position(|c| c.text == "看" && c.consumed_keys == 2).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(50));
    let after_p = dp.key(KeyAction::SelectCandidate { index: partial_idx + 1 });
    assert_eq!((after_p.committed.as_deref(), after_p.raw_display.as_str(), after_p.amend_ui.as_ref().map_or(0, |u| u.pinned_count), after_p.candidates[0].text.as_str()),
        (Some("看"), "fa", 0, "发"));
}

#[test]
fn test_amend_real_data_compiled_parity_polyphone_and_fast_phrase_guards() {
    let data_dir = repo_data_dir();
    let core_bin = data_dir.join("core.tigerdict");
    if !core_bin.is_file() || !data_dir.join("tigress.dict.yaml").is_file() {
        return;
    }
    let eng_compiled = Engine::from_compiled_bytes(&fs::read(&core_bin).unwrap(), "", "", "").unwrap();
    let tmp = TempDirGuard::new("amend_compiled");
    let eng_text = Engine::load_from_dir_with_options(
        &data_dir, Some(&tmp.0), ModelSelection::Disabled, &[], ModelSelection::Disabled, &[],
    ).unwrap();
    let cfg = DecodeConfig { enable_smart_amend: true, enable_user_learning: false, ..tiger_cfg() };
    let run = |eng: &Engine| {
        let mut s = Session::new(cfg.clone());
        type_keys(&mut s, eng, "kafa");
        s.handle_key(eng, KeyAction::Tab);
        let a1 = s.handle_key(eng, KeyAction::Char { ch: 's' }).candidates[0].text.clone();
        let comm = s.handle_key(eng, KeyAction::Space).committed.unwrap_or_default();
        (a1, comm)
    };
    assert_eq!(run(&eng_compiled), run(&eng_text));

    if !data_dir.join("mohu_zrm.dict.yaml").is_file() {
        return;
    }
    let eng_mem = Engine::load_from_dir_in_memory_store(&data_dir).unwrap();
    // MohuZrm rare polyphone guard (`车=juyc`) excluded from global scan, reachable in LockedFocus.
    let mut sm = Session::new(DecodeConfig { enable_smart_amend: true, enable_user_learning: false, ..mohu_cfg() });
    type_keys(&mut sm, &eng_text, "juvj");
    sm.handle_key(&eng_text, KeyAction::Tab);
    assert!(sm.handle_key(&eng_text, KeyAction::Char { ch: 'y' }).candidates.iter().all(|c| !c.text.starts_with('车') && !c.text.starts_with('車')));
    sm.handle_key(&eng_text, KeyAction::FocusAmendSpan { span_index: 0 });
    sm.handle_key(&eng_text, KeyAction::Char { ch: 'y' });
    assert!(sm.handle_key(&eng_text, KeyAction::Char { ch: 'c' }).candidates.iter().any(|c| c.text.starts_with('车')));

    // FastPhrase stripping during Amend & non-editable Tab preserving FastPhrase display (`b` & `cx`).
    let mfp_cfg = DecodeConfig { enable_fast_phrases: true, enable_smart_amend: true, enable_user_learning: false, ..mohu_cfg() };
    let mut s1 = Session::new(mfp_cfg.clone());
    type_keys(&mut s1, &eng_mem, "zj");
    s1.handle_key(&eng_mem, KeyAction::Tab);
    let a1_x = s1.handle_key(&eng_mem, KeyAction::Char { ch: 'x' });
    assert_ne!(a1_x.candidates[0].text, "自己");
    assert_eq!(s1.handle_key(&eng_mem, KeyAction::Space).committed.as_deref(), Some(a1_x.candidates[0].text.as_str()));

    for (scheme, keys, pick_idx) in [(InputScheme::Tiger, "b", 2usize), (InputScheme::MohuZrm, "cx", 1usize)] {
        let mut sf = Session::new(DecodeConfig { input_scheme: scheme, ..mfp_cfg.clone() });
        let base = type_keys(&mut sf, &eng_mem, keys);
        let exp = base.candidates[pick_idx - 1].text.clone();
        let after_tab = sf.handle_key(&eng_mem, KeyAction::Tab);
        assert_eq!(after_tab.amend_ui.as_ref().map(|u| u.phase), Some(AmendPhase::Normal));
        assert_eq!(
            after_tab.candidates.iter().map(|c| &c.text).collect::<Vec<_>>(),
            base.candidates.iter().map(|c| &c.text).collect::<Vec<_>>()
        );
        assert_eq!(sf.handle_key(&eng_mem, KeyAction::SelectCandidate { index: pick_idx }).committed.as_deref(), Some(exp.as_str()));
    }
}

/// Workstream 6 shared shell APIs:
/// - `overrides_ui::{plan_override_menu, execute_override_op}` (incl. MohuZrm global Hide NOT clobbering exact Pin habits!)
/// - `AsyncEngineHost::{all_candidates, select_candidate_matching}` (multi-page & Amend direct selection)
/// - `KeyAction::FocusAmendSpan`, `PreeditSegment.surface`, `AmendUiState.can_amend`.
#[test]
fn test_shared_shell_apis_overrides_ui_all_candidates_and_select_matching() {
    let eng = Arc::new(MiniDualSchemeFixture::dual_engine());
    let host = AsyncEngineHost::new(Arc::clone(&eng));

    // 1. Capture CandidateOverrideTarget from live MohuZrm snapshot; global Hide via `execute_override_op`
    //    MUST NOT clobber exact-code Pin habits!
    let k_qygfda = format!("{MOHU_ZRM_CODE_PREFIX}qygfda");
    eng.pin_candidate_at(InputScheme::MohuZrm, "qygfda", "请跟打", 1).unwrap();
    eng.user_store().record_personal_entity(&k_qygfda, "请跟打", Some(4.0));
    assert!(!eng.user_store().lookup_personal_entities_with_half_life_ticks(&k_qygfda, 10_000).is_empty());

    let mut ms = Session::new(mohu_cfg());
    let msnap = type_keys(&mut ms, &eng, "qygfda");
    let target = CandidateOverrideTarget::from_snapshot(&msnap, &msnap.candidates[0], msnap.candidates.len());
    let plan = plan_override_menu(&eng, InputScheme::MohuZrm, &target, 8);
    assert_eq!((plan.existing_pin_slot, plan.can_unpin, plan.can_hide_global, plan.can_pin), (Some(1), true, true, true));
    let outcome = host.execute_override_op(InputScheme::MohuZrm, &target, OverrideMenuOp::HideGlobal).unwrap();
    assert!(outcome.changed);
    assert!(eng.user_store().is_candidate_pinned(InputScheme::MohuZrm, "qygfda", "请跟打"));
    assert!(
        !eng.user_store().lookup_personal_entities_with_half_life_ticks(&k_qygfda, 10_000).is_empty(),
        "BUG FIX: MohuZrm global Hide via execute_override_op must NOT call extra forget_* and wipe exact-Pin entity!"
    );

    // Execute PinAt, Unpin, HideAtCode, ForgetHabit cleanly on Tiger target.
    let mut ts = Session::new(tiger_cfg());
    let tsnap = type_keys(&mut ts, &eng, "jpmn");
    let t_cand = tsnap.candidates.iter().find(|c| c.text == "代码").unwrap();
    let t_tiger = CandidateOverrideTarget::from_snapshot(&tsnap, t_cand, tsnap.candidates.len());
    assert!(execute_override_op(&eng, InputScheme::Tiger, &t_tiger, OverrideMenuOp::PinAt(2)).unwrap().changed);
    assert_eq!(plan_override_menu(&eng, InputScheme::Tiger, &t_tiger, 8).existing_pin_slot, Some(2));
    assert!(execute_override_op(&eng, InputScheme::Tiger, &t_tiger, OverrideMenuOp::Unpin).unwrap().changed);
    assert!(execute_override_op(&eng, InputScheme::Tiger, &t_tiger, OverrideMenuOp::HideAtCode).unwrap().changed);
    assert!(eng.user_store().is_candidate_hidden(InputScheme::Tiger, "jpmn", "代码"));
    assert!(eng.unhide_candidate(InputScheme::Tiger, Some("jpmn"), "代码").unwrap());
    assert!(!eng.user_store().is_candidate_hidden(InputScheme::Tiger, "jpmn", "代码"));

    // 2. `AsyncEngineHost::all_candidates` returns full unpaginated list across pages (page_size = 2),
    //    and `select_candidate_matching` commits an off-page candidate directly without paging hacks!
    let d = AsyncHostDriver::new(
        MiniDualSchemeFixture::amend_tiger_engine(),
        DecodeConfig { page_size: 2, enable_smart_amend: true, enable_user_learning: false, ..tiger_cfg() },
    );
    let snap = d.type_fast("kafa");
    assert_eq!(snap.candidates.len(), 2);
    let all = d.host.all_candidates(d.sid);
    assert!(all.len() > 2, "all_candidates must return full list beyond page 0, got {}", all.len());
    let off_page_text = all[2].text.clone();
    let comm = d.host.select_candidate_matching(d.sid, &off_page_text, Some(2)).unwrap();
    assert_eq!(comm.committed.as_deref(), Some(off_page_text.as_str()));

    // 3. `select_candidate_matching` inside Amend mode pins the selected candidate directly.
    d.type_fast("kafazhho");
    let lk = d.key(KeyAction::FocusAmendSpan { span_index: 1 });
    assert_eq!(lk.amend_ui.as_ref().unwrap().phase, AmendPhase::LockedFocus);
    let all_am = d.host.all_candidates(d.sid);
    assert!(all_am.iter().any(|c| c.text == "设"));
    let pinned_am = d.host.select_candidate_matching(d.sid, "设", None).unwrap();
    assert_eq!((pinned_am.amend_ui.as_ref().unwrap().phase, pinned_am.candidates[0].text.as_str()), (AmendPhase::Normal, "开设账号"));
}
