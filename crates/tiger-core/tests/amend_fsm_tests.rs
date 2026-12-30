#![forbid(unsafe_code)]

mod common;

use std::fs;
use std::sync::Arc;

use common::{
    mohu_cfg, repo_data_dir, tiger_cfg, type_keys, AsyncHostDriver, MiniDualSchemeFixture,
    TempDirGuard, SYNTH_EN_TSV,
};
use tiger_core::overrides_ui::{
    execute_override_op, plan_override_menu, CandidateOverrideTarget, OverrideMenuOp,
};
use tiger_core::{AsyncEngineHost, Engine, ModelSelection, Session};
use tiger_store::MOHU_ZRM_CODE_PREFIX;
use tiger_types::{
    AmendPhase, DecodeConfig, InputMode, InputScheme, KeyAction, PreeditFocusKind,
};

#[test]
fn test_slot_focus_2state_matrix_navigation_and_illegal_keys() {
    let engine = MiniDualSchemeFixture::amend_tiger_engine();
    let cfg = DecodeConfig { page_size: 4, enable_smart_amend: true, ..tiger_cfg() };

    let mut s = Session::new(cfg);
    for act in [
        KeyAction::Tab,
        KeyAction::ShiftTab,
        KeyAction::Left,
        KeyAction::Right,
        KeyAction::ShiftLeft,
        KeyAction::ShiftRight,
    ] {
        let snap = s.handle_key(&engine, act);
        assert_eq!(snap.mode, InputMode::Idle);
        assert!(snap.amend_ui.is_none());
    }

    // Normal -> Tab -> SlotFocus on suspect span 1 ('发' vs '设'), NOT span 0.
    let s0 = type_keys(&mut s, &engine, "kafazhho");
    assert_eq!(s0.candidates[0].text, "开发账号");
    assert_eq!(
        s0.preedit_segments.iter().map(|seg| seg.surface.as_str()).collect::<Vec<_>>(),
        vec!["开", "发", "账", "号"]
    );
    let slot = s.handle_key(&engine, KeyAction::Tab);
    let ui = slot.amend_ui.as_ref().expect("SlotFocus amend_ui");
    assert_eq!(
        (ui.phase, ui.focus_span_index, ui.digit_pins_only, ui.can_amend, ui.editing_raw, slot.page_index),
        (AmendPhase::SlotFocus, Some(1), true, true, false, 0)
    );
    assert_eq!((ui.focus_surface.as_str(), ui.focus_raw_code.as_str()), ("发", "fa"));
    assert_eq!(slot.preedit_segments[1].focus_kind, PreeditFocusKind::SlotFocus);

    // Illegal keys + out-of-range / usize::MAX selects stay safely in SlotFocus without committing.
    for ch in ['A', '0', '\'', '`', '/', '-', '='] {
        let r = s.handle_key(&engine, KeyAction::Char { ch });
        assert_eq!((r.amend_ui.as_ref().unwrap().phase, r.committed), (AmendPhase::SlotFocus, None));
    }
    for idx in [9, usize::MAX] {
        assert_eq!(
            s.handle_key(&engine, KeyAction::SelectCandidate { index: idx }).amend_ui.as_ref().unwrap().phase,
            AmendPhase::SlotFocus
        );
    }

    // Word chunks on `开发|账号` are [0, 2]: Tab from span 1 steps to next chunk 2 ('账'),
    // ShiftTab steps back to chunk 0 ('开'), ShiftRight from 0 steps to 2, ShiftRight from 2 exits Normal.
    let t1 = s.handle_key(&engine, KeyAction::Tab);
    assert_eq!(t1.amend_ui.as_ref().unwrap().focus_span_index, Some(2));
    let st1 = s.handle_key(&engine, KeyAction::ShiftTab);
    assert_eq!(st1.amend_ui.as_ref().unwrap().focus_span_index, Some(0));
    let sr1 = s.handle_key(&engine, KeyAction::ShiftRight);
    assert_eq!(sr1.amend_ui.as_ref().unwrap().focus_span_index, Some(2));
    let sr_exit = s.handle_key(&engine, KeyAction::ShiftRight);
    assert_eq!(sr_exit.amend_ui.as_ref().unwrap().phase, AmendPhase::Normal);

    // Normal -> ShiftLeft jumps directly to start of rightmost word chunk (span 2 '账').
    let sl0 = s.handle_key(&engine, KeyAction::ShiftLeft);
    assert_eq!((sl0.amend_ui.as_ref().unwrap().phase, sl0.amend_ui.as_ref().unwrap().focus_span_index), (AmendPhase::SlotFocus, Some(2)));
    let sl1 = s.handle_key(&engine, KeyAction::ShiftLeft);
    assert_eq!(sl1.amend_ui.as_ref().unwrap().focus_span_index, Some(0));
    assert_eq!(s.handle_key(&engine, KeyAction::Escape).amend_ui.as_ref().unwrap().phase, AmendPhase::Normal);

    // Normal -> ShiftTab pages previous (does NOT enter SlotFocus).
    let st_norm = s.handle_key(&engine, KeyAction::ShiftTab);
    assert_eq!(st_norm.amend_ui.as_ref().unwrap().phase, AmendPhase::Normal);

    // Locked aux inside SlotFocus: Tab -> focus 1 ('发') -> 's' (aux='s') -> Backspace (aux='') -> 's' -> 'w' (4-code auto-pin -> Normal, resume_next='账').
    s.handle_key(&engine, KeyAction::Tab);
    let aux1 = s.handle_key(&engine, KeyAction::Char { ch: 's' });
    let aux1_ui = aux1.amend_ui.as_ref().unwrap();
    assert_eq!((aux1_ui.phase, aux1_ui.aux_keys.as_str(), aux1_ui.focus_surface.as_str()), (AmendPhase::SlotFocus, "s", "设"));
    assert_eq!(aux1.preedit_segments[1].display, "fas");
    let popped = s.handle_key(&engine, KeyAction::Backspace);
    assert_eq!((popped.amend_ui.as_ref().unwrap().phase, popped.amend_ui.as_ref().unwrap().aux_keys.as_str(), popped.amend_ui.as_ref().unwrap().editing_raw), (AmendPhase::SlotFocus, "", false));
    s.handle_key(&engine, KeyAction::Char { ch: 's' });
    let after_aux2 = s.handle_key(&engine, KeyAction::Char { ch: 'w' });
    let a2_ui = after_aux2.amend_ui.as_ref().unwrap();
    assert_eq!((a2_ui.phase, a2_ui.pinned_count, a2_ui.resume_next_surface.as_deref()), (AmendPhase::Normal, 1, Some("账")));
    assert_eq!(after_aux2.candidates[0].text, "开设账号");
    assert_eq!(after_aux2.preedit_segments[1].focus_kind, PreeditFocusKind::Pinned);

    // Hot-relay `→` from Normal jumps straight into SlotFocus on span 2 ('账')!
    let relay = s.handle_key(&engine, KeyAction::Right);
    assert_eq!(
        (relay.amend_ui.as_ref().unwrap().phase, relay.amend_ui.as_ref().unwrap().focus_span_index, relay.amend_ui.as_ref().unwrap().focus_surface.as_str()),
        (AmendPhase::SlotFocus, Some(2), "账")
    );

    // Enter inside SlotFocus commits raw ASCII with 0 DB writes.
    let before = engine.user_store_summary();
    let enter = s.handle_key(&engine, KeyAction::Enter);
    assert_eq!((enter.committed.as_deref(), enter.mode, enter.amend_ui.is_none()), (Some("kafazhho"), InputMode::Idle, true));
    assert_eq!((before.commit_tick, before.habit_count), (engine.user_store_summary().commit_tick, engine.user_store_summary().habit_count));
}

#[test]
fn test_slot_draft_single_letter_typo_edit_delete_esc_and_zero_learning_pollution() {
    let engine = MiniDualSchemeFixture::amend_tiger_engine();
    let cfg = DecodeConfig { enable_smart_amend: true, enable_user_learning: true, ..tiger_cfg() };
    let mut s = Session::new(cfg.clone());

    // 1. Typo `kafazxho` (mistyped `zx` instead of `zh` for `账`):
    //    Focus span 2 (`zx`? Wait: `zx` isn't in mini dict; use `kafahoho` -> edit span 2 `ho` -> `zh`!).
    type_keys(&mut s, &engine, "kafahoho");
    assert_eq!(s.snapshot(&engine).candidates[0].text, "开发号号");
    let f2 = s.handle_key(&engine, KeyAction::FocusAmendSpan { span_index: 2 });
    assert_eq!((f2.amend_ui.as_ref().unwrap().focus_raw_code.as_str(), f2.amend_ui.as_ref().unwrap().editing_raw), ("ho", false));

    // 1st Backspace enters isolated SlotDraft: `ho` -> `h`, self.atoms NOT mutated yet!
    let bs1 = s.handle_key(&engine, KeyAction::Backspace);
    let ui1 = bs1.amend_ui.as_ref().unwrap();
    assert_eq!((ui1.phase, ui1.editing_raw, ui1.focus_raw_code.as_str(), bs1.raw_display.as_str()), (AmendPhase::SlotFocus, true, "h", "kafahoho"));
    assert_eq!(bs1.preedit_segments[2].focus_kind, PreeditFocusKind::EditingRaw);
    assert_eq!(bs1.preedit_segments[2].display, "h");

    // Esc in SlotDraft losslessly restores original sentence!
    let esc = s.handle_key(&engine, KeyAction::Escape);
    assert_eq!((esc.amend_ui.as_ref().unwrap().phase, esc.raw_display.as_str(), esc.candidates[0].text.as_str()), (AmendPhase::Normal, "kafahoho", "开发号号"));

    // Re-enter span 2: BS (`h`), BS (`""` empty placeholder `[✎ |]`), type `z`, type `h` -> auto-splices `zh` in-place!
    s.handle_key(&engine, KeyAction::FocusAmendSpan { span_index: 2 });
    s.handle_key(&engine, KeyAction::Backspace);
    let bs2 = s.handle_key(&engine, KeyAction::Backspace);
    let ui2 = bs2.amend_ui.as_ref().unwrap();
    assert_eq!((ui2.phase, ui2.editing_raw, ui2.focus_raw_code.as_str(), ui2.focus_surface.as_str()), (AmendPhase::SlotFocus, true, "", ""));
    assert_eq!(bs2.raw_display, "kafahoho"); // Still NOT mutated in self.atoms!

    let d1 = s.handle_key(&engine, KeyAction::Char { ch: 'z' });
    assert_eq!((d1.amend_ui.as_ref().unwrap().editing_raw, d1.amend_ui.as_ref().unwrap().focus_raw_code.as_str()), (true, "z"));
    let d2 = s.handle_key(&engine, KeyAction::Char { ch: 'h' });
    let ui_spliced = d2.amend_ui.as_ref().unwrap();
    // Auto-spliced Δlen == 0: stays cleanly in SlotFocus on span 2 with `zh` -> `账`, editing_raw == false!
    assert_eq!(
        (ui_spliced.phase, ui_spliced.editing_raw, ui_spliced.focus_span_index, ui_spliced.focus_raw_code.as_str(), ui_spliced.focus_surface.as_str()),
        (AmendPhase::SlotFocus, false, Some(2), "zh", "账")
    );
    assert_eq!(d2.raw_display, "kafazhho");

    // Space commits whole sentence WYSIWYG ("开发账号") with ZERO `ho -> 账` habit pollution!
    let sum0 = engine.user_store_summary();
    let comm = s.handle_key(&engine, KeyAction::Space);
    assert_eq!(comm.committed.as_deref(), Some("开发账号"));
    let sum1 = engine.user_store_summary();
    assert_eq!(sum1.habit_count, sum0.habit_count, "raw-code typo edit must NOT pollute code_habits");
    assert_eq!(sum1.personal_entity_count, sum0.personal_entity_count);
    assert!(!engine.user_store().has_any_draft_phrases());

    // 2. 3rd Backspace on empty SlotDraft deletes span atomically and exits cleanly to Normal (never hijacking span - 1)!
    s.reset(true, &engine);
    type_keys(&mut s, &engine, "tu'go'kafa");
    s.handle_key(&engine, KeyAction::FocusAmendSpan { span_index: 3 }); // `fa`
    s.handle_key(&engine, KeyAction::Char { ch: 's' });
    assert_eq!(s.handle_key(&engine, KeyAction::Char { ch: 'w' }).candidates[0].text, "我 go 开设");
    s.handle_key(&engine, KeyAction::FocusAmendSpan { span_index: 0 }); // `tu` (`我`)
    s.handle_key(&engine, KeyAction::Backspace); // `t`
    s.handle_key(&engine, KeyAction::Backspace); // `""`
    let after_del = s.handle_key(&engine, KeyAction::Backspace); // delete `tu` -> exit cleanly to Normal!
    assert_eq!(
        (after_del.amend_ui.as_ref().unwrap().phase, after_del.raw_display.as_str(), after_del.amend_ui.as_ref().unwrap().pinned_count, after_del.candidates[0].text.as_str()),
        (AmendPhase::Normal, "'go'kafa", 1, "go 开设")
    );

    // 3. Space on empty SlotDraft deletes empty span & commits remaining sentence WYSIWYG!
    s.reset(true, &engine);
    type_keys(&mut s, &engine, "kafa");
    s.handle_key(&engine, KeyAction::FocusAmendSpan { span_index: 1 });
    s.handle_key(&engine, KeyAction::Backspace); // `f`
    s.handle_key(&engine, KeyAction::Backspace); // `""`
    assert_eq!(s.handle_key(&engine, KeyAction::Space).committed.as_deref(), Some("开"));

    // 4. Non-CJK SlotDraft (`'go'` -> `'py'`, `GitHub` -> `GitLab`, `rust2` -> `rust3`) preserves atom safety!
    s.reset(true, &engine);
    type_keys(&mut s, &engine, "tu'go'ka");
    s.handle_key(&engine, KeyAction::FocusAmendSpan { span_index: 1 });
    s.handle_key(&engine, KeyAction::Backspace); // `g`
    s.handle_key(&engine, KeyAction::Backspace); // ``
    s.handle_key(&engine, KeyAction::Char { ch: 'p' });
    s.handle_key(&engine, KeyAction::Char { ch: 'y' });
    assert_eq!(s.handle_key(&engine, KeyAction::Space).committed.as_deref(), Some("我 py 开"));

    s.reset(true, &engine);
    type_keys(&mut s, &engine, "GitHub'ka");
    s.handle_key(&engine, KeyAction::FocusAmendSpan { span_index: 0 });
    for _ in 0..3 { s.handle_key(&engine, KeyAction::Backspace); } // `Git`
    for ch in "Lab".chars() { s.handle_key(&engine, KeyAction::Char { ch }); }
    assert_eq!(s.handle_key(&engine, KeyAction::Space).committed.as_deref(), Some("GitLab 开"));

    s.reset(true, &engine);
    type_keys(&mut s, &engine, "rust2");
    s.handle_key(&engine, KeyAction::FocusAmendSpan { span_index: 0 });
    s.handle_key(&engine, KeyAction::Backspace); // `rust`
    s.handle_key(&engine, KeyAction::Char { ch: '3' });
    assert_eq!(s.handle_key(&engine, KeyAction::Space).committed.as_deref(), Some("rust3"));
}

#[test]
fn test_amend_1_9_pin_returns_normal_appends_at_tail_hot_relays_and_undo_guards() {
    let engine = MiniDualSchemeFixture::amend_tiger_engine();
    let cfg = DecodeConfig { enable_smart_amend: true, enable_user_learning: false, ..tiger_cfg() };
    let mut s = Session::new(cfg.clone());

    // 1. 1-9 pin returns to Normal so typing new letters appends at tail (never hijacking!),
    //    and pressing Right before typing hot-relays to span i + 1!
    type_keys(&mut s, &engine, "kafa");
    s.handle_key(&engine, KeyAction::FocusAmendSpan { span_index: 1 });
    let picked = s.handle_key(&engine, KeyAction::SelectCandidate { index: 1 }); // pins '设'
    assert_eq!((picked.amend_ui.as_ref().unwrap().phase, picked.candidates[0].text.as_str()), (AmendPhase::Normal, "开设"));
    let typed_more = type_keys(&mut s, &engine, "zhho");
    assert_eq!((typed_more.raw_display.as_str(), typed_more.candidates[0].text.as_str()), ("kafazhho", "开设账号"));

    // 2. 4-code auto-pin undo on immediate Backspace/Escape; set_config clears undo.
    s.reset(true, &engine);
    type_keys(&mut s, &engine, "kafazhho");
    s.handle_key(&engine, KeyAction::FocusAmendSpan { span_index: 1 });
    s.handle_key(&engine, KeyAction::Char { ch: 's' });
    assert_eq!(s.handle_key(&engine, KeyAction::Char { ch: 'w' }).candidates[0].text, "开设账号");
    let rev = s.handle_key(&engine, KeyAction::Backspace);
    assert_eq!((rev.amend_ui.as_ref().unwrap().phase, rev.amend_ui.as_ref().unwrap().aux_keys.as_str()), (AmendPhase::SlotFocus, "s"));
    s.handle_key(&engine, KeyAction::Char { ch: 'w' });
    let esc_undo = s.handle_key(&engine, KeyAction::Escape);
    assert_eq!((esc_undo.mode, esc_undo.candidates[0].text.as_str()), (InputMode::DualTrack, "开发账号"));

    s.handle_key(&engine, KeyAction::FocusAmendSpan { span_index: 1 });
    s.handle_key(&engine, KeyAction::Char { ch: 's' });
    s.handle_key(&engine, KeyAction::Char { ch: 'w' });
    s.set_config(&engine, DecodeConfig { page_size: 5, ..cfg.clone() });
    assert_eq!(s.handle_key(&engine, KeyAction::Backspace).amend_ui.as_ref().map(|u| u.phase).unwrap_or(AmendPhase::Normal), AmendPhase::Normal);

    // 3. Chained dual patches + net-zero revert drops pin.
    s.reset(true, &engine);
    type_keys(&mut s, &engine, "kafazhho");
    s.handle_key(&engine, KeyAction::FocusAmendSpan { span_index: 1 });
    s.handle_key(&engine, KeyAction::Char { ch: 's' });
    s.handle_key(&engine, KeyAction::Char { ch: 'w' });
    // Hot-relay Right lands right on span 2 ('账')!
    let r2 = s.handle_key(&engine, KeyAction::Right);
    assert_eq!(r2.amend_ui.as_ref().unwrap().focus_span_index, Some(2));
    s.handle_key(&engine, KeyAction::Char { ch: 'r' });
    s.handle_key(&engine, KeyAction::Char { ch: 'v' });
    assert_eq!(s.snapshot(&engine).candidates[0].text, "开设长好");
    // Revert span 1 back to '发' (+bg) -> net-zero drops span 1 pin!
    s.handle_key(&engine, KeyAction::FocusAmendSpan { span_index: 1 });
    s.handle_key(&engine, KeyAction::Char { ch: 'b' });
    let back = s.handle_key(&engine, KeyAction::Char { ch: 'g' });
    assert_eq!((back.amend_ui.as_ref().unwrap().pinned_count, back.candidates[0].text.as_str()), (1, "开发长好"));
    assert_eq!(s.handle_key(&engine, KeyAction::Space).committed.as_deref(), Some("开发长好"));

    // 4. 4-key guard, non-CJK guard, rare 0-weight ('䶮' = kaxz) reachable via explicit aux, disabled guard, `jx: 你 > 您` guard.
    s.reset(true, &engine);
    type_keys(&mut s, &engine, "'go'");
    let t_en = s.handle_key(&engine, KeyAction::Tab);
    assert_eq!((t_en.amend_ui.as_ref().unwrap().phase, t_en.amend_ui.as_ref().unwrap().can_amend), (AmendPhase::Normal, false));
    assert_eq!(s.handle_key(&engine, KeyAction::Left).amend_ui.as_ref().unwrap().phase, AmendPhase::SlotFocus);
    assert!(s.handle_key(&engine, KeyAction::Char { ch: 'a' }).amend_ui.as_ref().unwrap().warning.is_some());

    s.reset(true, &engine);
    type_keys(&mut s, &engine, "tupgka");
    s.handle_key(&engine, KeyAction::FocusAmendSpan { span_index: 0 });
    assert!(s.handle_key(&engine, KeyAction::Char { ch: 'a' }).amend_ui.as_ref().unwrap().warning.is_some());

    s.reset(true, &engine);
    type_keys(&mut s, &engine, "kafa");
    let f0 = s.handle_key(&engine, KeyAction::FocusAmendSpan { span_index: 0 });
    assert!(f0.candidates.iter().all(|c| c.text != "䶮"), "0-weight rare char excluded on bare 2-code");
    s.handle_key(&engine, KeyAction::Char { ch: 'x' });
    assert_eq!(s.handle_key(&engine, KeyAction::Char { ch: 'z' }).candidates[0].text, "䶮发");

    let mut sl = Session::new(DecodeConfig { enable_smart_amend: true, ..tiger_cfg() });
    type_keys(&mut sl, &engine, "jx");
    assert!(sl.handle_key(&engine, KeyAction::Tab).candidates.iter().all(|c| c.text != "您"));
    assert_eq!(sl.handle_key(&engine, KeyAction::Char { ch: 'y' }).candidates[0].text, "您");
    assert_eq!(sl.handle_key(&engine, KeyAction::Space).committed.as_deref(), Some("您"));
    sl.reset(true, &engine);
    assert_eq!((type_keys(&mut sl, &engine, "jx").candidates[0].text.as_str(), engine.user_store_summary().habit_count), ("你", 0));

    let mut s_off = Session::new(DecodeConfig { enable_smart_amend: false, ..cfg });
    type_keys(&mut s_off, &engine, "kafa");
    let off = s_off.handle_key(&engine, KeyAction::Tab);
    assert!(off.amend_ui.is_none() && off.candidates[0].text == "开发");
}

#[test]
fn test_resegmentation_2_3_and_boundary_nudge_brackets() {
    // 5-key stream `abcde` where `abc|de` (`甲乙`, 3+2) and `ab|cde` (`丙丁`, 2+3) are both valid exact splits.
    let yaml = concat!(
        "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
        "甲\t600000\tabc\n乙\t600000\tde\n",
        "丙\t500000\tab\n丁\t500000\tcde\n",
        "戊\t300000\tabc\n",
    );
    let lm = "U\t甲\t-3.5\nU\t乙\t-3.5\nU\t丙\t-4.0\nU\t丁\t-4.0\nU\t戊\t-5.0\nB\t甲乙\t-1.0\nW\t甲乙\t2.4\nB\t丙丁\t-1.3\nW\t丙丁\t1.8\n";
    let eng = Engine::from_parts(yaml, SYNTH_EN_TSV, lm).unwrap();
    let cfg = DecodeConfig { enable_smart_amend: true, enable_user_learning: true, ..tiger_cfg() };

    // 1. Resegment candidate (`重切·↔`) shown in SlotFocus and selectable via 1-9!
    let mut s = Session::new(cfg.clone());
    assert_eq!(type_keys(&mut s, &eng, "abcde").candidates[0].text, "甲乙");
    let f0 = s.handle_key(&eng, KeyAction::FocusAmendSpan { span_index: 0 });
    let reseg_idx = f0
        .candidates
        .iter()
        .position(|c| c.text == "丙丁" && c.comment.as_deref() == Some("重切·↔"))
        .expect("resegment candidate 丙丁 (重切·↔) must be offered");
    let after_reseg = s.handle_key(&eng, KeyAction::SelectCandidate { index: reseg_idx + 1 });
    assert_eq!((after_reseg.amend_ui.as_ref().unwrap().phase, after_reseg.candidates[0].text.as_str()), (AmendPhase::Normal, "丙丁"));
    assert_eq!(after_reseg.raw_display, "abcde");
    assert_eq!(s.handle_key(&eng, KeyAction::Space).committed.as_deref(), Some("丙丁"));
    // Boundary resegmentation must NOT pollute single-char code_habits.
    assert_eq!(eng.user_store_summary().habit_count, 0);

    // 2. `[` and `]` interactive boundary nudge (`abc|de` <-> `ab|cde`)!
    s.reset(true, &eng);
    assert_eq!(type_keys(&mut s, &eng, "abcde").candidates[0].text, "甲乙");
    s.handle_key(&eng, KeyAction::FocusAmendSpan { span_index: 0 });
    let nudged_left = s.handle_key(&eng, KeyAction::Char { ch: '[' });
    assert_eq!(nudged_left.amend_ui.as_ref().unwrap().phase, AmendPhase::SlotFocus);
    assert_eq!(
        nudged_left.preedit_segments.iter().map(|seg| seg.raw.as_str()).collect::<Vec<_>>(),
        vec!["ab", "cde"]
    );
    assert_eq!(
        nudged_left.preedit_segments.iter().map(|seg| seg.surface.as_str()).collect::<Vec<_>>(),
        vec!["丙", "丁"]
    );
    // Slide right back with `]` (`ab|cde` -> `abc|de`)!
    let nudged_right = s.handle_key(&eng, KeyAction::Char { ch: ']' });
    assert_eq!(
        nudged_right.preedit_segments.iter().map(|seg| seg.raw.as_str()).collect::<Vec<_>>(),
        vec!["abc", "de"]
    );
    assert_eq!(
        nudged_right.preedit_segments.iter().map(|seg| seg.surface.as_str()).collect::<Vec<_>>(),
        vec!["甲", "乙"]
    );
    assert_eq!(s.handle_key(&eng, KeyAction::Space).committed.as_deref(), Some("甲乙"));
}

#[test]
fn test_amend_diff_ranges_learning_loop_oov_draft_and_symmetry_veto() {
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
    s.handle_key(&engine, KeyAction::FocusAmendSpan { span_index: 0 });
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

    // Learning closed loop: multi-patch single tick, atomic rollback, and P1-8 no fabricated reject.
    let mut sl = Session::new(DecodeConfig { enable_smart_amend: true, ..tiger_cfg() });
    let sum0 = engine.user_store_summary();
    type_keys(&mut sl, &engine, "kafazhho");
    sl.handle_key(&engine, KeyAction::FocusAmendSpan { span_index: 1 });
    sl.handle_key(&engine, KeyAction::Char { ch: 's' });
    sl.handle_key(&engine, KeyAction::Char { ch: 'w' });
    sl.handle_key(&engine, KeyAction::Right); // hot-relay to span 2
    sl.handle_key(&engine, KeyAction::Char { ch: 'r' });
    sl.handle_key(&engine, KeyAction::Char { ch: 'v' });
    assert_eq!(sl.handle_key(&engine, KeyAction::Space).committed.as_deref(), Some("开设长好"));
    assert_eq!(engine.user_store_summary().commit_tick, sum0.commit_tick + 1);
    for _ in 0..4 { sl.handle_key(&engine, KeyAction::Backspace); }
    let sum_u = engine.user_store_summary();
    assert_eq!((sum_u.habit_count, sum_u.bigram_count, sum_u.personal_entity_count), (sum0.habit_count, sum0.bigram_count, sum0.personal_entity_count));

    // OOV draft stage -> undo -> 2-hit promote + symmetry veto (`他的 -> 她的`).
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
    so.handle_key(&oov_eng, KeyAction::FocusAmendSpan { span_index: 1 });
    so.handle_key(&oov_eng, KeyAction::Char { ch: 'j' });
    so.handle_key(&oov_eng, KeyAction::SelectCandidate { index: 1 });
    assert_eq!(so.handle_key(&oov_eng, KeyAction::Space).committed.as_deref(), Some("林砚秋"));
    assert!(oov_eng.user_store().has_any_draft_phrases() && oov_eng.user_store_summary().personal_entity_count == 0);
    for _ in 0..3 { so.handle_key(&oov_eng, KeyAction::Backspace); }
    assert!(!oov_eng.user_store().has_any_draft_phrases());

    for _ in 0..2 {
        so.reset(true, &oov_eng);
        type_keys(&mut so, &oov_eng, "eemexc");
        so.handle_key(&oov_eng, KeyAction::FocusAmendSpan { span_index: 1 });
        so.handle_key(&oov_eng, KeyAction::Char { ch: 'j' });
        so.handle_key(&oov_eng, KeyAction::SelectCandidate { index: 1 });
        so.handle_key(&oov_eng, KeyAction::Space);
    }
    so.reset(true, &oov_eng);
    assert_eq!(type_keys(&mut so, &oov_eng, "eemexc").candidates[0].text, "林砚秋");

    let sym0 = oov_eng.user_store_summary();
    so.reset(true, &oov_eng);
    type_keys(&mut so, &oov_eng, "tade");
    so.handle_key(&oov_eng, KeyAction::FocusAmendSpan { span_index: 0 });
    so.handle_key(&oov_eng, KeyAction::Char { ch: 'n' });
    assert_eq!(so.handle_key(&oov_eng, KeyAction::Space).committed.as_deref(), Some("她的"));
    assert_eq!(oov_eng.user_store_summary().habit_count, sym0.habit_count);
    assert!(!oov_eng.user_store().has_any_draft_phrases());
}

#[test]
fn test_amend_real_data_qidanwuyu_suspect_chunks_compiled_parity_and_mohu_guards() {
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

    // 1. Real-data compiled vs text parity on SlotFocus aux edit.
    let run = |eng: &Engine| {
        let mut s = Session::new(cfg.clone());
        type_keys(&mut s, eng, "kafa");
        s.handle_key(eng, KeyAction::FocusAmendSpan { span_index: 1 });
        let a1 = s.handle_key(eng, KeyAction::Char { ch: 's' }).candidates[0].text.clone();
        let comm = s.handle_key(eng, KeyAction::Space).committed.unwrap_or_default();
        (a1, comm)
    };
    assert_eq!(run(&eng_compiled), run(&eng_text));

    // 2. Real-data `"我用二码打奇蛋物语"` (`tutymemnuamztcqnsw`) and `"比如说我用二码打奇蛋物语"` (`vvbdshtutymemnuamztcqnsw`):
    //    Tab NEVER jumps to `"我"` or `"比"`, and Tab / ShiftTab / ShiftLeft / ShiftRight step deterministically by word chunks!
    for keys in ["tutymemnuamztcqnsw", "vvbdshtutymemnuamztcqnsw"] {
        let mut s = Session::new(cfg.clone());
        type_keys(&mut s, &eng_compiled, keys);
        let tab1 = s.handle_key(&eng_compiled, KeyAction::Tab);
        let ui1 = tab1.amend_ui.as_ref().unwrap();
        assert_eq!(ui1.phase, AmendPhase::SlotFocus);
        assert_ne!(ui1.focus_surface, "我", "Tab must NEVER jump to confident '我' on {keys}");
        assert_ne!(ui1.focus_surface, "比", "Tab must NEVER jump to sentence-start '比' on {keys}");

        // Deterministic chunk stepping: Tab forward then ShiftTab back returns to the exact same chunk or previous chunk.
        let idx1 = ui1.focus_span_index.unwrap();
        let tab2 = s.handle_key(&eng_compiled, KeyAction::Tab);
        let idx2 = tab2.amend_ui.as_ref().unwrap().focus_span_index.unwrap();
        assert_ne!(idx2, idx1);
        let back = s.handle_key(&eng_compiled, KeyAction::ShiftTab);
        assert!(back.amend_ui.as_ref().unwrap().focus_span_index.unwrap() <= idx1 || idx2 < idx1);
    }

    if !data_dir.join("mohu_zrm.dict.yaml").is_file() {
        return;
    }
    let eng_mem = Engine::load_from_dir_in_memory_store(&data_dir).unwrap();
    // 3. MohuZrm rare polyphone guard (`车=juyc`) excluded on bare 2-code, reachable via explicit aux;
    //    1-key SlotDraft shows quiet hint `"继续输入第 2 码"` with 0 candidates.
    let mut sm = Session::new(DecodeConfig { enable_smart_amend: true, enable_user_learning: false, ..mohu_cfg() });
    type_keys(&mut sm, &eng_text, "juvj");
    let mf0 = sm.handle_key(&eng_text, KeyAction::FocusAmendSpan { span_index: 0 });
    assert!(mf0.candidates.iter().all(|c| c.text != "车" && c.text != "車"));
    let mbs1 = sm.handle_key(&eng_text, KeyAction::Backspace);
    assert_eq!(mbs1.amend_ui.as_ref().unwrap().warning.as_deref(), Some("继续输入第 2 码"));
    assert!(mbs1.candidates.is_empty());
    assert_eq!(sm.handle_key(&eng_text, KeyAction::Escape).amend_ui.as_ref().unwrap().phase, AmendPhase::Normal);
    sm.handle_key(&eng_text, KeyAction::FocusAmendSpan { span_index: 0 });
    sm.handle_key(&eng_text, KeyAction::Char { ch: 'y' });
    assert!(sm.handle_key(&eng_text, KeyAction::Char { ch: 'c' }).candidates.iter().any(|c| c.text.starts_with('车')));

    // 4. FastPhrase stripping during Amend & non-editable Tab preserving FastPhrase display (`b` & `cx`).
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

/// Shared shell APIs:
/// - `overrides_ui::{plan_override_menu, execute_override_op}` (incl. MohuZrm global Hide NOT clobbering exact Pin habits!)
/// - `AsyncEngineHost::{all_candidates, select_candidate_matching}` (multi-page & Amend direct selection)
/// - `KeyAction::FocusAmendSpan`, `PreeditSegment.surface`, `AmendUiState.can_amend`.
#[test]
fn test_shared_shell_apis_overrides_ui_all_candidates_and_select_matching() {
    let eng = Arc::new(MiniDualSchemeFixture::dual_engine());
    let host = AsyncEngineHost::new(Arc::clone(&eng));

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
        "MohuZrm global Hide via execute_override_op must NOT wipe exact-Pin entity"
    );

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

    d.type_fast("kafazhho");
    let lk = d.key(KeyAction::FocusAmendSpan { span_index: 1 });
    assert_eq!(lk.amend_ui.as_ref().unwrap().phase, AmendPhase::SlotFocus);
    let all_am = d.host.all_candidates(d.sid);
    assert!(all_am.iter().any(|c| c.text == "设"));
    let pinned_am = d.host.select_candidate_matching(d.sid, "设", None).unwrap();
    assert_eq!((pinned_am.amend_ui.as_ref().unwrap().phase, pinned_am.candidates[0].text.as_str()), (AmendPhase::Normal, "开设账号"));
}
