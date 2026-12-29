#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tiger_core::neural::TinyTransformerLm;
use tiger_core::{AsyncEngineHost, Engine, ModelSelection, Session};
use tiger_types::{
    AmendPhase, DecodeConfig, InputMode, InputScheme, KeyAction, PreeditFocusKind, SessionSnapshot,
};

static AMEND_TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let seq = AMEND_TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let p = std::env::temp_dir().join(format!("{prefix}_{}_{nanos}_{seq}", std::process::id()));
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn repo_data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data")
}

/// Synthetic self-contained Tiger dictionary with rich homocodes, 3/4-code aux tails,
/// `jx: 你/您`, Ext-B char `𠮷`, and rare 0-weight char for deterministic FSM & anchoring tests.
const SYNTH_TIGRESS_YAML: &str = concat!(
    "name: tigress\nversion: \"2026.08.14\"\nsort: by_weight\ncolumns:\n  - text\n  - weight\n  - code\n  - stem\n...\n",
    "开\t500000\tka\n开\t500000\tkaf\n开\t500000\tkafq\n",
    "看\t300000\tka\n看\t300000\tkas\n看\t300000\tkasr\n",
    "发\t450000\tfa\n发\t450000\tfab\n发\t450000\tfabg\n",
    "设\t350000\tfa\n设\t350000\tfas\n设\t350000\tfasw\n",
    "社\t250000\tfa\n社\t250000\tfas\n社\t250000\tfasq\n",
    "账\t400000\tzh\n账\t400000\tzhk\n账\t400000\tzhkr\n",
    "长\t300000\tzh\n长\t300000\tzhr\n长\t300000\tzhrv\n",
    "号\t420000\tho\n号\t420000\thok\n号\t420000\thokv\n",
    "好\t380000\tho\n好\t380000\thon\n好\t380000\thonz\n",
    "你\t2000000\tj\tjx\n你\t2000000\tjx\n你\t2000000\tjxr\n",
    "您\t600000\tjxy\n您\t600000\tjxyh\n",
    "我\t2300000\tt\ttu\n我\t2300000\ttupg\n",
    "用\t600000\tty\n用\t600000\ttyg\n",
    "𠮷\t15000\tka\n𠮷\t15000\tkaz\n𠮷\t15000\tkazb\n",
    "䶮\t0\tka\n䶮\t0\tkax\n䶮\t0\tkaxz\n",
);

const SYNTH_EN_TSV: &str = "go\tgo\t-5.8\t1\nrust\tRust\t-6.5\t1\n";

const SYNTH_ZH_LM_TSV: &str = concat!(
    "U\t开\t-4.0\nU\t看\t-4.4\nU\t发\t-4.1\nU\t设\t-4.6\nU\t社\t-4.8\n",
    "U\t账\t-4.2\nU\t长\t-4.5\nU\t号\t-4.1\nU\t好\t-4.3\nU\t你\t-3.4\nU\t您\t-4.5\n",
    "U\t我\t-3.3\nU\t用\t-4.0\nU\t𠮷\t-7.5\nU\t䶮\t-9.0\n",
    "B\t开发\t-1.1\nW\t开发\t2.2\n",
    "B\t开设\t-1.3\nW\t开设\t1.9\n",
    "B\t开社\t-2.6\n",
    "B\t账号\t-1.0\nW\t账号\t2.3\n",
    "B\t发账\t-2.2\nB\t设账\t-2.0\nB\t长好\t-2.4\nB\t我用\t-1.2\nW\t我用\t1.8\n",
);

fn synth_engine() -> Engine {
    Engine::from_parts(SYNTH_TIGRESS_YAML, SYNTH_EN_TSV, SYNTH_ZH_LM_TSV).unwrap()
}

fn type_keys(engine: &Engine, sess: &mut Session, keys: &str) -> SessionSnapshot {
    let mut snap = sess.snapshot(engine);
    for ch in keys.chars() {
        snap = sess.handle_key(engine, KeyAction::Char { ch });
    }
    snap
}

fn build_test_tgrnn01_bytes(extra_chars: &[char], lm_bias_overrides: &[(usize, f32)]) -> Vec<u8> {
    const SPECIALS: [&str; 6] = ["<pad>", "<unk>", "<bos>", "<eos>", "<en>", "<num>"];
    let (d_model, kv_dim, d_ff, vocab_size) = (16usize, 8usize, 24usize, SPECIALS.len() + extra_chars.len());
    let align4 = |b: &mut Vec<u8>| while !b.len().is_multiple_of(4) { b.push(0); };
    let push_f32 = |b: &mut Vec<u8>, vs: &[f32]| { align4(b); for &v in vs { b.extend_from_slice(&v.to_le_bytes()); } };
    let push_q = |b: &mut Vec<u8>, r: usize, c: usize| { push_f32(b, &vec![0.0; r]); b.extend(std::iter::repeat_n(0u8, r * c)); };

    let mut buf = vec![0u8; 256];
    let vocab_offset = buf.len() as u64;
    for &tok in &SPECIALS { buf.extend_from_slice(&(tok.len() as u16).to_le_bytes()); buf.extend_from_slice(tok.as_bytes()); }
    for &ch in extra_chars {
        let mut tmp = [0u8; 4];
        let s = ch.encode_utf8(&mut tmp).as_bytes();
        buf.extend_from_slice(&(s.len() as u16).to_le_bytes());
        buf.extend_from_slice(s);
    }
    let vocab_bytes = (buf.len() as u64) - vocab_offset;
    align4(&mut buf);
    let weights_offset = buf.len() as u64;
    push_q(&mut buf, vocab_size, d_model);
    push_f32(&mut buf, &vec![1.0; d_model]);
    for &(r, c) in &[(d_model, d_model), (kv_dim, d_model), (kv_dim, d_model), (d_model, d_model)] { push_q(&mut buf, r, c); }
    push_f32(&mut buf, &vec![1.0; d_model]);
    for &(r, c) in &[(d_ff, d_model), (d_ff, d_model), (d_model, d_ff)] { push_q(&mut buf, r, c); }
    push_f32(&mut buf, &vec![1.0; d_model]);
    push_q(&mut buf, vocab_size, d_model);
    let mut lm_bias = vec![-2.0f32; vocab_size];
    for &(id, val) in lm_bias_overrides { if id < vocab_size { lm_bias[id] = val; } }
    push_f32(&mut buf, &lm_bias);
    push_f32(&mut buf, &vec![0.0; d_model]);
    push_f32(&mut buf, &[0.25]);

    let (weights_bytes, total) = ((buf.len() as u64) - weights_offset, buf.len() as u64);
    buf[0..8].copy_from_slice(b"TGRNN01\0");
    for (o, v) in [(8, 1u32), (12, 256), (24, vocab_size as u32), (28, 16), (32, 1), (36, 4), (40, 2), (44, 24), (48, 32), (60, 8)] {
        buf[o..o + 4].copy_from_slice(&v.to_le_bytes());
    }
    buf[16..24].copy_from_slice(&total.to_le_bytes());
    for (o, v) in [(52, 10_000.0f32), (56, 1e-5), (64, 1.0), (68, 0.0), (72, 20.0), (76, 0.25), (80, 0.10), (84, 2.0)] {
        buf[o..o + 4].copy_from_slice(&v.to_le_bytes());
    }
    for (o, v) in [(88, vocab_offset), (96, vocab_bytes), (104, weights_offset), (112, weights_bytes)] {
        buf[o..o + 8].copy_from_slice(&v.to_le_bytes());
    }
    buf
}

#[test]
fn test_amend_6x8_state_matrix_and_illegal_keys() {
    let engine = synth_engine();
    let cfg = DecodeConfig {
        enable_fast_phrases: false,
        enable_smart_amend: true,
        page_size: 4,
        ..DecodeConfig::default()
    };

    // 1. Idle state: Tab / Left / Right stay Idle cleanly.
    let mut s = Session::new(cfg.clone());
    for act in [KeyAction::Tab, KeyAction::Left, KeyAction::Right] {
        let snap = s.handle_key(&engine, act);
        assert_eq!(snap.mode, InputMode::Idle);
        assert!(snap.amend_ui.is_none());
    }

    // 2. Normal -> Tab -> SlotEmpty: soft suspect highlighted, digit_pins_only = true, page_index = 0.
    let s0 = type_keys(&engine, &mut s, "kafazhho");
    assert_eq!(s0.candidates[0].text, "开发账号");
    let slot = s.handle_key(&engine, KeyAction::Tab);
    let ui = slot.amend_ui.as_ref().expect("SlotEmpty amend_ui");
    assert_eq!(ui.phase, AmendPhase::SlotEmpty);
    assert!(ui.digit_pins_only);
    assert_eq!(slot.page_index, 0);
    assert!(slot.preedit_segments.iter().any(|seg| seg.focus_kind == PreeditFocusKind::SoftSuspect));

    // Illegal/control keys inside SlotEmpty must not corrupt state or commit accidentally.
    for ch in ['A', '0', '\'', '`', '/', '-', '='] {
        let r = s.handle_key(&engine, KeyAction::Char { ch });
        assert_eq!(r.amend_ui.as_ref().unwrap().phase, AmendPhase::SlotEmpty);
        assert!(r.committed.is_none());
    }
    // Out-of-range digit select is ignored safely.
    let oor = s.handle_key(&engine, KeyAction::SelectCandidate { index: 9 });
    assert_eq!(oor.amend_ui.as_ref().unwrap().phase, AmendPhase::SlotEmpty);

    // Tab inside SlotEmpty cycles to the next suspect span and upgrades to LockedFocus (spec §2.3)!
    let first_focus = ui.focus_span_index;
    let slot2 = s.handle_key(&engine, KeyAction::Tab);
    assert_eq!(slot2.amend_ui.as_ref().unwrap().phase, AmendPhase::LockedFocus);
    assert_ne!(slot2.amend_ui.as_ref().unwrap().focus_span_index, first_focus);

    // LockedFocus -> Escape returns to Normal cleanly.
    let back_norm = s.handle_key(&engine, KeyAction::Escape);
    assert!(back_norm.amend_ui.is_none() || back_norm.amend_ui.as_ref().unwrap().phase == AmendPhase::Normal);
    assert_eq!(back_norm.candidates[0].text, "开发账号");

    // SlotEmpty -> Backspace returns to Normal cleanly without deleting keys.
    let _ = s.handle_key(&engine, KeyAction::Tab);
    let back_norm2 = s.handle_key(&engine, KeyAction::Backspace);
    assert!(back_norm2.amend_ui.is_none() || back_norm2.amend_ui.as_ref().unwrap().phase == AmendPhase::Normal);
    assert_eq!(back_norm2.candidates[0].text, "开发账号");

    // 3. SlotEmpty -> Right -> Normal (does not get stuck); SlotEmpty -> Left -> LockedFocus.
    let _ = s.handle_key(&engine, KeyAction::Tab);
    let locked = s.handle_key(&engine, KeyAction::Left);
    assert_eq!(locked.amend_ui.as_ref().unwrap().phase, AmendPhase::LockedFocus);
    assert!(locked.preedit_segments.iter().any(|seg| seg.focus_kind == PreeditFocusKind::LockedSolid));
    assert!(locked.amend_ui.as_ref().unwrap().digit_pins_only);

    // LockedFocus -> Right repeatedly exits back to Normal past rightmost span.
    let mut cur = locked;
    for _ in 0..8 {
        if cur.amend_ui.as_ref().is_none_or(|u| u.phase == AmendPhase::Normal) {
            break;
        }
        cur = s.handle_key(&engine, KeyAction::Right);
    }
    assert!(cur.amend_ui.as_ref().is_none_or(|u| u.phase == AmendPhase::Normal));

    // 4. SlotEmpty -> aux1 ('s') -> CapsuleAux1: shows full-sentence previews, AmendPreview focus, Space commits #1.
    let _ = s.handle_key(&engine, KeyAction::Tab);
    let aux1 = s.handle_key(&engine, KeyAction::Char { ch: 's' });
    let aux1_ui = aux1.amend_ui.as_ref().unwrap();
    assert_eq!(aux1_ui.phase, AmendPhase::CapsuleAux1);
    assert_eq!(aux1_ui.aux_keys, "s");
    assert!(aux1_ui.digit_pins_only);
    assert!(aux1.candidates.iter().any(|c| c.text == "开设账号"));
    assert!(aux1.preedit_segments.iter().any(|seg| seg.focus_kind == PreeditFocusKind::AmendPreview));

    // Illegal keys inside CapsuleAux1 stay in CapsuleAux1 (never commit).
    for ch in ['Z', '0', '\'', '`', '/', '-', '='] {
        let r = s.handle_key(&engine, KeyAction::Char { ch });
        assert_eq!(r.amend_ui.as_ref().unwrap().phase, AmendPhase::CapsuleAux1);
        assert!(r.committed.is_none());
    }

    // CapsuleAux1 -> Backspace reverts to SlotEmpty; CapsuleAux1 -> aux2 ('w') auto-closes to Normal with pinned "设"!
    let back_slot = s.handle_key(&engine, KeyAction::Backspace);
    assert_eq!(back_slot.amend_ui.as_ref().unwrap().phase, AmendPhase::SlotEmpty);
    let _ = s.handle_key(&engine, KeyAction::Char { ch: 's' });
    let after_aux2 = s.handle_key(&engine, KeyAction::Char { ch: 'w' });
    assert_eq!(after_aux2.amend_ui.as_ref().unwrap().phase, AmendPhase::Normal);
    assert_eq!(after_aux2.amend_ui.as_ref().unwrap().pinned_count, 1);
    assert_eq!(after_aux2.candidates[0].text, "开设账号");
    assert_eq!(after_aux2.preedit_segments[1].focus_kind, PreeditFocusKind::Pinned);

    // 5. Enter inside amend mode commits raw ASCII verbatim with 0 DB writes!
    let store_before = engine.user_store_summary();
    let _ = s.handle_key(&engine, KeyAction::Tab);
    let enter_snap = s.handle_key(&engine, KeyAction::Enter);
    assert_eq!(enter_snap.committed.as_deref(), Some("kafazhho"));
    assert_eq!(enter_snap.mode, InputMode::Idle);
    assert!(enter_snap.amend_ui.is_none());
    let store_after = engine.user_store_summary();
    assert_eq!(store_before.commit_tick, store_after.commit_tick);
    assert_eq!(store_before.habit_count, store_after.habit_count);
}

#[test]
fn test_amend_multi_error_chaining_second_edit_zero_net_and_aux2_undo() {
    let engine = synth_engine();
    let cfg = DecodeConfig {
        enable_fast_phrases: false,
        enable_smart_amend: true,
        enable_user_learning: false,
        ..DecodeConfig::default()
    };
    let mut s = Session::new(cfg);

    // Multi-error chaining: "kafazhho" ("开发账号") -> Tab+s+w pins "设" -> Tab+r+v pins "长" -> "开设长号"!
    let _ = type_keys(&engine, &mut s, "kafazhho");
    let _ = s.handle_key(&engine, KeyAction::Tab);
    let _ = s.handle_key(&engine, KeyAction::Char { ch: 's' });
    let p1 = s.handle_key(&engine, KeyAction::Char { ch: 'w' });
    assert_eq!(p1.candidates[0].text, "开设账号");
    assert_eq!(p1.amend_ui.as_ref().unwrap().pinned_count, 1);

    // Backspace immediately after aux2 auto-close reverts back to CapsuleAux1 ("s")!
    let reverted = s.handle_key(&engine, KeyAction::Backspace);
    assert_eq!(reverted.amend_ui.as_ref().unwrap().phase, AmendPhase::CapsuleAux1);
    assert_eq!(reverted.amend_ui.as_ref().unwrap().aux_keys, "s");
    // Re-type 'w' -> auto-close again!
    let p1_again = s.handle_key(&engine, KeyAction::Char { ch: 'w' });
    assert_eq!(p1_again.candidates[0].text, "开设账号");

    // Escape immediately after aux2 auto-close reverts ONLY that aux2 patch (keeps preedit alive!).
    let esc_undo = s.handle_key(&engine, KeyAction::Escape);
    assert_eq!(esc_undo.mode, InputMode::DualTrack);
    assert_eq!(esc_undo.candidates[0].text, "开发账号");
    assert!(esc_undo.amend_ui.is_none());

    // Re-apply first patch ("设"), then Tab -> Esc clears `last_closed_by_aux2`,
    // so a subsequent Escape clears the entire preedit buffer!
    let _ = s.handle_key(&engine, KeyAction::Tab);
    let _ = s.handle_key(&engine, KeyAction::Char { ch: 's' });
    let _ = s.handle_key(&engine, KeyAction::Char { ch: 'w' });
    let _ = s.handle_key(&engine, KeyAction::Tab);
    let after_tab_esc = s.handle_key(&engine, KeyAction::Escape);
    assert_eq!(after_tab_esc.candidates[0].text, "开设账号");
    let full_clear = s.handle_key(&engine, KeyAction::Escape);
    assert_eq!(full_clear.mode, InputMode::Idle);

    // Chained dual patches + second edit reverting same slot back to original char -> net zero patch!
    let _ = type_keys(&engine, &mut s, "kafazhho");
    // Pin span 1 ("fa" -> "设") via Tab+s+w
    let _ = s.handle_key(&engine, KeyAction::Tab);
    let _ = s.handle_key(&engine, KeyAction::Char { ch: 's' });
    let _ = s.handle_key(&engine, KeyAction::Char { ch: 'w' });
    // Chain second patch: span 2 ("zh" -> "长") via Tab+r+v (also cascades `号 -> 好` via `B 长好`!)
    let _ = s.handle_key(&engine, KeyAction::Tab);
    let _ = s.handle_key(&engine, KeyAction::Char { ch: 'r' });
    let p2 = s.handle_key(&engine, KeyAction::Char { ch: 'v' });
    assert_eq!(p2.amend_ui.as_ref().unwrap().pinned_count, 2);
    assert_eq!(p2.candidates[0].text, "开设长好");

    // Edit span 1 back to original "发" via LockedFocus -> net-zero patch dropped (pinned_count becomes 1)!
    let _ = s.handle_key(&engine, KeyAction::Left); // span 3 ("ho")
    let _ = s.handle_key(&engine, KeyAction::Left); // span 2 ("zh")
    let lk1 = s.handle_key(&engine, KeyAction::Left); // span 1 ("fa")
    assert_eq!(lk1.amend_ui.as_ref().unwrap().focus_span_index, Some(1));
    let _ = s.handle_key(&engine, KeyAction::Char { ch: 'b' });
    let back_to_fa = s.handle_key(&engine, KeyAction::Char { ch: 'g' });
    assert_eq!(back_to_fa.amend_ui.as_ref().unwrap().pinned_count, 1);
    assert_eq!(back_to_fa.candidates[0].text, "开发长好");

    // Commit with Space!
    let committed = s.handle_key(&engine, KeyAction::Space);
    assert_eq!(committed.committed.as_deref(), Some("开发长好"));
}

#[test]
fn test_amend_physical_channel_cross_english_atom_delete_and_4key_guard() {
    let engine = synth_engine();
    let cfg = DecodeConfig {
        enable_fast_phrases: false,
        enable_smart_amend: true,
        enable_user_learning: false,
        ..DecodeConfig::default()
    };
    let mut s = Session::new(cfg.clone());

    // Pure English / Verbatim buffer has 0 editable CJK spans: Tab stays in Normal with gentle warning!
    let _ = type_keys(&engine, &mut s, "'go'");
    let t_en = s.handle_key(&engine, KeyAction::Tab);
    assert_eq!(t_en.amend_ui.as_ref().unwrap().phase, AmendPhase::Normal);
    assert!(t_en.amend_ui.as_ref().unwrap().warning.is_some());
    // Left in LockedFocus can focus the English span (allowing Backspace deletion per §2.4.5),
    // and rejects aux letters & digit picks safely!
    let l_en = s.handle_key(&engine, KeyAction::Left);
    assert_eq!(l_en.amend_ui.as_ref().unwrap().phase, AmendPhase::LockedFocus);
    let en_aux = s.handle_key(&engine, KeyAction::Char { ch: 'a' });
    assert_eq!(en_aux.amend_ui.as_ref().unwrap().phase, AmendPhase::LockedFocus);
    assert!(en_aux.amend_ui.as_ref().unwrap().warning.is_some());

    // Mixed ZH + Verbatim EN + ZH: "tu'go'kafa" -> Left traverses spans (fa -> ka -> 'go' -> tu)!
    let _ = s.reset(true, &engine);
    let mix = type_keys(&engine, &mut s, "tu'go'kafa");
    assert_eq!(mix.candidates[0].text, "我 go 开发");
    // Pin "fa" -> "设" first so we can verify deleting "tu" shifts right-hand patch safely!
    let _ = s.handle_key(&engine, KeyAction::Tab);
    let _ = s.handle_key(&engine, KeyAction::Char { ch: 's' });
    let pinned_mix = s.handle_key(&engine, KeyAction::Char { ch: 'w' });
    assert_eq!(pinned_mix.candidates[0].text, "我 go 开设");
    assert_eq!(pinned_mix.amend_ui.as_ref().unwrap().pinned_count, 1);

    // Move Left across spans: fa (3) -> ka (2) -> 'go' (1) -> tu (0)!
    let _ = s.handle_key(&engine, KeyAction::Left); // span 3 (fa)
    let _ = s.handle_key(&engine, KeyAction::Left); // span 2 (ka)
    let on_go = s.handle_key(&engine, KeyAction::Left); // span 1 ('go')
    assert_eq!(on_go.amend_ui.as_ref().unwrap().focus_span_index, Some(1));
    let on_tu = s.handle_key(&engine, KeyAction::Left); // span 0 (tu)
    assert_eq!(on_tu.amend_ui.as_ref().unwrap().phase, AmendPhase::LockedFocus);
    assert_eq!(on_tu.amend_ui.as_ref().unwrap().focus_span_index, Some(0));

    // Backspace in LockedFocus deletes ONLY "tu" (atom key interval 0..2), preserving "'go'" AND right-hand pinned "设"
    // while keeping LockedFocus on the remaining buffer per §2.3!
    let after_del = s.handle_key(&engine, KeyAction::Backspace);
    assert_eq!(after_del.amend_ui.as_ref().unwrap().phase, AmendPhase::LockedFocus);
    assert_eq!(after_del.raw_display, "'go'kafa");
    assert_eq!(after_del.amend_ui.as_ref().unwrap().pinned_count, 1);
    let after_del_norm = s.handle_key(&engine, KeyAction::Escape);
    assert_eq!(after_del_norm.candidates[0].text, "go 开设");
    assert_eq!(after_del_norm.amend_ui.as_ref().unwrap().pinned_count, 1);

    // 4-key span rejects aux letter with warning while allowing 1-9 selection.
    let _ = s.reset(true, &engine);
    let _ = type_keys(&engine, &mut s, "tupgka");
    let _ = s.handle_key(&engine, KeyAction::Left); // ka
    let on_4key = s.handle_key(&engine, KeyAction::Left); // tupg (4 keys!)
    assert_eq!(on_4key.amend_ui.as_ref().unwrap().focus_span_index, Some(0));
    let rej_aux = s.handle_key(&engine, KeyAction::Char { ch: 'a' });
    assert_eq!(rej_aux.amend_ui.as_ref().unwrap().phase, AmendPhase::LockedFocus);
    assert!(rej_aux.amend_ui.as_ref().unwrap().warning.is_some());

    // Rare 0-weight char ('䶮' = kaxz) is excluded from global Plan-B active scan (0 active matches ->
    // keeps base #1 "开发" with 0-match warning), yet directly reachable via LockedFocus escape hatch!
    let _ = s.reset(true, &engine);
    let _ = type_keys(&engine, &mut s, "kafa");
    let _ = s.handle_key(&engine, KeyAction::Tab);
    let global_x = s.handle_key(&engine, KeyAction::Char { ch: 'x' });
    assert_eq!(global_x.amend_ui.as_ref().unwrap().phase, AmendPhase::CapsuleAux1);
    assert_eq!(global_x.candidates[0].text, "开发");
    assert!(global_x.candidates.iter().all(|c| !c.comment.as_deref().unwrap_or("").contains("+x")));
    assert!(global_x.amend_ui.as_ref().unwrap().warning.is_some());
    let _ = s.handle_key(&engine, KeyAction::Escape);
    let _ = s.handle_key(&engine, KeyAction::Left); // fa
    let _ = s.handle_key(&engine, KeyAction::Left); // ka
    let _ = s.handle_key(&engine, KeyAction::Char { ch: 'x' });
    let rare_pinned = s.handle_key(&engine, KeyAction::Char { ch: 'z' });
    assert_eq!(rare_pinned.candidates[0].text, "䶮发");

    // Disabled config switch: Tab/Left/Right are safe no-ops and amend_ui is None.
    let mut disabled_cfg = cfg;
    disabled_cfg.enable_smart_amend = false;
    let mut s_off = Session::new(disabled_cfg);
    let _ = type_keys(&engine, &mut s_off, "kafa");
    let off_tab = s_off.handle_key(&engine, KeyAction::Tab);
    assert!(off_tab.amend_ui.is_none());
    assert_eq!(off_tab.candidates[0].text, "开发");
}

#[test]
fn test_amend_jx_ni_to_nin_allowed_once_with_zero_habit_hijack() {
    let engine = synth_engine();
    let cfg = DecodeConfig {
        enable_fast_phrases: false,
        enable_smart_amend: true,
        enable_user_learning: true,
        ..DecodeConfig::default()
    };
    let mut s = Session::new(cfg);

    // Baseline `jx` outputs `#1 你`.
    let base = type_keys(&engine, &mut s, "jx");
    assert_eq!(base.candidates[0].text, "你");

    // Explicit `Tab + y` -> `您` is allowed for this utterance!
    let _ = s.handle_key(&engine, KeyAction::Tab);
    let aux_y = s.handle_key(&engine, KeyAction::Char { ch: 'y' });
    assert_eq!(aux_y.candidates[0].text, "您");
    let comm = s.handle_key(&engine, KeyAction::Space);
    assert_eq!(comm.committed.as_deref(), Some("您"));

    // UserStore MUST NOT learn `jx -> 您`: subsequent bare `jx` still outputs `#1 你`!
    let _ = s.reset(true, &engine);
    let after = type_keys(&engine, &mut s, "jx");
    assert_eq!(after.candidates[0].text, "你");
    assert_eq!(engine.user_store_summary().habit_count, 0);
}

#[test]
fn test_amend_diff_ranges_ext_b_pangu_traditional_and_partial_candidates() {
    let engine = synth_engine();
    let mut cfg = DecodeConfig {
        enable_fast_phrases: false,
        enable_smart_amend: true,
        enable_user_learning: false,
        pangu_spacing: true,
        traditional_output: false,
        ..DecodeConfig::default()
    };
    let mut s = Session::new(cfg.clone());

    // Ext-B char `𠮷` (4 UTF-8 bytes, 2 UTF-16 units, 1 Unicode scalar!) inside candidates:
    // verify `diff_ranges` uses Unicode scalar offsets, never UTF-8 or UTF-16 offsets!
    let snap = type_keys(&engine, &mut s, "kafa");
    let base_chars: Vec<char> = snap.candidates[0].text.chars().collect();
    for cand in snap.candidates.iter().skip(1) {
        if cand.consumed_keys < snap.active_key_count {
            assert!(cand.diff_ranges.is_empty(), "partial candidate must have empty diff_ranges");
        } else {
            let c_chars: Vec<char> = cand.text.chars().collect();
            for r in &cand.diff_ranges {
                assert!(r.char_start < r.char_end && r.char_end <= c_chars.len());
            }
            if cand.text != snap.candidates[0].text {
                assert!(!cand.diff_ranges.is_empty(), "distinct full candidate `{}` must have diff_ranges vs `{}`", cand.text, snap.candidates[0].text);
            }
        }
    }
    assert!(!base_chars.is_empty());

    // Pin `𠮷` (Ext-B) at span 0 + English 'go' + span 2 ("fa"): verify UTF-16-safe scalar diff_ranges!
    let _ = s.reset(true, &engine);
    let _ = type_keys(&engine, &mut s, "ka'go'fa");
    let _ = s.handle_key(&engine, KeyAction::Tab);
    let _ = s.handle_key(&engine, KeyAction::Char { ch: 'z' });
    let ext_snap = s.handle_key(&engine, KeyAction::Char { ch: 'b' });
    assert_eq!(ext_snap.candidates[0].text, "𠮷 go 发");
    if let Some(alt) = ext_snap.candidates.iter().find(|c| c.text == "𠮷 go 设") {
        // Unicode scalars: ['𠮷'(0), ' '(1), 'g'(2), 'o'(3), ' '(4), '设'(5)] -> diff is [5..6] (NOT [6..7] UTF-16!)
        assert_eq!(alt.diff_ranges.len(), 1);
        assert_eq!((alt.diff_ranges[0].char_start, alt.diff_ranges[0].char_end), (5, 6));
    }

    // Traditional output (`traditional_output = true`): diff_ranges computed AFTER post-filters!
    cfg.traditional_output = true;
    let mut s_trad = Session::new(cfg);
    let trad_snap = type_keys(&engine, &mut s_trad, "kafa");
    assert_eq!(trad_snap.candidates[0].text, "開發");
    if let Some(alt) = trad_snap.candidates.iter().find(|c| c.text == "開設") {
        assert_eq!(alt.diff_ranges.len(), 1);
        assert_eq!((alt.diff_ranges[0].char_start, alt.diff_ranges[0].char_end), (1, 2));
    }
}

#[test]
fn test_amend_async_host_preemption_pending_aux2_join_and_cache_isolation() {
    let mut engine = synth_engine();
    // Neural model strongly favors '社' (index 6+3=9) over '设' (index 6+2=8),
    // creating a real multi-collision aux2 (`fa + s` -> `设` vs `社`, wait: `fas` matches both!).
    // Give `社` strong neural bias so Stage-2 flips `开设账号` -> `开社账号` if reranked!
    let nn_bytes = build_test_tgrnn01_bytes(
        &['开', '发', '设', '社', '账', '号'],
        &[(6, 0.0), (7, 0.0), (8, 0.0), (9, 8.0), (10, 0.0), (11, 0.0)],
    );
    engine.set_neural(TinyTransformerLm::from_bytes(nn_bytes).unwrap());

    let host = AsyncEngineHost::new(Arc::new(engine));
    let sid = host.create_session(DecodeConfig {
        enable_fast_phrases: false,
        enable_smart_amend: true,
        enable_user_learning: false,
        ..DecodeConfig::default()
    });

    // Type "kafazhho" fast, then immediately Tab -> 's' -> Space (joins/reranks cleanly).
    for ch in "kafazhho".chars() {
        let _ = host.process_key_fast(sid, KeyAction::Char { ch }, false).unwrap();
    }
    let tab_snap = host.process_key_fast(sid, KeyAction::Tab, false).unwrap();
    assert_eq!(tab_snap.amend_ui.as_ref().unwrap().phase, AmendPhase::SlotEmpty);

    let aux1_snap = host.process_key_fast(sid, KeyAction::Char { ch: 's' }, false).unwrap();
    assert_eq!(aux1_snap.amend_ui.as_ref().unwrap().phase, AmendPhase::CapsuleAux1);
    assert!(aux1_snap.neural_pending, "multi-candidate aux1 should schedule background Stage-2 rerank");

    // Wait for background AmendAuxSearch refinement to arrive via poll_refined.
    let deadline = Instant::now() + Duration::from_secs(3);
    let refined_aux1 = loop {
        if let Some(snap) = host.poll_refined(sid, aux1_snap.revision) {
            break snap;
        }
        assert!(Instant::now() < deadline, "timed out waiting for CapsuleAux1 background refinement");
        thread::sleep(Duration::from_millis(2));
    };
    assert_eq!(refined_aux1.amend_ui.as_ref().unwrap().phase, AmendPhase::CapsuleAux1);
    assert!(!refined_aux1.neural_pending);
    assert_eq!(refined_aux1.candidates[0].text, "开社账号", "Stage-2 neural bias should promote 社 over 设");

    // Now test burst preemption: Escape back to Normal, Tab -> 's' -> 'w' -> Space!
    let _ = host.process_key_fast(sid, KeyAction::Escape, false).unwrap();
    let _ = host.process_key_fast(sid, KeyAction::Tab, false).unwrap();
    let _ = host.process_key_fast(sid, KeyAction::Char { ch: 's' }, false).unwrap();
    let closed = host.process_key_fast(sid, KeyAction::Char { ch: 'w' }, false).unwrap();
    assert_eq!(closed.amend_ui.as_ref().unwrap().phase, AmendPhase::Normal);
    // Stale aux1 poll must NOT revert Normal back to CapsuleAux1!
    let committed = host.process_key_fast(sid, KeyAction::Space, false).unwrap();
    assert_eq!(committed.committed.as_deref(), Some("开设账号"));
    assert_eq!(committed.mode, InputMode::Idle);

    // Config switch / reset clears amend cleanly without panic or deadlock.
    let _ = host.process_key_fast(sid, KeyAction::Char { ch: 'k' }, false);
    let _ = host.process_key_fast(sid, KeyAction::Char { ch: 'a' }, false);
    let _ = host.process_key_fast(sid, KeyAction::Tab, false);
    let reset_snap = host.reset_session(sid, true).unwrap();
    assert_eq!(reset_snap.mode, InputMode::Idle);
    assert!(reset_snap.amend_ui.is_none());
}

#[test]
fn test_amend_compiled_v5_tigerdict_parity_and_mohu_zrm_guards() {
    let data_dir = repo_data_dir();
    let core_bin_path = data_dir.join("core.tigerdict");
    if !core_bin_path.is_file() || !data_dir.join("tigress.dict.yaml").is_file() {
        return;
    }

    // 1. Compiled `TGRDCT01` v5 (`Engine::from_compiled_bytes`) MUST match text-loaded TigerDict
    //    identically on `Tab + aux1 / aux2` (guards against zero-weight compiled row regression!).
    let core_bytes = fs::read(&core_bin_path).unwrap();
    let eng_compiled = Engine::from_compiled_bytes(&core_bytes, "", "", "").expect("load compiled core.tigerdict");
    let tmp_user = TempDirGuard::new("amend_compiled_parity");
    let eng_text = Engine::load_from_dir_with_options(
        &data_dir,
        Some(&tmp_user.0),
        ModelSelection::Disabled,
        &[],
        ModelSelection::Disabled,
        &[],
    )
    .expect("load 3g engine");

    let cfg = DecodeConfig {
        enable_fast_phrases: false,
        enable_user_learning: false,
        enable_smart_amend: true,
        ..DecodeConfig::default()
    };
    let run_script = |eng: &Engine| -> (String, String) {
        let mut s = Session::new(cfg.clone());
        let _ = type_keys(eng, &mut s, "kafa");
        let _ = s.handle_key(eng, KeyAction::Tab);
        let aux1 = s.handle_key(eng, KeyAction::Char { ch: 's' });
        let aux1_top = aux1.candidates.first().map(|c| c.text.clone()).unwrap_or_default();
        let committed = s.handle_key(eng, KeyAction::Space).committed.unwrap_or_default();
        (aux1_top, committed)
    };
    let (comp_aux1, comp_comm) = run_script(&eng_compiled);
    let (text_aux1, text_comm) = run_script(&eng_text);
    assert!(!comp_aux1.is_empty(), "compiled core.tigerdict must produce active Plan-B candidates");
    assert_eq!(comp_aux1, text_aux1, "compiled vs text-loaded aux1 top-1 mismatch");
    assert_eq!(comp_comm, text_comm, "compiled vs text-loaded committed mismatch");

    // 2. MohuZrm rare secondary polyphone reading guard (`车/車=juyc`, `万=mofp`, `说=uvsh`)
    //    must be blocked from global active Plan-B scan while reachable via LockedFocus!
    if data_dir.join("mohu_zrm.dict.yaml").is_file() {
        let mohu_cfg = DecodeConfig {
            input_scheme: InputScheme::MohuZrm,
            enable_fast_phrases: false,
            enable_user_learning: false,
            enable_smart_amend: true,
            ..DecodeConfig::default()
        };
        let mut sm = Session::new(mohu_cfg);
        let _ = type_keys(&eng_text, &mut sm, "juvj");
        let _ = sm.handle_key(&eng_text, KeyAction::Tab);
        let g_y = sm.handle_key(&eng_text, KeyAction::Char { ch: 'y' });
        assert!(
            g_y.candidates.iter().all(|c| !c.text.starts_with('车') && !c.text.starts_with('車')),
            "rare polyphone `车/車=juy` must not leak into MohuZrm global active Plan-B scan"
        );
        // LockedFocus escape hatch reaches `车` directly via `juyc`!
        let _ = sm.handle_key(&eng_text, KeyAction::Escape);
        let _ = sm.handle_key(&eng_text, KeyAction::Left); // vj
        let _ = sm.handle_key(&eng_text, KeyAction::Left); // ju
        let _ = sm.handle_key(&eng_text, KeyAction::Char { ch: 'y' });
        let locked_che = sm.handle_key(&eng_text, KeyAction::Char { ch: 'c' });
        let reached_che = locked_che.candidates.iter().any(|c| c.text == "车" || c.text.starts_with('车'));
        assert!(reached_che, "LockedFocus escape hatch must reach `车` on `ju + yc`");
    }
}

#[test]
fn test_amend_learning_closed_loop_single_tick_dual_channel_and_undo() {
    let engine = synth_engine();
    let cfg = DecodeConfig {
        enable_fast_phrases: false,
        enable_smart_amend: true,
        enable_user_learning: true,
        ..DecodeConfig::default()
    };
    let mut s = Session::new(cfg);

    // 1. Multi-patch commit advances commit_tick by exact +1, and Backspace undo restores store counts!
    let sum0 = engine.user_store_summary();
    let _ = type_keys(&engine, &mut s, "kafazhho");
    let _ = s.handle_key(&engine, KeyAction::Tab);
    let _ = s.handle_key(&engine, KeyAction::Char { ch: 's' });
    let _ = s.handle_key(&engine, KeyAction::Char { ch: 'w' }); // pin 设
    let _ = s.handle_key(&engine, KeyAction::Tab);
    let _ = s.handle_key(&engine, KeyAction::Char { ch: 'r' });
    let _ = s.handle_key(&engine, KeyAction::Char { ch: 'v' }); // pin 长
    let comm = s.handle_key(&engine, KeyAction::Space);
    assert_eq!(comm.committed.as_deref(), Some("开设长好"));
    let sum1 = engine.user_store_summary();
    assert_eq!(sum1.commit_tick, sum0.commit_tick + 1, "multi-patch sentence must advance commit_tick by +1");

    // Backspace all 4 committed chars -> exact rollback!
    for _ in 0..4 {
        let _ = s.handle_key(&engine, KeyAction::Backspace);
    }
    let sum_undone = engine.user_store_summary();
    assert_eq!(sum_undone.habit_count, sum0.habit_count);
    assert_eq!(sum_undone.bigram_count, sum0.bigram_count);
    assert_eq!(sum_undone.personal_entity_count, sum0.personal_entity_count);

    // 2. Retype after undo + Tab amend to a 3rd char (`社` via `s`+`q`): 3-way dedup works cleanly!
    let _ = type_keys(&engine, &mut s, "kafazhho");
    let _ = s.handle_key(&engine, KeyAction::Tab);
    let _ = s.handle_key(&engine, KeyAction::Char { ch: 's' });
    let _ = s.handle_key(&engine, KeyAction::Char { ch: 'q' }); // pin 社
    let comm2 = s.handle_key(&engine, KeyAction::Space);
    assert_eq!(comm2.committed.as_deref(), Some("开社账号"));
    assert_eq!(engine.user_store_summary().commit_tick, sum1.commit_tick + 1);
}

#[test]
fn test_mohu_zrm_layer2_capsule_aux2_hold_and_confirm() {
    // Synthetic MohuZrm dict:
    // - Base 2-key `ab cd` decodes `#1 甲乙` (strong bigram `甲乙`).
    // - Span 0 (`ab`) has high-LM `+s` aux1 hit `丙` (`丙乙` strong bigram, delta_lm > -1.0), NO `+sw`.
    // - Span 1 (`cd`) has low-LM `+sw` aux2 hit `丁` (`甲丁` terrible LM, delta_lm < -3.5) -> jumps from span 0 to span 1!
    let mohu_yaml = concat!(
        "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
        "甲\t500000\tabaa\n",
        "丙\t450000\tabsb\n",
        "乙\t500000\tcdaa\n",
        "丁\t120000\tcdsw\n",
    );
    let lm_tsv = concat!(
        "U\t甲\t-3.5\nU\t丙\t-3.6\nU\t乙\t-3.5\nU\t丁\t-9.5\n",
        "B\t甲乙\t-1.0\nW\t甲乙\t2.4\n",
        "B\t丙乙\t-1.1\nW\t丙乙\t2.2\n",
    );
    let engine = Engine::from_parts_for_scheme(mohu_yaml, SYNTH_EN_TSV, lm_tsv, InputScheme::MohuZrm).unwrap();
    let cfg = DecodeConfig {
        input_scheme: InputScheme::MohuZrm,
        enable_fast_phrases: false,
        enable_user_learning: false,
        enable_smart_amend: true,
        ..DecodeConfig::default()
    };

    // 1. Trigger Layer-2 CapsuleAux2Hold: `abcd` -> Tab -> 's' -> 'w'
    let mut s = Session::new(cfg.clone());
    let base = type_keys(&engine, &mut s, "abcd");
    assert_eq!(base.candidates[0].text, "甲乙");
    let _ = s.handle_key(&engine, KeyAction::Tab);
    let aux1 = s.handle_key(&engine, KeyAction::Char { ch: 's' });
    assert_eq!(aux1.amend_ui.as_ref().unwrap().phase, AmendPhase::CapsuleAux1);
    assert_eq!(aux1.candidates[0].text, "丙乙", "aux1 +s should pick span 0 丙");

    let hold = s.handle_key(&engine, KeyAction::Char { ch: 'w' });
    let hold_ui = hold.amend_ui.as_ref().unwrap();
    assert_eq!(hold_ui.phase, AmendPhase::CapsuleAux2Hold, "span jump + delta_lm < -3.5 must trigger MohuZrm Layer-2 hold");
    assert!(hold_ui.digit_pins_only);
    assert!(hold_ui.warning.is_some());
    assert_eq!(hold.candidates[0].text, "丙乙", "#1 in CapsuleAux2Hold must preserve safe aux1");
    assert_eq!(hold.candidates[1].text, "甲丁", "#2 in CapsuleAux2Hold must expose held aux2 candidate");

    // 2. Backspace / Left returns cleanly to CapsuleAux1 (+s).
    let back = s.handle_key(&engine, KeyAction::Backspace);
    assert_eq!(back.amend_ui.as_ref().unwrap().phase, AmendPhase::CapsuleAux1);
    assert_eq!(back.amend_ui.as_ref().unwrap().aux_keys, "s");

    // 3. Space from CapsuleAux2Hold commits safe #1 (aux1 `丙乙`).
    let hold2 = s.handle_key(&engine, KeyAction::Char { ch: 'w' });
    assert_eq!(hold2.amend_ui.as_ref().unwrap().phase, AmendPhase::CapsuleAux2Hold);
    let comm_safe = s.handle_key(&engine, KeyAction::Space);
    assert_eq!(comm_safe.committed.as_deref(), Some("丙乙"));
    assert_eq!(comm_safe.mode, InputMode::Idle);

    // 4. Right from CapsuleAux2Hold pins safe #1 (`丙乙`) and exits to Normal.
    let _ = s.reset(true, &engine);
    let _ = type_keys(&engine, &mut s, "abcd");
    let _ = s.handle_key(&engine, KeyAction::Tab);
    let _ = s.handle_key(&engine, KeyAction::Char { ch: 's' });
    let _ = s.handle_key(&engine, KeyAction::Char { ch: 'w' });
    let right_snap = s.handle_key(&engine, KeyAction::Right);
    assert_eq!(right_snap.amend_ui.as_ref().unwrap().phase, AmendPhase::Normal);
    assert_eq!(right_snap.candidates[0].text, "丙乙");

    // 5. Explicit `SelectCandidate { index: 2 }` confirms the held aux2 candidate (`甲丁`)!
    let _ = s.reset(true, &engine);
    let _ = type_keys(&engine, &mut s, "abcd");
    let _ = s.handle_key(&engine, KeyAction::Tab);
    let _ = s.handle_key(&engine, KeyAction::Char { ch: 's' });
    let _ = s.handle_key(&engine, KeyAction::Char { ch: 'w' });
    let pick2 = s.handle_key(&engine, KeyAction::SelectCandidate { index: 2 });
    assert_eq!(pick2.amend_ui.as_ref().unwrap().phase, AmendPhase::Normal);
    assert_eq!(pick2.candidates[0].text, "甲丁");
    let comm_aux2 = s.handle_key(&engine, KeyAction::Space);
    assert_eq!(comm_aux2.committed.as_deref(), Some("甲丁"));
}

#[test]
fn test_amend_oov_draft_stage_promote_undo_and_symmetry_veto() {
    // Synthetic Tiger dict with:
    // - Explicit rank-1 2-codes `me:二`, `xc:厂`, plus derived OOV person name `ee:林 me:砚(mej) xc:秋(xcs)`.
    // - Symmetry group `ta:他/她`, `de:的` to verify Step 4 / Step 1b strictly veto symmetry-only amends.
    let yaml = concat!(
        "name: tigress\nversion: \"2026.08.14\"\nsort: by_weight\ncolumns:\n  - text\n  - weight\n  - code\n  - stem\n...\n",
        "林\t500000\tee\n林\t500000\teef\n",
        "二\t600000\tme\n",
        "砚\t40000\tmej\n砚\t40000\tmeje\n",
        "厂\t500000\txc\n",
        "秋\t300000\txcs\n秋\t300000\txcsa\n",
        "他\t900000\tta\n他\t900000\ttak\n",
        "她\t700000\tta\n她\t700000\ttan\n",
        "的\t950000\tde\n的\t950000\tded\n",
    );
    let lm = concat!(
        "U\t林\t-4.2\nU\t二\t-3.8\nU\t砚\t-8.5\nU\t厂\t-4.1\nU\t秋\t-4.8\n",
        "U\t他\t-3.2\nU\t她\t-3.5\nU\t的\t-2.5\n",
        "B\t二厂\t-1.6\nW\t二厂\t1.5\n",
        "B\t砚秋\t-2.4\n",
        "B\t他的\t-1.0\nW\t他的\t2.2\n",
        "B\t她的\t-1.2\nW\t她的\t2.0\n",
    );
    let engine = Engine::from_parts(yaml, SYNTH_EN_TSV, lm).unwrap();
    let cfg = DecodeConfig {
        enable_fast_phrases: false,
        enable_smart_amend: true,
        enable_user_learning: true,
        ..DecodeConfig::default()
    };

    // 1. Commit 1 of OOV `"林砚秋"` via Tab + j -> stages 1-hit draft (NOT yet #1), undo rolls it back cleanly!
    let mut s = Session::new(cfg.clone());
    let base = type_keys(&engine, &mut s, "eemexc");
    assert_eq!(base.candidates[0].text, "林二厂");
    let _ = s.handle_key(&engine, KeyAction::Tab);
    let _ = s.handle_key(&engine, KeyAction::Char { ch: 'j' });
    let _ = s.handle_key(&engine, KeyAction::SelectCandidate { index: 1 });
    let c1 = s.handle_key(&engine, KeyAction::Space);
    assert_eq!(c1.committed.as_deref(), Some("林砚秋"));
    assert!(engine.user_store().has_any_draft_phrases(), "1st smart-amend OOV commit must stage a draft");
    assert_eq!(engine.user_store_summary().personal_entity_count, 0, "1-hit draft must not promote yet");
    for _ in 0..3 {
        let _ = s.handle_key(&engine, KeyAction::Backspace);
    }
    assert!(!engine.user_store().has_any_draft_phrases(), "Backspace x3 must cleanly roll back staged draft");

    // 2. Stage on Commit 1, promote on Commit 2 -> bare `eemexc` lifts `"林砚秋"` to #1!
    let _ = s.reset(true, &engine);
    for _ in 0..2 {
        let _ = type_keys(&engine, &mut s, "eemexc");
        let _ = s.handle_key(&engine, KeyAction::Tab);
        let _ = s.handle_key(&engine, KeyAction::Char { ch: 'j' });
        let _ = s.handle_key(&engine, KeyAction::SelectCandidate { index: 1 });
        let comm = s.handle_key(&engine, KeyAction::Space);
        assert_eq!(comm.committed.as_deref(), Some("林砚秋"));
        let _ = s.reset(true, &engine);
    }
    let after = type_keys(&engine, &mut s, "eemexc");
    assert_eq!(after.candidates[0].text, "林砚秋", "2-hit smart-amend draft promotion must lift bare 2-code Top-1");
    assert!(engine.user_store_summary().personal_entity_count >= 1);

    // 3. Symmetry-only smart amend (`他的 -> 她的`) MUST write zero habits, entities, or drafts!
    let sum_before_sym = engine.user_store_summary();
    let _ = s.reset(true, &engine);
    let _ = type_keys(&engine, &mut s, "tade");
    let _ = s.handle_key(&engine, KeyAction::Tab);
    let _ = s.handle_key(&engine, KeyAction::Char { ch: 'n' });
    let sym_comm = s.handle_key(&engine, KeyAction::Space);
    assert_eq!(sym_comm.committed.as_deref(), Some("她的"));
    let sum_after_sym = engine.user_store_summary();
    assert_eq!(sum_after_sym.habit_count, sum_before_sym.habit_count);
    assert_eq!(sum_after_sym.personal_entity_count, sum_before_sym.personal_entity_count);
    assert!(!engine.user_store().has_any_draft_phrases());
}

#[test]
fn test_review_round1_p0_and_p1_regressions() {
    // 1. P0-2: Out-of-page candidate index (`index > page_size`) and `usize::MAX` must be rejected
    //    without overflowing or selecting an invisible page-2 item across all amend substates.
    let engine = synth_engine();
    let cfg_p2 = DecodeConfig {
        page_size: 2,
        enable_fast_phrases: false,
        enable_smart_amend: true,
        enable_user_learning: false,
        ..DecodeConfig::default()
    };
    let mut s = Session::new(cfg_p2.clone());
    let _ = type_keys(&engine, &mut s, "kafazhho");
    let _ = s.handle_key(&engine, KeyAction::Left); // LockedFocus
    let oob_page = s.handle_key(&engine, KeyAction::SelectCandidate { index: 3 }); // > page_size(2)
    assert_eq!(oob_page.amend_ui.as_ref().unwrap().phase, AmendPhase::LockedFocus);
    assert!(oob_page.amend_ui.as_ref().unwrap().warning.is_some());
    let oob_max = s.handle_key(&engine, KeyAction::SelectCandidate { index: usize::MAX });
    assert_eq!(oob_max.amend_ui.as_ref().unwrap().phase, AmendPhase::LockedFocus);
    let _ = s.handle_key(&engine, KeyAction::PageNext);
    let oob_max_p2 = s.handle_key(&engine, KeyAction::SelectCandidate { index: usize::MAX });
    assert_eq!(oob_max_p2.amend_ui.as_ref().unwrap().phase, AmendPhase::LockedFocus);

    // 2. P1-10: Tiger `jx<TAB>` empty-aux soft focus must NOT recommend `您` via dictionary fallback.
    let _ = s.reset(true, &engine);
    let _ = type_keys(&engine, &mut s, "jx");
    let jx_tab = s.handle_key(&engine, KeyAction::Tab);
    assert!(
        jx_tab.candidates.iter().all(|c| c.text != "您"),
        "P1-10: Tiger jx<TAB> empty-aux soft focus must not recommend 您"
    );
    // Explicit aux `jx<TAB>y` still reaches `您`!
    let jx_y = s.handle_key(&engine, KeyAction::Char { ch: 'y' });
    assert_eq!(jx_y.candidates[0].text, "您");

    // 3. P1-9: Same-scheme `set_config` (e.g. changing page_size) clears `last_closed_by_aux2`.
    let _ = s.reset(true, &engine);
    let _ = type_keys(&engine, &mut s, "kafa");
    let _ = s.handle_key(&engine, KeyAction::Tab);
    let _ = s.handle_key(&engine, KeyAction::Char { ch: 's' });
    let _ = s.handle_key(&engine, KeyAction::Char { ch: 'w' }); // auto-close aux2
    let _ = s.set_config(&engine, DecodeConfig { page_size: 5, ..cfg_p2.clone() });
    let bs_after_cfg = s.handle_key(&engine, KeyAction::Backspace);
    assert_eq!(
        bs_after_cfg.amend_ui.as_ref().map(|u| u.phase).unwrap_or(AmendPhase::Normal),
        AmendPhase::Normal,
        "P1-9: Backspace after set_config must NOT resurrect stale aux2 capsule"
    );

    // 4. P1-5: LIFO fallback reconciles `pinned_patches` back to 0 (no phantom pin_count).
    let _ = s.reset(true, &engine);
    let _ = type_keys(&engine, &mut s, "jx");
    let _ = s.handle_key(&engine, KeyAction::Tab);
    let _ = s.handle_key(&engine, KeyAction::Char { ch: 'y' });
    let _ = s.handle_key(&engine, KeyAction::SelectCandidate { index: 1 }); // pin 您 on 0..2
    let after_quote = type_keys(&engine, &mut s, "'go'");
    let reported_pins = after_quote.amend_ui.as_ref().map_or(0, |u| u.pinned_count);
    if after_quote.candidates.first().is_some_and(|c| !c.text.contains('您')) {
        assert_eq!(reported_pins, 0, "P1-5: dropped LIFO pin must not remain as a phantom pinned_count");
    }

    // 5. P1-8: Adjacent normal override (`开发 -> 开设`, then pick `#2 看设`) preserves independent
    //    `开 -> 看` learning without fabricating rejected `"看发"`.
    let mut s_learn = Session::new(DecodeConfig {
        enable_fast_phrases: false,
        enable_smart_amend: true,
        enable_user_learning: true,
        ..DecodeConfig::default()
    });
    let _ = type_keys(&engine, &mut s_learn, "kafa");
    let _ = s_learn.handle_key(&engine, KeyAction::Tab);
    let _ = s_learn.handle_key(&engine, KeyAction::Char { ch: 's' });
    let normal_after_pin = s_learn.handle_key(&engine, KeyAction::Char { ch: 'w' });
    assert_eq!(normal_after_pin.candidates[0].text, "开设");
    if let Some(kan_idx) = normal_after_pin.candidates.iter().position(|c| c.text == "看设") {
        let comm = s_learn.handle_key(&engine, KeyAction::SelectCandidate { index: kan_idx + 1 });
        assert_eq!(comm.committed.as_deref(), Some("看设"));
        let sync = engine.user_store().export_sync_snapshot();
        assert!(
            sync.negative_feedback.iter().all(|nf| nf.rejected_surface != "看发"),
            "P1-8: must not fabricate rejected surface '看发' across independently overridden span"
        );
    }

    // 6. P0-1: MohuZrm post-Stage-2 neural rerank MUST re-check Layer-2 guard (`CapsuleAux2Hold`).
    let mohu_yaml = concat!(
        "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
        "甲\t500000\tabaa\n",
        "丙\t450000\tabsb\n",
        "戊\t400000\tabsw\n",
        "乙\t500000\tcdaa\n",
        "丁\t120000\tcdsw\n",
    );
    let mohu_lm = concat!(
        "U\t甲\t-3.5\nU\t丙\t-3.6\nU\t戊\t-4.0\nU\t乙\t-3.5\nU\t丁\t-9.5\n",
        "B\t甲乙\t-1.0\nW\t甲乙\t2.4\n",
        "B\t丙乙\t-1.1\nW\t丙乙\t2.2\n",
        "B\t戊乙\t-1.5\nW\t戊乙\t1.5\n",
    );
    let mut mohu_eng =
        Engine::from_parts_for_scheme(mohu_yaml, SYNTH_EN_TSV, mohu_lm, InputScheme::MohuZrm).unwrap();
    // Neural assigns identical high bias (+15.0) to 甲/丙/乙/丁 and low bias (-5.0) to 戊:
    // - Base `abcd`: 甲乙 wins both Stage-1 and Stage-2 (highest LM, tied neural).
    // - On `+s`: 丙乙 (span 0) beats 甲丁 (span 1) on LM (tied neural) and 戊乙 on neural.
    // - On `+sw`: 丙 is eliminated; Stage-1 picks 戊乙 (span 0, same span), then Stage-2 flips
    //   to cross-span low-LM 甲丁 (span 1, delta_lm < -3.5) -> Layer 2 MUST catch it and enter CapsuleAux2Hold!
    let nn_bytes = build_test_tgrnn01_bytes(
        &['甲', '丙', '戊', '乙', '丁'],
        &[(6, 15.0), (7, 15.0), (8, -5.0), (9, 15.0), (10, 15.0)],
    );
    mohu_eng.set_neural(TinyTransformerLm::from_bytes(nn_bytes).unwrap());
    let mohu_cfg = DecodeConfig {
        input_scheme: InputScheme::MohuZrm,
        enable_fast_phrases: false,
        enable_smart_amend: true,
        enable_user_learning: false,
        ..DecodeConfig::default()
    };
    let mut sm = Session::new(mohu_cfg.clone());
    let base_snap = type_keys(&mohu_eng, &mut sm, "abcd");
    assert_eq!(base_snap.candidates[0].text, "甲乙", "P0-1 setup: base decode must be 甲乙");
    let _ = sm.handle_key(&mohu_eng, KeyAction::Tab);
    let a1 = sm.handle_key(&mohu_eng, KeyAction::Char { ch: 's' });
    assert_eq!(a1.amend_ui.as_ref().unwrap().phase, AmendPhase::CapsuleAux1);
    assert_eq!(a1.candidates[0].text, "丙乙", "P0-1 setup: aux1 +s must focus span 0 (丙乙)");
    let a2 = sm.handle_key(&mohu_eng, KeyAction::Char { ch: 'w' });
    assert_eq!(
        a2.amend_ui.as_ref().unwrap().phase,
        AmendPhase::CapsuleAux2Hold,
        "P0-1 sync: post-Stage-2 cross-span flip with delta_lm < -3.5 must trigger CapsuleAux2Hold"
    );

    // P0-1 async path: AsyncEngineHost defers aux2 Stage-2 to worker -> Aux2HoldTransition -> poll_refined!
    let mohu_host = AsyncEngineHost::new(Arc::new(mohu_eng));
    let msid = mohu_host.create_session(mohu_cfg);
    for ch in "abcd".chars() {
        let _ = mohu_host.process_key_fast(msid, KeyAction::Char { ch }, false).unwrap();
    }
    let _ = mohu_host.process_key_fast(msid, KeyAction::Tab, false).unwrap();
    let a1_async = mohu_host.process_key_fast(msid, KeyAction::Char { ch: 's' }, false).unwrap();
    for _ in 0..40 {
        if mohu_host.poll_refined(msid, a1_async.revision).is_some() {
            break;
        }
        thread::sleep(Duration::from_millis(5));
    }
    let optimistic_a2 = mohu_host.process_key_fast(msid, KeyAction::Char { ch: 'w' }, false).unwrap();
    assert_eq!(
        optimistic_a2.amend_ui.as_ref().map(|u| u.phase),
        Some(AmendPhase::Normal),
        "P0-1 async: optimistic Stage-1 aux2 closes to Normal before Stage-2"
    );
    let mut held_snap = None;
    for _ in 0..40 {
        if let Some(ref_snap) = mohu_host.poll_refined(msid, optimistic_a2.revision) {
            if ref_snap.amend_ui.as_ref().is_some_and(|u| u.phase == AmendPhase::CapsuleAux2Hold) {
                held_snap = Some(ref_snap);
                break;
            }
        }
        thread::sleep(Duration::from_millis(10));
    }
    assert!(
        held_snap.is_some(),
        "P0-1 async: worker post-Stage-2 cross-span flip must emit Aux2HoldTransition into CapsuleAux2Hold"
    );

    // 7. P1-2: Unpolled CapsuleAux1 Stage-2 refinement must NOT alter WYSIWYG digit selection.
    let mut nn_eng = synth_engine();
    let nn_bytes2 = build_test_tgrnn01_bytes(
        &['开', '发', '设', '社', '账', '号'],
        &[(6, 0.0), (7, 8.0), (8, 0.0), (9, 8.0), (10, 0.0), (11, 0.0)],
    );
    nn_eng.set_neural(TinyTransformerLm::from_bytes(nn_bytes2).unwrap());
    let host = AsyncEngineHost::new(Arc::new(nn_eng));
    let sid = host.create_session(DecodeConfig {
        enable_fast_phrases: false,
        enable_smart_amend: true,
        enable_user_learning: false,
        ..DecodeConfig::default()
    });
    for ch in "kafazhho".chars() {
        let _ = host.process_key_fast(sid, KeyAction::Char { ch }, false).unwrap();
    }
    let _ = host.process_key_fast(sid, KeyAction::Tab, false).unwrap();
    let s1_aux1 = host.process_key_fast(sid, KeyAction::Char { ch: 's' }, false).unwrap();
    assert_eq!(s1_aux1.candidates[0].text, "开设账号");
    // Let worker finish Stage-2 refinement (`开社账号`) WITHOUT calling `poll_refined`!
    thread::sleep(Duration::from_millis(60));
    let pinned_wysiwyg = host.process_key_fast(sid, KeyAction::SelectCandidate { index: 1 }, false).unwrap();
    assert_eq!(
        pinned_wysiwyg.candidates[0].text, "开设账号",
        "P1-2: unpolled Stage-2 aux1 refinement must preserve displayed #1 (开设账号) on digit 1"
    );
}

#[test]
fn test_review_round2_p0_and_p1_regressions() {
    // 1. R2-P0-1 & R2-P0-2 (synthetic MohuZrm + neural):
    //    (a) Carried-over composition `abcd<TAB>swef`: delayed Layer-2 hold MUST NOT reopen a stale
    //        4-key capsule or discard `ef` on Space commit!
    //    (b) Unpolled Layer-2 hold `abcd<TAB>sw`: waiting without polling, then pressing digit `2`
    //        or typing continuation letter `e` MUST dispatch against displayed Normal state (never
    //        accept unseen held candidate or reject `e` as illegal 3rd aux).
    //    (c) Polled Layer-2 hold `abcd<TAB>sw` + `poll_refined`: enters CapsuleAux2Hold and THEN
    //        digit `2` genuinely confirms the held candidate.
    let mohu_yaml = concat!(
        "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
        "甲\t500000\tabaa\n",
        "丙\t450000\tabsb\n",
        "戊\t400000\tabsw\n",
        "乙\t500000\tcdaa\n",
        "丁\t120000\tcdsw\n",
        "己\t500000\tefaa\n",
    );
    let mohu_lm = concat!(
        "U\t甲\t-3.5\nU\t丙\t-3.6\nU\t戊\t-4.0\nU\t乙\t-3.5\nU\t丁\t-9.5\nU\t己\t-3.5\n",
        "B\t甲乙\t-1.0\nW\t甲乙\t2.4\n",
        "B\t丙乙\t-1.1\nW\t丙乙\t2.2\n",
        "B\t戊乙\t-1.5\nW\t戊乙\t1.5\n",
        "B\t乙己\t-1.0\nW\t乙己\t2.4\n",
    );
    let mut mohu_eng =
        Engine::from_parts_for_scheme(mohu_yaml, SYNTH_EN_TSV, mohu_lm, InputScheme::MohuZrm).unwrap();
    let nn_bytes = build_test_tgrnn01_bytes(
        &['甲', '丙', '戊', '乙', '丁', '己'],
        &[(6, 15.0), (7, 15.0), (8, -5.0), (9, 15.0), (10, 15.0), (11, 15.0)],
    );
    mohu_eng.set_neural(TinyTransformerLm::from_bytes(nn_bytes).unwrap());
    let mohu_cfg = DecodeConfig {
        input_scheme: InputScheme::MohuZrm,
        enable_fast_phrases: false,
        enable_smart_amend: true,
        enable_user_learning: false,
        ..DecodeConfig::default()
    };
    let host = AsyncEngineHost::new(Arc::new(mohu_eng));

    // (a) R2-P0-1: rapid `abcd<TAB>swef` -> poll -> Space MUST NOT discard `ef`!
    let s_carry = host.create_session(mohu_cfg.clone());
    for ch in "abcd".chars() {
        let _ = host.process_key_fast(s_carry, KeyAction::Char { ch }, false).unwrap();
    }
    let _ = host.process_key_fast(s_carry, KeyAction::Tab, false).unwrap();
    let _ = host.process_key_fast(s_carry, KeyAction::Char { ch: 's' }, false).unwrap();
    let _ = host.process_key_fast(s_carry, KeyAction::Char { ch: 'w' }, false).unwrap();
    let _ = host.process_key_fast(s_carry, KeyAction::Char { ch: 'e' }, false).unwrap();
    let opt_ef = host.process_key_fast(s_carry, KeyAction::Char { ch: 'f' }, false).unwrap();
    assert_eq!(opt_ef.raw_display, "abcdef");
    assert_eq!(opt_ef.active_key_count, 6);
    let mut ref_ef = None;
    for _ in 0..40 {
        if let Some(r) = host.poll_refined(s_carry, opt_ef.revision) {
            ref_ef = Some(r);
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }
    let ref_ef = ref_ef.expect("R2-P0-1: carried-over abcd<TAB>swef must produce Normal refined snapshot");
    assert_eq!(ref_ef.raw_display, "abcdef");
    assert_eq!(ref_ef.active_key_count, 6, "R2-P0-1: active_key_count must stay 6 (never stale 4-key hold)");
    assert_ne!(
        ref_ef.amend_ui.as_ref().map(|u| u.phase),
        Some(AmendPhase::CapsuleAux2Hold),
        "R2-P0-1: carried-over aux2 must never reopen stale CapsuleAux2Hold"
    );
    let comm_ef = host.process_key_fast(s_carry, KeyAction::Space, false).unwrap();
    assert_eq!(
        comm_ef.committed.as_deref(),
        Some("丙乙己"),
        "R2-P0-1: Space must commit safe aux1 default + trailing `己` (zero dropped keys)"
    );

    // (b1) R2-P0-2: unpolled hold + digit 2 must commit displayed Normal #2, NOT confirm unseen held candidate!
    let s_unpolled_digit = host.create_session(mohu_cfg.clone());
    for ch in "abcd".chars() {
        let _ = host.process_key_fast(s_unpolled_digit, KeyAction::Char { ch }, false).unwrap();
    }
    let _ = host.process_key_fast(s_unpolled_digit, KeyAction::Tab, false).unwrap();
    let a1_u = host.process_key_fast(s_unpolled_digit, KeyAction::Char { ch: 's' }, false).unwrap();
    for _ in 0..40 {
        if host.poll_refined(s_unpolled_digit, a1_u.revision).is_some() {
            break;
        }
        thread::sleep(Duration::from_millis(5));
    }
    let opt_u = host.process_key_fast(s_unpolled_digit, KeyAction::Char { ch: 'w' }, false).unwrap();
    let displayed_cand2 = opt_u.candidates.get(1).map(|c| c.text.clone());
    // Wait for worker to finish Aux2HoldTransition WITHOUT calling poll_refined!
    thread::sleep(Duration::from_millis(80));
    if let Some(exp2) = displayed_cand2 {
        let pick2 = host.process_key_fast(s_unpolled_digit, KeyAction::SelectCandidate { index: 2 }, false).unwrap();
        assert_eq!(
            pick2.committed.as_deref(),
            Some(exp2.as_str()),
            "R2-P0-2: unpolled digit 2 must commit displayed Normal #2, not confirm unseen CapsuleAux2Hold"
        );
    }

    // (b2) R2-P0-2: unpolled hold + continuation letter `e` must keep composing in Normal (NOT reject as 3rd aux)!
    let s_unpolled_cont = host.create_session(mohu_cfg.clone());
    for ch in "abcd".chars() {
        let _ = host.process_key_fast(s_unpolled_cont, KeyAction::Char { ch }, false).unwrap();
    }
    let _ = host.process_key_fast(s_unpolled_cont, KeyAction::Tab, false).unwrap();
    let a1_c = host.process_key_fast(s_unpolled_cont, KeyAction::Char { ch: 's' }, false).unwrap();
    for _ in 0..40 {
        if host.poll_refined(s_unpolled_cont, a1_c.revision).is_some() {
            break;
        }
        thread::sleep(Duration::from_millis(5));
    }
    let _ = host.process_key_fast(s_unpolled_cont, KeyAction::Char { ch: 'w' }, false).unwrap();
    thread::sleep(Duration::from_millis(80));
    let cont_e = host.process_key_fast(s_unpolled_cont, KeyAction::Char { ch: 'e' }, false).unwrap();
    assert_eq!(cont_e.raw_display, "abcde", "R2-P0-2: unpolled hold must accept continuation letter `e`");
    assert_ne!(cont_e.amend_ui.as_ref().map(|u| u.phase), Some(AmendPhase::CapsuleAux2Hold));

    // (c) R2-P0-2 positive control: AFTER poll_refined acknowledges CapsuleAux2Hold, digit 2 confirms held #2!
    let s_polled = host.create_session(mohu_cfg.clone());
    for ch in "abcd".chars() {
        let _ = host.process_key_fast(s_polled, KeyAction::Char { ch }, false).unwrap();
    }
    let _ = host.process_key_fast(s_polled, KeyAction::Tab, false).unwrap();
    let a1_p = host.process_key_fast(s_polled, KeyAction::Char { ch: 's' }, false).unwrap();
    for _ in 0..40 {
        if host.poll_refined(s_polled, a1_p.revision).is_some() {
            break;
        }
        thread::sleep(Duration::from_millis(5));
    }
    let opt_p = host.process_key_fast(s_polled, KeyAction::Char { ch: 'w' }, false).unwrap();
    let mut polled_hold = None;
    for _ in 0..40 {
        if let Some(r) = host.poll_refined(s_polled, opt_p.revision) {
            if r.amend_ui.as_ref().is_some_and(|u| u.phase == AmendPhase::CapsuleAux2Hold) {
                polled_hold = Some(r);
                break;
            }
        }
        thread::sleep(Duration::from_millis(10));
    }
    assert!(polled_hold.is_some(), "R2-P0-2 control: poll_refined must deliver CapsuleAux2Hold");
    let confirm_held = host.process_key_fast(s_polled, KeyAction::SelectCandidate { index: 2 }, false).unwrap();
    assert_eq!(
        confirm_held.candidates[0].text, "甲丁",
        "R2-P0-2 control: post-poll digit 2 must confirm held candidate 甲丁"
    );

    // 2. R2-P1-1: Unpolled partial commit after background PendingAux2Resolve moved pin to later span
    //    must NOT double-apply the aux2 correction onto the remaining suffix!
    let p1_yaml = concat!(
        "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
        "开\t500000\tkaaa\n",
        "看\t420000\tkasw\n",
        "发\t500000\tfaaa\n",
        "社\t350000\tfasw\n",
    );
    let p1_lm = concat!(
        "U\t开\t-3.5\nU\t看\t-4.0\nU\t发\t-3.5\nU\t社\t-5.0\n",
        "B\t开发\t-1.0\nW\t开发\t2.2\n",
        "B\t看发\t-1.4\nW\t看发\t1.5\n",
        "B\t开社\t-2.2\n",
    );
    let mut p1_eng = Engine::from_parts(p1_yaml, SYNTH_EN_TSV, p1_lm).unwrap();
    // Neural promotes `社` (span 1) over `看` (span 0) during background PendingAux2Resolve!
    let p1_nn = build_test_tgrnn01_bytes(
        &['开', '看', '发', '社'],
        &[(6, 12.0), (7, 0.0), (8, 12.0), (9, 12.0)],
    );
    p1_eng.set_neural(TinyTransformerLm::from_bytes(p1_nn).unwrap());
    let p1_host = AsyncEngineHost::new(Arc::new(p1_eng));
    let psid = p1_host.create_session(DecodeConfig {
        enable_fast_phrases: false,
        enable_smart_amend: true,
        enable_user_learning: false,
        page_size: 8,
        ..DecodeConfig::default()
    });
    for ch in "kafa".chars() {
        let _ = p1_host.process_key_fast(psid, KeyAction::Char { ch }, false).unwrap();
    }
    let _ = p1_host.process_key_fast(psid, KeyAction::Tab, false).unwrap();
    let _ = p1_host.process_key_fast(psid, KeyAction::Char { ch: 's' }, false).unwrap();
    let opt_sw = p1_host.process_key_fast(psid, KeyAction::Char { ch: 'w' }, false).unwrap();
    assert_eq!(opt_sw.candidates[0].text, "看发", "R2-P1-1 setup: Stage-1 optimistic pin at span 0 (看)");
    let partial_idx = opt_sw
        .candidates
        .iter()
        .position(|c| c.text == "看" && c.consumed_keys == 2)
        .expect("R2-P1-1 setup: partial candidate `看` must appear on Stage-1 page");
    // Wait for background worker to finish PendingAux2Resolve (moving pin to span 1 `社`) WITHOUT polling!
    thread::sleep(Duration::from_millis(80));
    let after_partial = p1_host
        .process_key_fast(psid, KeyAction::SelectCandidate { index: partial_idx + 1 }, false)
        .unwrap();
    assert_eq!(after_partial.committed.as_deref(), Some("看"));
    assert_eq!(after_partial.raw_display, "fa");
    assert_eq!(
        after_partial.amend_ui.as_ref().map_or(0, |u| u.pinned_count),
        0,
        "R2-P1-1: remaining `fa` suffix must have 0 pinned patches (never retain refined span-1 pin `社`)"
    );
    assert_eq!(after_partial.candidates[0].text, "发");

    // 3. R2-P1-2 & R2-P1-5 on real workspace data (when MohuZrm dictionary is present):
    let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
    if data_dir.join("mohu_zrm.dict.yaml").is_file() {
        let db_existed_before = data_dir.join("user_habits.db").exists();
        let eng = Engine::load_from_dir_in_memory_store(&data_dir).expect("load_from_dir_in_memory_store");
        if !db_existed_before {
            assert!(
                !data_dir.join("user_habits.db").exists(),
                "R2-P1-5: load_from_dir_in_memory_store must never create data/user_habits.db"
            );
        }
        let real_mohu_cfg = DecodeConfig {
            input_scheme: InputScheme::MohuZrm,
            enable_fast_phrases: true,
            enable_smart_amend: true,
            enable_user_learning: false,
            ..DecodeConfig::default()
        };
        // R2-P1-2a: `zj<TAB>x<SPC>` displays `赞` (FastPhrase stripped) and MUST commit `赞` (NOT `自己`)!
        let mut s_fp1 = Session::new(real_mohu_cfg.clone());
        let _ = type_keys(&eng, &mut s_fp1, "zj");
        let _ = s_fp1.handle_key(&eng, KeyAction::Tab);
        let a1_x = s_fp1.handle_key(&eng, KeyAction::Char { ch: 'x' });
        let displayed = a1_x.candidates[0].text.clone();
        assert_ne!(displayed, "自己", "R2-P1-2a: FastPhrase must stay stripped during 0-match aux1");
        let comm_x = s_fp1.handle_key(&eng, KeyAction::Space);
        assert_eq!(
            comm_x.committed.as_deref(),
            Some(displayed.as_str()),
            "R2-P1-2a: `zj<TAB>x<SPC>` must commit displayed lattice baseline, not FastPhrase `自己`"
        );

        // R2-P1-2b: `zjwo<LEFT><BS>q` must keep FastPhrase-free LockedFocus baseline with non-empty candidates!
        let mut s_fp2 = Session::new(real_mohu_cfg.clone());
        let _ = type_keys(&eng, &mut s_fp2, "zjwo");
        let _ = s_fp2.handle_key(&eng, KeyAction::Left);
        let after_bs = s_fp2.handle_key(&eng, KeyAction::Backspace);
        assert_eq!(after_bs.amend_ui.as_ref().unwrap().phase, AmendPhase::LockedFocus);
        assert!(!after_bs.candidates.is_empty(), "R2-P1-2b: `zjwo<LEFT><BS>` must have editable locked candidates");
        let after_q = s_fp2.handle_key(&eng, KeyAction::Char { ch: 'q' });
        assert!(
            !after_q.candidates.is_empty(),
            "R2-P1-2b: `zjwo<LEFT><BS>q` must not collapse to empty locked candidate list"
        );

        // R2-P0-1, R2-P0-2, R2-P1-1 on real MohuZrm + neural models (exact Codex repros when neural is mounted):
        if eng.has_neural() {
            let real_host = AsyncEngineHost::new(Arc::new(eng));
            // Exact Codex repro R2-P0-1: `uiui<TAB>acde` -> poll -> Space must keep `active_key_count == 6`!
            let r1 = real_host.create_session(real_mohu_cfg.clone());
            for ch in "uiui".chars() {
                let _ = real_host.process_key_fast(r1, KeyAction::Char { ch }, false).unwrap();
            }
            let _ = real_host.process_key_fast(r1, KeyAction::Tab, false).unwrap();
            let _ = real_host.process_key_fast(r1, KeyAction::Char { ch: 'a' }, false).unwrap();
            let _ = real_host.process_key_fast(r1, KeyAction::Char { ch: 'c' }, false).unwrap();
            let _ = real_host.process_key_fast(r1, KeyAction::Char { ch: 'd' }, false).unwrap();
            let opt6 = real_host.process_key_fast(r1, KeyAction::Char { ch: 'e' }, false).unwrap();
            assert_eq!(opt6.raw_display, "uiuide");
            assert_eq!(opt6.active_key_count, 6);
            for _ in 0..80 {
                if let Some(ref6) = real_host.poll_refined(r1, opt6.revision) {
                    assert_eq!(ref6.raw_display, "uiuide");
                    assert_eq!(ref6.active_key_count, 6, "real R2-P0-1: active_key_count must stay 6");
                    break;
                }
                thread::sleep(Duration::from_millis(10));
            }
            let comm6 = real_host.process_key_fast(r1, KeyAction::Space, false).unwrap();
            assert_eq!(
                comm6.committed.as_deref().map_or(0, |s| s.chars().count()),
                3,
                "real R2-P0-1: Space on `uiui<TAB>acde` must commit all 3 chars (never drop `de`), got {:?}",
                comm6.committed
            );

            // Exact Codex repro R2-P1-1: `mhsr<TAB>lf`, wait without polling, select `#6 茫` -> 0 pins on `sr`!
            let r2 = real_host.create_session(real_mohu_cfg);
            for ch in "mhsr".chars() {
                let _ = real_host.process_key_fast(r2, KeyAction::Char { ch }, false).unwrap();
            }
            let _ = real_host.process_key_fast(r2, KeyAction::Tab, false).unwrap();
            let _ = real_host.process_key_fast(r2, KeyAction::Char { ch: 'l' }, false).unwrap();
            let opt_lf = real_host.process_key_fast(r2, KeyAction::Char { ch: 'f' }, false).unwrap();
            if let Some(mang_idx) = opt_lf.candidates.iter().position(|c| c.text == "茫" && c.consumed_keys == 2) {
                thread::sleep(Duration::from_millis(250));
                let after_mang = real_host
                    .process_key_fast(r2, KeyAction::SelectCandidate { index: mang_idx + 1 }, false)
                    .unwrap();
                assert_eq!(after_mang.committed.as_deref(), Some("茫"));
                assert_eq!(
                    after_mang.amend_ui.as_ref().map_or(0, |u| u.pinned_count),
                    0,
                    "real R2-P1-1: selecting unpolled partial `茫` must leave 0 pins on `sr`"
                );
            }
        }
    }
}

#[test]
fn test_tab_no_editable_span_preserves_normal_fast_phrase_display_and_selection() {
    let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
    if !data_dir.join("mohu_zrm.dict.yaml").is_file() {
        return;
    }
    let eng = Engine::load_from_dir_in_memory_store(&data_dir).expect("load in-memory engine");

    // 1. Tiger `b<TAB><2>`: 1-key `b` has no editable CJK span; `Tab` must keep the exact Normal
    //    FastPhrase display (never returning a stripped fake `b` snapshot), and digit `2` must
    //    commit the exact displayed #2 candidate (`希望`).
    let mut s_tiger = Session::new(DecodeConfig {
        input_scheme: InputScheme::Tiger,
        enable_fast_phrases: true,
        enable_smart_amend: true,
        enable_user_learning: false,
        ..DecodeConfig::default()
    });
    let snap_b = type_keys(&eng, &mut s_tiger, "b");
    assert!(snap_b.candidates.len() >= 2, "Tiger `b` should have >= 2 FastPhrase candidates");
    let expected_b2 = snap_b.candidates[1].text.clone();
    let after_tab_b = s_tiger.handle_key(&eng, KeyAction::Tab);
    assert_eq!(
        after_tab_b.amend_ui.as_ref().map(|u| u.phase),
        Some(AmendPhase::Normal),
        "Tiger `b<TAB>` must stay in Normal mode (warning only)"
    );
    assert_eq!(
        after_tab_b.candidates.iter().map(|c| c.text.as_str()).collect::<Vec<_>>(),
        snap_b.candidates.iter().map(|c| c.text.as_str()).collect::<Vec<_>>(),
        "Tiger `b<TAB>` displayed candidates must match Normal `b` verbatim"
    );
    let comm_b2 = s_tiger.handle_key(&eng, KeyAction::SelectCandidate { index: 2 });
    assert_eq!(
        comm_b2.committed.as_deref(),
        Some(expected_b2.as_str()),
        "Tiger `b<TAB><2>` must commit the exact displayed #2 candidate"
    );

    // 2. MohuZrm `cx<TAB><1>`: bare `cx` has no editable CJK span; `Tab` must preserve Normal
    //    FastPhrase display (`才行`), and digit `1` must commit the exact displayed #1 candidate.
    let mut s_mohu = Session::new(DecodeConfig {
        input_scheme: InputScheme::MohuZrm,
        enable_fast_phrases: true,
        enable_smart_amend: true,
        enable_user_learning: false,
        ..DecodeConfig::default()
    });
    let snap_cx = type_keys(&eng, &mut s_mohu, "cx");
    assert!(!snap_cx.candidates.is_empty());
    let expected_cx1 = snap_cx.candidates[0].text.clone();
    let after_tab_cx = s_mohu.handle_key(&eng, KeyAction::Tab);
    assert_eq!(
        after_tab_cx.amend_ui.as_ref().map(|u| u.phase),
        Some(AmendPhase::Normal),
        "MohuZrm `cx<TAB>` must stay in Normal mode"
    );
    assert_eq!(
        after_tab_cx.candidates.iter().map(|c| c.text.as_str()).collect::<Vec<_>>(),
        snap_cx.candidates.iter().map(|c| c.text.as_str()).collect::<Vec<_>>(),
        "MohuZrm `cx<TAB>` displayed candidates must match Normal `cx` verbatim"
    );
    let comm_cx1 = s_mohu.handle_key(&eng, KeyAction::SelectCandidate { index: 1 });
    assert_eq!(
        comm_cx1.committed.as_deref(),
        Some(expected_cx1.as_str()),
        "MohuZrm `cx<TAB><1>` must commit the exact displayed #1 candidate"
    );
}
