//! Comprehensive integration tests for `wind-android` UniFFI bridge backed by `tiger-core`.

use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tiger_core::neural::test_helpers::{build_deterministic_tgrnn03_for_chars, fusion_params};
use wind_android::{
    AmendPhase, CandidateOverrideKind, CandidateUpdate, ConfigValue, EngineCommand, InputStatus,
    KeyResult, KeySource, PreeditFocusKind, PressKey, TextDiffRange, UiEventListener, WindCore,
};

struct TempWorkspace {
    root: PathBuf,
    data_dir: PathBuf,
    user_dir: PathBuf,
    local_dir: PathBuf,
}

impl TempWorkspace {
    fn new(tag: &str) -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "tiger_wind_android_{tag}_{}_{nonce}",
            std::process::id()
        ));
        let data_dir = root.join("data");
        let user_dir = root.join("user");
        let local_dir = root.join("local");
        fs::create_dir_all(&data_dir).unwrap();
        fs::create_dir_all(&user_dir).unwrap();
        fs::create_dir_all(&local_dir).unwrap();
        Self {
            root,
            data_dir,
            user_dir,
            local_dir,
        }
    }

    fn write_data(&self, rel: &str, content: &[u8]) {
        let p = self.data_dir.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&p, content).unwrap();
    }
}

impl Drop for TempWorkspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[derive(Default)]
struct RecordedEvents {
    candidates: Vec<CandidateUpdate>,
    hide_seqs: Vec<u64>,
    statuses: Vec<InputStatus>,
    toasts: Vec<String>,
}

struct MockListener {
    state: Mutex<RecordedEvents>,
    cvar: Condvar,
}

impl MockListener {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(RecordedEvents::default()),
            cvar: Condvar::new(),
        })
    }

    fn last_status(&self) -> Option<InputStatus> {
        self.state.lock().unwrap().statuses.last().cloned()
    }

    fn candidate_updates_count(&self) -> usize {
        self.state.lock().unwrap().candidates.len()
    }

    fn last_candidate_update(&self) -> Option<CandidateUpdate> {
        self.state.lock().unwrap().candidates.last().cloned()
    }

    fn last_hide_seq(&self) -> Option<u64> {
        self.state.lock().unwrap().hide_seqs.last().copied()
    }

    fn last_candidate_seq(&self) -> u64 {
        self.state
            .lock()
            .unwrap()
            .candidates
            .last()
            .map_or(0, |u| u.seq)
    }

    fn wait_for_refined_revision(
        &self,
        min_seq: u64,
        expected_revision: u64,
        timeout: Duration,
    ) -> CandidateUpdate {
        let deadline = Instant::now() + timeout;
        let mut guard = self.state.lock().unwrap();
        loop {
            if let Some(upd) = guard
                .candidates
                .iter()
                .rev()
                .find(|u| u.seq > min_seq && u.revision == expected_revision && u.refined_needs_ack)
            {
                return upd.clone();
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                let seen: Vec<(u64, u64, bool)> = guard
                    .candidates
                    .iter()
                    .filter(|u| u.seq > min_seq)
                    .map(|u| (u.seq, u.revision, u.refined_needs_ack))
                    .collect();
                panic!(
                    "timed out waiting for unacked Stage-2 refinement after seq {min_seq} at revision {expected_revision}; seen (seq, revision, refined_needs_ack)={seen:?}"
                );
            }
            let (g, _) = self.cvar.wait_timeout(guard, rem).unwrap();
            guard = g;
        }
    }

    fn wait_for_candidate_updates(&self, min_count: usize, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut guard = self.state.lock().unwrap();
        while guard.candidates.len() < min_count {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return false;
            }
            let (g, _) = self.cvar.wait_timeout(guard, rem).unwrap();
            guard = g;
        }
        true
    }
}

impl UiEventListener for MockListener {
    fn on_candidates(&self, update: CandidateUpdate) {
        let mut g = self.state.lock().unwrap();
        g.candidates.push(update);
        self.cvar.notify_all();
    }

    fn on_hide_candidates(&self, seq: u64) {
        let mut g = self.state.lock().unwrap();
        g.hide_seqs.push(seq);
        self.cvar.notify_all();
    }

    fn on_status(&self, status: InputStatus) {
        let mut g = self.state.lock().unwrap();
        g.statuses.push(status);
        self.cvar.notify_all();
    }

    fn on_toast(&self, text: String) {
        let mut g = self.state.lock().unwrap();
        g.toasts.push(text);
        self.cvar.notify_all();
    }
}

fn real_repo_data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../../data")
}

fn type_touch(core: &WindCore, s: &str) -> KeyResult {
    let mut last = KeyResult::default();
    for ch in s.chars() {
        let key = match ch {
            ' ' => PressKey::Space,
            '\n' => PressKey::Enter,
            '\u{0008}' => PressKey::Backspace,
            c if c.is_ascii_uppercase() => PressKey::Char {
                ch: c.to_ascii_lowercase().to_string(),
                shifted: true,
            },
            c => PressKey::Char {
                ch: c.to_string(),
                shifted: false,
            },
        };
        last = core.press(key, KeySource::Touch);
    }
    last
}

fn committed_text(res: &KeyResult) -> String {
    res.ops
        .iter()
        .filter(|op| op.kind == 0)
        .map(|op| op.text.as_str())
        .collect()
}

fn composition_text(res: &KeyResult) -> Option<String> {
    res.ops
        .iter()
        .rev()
        .find(|op| op.kind == 1)
        .map(|op| op.text.clone())
}

fn build_synthetic_tgrnn03_bytes(chars: &[char], char_logits: &[(char, f32)]) -> Vec<u8> {
    build_deterministic_tgrnn03_for_chars([fusion_params(1.0, 0.0, 20.0); 4], chars, char_logits)
}

#[test]
fn test_tiger_typing_paging_full_and_partial_candidate_selection() {
    let data_dir = real_repo_data_dir();
    assert!(data_dir.join("tigress.dict.yaml").is_file());
    let ws = TempWorkspace::new("typing");
    let listener = MockListener::new();
    let core = WindCore::new(
        data_dir.to_string_lossy().into_owned(),
        ws.user_dir.to_string_lossy().into_owned(),
        ws.local_dir.to_string_lossy().into_owned(),
        "tiger".to_string(),
        listener.clone(),
    );

    // Initial status reflects Tiger Mixed IME.
    let status = listener.last_status().expect("initial status");
    assert!(status.chinese_mode && !status.latin_input && status.icon_label == "虎" && status.s2t_shown);
    assert!(!core.keypad_supported("tiger".to_string()) && !core.keypad_active());

    // Type `wfjg` -> `写个`
    let r = type_touch(&core, "wfjg");
    assert!(r.consumed);
    let page0 = core.candidates(0, 2);
    assert_eq!(page0.items[0], "写个");
    assert!(page0.total >= 2);

    // Paging window slice offset=2 returns non-overlapping subsequent candidates.
    let page1 = core.candidates(2, 4);
    assert_eq!(page1.offset, 2);
    assert_eq!(page1.total, page0.total);
    if !page1.items.is_empty() {
        assert_ne!(page1.items[0], page0.items[0]);
    }

    // Space commits top-1 candidate `写个`.
    let commit = core.press(PressKey::Space, KeySource::Touch);
    assert!(commit.consumed);
    assert_eq!(committed_text(&commit), "写个");
    assert_eq!(core.candidates(0, 10).total, 0);

    // Partial-prefix candidate selection: type `wfjgjpmn` ("写个代码" on 3-gram; "写例代码" on
    // TGRLM06-Max 5-gram) and select a 1-char/2-char prefix candidate. When a neural reranker is
    // mounted in data/, fast_preedit skips partial candidates until Stage-2 finishes.
    let _ = type_touch(&core, "wfjgjpmn");
    let deadline = Instant::now() + Duration::from_secs(5);
    let all = loop {
        let seen_updates = listener.candidate_updates_count();
        if let Some(upd) = listener.last_candidate_update()
            && upd.refined_needs_ack
        {
            let _ = core.ack_refined(upd.revision);
        }
        let win = core.candidates(0, 64);
        if win.items.iter().any(|item| item == "写") || Instant::now() >= deadline {
            break win;
        }
        let _ = listener.wait_for_candidate_updates(seen_updates + 1, Duration::from_millis(50));
    };
    let full_top1 = all.items[0].clone();
    assert!(
        full_top1 == "写个代码" || full_top1 == "写例代码",
        "unexpected top-1 for wfjgjpmn: {full_top1} (items={:?})",
        &all.items[..all.items.len().min(6)]
    );
    assert!(
        all.items.iter().any(|item| item == "写个代码"),
        "写个代码 should remain in candidate list"
    );
    let prefix2: String = full_top1.chars().take(2).collect();
    let partial_idx = all
        .items
        .iter()
        .position(|item| item == &prefix2 || item == "写")
        .expect("partial-prefix candidate should exist in window");
    let partial_res = core.select_candidate(partial_idx as u32);
    assert!(partial_res.consumed);
    let committed_prefix = committed_text(&partial_res);
    assert!(committed_prefix == prefix2 || committed_prefix == "写");
    // Remaining raw keys stay composing!
    assert!(
        partial_res.ops.iter().any(|op| op.kind == 1 && !op.text.is_empty()),
        "partial prefix commit should leave remaining raw keys composing"
    );
    let rem = core.candidates(0, 10);
    assert!(rem.total > 0);
    // Commit remaining keys cleanly.
    let rest_commit = core.press(PressKey::Space, KeySource::Touch);
    assert_eq!(
        format!("{committed_prefix}{}", committed_text(&rest_commit)),
        full_top1
    );
}

#[test]
fn test_two_phase_async_stage2_neural_refinement_callback() {
    let ws = TempWorkspace::new("async_neural");
    ws.write_data(
        "engine/tigress.dict.yaml",
        b"...\n\xe4\xba\xba\t2289348\tjr\n\xe4\xbb\x85\t92355\tjr\n\xe5\x86\x99\t109315\twf\n",
    );
    ws.write_data("engine/en_lexicon.tsv", b"rust\trust\t-7.6\t1\n");
    ws.write_data(
        "engine/zh_lm.tsv",
        b"U\t\xe4\xba\xba\t-4.7\nU\t\xe4\xbb\x85\t-6.0\nU\t\xe5\x86\x99\t-7.3\nB\t\xe5\x86\x99\xe4\xba\xba\t-2.0\nB\t\xe5\x86\x99\xe4\xbb\x85\t-2.4\n",
    );
    // Bias '仅' strongly so Stage-2 TGRNN03 flips "写人" -> "写仅".
    let nn_bytes = build_synthetic_tgrnn03_bytes(&['写', '人', '仅'], &[('写', 0.0), ('人', 0.0), ('仅', 12.0)]);
    ws.write_data("engine/tiger-qwen3-tgrnn03-10l.tgrnn", &nn_bytes);

    let listener = MockListener::new();
    let core = WindCore::new(
        ws.data_dir.to_string_lossy().into_owned(),
        ws.user_dir.to_string_lossy().into_owned(),
        ws.local_dir.to_string_lossy().into_owned(),
        "tiger".to_string(),
        listener.clone(),
    );

    let base_seq = listener.last_candidate_seq();
    let _ = type_touch(&core, "wfjr");
    let target_rev = core.candidates(0, 1).revision;
    let upd = listener.wait_for_refined_revision(base_seq, target_rev, Duration::from_secs(10));
    // Before ack_refined, candidates() still reflects Stage-1 ("写人").
    assert_eq!(core.candidates(0, 5).items[0], "写人");
    assert!(core.ack_refined(upd.revision));
    let top = core.candidates(0, 5);
    assert_eq!(top.items.first().map(String::as_str), Some("写仅"));
    assert!(upd.composing && upd.has_candidates);
    assert_eq!(
        upd.preedit_caret as usize,
        upd.preedit.encode_utf16().count()
    );
    assert!(upd.seq > 0);
}

#[test]
fn test_mode_toggles_smart_punctuation_and_password_incognito() {
    let data_dir = real_repo_data_dir();
    let ws = TempWorkspace::new("modes");
    let listener = MockListener::new();
    let core = WindCore::new(
        data_dir.to_string_lossy().into_owned(),
        ws.user_dir.to_string_lossy().into_owned(),
        ws.local_dir.to_string_lossy().into_owned(),
        "tiger".to_string(),
        listener.clone(),
    );

    // Smart paired double quotes `“` then `”`.
    let q1 = core.press(PressKey::Char { ch: "\"".into(), shifted: true }, KeySource::Touch);
    let q2 = core.press(PressKey::Char { ch: "\"".into(), shifted: true }, KeySource::Touch);
    assert_eq!(committed_text(&q1), "“");
    assert_eq!(committed_text(&q2), "”");

    // `3.14` passthrough numeric exemption: literal `3` then `.` stays ASCII `.` (not `。`).
    let lit3 = core.press_literal("3".to_string());
    assert!(!lit3.consumed);
    let dot = core.press(PressKey::Char { ch: ".".into(), shifted: false }, KeySource::Touch);
    assert_eq!(committed_text(&dot), ".");

    // Toggle Simplified -> Traditional.
    core.run_command(EngineCommand::ToggleS2t);
    assert!(listener.last_status().unwrap().s2t_enabled);
    let _ = type_touch(&core, "wfjg");
    assert_eq!(core.candidates(0, 5).items[0], "寫個");
    let _ = core.key_down(0x1B, 0); // Escape clears preedit
    core.run_command(EngineCommand::ToggleS2t);
    assert!(!listener.last_status().unwrap().s2t_enabled);

    // Toggle Chinese -> English mode.
    core.run_command(EngineCommand::English);
    let en_status = listener.last_status().unwrap();
    assert!(!en_status.chinese_mode && en_status.latin_input && en_status.icon_label == "英");
    let en_key = core.press(PressKey::Char { ch: "a".into(), shifted: false }, KeySource::Touch);
    assert!(!en_key.consumed, "English mode passes ASCII keys through");

    // Back to Tiger Chinese mode.
    core.run_command(EngineCommand::SelectSchema { index: 0 });
    assert!(listener.last_status().unwrap().chinese_mode);

    // Password / secure-input mode passes everything through without composing.
    core.set_password_mode(true);
    let pw_status = listener.last_status().unwrap();
    assert!(pw_status.latin_input);
    let pw_key = core.press(PressKey::Char { ch: "w".into(), shifted: false }, KeySource::Touch);
    assert!(!pw_key.consumed);
    assert_eq!(core.candidates(0, 5).total, 0);
    core.set_password_mode(false);

    // Incognito learning suspension disables learning without breaking decoding.
    core.set_learning_suspended(true);
    let _ = type_touch(&core, "wfjg");
    assert_eq!(core.candidates(0, 5).items[0], "写个");
    let _ = core.key_down(0x1B, 0);
    core.set_learning_suspended(false);
}

#[test]
fn test_multi_char_backspace_undo_habit_forgetting_and_developer_pack() {
    let ws = TempWorkspace::new("habits_packs");
    // Seed a mini dictionary + developer pack so the test is deterministic and fast.
    ws.write_data(
        "engine/tigress.dict.yaml",
        b"...\n\xe6\x9c\xa8\t2000000\taa\n\xe5\xbe\xae\t2000000\tbb\n\xe9\x9f\xb3\t2000000\tcc\n\xe6\x9e\x97\t400000\taa\n\xe5\xbe\xbd\t300000\tbb\n\xe5\x9b\xa0\t400000\tcc\n\xe6\x88\x91\t2302420\tt\ttu\n\xe7\x94\xa8\t607554\tty\n\xe5\x86\x99\t109315\twf\n",
    );
    ws.write_data("engine/en_lexicon.tsv", b"rust\trust\t-7.6\t1\n");
    ws.write_data(
        "engine/zh_lm.tsv",
        b"U\t\xe6\x9c\xa8\t-4.2\nU\t\xe5\xbe\xae\t-4.2\nU\t\xe9\x9f\xb3\t-4.2\nB\t\xe6\x9c\xa8\xe5\xbe\xae\t-1.5\nB\t\xe5\xbe\xae\xe9\x9f\xb3\t-1.5\nU\t\xe6\x9e\x97\t-5.0\nU\t\xe5\xbe\xbd\t-5.2\nU\t\xe5\x9b\xa0\t-5.0\nB\t\xe6\x9e\x97\xe5\xbe\xbd\t-2.2\nB\t\xe5\xbe\xbd\xe5\x9b\xa0\t-2.2\nU\t\xe6\x88\x91\t-4.7\nU\t\xe7\x94\xa8\t-5.9\nU\t\xe5\x86\x99\t-7.3\n",
    );
    ws.write_data(
        "engine/packs/developer/manifest.json",
        br#"{"id":"developer","name":"Developer Pack","description":"Dev terms","version":"1.0.0","en_lexicon":"en.tsv"}"#,
    );
    ws.write_data(
        "engine/packs/developer/en.tsv",
        b"kubectl\tkubectl\t-7.0\t1\nredis\tRedis\t-6.8\t1\n",
    );

    let listener = MockListener::new();
    let core = WindCore::new(
        ws.data_dir.to_string_lossy().into_owned(),
        ws.user_dir.to_string_lossy().into_owned(),
        ws.local_dir.to_string_lossy().into_owned(),
        "tiger".to_string(),
        listener.clone(),
    );

    // 1. Multi-char idle Backspace undo reverts a freshly learned habit even when Android
    // echoes `set_preceding_text` after commit.
    let _ = type_touch(&core, "aabbcc");
    let win = core.candidates(0, 16);
    assert_eq!(win.items[0], "木微音");
    let lin_idx = win
        .items
        .iter()
        .position(|s| s == "林徽因")
        .expect("林徽因 candidate");
    let sel = core.select_candidate(lin_idx as u32);
    assert_eq!(committed_text(&sel), "林徽因");
    // Simulate Android `onUpdateSelection` echoing the committed text!
    core.set_preceding_text("林徽因".to_string());
    // Idle Backspace reverts the newly learned habit (key passes through to host editor).
    let bs = core.press(PressKey::Backspace, KeySource::Touch);
    assert!(!bs.consumed);
    let _ = core.press(PressKey::Backspace, KeySource::Touch);
    let _ = core.press(PressKey::Backspace, KeySource::Touch);
    // Retyping `aabbcc` should still rank `木微音` #1 because learning was undone.
    let _ = type_touch(&core, "aabbcc");
    assert_eq!(core.candidates(0, 5).items[0], "木微音");

    // 2. Select `林徽因` again (keep it learned), switch to a fresh field so Cache-LM doesn't mask
    // persistent UserStore forgetting, then forget it via candidate long-press menu!
    let lin_idx2 = core
        .candidates(0, 16)
        .items
        .iter()
        .position(|s| s == "林徽因")
        .unwrap();
    let _ = core.select_candidate(lin_idx2 as u32);
    core.set_preceding_text(String::new());
    let _ = type_touch(&core, "aabbcc");
    assert_eq!(core.candidates(0, 5).items[0], "林徽因");
    let menu = core.candidate_menu(0);
    assert!(menu.iter().any(|m| m.action == "delete"));
    assert!(core.candidate_menu_run(0, "delete".to_string()));
    assert_eq!(core.candidates(0, 5).items[0], "木微音");
    let _ = core.key_down(0x1B, 0);

    // 3. Domain pack toggling (`developer`): disabled by default, enabled via `set_schema_dict_enabled`.
    let packs = core.schema_dicts("tiger".to_string());
    assert_eq!(packs.len(), 1);
    assert_eq!(packs[0].id, "developer");
    assert!(!packs[0].enabled);

    let _ = type_touch(&core, "kubectl");
    assert_ne!(core.candidates(0, 5).items.first().map(String::as_str), Some("kubectl"));
    let _ = core.key_down(0x1B, 0);

    core.set_schema_dict_enabled("tiger".to_string(), "developer".to_string(), true)
        .unwrap();
    assert!(core.schema_dicts("tiger".to_string())[0].enabled);
    let _ = type_touch(&core, "kubectl");
    assert_eq!(core.candidates(0, 5).items[0], "kubectl");
    let _ = core.key_down(0x1B, 0);

    // Toggle pack off again -> clean core behavior restored.
    core.set_schema_dict_enabled("tiger".to_string(), "developer".to_string(), false)
        .unwrap();
    assert!(!core.schema_dicts("tiger".to_string())[0].enabled);

    // 4. Config registry & config_set roundtrip.
    assert!(core.config_registry().iter().any(|f| f.key == "tiger.pangu_spacing"));
    core.config_set("tiger.pangu_spacing".to_string(), ConfigValue::Bool { v: false })
        .unwrap();
    assert!(core.config_snapshot().contains("pangu_spacing = false"));
}

#[test]
fn test_scheme_a_semicolon_commit_reverse_lookup_verbatim_capspan_quicksymbol_and_stats() {
    let data_dir = real_repo_data_dir();
    let ws = TempWorkspace::new("scheme_a");
    let listener = MockListener::new();
    let core = WindCore::new(
        data_dir.to_string_lossy().into_owned(),
        ws.user_dir.to_string_lossy().into_owned(),
        ws.local_dir.to_string_lossy().into_owned(),
        "tiger".to_string(),
        listener.clone(),
    );

    // 1. Mid-sentence `;` commits `#1` and appends Chinese semicolon `；`.
    let _ = type_touch(&core, "jr");
    assert_eq!(core.candidates(0, 5).items[0], "人");
    let semi_res = core.press(PressKey::Char { ch: ";".into(), shifted: false }, KeySource::Touch);
    assert_eq!(committed_text(&semi_res), "人；");
    assert_eq!(composition_text(&semi_res), None);

    // 2. Verbatim capsule `'go'` and uppercase CapSpan `MyRpc` mixed with Tiger codes.
    let open_verb = type_touch(&core, "'");
    assert_eq!(composition_text(&open_verb).as_deref(), Some("'"));
    assert_eq!(listener.last_candidate_update().unwrap().preedit, "'");
    let verb_go = type_touch(&core, "go'");
    assert_eq!(composition_text(&verb_go).as_deref(), Some("go"));
    assert_eq!(listener.last_candidate_update().unwrap().preedit, "go");
    let _ = core.key_down(0x1B, 0);

    let _ = type_touch(&core, "wfjg'go'vzhssmgtyMyRpc'uibdk");
    assert_eq!(core.candidates(0, 5).items[0], "写个 go 服务调用 MyRpc 接口");
    let c = core.press(PressKey::Space, KeySource::Touch);
    assert_eq!(committed_text(&c), "写个 go 服务调用 MyRpc 接口");

    // 3. Pinyin reverse lookup `` `hu `` emits raw ASCII preedit/composition (not WYSIWYG or badges).
    let open_py = type_touch(&core, "`");
    assert_eq!(composition_text(&open_py).as_deref(), Some("`"));
    assert_eq!(listener.last_candidate_update().unwrap().preedit, "`");
    let py_res = type_touch(&core, "hu");
    assert_eq!(composition_text(&py_res).as_deref(), Some("`hu"));
    assert_eq!(listener.last_candidate_update().unwrap().preedit, "`hu");
    let py_win = core.candidates_with_comments(0, 10);
    assert!(py_win.total > 0);
    assert_eq!(py_win.comments.len(), py_win.items.len());
    let tooltip = core.candidate_tooltip(0);
    assert!(!tooltip.is_empty(), "candidate tooltip should show Tiger codes / roots");
    let _ = core.key_down(0x1B, 0);

    // 4. Quick symbol `/rq` returns date candidates with raw `/rq` preedit.
    let sym_res = type_touch(&core, "/rq");
    assert_eq!(composition_text(&sym_res).as_deref(), Some("/rq"));
    assert_eq!(listener.last_candidate_update().unwrap().preedit, "/rq");
    let sym_win = core.candidates(0, 10);
    assert!(sym_win.total > 0, "/rq should produce quick-symbol candidates");
    let _ = core.key_down(0x1B, 0);

    // 5. Local typing stats recorded the committed mixed sentence.
    let stats = core.stats_summary().expect("local stats summary");
    assert!(stats.total_chars > 0 && stats.today_chinese > 0 && stats.today_english > 0);
}

#[test]
fn test_direct_boot_locked_then_mount_user_dir_preserves_mode_and_persists_habits() {
    let ws = TempWorkspace::new("direct_boot");
    ws.write_data(
        "engine/tigress.dict.yaml",
        b"...\n\xe6\x9c\xa8\t2000000\taa\n\xe5\xbe\xae\t2000000\tbb\n\xe9\x9f\xb3\t2000000\tcc\n\xe6\x9e\x97\t400000\taa\n\xe5\xbe\xbd\t300000\tbb\n\xe5\x9b\xa0\t300000\tcc\n",
    );
    ws.write_data("engine/en_lexicon.tsv", b"rust\trust\t-7.6\t1\n");
    ws.write_data(
        "engine/zh_lm.tsv",
        b"U\t\xe6\x9c\xa8\t-4.2\nU\t\xe5\xbe\xae\t-4.2\nU\t\xe9\x9f\xb3\t-4.2\nB\t\xe6\x9c\xa8\xe5\xbe\xae\t-1.5\nB\t\xe5\xbe\xae\xe9\x9f\xb3\t-1.5\nU\t\xe6\x9e\x97\t-5.0\nU\t\xe5\xbe\xbd\t-5.2\nU\t\xe5\x9b\xa0\t-5.0\nB\t\xe6\x9e\x97\xe5\xbe\xbd\t-2.2\nB\t\xe5\xbe\xbd\xe5\x9b\xa0\t-2.2\n",
    );

    // Pre-populate persistent config.json in ws.user_dir by persisting a modified config first.
    {
        let seed_listener = MockListener::new();
        let seed = WindCore::new(
            ws.data_dir.to_string_lossy().into_owned(),
            ws.user_dir.to_string_lossy().into_owned(),
            ws.local_dir.to_string_lossy().into_owned(),
            "tiger".to_string(),
            seed_listener,
        );
        seed.config_set(
            "tiger.pangu_spacing".to_string(),
            ConfigValue::Bool { v: false },
        )
        .unwrap();
    }

    // 1. Start in Direct Boot locked state (`user_root == ""`): full engine works in-memory,
    // zero CE writes attempted.
    let listener = MockListener::new();
    let core = WindCore::new(
        ws.data_dir.to_string_lossy().into_owned(),
        String::new(),
        ws.local_dir.to_string_lossy().into_owned(),
        "tiger".to_string(),
        listener.clone(),
    );
    assert!(!core.is_fallback_engine());
    assert!(core.current_status().chinese_mode);
    let _ = type_touch(&core, "aabbcc");
    assert_eq!(core.candidates(0, 5).items[0], "木微音");
    let commit = core.press(PressKey::Space, KeySource::Touch);
    assert_eq!(committed_text(&commit), "木微音");

    // Switch to English mode before user unlock to verify mount_user_dir preserves active mode.
    core.run_command(EngineCommand::English);
    assert!(!core.current_status().chinese_mode);

    // 2. Unlock arrives -> mount persistent CE user_dir.
    core.mount_user_dir(ws.user_dir.to_string_lossy().into_owned())
        .expect("mount_user_dir should succeed");
    assert!(!core.is_fallback_engine());
    // Active English mode preserved across host swap!
    assert!(!core.current_status().chinese_mode);
    // Persisted config.json from CE user_dir was loaded!
    assert_eq!(
        core.config_get("tiger.pangu_spacing".to_string()).as_deref(),
        Some("false")
    );
    // Pre-unlock typing stats merged and persisted to stats.json!
    assert!(core.stats_summary().unwrap().total_chars >= 3);
    assert!(ws.user_dir.join("stats.json").is_file());

    // Switch back to Tiger mode, learn `林徽因`, and verify it persists in CE user_habits.db.
    core.run_command(EngineCommand::SelectSchema { index: 0 });
    assert!(core.current_status().chinese_mode);
    let _ = type_touch(&core, "aabbcc");
    let lin_idx = core
        .candidates(0, 16)
        .items
        .iter()
        .position(|s| s == "林徽因")
        .expect("林徽因 candidate");
    let _ = core.select_candidate(lin_idx as u32);
    core.focus_lost();
    assert!(ws.user_dir.join("user_habits.db").is_file());

    // Verify monotonic event sequence across hide/status callbacks.
    assert!(listener.last_hide_seq().unwrap_or(0) > 0);
    let cur = core.current_status();
    assert!(cur.seq > 0);
}

#[test]
fn test_soft_keyboard_capspan_and_touch_literal_digits() {
    let data_dir = real_repo_data_dir();
    let ws = TempWorkspace::new("capspan_digits");
    let listener = MockListener::new();
    let core = WindCore::new(
        data_dir.to_string_lossy().into_owned(),
        ws.user_dir.to_string_lossy().into_owned(),
        ws.local_dir.to_string_lossy().into_owned(),
        "tiger".to_string(),
        listener.clone(),
    );

    // 1. Soft keyboard Shift must NOT be hijacked into an apostrophe separator.
    assert_eq!(core.separator_key(), None);

    // 2. Inline CamelCase CapSpan (`MyRpc`, `wfjgGitHub`) via soft-keyboard shifted letters.
    let _ = type_touch(&core, "MyRpc");
    assert_eq!(core.candidates(0, 5).items[0], "MyRpc");
    let c1 = core.press(PressKey::Space, KeySource::Touch);
    assert_eq!(committed_text(&c1), "MyRpc");

    let _ = type_touch(&core, "wfjgGitHub");
    let cand = core.candidates(0, 5).items[0].clone();
    assert!(
        cand.contains("写个") && cand.contains("GitHub"),
        "expected mixed CapSpan candidate, got {cand}"
    );
    let _ = core.key_down(0x1B, 0);

    // 3. Touch digit `1` while composing commits `#1` candidate + literal `1` + notes passthrough.
    core.set_preceding_text(String::new());
    let _ = type_touch(&core, "wfjg");
    assert_eq!(core.candidates(0, 5).items[0], "写个");
    let d1 = core.press(
        PressKey::Char {
            ch: "1".to_string(),
            shifted: false,
        },
        KeySource::Touch,
    );
    assert!(d1.consumed);
    assert_eq!(committed_text(&d1), "写个1");
    assert_eq!(core.candidates(0, 5).total, 0);
    // Because `note_passthrough_char('1')` was called, `.` immediately after stays ASCII `.`.
    let dot = core.press(
        PressKey::Char {
            ch: ".".to_string(),
            shifted: false,
        },
        KeySource::Touch,
    );
    assert_eq!(committed_text(&dot), ".");

    // 4. Physical keyboard digit `2` while composing still selects candidate #2.
    let _ = type_touch(&core, "wfjg");
    let second = core.candidates(0, 5).items[1].clone();
    let phys2 = core.press(
        PressKey::Char {
            ch: "2".to_string(),
            shifted: false,
        },
        KeySource::Physical,
    );
    assert!(phys2.consumed);
    assert_eq!(committed_text(&phys2), second);
}

#[test]
fn test_long_commit_32char_preceding_echo_preserves_cache_lm_quotes_and_pending_retype() {
    let ws = TempWorkspace::new("preceding_echo");
    ws.write_data(
        "engine/tigress.dict.yaml",
        b"...\n\xe6\x9c\xa8\t2000000\taa\n\xe5\xbe\xae\t2000000\tbb\n\xe9\x9f\xb3\t2000000\tcc\n\xe6\x9e\x97\t400000\taa\n\xe5\xbe\xbd\t300000\tbb\n\xe5\x9b\xa0\t300000\tcc\n\xe5\xa4\xa9\t2000000\tdd\n\xe6\xb0\x94\t2000000\tee\n",
    );
    ws.write_data("engine/en_lexicon.tsv", b"rust\trust\t-7.6\t1\n");
    ws.write_data(
        "engine/zh_lm.tsv",
        b"U\t\xe6\x9c\xa8\t-4.2\nU\t\xe5\xbe\xae\t-4.2\nU\t\xe9\x9f\xb3\t-4.2\nB\t\xe6\x9c\xa8\xe5\xbe\xae\t-1.5\nB\t\xe5\xbe\xae\xe9\x9f\xb3\t-1.5\nU\t\xe6\x9e\x97\t-5.0\nU\t\xe5\xbe\xbd\t-5.2\nU\t\xe5\x9b\xa0\t-5.0\nB\t\xe6\x9e\x97\xe5\xbe\xbd\t-2.2\nB\t\xe5\xbe\xbd\xe5\x9b\xa0\t-2.2\nU\t\xe5\xa4\xa9\t-4.0\nU\t\xe6\xb0\x94\t-4.0\nB\t\xe5\xa4\xa9\xe6\xb0\x94\t-1.2\n",
    );
    let listener = MockListener::new();
    let core = WindCore::new(
        ws.data_dir.to_string_lossy().into_owned(),
        ws.user_dir.to_string_lossy().into_owned(),
        ws.local_dir.to_string_lossy().into_owned(),
        "tiger".to_string(),
        listener.clone(),
    );

    // 1. Open double quote `“`.
    let open_q = core.press(
        PressKey::Char {
            ch: "\"".into(),
            shifted: true,
        },
        KeySource::Touch,
    );
    assert_eq!(committed_text(&open_q), "“");

    // 2. Commit >50 chars: start with 25× `天气` (50 chars) so `“` is >50 chars back,
    //    then select `林徽因` (non-top1) so `pending_retype` is armed.
    let mut doc = String::from("“");
    for _ in 0..25 {
        let _ = type_touch(&core, "ddee");
        let c = core.press(PressKey::Space, KeySource::Touch);
        doc.push_str(&committed_text(&c));
    }
    let _ = type_touch(&core, "aabbcc");
    let lin_idx = core
        .candidates(0, 16)
        .items
        .iter()
        .position(|s| s == "林徽因")
        .expect("林徽因 candidate");
    let c_lin = core.select_candidate(lin_idx as u32);
    assert_eq!(committed_text(&c_lin), "林徽因");
    doc.push_str("林徽因");
    assert!(doc.chars().count() > 50);

    // 3. Simulate an editor echoing only the trailing 32 chars (which does NOT contain `“`).
    let tail32: String = doc
        .chars()
        .rev()
        .take(32)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    assert!(!tail32.contains('“'));
    core.set_preceding_text(tail32);

    // 4. Verify `pending_retype` survived the 32-char echo: 3 idle Backspaces revert `林徽因` habit!
    for _ in 0..3 {
        let bs = core.press(PressKey::Backspace, KeySource::Touch);
        assert!(!bs.consumed);
    }
    // Verify `“` open-quote parity survived >50 chars + 32-char echo: next `"` closes with `”`!
    let close_q = core.press(
        PressKey::Char {
            ch: "\"".into(),
            shifted: true,
        },
        KeySource::Touch,
    );
    assert_eq!(committed_text(&close_q), "”");

    // Verify `林徽因` habit was reverted by the preserved `pending_retype`.
    core.set_preceding_text(String::new());
    let _ = type_touch(&core, "aabbcc");
    assert_eq!(core.candidates(0, 5).items[0], "木微音");
}

#[test]
fn test_multipage_pinyin_homophones_and_non_destructive_page_next() {
    let data_dir = real_repo_data_dir();
    let ws = TempWorkspace::new("multipage");
    let listener = MockListener::new();
    let core = WindCore::new(
        data_dir.to_string_lossy().into_owned(),
        ws.user_dir.to_string_lossy().into_owned(),
        ws.local_dir.to_string_lossy().into_owned(),
        "tiger".to_string(),
        listener.clone(),
    );

    // Pinyin reverse lookup `` `yi `` has >48 homophones.
    let _ = type_touch(&core, "`yi");
    let win_before = core.candidates(0, 128);
    assert!(
        win_before.total > 48,
        "expected >48 Pinyin homophones for `yi, got {}",
        win_before.total
    );
    assert_eq!(win_before.selected, 0);

    // PageNext (`VK_NEXT` = 0x22) steps selection to page 2 without truncating `all_candidates`!
    let pnext = core.key_down(0x22, 0);
    assert!(pnext.consumed);
    let win_after = core.candidates(0, 128);
    assert_eq!(
        win_after.total, win_before.total,
        "PageNext must preserve total candidate count"
    );
    assert_eq!(win_after.selected, 12);
    let expected_item = win_after.items[12].clone();

    // Space commits the highlighted page-2 item cleanly (proving Session.page_index stayed 0).
    let commit = core.press(PressKey::Space, KeySource::Physical);
    assert_eq!(committed_text(&commit), expected_item);
}

#[test]
fn test_tiger_schema_settings_config_get_and_lightweight_reload() {
    let data_dir = real_repo_data_dir();
    let ws = TempWorkspace::new("settings_reload");
    let listener = MockListener::new();
    let core = WindCore::new(
        data_dir.to_string_lossy().into_owned(),
        ws.user_dir.to_string_lossy().into_owned(),
        ws.local_dir.to_string_lossy().into_owned(),
        "tiger".to_string(),
        listener.clone(),
    );

    // Tiger schema reports `engine_type = "tiger"` and non-empty Tiger settings.
    let info = core.schema_settings("tiger".to_string()).unwrap();
    assert_eq!(info.engine_type, "tiger");
    assert_eq!(info.items.len(), 6);

    // `debug.log_level` roundtrips via `config_set` + `config_get` + `ReloadConfig`.
    assert_eq!(
        core.config_get("debug.log_level".to_string()).as_deref(),
        Some("warn")
    );
    core.config_set(
        "debug.log_level".to_string(),
        ConfigValue::Str {
            v: "debug".to_string(),
        },
    )
    .unwrap();
    assert_eq!(
        core.config_get("debug.log_level".to_string()).as_deref(),
        Some("debug")
    );
    core.run_command(EngineCommand::ReloadConfig);
    assert_eq!(
        core.config_get("debug.log_level".to_string()).as_deref(),
        Some("debug")
    );
    assert!(ws.user_dir.join("mobile_engine_prefs.json").is_file());
}

#[test]
fn test_mohu_zrm_schema_switch_persistence_tooltip_and_scoped_user_words() {
    let data_dir = real_repo_data_dir();
    assert!(data_dir.join("mohu_zrm.dict.yaml").is_file());
    let ws = TempWorkspace::new("mohu_zrm");
    let listener = MockListener::new();
    let core = WindCore::new(
        data_dir.to_string_lossy().into_owned(),
        ws.user_dir.to_string_lossy().into_owned(),
        ws.local_dir.to_string_lossy().into_owned(),
        "tiger".to_string(),
        listener.clone(),
    );

    // 1. Both schemas + English are advertised with distinct icons.
    let schemas = core.schemas();
    assert_eq!(schemas.len(), 3);
    assert_eq!(schemas[0].id, "tiger");
    assert!(schemas[0].active);
    assert_eq!(schemas[1].id, "mohu_zrm");
    assert_eq!(schemas[1].icon_label, "魔");
    assert!(!schemas[1].active);
    assert_eq!(schemas[2].id, "english");
    let installed = core.installed_schemas();
    assert_eq!(
        installed.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(),
        vec!["tiger", "mohu_zrm", "english"]
    );

    // 2. Switch to MohuZrm (index 1) -> status badge turns "魔", decodes ZRM double-pinyin.
    core.run_command(EngineCommand::SelectSchema { index: 1 });
    let st_mohu = listener.last_status().expect("status after SelectSchema(1)");
    assert!(st_mohu.chinese_mode && !st_mohu.latin_input && st_mohu.icon_label == "魔");
    assert_eq!(
        core.config_get("tiger.input_scheme".to_string()).as_deref(),
        Some("mohu_zrm")
    );

    let _ = type_touch(&core, "ni");
    let cands = core.candidates(0, 10);
    assert_eq!(cands.items[0], "你");
    let tooltip = core.candidate_tooltip(0);
    assert!(
        tooltip.iter().any(|s| s.title.as_deref() == Some("魔虎编码")),
        "expected MohuZrm tooltip title, got {tooltip:?}"
    );
    let commit = core.press(PressKey::Space, KeySource::Touch);
    assert_eq!(committed_text(&commit), "你");

    // 3. MohuZrm schema settings, packs, dict stats, and scheme-scoped user words.
    let mohu_settings = core.schema_settings("mohu_zrm".to_string()).unwrap();
    assert_eq!(mohu_settings.engine_type, "tiger");
    assert_eq!(mohu_settings.items.len(), 6);
    assert!(!core.schema_dicts("mohu_zrm".to_string()).is_empty());
    let stats_json = core.dict_stats("mohu_zrm".to_string(), 10, false).unwrap();
    assert!(stats_json.contains("魔虎·自然码"));

    core.user_word_add("mohu_zrm".to_string(), "zz".to_string(), "魔虎测试".to_string())
        .unwrap();
    let mohu_words = core.user_words("mohu_zrm".to_string(), String::new(), 0, 20);
    assert!(mohu_words.items.iter().any(|w| w.code == "zz" && w.text == "魔虎测试"));
    let tiger_words = core.user_words("tiger".to_string(), String::new(), 0, 20);
    assert!(
        !tiger_words.items.iter().any(|w| w.text == "魔虎测试"),
        "MohuZrm custom phrase must stay isolated from Tiger user_words"
    );
    core.user_word_remove("mohu_zrm".to_string(), "zz".to_string(), "魔虎测试".to_string())
        .unwrap();

    // 4. Switch to English (index 2) and verify latin mode, then back to MohuZrm.
    core.run_command(EngineCommand::SelectSchema { index: 2 });
    let st_en = listener.last_status().unwrap();
    assert!(!st_en.chinese_mode && st_en.latin_input && st_en.icon_label == "英");
    core.run_command(EngineCommand::SelectSchema { index: 1 });
    assert_eq!(listener.last_status().unwrap().icon_label, "魔");
    drop(core);

    // 5. Persisted `mohu_zrm` survives cold restart even when RustSession passes default `"tiger"`.
    let listener2 = MockListener::new();
    let core2 = WindCore::new(
        data_dir.to_string_lossy().into_owned(),
        ws.user_dir.to_string_lossy().into_owned(),
        ws.local_dir.to_string_lossy().into_owned(),
        "tiger".to_string(),
        listener2.clone(),
    );
    assert_eq!(listener2.last_status().unwrap().icon_label, "魔");
    assert_eq!(
        core2.config_get("tiger.input_scheme".to_string()).as_deref(),
        Some("mohu_zrm")
    );

    // 5b. MohuZrm quick phrases (`cx -> 操作系统`, `g -> #2 感觉`) and strict isolation (`b` != `如果`, `geli` != `合理`).
    let _ = type_touch(&core2, "cx");
    assert_eq!(core2.candidates(0, 5).items[1], "操作系统");
    let _ = core2.press(PressKey::Enter, KeySource::Touch);
    let _ = type_touch(&core2, "b");
    assert_eq!(core2.candidates(0, 5).items[0], "不");
    let _ = core2.press(PressKey::Enter, KeySource::Touch);
    let _ = type_touch(&core2, "geli");
    assert!(core2.candidates(0, 10).items.iter().all(|s| s != "合理"));
    let _ = core2.press(PressKey::Enter, KeySource::Touch);

    // 6. Switch back to Tiger via SelectSchema(0) -> badge returns "虎", `jx` -> `你`, `b` -> `如果`.
    core2.run_command(EngineCommand::SelectSchema { index: 0 });
    assert_eq!(listener2.last_status().unwrap().icon_label, "虎");
    let _ = type_touch(&core2, "b");
    assert_eq!(core2.candidates(0, 5).items[0], "如果");
    let _ = core2.press(PressKey::Enter, KeySource::Touch);
    let _ = type_touch(&core2, "jx");
    assert_eq!(core2.candidates(0, 5).items[0], "你");
}

#[test]
fn test_mohu_zrm_user_word_remove_phrase_remove_clear_isolation_and_real_dict_stats() {
    let ws = TempWorkspace::new("mohu_isolation");
    // Tiger has 2 chars / 2 codes; MohuZrm has 3 chars / 4 codes so dict_stats counts differ.
    ws.write_data(
        "engine/tigress.dict.yaml",
        "...\n甲\t200000\taa\n乙\t80000\taa\n".as_bytes(),
    );
    ws.write_data(
        "engine/mohu_zrm.dict.yaml",
        "...\n甲\t200000\taa\n乙\t80000\taa\n丙\t60000\tbb\n丙\t60000\tbbcd\n".as_bytes(),
    );
    ws.write_data("engine/en_lexicon.tsv", b"rust\trust\t-5.0\t1\n");
    ws.write_data("engine/zh_lm.tsv", "U\t甲\t-4.0\nU\t乙\t-4.5\nU\t丙\t-4.8\n".as_bytes());

    let listener = MockListener::new();
    let core = WindCore::new(
        ws.data_dir.to_string_lossy().into_owned(),
        ws.user_dir.to_string_lossy().into_owned(),
        ws.local_dir.to_string_lossy().into_owned(),
        "tiger".to_string(),
        listener.clone(),
    );

    // 1. dict_stats reports actual per-scheme char & entry counts.
    let tiger_stats: serde_json::Value =
        serde_json::from_str(&core.dict_stats("tiger".to_string(), 10, false).unwrap()).unwrap();
    let mohu_stats: serde_json::Value =
        serde_json::from_str(&core.dict_stats("mohu_zrm".to_string(), 10, false).unwrap()).unwrap();
    assert_eq!(tiger_stats["uniqueChars"].as_u64(), Some(2));
    assert_eq!(tiger_stats["layers"][0]["entries"].as_u64(), Some(2));
    assert_eq!(mohu_stats["uniqueChars"].as_u64(), Some(3));
    assert_eq!(mohu_stats["layers"][0]["entries"].as_u64(), Some(4));

    // 2. Seed habits in both schemes on `aa` -> `乙`, Tiger phrase `("aa", "乙")`,
    // MohuZrm phrase `("cc", "魔虎词")`, and global macro `("/g", "全局宏")`.
    let _ = type_touch(&core, "aa");
    let idx_t = core.candidates(0, 10).items.iter().position(|s| s == "乙").unwrap();
    let _ = core.select_candidate(idx_t as u32);

    core.run_command(EngineCommand::SelectSchema { index: 1 }); // MohuZrm
    let _ = type_touch(&core, "aa");
    let idx_m = core.candidates(0, 10).items.iter().position(|s| s == "乙").unwrap();
    let _ = core.select_candidate(idx_m as u32);

    core.user_word_add("tiger".to_string(), "aa".to_string(), "乙".to_string())
        .unwrap();
    core.user_word_add("mohu_zrm".to_string(), "cc".to_string(), "魔虎词".to_string())
        .unwrap();
    core.user_word_add("tiger".to_string(), "/g".to_string(), "全局宏".to_string())
        .unwrap();

    // 3. `user_word_remove("mohu_zrm", "aa", "乙")` must NOT delete Tiger's `("aa", "乙")`
    // phrase AND MUST forget MohuZrm's habit on `"乙"` (leaving Tiger's habit intact).
    core.user_word_remove("mohu_zrm".to_string(), "aa".to_string(), "乙".to_string())
        .unwrap();
    assert!(
        core.phrases().iter().any(|p| p.code == "aa" && p.text == "乙"),
        "removing MohuZrm habit must not delete Tiger custom phrase with same raw code"
    );
    let mohu_after_rm = core.user_words("mohu_zrm".to_string(), String::new(), 0, 50);
    assert!(
        !mohu_after_rm.items.iter().any(|w| w.code == "aa" && w.text == "乙"),
        "MohuZrm habit on '乙' must be forgotten"
    );

    // 4. `user_word_remove("tiger", "cc", "魔虎词")` must NOT touch MohuZrm's phrase.
    core.user_word_remove("tiger".to_string(), "cc".to_string(), "魔虎词".to_string())
        .unwrap();
    assert!(
        core.phrases()
            .iter()
            .any(|p| p.code == "mohu_zrm:cc" && p.text == "魔虎词")
    );

    // 5. `phrase_remove` exact-matches raw phrase code regardless of active scheme:
    // switch active scheme to Tiger, then remove `mohu_zrm:cc`.
    core.run_command(EngineCommand::SelectSchema { index: 0 }); // Tiger
    core.phrase_remove("mohu_zrm:cc".to_string(), "魔虎词".to_string())
        .unwrap();
    assert!(
        !core.phrases().iter().any(|p| p.code == "mohu_zrm:cc"),
        "phrase_remove must exact-match cross-scheme phrase regardless of active scheme"
    );

    // 6. `user_words_clear` is strictly per-scheme and preserves global `/` macros.
    core.user_word_add("mohu_zrm".to_string(), "dd".to_string(), "魔虎保留".to_string())
        .unwrap();
    let cleared_m = core.user_words_clear("mohu_zrm".to_string()).unwrap();
    assert!(cleared_m >= 1);
    assert!(!core.phrases().iter().any(|p| p.code == "mohu_zrm:dd"));
    assert!(core.phrases().iter().any(|p| p.code == "aa" && p.text == "乙"));
    assert!(core.phrases().iter().any(|p| p.code == "/g" && p.text == "全局宏"));

    core.user_word_add("mohu_zrm".to_string(), "ee".to_string(), "魔虎存活".to_string())
        .unwrap();
    let cleared_t = core.user_words_clear("tiger".to_string()).unwrap();
    assert!(cleared_t >= 1);
    assert!(!core.phrases().iter().any(|p| p.code == "aa" && p.text == "乙"));
    assert!(core.phrases().iter().any(|p| p.code == "mohu_zrm:ee" && p.text == "魔虎存活"));
    assert!(core.phrases().iter().any(|p| p.code == "/g" && p.text == "全局宏"));
}

#[test]
fn test_empty_preedit_tab_left_right_escape_strict_passthrough() {
    let data_dir = real_repo_data_dir();
    let ws = TempWorkspace::new("empty_passthrough");
    let listener = MockListener::new();
    let core = WindCore::new(
        data_dir.to_string_lossy().into_owned(),
        ws.user_dir.to_string_lossy().into_owned(),
        ws.local_dir.to_string_lossy().into_owned(),
        "tiger".to_string(),
        listener.clone(),
    );

    let assert_all_passthrough = |core: &WindCore, label: &str| {
        for source in [KeySource::Touch, KeySource::Physical] {
            for key in [
                PressKey::Tab,
                PressKey::ShiftTab,
                PressKey::Left,
                PressKey::Right,
                PressKey::ShiftLeft,
                PressKey::ShiftRight,
                PressKey::Escape,
            ] {
                let res = core.press(key.clone(), source);
                assert!(
                    !res.consumed && res.ops.is_empty(),
                    "{label}: empty preedit {key:?} ({source:?}) must pass through, got {res:?}"
                );
            }
        }
        // Raw VK_TAB (0x09), VK_LEFT (0x25), VK_RIGHT (0x27), VK_ESCAPE (0x1B) with & without Shift.
        for vk in [0x09u32, 0x25, 0x27, 0x1B] {
            for mods in [0u32, 0x01] {
                let res = core.key_down(vk, mods);
                assert!(
                    !res.consumed && res.ops.is_empty(),
                    "{label}: empty preedit key_down(0x{vk:02x}, mods={mods}) must pass through, got {res:?}"
                );
            }
        }
        for (name, res) in [
            ("trigger_amend", core.trigger_amend()),
            ("focus_amend_span", core.focus_amend_span(0)),
            ("exit_amend_capsule", core.exit_amend_capsule()),
            ("cancel_amend", core.cancel_amend()),
            ("clear_composition", core.clear_composition()),
        ] {
            assert!(
                !res.consumed && res.ops.is_empty(),
                "{label}: empty preedit {name} must be no-op, got {res:?}"
            );
        }
    };

    // 1. Tiger Chinese mode (idle).
    assert_all_passthrough(&core, "tiger");

    // 2. MohuZrm mode (idle).
    core.run_command(EngineCommand::SelectSchema { index: 1 });
    assert_all_passthrough(&core, "mohu_zrm");

    // 3. English mode (idle).
    core.run_command(EngineCommand::English);
    assert_all_passthrough(&core, "english");

    // 4. Password mode (idle).
    core.run_command(EngineCommand::SelectSchema { index: 0 });
    core.set_password_mode(true);
    assert_all_passthrough(&core, "password");
    core.set_password_mode(false);

    assert_eq!(listener.candidate_updates_count(), 0);
}

#[test]
fn test_smart_amend_teleportation_span_focus_capsule_exit_undo_and_learning_loop() {
    let ws = TempWorkspace::new("smart_amend_flow");
    // Deterministic 3-span vocabulary with 2-code + 3-code + 4-code entries for Smart Amend:
    //   aa: 木 (aax/aaxy, high freq) vs 林 (aas/aask, lower freq)
    //   bb: 微 (bbm/bbmn, high freq) vs 徽 (bbp/bbpq, lower freq)
    //   cc: 音 (ccz/cczr, high freq) vs 因 (cck/cckd, lower freq)
    //   dd: 好 (dd, continuation syllable)
    ws.write_data(
        "engine/tigress.dict.yaml",
        concat!(
            "...\n",
            "木\t2000000\taa\n木\t2000000\taax\n木\t2000000\taaxy\n",
            "林\t400000\taa\n林\t400000\taas\n林\t400000\taask\n",
            "微\t2000000\tbb\n微\t2000000\tbbm\n微\t2000000\tbbmn\n",
            "徽\t300000\tbb\n徽\t300000\tbbp\n徽\t300000\tbbpq\n",
            "音\t2000000\tcc\n音\t2000000\tccz\n音\t2000000\tcczr\n",
            "因\t400000\tcc\n因\t400000\tcck\n因\t400000\tcckd\n",
            "好\t2000000\tdd\n",
        )
        .as_bytes(),
    );
    ws.write_data("engine/en_lexicon.tsv", b"rust\trust\t-7.6\t1\n");
    ws.write_data(
        "engine/zh_lm.tsv",
        concat!(
            "U\t木\t-4.2\nU\t微\t-4.2\nU\t音\t-4.2\n",
            "B\t木微\t-1.5\nB\t微音\t-1.5\n",
            "U\t林\t-5.0\nU\t徽\t-5.2\nU\t因\t-5.0\n",
            "B\t林徽\t-2.2\nB\t徽因\t-2.2\n",
            "U\t好\t-4.0\nB\t音好\t-1.8\n",
        )
        .as_bytes(),
    );

    let listener = MockListener::new();
    let core = WindCore::new(
        ws.data_dir.to_string_lossy().into_owned(),
        ws.user_dir.to_string_lossy().into_owned(),
        ws.local_dir.to_string_lossy().into_owned(),
        "tiger".to_string(),
        listener.clone(),
    );

    // 1. Type `aabbcc` -> `#1` = "木微音", structured preedit_segments populated & `can_amend == true`.
    let _ = type_touch(&core, "aabbcc");
    assert_eq!(core.candidates(0, 5).items[0], "木微音");
    let u0 = listener.last_candidate_update().expect("initial update");
    assert_eq!(u0.amend_ui.phase, AmendPhase::Normal);
    assert!(u0.amend_ui.can_amend);
    assert!(!u0.amend_ui.digit_pins_only);
    assert_eq!(u0.preedit_segments.len(), 3);
    assert_eq!(u0.preedit_segments[0].surface, "木");
    assert_eq!(u0.preedit_segments[1].surface, "微");
    assert_eq!(u0.preedit_segments[2].surface, "音");

    // 2. Mobile "改字" chip (`trigger_amend` -> `SlotFocus`), direct span focus, 1 aux (`s`)
    //    filter + `exit_amend_capsule` (`✓` -> `Right`), `resume_next_surface`, & continuation (`dd`).
    let trig = core.trigger_amend();
    assert!(trig.consumed);
    let u_slot = listener.last_candidate_update().unwrap();
    assert_eq!(u_slot.amend_ui.phase, AmendPhase::SlotFocus);
    assert!(u_slot.amend_ui.digit_pins_only);
    assert!(!u_slot.amend_ui.editing_raw);
    assert!(!u_slot.amend_ui.focus_surface.is_empty());
    assert!(!u_slot.amend_ui.focus_raw_code.is_empty());

    // Focus span 0 (`木`, code `aa`) and apply 1-aux `s` -> filters to `林`.
    assert!(core.focus_amend_span(0).consumed);
    let aux1 = core.press(
        PressKey::Char {
            ch: "s".to_string(),
            shifted: false,
        },
        KeySource::Touch,
    );
    assert!(aux1.consumed);
    let u_aux1 = listener.last_candidate_update().unwrap();
    assert_eq!(u_aux1.amend_ui.phase, AmendPhase::SlotFocus);
    assert_eq!(u_aux1.amend_ui.aux_keys, "s");
    assert_eq!(u_aux1.amend_ui.focus_surface, "林");
    assert_eq!(u_aux1.amend_ui.focus_raw_code, "aa");
    assert_eq!(
        core.candidates(0, 5).items[0],
        "林",
        "1-aux 's' on span 0 should filter single-char SlotFocus candidates to '林'"
    );

    // Candidate menu during amend mode must suppress destructive habit/pin actions.
    let amend_menu = core.candidate_menu(0);
    assert!(
        amend_menu.iter().all(|m| m.action == "copy"),
        "amend-mode long-press menu should only offer safe copy, got {amend_menu:?}"
    );

    let exit = core.exit_amend_capsule();
    assert!(exit.consumed);
    let u_after_exit = listener.last_candidate_update().unwrap();
    assert_eq!(u_after_exit.amend_ui.phase, AmendPhase::Normal);
    assert_eq!(u_after_exit.amend_ui.pinned_count, 1);
    assert!(
        u_after_exit.amend_ui.resume_next_surface.is_some(),
        "pinning span 0 should arm hot-relay resume_next_surface"
    );
    assert_eq!(core.candidates(0, 5).items[0], "林徽因");

    // Continuation typing seamlessly appends to the pinned sentence (`林` stays pinned while
    // `dd` -> `好` triggers bigram `音好` during re-decoding).
    let _ = type_touch(&core, "dd");
    assert_eq!(core.candidates(0, 5).items[0], "林微音好");

    // `clear_composition()` clears preedit + amend patches in one step.
    let _ = core.trigger_amend();
    let cleared = core.clear_composition();
    assert!(cleared.consumed);
    assert_eq!(core.candidates(0, 5).total, 0);

    // 3. Direct span 0 + 2 aux (`s`, `k`) auto-pin -> `Normal` + single-step `Escape` undo (keeps preedit!).
    let _ = type_touch(&core, "aabbcc");
    assert!(core.focus_amend_span(0).consumed);
    assert!(
        core.press(
            PressKey::Char {
                ch: "s".to_string(),
                shifted: false,
            },
            KeySource::Physical,
        )
        .consumed
    );
    assert!(
        core.press(
            PressKey::Char {
                ch: "k".to_string(),
                shifted: false,
            },
            KeySource::Physical,
        )
        .consumed
    );
    let u_closed = listener.last_candidate_update().unwrap();
    assert_eq!(u_closed.amend_ui.phase, AmendPhase::Normal);
    assert_eq!(core.candidates(0, 5).items[0], "林徽因");

    // First Esc undoes the just-closed aux2 auto-pin patch without clearing composition!
    let esc_undo = core.press(PressKey::Escape, KeySource::Physical);
    assert!(esc_undo.consumed);
    assert_eq!(core.candidates(0, 5).items[0], "木微音");
    assert!(listener.last_candidate_update().unwrap().composing);

    // Second Esc in Normal clears composition cleanly.
    let esc_clear = core.press(PressKey::Escape, KeySource::Physical);
    assert!(esc_clear.consumed);
    assert_eq!(core.candidates(0, 5).total, 0);

    // 4. Touch direct segment focus (`focus_amend_span`), `ShiftTab`/`ShiftLeft`/`ShiftRight`
    //    navigation, `EditingRaw` via `Backspace`, `cancel_amend`, touch digit pin, and Space commit.
    let _ = type_touch(&core, "aabbcc");
    assert_eq!(core.candidates(0, 5).items[0], "木微音");

    assert!(core.focus_amend_span(1).consumed);
    let u_lock1 = listener.last_candidate_update().unwrap();
    assert_eq!(u_lock1.amend_ui.phase, AmendPhase::SlotFocus);
    assert_eq!(u_lock1.amend_ui.focus_span_index, Some(1));
    assert_eq!(u_lock1.amend_ui.focus_surface, "微");
    assert_eq!(u_lock1.amend_ui.focus_raw_code, "bb");
    assert_eq!(
        u_lock1.preedit_segments[1].focus_kind,
        PreeditFocusKind::SlotFocus
    );

    // `ShiftLeft` / `ShiftRight` / `ShiftTab` work cleanly while composing in `SlotFocus`.
    assert!(core.press(PressKey::ShiftLeft, KeySource::Physical).consumed);
    assert_eq!(
        listener.last_candidate_update().unwrap().amend_ui.phase,
        AmendPhase::SlotFocus
    );
    assert!(core.press(PressKey::ShiftTab, KeySource::Physical).consumed);
    assert_eq!(
        listener.last_candidate_update().unwrap().amend_ui.phase,
        AmendPhase::SlotFocus
    );

    // Jump directly to span 2, enter aux 'k', pop with Backspace -> back to clean SlotFocus,
    // press Backspace again -> enters `EditingRaw` (`PreeditFocusKind::EditingRaw`), then cancel.
    assert!(core.focus_amend_span(2).consumed);
    assert_eq!(
        listener.last_candidate_update().unwrap().amend_ui.focus_span_index,
        Some(2)
    );
    assert!(
        core.press(
            PressKey::Char {
                ch: "k".to_string(),
                shifted: false,
            },
            KeySource::Touch,
        )
        .consumed
    );
    assert_eq!(listener.last_candidate_update().unwrap().amend_ui.aux_keys, "k");
    assert!(core.press(PressKey::Backspace, KeySource::Touch).consumed);
    let u_after_pop_aux = listener.last_candidate_update().unwrap();
    assert_eq!(u_after_pop_aux.amend_ui.aux_keys, "");
    assert!(!u_after_pop_aux.amend_ui.editing_raw);

    // Backspace with empty aux enters isolated `EditingRaw` (`cc` -> `c`).
    assert!(core.press(PressKey::Backspace, KeySource::Touch).consumed);
    let u_editing_raw = listener.last_candidate_update().unwrap();
    assert_eq!(u_editing_raw.amend_ui.phase, AmendPhase::SlotFocus);
    assert!(u_editing_raw.amend_ui.editing_raw);
    assert_eq!(u_editing_raw.amend_ui.focus_raw_code, "c");
    assert_eq!(
        u_editing_raw.preedit_segments[2].focus_kind,
        PreeditFocusKind::EditingRaw
    );

    assert!(core.cancel_amend().consumed);
    assert_eq!(
        listener.last_candidate_update().unwrap().amend_ui.phase,
        AmendPhase::Normal
    );

    // Pin all spans via focus + touch digit/selection (pins without committing!), then commit.
    assert!(core.focus_amend_span(0).consumed);
    let lin_slot = core
        .candidates(0, 10)
        .items
        .iter()
        .position(|s| s == "林")
        .expect("林 in span-0 SlotFocus candidates");
    // Touch digit in amend mode pins the single character instead of committing!
    let digit_pin = core.press(
        PressKey::Char {
            ch: (lin_slot + 1).to_string(),
            shifted: false,
        },
        KeySource::Touch,
    );
    assert!(digit_pin.consumed);
    assert!(
        committed_text(&digit_pin).is_empty(),
        "digit in amend mode must pin only and never commit"
    );
    assert_eq!(core.candidates(0, 5).items[0], "林徽因");

    // Span 1 cascaded to "徽"; tapping span 1 offers alternative "微", and overwriting it
    // back to "徽" verifies in-place re-pinning on a pinned span without committing.
    assert!(core.focus_amend_span(1).consumed);
    let wei_idx = core
        .candidates(0, 10)
        .items
        .iter()
        .position(|s| s == "微")
        .expect("微 in span-1 SlotFocus alternatives when current surface is 徽");
    let pin_wei = core.select_candidate(wei_idx as u32);
    assert!(committed_text(&pin_wei).is_empty());

    assert!(core.focus_amend_span(1).consumed);
    let hui_idx = core
        .candidates(0, 10)
        .items
        .iter()
        .position(|s| s == "徽")
        .expect("徽 in span-1 SlotFocus alternatives after overriding to 微");
    let pin_hui = core.select_candidate(hui_idx as u32);
    assert!(committed_text(&pin_hui).is_empty());
    assert_eq!(core.candidates(0, 5).items[0], "林徽因");

    let final_commit = core.press(PressKey::Space, KeySource::Touch);
    assert_eq!(committed_text(&final_commit), "林徽因");

    // Verify Smart Amend learning loop wrote to UserStore (clear preceding text to isolate from Cache-LM).
    core.set_preceding_text(String::new());
    let _ = type_touch(&core, "aabbcc");
    assert_eq!(
        core.candidates(0, 5).items[0],
        "林徽因",
        "Smart Amend commit should reinforce amended sentence via UserStore learning loop"
    );
    let _ = core.clear_composition();

    // Verify `tiger.enable_smart_amend` and `tiger.enable_suspect_underline` config roundtrip.
    assert_eq!(
        core.config_get("tiger.enable_smart_amend".to_string()).as_deref(),
        Some("true")
    );
    core.config_set(
        "tiger.enable_smart_amend".to_string(),
        ConfigValue::Bool { v: false },
    )
    .unwrap();
    assert_eq!(
        core.config_get("tiger.enable_smart_amend".to_string()).as_deref(),
        Some("false")
    );
    assert!(core.config_snapshot().contains("enable_smart_amend = false"));
}

#[test]
fn test_poll_refined_unacked_continuation_zero_drop_ack_promotion_and_text_stable_select() {
    let ws = TempWorkspace::new("unacked_race");
    ws.write_data(
        "engine/tigress.dict.yaml",
        b"...\n\xe4\xba\xba\t2289348\tjr\n\xe4\xbb\x85\t92355\tjr\n\xe5\x86\x99\t109315\twf\n",
    );
    ws.write_data("engine/en_lexicon.tsv", b"rust\trust\t-7.6\t1\n");
    ws.write_data(
        "engine/zh_lm.tsv",
        b"U\t\xe4\xba\xba\t-4.7\nU\t\xe4\xbb\x85\t-6.0\nU\t\xe5\x86\x99\t-7.3\nB\t\xe5\x86\x99\xe4\xba\xba\t-2.0\nB\t\xe5\x86\x99\xe4\xbb\x85\t-2.4\n",
    );
    // Strong bias on '仅' flips Stage-1 ("写人", "写仅") -> Stage-2 ("写仅", "写人").
    let nn_bytes = build_synthetic_tgrnn03_bytes(&['写', '人', '仅'], &[('写', 0.0), ('人', 0.0), ('仅', 12.0)]);
    ws.write_data("engine/tiger-qwen3-tgrnn03-10l.tgrnn", &nn_bytes);

    let listener = MockListener::new();
    let core = WindCore::new(
        ws.data_dir.to_string_lossy().into_owned(),
        ws.user_dir.to_string_lossy().into_owned(),
        ws.local_dir.to_string_lossy().into_owned(),
        "tiger".to_string(),
        listener.clone(),
    );

    // Part A: Stage-2 arrives (`refined_needs_ack == true`), user types continuation keys WITHOUT
    // ack -> zero dropped keys, and delayed `ack_refined(stale_rev)` returns false!
    let base_seq_a = listener.last_candidate_seq();
    let _ = type_touch(&core, "wfjr");
    let target_rev_a = core.candidates(0, 1).revision;
    let unacked =
        listener.wait_for_refined_revision(base_seq_a, target_rev_a, Duration::from_secs(10));
    assert!(unacked.refined_needs_ack);
    // Unacked staged refinement must NOT mutate currently displayed Stage-1 list yet.
    assert_eq!(core.candidates(0, 5).items[0], "写人");

    // Continuation keys typed before Main Looper acks the refinement.
    let kw = core.press(
        PressKey::Char {
            ch: "w".to_string(),
            shifted: false,
        },
        KeySource::Touch,
    );
    let kf = core.press(
        PressKey::Char {
            ch: "f".to_string(),
            shifted: false,
        },
        KeySource::Touch,
    );
    assert!(kw.consumed && kf.consumed, "continuation keys must never be dropped");
    let after_cont = listener.last_candidate_update().unwrap();
    assert_eq!(after_cont.preedit.replace(' ', ""), "wfjrwf");
    // Delayed Main Looper ack for the superseded revision must be rejected.
    assert!(
        !core.ack_refined(unacked.revision),
        "stale revision ack must return false after continuation key"
    );
    let _ = core.clear_composition();

    // Part B: Proper `ack_refined` promotion + text-stable candidate selection across reorder.
    let base_seq_b = listener.last_candidate_seq();
    let _ = type_touch(&core, "wfjr");
    let s1_win = core.candidates(0, 5);
    assert_eq!(s1_win.items[0], "写人");
    assert_eq!(s1_win.items[1], "写仅");
    let s1_rev = s1_win.revision;
    let unacked2 = listener.wait_for_refined_revision(base_seq_b, s1_rev, Duration::from_secs(10));

    assert!(core.ack_refined(unacked2.revision));
    assert!(
        !core.ack_refined(unacked2.revision),
        "second ack for same revision must return false"
    );
    let s2_win = core.candidates(0, 5);
    assert_eq!(s2_win.items[0], "写仅");
    assert_eq!(s2_win.items[1], "写人");

    // Simulate finger pressed on "写仅" while it was at index 1 (Stage-1), lifting after Stage-2
    // moved "写仅" to index 0 (and "写人" moved to index 1): must still commit "写仅"!
    let stable_pick = core.select_candidate_matching(1, "写仅".to_string(), s1_rev, true);
    assert!(stable_pick.consumed);
    assert_eq!(
        committed_text(&stable_pick),
        "写仅",
        "text-stable selection must commit the tapped text despite Stage-2 reorder"
    );

    // Part C: Stale tap whose expected text disappeared is safely rejected without committing.
    let _ = type_touch(&core, "wfjr");
    let s_stale_rev = core.candidates(0, 5).revision;
    let rejected = core.select_candidate_matching(
        0,
        "已消失的旧词".to_string(),
        s_stale_rev.saturating_add(999),
        true,
    );
    assert!(rejected.consumed);
    assert!(
        rejected.ops.is_empty(),
        "disappeared candidate must not commit"
    );
    assert!(core.candidates(0, 5).total > 0);
    let _ = core.clear_composition();

    // Use a clean learning-suspended session for Parts D/E/F so neither Cache-LM nor UserStore
    // masks the deterministic Stage-1 ("写人", "写仅") -> Stage-2 ("写仅", "写人") flip.
    let listener2 = MockListener::new();
    let core2 = WindCore::new(
        ws.data_dir.to_string_lossy().into_owned(),
        ws.user_dir.to_string_lossy().into_owned(),
        ws.local_dir.to_string_lossy().into_owned(),
        "tiger".to_string(),
        listener2.clone(),
    );
    core2.set_learning_suspended(true);

    // Part D (P1 regression): Stage-2 finishes unacked (flips #1 "写人" -> "写仅"), then user taps
    // Stage-1 #1 ("写人") via `select_candidate_matching(0, "写人", s1_rev, true)` BEFORE ack_refined.
    // Must synchronize Stage-2, relocate "写人" to index 1, and commit "写人" (NOT flipped "写仅"!).
    let base_seq_d = listener2.last_candidate_seq();
    let _ = type_touch(&core2, "wfjr");
    let s1_win_d = core2.candidates(0, 5);
    assert_eq!(s1_win_d.items[0], "写人");
    let _unacked_d = listener2.wait_for_refined_revision(
        base_seq_d,
        s1_win_d.revision,
        Duration::from_secs(10),
    );
    let exact_tap = core2.select_candidate_matching(0, "写人".to_string(), s1_win_d.revision, true);
    assert!(exact_tap.consumed);
    assert_eq!(
        committed_text(&exact_tap),
        "写人",
        "text-stable tap on Stage-1 #1 before ack must commit '写人', not flipped Stage-2 top-1"
    );
    core2.set_preceding_text(String::new());

    // Part E: Immediate text-stable tap while Stage-2 may still be in flight must also commit "写人".
    let _ = type_touch(&core2, "wfjr");
    let s1_win_e = core2.candidates(0, 5);
    assert_eq!(s1_win_e.items[0], "写人");
    let immediate_tap =
        core2.select_candidate_matching(0, "写人".to_string(), s1_win_e.revision, true);
    assert!(immediate_tap.consumed);
    assert_eq!(committed_text(&immediate_tap), "写人");
    core2.set_preceding_text(String::new());

    // Part F: Legacy `select_candidate(0)` (empty expected_text) preserves Stage-2 top-1 parity.
    let base_seq_f = listener2.last_candidate_seq();
    let _ = type_touch(&core2, "wfjr");
    let s1_win_f = core2.candidates(0, 5);
    assert_eq!(s1_win_f.items[0], "写人");
    let _unacked_f = listener2.wait_for_refined_revision(
        base_seq_f,
        s1_win_f.revision,
        Duration::from_secs(10),
    );
    let legacy_top1 = core2.select_candidate(0);
    assert!(legacy_top1.consumed);
    assert_eq!(
        committed_text(&legacy_top1),
        "写仅",
        "legacy select_candidate(0) must preserve Stage-2 top-1 parity"
    );
}

#[test]
fn test_unacked_stage1_select_candidate_preserves_wysiwyg_for_non_top1_and_stage2_parity_for_top1()
{
    let ws = TempWorkspace::new("unacked_select_wysiwyg");
    // Stage-1 ranks `["写人", "写仅", "写件"]`; TGRNN03 strongly biases `件` > `人` > `仅`,
    // reordering Stage-2 to `["写件", "写人", "写仅"]` so Stage-1 #2 ("写仅") != Stage-2 #2 ("写人").
    ws.write_data(
        "engine/tigress.dict.yaml",
        concat!(
            "...\n",
            "人\t2289348\tjr\n",
            "仅\t500000\tjr\n",
            "件\t100000\tjr\n",
            "写\t109315\twf\n",
        )
        .as_bytes(),
    );
    ws.write_data("engine/en_lexicon.tsv", b"rust\trust\t-7.6\t1\n");
    ws.write_data(
        "engine/zh_lm.tsv",
        concat!(
            "U\t人\t-4.5\nU\t仅\t-5.0\nU\t件\t-5.6\nU\t写\t-7.0\n",
            "B\t写人\t-1.5\nB\t写仅\t-2.0\nB\t写件\t-2.6\n",
        )
        .as_bytes(),
    );
    let nn_bytes = build_synthetic_tgrnn03_bytes(
        &['写', '人', '仅', '件'],
        &[('件', 12.0), ('人', 4.0), ('仅', -2.0)],
    );
    ws.write_data("engine/tiger-qwen3-tgrnn03-10l.tgrnn", &nn_bytes);

    let listener = MockListener::new();
    let core = WindCore::new(
        ws.data_dir.to_string_lossy().into_owned(),
        ws.user_dir.to_string_lossy().into_owned(),
        ws.local_dir.to_string_lossy().into_owned(),
        "tiger".to_string(),
        listener.clone(),
    );
    core.set_learning_suspended(true);
    core.set_touch_key_bindings(",=select:2".to_string());

    // 1. Direct `select_candidate(1)` before ack commits Stage-1 #2 ("写仅"), not Stage-2 #2 ("写人").
    let seq1 = listener.last_candidate_seq();
    let _ = type_touch(&core, "wfjr");
    let s1_win1 = core.candidates(0, 5);
    assert_eq!(&s1_win1.items[..3], &["写人", "写仅", "写件"]);
    let _ = listener.wait_for_refined_revision(seq1, s1_win1.revision, Duration::from_secs(10));
    let pick1 = core.select_candidate(1);
    assert!(pick1.consumed);
    assert_eq!(committed_text(&pick1), "写仅");
    core.set_preceding_text(String::new());

    // 2. Touch custom binding `,=select:2` before ack also commits Stage-1 #2 ("写仅").
    let seq2 = listener.last_candidate_seq();
    let _ = type_touch(&core, "wfjr");
    let target_rev2 = core.candidates(0, 1).revision;
    let _ = listener.wait_for_refined_revision(seq2, target_rev2, Duration::from_secs(10));
    let pick_comma = core.press(
        PressKey::Char {
            ch: ",".to_string(),
            shifted: false,
        },
        KeySource::Touch,
    );
    assert!(pick_comma.consumed);
    assert_eq!(committed_text(&pick_comma), "写仅");
    core.set_preceding_text(String::new());

    // 3. Physical `↓` + `Space` before ack also commits Stage-1 #2 ("写仅").
    let seq3 = listener.last_candidate_seq();
    let _ = type_touch(&core, "wfjr");
    let target_rev3 = core.candidates(0, 1).revision;
    let _ = listener.wait_for_refined_revision(seq3, target_rev3, Duration::from_secs(10));
    assert!(core.key_down(0x28, 0).consumed); // VK_DOWN -> selected = 1
    let pick_down_space = core.press(PressKey::Space, KeySource::Physical);
    assert!(pick_down_space.consumed);
    assert_eq!(committed_text(&pick_down_space), "写仅");
    core.set_preceding_text(String::new());

    // 4. `select_candidate(0)` before ack still preserves Stage-2 top-1 parity ("写件").
    let seq4 = listener.last_candidate_seq();
    let _ = type_touch(&core, "wfjr");
    let target_rev4 = core.candidates(0, 1).revision;
    let _ = listener.wait_for_refined_revision(seq4, target_rev4, Duration::from_secs(10));
    let pick0 = core.select_candidate(0);
    assert!(pick0.consumed);
    assert_eq!(committed_text(&pick0), "写件");
    core.set_preceding_text(String::new());

    // 5. After `ack_refined`, `select_candidate(1)` commits the visible Stage-2 #2 ("写人").
    let seq5 = listener.last_candidate_seq();
    let _ = type_touch(&core, "wfjr");
    let target_rev5 = core.candidates(0, 1).revision;
    let upd5 = listener.wait_for_refined_revision(seq5, target_rev5, Duration::from_secs(10));
    assert!(core.ack_refined(upd5.revision));
    assert_eq!(&core.candidates(0, 5).items[..3], &["写件", "写人", "写仅"]);
    let pick_post_ack = core.select_candidate(1);
    assert!(pick_post_ack.consumed);
    assert_eq!(committed_text(&pick_post_ack), "写人");
}

#[test]
fn test_diff_ranges_passthrough_and_cjk_ext_b_surrogate_pair_utf16_safety() {
    let ws = TempWorkspace::new("diff_surrogate");
    // Include 4-byte supplementary-plane CJK Ext B characters:
    //   𠀀 (U+20000, 2 UTF-16 code units, 1 Unicode scalar)
    //   𠮷 (U+20BB7, 2 UTF-16 code units, 1 Unicode scalar)
    ws.write_data(
        "engine/tigress.dict.yaml",
        concat!(
            "...\n",
            "写\t2000000\taa\n",
            "\u{20000}\t2000000\tbb\n",
            "\u{20BB7}\t1500000\tbb\n",
            "好\t2000000\tcc\n",
            "号\t1500000\tcc\n",
        )
        .as_bytes(),
    );
    ws.write_data("engine/en_lexicon.tsv", b"rust\trust\t-7.6\t1\n");
    ws.write_data(
        "engine/zh_lm.tsv",
        concat!(
            "U\t写\t-4.0\n",
            "U\t\u{20000}\t-4.1\n",
            "U\t\u{20BB7}\t-4.3\n",
            "U\t好\t-4.0\n",
            "U\t号\t-4.4\n",
            "B\t写\u{20000}\t-1.2\n",
            "B\t\u{20000}好\t-1.2\n",
            "B\t写\u{20BB7}\t-1.6\n",
            "B\t\u{20BB7}好\t-1.6\n",
            "B\t\u{20000}号\t-1.7\n",
        )
        .as_bytes(),
    );

    let listener = MockListener::new();
    let core = WindCore::new(
        ws.data_dir.to_string_lossy().into_owned(),
        ws.user_dir.to_string_lossy().into_owned(),
        ws.local_dir.to_string_lossy().into_owned(),
        "tiger".to_string(),
        listener.clone(),
    );

    let _ = type_touch(&core, "aabbcc");
    let win = core.candidates(0, 10);
    assert_eq!(win.items.len(), win.diff_ranges.len());
    assert_eq!(win.items[0], "写\u{20000}好");
    assert!(win.diff_ranges[0].is_empty(), "#1 must have empty diff_ranges");

    // Candidate differing at the 4-byte CJK Ext B character (scalar range 1..2).
    let idx_ji = win
        .items
        .iter()
        .position(|s| s == "写\u{20BB7}好")
        .expect("写𠮷好 candidate");
    assert_eq!(
        win.diff_ranges[idx_ji],
        vec![TextDiffRange {
            char_start: 1,
            char_end: 2,
        }]
    );

    // Candidate differing AFTER the 4-byte CJK Ext B character (scalar range 2..3).
    let idx_hao = win
        .items
        .iter()
        .position(|s| s == "写\u{20000}号")
        .expect("写𠀀号 candidate");
    assert_eq!(
        win.diff_ranges[idx_hao],
        vec![TextDiffRange {
            char_start: 2,
            char_end: 3,
        }]
    );

    // Verify every diff range across the window is strictly bounded by scalar length.
    for (item, ranges) in win.items.iter().zip(win.diff_ranges.iter()) {
        let cp_len = item.chars().count() as u32;
        for r in ranges {
            assert!(r.char_start < r.char_end && r.char_end <= cp_len);
        }
    }
}

#[test]
fn pin_hide_android_tiger_menu_uniffi_api_traditional_and_amend_safety() {
    let ws = TempWorkspace::new("pin_hide_tiger");
    ws.write_data(
        "engine/tiger.dict.yaml",
        concat!(
            "...\n",
            "人\t2289348\tjr\n",
            "仅\t500000\tjr\n",
            "件\t100000\tjr\n",
            "写\t109315\twf\n",
            "孤\t50000\tqq\n",
        )
        .as_bytes(),
    );
    ws.write_data("engine/en_lexicon.tsv", b"rust\trust\t-7.6\t1\n");
    ws.write_data(
        "engine/zh_lm.tsv",
        concat!(
            "U\t人\t-4.5\nU\t仅\t-5.0\nU\t件\t-5.6\nU\t写\t-7.0\nU\t孤\t-6.0\n",
            "B\t写人\t-1.5\nB\t写仅\t-2.0\nB\t写件\t-2.6\n",
        )
        .as_bytes(),
    );

    let listener = MockListener::new();
    let core = WindCore::new(
        ws.data_dir.to_string_lossy().into_owned(),
        ws.user_dir.to_string_lossy().into_owned(),
        ws.local_dir.to_string_lossy().into_owned(),
        "tiger".to_string(),
        listener.clone(),
    );

    let _ = type_touch(&core, "wfjr");
    let win0 = core.candidates(0, 10);
    assert_eq!(&win0.items[..3], &["写人", "写仅", "写件"]);

    // 1. Long-press menu on #2 ("写仅") exposes Wave 3 pin_candidate, hide_candidate, delete, copy.
    let menu = core.candidate_menu(1);
    assert!(menu.iter().any(|m| m.action == "pin_candidate" && m.enabled));
    assert!(menu.iter().any(|m| m.action == "hide_candidate" && m.enabled));
    assert!(menu.iter().any(|m| m.action == "delete" && m.enabled));
    assert!(menu.iter().any(|m| m.action == "copy" && m.enabled));

    // 2. pin_candidate immediately refreshes via host.snapshot and moves "写仅" to #1.
    let prev_updates = listener.candidate_updates_count();
    assert!(core.candidate_menu_run(1, "pin_candidate".to_string()));
    assert!(listener.candidate_updates_count() > prev_updates);
    let win_pinned = core.candidates(0, 10);
    assert_eq!(win_pinned.items[0], "写仅");
    let ovs = core.list_candidate_overrides(Some("tiger".to_string()));
    assert!(ovs.iter().any(|o| {
        o.scheme == "tiger"
            && o.code == "wfjr"
            && o.surface == "写仅"
            && o.kind == CandidateOverrideKind::Pin
            && o.pin_slot == 1
    }));

    // 3. Reopening menu on pinned #1 offers unpin_candidate; running it restores "写人" to #1.
    let menu_pinned = core.candidate_menu(0);
    assert!(menu_pinned.iter().any(|m| m.action == "unpin_candidate" && m.enabled));
    assert!(core.candidate_menu_run(0, "unpin_candidate".to_string()));
    assert_eq!(core.candidates(0, 10).items[0], "写人");

    // 4. pin_at:2 places "写件" at slot #2, and menu offers both unpin_candidate and pin_candidate.
    assert!(core.candidate_menu_run(2, "pin_at:2".to_string()));
    assert_eq!(&core.candidates(0, 10).items[..3], &["写人", "写件", "写仅"]);
    let menu_slot2 = core.candidate_menu(1);
    assert!(menu_slot2.iter().any(|m| m.action == "unpin_candidate"));
    assert!(menu_slot2.iter().any(|m| m.action == "pin_candidate"));

    // 5. Traditional output mode: Pin detection, unpin, and hide normalize to Simplified.
    core.run_command(EngineCommand::ToggleS2t);
    assert_eq!(&core.candidates(0, 10).items[..3], &["寫人", "寫件", "寫僅"]);
    let trad_menu = core.candidate_menu(1);
    assert!(
        trad_menu.iter().any(|m| m.action == "unpin_candidate"),
        "Traditional menu must detect canonical Simplified pin: {trad_menu:?}"
    );
    assert!(core.candidate_menu_run(1, "unpin_candidate".to_string()));
    assert_eq!(&core.candidates(0, 10).items[..3], &["寫人", "寫僅", "寫件"]);

    // Hide "寫僅" via menu -> code-scoped Tiger Hide ("wfjr") + immediate refresh.
    assert!(core.candidate_menu_run(1, "hide_candidate".to_string()));
    let after_hide = core.candidates(0, 10).items;
    assert!(!after_hide.iter().any(|s| s == "寫僅"), "{after_hide:?}");
    let ovs_hide = core.list_candidate_overrides(Some("tiger".to_string()));
    assert!(ovs_hide.iter().any(|o| {
        o.scheme == "tiger"
            && o.code == "wfjr"
            && o.surface == "写仅"
            && o.kind == CandidateOverrideKind::Hide
    }));

    // 6. Direct UniFFI unhide_candidate + pin_candidate + unpin_candidate refresh active candidates.
    assert!(core
        .unhide_candidate("tiger".to_string(), Some("wfjr".to_string()), "寫僅".to_string())
        .unwrap());
    assert!(core.candidates(0, 10).items.iter().any(|s| s == "寫僅"));
    let pin_entry = core
        .pin_candidate("".to_string(), "wfjr".to_string(), "寫件".to_string(), 1)
        .unwrap();
    assert_eq!(pin_entry.scheme, "tiger");
    assert_eq!(pin_entry.surface, "写件");
    assert_eq!(pin_entry.pin_slot, 1);
    assert_eq!(core.candidates(0, 10).items[0], "寫件");
    assert!(core
        .unpin_candidate("tiger".to_string(), "wfjr".to_string(), "写件".to_string())
        .unwrap());
    assert_eq!(core.candidates(0, 10).items[0], "寫人");

    // 7. Amend mode safety: menu only exposes copy; pin/hide menu actions return false without mutating.
    let ov_before_amend = core.list_candidate_overrides(None);
    let _ = core.focus_amend_span(1);
    assert_eq!(core.candidate_menu(0).len(), 1);
    assert_eq!(core.candidate_menu(0)[0].action, "copy");
    assert!(!core.candidate_menu_run(0, "pin_candidate".to_string()));
    assert!(!core.candidate_menu_run(0, "hide_candidate".to_string()));
    assert_eq!(core.list_candidate_overrides(None), ov_before_amend);
    let _ = core.clear_composition();

    // 8. Sole candidate safety: menu disables hide_candidate and menu_run rejects hiding the sole candidate.
    core.run_command(EngineCommand::ToggleS2t);
    let _ = type_touch(&core, "qq");
    // Hide the raw-ASCII fallback "qq" so "孤" becomes the sole remaining candidate.
    let _ = core
        .hide_candidate("tiger".to_string(), Some("qq".to_string()), "qq".to_string())
        .unwrap();
    let sole_win = core.candidates(0, 10);
    assert_eq!(sole_win.items, vec!["孤"]);
    let sole_menu = core.candidate_menu(0);
    assert!(sole_menu
        .iter()
        .any(|m| m.action == "hide_candidate" && !m.enabled));
    assert!(!core.candidate_menu_run(0, "hide_candidate".to_string()));
    assert_eq!(core.candidates(0, 10).items, vec!["孤"]);
}

#[test]
fn pin_hide_android_mohu_zrm_global_vs_code_scoped() {
    let data_dir = real_repo_data_dir();
    let ws = TempWorkspace::new("pin_hide_mohu");
    let listener = MockListener::new();
    let core = WindCore::new(
        data_dir.to_string_lossy().into_owned(),
        ws.user_dir.to_string_lossy().into_owned(),
        ws.local_dir.to_string_lossy().into_owned(),
        "mohu_zrm".to_string(),
        listener.clone(),
    );
    assert!(!core.is_fallback_engine());

    // 1. Multi-char MohuZrm phrase (`kffa`): menu exposes both global hide_candidate and code-scoped hide_candidate_here.
    let _ = type_touch(&core, "kffa");
    let win = core.candidates(0, 10);
    assert!(win.items.len() >= 2, "expected multiple candidates on kffa: {:?}", win.items);
    let multi_idx = win
        .items
        .iter()
        .enumerate()
        .skip(1)
        .find(|(_, t)| t.chars().count() >= 2)
        .map(|(i, _)| i)
        .expect("expected >=2-char MohuZrm candidate on kffa");
    let target_word = win.items[multi_idx].clone();

    let menu = core.candidate_menu(multi_idx as u32);
    assert!(menu.iter().any(|m| m.action == "pin_candidate" && m.enabled));
    assert!(menu.iter().any(|m| m.action == "hide_candidate" && m.enabled));
    assert!(menu.iter().any(|m| m.action == "hide_candidate_here" && m.enabled));

    // Regression: global hide on MohuZrm must NOT clobber learned habits or unrelated exact-code Pins.
    let _ = core
        .pin_candidate("mohu_zrm".to_string(), "kffz".to_string(), target_word.clone(), 1)
        .unwrap();
    // hide_candidate on MohuZrm multi-char -> global wildcard "*" hide + immediate refresh.
    assert!(core.candidate_menu_run(multi_idx as u32, "hide_candidate".to_string()));
    assert!(!core.candidates(0, 10).items.contains(&target_word));
    let ovs = core.list_candidate_overrides(Some("mohu_zrm".to_string()));
    assert!(ovs.iter().any(|o| {
        o.scheme == "mohu_zrm"
            && o.code == "*"
            && o.surface == target_word
            && o.kind == CandidateOverrideKind::Hide
    }));
    assert!(
        ovs.iter().any(|o| {
            o.scheme == "mohu_zrm"
                && o.code == "kffz"
                && o.surface == target_word
                && o.kind == CandidateOverrideKind::Pin
        }),
        "global hide must preserve unrelated exact-code Pin"
    );
    let _ = core
        .unpin_candidate("mohu_zrm".to_string(), "kffz".to_string(), target_word.clone())
        .unwrap();

    // Unhide globally, then test hide_candidate_here -> code-scoped ("kffa") hide only.
    assert!(core
        .unhide_candidate("mohu_zrm".to_string(), None, target_word.clone())
        .unwrap());
    let restored = core.candidates(0, 10).items;
    let idx2 = restored
        .iter()
        .position(|s| *s == target_word)
        .expect("unhidden phrase must reappear immediately");
    assert!(core.candidate_menu_run(idx2 as u32, "hide_candidate_here".to_string()));
    assert!(!core.candidates(0, 10).items.contains(&target_word));
    let ovs_here = core.list_candidate_overrides(Some("mohu_zrm".to_string()));
    assert!(ovs_here.iter().any(|o| {
        o.scheme == "mohu_zrm"
            && o.code == "kffa"
            && o.surface == target_word
            && o.kind == CandidateOverrideKind::Hide
    }));
    assert!(!ovs_here.iter().any(|o| o.code == "*" && o.surface == target_word));

    // 2. Single-char MohuZrm candidate (`ni`) omits hide_candidate_here and uses code-scoped Hide ("ni").
    let _ = core.clear_composition();
    let _ = type_touch(&core, "ni");
    let single_win = core.candidates(0, 10);
    let single_idx = single_win
        .items
        .iter()
        .enumerate()
        .skip(1)
        .find(|(_, t)| t.chars().count() == 1)
        .map(|(i, _)| i)
        .expect("single-char MohuZrm candidate");
    let single_ch = single_win.items[single_idx].clone();
    let single_menu = core.candidate_menu(single_idx as u32);
    assert!(!single_menu.iter().any(|m| m.action == "hide_candidate_here"));
    assert!(core.candidate_menu_run(single_idx as u32, "hide_candidate".to_string()));
    assert!(!core.candidates(0, 10).items.contains(&single_ch));
    let ovs_single = core.list_candidate_overrides(Some("mohu_zrm".to_string()));
    assert!(ovs_single.iter().any(|o| {
        o.scheme == "mohu_zrm"
            && o.code == "ni"
            && o.surface == single_ch
            && o.kind == CandidateOverrideKind::Hide
    }));
}

#[test]
fn test_exit_amend_capsule_editing_raw_mohu_tiger_and_non_cjk() {
    let ws = TempWorkspace::new("exit_amend_editing_raw");
    ws.write_data(
        "engine/tigress.dict.yaml",
        concat!(
            "...\n",
            "大\t2000000\tm\n大\t2000000\tmx\n",
            "奇\t2000000\tmz\n",
            "微\t2000000\tbb\n",
            "写\t2000000\twf\n",
        )
        .as_bytes(),
    );
    ws.write_data(
        "engine/mohu_zrm.dict.yaml",
        concat!("...\n", "你\t2000000\tni\n", "好\t2000000\tho\n").as_bytes(),
    );
    ws.write_data("engine/en_lexicon.tsv", b"rust\trust\t-5.0\t1\nrus\trus\t-5.5\t1\n");
    ws.write_data(
        "engine/zh_lm.tsv",
        concat!(
            "U\t大\t-4.0\nU\t奇\t-4.0\nU\t微\t-4.0\nU\t写\t-4.0\nU\t你\t-4.0\nU\t好\t-4.0\n",
            "B\t奇微\t-1.5\nB\t大微\t-1.5\nB\t你好\t-1.2\n",
        )
        .as_bytes(),
    );

    let listener = MockListener::new();
    let core = WindCore::new(
        ws.data_dir.to_string_lossy().into_owned(),
        ws.user_dir.to_string_lossy().into_owned(),
        ws.local_dir.to_string_lossy().into_owned(),
        "tiger".to_string(),
        listener.clone(),
    );

    // 1. MohuZrm 1-key EditingRaw on non-last span (0 candidates): `exit_amend_capsule()` must be
    //    a safe no-op that neither discards the 1-key draft nor steps to `span_index + 1`.
    core.run_command(EngineCommand::SelectSchema { index: 1 }); // MohuZrm
    let _ = type_touch(&core, "niho");
    assert_eq!(core.candidates(0, 5).items[0], "你好");
    assert!(core.focus_amend_span(0).consumed);
    assert!(core.press(PressKey::Backspace, KeySource::Touch).consumed);
    let u_mohu_draft = listener.last_candidate_update().unwrap();
    assert_eq!(u_mohu_draft.amend_ui.phase, AmendPhase::SlotFocus);
    assert!(u_mohu_draft.amend_ui.editing_raw);
    assert_eq!(u_mohu_draft.amend_ui.focus_span_index, Some(0));
    assert_eq!(u_mohu_draft.amend_ui.focus_raw_code, "n");
    assert!(u_mohu_draft.amend_ui.focus_surface.is_empty());
    assert_eq!(core.candidates(0, 5).total, 0);

    let updates_before_noop = listener.candidate_updates_count();
    let mohu_exit = core.exit_amend_capsule();
    assert!(
        !mohu_exit.consumed && mohu_exit.ops.is_empty(),
        "unconfirmable MohuZrm 1-key draft exit_amend_capsule must be no-op, got {mohu_exit:?}"
    );
    assert_eq!(listener.candidate_updates_count(), updates_before_noop);
    // Completing the 2nd key proves the 1-key draft stayed intact on span 0.
    assert!(
        core.press(
            PressKey::Char {
                ch: "i".to_string(),
                shifted: false,
            },
            KeySource::Touch,
        )
        .consumed
    );
    let u_mohu_rebuilt = listener.last_candidate_update().unwrap();
    assert_eq!(u_mohu_rebuilt.amend_ui.phase, AmendPhase::SlotFocus);
    assert!(!u_mohu_rebuilt.amend_ui.editing_raw);
    assert_eq!(u_mohu_rebuilt.amend_ui.focus_span_index, Some(0));
    assert_eq!(u_mohu_rebuilt.amend_ui.focus_raw_code, "ni");
    let _ = core.clear_composition();

    // 2. Tiger 1-key EditingRaw with Single1 candidate (`mzbb` -> `m` with `#1 大`):
    //    `exit_amend_capsule()` selects `#1` and returns cleanly to `Normal` (`大微`).
    core.run_command(EngineCommand::SelectSchema { index: 0 }); // Tiger
    let _ = type_touch(&core, "mzbb");
    assert_eq!(core.candidates(0, 5).items[0], "奇微");
    assert!(core.focus_amend_span(0).consumed);
    assert!(core.press(PressKey::Backspace, KeySource::Touch).consumed);
    let u_tiger_draft = listener.last_candidate_update().unwrap();
    assert_eq!(u_tiger_draft.amend_ui.phase, AmendPhase::SlotFocus);
    assert!(u_tiger_draft.amend_ui.editing_raw);
    assert_eq!(u_tiger_draft.amend_ui.focus_raw_code, "m");
    assert_eq!(u_tiger_draft.amend_ui.focus_surface, "大");
    assert_eq!(core.candidates(0, 5).items[0], "大");

    let tiger_exit = core.exit_amend_capsule();
    assert!(tiger_exit.consumed);
    let u_tiger_after = listener.last_candidate_update().unwrap();
    assert_eq!(u_tiger_after.amend_ui.phase, AmendPhase::Normal);
    assert!(!u_tiger_after.amend_ui.editing_raw);
    assert_eq!(core.candidates(0, 5).items[0], "大微");
    let _ = core.clear_composition();

    // 3. Non-CJK EditingRaw on a non-last span (`rustwf` EngAuto & `MyRpc'wf` EngCap):
    //    `exit_amend_capsule()` commits the edited non-CJK draft into atoms AND returns cleanly to
    //    `Normal` in one atomic candidate update (never left in `SlotFocus` on span 1).
    let _ = type_touch(&core, "rustwf");
    assert_eq!(core.candidates(0, 5).items[0], "rust 写");
    assert!(core.focus_amend_span(0).consumed);
    assert!(core.press(PressKey::Backspace, KeySource::Touch).consumed);
    let u_en_auto = listener.last_candidate_update().unwrap();
    assert_eq!(u_en_auto.amend_ui.phase, AmendPhase::SlotFocus);
    assert!(u_en_auto.amend_ui.editing_raw);
    assert_eq!(u_en_auto.amend_ui.focus_span_index, Some(0));
    assert_eq!(u_en_auto.amend_ui.focus_raw_code, "rus");
    assert_eq!(u_en_auto.amend_ui.focus_surface, "rus");
    assert_eq!(core.candidates(0, 5).total, 0);

    let updates_before_en = listener.candidate_updates_count();
    let en_exit = core.exit_amend_capsule();
    assert!(en_exit.consumed);
    assert_eq!(
        listener.candidate_updates_count(),
        updates_before_en + 1,
        "confirming non-CJK draft on non-last span must emit a single atomic Normal frame"
    );
    let u_en_after = listener.last_candidate_update().unwrap();
    assert_eq!(u_en_after.amend_ui.phase, AmendPhase::Normal);
    assert!(!u_en_after.amend_ui.editing_raw);
    assert_eq!(core.candidates(0, 5).items[0], "rus 写");
    let _ = core.clear_composition();

    // Also verify 1-char non-CJK draft (`MyRpc'wf` -> `M`) on a non-last span confirms cleanly to Normal.
    let _ = type_touch(&core, "MyRpc'wf");
    assert_eq!(core.candidates(0, 5).items[0], "MyRpc 写");
    assert!(core.focus_amend_span(0).consumed);
    for _ in 0..4 {
        assert!(core.press(PressKey::Backspace, KeySource::Touch).consumed);
    }
    let u_non_cjk_1 = listener.last_candidate_update().unwrap();
    assert!(u_non_cjk_1.amend_ui.editing_raw);
    assert_eq!(u_non_cjk_1.amend_ui.focus_raw_code, "M");
    assert_eq!(u_non_cjk_1.amend_ui.focus_surface, "M");
    assert_eq!(core.candidates(0, 5).total, 0);
    let updates_before_cap1 = listener.candidate_updates_count();
    assert!(core.exit_amend_capsule().consumed);
    assert_eq!(listener.candidate_updates_count(), updates_before_cap1 + 1);
    let u_non_cjk_1_after = listener.last_candidate_update().unwrap();
    assert_eq!(u_non_cjk_1_after.amend_ui.phase, AmendPhase::Normal);
    assert_eq!(core.candidates(0, 5).items[0], "M 写");
}

#[test]
fn test_next_key_legal_mask_passthrough_and_guards() {
    let ws = TempWorkspace::new("legal_key_mask");
    ws.write_data(
        "engine/tigress.dict.yaml",
        concat!(
            "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
            "木\t500000\taask\n",
            "林\t400000\taask\n",
            "本\t300000\taabt\n",
            "写\t500000\twf\n",
        )
        .as_bytes(),
    );
    ws.write_data(
        "engine/mohu_zrm.dict.yaml",
        concat!(
            "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
            "你\t500000\tniwx\n",
            "呐\t200000\tnax\n",
            "万\t1200000\twaj\n",
            "万\t1\tnwxx\n",
            "啊\t500000\ta\n",
            "安\t500000\tanx\n",
            "二\t500000\tee\n",
        )
        .as_bytes(),
    );
    ws.write_data("engine/en_lexicon.tsv", b"apple\tapple\t-4.0\t1\nrust\trust\t-4.0\t1\n");
    ws.write_data("engine/pinyin_lookup.tsv", "ni\t你\t1000\n".as_bytes());
    ws.write_data(
        "engine/zh_lm.tsv",
        "U\t木\t-3.5\nU\t林\t-4.0\nU\t本\t-4.2\nU\t写\t-4.0\nU\t你\t-3.0\nU\t呐\t-5.0\nU\t万\t-3.8\nU\t安\t-4.1\nU\t二\t-4.0\n"
            .as_bytes(),
    );

    let listener = MockListener::new();
    let core = WindCore::new(
        ws.data_dir.to_string_lossy().into_owned(),
        ws.user_dir.to_string_lossy().into_owned(),
        ws.local_dir.to_string_lossy().into_owned(),
        "tiger".to_string(),
        listener.clone(),
    );

    // 1. Tiger normal typing strictly keeps next_key_legal_mask == 0.
    let _ = type_touch(&core, "a");
    assert_eq!(listener.last_candidate_update().unwrap().next_key_legal_mask, 0);
    let _ = type_touch(&core, "a");
    assert_eq!(listener.last_candidate_update().unwrap().next_key_legal_mask, 0);

    // 2. Tiger SlotFocus reports valid aux keys (`s` for aask, `b` for aabt); editing_raw resets to 0.
    assert!(core.focus_amend_span(0).consumed);
    let u_focus_t = listener.last_candidate_update().unwrap();
    assert_eq!(u_focus_t.amend_ui.phase, AmendPhase::SlotFocus);
    assert!(!u_focus_t.amend_ui.editing_raw);
    let expected_tiger_aux = (1u32 << (b's' - b'a')) | (1u32 << (b'b' - b'a'));
    assert_eq!(u_focus_t.next_key_legal_mask, expected_tiger_aux);
    assert!(core.press(PressKey::Backspace, KeySource::Touch).consumed);
    let u_draft_t = listener.last_candidate_update().unwrap();
    assert!(u_draft_t.amend_ui.editing_raw);
    assert_eq!(u_draft_t.next_key_legal_mask, 0);
    let _ = core.clear_composition();

    // 3. Switch to MohuZrm:
    //    - With default `tiger.enable_fast_phrases = true`, 1st key `n` keeps fast-phrase `nw` (内外) legal.
    //    - With `tiger.enable_fast_phrases = false`, 1st key `n` yields exact Y2 mask excluding dead key `w`.
    //    - 2nd key closes syllable and resets to 0.
    core.run_command(EngineCommand::SelectSchema { index: 1 });
    let _ = type_touch(&core, "n");
    let u_n_fp = listener.last_candidate_update().unwrap();
    assert!(
        u_n_fp.next_key_legal_mask == 0 || (u_n_fp.next_key_legal_mask & (1u32 << (b'w' - b'a'))) != 0,
        "enabled fast phrase 'nw' (内外) must keep 'w' legal, got {}",
        u_n_fp.next_key_legal_mask
    );
    let _ = core.clear_composition();

    core.config_set("tiger.enable_fast_phrases".to_string(), ConfigValue::Bool { v: false }).unwrap();
    let _ = type_touch(&core, "n");
    let u_n = listener.last_candidate_update().unwrap();
    let expected_n = (1u32 << (b'i' - b'a')) | (1u32 << (b'a' - b'a'));
    assert_eq!(u_n.next_key_legal_mask, expected_n);
    assert_eq!(u_n.next_key_legal_mask & (1u32 << (b'w' - b'a')), 0);
    let _ = type_touch(&core, "i");
    assert_eq!(listener.last_candidate_update().unwrap().next_key_legal_mask, 0);
    core.config_set("tiger.enable_fast_phrases".to_string(), ConfigValue::Bool { v: true }).unwrap();

    // 4. MohuZrm SlotFocus yields legal YYX aux key (`w` for `niwx`); editing_raw resets to 0.
    assert!(core.focus_amend_span(0).consumed);
    let u_focus_m = listener.last_candidate_update().unwrap();
    assert_eq!(u_focus_m.amend_ui.phase, AmendPhase::SlotFocus);
    assert_eq!(u_focus_m.next_key_legal_mask, 1u32 << (b'w' - b'a'));
    assert!(core.press(PressKey::Backspace, KeySource::Touch).consumed);
    let u_draft_m = listener.last_candidate_update().unwrap();
    assert!(u_draft_m.amend_ui.editing_raw);
    assert_eq!(u_draft_m.next_key_legal_mask, 0);
    let _ = core.clear_composition();

    // 5. Special states and English prefix strictly return 0 in MohuZrm.
    let _ = type_touch(&core, "apple");
    assert_eq!(listener.last_candidate_update().unwrap().next_key_legal_mask, 0);
    let _ = core.clear_composition();

    let _ = core.press(
        PressKey::Char {
            ch: "A".to_string(),
            shifted: true,
        },
        KeySource::Touch,
    );
    assert_eq!(listener.last_candidate_update().unwrap().next_key_legal_mask, 0);
    let _ = core.clear_composition();

    let _ = type_touch(&core, "`n");
    assert_eq!(listener.last_candidate_update().unwrap().next_key_legal_mask, 0);
    let _ = core.clear_composition();
}
