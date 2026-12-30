#![forbid(unsafe_code)]

mod common;

use std::path::PathBuf;
use std::sync::Arc;

use common::{mohu_cfg, repo_data_dir, span_rec, tiger_cfg, type_keys, MiniDualSchemeFixture, TempDirGuard};
use tiger_core::{
    AmendCorrection, AsyncEngineHost, Engine, FastPhraseTable, LearningWriteGate, ModelSelection,
    Session,
};
use tiger_store::{DraftWriteMode, MOHU_ZRM_CODE_PREFIX};
use tiger_types::{
    CandidateOverrideKind, DecodeConfig, InputScheme, KeyAction, LearningPrivacyMode, SpanDebug,
    SpanKind, UpsertPhraseRequest, UserSyncCandidateOverride, UserSyncPersonalEntity,
    UserSyncSnapshot,
};

fn build_mohu_136_bucket_engine(strong_rank64: bool) -> (Engine, Vec<char>) {
    let mut yaml = String::from("---\ncolumns:\n  - text\n  - weight\n  - code\n...\n我\t950000\twopd\n");
    let mut lm = String::from("U\t我\t-2.8\nU\t䶮\t-2.5\nB\t我䶮\t-0.5\n");
    let mut chars = Vec::with_capacity(136);
    for idx in 0..136u32 {
        let ch = char::from_u32(0x4E00 + idx).unwrap();
        if ch == '我' {
            continue;
        }
        chars.push(ch);
        let w = 900_000 - idx * 1000;
        if strong_rank64 {
            yaml.push_str(&format!("{ch}\t{w}\tba\n"));
            let u = if chars.len() == 64 { -1.0 } else { -8.0 };
            lm.push_str(&format!("U\t{ch}\t{u}\n"));
        } else {
            let a = (b'a' + (idx % 26) as u8) as char;
            let b = (b'a' + ((idx / 26) % 26) as u8) as char;
            yaml.push_str(&format!("{ch}\t{w}\tba{a}{b}\n"));
            lm.push_str(&format!("U\t{ch}\t-5.5\n"));
        }
    }
    if !strong_rank64 {
        yaml.push_str("䶮\t50\tbazz\n");
    }
    let eng = Engine::from_parts_for_scheme(&yaml, "", &lm, InputScheme::MohuZrm).unwrap();
    (eng, chars)
}

/// P1-3: Dual-point Hide (pre-Stage-2 & post-FastPhrase), MohuZrm wildcard Hide (`*`), colliding
/// Pin-at-N slot preservation, un-recalled Pin synthesis, Pin lifting Hide, and scoped subphrase Hide.
#[test]
fn p1_3_pin_hide_interception_synthesis_slot_reservation_and_scoped_windows() {
    let mut eng = MiniDualSchemeFixture::dual_engine();
    eng.set_fast_phrases_for_scheme(InputScheme::Tiger, FastPhraseTable::from_tsv_for_scheme("jpmn\t快词代码\n", InputScheme::Tiger));
    eng.set_fast_phrases_for_scheme(InputScheme::MohuZrm, FastPhraseTable::from_tsv_for_scheme("mabc\t快词码表\n", InputScheme::MohuZrm));

    let cfg_t = DecodeConfig { enable_fast_phrases: true, ..tiger_cfg() };
    let mut s = Session::new(cfg_t);
    assert!(type_keys(&mut s, &eng, "jpmn").candidates.iter().any(|c| c.text == "快词代码"));

    // 1. Hide overrides FastPhrase; colliding Pins reserve explicit slot #2 (`丙丙`) & synthesize OOV Pin.
    eng.hide_candidate(InputScheme::Tiger, Some("jpmn"), "快词代码").unwrap();
    s.reset(true, &eng);
    assert!(type_keys(&mut s, &eng, "jpmn").candidates.iter().all(|c| c.text != "快词代码"));
    eng.unhide_candidate(InputScheme::Tiger, Some("jpmn"), "快词代码").unwrap();

    eng.pin_candidate_at(InputScheme::Tiger, "jpmn", "合成固顶", 1).unwrap();
    eng.pin_candidate_at(InputScheme::Tiger, "jpmn", "丙丙", 2).unwrap();
    eng.pin_candidate_at(InputScheme::Tiger, "jpmn", "次位固顶", 1).unwrap();
    s.reset(true, &eng);
    let pinned = type_keys(&mut s, &eng, "jpmn");
    assert_eq!(pinned.candidates[0].text, "次位固顶");
    assert!(!pinned.candidates[0].spans.is_empty() && pinned.candidates[0].consumed_keys == 4);
    assert_eq!(pinned.preedit_segments.iter().map(|seg| seg.display.as_str()).collect::<Vec<_>>(), vec!["jpmn"]);
    assert_eq!(pinned.candidates[1].text, "丙丙", "explicit slot #2 Pin must not be displaced by slot #1 collision");
    assert_eq!(pinned.candidates[2].text, "合成固顶", "earlier slot #1 Pin slides to next free slot #3");

    // 2. Pin lifts prior Hide.
    eng.hide_candidate(InputScheme::Tiger, Some("jpmn"), "代码").unwrap();
    s.reset(true, &eng);
    assert!(type_keys(&mut s, &eng, "jpmn").candidates.iter().all(|c| c.text != "代码"));
    eng.pin_candidate_at(InputScheme::Tiger, "jpmn", "代码", 1).unwrap();
    s.reset(true, &eng);
    assert_eq!(type_keys(&mut s, &eng, "jpmn").candidates[0].text, "代码");

    // 3. Wildcard Hide validation + MohuZrm exact/wildcard Hide on FastPhrase and embedded sentences.
    for bad in [
        eng.hide_candidate(InputScheme::Tiger, None, "代码"),
        eng.hide_candidate(InputScheme::Tiger, Some("*"), "代码"),
        eng.hide_candidate(InputScheme::MohuZrm, Some("*"), "请"),
        eng.hide_candidate(InputScheme::MohuZrm, None, "请"),
    ] {
        assert!(bad.is_err());
    }
    let mut ms = Session::new(DecodeConfig { enable_fast_phrases: true, ..mohu_cfg() });
    eng.hide_candidate(InputScheme::MohuZrm, Some("mabc"), "快词码表").unwrap();
    assert!(type_keys(&mut ms, &eng, "mabc").candidates.iter().all(|c| c.text != "快词码表"));
    eng.hide_candidate(InputScheme::MohuZrm, None, "请跟打").unwrap();
    ms.reset(true, &eng);
    assert!(type_keys(&mut ms, &eng, "qygfda").candidates.iter().all(|c| c.text != "请跟打"));
    ms.reset(true, &eng);
    assert!(type_keys(&mut ms, &eng, "wogeqygfda").candidates.iter().all(|c| !c.text.contains("请跟打")));

    // 4. Scoped multi-char Hide (`jpmn -> 代码`) & Pangu-spaced mixed Hide (`wfrust -> 写 Rust`).
    let eng_sc = MiniDualSchemeFixture::dual_engine();
    eng_sc.hide_candidate(InputScheme::Tiger, Some("jpmn"), "代码").unwrap();
    eng_sc.hide_candidate(InputScheme::Tiger, Some("wfrust"), "写 Rust").unwrap();
    let mut sc = Session::new(DecodeConfig { pangu_spacing: true, ..tiger_cfg() });
    let snap4 = type_keys(&mut sc, &eng_sc, "jxjpmn");
    assert!(!snap4.candidates.is_empty() && snap4.candidates.iter().all(|c| !c.text.contains("代码")));
    sc.reset(true, &eng_sc);
    assert!(type_keys(&mut sc, &eng_sc, "jrwfrust").candidates.iter().all(|c| !c.text.contains("写 Rust")));

    // 5. Hidden high-scoring inline custom phrases must not starve materialization budget.
    let eng6 = MiniDualSchemeFixture::dual_engine();
    for (i, ch) in ['一', '二', '三', '四', '五', '六', '七', '八'].iter().enumerate() {
        eng6.user_store().upsert_phrase(UpsertPhraseRequest {
            id: None, code: format!("{MOHU_ZRM_CODE_PREFIX}qy"), content: format!("测试{ch}"),
            comment: String::new(), sort_order: i as i32, enabled: true, input_scheme: Some(InputScheme::MohuZrm),
        }).unwrap();
    }
    eng6.hide_candidate(InputScheme::MohuZrm, None, "测试").unwrap();
    let mut s6 = Session::new(mohu_cfg());
    let snap6 = type_keys(&mut s6, &eng6, "qy");
    assert!(snap6.candidates.iter().any(|c| c.text == "请") && snap6.candidates.iter().all(|c| !c.text.contains("测试")));
}

/// P1-3: Hide never-resurrect across `LearningWriteGate`, S/T canonicalization on `Engine`/`AsyncEngineHost`,
/// Traditional FastPhrase dedup/Pin placement, and Smart Amend Hide guards.
#[test]
fn p1_3_hide_gate_block_trad_consistency_async_host_and_amend_guards() {
    // 1. LearningWriteGate blocks all 4 write paths for hidden surfaces.
    let eng_a = MiniDualSchemeFixture::dual_engine();
    eng_a.hide_candidate(InputScheme::MohuZrm, Some("qygfda"), "请跟打").unwrap();
    let gate = LearningWriteGate::for_engine(&eng_a, InputScheme::MohuZrm, None, LearningPrivacyMode::ReadWrite, 10_000);
    let mk_sp = |rc: &str, sf: &str| SpanDebug {
        raw_code: rc.into(), surface: sf.into(), kind: SpanKind::Primary2, dict_rank: 1,
        lm_score: -3.0, tier_delta: 0.0, rank_penalty: 0.0, cs_delta: 0.0, user_delta: 0.0,
        annotation: None, total_span_score: -3.0,
    };
    let spans = vec![mk_sp("qy", "请"), mk_sp("gf", "跟"), mk_sp("da", "打")];
    assert!(gate.plan_diverging_slice("qygfda", "清跟打", "请跟打", Some(&spans), Some(3.0), 0, true, true, false).is_empty());
    assert!(gate.plan_paired_correction_only("qygfda", "清跟打", "请跟打").is_empty());
    assert!(gate.plan_draft_or_promote_with_rejections("qygfda", "请跟打", &["清跟打"], &["清跟打"], Some(3.0), 0, DraftWriteMode::StageOrPromote).is_empty());
    let amend = AmendCorrection {
        scheme: InputScheme::MohuZrm, bare_code: "qygfda".into(), rejected_surface: "清跟打".into(),
        preferred_surface: "请跟打".into(), span_range: 0..3, score_gap: Some(3.0), regime_tag: 0, aux_len: 1, left_cjk: None,
    };
    assert!(gate.plan_amend_correction_with_blocked_neighbors(&amend, &spans, &[]).is_none());

    // 2. AsyncEngineHost S/T canonicalization & live cache invalidation on Unpin/Unhide.
    let eng = Arc::new(MiniDualSchemeFixture::dual_engine());
    let host = AsyncEngineHost::new(Arc::clone(&eng));
    let pinned = host.pin_candidate_at(InputScheme::Tiger, "jpmn", "測試", 1).unwrap();
    let hidden = host.hide_candidate(InputScheme::Tiger, Some("jpmn"), "代碼").unwrap();
    assert_eq!((pinned.surface.as_str(), pinned.kind, pinned.pin_slot), ("测试", CandidateOverrideKind::Pin, 1));
    assert_eq!((hidden.surface.as_str(), hidden.kind), ("代码", CandidateOverrideKind::Hide));
    assert_eq!(host.list_candidate_overrides(Some(InputScheme::Tiger)).len(), 2);

    for (trad, exp_pin, exp_hide) in [(false, "测试", "代码"), (true, "測試", "代碼")] {
        let sid = host.create_session(DecodeConfig { traditional_output: trad, ..tiger_cfg() });
        let mut snap = None;
        for ch in "jpmn".chars() {
            snap = host.process_key(sid, KeyAction::Char { ch }, false);
        }
        let snap = snap.unwrap();
        assert_eq!(snap.candidates[0].text, exp_pin);
        assert!(snap.candidates.iter().all(|c| c.text != exp_hide));
        if trad {
            assert!(host.unpin_candidate(InputScheme::Tiger, "jpmn", "測試").unwrap());
            assert!(host.unhide_candidate(InputScheme::Tiger, Some("jpmn"), "代碼").unwrap());
            assert!(host.snapshot(sid).unwrap().candidates.iter().any(|c| c.text == "代碼"));
        }
    }

    // 3. Traditional dict char (`車`), Traditional FastPhrase (`代碼`) Hide/Pin/dedup, and sync-imported Trad Pin.
    let mut trad_eng = Engine::from_parts(
        "...\n车\t500000\tjuyc\n車\t400000\tjuyc\n巨\t300000\tjuyc\n代\t200000\tjp\n码\t200000\tmn\n马\t150000\tmn\n测\t40000\tko\n试\t40000\tsp\n",
        "rust\trust\t-7.6\t1\n",
        "U\t车\t-4.0\nU\t車\t-4.2\nU\t巨\t-5.0\nU\t代\t-5.0\nU\t码\t-5.0\nU\t马\t-5.5\nU\t测\t-4.2\nU\t试\t-4.2\n",
    ).unwrap().with_mohu_zrm_yaml("...\n车\t500000\tjuyc\n車\t400000\tjuyc\n巨\t300000\tjuyc\n").unwrap();
    trad_eng.set_fast_phrases_for_scheme(
        InputScheme::Tiger,
        FastPhraseTable::from_tsv_for_scheme("jpmn\t代碼\njpmn\t代码\n", InputScheme::Tiger),
    );
    trad_eng.hide_candidate(InputScheme::MohuZrm, Some("juyc"), "車").unwrap();
    let mut sm = Session::new(mohu_cfg());
    let snap_juyc = type_keys(&mut sm, &trad_eng, "juyc");
    assert_eq!(snap_juyc.candidates[0].text, "巨");
    assert!(snap_juyc.candidates.iter().all(|c| c.text != "车" && c.text != "車"));

    trad_eng.pin_candidate_at(InputScheme::Tiger, "jpmn", "测试", 3).unwrap();
    let mut st = Session::new(DecodeConfig { enable_fast_phrases: true, traditional_output: true, ..tiger_cfg() });
    let snap_t = type_keys(&mut st, &trad_eng, "jpmn");
    assert_eq!(snap_t.candidates.get(2).map(|c| c.text.as_str()), Some("測試"));
    assert_eq!(snap_t.candidates.iter().filter(|c| c.text == "代碼").count(), 1);

    // Sync-imported Traditional Pin canonicalized so subsequent Hide overrides it + Traditional learning purged.
    let db_dir = TempDirGuard::new("trad_sync_hide");
    trad_eng.reopen_user_store(Some(&db_dir.0)).unwrap();
    let store = trad_eng.user_store();
    assert!(!store.record_personal_entity("jpmn", "代碼", Some(4.0)).is_empty());
    let peer_snap = UserSyncSnapshot {
        version: 5, exported_at_secs: 1_900_000_010,
        candidate_overrides: vec![UserSyncCandidateOverride {
            scheme_code: "jpmn".into(), surface: "代碼".into(), op_kind: 1, pin_slot: 1,
            updated_at: 1_900_000_010, write_gen: 1,
        }],
        personal_entities: vec![UserSyncPersonalEntity {
            raw_code: "jpmn".into(), surface: "代碼".into(), confirmations: 3, effective_weight: 4.5,
            orig_weight: Some(4.5), updated_at: 1_900_000_010, write_gen: 1,
        }],
        ..UserSyncSnapshot::default()
    };
    store.import_sync_snapshot(&peer_snap).unwrap();
    trad_eng.hide_candidate(InputScheme::Tiger, Some("jpmn"), "代碼").unwrap();
    assert!(store.lookup_personal_entities_with_half_life_ticks("jpmn", 10_000).is_empty());
    let mut s_check = Session::new(DecodeConfig { enable_fast_phrases: true, ..tiger_cfg() });
    assert!(type_keys(&mut s_check, &trad_eng, "jpmn").candidates.iter().all(|c| c.text != "代码" && c.text != "代碼"));

    // 4. Smart Amend filters hidden candidates, blocks concurrent Hide, and checks aux/base codes on Space.
    let eng_am = MiniDualSchemeFixture::dual_engine();
    eng_am.hide_candidate(InputScheme::Tiger, Some("jr"), "仅").unwrap();
    let mut s5 = Session::new(DecodeConfig { enable_smart_amend: true, ..tiger_cfg() });
    type_keys(&mut s5, &eng_am, "jr");
    let left_snap = s5.handle_key(&eng_am, KeyAction::Left);
    assert!(left_snap.candidates.iter().all(|c| c.text != "仅"));
    let target_idx = left_snap.candidates.len().min(2) - 1;
    let target_ch = left_snap.candidates[target_idx].text.clone();
    eng_am.hide_candidate(InputScheme::Tiger, Some("jr"), &target_ch).unwrap();
    let after_stale = s5.handle_key(&eng_am, KeyAction::SelectCandidate { index: target_idx + 1 });
    assert!(!after_stale.candidates.is_empty() && after_stale.candidates.iter().all(|c| c.text != target_ch));

    for hide_code in ["qyo", "qy"] {
        let eng_m = MiniDualSchemeFixture::dual_engine();
        let mut s7 = Session::new(DecodeConfig { enable_smart_amend: true, ..mohu_cfg() });
        type_keys(&mut s7, &eng_m, "qy");
        s7.handle_key(&eng_m, KeyAction::Left);
        assert_eq!(s7.handle_key(&eng_m, KeyAction::Char { ch: 'o' }).candidates[0].text, "晴");
        eng_m.hide_candidate(InputScheme::MohuZrm, Some(hide_code), "晴").unwrap();
        let sp = s7.handle_key(&eng_m, KeyAction::Space);
        assert_eq!((sp.committed, sp.active_key_count), (None, 2));
    }
}

/// P1-4a: Three-gate lattice admission rescue (Gate 1 cruise_only_prefix + `jx:您` iron guard,
/// Gate 2 `slot_caps` union without evicting rank-64, Gate 3 `edge_node_limit` exemption)
/// plus MohuZrm Pass-1 `is_regime_fallback` conservative jump.
#[test]
fn p1_4a_three_gate_lattice_rescue_jx_guard_and_mohu_fallback() {
    // Gate 1: confirmed entity aligns through MohuZrm `cruise_only_prefix` (`车=juab`), 1-hit draft does NOT.
    let eng = MiniDualSchemeFixture::dual_engine();
    let key_juti = format!("{MOHU_ZRM_CODE_PREFIX}juti");
    eng.user_store().record_draft_or_promote_with_half_life_ticks(&key_juti, "车体", Some(4.0), 10_000);
    let mut s = Session::new(mohu_cfg());
    assert!(type_keys(&mut s, &eng, "juti").candidates.iter().all(|c| c.text != "车体"));
    eng.user_store().record_draft_or_promote_with_half_life_ticks(&key_juti, "车体", Some(8.5), 10_000);
    s.reset(true, &eng);
    assert_eq!(type_keys(&mut s, &eng, "juti").candidates[0].text, "车体");

    // Gate 1 Iron Guard: Tiger `jx:您` stays rejected even if seeded directly as confirmed entity.
    for _ in 0..2 {
        eng.user_store().record_personal_entity("jxjpmn", "您代码", Some(6.0));
    }
    let mut ts = Session::new(tiger_cfg());
    assert_eq!(type_keys(&mut ts, &eng, "jxjpmn").candidates[0].text, "你代码");

    // Gate 2 + Gate 3: rank-138 `䶮` rescued past scan_limit=128 & edge_node_limit without evicting regular top-1.
    let (big_eng, _) = build_mohu_136_bucket_engine(false);
    let mut bs = Session::new(mohu_cfg());
    let before = type_keys(&mut bs, &big_eng, "woba");
    assert!(before.candidates.iter().all(|c| !c.text.contains('䶮')));
    let regular_top1 = before.candidates[0].text.clone();
    let key_ba = format!("{MOHU_ZRM_CODE_PREFIX}ba");
    for _ in 0..3 {
        big_eng.user_store().record_commit(&[span_rec(Some('我'), &key_ba, "䶮", None, Some(3.0))], "我䶮");
    }
    bs.reset(true, &big_eng);
    let after = type_keys(&mut bs, &big_eng, "woba");
    assert!(after.candidates.iter().any(|c| c.text == "我䶮") && after.candidates.iter().any(|c| c.text == regular_top1));

    // Gate 2 non-eviction: rescued rank-129 never evicts ordinary rank-64 (strongest unigram).
    let (ev_eng, chars) = build_mohu_136_bucket_engine(true);
    let (rank2, rank64, rank129) = (chars[1], chars[63], chars[128]);
    for ch in [rank2, rank129] {
        let mut r = span_rec(None, &key_ba, &ch.to_string(), None, Some(0.35));
        r.is_modality_or_case_override = true;
        ev_eng.user_store().record_commit(&[r], &ch.to_string());
    }
    let mut s9 = Session::new(DecodeConfig { page_size: 80, ..mohu_cfg() });
    let snap9 = type_keys(&mut s9, &ev_eng, "ba");
    assert_eq!(snap9.candidates[0].text, rank64.to_string());
    assert!(snap9.candidates.iter().any(|c| c.text == rank129.to_string()));

    // MohuZrm Pass-1 Primary4 fallback sets `is_regime_fallback = true` with conservative <= 2.2 jump.
    let fb_eng = Engine::from_parts_for_scheme(
        "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n代\t900000\tdadr\n码\t900000\tmass\n打\t800000\tdasd\n马\t800000\tmaaa\n饕\t50000\tdama\n",
        "",
        "U\t代\t-3.5\nU\t码\t-3.5\nU\t打\t-4.0\nU\t马\t-4.0\nU\t饕\t-9.0\nB\t代码\t-0.9\nW\t代码\t2.4\n",
        InputScheme::MohuZrm,
    ).unwrap();
    let mut fs = Session::new(DecodeConfig { page_size: 9, ..mohu_cfg() });
    let snap = type_keys(&mut fs, &fb_eng, "dama");
    assert_eq!(snap.candidates[0].text, "代码");
    let fb_idx = snap.candidates.iter().position(|c| c.text == "饕").expect("Pass-1 fallback 饕");
    assert!(snap.candidates[fb_idx].is_regime_fallback && !snap.candidates[0].is_regime_fallback);
    assert_eq!(fs.handle_key(&fb_eng, KeyAction::SelectCandidate { index: fb_idx + 1 }).committed.as_deref(), Some("饕"));
    assert!(fb_eng.user_store_summary().top_habits.iter().all(|h| h.net_delta <= 3.0));
}

/// P1-4b: Real `TGRLM06-Max + TGRNN03-10L` end-to-end 3-4 char OOV proper noun flip & PrefixReuse parity.
#[test]
fn p1_4b_real_tgrnn03_10l_oov_proper_noun_flip_and_prefix_reuse_parity() {
    let data_dir = repo_data_dir();
    if !data_dir.join("mohu_zrm.dict.yaml").is_file() {
        return;
    }
    let find_model = |env_k: &str, name: &str| {
        std::env::var(env_k).ok().map(PathBuf::from).filter(|p| p.is_file())
            .or_else(|| { let p = data_dir.join(name); p.is_file().then_some(p) })
    };
    let (Some(fg), Some(nn)) = (
        find_model("TIGER_FIVEGRAM_BIN", "tiger-fivegram-tgrlm06-max.bin"),
        find_model("TIGER_NEURAL_BIN", "tiger-qwen3-tgrnn03-10l.tgrnn"),
    ) else {
        return;
    };

    let tmp = TempDirGuard::new("real_tgrnn03_10l");
    let eng = Engine::load_from_dir_with_options(
        &data_dir, Some(&tmp.0), ModelSelection::Path(&fg), &[], ModelSelection::Path(&nn), &[],
    ).unwrap();
    assert!(eng.has_fivegram() && eng.has_neural());

    for (code, surf, w) in [("qygfda", "晴跟打", 5.0), ("qidjwuyu", "奇蛋物语", 5.5)] {
        let key = format!("{MOHU_ZRM_CODE_PREFIX}{code}");
        for _ in 0..2 {
            eng.user_store().record_personal_entity(&key, surf, Some(w));
        }
    }
    for (keys, expected) in [
        ("qygfda", "晴跟打"),
        ("qidjwuyu", "奇蛋物语"),
        ("wogzqygfdatvjmleqidjwuyu", "我给晴跟打推荐了奇蛋物语"),
    ] {
        let mut s_inc = Session::new(mohu_cfg());
        let inc = type_keys(&mut s_inc, &eng, keys);
        let mut s_cold = Session::new(mohu_cfg());
        let cold = s_cold.handle_sequence_fast(&eng, keys);
        assert_eq!(inc.candidates[0].text, expected, "TGRNN03-10L OOV flip failed for {keys}");
        assert_eq!(inc.candidates[0].text, cold.candidates[0].text);
        assert!((inc.candidates[0].score - cold.candidates[0].score).abs() < 1e-6);
    }
}

fn load_real_3gram_temp_engine(prefix: &str) -> Option<(Engine, TempDirGuard)> {
    let data_dir = repo_data_dir();
    if !data_dir.join("core.tigerdict").is_file() || !data_dir.join("mohu_zrm.dict.yaml").is_file() {
        return None;
    }
    let tmp = TempDirGuard::new(prefix);
    let eng = Engine::load_from_dir_with_options(
        &data_dir,
        Some(&tmp.0),
        ModelSelection::Disabled,
        &[],
        ModelSelection::Disabled,
        &[],
    )
    .unwrap();
    Some((eng, tmp))
}

fn assert_prefix_reuse_bit_exact(eng: &Engine, cfg: &DecodeConfig, keys: &str) {
    let mut s_inc = Session::new(cfg.clone());
    let inc = type_keys(&mut s_inc, eng, keys);
    let mut s_cold = Session::new(cfg.clone());
    let cold = s_cold.handle_sequence_fast(eng, keys);
    let inc_top: Vec<(&str, i64)> = inc
        .candidates
        .iter()
        .take(5)
        .map(|c| (c.text.as_str(), (c.score * 1e6).round() as i64))
        .collect();
    let cold_top: Vec<(&str, i64)> = cold
        .candidates
        .iter()
        .take(5)
        .map(|c| (c.text.as_str(), (c.score * 1e6).round() as i64))
        .collect();
    assert_eq!(inc_top, cold_top, "PrefixReuse mismatch vs cold decode on `{keys}`");
}

/// Step 1 E2E Scenario 1: Standard Tiger 3/4-code selection -> canonical 2-code entity storage ->
/// bidirectional hit on 3/4-code, 2-code, and embedded long sentences + explicit 3/4-code non-match
/// guard + M6 negative-feedback isolation + atomic Backspace undo.
#[test]
fn step1_e2e_s1_tiger_multicode_projection_and_m6_isolation() {
    let Some((eng, _tmp)) = load_real_3gram_temp_engine("step1_s1") else {
        return;
    };
    let cfg = DecodeConfig { page_size: 9, ..tiger_cfg() };

    let mut s = Session::new(cfg.clone());
    let snap = type_keys(&mut s, &eng, "ljehhbhxhh");
    assert_ne!(snap.candidates[0].text, "茶夹心卷");
    let pick_idx = snap
        .candidates
        .iter()
        .position(|c| c.text == "茶夹心卷")
        .expect("茶夹心卷 should be selectable on ljehhbhxhh");
    assert_eq!(
        s.handle_key(&eng, KeyAction::SelectCandidate { index: pick_idx + 1 })
            .committed
            .as_deref(),
        Some("茶夹心卷")
    );

    // Persisted under canonical 2-code `ljhhhxhh`.
    assert!(
        eng.user_store()
            .lookup_personal_entities_with_half_life_ticks("ljhhhxhh", 10_000)
            .iter()
            .any(|(surf, _, _)| surf == "茶夹心卷")
    );

    // Bidirectional hit: 3/4-code, 2-code, and embedded long sentences all flip to `#1`.
    for (keys, expected) in [
        ("ljehhbhxhh", "茶夹心卷"),
        ("ljhhhxhh", "茶夹心卷"),
        ("tueqhdeljehhbhxhh", "我想吃茶夹心卷"),
        ("ufeljehhbhxhh", "抹茶夹心卷"),
    ] {
        let mut s_chk = Session::new(cfg.clone());
        let out = type_keys(&mut s_chk, &eng, keys);
        assert_eq!(out.candidates[0].text, expected, "expected `#1 {expected}` for `{keys}`");
    }

    // Explicit 3-code for a DIFFERENT char (`ljv` = `花`, not `茶`): must NEVER project to `茶夹心卷`.
    let out_diff = type_keys(&mut Session::new(cfg.clone()), &eng, "ljvhhbhxhh");
    assert!(out_diff.candidates.iter().all(|c| c.text != "茶夹心卷"));

    // M6 isolation: 2-code negative feedback on `ljhhhxhh` must NOT bleed into 3/4-code `ljehhbhxhh`.
    let score_before = type_keys(&mut Session::new(cfg.clone()), &eng, "ljehhbhxhh").candidates[0].score;
    eng.user_store().record_paired_correction("ljhhhxhh", "茶夹心卷", "花夹心悦");
    let score_after = type_keys(&mut Session::new(cfg.clone()), &eng, "ljehhbhxhh").candidates[0].score;
    assert!(
        (score_before - score_after).abs() < 1e-9,
        "M6 violation: 2-code negative feedback bled into 3-code ljehhbhxhh ({score_before} -> {score_after})"
    );

    // Atomic Backspace rollback removes canonical 2-code entity.
    for _ in 0..4 {
        s.handle_key(&eng, KeyAction::Backspace);
    }
    assert!(
        eng.user_store()
            .lookup_personal_entities_with_half_life_ticks("ljhhhxhh", 10_000)
            .is_empty()
    );
}

/// Step 1 E2E Scenario 2: Tiger 2-code standalone Rule 1 (`mztcqnsw -> 奇蛋物语`),
/// 10-char long-sentence Smart Amend Rule 3 (stage 4-char draft -> 2nd long-sentence `#2` runner-up
/// -> `<2>` promotion -> 3rd long-sentence & standalone `#1` -> `<BS>` atomic rollback),
/// plus synthesized embedded draft seam (`is_synthetic_draft` preserves `staged_jump.max(2.2)`).
#[test]
fn step1_e2e_s2_qidanwuyu_rule1_rule3_embedded_draft_promotion_and_undo() {
    let Some((eng_r1, _tmp1)) = load_real_3gram_temp_engine("step1_s2_r1") else {
        return;
    };
    let cfg = DecodeConfig { page_size: 9, enable_smart_amend: true, ..tiger_cfg() };

    // Part A: Rule 1 standalone `mztcqnsw` 1-step promotion to 4-char entity (via retype or candidate pick).
    let mut s1 = Session::new(cfg.clone());
    let snap1 = type_keys(&mut s1, &eng_r1, "mztcqnsw");
    assert_eq!(snap1.candidates[0].text, "丹霞物语");
    if let Some(pick_q) = snap1.candidates.iter().position(|c| c.text == "奇蛋物语") {
        assert_eq!(
            s1.handle_key(&eng_r1, KeyAction::SelectCandidate { index: pick_q + 1 })
                .committed
                .as_deref(),
            Some("奇蛋物语")
        );
    } else {
        s1.handle_key(&eng_r1, KeyAction::Space);
        for _ in 0..4 {
            s1.handle_key(&eng_r1, KeyAction::Backspace);
        }
        assert_eq!(type_keys(&mut s1, &eng_r1, "mzktcqnsw").candidates[0].text, "奇蛋物语");
        assert_eq!(s1.handle_key(&eng_r1, KeyAction::Space).committed.as_deref(), Some("奇蛋物语"));
    }
    assert!(
        eng_r1
            .user_store()
            .lookup_personal_entities_with_half_life_ticks("mztcqnsw", 10_000)
            .iter()
            .any(|(surf, _, _)| surf == "奇蛋物语")
    );
    assert_eq!(type_keys(&mut Session::new(cfg.clone()), &eng_r1, "mztcqnsw").candidates[0].text, "奇蛋物语");
    for _ in 0..4 {
        s1.handle_key(&eng_r1, KeyAction::Backspace);
    }
    assert!(
        eng_r1
            .user_store()
            .lookup_personal_entities_with_half_life_ticks("mztcqnsw", 10_000)
            .is_empty()
    );

    // Part B: Rule 3 10-char Smart Amend -> 4-char draft -> 2nd long sentence `#2` -> `<2>` promote -> 3rd `#1` -> `<BS>` atomic undo.
    let Some((eng_r3, _tmp2)) = load_real_3gram_temp_engine("step1_s2_r3") else {
        return;
    };
    let mut s_am = Session::new(cfg.clone());
    let pre_am = type_keys(&mut s_am, &eng_r3, "jntkokjgahuqmztcqnsw");
    assert_eq!(pre_am.candidates[0].text, "什么时候来看丹霞物语");
    s_am.handle_key(&eng_r3, KeyAction::FocusAmendSpan { span_index: 6 });
    s_am.handle_key(&eng_r3, KeyAction::Char { ch: 'k' });
    let after_pin1 = s_am.handle_key(&eng_r3, KeyAction::SelectCandidate { index: 1 });
    if after_pin1.candidates[0].text != "什么时候来看奇蛋物语" {
        // Under pure 3-gram, also pin span 7 (`tc` -> `蛋`) if `霞` stayed.
        let s7 = s_am.handle_key(&eng_r3, KeyAction::FocusAmendSpan { span_index: 7 });
        let egg_idx = s7.candidates.iter().position(|c| c.text == "蛋").unwrap_or(0);
        s_am.handle_key(&eng_r3, KeyAction::SelectCandidate { index: egg_idx + 1 });
    }
    assert_eq!(
        s_am.handle_key(&eng_r3, KeyAction::Space).committed.as_deref(),
        Some("什么时候来看奇蛋物语")
    );
    assert!(
        eng_r3
            .user_store()
            .lookup_personal_entities_with_half_life_ticks("mztc", 10_000)
            .iter()
            .any(|(surf, _, _)| surf == "奇蛋"),
        "Rule 3 must persist 2-char entity mztc -> 奇蛋"
    );
    assert!(
        eng_r3.user_store().has_active_draft_phrase("mztcqnsw", "奇蛋物语"),
        "Rule 3 must stage 4-char draft mztcqnsw -> 奇蛋物语"
    );

    // 2nd typing: `#1` stays unhijacked (`什么时候来看丹霞物语`), `#2` surfaces `什么时候来看奇蛋物语`.
    let mut s2 = Session::new(cfg.clone());
    let snap2 = type_keys(&mut s2, &eng_r3, "jntkokjgahuqmztcqnsw");
    assert_eq!(snap2.candidates[0].text, "什么时候来看丹霞物语");
    assert_eq!(snap2.candidates[1].text, "什么时候来看奇蛋物语");
    assert!(snap2.candidates[1].score < snap2.candidates[0].score);

    // New long sentence (`今天来看...`) also surfaces `#2` runner-up before promotion.
    let snap2_other = type_keys(&mut Session::new(cfg.clone()), &eng_r3, "jafmahuqmztcqnsw");
    assert_eq!(snap2_other.candidates[1].text, "今天来看奇蛋物语");

    // Select `#2` -> promotes `mztcqnsw -> 奇蛋物语` to permanent entity.
    assert_eq!(
        s2.handle_key(&eng_r3, KeyAction::SelectCandidate { index: 2 })
            .committed
            .as_deref(),
        Some("什么时候来看奇蛋物语")
    );
    assert!(
        eng_r3
            .user_store()
            .lookup_personal_entities_with_half_life_ticks("mztcqnsw", 10_000)
            .iter()
            .any(|(surf, w, _)| surf == "奇蛋物语" && *w >= 4.0)
    );
    assert!(!eng_r3.user_store().has_active_draft_phrase("mztcqnsw", "奇蛋物语"));

    // 3rd typing: original 10-char, new 8-char, and standalone 4-char ALL become `#1`!
    assert_eq!(
        type_keys(&mut Session::new(cfg.clone()), &eng_r3, "jntkokjgahuqmztcqnsw").candidates[0].text,
        "什么时候来看奇蛋物语"
    );
    assert_eq!(
        type_keys(&mut Session::new(cfg.clone()), &eng_r3, "jafmahuqmztcqnsw").candidates[0].text,
        "今天来看奇蛋物语"
    );
    assert_eq!(
        type_keys(&mut Session::new(cfg.clone()), &eng_r3, "mztcqnsw").candidates[0].text,
        "奇蛋物语"
    );

    // Atomic `<BS>` rollback deletes promoted entity AND restores the 1-hit draft!
    s2.handle_key(&eng_r3, KeyAction::Backspace);
    assert!(
        eng_r3
            .user_store()
            .lookup_personal_entities_with_half_life_ticks("mztcqnsw", 10_000)
            .is_empty(),
        "<BS> must atomically remove promoted entity"
    );
    assert!(
        eng_r3.user_store().has_active_draft_phrase("mztcqnsw", "奇蛋物语"),
        "<BS> must atomically restore displaced 1-hit draft"
    );

    // Part C: Synthesized embedded draft seam (`is_synthetic_draft == true`, tight `#1/#2` gap)
    // must preserve `staged_jump.max(2.2)` instead of collapsing to 1.0 nat!
    let Some((eng_syn, _tmp3)) = load_real_3gram_temp_engine("step1_s2_syn") else {
        return;
    };
    let mcfg = DecodeConfig { page_size: 9, ..mohu_cfg() };
    let key_qd = format!("{MOHU_ZRM_CODE_PREFIX}qidjwuyu");
    eng_syn.user_store().record_draft_or_promote_with_half_life_ticks(&key_qd, "奇蛋物语", Some(0.0), 10_000);
    let mut ms = Session::new(mcfg.clone());
    let msnap = type_keys(&mut ms, &eng_syn, "ufmeuihbllkjqidjwuyu");
    assert!(
        msnap.candidates[1].text.ends_with("奇蛋物语"),
        "expected embedded draft runner-up ending with 奇蛋物语, got {}",
        msnap.candidates[1].text
    );
    assert!(msnap.candidates[1].is_synthetic_draft, "MohuZrm 10-char embedded draft should be synthesized");
    assert!(
        ms.handle_key(&eng_syn, KeyAction::SelectCandidate { index: 2 })
            .committed
            .as_deref()
            .is_some_and(|c| c.ends_with("奇蛋物语"))
    );
    let ents = eng_syn
        .user_store()
        .lookup_personal_entities_with_half_life_ticks(&key_qd, 10_000);
    let promoted_w = ents.iter().find(|(s, _, _)| s == "奇蛋物语").map(|(_, w, _)| *w).unwrap_or(0.0);
    assert!(
        promoted_w >= 3.99,
        "synthesized embedded draft promotion must use >= 2.2-nat floor (weight >= 4.0), got {promoted_w:.3}"
    );
    assert!(
        type_keys(&mut Session::new(mcfg.clone()), &eng_syn, "ufmeuihbllkjqidjwuyu").candidates[0]
            .text
            .ends_with("奇蛋物语")
    );
    assert_eq!(
        type_keys(&mut Session::new(mcfg), &eng_syn, "qidjwuyu").candidates[0].text,
        "奇蛋物语"
    );
    ms.handle_key(&eng_syn, KeyAction::Backspace);
    assert!(
        eng_syn
            .user_store()
            .lookup_personal_entities_with_half_life_ticks(&key_qd, 10_000)
            .is_empty()
    );
    assert!(eng_syn.user_store().has_active_draft_phrase(&key_qd, "奇蛋物语"));
}

/// Step 1 E2E Scenario 3: MohuZrm long-sentence overlapping Smart Amend (`我想吃差价新卷` -> pin `茶` + `夹`)
/// coalesces into a single 4-char entity `mohu_zrm:iajwxnjr -> 茶夹心卷`, emits zero 3-char fragments
/// and zero transient `加薪卷` negative feedback, and rolls back atomically on Backspace.
#[test]
fn step1_e2e_s3_mohu_overlapping_smart_amend_merge_and_no_transient_reject() {
    let mohu_yaml = concat!(
        "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
        "我\t900000\twotu\n想\t900000\txdeq\n吃\t900000\tiide\n",
        "差\t800000\tiagu\n茶\t600000\tialj\n",
        "价\t800000\tjwjj\n加\t750000\tjwsd\n夹\t500000\tjwhh\n",
        "新\t800000\txnie\n薪\t700000\txnlc\n心\t750000\txnhx\n",
        "卷\t800000\tjrhh\n",
        "太\t800000\ttlmi\n大\t800000\tdamd\n了\t900000\tlerl\n",
        "赚\t800000\tvroh\n取\t800000\tquqr\n",
    );
    let mohu_lm = concat!(
        "U\t我\t-3.5\nU\t想\t-4.0\nU\t吃\t-4.5\nU\t差\t-4.5\nU\t茶\t-5.5\n",
        "U\t价\t-4.5\nU\t加\t-4.8\nU\t夹\t-6.5\nU\t新\t-4.5\nU\t薪\t-5.5\nU\t心\t-4.8\nU\t卷\t-7.5\n",
        "U\t太\t-4.0\nU\t大\t-4.0\nU\t了\t-3.0\nU\t赚\t-4.5\nU\t取\t-4.5\n",
        "B\t我想\t-1.0\nB\t想吃\t-1.0\nB\t吃差\t-1.8\nB\t差价\t-0.8\nB\t价新\t-1.5\n",
        "B\t茶加\t-1.2\nB\t加薪\t-0.8\nB\t夹心\t-0.8\nB\t太大\t-1.0\nB\t大了\t-1.0\nB\t赚取\t-1.0\n",
        "W\t我想\t2.0\nW\t想吃\t2.0\nW\t差价\t2.5\nW\t加薪\t2.5\nW\t夹心\t2.0\nW\t太大\t2.0\nW\t赚取\t2.0\n",
    );
    let eng = Engine::from_parts_for_scheme(mohu_yaml, "", mohu_lm, InputScheme::MohuZrm).unwrap();
    let cfg = DecodeConfig { page_size: 9, enable_smart_amend: true, ..mohu_cfg() };
    let mut s = Session::new(cfg.clone());
    let init = type_keys(&mut s, &eng, "woxdiiiajwxnjr");
    assert_eq!(init.candidates[0].text, "我想吃差价新卷");

    s.handle_key(&eng, KeyAction::FocusAmendSpan { span_index: 3 });
    s.handle_key(&eng, KeyAction::Char { ch: 'l' });
    let mid = s.handle_key(&eng, KeyAction::Char { ch: 'j' });
    assert_eq!(mid.candidates[0].text, "我想吃茶加薪卷");
    s.handle_key(&eng, KeyAction::FocusAmendSpan { span_index: 4 });
    s.handle_key(&eng, KeyAction::Char { ch: 'h' });
    let after_pins = s.handle_key(&eng, KeyAction::Char { ch: 'h' });
    assert_eq!(after_pins.candidates[0].text, "我想吃茶夹心卷");
    assert_eq!(
        s.handle_key(&eng, KeyAction::Space).committed.as_deref(),
        Some("我想吃茶夹心卷")
    );

    let k4 = format!("{MOHU_ZRM_CODE_PREFIX}iajwxnjr");
    let k3a = format!("{MOHU_ZRM_CODE_PREFIX}iajwxn");
    let k3b = format!("{MOHU_ZRM_CODE_PREFIX}jwxnjr");
    assert!(
        eng.user_store()
            .lookup_personal_entities_with_half_life_ticks(&k4, 10_000)
            .iter()
            .any(|(surf, _, _)| surf == "茶夹心卷")
    );
    assert!(eng.user_store().lookup_personal_entities_with_half_life_ticks(&k3a, 10_000).is_empty());
    assert!(eng.user_store().lookup_personal_entities_with_half_life_ticks(&k3b, 10_000).is_empty());

    let sync = eng.export_sync_snapshot();
    assert!(
        sync.negative_feedback
            .iter()
            .any(|nf| nf.raw_code == k4 && nf.rejected_surface == "差价新卷" && nf.preferred_surface == "茶夹心卷")
    );
    assert!(
        sync.negative_feedback
            .iter()
            .all(|nf| !nf.rejected_surface.contains("加薪")),
        "transient intermediate `加薪卷` must never enter negative_feedback"
    );

    assert_eq!(
        type_keys(&mut Session::new(cfg.clone()), &eng, "woxdiiiajwxnjr").candidates[0].text,
        "我想吃茶夹心卷"
    );
    // Anti-hijack: `差价太大了` / `赚取差价` remain unhijacked.
    assert_eq!(type_keys(&mut Session::new(cfg.clone()), &eng, "iajwtldale").candidates[0].text, "差价太大了");
    assert_eq!(type_keys(&mut Session::new(cfg), &eng, "vrquiajw").candidates[0].text, "赚取差价");

    // Atomic Backspace rollback.
    for _ in 0..7 {
        s.handle_key(&eng, KeyAction::Backspace);
    }
    assert!(eng.user_store().lookup_personal_entities_with_half_life_ticks(&k4, 10_000).is_empty());
    assert!(eng.export_sync_snapshot().negative_feedback.is_empty());
}

/// Step 1 E2E Scenario 4: MohuZrm partial-tail retype (`抹茶加新卷` `<BS>×3` -> `夹心卷`)
/// absorbs isolated `卷` via Rule 2 into 3-char `mohu_zrm:jwxnjr -> 夹心卷`, flips `抹茶夹心卷` to `#1`,
/// and rolls back atomically on Backspace.
#[test]
fn step1_e2e_s4_mohu_partial_tail_retype_rule2_absorb_juan() {
    let mohu_yaml = concat!(
        "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
        "抹\t900000\tmouf\n茶\t900000\tialj\n",
        "加\t900000\tjwsd\n夹\t500000\tjwhh\n",
        "新\t900000\txnie\n心\t500000\txnhx\n",
        "卷\t900000\tjrhh\n",
    );
    let mohu_lm = concat!(
        "U\t抹\t-4.0\nU\t茶\t-4.0\nU\t加\t-4.0\nU\t夹\t-5.5\nU\t新\t-4.0\nU\t心\t-5.5\nU\t卷\t-7.5\n",
        "B\t抹茶\t-1.0\nB\t加新\t-1.2\nB\t夹心\t-1.5\n",
        "W\t抹茶\t2.0\nW\t夹心\t1.5\n",
    );
    let eng = Engine::from_parts_for_scheme(mohu_yaml, "", mohu_lm, InputScheme::MohuZrm).unwrap();
    let cfg = mohu_cfg();
    let mut s = Session::new(cfg.clone());
    assert_eq!(type_keys(&mut s, &eng, "moiajwxnjr").candidates[0].text, "抹茶加新卷");
    s.handle_key(&eng, KeyAction::Space);
    for _ in 0..3 {
        s.handle_key(&eng, KeyAction::Backspace);
    }
    assert_eq!(type_keys(&mut s, &eng, "jwhhxnhxjrhh").candidates[0].text, "夹心卷");
    assert_eq!(s.handle_key(&eng, KeyAction::Space).committed.as_deref(), Some("夹心卷"));

    let k3 = format!("{MOHU_ZRM_CODE_PREFIX}jwxnjr");
    assert!(
        eng.user_store()
            .lookup_personal_entities_with_half_life_ticks(&k3, 10_000)
            .iter()
            .any(|(surf, _, _)| surf == "夹心卷"),
        "Rule 2 must absorb isolated `卷` into 3-char entity `mohu_zrm:jwxnjr -> 夹心卷`"
    );
    assert_eq!(
        type_keys(&mut Session::new(cfg), &eng, "moiajwxnjr").candidates[0].text,
        "抹茶夹心卷"
    );

    for _ in 0..3 {
        s.handle_key(&eng, KeyAction::Backspace);
    }
    assert!(eng.user_store().lookup_personal_entities_with_half_life_ticks(&k3, 10_000).is_empty());
}

/// Step 1 E2E Scenario 5: Tiger 2-code `花... -> 茶夹心卷` allows 3+ char entity while keeping
/// standalone `lj` strictly `#1 花` and `jx` strictly `#1 你` (with `jx:您` iron-guarded at all lengths).
#[test]
fn step1_e2e_s5_tiger_2code_3plus_entity_guard_and_lj_jx_invariants() {
    let Some((eng, _tmp)) = load_real_3gram_temp_engine("step1_s5") else {
        return;
    };
    let cfg = tiger_cfg();
    let mut s = Session::new(cfg.clone());
    let init = type_keys(&mut s, &eng, "ljhhhxhh");
    assert!(init.candidates[0].text.starts_with('花') && init.candidates[0].text != "茶夹心卷");
    s.handle_key(&eng, KeyAction::Space);
    for _ in 0..4 {
        s.handle_key(&eng, KeyAction::Backspace);
    }
    assert_eq!(type_keys(&mut s, &eng, "ljehhbhxhhz").candidates[0].text, "茶夹心卷");
    s.handle_key(&eng, KeyAction::Space);

    assert!(
        eng.user_store()
            .lookup_personal_entities_with_half_life_ticks("ljhhhxhh", 10_000)
            .iter()
            .any(|(surf, _, _)| surf == "茶夹心卷")
    );
    assert_eq!(type_keys(&mut Session::new(cfg.clone()), &eng, "ljhhhxhh").candidates[0].text, "茶夹心卷");
    assert_eq!(type_keys(&mut Session::new(cfg.clone()), &eng, "lj").candidates[0].text, "花");
    assert_eq!(type_keys(&mut Session::new(cfg.clone()), &eng, "jx").candidates[0].text, "你");

    // `Tiger jx:您` iron guard blocks even 4-char retype `jxhhhxhh -> 您夹心卷`.
    let mut s_jx = Session::new(cfg.clone());
    type_keys(&mut s_jx, &eng, "jxhhhxhh");
    s_jx.handle_key(&eng, KeyAction::Space);
    for _ in 0..4 {
        s_jx.handle_key(&eng, KeyAction::Backspace);
    }
    assert_eq!(type_keys(&mut s_jx, &eng, "jxyhhhbhxhhz").candidates[0].text, "您夹心卷");
    s_jx.handle_key(&eng, KeyAction::Space);
    assert!(
        eng.user_store()
            .lookup_personal_entities_with_half_life_ticks("jxhhhxhh", 10_000)
            .is_empty(),
        "Tiger jx:您 must remain blocked at 4-char entity length"
    );
    assert_eq!(type_keys(&mut Session::new(cfg), &eng, "jx").candidates[0].text, "你");
}

/// Step 1 E2E Scenario 6: Anti-hijack iron rules (`编辑码表`, `费尽千辛万苦`, `今天去买马标` not
/// absorbing `去买马标`, `丹霞地貌` 0 hijacks) + `PrefixReuse` incremental vs cold bit-exact parity.
#[test]
fn step1_e2e_s6_anti_hijack_iron_rules_and_prefix_reuse_bit_exact() {
    let Some((eng, _tmp)) = load_real_3gram_temp_engine("step1_s6") else {
        return;
    };
    let mcfg = DecodeConfig { page_size: 9, ..mohu_cfg() };
    let tcfg = DecodeConfig { page_size: 9, ..tiger_cfg() };

    // 1. `今天去买马标`: retype `码表 -> 马标` must store ONLY `mabc -> 马标`, never `qumlmabc -> 去买马标`.
    let mut s_buy = Session::new(mcfg.clone());
    assert_eq!(type_keys(&mut s_buy, &eng, "jntmqumlmabc").candidates[0].text, "今天去买码表");
    s_buy.handle_key(&eng, KeyAction::Space);
    for _ in 0..2 {
        s_buy.handle_key(&eng, KeyAction::Backspace);
    }
    assert_eq!(type_keys(&mut s_buy, &eng, "manmbcef").candidates[0].text, "马标");
    s_buy.handle_key(&eng, KeyAction::Space);
    let k_mabc = format!("{MOHU_ZRM_CODE_PREFIX}mabc");
    let k_qumlmabc = format!("{MOHU_ZRM_CODE_PREFIX}qumlmabc");
    assert!(
        eng.user_store()
            .lookup_personal_entities_with_half_life_ticks(&k_mabc, 10_000)
            .iter()
            .any(|(s, _, _)| s == "马标")
    );
    assert!(
        eng.user_store()
            .lookup_personal_entities_with_half_life_ticks(&k_qumlmabc, 10_000)
            .is_empty(),
        "must never absorb `去买` into `去买马标`"
    );
    // `编辑码表` remains 0 hijacks!
    assert_eq!(type_keys(&mut Session::new(mcfg.clone()), &eng, "bmjimabc").candidates[0].text, "编辑码表");

    // 2. Learning `费劲` must NEVER hijack `费尽千辛万苦`.
    let k_fzjn = format!("{MOHU_ZRM_CODE_PREFIX}fzjn");
    eng.user_store().record_personal_entity(&k_fzjn, "费劲", Some(5.0));
    assert_eq!(
        type_keys(&mut Session::new(mcfg.clone()), &eng, "fzjnqmxnwjku").candidates[0].text,
        "费尽千辛万苦"
    );

    // 3. Learning `奇蛋` + `奇蛋物语` (Tiger & MohuZrm) must NEVER hijack `丹霞地貌` or `我很无语`.
    eng.user_store().record_personal_entity("mztc", "奇蛋", Some(6.5));
    eng.user_store().record_personal_entity("mztcqnsw", "奇蛋物语", Some(6.5));
    assert_eq!(
        type_keys(&mut Session::new(tcfg.clone()), &eng, "mztcgemu").candidates[0].text,
        "丹霞地貌"
    );
    let k_mohu_qd = format!("{MOHU_ZRM_CODE_PREFIX}qidjwuyu");
    eng.user_store().record_personal_entity(&k_mohu_qd, "奇蛋物语", Some(6.5));
    assert_eq!(
        type_keys(&mut Session::new(mcfg.clone()), &eng, "djxwdimk").candidates[0].text,
        "丹霞地貌"
    );
    assert_eq!(
        type_keys(&mut Session::new(mcfg.clone()), &eng, "wohfwuyu").candidates[0].text,
        "我很无语"
    );

    // 4. PrefixReuse incremental vs cold bit-exact parity across multi-code projection & embedded drafts.
    eng.user_store().record_personal_entity("ljhhhxhh", "茶夹心卷", Some(4.5));
    eng.user_store().record_draft_or_promote_with_half_life_ticks("mztcqnsw", "奇蛋物语", Some(5.5), 10_000);
    let k_m_chajuan = format!("{MOHU_ZRM_CODE_PREFIX}iajwxnjr");
    eng.user_store().record_personal_entity(&k_m_chajuan, "茶夹心卷", Some(5.5));
    assert_prefix_reuse_bit_exact(&eng, &tcfg, "tueqhdeljehhbhxhh");
    assert_prefix_reuse_bit_exact(&eng, &tcfg, "jntkokjgahuqmztcqnsw");
    assert_prefix_reuse_bit_exact(&eng, &mcfg, "woxdiiiajwxnjr");
    assert_prefix_reuse_bit_exact(&eng, &mcfg, "ufmeuihbllkjqidjwuyu");
}

/// Step 1 real `TGRLM06-Max + TGRNN03-10L` end-to-end verification of both cross-worker seams:
/// 1. Tiger 2-code 10-char Smart Amend (`jntkokjgahuqmztcqnsw`) -> 4-char draft -> 2nd `#2` -> `<2>` -> 3rd `#1` + `<BS>` undo;
/// 2. MohuZrm synthesized embedded draft (`ufmeuihbllkjqidjwuyu<2>`) -> weight >= 4.0 -> standalone `qidjwuyu` `#1` + `<BS>` undo;
/// 3. Standard Tiger `ljehhbhxhh<3>` -> canonical `ljhhhxhh` -> `ljehhbhxhh`/`ljhhhxhh`/`tueqhdeljehhbhxhh`/`ufeljehhbhxhh` `#1`.
#[test]
fn step1_real_tgrnn03_10l_seams_end_to_end() {
    let data_dir = repo_data_dir();
    if !data_dir.join("mohu_zrm.dict.yaml").is_file() {
        return;
    }
    let find_model = |env_k: &str, name: &str| {
        std::env::var(env_k)
            .ok()
            .map(PathBuf::from)
            .filter(|p| p.is_file())
            .or_else(|| {
                let p = data_dir.join(name);
                p.is_file().then_some(p)
            })
    };
    let (Some(fg), Some(nn)) = (
        find_model("TIGER_FIVEGRAM_BIN", "tiger-fivegram-tgrlm06-max.bin"),
        find_model("TIGER_NEURAL_BIN", "tiger-qwen3-tgrnn03-10l.tgrnn"),
    ) else {
        return;
    };

    let tmp = TempDirGuard::new("step1_real_10l");
    let eng = Engine::load_from_dir_with_options(
        &data_dir,
        Some(&tmp.0),
        ModelSelection::Path(&fg),
        &[],
        ModelSelection::Path(&nn),
        &[],
    )
    .unwrap();
    let tcfg = DecodeConfig { page_size: 9, enable_smart_amend: true, ..tiger_cfg() };
    let mcfg = DecodeConfig { page_size: 9, enable_smart_amend: true, ..mohu_cfg() };

    // Seam 1A: Tiger 2-code 10-char Smart Amend `丹->奇` -> Rule 3 draft -> 2nd `#2` -> `<2>` -> 3rd `#1` + `<BS>` undo.
    let mut s1 = Session::new(tcfg.clone());
    assert_eq!(type_keys(&mut s1, &eng, "jntkokjgahuqmztcqnsw").candidates[0].text, "什么时候来看丹霞物语");
    s1.handle_key(&eng, KeyAction::FocusAmendSpan { span_index: 6 });
    s1.handle_key(&eng, KeyAction::Char { ch: 'k' });
    let pinned = s1.handle_key(&eng, KeyAction::SelectCandidate { index: 1 });
    assert_eq!(pinned.candidates[0].text, "什么时候来看奇蛋物语");
    assert_eq!(s1.handle_key(&eng, KeyAction::Space).committed.as_deref(), Some("什么时候来看奇蛋物语"));
    assert!(eng.user_store().has_active_draft_phrase("mztcqnsw", "奇蛋物语"));

    let mut s2 = Session::new(tcfg.clone());
    let snap2 = type_keys(&mut s2, &eng, "jntkokjgahuqmztcqnsw");
    assert_eq!(snap2.candidates[0].text, "什么时候来看丹霞物语");
    assert_eq!(snap2.candidates[1].text, "什么时候来看奇蛋物语");
    assert_eq!(
        s2.handle_key(&eng, KeyAction::SelectCandidate { index: 2 }).committed.as_deref(),
        Some("什么时候来看奇蛋物语")
    );
    assert_eq!(type_keys(&mut Session::new(tcfg.clone()), &eng, "jntkokjgahuqmztcqnsw").candidates[0].text, "什么时候来看奇蛋物语");
    assert_eq!(type_keys(&mut Session::new(tcfg.clone()), &eng, "jafmahuqmztcqnsw").candidates[0].text, "今天来看奇蛋物语");
    assert_eq!(type_keys(&mut Session::new(tcfg.clone()), &eng, "mztcqnsw").candidates[0].text, "奇蛋物语");
    assert_eq!(type_keys(&mut Session::new(tcfg.clone()), &eng, "mztcgemu").candidates[0].text, "丹霞地貌");
    assert_prefix_reuse_bit_exact(&eng, &tcfg, "jntkokjgahuqmztcqnsw");
    s2.handle_key(&eng, KeyAction::Backspace);
    assert!(eng.user_store().lookup_personal_entities_with_half_life_ticks("mztcqnsw", 10_000).is_empty());
    assert!(eng.user_store().has_active_draft_phrase("mztcqnsw", "奇蛋物语"));

    // Seam 1B: MohuZrm synthesized embedded draft promotion (`is_synthetic_draft`):
    //   1) Cross-regime (staged in 4-code, promoted in 2-code) strictly respects `CROSS_REGIME_JUMP_CAP_NATS` (<= 2.20);
    //   2) Same-regime (staged in 2-code) uses `staged_jump.max(2.2)` (weight >= 4.0) and flips both long & standalone!
    let key_mqd = format!("{MOHU_ZRM_CODE_PREFIX}qidjwuyu");
    let mut ms_stage = Session::new(mcfg.clone());
    assert_eq!(type_keys(&mut ms_stage, &eng, "qimzdjtcwuqnyusw").candidates[0].text, "奇蛋物语");
    ms_stage.handle_key(&eng, KeyAction::Space);
    let mut ms_cross = Session::new(mcfg.clone());
    let msnap_cross = type_keys(&mut ms_cross, &eng, "ufmeuihbllkjqidjwuyu");
    assert_eq!(msnap_cross.candidates[1].text, "什么时候来看奇蛋物语");
    assert!(msnap_cross.candidates[1].is_synthetic_draft);
    assert_eq!(ms_cross.handle_key(&eng, KeyAction::SelectCandidate { index: 2 }).committed.as_deref(), Some("什么时候来看奇蛋物语"));
    let cross_w = eng.user_store().lookup_personal_entities_with_half_life_ticks(&key_mqd, 10_000)
        .into_iter().find(|(s, _, _)| s == "奇蛋物语").map(|(_, w, _)| w).unwrap_or(0.0);
    assert!(
        cross_w <= tiger_store::CROSS_REGIME_JUMP_CAP_NATS + 1e-6,
        "cross-regime synthesized draft must respect CROSS_REGIME_JUMP_CAP_NATS (<= 2.20), got {cross_w:.3}"
    );
    ms_cross.handle_key(&eng, KeyAction::Backspace);
    assert!(eng.user_store().lookup_personal_entities_with_half_life_ticks(&key_mqd, 10_000).is_empty());
    eng.forget_user_habit_for_scheme("奇蛋物语", Some(InputScheme::MohuZrm)).unwrap();

    // Same-regime 2-code synthesized draft (`regime_tag == 0` / same regime) -> weight >= 4.0 -> flips both long & standalone.
    eng.user_store().record_draft_or_promote_with_half_life_ticks(&key_mqd, "奇蛋物语", Some(0.0), 10_000);
    let mut ms2 = Session::new(mcfg.clone());
    let msnap2 = type_keys(&mut ms2, &eng, "ufmeuihbllkjqidjwuyu");
    assert_eq!(msnap2.candidates[1].text, "什么时候来看奇蛋物语");
    assert!(msnap2.candidates[1].is_synthetic_draft);
    assert_eq!(ms2.handle_key(&eng, KeyAction::SelectCandidate { index: 2 }).committed.as_deref(), Some("什么时候来看奇蛋物语"));
    assert_eq!(type_keys(&mut Session::new(mcfg.clone()), &eng, "ufmeuihbllkjqidjwuyu").candidates[0].text, "什么时候来看奇蛋物语");
    assert_eq!(type_keys(&mut Session::new(mcfg.clone()), &eng, "qidjwuyu").candidates[0].text, "奇蛋物语");
    assert_prefix_reuse_bit_exact(&eng, &mcfg, "ufmeuihbllkjqidjwuyu");
    ms2.handle_key(&eng, KeyAction::Backspace);
    assert!(eng.user_store().lookup_personal_entities_with_half_life_ticks(&key_mqd, 10_000).is_empty());
    assert!(eng.user_store().has_active_draft_phrase(&key_mqd, "奇蛋物语"));

    // Seam 2: Standard Tiger `ljehhbhxhh<3>` -> canonical `ljhhhxhh` -> std/2code/long-sentence `#1`.
    let mut st = Session::new(tcfg.clone());
    let st_snap = type_keys(&mut st, &eng, "ljehhbhxhh");
    let pick_cj = st_snap.candidates.iter().position(|c| c.text == "茶夹心卷").unwrap();
    assert_eq!(st.handle_key(&eng, KeyAction::SelectCandidate { index: pick_cj + 1 }).committed.as_deref(), Some("茶夹心卷"));
    for (keys, exp) in [
        ("ljehhbhxhh", "茶夹心卷"),
        ("ljhhhxhh", "茶夹心卷"),
        ("tueqhdeljehhbhxhh", "我想吃茶夹心卷"),
        ("ufeljehhbhxhh", "抹茶夹心卷"),
        ("lj", "花"),
    ] {
        assert_eq!(type_keys(&mut Session::new(tcfg.clone()), &eng, keys).candidates[0].text, exp);
    }
    assert_prefix_reuse_bit_exact(&eng, &tcfg, "tueqhdeljehhbhxhh");
}
