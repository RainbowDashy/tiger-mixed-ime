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
