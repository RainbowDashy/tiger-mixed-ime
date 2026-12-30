#![allow(dead_code)]

use std::fs;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tiger_core::neural::test_helpers::{build_deterministic_tgrnn03_for_chars, fusion_params};
use tiger_core::neural::TinyTransformerLm;
use tiger_core::{AmendCorrection, AsyncEngineHost, Engine, Session};
use tiger_store::CommitSpanRecord;
use tiger_types::{DecodeConfig, InputScheme, KeyAction, SessionSnapshot};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub struct TempDirGuard(pub PathBuf);

impl TempDirGuard {
    pub fn new(prefix: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let path = std::env::temp_dir().join(format!("tiger_it_{prefix}_{}_{nanos}_{seq}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub fn repo_data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data")
}

pub fn type_keys(session: &mut Session, engine: &Engine, keys: &str) -> SessionSnapshot {
    let mut snap = session.snapshot(engine);
    for ch in keys.chars() {
        snap = session.handle_key(engine, KeyAction::Char { ch });
    }
    snap
}

pub fn mohu_cfg() -> DecodeConfig {
    DecodeConfig {
        input_scheme: InputScheme::MohuZrm,
        enable_user_learning: true,
        enable_fast_phrases: false,
        ..DecodeConfig::default()
    }
}

pub fn tiger_cfg() -> DecodeConfig {
    DecodeConfig {
        input_scheme: InputScheme::Tiger,
        enable_user_learning: true,
        enable_fast_phrases: false,
        ..DecodeConfig::default()
    }
}

pub fn make_amend(
    scheme: InputScheme,
    bare_code: &str,
    rejected: &str,
    preferred: &str,
    span_range: Range<usize>,
    score_gap: Option<f64>,
    regime_tag: u8,
) -> AmendCorrection {
    AmendCorrection {
        scheme,
        bare_code: bare_code.to_string(),
        rejected_surface: rejected.to_string(),
        preferred_surface: preferred.to_string(),
        span_range,
        score_gap,
        regime_tag,
        aux_len: 1,
        left_cjk: None,
    }
}

pub fn span_rec(
    prev_char: Option<char>,
    raw_code: &str,
    surface: &str,
    beaten: Option<&str>,
    jump: Option<f64>,
) -> CommitSpanRecord {
    CommitSpanRecord {
        prev_char,
        raw_code: raw_code.to_string(),
        surface: surface.to_string(),
        beaten_top1_surface: beaten.map(str::to_string),
        is_active_override: true,
        is_modality_or_case_override: false,
        is_standalone_single_cjk: false,
        margin_jump_nats: jump,
    }
}

pub fn build_test_tgrnn03(extra_chars: &[char], char_logits: &[(char, f32)]) -> Vec<u8> {
    build_deterministic_tgrnn03_for_chars([fusion_params(1.0, 0.0, 20.0); 4], extra_chars, char_logits)
}

pub const SYNTH_EN_TSV: &str = "go\tgo\t-5.8\t1\nrust\tRust\t-6.5\t1\n";

const SYNTH_MOHU_YAML: &str = "\
---
columns:
  - text
  - weight
  - code
...
请\t900000\tqyyc\n晴\t200000\tqyoq\n清\t400000\tqysd\n跟\t800000\tgfzg\n打\t900000\tdasd\n\
费\t800000\tfwfb\n劲\t250000\tjjll\n尽\t800000\tjjcd\n千\t800000\tqmps\n辛\t800000\txblx\n\
万\t900000\twjhd\n苦\t800000\tkucg\n马\t800000\tmaaa\n标\t800000\tbcms\n码\t800000\tmass\n\
表\t800000\tbcfe\n编\t800000\tbmsj\n辑\t800000\tjicr\n我\t950000\twopd\n给\t900000\tgejs\n\
推\t800000\ttvsd\n荐\t800000\tjmcd\n了\t950000\tlewg\n奇\t300000\tqidk\n蛋\t300000\tdjcj\n\
物\t800000\twunw\n语\t800000\tyuyw\n丹\t850000\tdjdd\n霞\t850000\txcyx\n今\t900000\tjbri\n\
天\t900000\ttmhd\n他\t900000\ttadr\n她\t850000\ttanv\n它\t800000\ttabg\n的\t990000\tdebs\n\
地\t900000\tditd\n得\t900000\tdesr\n那\t900000\tnaye\n哪\t850000\tnakd\n你\t950000\tnidr\n\
您\t600000\tnixx\n代\t900000\tdadr\n车\t1000\tcecg\n车\t1\tjuab\n具\t800000\tjuba\n\
体\t800000\ttidr\n饕\t50000\ttctu\n";

const SYNTH_MOHU_LM: &str = "\
U\t请\t-3.2\t-0.3\nU\t晴\t-5.8\t-0.3\nU\t清\t-4.5\t-0.3\nU\t跟\t-3.8\t-0.3\nU\t打\t-3.5\t-0.3\n\
U\t费\t-4.2\t-0.3\nU\t劲\t-5.0\t-0.3\nU\t尽\t-4.0\t-0.3\nU\t千\t-4.0\t-0.3\nU\t辛\t-4.5\t-0.3\n\
U\t万\t-3.8\t-0.3\nU\t苦\t-4.2\t-0.3\nU\t马\t-4.0\t-0.3\nU\t标\t-4.2\t-0.3\nU\t码\t-4.0\t-0.3\n\
U\t表\t-4.0\t-0.3\nU\t编\t-4.2\t-0.3\nU\t辑\t-4.5\t-0.3\nU\t我\t-2.8\t-0.3\nU\t给\t-3.4\t-0.3\n\
U\t推\t-4.2\t-0.3\nU\t荐\t-4.5\t-0.3\nU\t了\t-2.6\t-0.3\nU\t奇\t-6.2\t-0.3\nU\t蛋\t-6.2\t-0.3\n\
U\t物\t-4.0\t-0.3\nU\t语\t-4.0\t-0.3\nU\t丹\t-4.2\t-0.3\nU\t霞\t-4.2\t-0.3\nU\t今\t-3.5\t-0.3\n\
U\t天\t-3.5\t-0.3\nU\t他\t-3.0\t-0.3\nU\t她\t-3.4\t-0.3\nU\t它\t-3.8\t-0.3\nU\t的\t-2.2\t-0.3\n\
U\t地\t-3.5\t-0.3\nU\t得\t-3.5\t-0.3\nU\t那\t-3.2\t-0.3\nU\t哪\t-3.8\t-0.3\nU\t你\t-2.8\t-0.3\n\
U\t您\t-4.8\t-0.3\nU\t代\t-4.0\t-0.3\nU\t测\t-4.2\t-0.3\nU\t试\t-4.2\t-0.3\nU\t人\t-3.2\t-0.3\n\
U\t仅\t-4.8\t-0.3\nU\t巾\t-6.5\t-0.3\nU\t进\t-4.2\t-0.3\nU\t写\t-4.2\t-0.3\nU\t车\t-4.0\t-0.3\n\
U\t具\t-6.5\t-0.3\nU\t体\t-4.0\t-0.3\nU\t饕\t-9.0\t-0.3\n\
B\t请跟\t-2.2\nB\t跟打\t-1.8\nB\t费尽\t-1.4\nB\t费劲\t-2.6\nB\t尽千\t-1.6\nB\t千辛\t-1.2\n\
B\t辛万\t-1.2\nB\t万苦\t-1.2\nB\t编辑\t-1.2\nB\t辑码\t-1.8\nB\t码表\t-1.4\nB\t马标\t-3.0\n\
B\t我给\t-1.5\nB\t推荐\t-1.3\nB\t荐了\t-1.6\nB\t丹霞\t-1.4\nB\t霞物\t-2.0\nB\t物语\t-1.4\n\
B\t今天\t-1.3\nB\t代码\t-0.9\nB\t测试\t-0.9\nB\t具体\t-4.0\n\
W\t跟打\t2.0\nW\t费尽\t2.4\nW\t费劲\t2.1\nW\t千辛万苦\t3.2\nW\t编辑\t2.4\nW\t码表\t2.5\n\
W\t马标\t1.9\nW\t推荐\t2.4\nW\t丹霞\t2.5\nW\t物语\t2.2\nW\t今天\t2.5\nW\t代码\t2.2\nW\t测试\t2.2\n";

const SYNTH_TIGER_DUAL_YAML: &str = "\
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

const SYNTH_AMEND_TIGER_YAML: &str = concat!(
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

const SYNTH_AMEND_LM: &str = concat!(
    "U\t开\t-4.0\nU\t看\t-4.4\nU\t发\t-4.1\nU\t设\t-4.6\nU\t社\t-4.8\n",
    "U\t账\t-4.2\nU\t长\t-4.5\nU\t号\t-4.1\nU\t好\t-4.3\nU\t你\t-3.4\nU\t您\t-4.5\n",
    "U\t我\t-3.3\nU\t用\t-4.0\nU\t𠮷\t-7.5\nU\t䶮\t-9.0\n",
    "B\t开发\t-1.1\nW\t开发\t2.2\nB\t开设\t-1.3\nW\t开设\t1.9\nB\t开社\t-2.6\n",
    "B\t账号\t-1.0\nW\t账号\t2.3\nB\t发账\t-2.2\nB\t设账\t-2.0\nB\t长好\t-2.4\nB\t我用\t-1.2\nW\t我用\t1.8\n",
);

pub struct MiniDualSchemeFixture;

impl MiniDualSchemeFixture {
    pub fn mohu_engine() -> Engine {
        Engine::from_parts_for_scheme(SYNTH_MOHU_YAML, "hello\t1000\n", SYNTH_MOHU_LM, InputScheme::MohuZrm).unwrap()
    }

    pub fn dual_engine() -> Engine {
        Engine::from_parts(SYNTH_TIGER_DUAL_YAML, "rust\tRust\t-7.5\t1\n", SYNTH_MOHU_LM)
            .unwrap()
            .with_mohu_zrm_yaml(SYNTH_MOHU_YAML)
            .unwrap()
    }

    pub fn amend_tiger_engine() -> Engine {
        Engine::from_parts(SYNTH_AMEND_TIGER_YAML, SYNTH_EN_TSV, SYNTH_AMEND_LM).unwrap()
    }

    /// MohuZrm + synthetic TGRNN03 engine where `abcd<TAB>s` selects `丙乙` (span 0) and `+w`
    /// flips post-Stage-2 to cross-span low-LM `甲丁` (span 1, `delta_lm < -3.5`), triggering Layer-2 guard.
    pub fn mohu_aux2_hold_engine(with_neural: bool) -> Engine {
        let mut yaml = String::from(concat!(
            "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
            "甲\t500000\tabaa\n丙\t450000\tabsb\n",
            "乙\t500000\tcdaa\n丁\t120000\tcdsw\n己\t500000\tefaa\n",
        ));
        if with_neural {
            yaml.push_str("戊\t400000\tabsw\n");
        }
        let lm = concat!(
            "U\t甲\t-3.5\nU\t丙\t-3.6\nU\t戊\t-4.0\nU\t乙\t-3.5\nU\t丁\t-9.5\nU\t己\t-3.5\n",
            "B\t甲乙\t-1.0\nW\t甲乙\t2.4\nB\t丙乙\t-1.1\nW\t丙乙\t2.2\n",
            "B\t戊乙\t-1.5\nW\t戊乙\t1.5\nB\t乙己\t-1.0\nW\t乙己\t2.4\n",
        );
        let mut eng = Engine::from_parts_for_scheme(&yaml, SYNTH_EN_TSV, lm, InputScheme::MohuZrm).unwrap();
        if with_neural {
            let nn = build_test_tgrnn03(
                &['甲', '丙', '戊', '乙', '丁', '己'],
                &[('甲', 15.0), ('丙', 15.0), ('戊', -5.0), ('乙', 15.0), ('丁', 15.0), ('己', 15.0)],
            );
            eng.set_neural(TinyTransformerLm::from_bytes(nn).unwrap());
        }
        eng
    }
}

pub struct AsyncHostDriver {
    pub host: Arc<AsyncEngineHost>,
    pub sid: u64,
}

impl AsyncHostDriver {
    pub fn new(engine: Engine, cfg: DecodeConfig) -> Self {
        let host = Arc::new(AsyncEngineHost::new(Arc::new(engine)));
        let sid = host.create_session(cfg);
        Self { host, sid }
    }

    pub fn from_host(host: Arc<AsyncEngineHost>, cfg: DecodeConfig) -> Self {
        let sid = host.create_session(cfg);
        Self { host, sid }
    }

    pub fn key(&self, action: KeyAction) -> SessionSnapshot {
        self.host.process_key_fast(self.sid, action, false).unwrap()
    }

    pub fn type_fast(&self, keys: &str) -> SessionSnapshot {
        let mut snap = self.host.snapshot(self.sid).unwrap();
        for ch in keys.chars() {
            snap = self.key(KeyAction::Char { ch });
        }
        snap
    }

    pub fn poll_until_refined(&self, rev: u64, timeout_ms: u64) -> Option<SessionSnapshot> {
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        while Instant::now() < deadline {
            if let Some(s) = self.host.poll_refined(self.sid, rev) {
                return Some(s);
            }
            thread::sleep(Duration::from_millis(5));
        }
        None
    }
}
