#![forbid(unsafe_code)]

//! Personal SQLite (WAL) habit store, smart punctuation state machine,
//! Pinyin reverse-lookup index (with Tiger root breakdown), and quick/custom symbols.

mod companion;
mod punct;
#[cfg(not(target_arch = "wasm32"))]
mod store;
#[cfg(target_arch = "wasm32")]
#[path = "store_wasm.rs"]
mod store;

use std::path::Path;
use tiger_types::{
    CustomPhraseEntry, UpsertPhraseRequest, UserStoreSummary, UserSyncImportReport,
    UserSyncSnapshot,
};

use companion::{expand_macros_now, CompanionInner};
pub use store::{compute_decayed_delta, now_unix_secs};
#[cfg(target_arch = "wasm32")]
pub use store::set_now_unix_secs;
use store::UserStoreInner;

#[derive(Debug, Clone)]
pub struct RootEntry {
    pub full_code: String,
    pub short_code: String,
    pub annotated_split: String,
    pub tone_pinyin: String,
}

#[derive(Debug, Clone)]
pub struct PinyinCandidate {
    pub text: String,
    pub pinyin: String,
    pub tone_pinyin: String,
    pub weight: u64,
    /// Pre-formatted Tiger code + root split hint, e.g. `"wǒ · tu/tupg · 丿[t] 扌[u] 戈[pg]"`.
    pub tiger_hint: String,
}

#[derive(Debug, Clone)]
pub struct SymbolCandidate {
    pub trigger: String,
    /// Expanded surface text (with `{DATE_ISO}` etc. resolved to current local date/time).
    pub surface: String,
    pub label: String,
    pub is_custom: bool,
}

/// Observation recorded per span when a sentence or candidate is committed.
#[derive(Debug, Clone)]
pub struct CommitSpanRecord {
    pub prev_char: Option<char>,
    pub raw_code: String,
    pub surface: String,
    pub was_semicolon_locked: bool,
    pub beaten_top1_surface: Option<String>,
}

#[derive(Debug, Clone)]
pub struct CompanionAssets {
    inner: CompanionInner,
}

impl CompanionAssets {
    pub fn load_from_dir(data_dir: &Path) -> Self {
        Self {
            inner: CompanionInner::load_from_dir(data_dir),
        }
    }

    pub fn from_strs(roots_tsv: &str, quick_symbols_tsv: &str, pinyin_tsv: &str) -> Self {
        Self {
            inner: CompanionInner::from_strs(roots_tsv, quick_symbols_tsv, pinyin_tsv),
        }
    }

    pub fn empty() -> Self {
        Self {
            inner: CompanionInner::empty(),
        }
    }

    pub fn pinyin_entry_count(&self) -> usize {
        self.inner.pinyin_entry_count()
    }

    pub fn quick_symbol_count(&self) -> usize {
        self.inner.quick_symbol_count()
    }

    pub fn root_info(&self, ch: char) -> Option<&RootEntry> {
        self.inner.root_info(ch)
    }

    pub fn format_tiger_annotation(&self, text: &str) -> String {
        self.inner.format_tiger_annotation(text)
    }

    pub fn lookup_pinyin(&self, query: &str, limit: usize) -> Vec<PinyinCandidate> {
        self.inner.lookup_pinyin(query, limit)
    }

    pub fn lookup_symbols(
        &self,
        trigger_prefix: &str,
        custom: &[CustomPhraseEntry],
        limit: usize,
    ) -> Vec<SymbolCandidate> {
        self.inner.lookup_symbols(trigger_prefix, custom, limit)
    }

    pub fn expand_macros(template: &str) -> String {
        expand_macros_now(template)
    }
}

#[derive(Debug, Clone, Default)]
pub struct SmartPunctuator {
    pub double_quote_open: bool,
    pub single_quote_open: bool,
}

pub struct UserStore {
    inner: UserStoreInner,
}

impl UserStore {
    pub fn open(db_path: &Path) -> Result<Self, String> {
        Ok(Self {
            inner: UserStoreInner::open(db_path)?,
        })
    }

    pub fn open_in_memory() -> Result<Self, String> {
        Ok(Self {
            inner: UserStoreInner::open_in_memory()?,
        })
    }

    pub fn query_span_delta(&self, prev_char: Option<char>, raw_code: &str, surface: &str) -> f64 {
        self.inner.query_span_delta(prev_char, raw_code, surface)
    }

    pub fn query_span_delta_at(
        &self,
        prev_char: Option<char>,
        raw_code: &str,
        surface: &str,
        now_secs: u64,
    ) -> f64 {
        self.inner
            .query_span_delta_at(prev_char, raw_code, surface, now_secs)
    }

    pub fn span_delta_with_half_life(
        &self,
        raw_code: &str,
        context_prev: Option<char>,
        surface: &str,
        half_life_days: f64,
    ) -> f64 {
        self.inner
            .query_span_delta_with_half_life(context_prev, raw_code, surface, half_life_days)
    }

    pub fn query_bigram_bonus(&self, left_char: char, right_char: char) -> f64 {
        self.inner.query_bigram_bonus(left_char, right_char)
    }

    pub fn record_app_commit(&self, app_id: &str, surfaces: &[String]) {
        self.inner.record_app_commit(app_id, surfaces);
    }

    pub fn app_affinity_bonus(&self, app_id: &str, surface: &str) -> f64 {
        self.inner.app_affinity_bonus(app_id, surface)
    }

    pub fn record_paired_correction(
        &self,
        raw_code: &str,
        rejected_surface: &str,
        preferred_surface: &str,
    ) {
        self.inner
            .record_paired_correction(raw_code, rejected_surface, preferred_surface);
    }

    pub fn paired_correction_delta(&self, raw_code: &str, surface: &str) -> f64 {
        self.inner.paired_correction_delta(raw_code, surface)
    }

    pub fn match_inline_phrases(&self, raw_slice: &str) -> Vec<CustomPhraseEntry> {
        self.inner.match_inline_phrases(raw_slice)
    }

    pub fn list_custom_phrases(&self) -> Vec<CustomPhraseEntry> {
        self.inner.list_custom_phrases()
    }

    pub fn record_commit(&self, spans: &[CommitSpanRecord], full_text: &str) {
        self.inner.record_commit(spans, full_text);
    }

    pub fn record_negative_feedback(&self, spans: &[(Option<char>, String, String)]) {
        self.inner.record_negative_feedback(spans);
    }

    pub fn record_reverse_lookup(&self, text: &str, assets: &CompanionAssets) {
        self.inner.record_reverse_lookup(text, assets);
    }

    pub fn upsert_phrase(&self, req: UpsertPhraseRequest) -> Result<CustomPhraseEntry, String> {
        self.inner.upsert_phrase(req)
    }

    pub fn delete_phrase(&self, id: i64) -> Result<(), String> {
        self.inner.delete_phrase(id)
    }

    pub fn clear_habits(&self, clear_phrases: bool, clear_notebook: bool) -> Result<(), String> {
        self.inner.clear_habits(clear_phrases, clear_notebook)
    }

    pub fn export_sync_snapshot(&self) -> UserSyncSnapshot {
        self.inner.export_sync_snapshot()
    }

    pub fn import_sync_snapshot(
        &self,
        snapshot: &UserSyncSnapshot,
    ) -> Result<UserSyncImportReport, String> {
        self.inner.import_sync_snapshot(snapshot)
    }

    pub fn summary(&self) -> UserStoreSummary {
        self.inner.summary()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::companion::expand_macros_at;
    use crate::store::compute_entry_delta;
    use std::fs;
    use std::path::PathBuf;
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn types_are_send_and_sync() {
        assert_send_sync::<CompanionAssets>();
        assert_send_sync::<SmartPunctuator>();
        assert_send_sync::<UserStore>();
    }

    fn unique_temp_db_path(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let pid = std::process::id();
        std::env::temp_dir()
            .join(format!("tiger_store_test_{pid}_{tag}_{nanos}"))
            .join("habits.db")
    }

    fn cleanup_temp_db(db_path: &Path) {
        if let Some(dir) = db_path.parent() {
            let _ = fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn wal_persistence_and_starter_phrases_seeding_lifecycle() {
        // 1. In-memory DB must start completely clean (0 starter phrases) and report non-WAL (`memory` journal).
        let mem_store = UserStore::open_in_memory().expect("open in memory");
        let mem_sum = mem_store.summary();
        assert_eq!(mem_sum.db_path, ":memory:");
        assert!(!mem_sum.wal_enabled);
        assert_eq!(mem_sum.custom_phrase_count, 0);
        assert!(mem_store.list_custom_phrases().is_empty());

        // 2. File DB enables SQLite WAL mode and seeds the 4 starter phrases once.
        let db_path = unique_temp_db_path("wal_seed");
        {
            let store = UserStore::open(&db_path).expect("open file db");
            let sum = store.summary();
            assert!(sum.wal_enabled, "file SQLite DB should enable WAL mode");
            assert_eq!(sum.custom_phrase_count, 4);

            let phrases = store.list_custom_phrases();
            assert!(phrases
                .iter()
                .any(|p| p.code == "/gh" && p.content == "https://github.com/"));
            assert!(phrases
                .iter()
                .any(|p| p.code == "/sig" && p.content == "Best regards,"));
            assert!(phrases
                .iter()
                .any(|p| p.code == "/shrug" && p.content == r"¯\_(ツ)_/¯"));
            assert!(phrases
                .iter()
                .any(|p| p.code == "myime" && p.content == "虎码二三四码混输"));

            // Inline phrase match returns `myime` but excludes `/gh`.
            let inline = store.match_inline_phrases("myime");
            assert_eq!(inline.len(), 1);
            assert_eq!(inline[0].content, "虎码二三四码混输");
            assert!(store.match_inline_phrases("/gh").is_empty());

            // Record a semicolon-locked habit and delete all starter phrases.
            store.record_commit(
                &[CommitSpanRecord {
                    prev_char: Some('水'),
                    raw_code: "uks".to_string(),
                    surface: "汞".to_string(),
                    was_semicolon_locked: true,
                    beaten_top1_surface: None,
                }],
                "水汞",
            );

            for p in phrases {
                store.delete_phrase(p.id).expect("delete starter phrase");
            }
            assert_eq!(store.list_custom_phrases().len(), 0);
        }

        // 3. Reopening the same file DB preserves learned habits & bigrams in HotCache AND does NOT re-seed deleted starters!
        {
            let reopened = UserStore::open(&db_path).expect("reopen file db");
            let sum = reopened.summary();
            assert!(sum.wal_enabled);
            assert_eq!(
                sum.custom_phrase_count, 0,
                "deleted starter phrases must not re-seed when meta.seeded_defaults=1"
            );
            assert_eq!(sum.habit_count, 2); // global ("uks", "", "汞") + contextual ("uks", "水", "汞")
            assert_eq!(sum.bigram_count, 1);

            let ctx_delta = reopened.query_span_delta(Some('水'), "uks", "汞");
            let global_delta = reopened.query_span_delta(None, "uks", "汞");
            assert!(global_delta > 1.4, "expected > +1.4 nats, got {global_delta}");
            assert!(
                ctx_delta > global_delta,
                "contextual delta ({ctx_delta}) should exceed global delta ({global_delta})"
            );
            assert!(reopened.query_bigram_bonus('水', '汞') > 0.2);
        }

        cleanup_temp_db(&db_path);
    }

    #[test]
    fn semicolon_lock_candidate_selection_passive_cap_and_backspace_penalty() {
        let store = UserStore::open_in_memory().expect("in-memory store");

        // Verify calibrated entry delta math directly.
        let lock1 = compute_entry_delta(1, 1, 0);
        // 1.55 * ln(2) + 0.55 * ln(2) = 2.10 * 0.693147 = 1.4556 nats
        assert!((lock1 - 1.4556).abs() < 0.01, "lock1={lock1}");

        // Passive #1 commits gently reinforce up to +0.65 cap without runaway bias.
        for _ in 0..40 {
            store.record_commit(
                &[CommitSpanRecord {
                    prev_char: None,
                    raw_code: "rust".to_string(),
                    surface: "Rust".to_string(),
                    was_semicolon_locked: false,
                    beaten_top1_surface: None,
                }],
                "Rust",
            );
        }
        let passive_delta = store.query_span_delta(None, "rust", "Rust");
        assert!(
            (passive_delta - 0.65).abs() < 1e-6,
            "passive delta must cap cleanly at 0.65, got {passive_delta}"
        );

        // Candidate #2 selection boosts chosen (`帷`) and penalizes beaten #1 (`维`).
        store.record_commit(
            &[CommitSpanRecord {
                prev_char: Some('窗'),
                raw_code: "rui".to_string(),
                surface: "帷".to_string(),
                was_semicolon_locked: false,
                beaten_top1_surface: Some("维".to_string()),
            }],
            "窗帷",
        );
        let chosen_d = store.query_span_delta(Some('窗'), "rui", "帷");
        let beaten_d = store.query_span_delta(Some('窗'), "rui", "维");
        assert!(chosen_d > 2.5, "chosen candidate should get strong boost, got {chosen_d}");
        assert!(
            beaten_d < -1.8,
            "beaten top-1 in context should be suppressed, got {beaten_d}"
        );

        // Backspace negative feedback immediately suppresses unwanted homophone / auto-English (`neg_hits + 2`).
        store.record_commit(
            &[CommitSpanRecord {
                prev_char: None,
                raw_code: "go".to_string(),
                surface: "go".to_string(),
                was_semicolon_locked: false,
                beaten_top1_surface: None,
            }],
            "go",
        );
        assert!(store.query_span_delta(None, "go", "go") > 0.1);
        store.record_negative_feedback(&[(None, "go".to_string(), "go".to_string())]);
        let after_bs = store.query_span_delta(None, "go", "go");
        // pos_hits 1 -> 0, neg_hits 0 -> 2 => -1.65 * ln(3) = -1.8127 nats
        assert!(
            (after_bs - (-1.8127)).abs() < 0.02,
            "1st backspace should apply ~-1.81 nats, got {after_bs}"
        );

        // Extreme repeated feedback clamps cleanly to [-4.5, +4.8] and bigram bonus caps at 1.4.
        for _ in 0..60 {
            store.record_negative_feedback(&[(Some('在'), "go".to_string(), "go".to_string())]);
            store.record_commit(
                &[CommitSpanRecord {
                    prev_char: Some('窗'),
                    raw_code: "rui".to_string(),
                    surface: "帷".to_string(),
                    was_semicolon_locked: true,
                    beaten_top1_surface: None,
                }],
                "窗帷",
            );
        }
        assert_eq!(store.query_span_delta(Some('在'), "go", "go"), -4.5);
        assert_eq!(store.query_span_delta(Some('窗'), "rui", "帷"), 4.8);
        assert_eq!(store.query_bigram_bonus('窗', '帷'), 1.4);

        // Hot-path lookup latency sanity check (10,000 queries well within budget).
        let t0 = Instant::now();
        let mut acc = 0.0;
        for _ in 0..10_000 {
            acc += store.query_span_delta(Some('窗'), "rui", "帷");
            acc += store.query_span_delta(Some('我'), "tupg", "我");
            acc += store.query_bigram_bonus('窗', '帷');
        }
        assert!(acc > 0.0);
        assert!(
            t0.elapsed().as_millis() < 100,
            "30k HotCache lookups should finish in <100ms even in debug build"
        );
    }

    #[test]
    fn custom_phrases_crud_macros_and_clear_habits() {
        let store = UserStore::open_in_memory().expect("in-memory store");

        // Validation errors on empty code / whitespace code / empty content.
        assert!(store
            .upsert_phrase(UpsertPhraseRequest {
                id: None,
                code: "".to_string(),
                content: "hello".to_string(),
                comment: String::new(),
                sort_order: 1,
                enabled: true,
            })
            .is_err());
        assert!(store
            .upsert_phrase(UpsertPhraseRequest {
                id: None,
                code: "bad code".to_string(),
                content: "hello".to_string(),
                comment: String::new(),
                sort_order: 1,
                enabled: true,
            })
            .is_err());
        assert!(store
            .upsert_phrase(UpsertPhraseRequest {
                id: None,
                code: "ok".to_string(),
                content: "".to_string(),
                comment: String::new(),
                sort_order: 1,
                enabled: true,
            })
            .is_err());

        // Insert inline macro phrase & slash phrase.
        let p_inline = store
            .upsert_phrase(UpsertPhraseRequest {
                id: None,
                code: "today".to_string(),
                content: "日期:{DATE_ISO}".to_string(),
                comment: "今日日期".to_string(),
                sort_order: 2,
                enabled: true,
            })
            .expect("insert inline phrase");

        let p_slash = store
            .upsert_phrase(UpsertPhraseRequest {
                id: None,
                code: "/mail".to_string(),
                content: "hi@tiger-ime.dev".to_string(),
                comment: "邮箱".to_string(),
                sort_order: 1,
                enabled: true,
            })
            .expect("insert slash phrase");

        let matched = store.match_inline_phrases("today");
        assert_eq!(matched.len(), 1);
        assert!(
            matched[0].content.starts_with("日期:20") && !matched[0].content.contains("{DATE_ISO}"),
            "inline phrase macro should be expanded: {}",
            matched[0].content
        );
        // Raw template remains intact in `list_custom_phrases` for editing.
        let listed = store.list_custom_phrases();
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].id, p_slash.id); // sort_order 1 before sort_order 2
        assert_eq!(listed[1].content, "日期:{DATE_ISO}");

        // Update phrase by ID to `enabled = false` -> no longer returned by `match_inline_phrases`.
        let updated = store
            .upsert_phrase(UpsertPhraseRequest {
                id: Some(p_inline.id),
                code: "today".to_string(),
                content: "日期:{DATE_ISO}".to_string(),
                comment: "已禁用".to_string(),
                sort_order: 2,
                enabled: false,
            })
            .expect("disable phrase");
        assert!(!updated.enabled);
        assert!(store.match_inline_phrases("today").is_empty());

        // Delete `/mail` phrase.
        store.delete_phrase(p_slash.id).expect("delete /mail");
        assert_eq!(store.list_custom_phrases().len(), 1);

        // Record habit + reverse lookup, then test selective `clear_habits`.
        let empty_assets = CompanionAssets::empty();
        store.record_reverse_lookup("饕餮饕", &empty_assets);
        store.record_commit(
            &[CommitSpanRecord {
                prev_char: None,
                raw_code: "dfaq".to_string(),
                surface: "饕".to_string(),
                was_semicolon_locked: true,
                beaten_top1_surface: None,
            }],
            "饕",
        );
        let sum_before = store.summary();
        assert_eq!(sum_before.habit_count, 1);
        assert_eq!(sum_before.notebook_count, 2);
        let tao_nb = sum_before
            .recent_lookups
            .iter()
            .find(|n| n.ch == "饕")
            .expect("饕 in notebook");
        assert_eq!(tao_nb.lookup_count, 2);

        store
            .clear_habits(false, false)
            .expect("clear habits keeping phrases and notebook");
        let sum_mid = store.summary();
        assert_eq!(sum_mid.habit_count, 0);
        assert_eq!(sum_mid.custom_phrase_count, 1);
        assert_eq!(sum_mid.notebook_count, 2);

        store
            .clear_habits(true, true)
            .expect("clear habits, phrases, and notebook");
        let sum_after = store.summary();
        assert_eq!(sum_after.custom_phrase_count, 0);
        assert_eq!(sum_after.notebook_count, 0);
    }

    #[test]
    fn smart_punctuator_numeric_code_exemptions_and_quote_pairing() {
        let mut sp = SmartPunctuator::new();

        // FSM-owned chars return None.
        assert_eq!(sp.map_punct('a', "", true), None);
        assert_eq!(sp.map_punct('7', "", true), None);
        assert_eq!(sp.map_punct(' ', "", true), None);
        assert_eq!(sp.map_punct('\'', "", true), None);
        assert_eq!(sp.map_punct('`', "", true), None);

        // Numeric context exemptions: `3.14` and `12:30` stay ASCII!
        assert_eq!(sp.map_punct('.', "3", true).as_deref(), Some("."));
        assert_eq!(sp.map_punct(':', "12", true).as_deref(), Some(":"));
        assert_eq!(sp.map_punct('.', "圆周率", true).as_deref(), Some("。"));
        assert_eq!(sp.map_punct(':', "时间", true).as_deref(), Some("："));

        // Code & URL context exemptions: `snake_case`, `kebab-case`, `https://` stay ASCII!
        assert_eq!(sp.map_punct('_', "snake", true).as_deref(), Some("_"));
        assert_eq!(sp.map_punct('-', "my", true).as_deref(), Some("-"));
        assert_eq!(sp.map_punct('/', "https:", true).as_deref(), Some("/"));
        assert_eq!(sp.map_punct('/', "https:/", true).as_deref(), Some("/"));
        assert_eq!(sp.map_punct('_', "破折号", true).as_deref(), Some("——"));

        // Standard Chinese smart mappings.
        assert_eq!(sp.map_punct(',', "你好", true).as_deref(), Some("，"));
        assert_eq!(sp.map_punct('?', "你好", true).as_deref(), Some("？"));
        assert_eq!(sp.map_punct('!', "你好", true).as_deref(), Some("！"));
        assert_eq!(sp.map_punct(';', "你好", true).as_deref(), Some("；"));
        assert_eq!(sp.map_punct('(', "", true).as_deref(), Some("（"));
        assert_eq!(sp.map_punct(')', "", true).as_deref(), Some("）"));
        assert_eq!(sp.map_punct('[', "", true).as_deref(), Some("【"));
        assert_eq!(sp.map_punct(']', "", true).as_deref(), Some("】"));
        assert_eq!(sp.map_punct('<', "", true).as_deref(), Some("《"));
        assert_eq!(sp.map_punct('>', "", true).as_deref(), Some("》"));
        assert_eq!(sp.map_punct('\\', "", true).as_deref(), Some("、"));
        assert_eq!(sp.map_punct('^', "", true).as_deref(), Some("……"));
        assert_eq!(sp.map_punct('$', "", true).as_deref(), Some("￥"));
        assert_eq!(sp.map_punct('~', "", true).as_deref(), Some("～"));

        // Stateful `“”` & `‘’` quote pairing and `sync_from_history`.
        assert_eq!(sp.map_punct('"', "", true).as_deref(), Some("“"));
        assert!(sp.double_quote_open);
        assert_eq!(sp.map_punct('"', "“你好", true).as_deref(), Some("”"));
        assert!(!sp.double_quote_open);

        assert_eq!(sp.next_paired_single_quote(), "‘");
        assert_eq!(sp.next_paired_single_quote(), "’");

        // History sync restores open state after e.g. deleting closing quote.
        sp.sync_from_history("他说“还没关引号，且‘单引号也开着");
        assert!(sp.double_quote_open);
        assert!(sp.single_quote_open);
        assert_eq!(sp.map_punct('"', "", true).as_deref(), Some("”"));
        assert_eq!(sp.next_paired_single_quote(), "’");

        // When `smart_enabled == false`, punctuation stays ASCII.
        assert_eq!(sp.map_punct(',', "你好", false).as_deref(), Some(","));
        assert_eq!(sp.map_punct('.', "你好", false).as_deref(), Some("."));
        assert_eq!(sp.map_punct('"', "你好", false).as_deref(), Some("\""));
    }

    #[test]
    fn macro_expansion_and_builtin_quick_symbols() {
        // 2024-02-29 14:05:09 UTC+8 (leap day, Thursday):
        // 2024-02-29 06:05:09 UTC -> 19782 days * 86400 + 6*3600 + 5*60 + 9 = 1_709_186_709
        let ts_leap = 1_709_186_709_i64;
        let expanded = expand_macros_at(
            "{DATE_ISO} | {DATE_CN} | {DATE_COMPACT} | {TIME_HM} | {TIME_HMS} | {DATETIME_ISO} | {WEEKDAY_CN} | {WEEKDAY_ZHOU}",
            ts_leap,
        );
        assert_eq!(
            expanded,
            "2024-02-29 | 2024年02月29日 | 20240229 | 14:05 | 14:05:09 | 2024-02-29 14:05 | 星期四 | 周四"
        );

        // 2024-03-03 08:30:00 UTC+8 (Sunday) -> ts_leap + 3 days - (5*3600 + 35*60 + 9)
        let ts_sun = 1_709_425_800_i64;
        assert_eq!(
            expand_macros_at("{DATE_ISO} {WEEKDAY_CN} {WEEKDAY_ZHOU}", ts_sun),
            "2024-03-03 星期日 周日"
        );

        // Built-in quick symbols work even on `CompanionAssets::empty()`.
        let assets = CompanionAssets::empty();
        assert!(assets.quick_symbol_count() >= 38);
        assert_eq!(assets.lookup_symbols(";a", &[], 4)[0].surface, "！");
        assert_eq!(assets.lookup_symbols(";f", &[], 4)[0].surface, "“");
        assert_eq!(assets.lookup_symbols(";g", &[], 4)[0].surface, "”");
        assert_eq!(assets.lookup_symbols(";z", &[], 4)[0].surface, "|");
        assert_eq!(assets.lookup_symbols(";;", &[], 4)[0].surface, "：");
        assert_eq!(assets.lookup_symbols("/dui", &[], 4)[0].surface, "✅");
        assert_eq!(assets.lookup_symbols("/cuo", &[], 4)[0].surface, "❌");

        let rq = assets.lookup_symbols("/rq", &[], 5);
        assert_eq!(rq.len(), 3);
        assert!(!rq[0].surface.contains('{'));

        // Custom `;` / `/` phrases merge ahead of built-in quick symbols.
        let custom = vec![CustomPhraseEntry {
            id: 1,
            code: ";a".to_string(),
            content: "‼".to_string(),
            comment: "自定义双叹号".to_string(),
            sort_order: 1,
            enabled: true,
        }];
        let merged = assets.lookup_symbols(";a", &custom, 4);
        assert_eq!(merged.len(), 2);
        assert!(merged[0].is_custom);
        assert_eq!(merged[0].surface, "‼");
        assert!(!merged[1].is_custom);
        assert_eq!(merged[1].surface, "！");
    }

    #[test]
    fn loads_real_data_dir_pinyin_and_tiger_roots() {
        let data_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        assert!(
            data_dir.is_dir(),
            "expected workspace data dir at {}",
            data_dir.display()
        );

        let assets = CompanionAssets::load_from_dir(&data_dir);
        assert!(
            assets.pinyin_entry_count() > 90_000,
            "expected >90k pinyin entries, got {}",
            assets.pinyin_entry_count()
        );
        assert!(
            assets.quick_symbol_count() >= 700,
            "expected >=700 quick symbols, got {}",
            assets.quick_symbol_count()
        );

        // 1. Single-char and multi-char Tiger root annotations.
        assert_eq!(
            assets.format_tiger_annotation("我"),
            "wǒ · tu/tupg · 丿[t] 扌[u] 戈[pg]"
        );
        assert_eq!(assets.format_tiger_annotation("一"), "yī · fi · 一[fi]");

        let taotie_hint = assets.format_tiger_annotation("饕餮");
        assert!(
            taotie_hint.contains("饕[df/dfaq:") && taotie_hint.contains("餮[gj/gjeq:"),
            "unexpected multi-char hint: {taotie_hint}"
        );

        // 2. Exact Pinyin & apostrophe-separated Pinyin lookup (`taotie`, `tao'tie`, `xi'an`).
        let py_taotie = assets.lookup_pinyin("taotie", 8);
        assert!(!py_taotie.is_empty());
        assert_eq!(py_taotie[0].text, "饕餮");
        assert!(py_taotie[0].tiger_hint.contains("df/dfaq"));

        let py_taotie_sep = assets.lookup_pinyin("tao'tie", 8);
        assert_eq!(py_taotie_sep[0].text, "饕餮");

        let py_xian = assets.lookup_pinyin("xi'an", 8);
        assert!(!py_xian.is_empty());
        assert_eq!(
            py_xian[0].text.chars().count(),
            2,
            "xi'an with apostrophe should prioritize 2-char exact matches: {:?}",
            py_xian[0]
        );

        // 3. Multi-syllable greedy segmentation synthesis (`huma` has 0 exact rows in TSV).
        let py_huma = assets.lookup_pinyin("huma", 8);
        assert!(
            py_huma.len() >= 2,
            "huma should synthesize composed candidate + first-syllable fallbacks"
        );
        assert_eq!(py_huma[0].text.chars().count(), 2);
        assert!(py_huma.iter().any(|c| c.text.chars().count() == 1));

        // 4. Initial-letter abbreviation fallback (`tt` -> includes multi-char `tt` phrases including `饕餮`).
        let py_tt = assets.lookup_pinyin("tt", 60);
        assert!(!py_tt.is_empty());
        assert!(
            py_tt.iter().any(|c| c.text == "饕餮"),
            "tt abbreviation fallback should include 饕餮"
        );

        // 5. Reverse lookup notebook integration with real `CompanionAssets`.
        let store = UserStore::open_in_memory().expect("in-memory store");
        store.record_reverse_lookup("饕餮", &assets);
        let sum = store.summary();
        assert_eq!(sum.notebook_count, 2);
        let tao_entry = sum
            .recent_lookups
            .iter()
            .find(|e| e.ch == "饕")
            .expect("饕 recorded");
        assert_eq!(tao_entry.full_code, "dfaq");
        assert_eq!(tao_entry.short_code, "df");
        assert!(!tao_entry.root_split.is_empty());
    }

    #[test]
    fn paired_negative_feedback_boosts_preferred_penalizes_rejected_and_persists() {
        let db_path = unique_temp_db_path("paired_feedback");
        {
            let store = UserStore::open(&db_path).expect("open db");

            // Unseen and degenerate inputs return 0.0 / no-op.
            assert_eq!(store.paired_correction_delta("rui", "维"), 0.0);
            store.record_paired_correction("rui", "维", "维");
            store.record_paired_correction("", "维", "帷");
            assert_eq!(store.paired_correction_delta("rui", "维"), 0.0);

            // Recording a paired correction boosts preferred and penalizes rejected.
            store.record_paired_correction("rui", "维", "帷");
            let pref_1 = store.paired_correction_delta("rui", "帷");
            let rej_1 = store.paired_correction_delta("rui", "维");
            assert!(
                pref_1 > 0.7 && pref_1 < 1.0,
                "expected ~+0.80 nats for 1st preferred, got {pref_1}"
            );
            assert!(
                rej_1 < -0.8 && rej_1 > -1.1,
                "expected ~-0.94 nats for 1st rejected, got {rej_1}"
            );
            assert_eq!(store.paired_correction_delta("rui", "唯"), 0.0);

            // Repeated corrections grow smoothly and clamp cleanly.
            for _ in 0..80 {
                store.record_paired_correction("rui", "维", "帷");
            }
            assert_eq!(store.paired_correction_delta("rui", "帷"), 3.0);
            assert_eq!(store.paired_correction_delta("rui", "维"), -3.5);
        }

        // Persists across DB reopen via SQLite WAL.
        {
            let reopened = UserStore::open(&db_path).expect("reopen db");
            assert_eq!(reopened.paired_correction_delta("rui", "帷"), 3.0);
            assert_eq!(reopened.paired_correction_delta("rui", "维"), -3.5);

            // clear_habits clears paired negative feedback as well.
            reopened.clear_habits(false, false).expect("clear habits");
            assert_eq!(reopened.paired_correction_delta("rui", "帷"), 0.0);
            assert_eq!(reopened.paired_correction_delta("rui", "维"), 0.0);
        }

        cleanup_temp_db(&db_path);
    }

    #[test]
    fn app_affinity_is_per_app_bounded_and_persists() {
        let db_path = unique_temp_db_path("app_affinity");
        {
            let store = UserStore::open(&db_path).expect("open db");

            // Unseen returns 0.0; empty inputs are ignored.
            assert_eq!(store.app_affinity_bonus("com.microsoft.VSCode", "Rust"), 0.0);
            store.record_app_commit("", &["Rust".to_string()]);
            store.record_app_commit("com.microsoft.VSCode", &["".to_string()]);
            assert_eq!(store.app_affinity_bonus("com.microsoft.VSCode", "Rust"), 0.0);

            // Record commits in VSCode vs WeChat.
            store.record_app_commit(
                "com.microsoft.VSCode",
                &["Rust".to_string(), "async".to_string()],
            );
            let b1 = store.app_affinity_bonus("com.microsoft.VSCode", "Rust");
            assert!(
                b1 > 0.15 && b1 < 0.25,
                "expected ~0.17 nats on 1st app hit, got {b1}"
            );
            // Isolated per app_id.
            assert_eq!(store.app_affinity_bonus("com.tencent.xinWeChat", "Rust"), 0.0);

            // Repeated hits saturate cleanly at 0.85 nats.
            for _ in 0..50 {
                store.record_app_commit("com.microsoft.VSCode", &["Rust".to_string()]);
            }
            let b_sat = store.app_affinity_bonus("com.microsoft.VSCode", "Rust");
            assert!(
                (b_sat - 0.85).abs() < 1e-9,
                "expected app affinity bonus capped at 0.85, got {b_sat}"
            );
        }

        // Reopen verifies persistence and clear_habits wipes it.
        {
            let reopened = UserStore::open(&db_path).expect("reopen db");
            assert!(
                (reopened.app_affinity_bonus("com.microsoft.VSCode", "Rust") - 0.85).abs() < 1e-9
            );
            assert!(reopened.app_affinity_bonus("com.microsoft.VSCode", "async") > 0.15);

            reopened.clear_habits(false, false).expect("clear habits");
            assert_eq!(reopened.app_affinity_bonus("com.microsoft.VSCode", "Rust"), 0.0);
            assert_eq!(
                reopened.app_affinity_bonus("com.microsoft.VSCode", "async"),
                0.0
            );
        }

        cleanup_temp_db(&db_path);
    }

    #[test]
    fn tigersync_roundtrip_and_idempotent_merge() {
        let store_a = UserStore::open_in_memory().expect("store A");
        store_a.record_commit(
            &[CommitSpanRecord {
                prev_char: Some('水'),
                raw_code: "uks".to_string(),
                surface: "汞".to_string(),
                was_semicolon_locked: true,
                beaten_top1_surface: None,
            }],
            "水汞",
        );
        store_a.record_app_commit("com.apple.Terminal", &["cargo".to_string()]);
        store_a.record_paired_correction("rui", "维", "帷");

        let snap_a = store_a.export_sync_snapshot();
        assert_eq!(snap_a.version, 1);
        assert!(snap_a.exported_at_secs > 0);
        assert_eq!(snap_a.habits.len(), 2);
        assert_eq!(snap_a.bigrams.len(), 1);
        assert_eq!(snap_a.app_affinity.len(), 1);
        assert_eq!(snap_a.negative_feedback.len(), 1);

        // JSON round-trip (`.tigersync` wire format).
        let json = serde_json::to_string(&snap_a).expect("serialize snapshot");
        let decoded: UserSyncSnapshot =
            serde_json::from_str(&json).expect("deserialize snapshot");
        assert_eq!(decoded, snap_a);

        // Import into store B twice -> strictly idempotent (max on counts, never double-counted).
        let store_b = UserStore::open_in_memory().expect("store B");
        let report1 = store_b
            .import_sync_snapshot(&decoded)
            .expect("first import");
        assert_eq!(report1.habits_merged, 2);
        assert_eq!(report1.bigrams_merged, 1);
        assert_eq!(report1.app_affinity_merged, 1);
        assert_eq!(report1.negative_feedback_merged, 1);
        assert_eq!(report1.total_habits, 2);

        let delta_after_1 = store_b.query_span_delta(Some('水'), "uks", "汞");
        let app_after_1 = store_b.app_affinity_bonus("com.apple.Terminal", "cargo");
        let paired_after_1 = store_b.paired_correction_delta("rui", "帷");
        let snap_b1 = store_b.export_sync_snapshot();

        let report2 = store_b
            .import_sync_snapshot(&decoded)
            .expect("second import");
        assert_eq!(report2.total_habits, 2);
        assert_eq!(
            store_b.query_span_delta(Some('水'), "uks", "汞"),
            delta_after_1
        );
        assert_eq!(
            store_b.app_affinity_bonus("com.apple.Terminal", "cargo"),
            app_after_1
        );
        assert_eq!(store_b.paired_correction_delta("rui", "帷"), paired_after_1);

        let snap_b2 = store_b.export_sync_snapshot();
        assert_eq!(snap_b2.habits, snap_b1.habits);
        assert_eq!(snap_b2.bigrams, snap_b1.bigrams);
        assert_eq!(snap_b2.app_affinity, snap_b1.app_affinity);
        assert_eq!(snap_b2.negative_feedback, snap_b1.negative_feedback);

        // Reject unsupported snapshot versions.
        let mut bad_snap = decoded;
        bad_snap.version = 99;
        assert!(store_b.import_sync_snapshot(&bad_snap).is_err());
    }

    #[test]
    fn tigersync_tombstone_prevents_resurrection_and_purges_stale_local_rows() {
        use tiger_types::{
            UserSyncAppAffinity, UserSyncBigram, UserSyncHabit, UserSyncNegativeFeedback,
        };

        // 1. Local clear_habits records cleared_before_epoch; importing older items must NOT resurrect them.
        let db_path = unique_temp_db_path("tombstone");
        {
            let store = UserStore::open(&db_path).expect("open db");
            store.clear_habits(false, false).expect("clear habits");
            let cleared_ts = store.export_sync_snapshot().cleared_before_epoch;
            assert!(cleared_ts > 0, "clear_habits must record tombstone epoch");

            let stale_ts = cleared_ts.saturating_sub(120);
            let fresh_ts = cleared_ts.saturating_add(10);

            let incoming = UserSyncSnapshot {
                version: 1,
                exported_at_secs: fresh_ts,
                cleared_before_epoch: 0,
                habits: vec![
                    UserSyncHabit {
                        raw_code: "old".to_string(),
                        context_prev: String::new(),
                        surface: "旧".to_string(),
                        pos_hits: 5,
                        locked_hits: 2,
                        neg_hits: 0,
                        updated_at: stale_ts,
                    },
                    UserSyncHabit {
                        raw_code: "new".to_string(),
                        context_prev: String::new(),
                        surface: "新".to_string(),
                        pos_hits: 3,
                        locked_hits: 1,
                        neg_hits: 0,
                        updated_at: fresh_ts,
                    },
                ],
                bigrams: vec![UserSyncBigram {
                    left_char: "旧".to_string(),
                    right_char: "词".to_string(),
                    hits: 4,
                    updated_at: stale_ts,
                }],
                app_affinity: vec![UserSyncAppAffinity {
                    app_id: "com.apple.Terminal".to_string(),
                    surface: "stale_cmd".to_string(),
                    hits: 10,
                    updated_at: stale_ts,
                }],
                negative_feedback: vec![UserSyncNegativeFeedback {
                    raw_code: "old".to_string(),
                    rejected_surface: "甲".to_string(),
                    preferred_surface: "乙".to_string(),
                    count: 3,
                    updated_at: stale_ts,
                }],
            };

            let report = store
                .import_sync_snapshot(&incoming)
                .expect("import with local tombstone");
            assert_eq!(report.habits_merged, 1);
            assert_eq!(report.bigrams_merged, 0);
            assert_eq!(report.app_affinity_merged, 0);
            assert_eq!(report.negative_feedback_merged, 0);
            assert_eq!(report.total_habits, 1);

            assert_eq!(store.query_span_delta(None, "old", "旧"), 0.0);
            assert!(store.query_span_delta(None, "new", "新") > 1.0);
            assert_eq!(store.query_bigram_bonus('旧', '词'), 0.0);
            assert_eq!(
                store.app_affinity_bonus("com.apple.Terminal", "stale_cmd"),
                0.0
            );
            assert_eq!(store.paired_correction_delta("old", "乙"), 0.0);
        }

        // 2. Reopen preserves tombstone in store_meta, and an incoming newer tombstone purges stale local rows.
        {
            let reopened = UserStore::open(&db_path).expect("reopen db");
            let before = reopened.export_sync_snapshot();
            assert!(before.cleared_before_epoch > 0);
            assert_eq!(before.habits.len(), 1);

            let newer_tombstone = before.cleared_before_epoch + 1000;
            let purge_snap = UserSyncSnapshot {
                version: 1,
                exported_at_secs: newer_tombstone,
                cleared_before_epoch: newer_tombstone,
                habits: Vec::new(),
                bigrams: Vec::new(),
                app_affinity: Vec::new(),
                negative_feedback: Vec::new(),
            };

            let report = reopened
                .import_sync_snapshot(&purge_snap)
                .expect("import newer tombstone");
            assert_eq!(report.total_habits, 0);
            assert_eq!(reopened.query_span_delta(None, "new", "新"), 0.0);
            assert_eq!(
                reopened.export_sync_snapshot().cleared_before_epoch,
                newer_tombstone
            );
        }

        cleanup_temp_db(&db_path);
    }

    #[test]
    fn exponential_time_decay_on_learned_habits() {
        let base = compute_entry_delta(3, 2, 0);
        assert!(base > 2.0, "expected positive base delta, got {base}");

        let now = 1_750_000_000_u64;
        let day = 86_400_u64;

        // Fresh habit (age = 0) keeps full delta.
        let fresh = compute_decayed_delta(3, 2, 0, now, now, 45.0);
        assert!((fresh - base).abs() < 1e-9, "fresh={fresh}, base={base}");

        // 45-day-old habit decays to ~50%.
        let old_45 = compute_decayed_delta(3, 2, 0, now - 45 * day, now, 45.0);
        assert!(
            (old_45 - base * 0.5).abs() < 1e-9,
            "old_45={old_45}, expected={}",
            base * 0.5
        );

        // 90-day-old habit decays to ~25%.
        let old_90 = compute_decayed_delta(3, 2, 0, now - 90 * day, now, 45.0);
        assert!(
            (old_90 - base * 0.25).abs() < 1e-9,
            "old_90={old_90}, expected={}",
            base * 0.25
        );

        // half_life_days = 0.0 disables decay.
        let disabled = compute_decayed_delta(3, 2, 0, now - 90 * day, now, 0.0);
        assert!(
            (disabled - base).abs() < 1e-9,
            "disabled={disabled}, base={base}"
        );

        // Verify store integration via imported aged habit.
        use tiger_types::UserSyncHabit;
        let store = UserStore::open_in_memory().expect("in-memory store");
        let real_now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(now);
        let snap = UserSyncSnapshot {
            version: 1,
            exported_at_secs: real_now,
            cleared_before_epoch: 0,
            habits: vec![UserSyncHabit {
                raw_code: "uks".to_string(),
                context_prev: String::new(),
                surface: "汞".to_string(),
                pos_hits: 3,
                locked_hits: 2,
                neg_hits: 0,
                updated_at: real_now.saturating_sub(45 * day),
            }],
            bigrams: Vec::new(),
            app_affinity: Vec::new(),
            negative_feedback: Vec::new(),
        };
        store.import_sync_snapshot(&snap).expect("import aged habit");

        let decayed_45 = store.span_delta_with_half_life("uks", None, "汞", 45.0);
        let undecayed = store.span_delta_with_half_life("uks", None, "汞", 0.0);
        assert!(
            (undecayed - base).abs() < 1e-6,
            "undecayed={undecayed}, base={base}"
        );
        assert!(
            (decayed_45 - base * 0.5).abs() < 0.01,
            "decayed_45={decayed_45}, expected={}",
            base * 0.5
        );
    }
}
