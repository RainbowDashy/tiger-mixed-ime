#![forbid(unsafe_code)]

pub mod amend;
pub mod compiled;
mod decoder;
mod dict;
pub mod fast_phrases;
pub mod filter;
pub mod fivegram;
pub mod learning;
mod lexicon;
mod lm;
pub mod neural;
pub mod overrides_ui;
pub mod packs;
pub mod pool;
mod session;

use std::{fs, path::{Path, PathBuf}, sync::{atomic::{AtomicU64, Ordering}, Arc, OnceLock}};
pub use compiled::CompiledStats;
pub use decoder::{CandidateGateMeta, DecodeStepTelemetry, WaterfallCaseDiag, WaterfallStage};
use dict::TigerDict;
pub use fast_phrases::{FastPhraseEntry, FastPhraseTable};
use fivegram::FivegramLm;
pub use learning::{
    encode_regime_tag, engine_regime_tag, AmendCorrection, LearningWriteGate,
    SchemeLearningAdapter, REGIME_FIVEGRAM, REGIME_NEURAL, REGIME_NEURAL_TIER_MASK,
    REGIME_NEURAL_TIER_SHIFT, REGIME_TWO_CODE,
};
use lexicon::EnglishLexicon;
use lm::{Compound2Map, ZhLm};
pub use neural::NeuralCancelToken;
use neural::TinyTransformerLm;
use packs::PackManager;
#[cfg(not(target_arch = "wasm32"))]
pub use pool::{AsyncEngineHost, RefinedCallback};
pub use pool::{SessionPool, MAX_ACTIVE_SESSIONS, MAX_LIVE_ENTITIES};
pub use session::Session;
#[cfg(target_arch = "wasm32")]
pub use tiger_store::set_now_unix_secs;
use tiger_store::{CompanionAssets, UserStore};
use tiger_types::{
    CandidateOverrideEntry, CharCodeInfo, CodeBadge, DecodeConfig, EngineStats, InputScheme,
    PackInfo, SpanKind, UpsertPhraseRequest, UserStoreSummary, UserSyncImportReport,
    UserSyncSnapshot,
};

pub fn load_persisted_config(user_dir: &Path) -> DecodeConfig {
    fs::read_to_string(user_dir.join("config.json"))
        .ok()
        .and_then(|r| serde_json::from_str::<DecodeConfig>(&r).ok())
        .unwrap_or_default()
}

pub fn save_persisted_config(user_dir: &Path, config: &DecodeConfig) -> Result<(), String> {
    fs::create_dir_all(user_dir).map_err(|e| format!("Failed to create user_dir {}: {e}", user_dir.display()))?;
    let path = user_dir.join("config.json");
    let json = serde_json::to_string_pretty(config).map_err(|e| format!("Failed to serialize config.json: {e}"))?;
    fs::write(&path, json).map_err(|e| format!("Failed to write {}: {e}", path.display()))
}

pub const DEFAULT_FIVEGRAM_CANDIDATES: &[&str] = &[
    "tiger-fivegram-tgrlm06-max.bin",
    "tiger-fivegram-tgrlm06-25m.bin",
    "tiger-fivegram-tgrlm06-21m.bin",
];

pub const DEFAULT_NEURAL_CANDIDATES: &[&str] = &[
    "tiger-qwen3-tgrnn03-10l.tgrnn",
    "tiger-qwen3-tgrnn03-12l.tgrnn",
    "tiger-qwen3-tgrnn03-20l.tgrnn",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelSelection<'a> { Auto, Path(&'a Path), Disabled }

fn describe_fivegram_model(fg: &FivegramLm, path: Option<&Path>) -> String {
    match path.and_then(Path::file_name).and_then(|n| n.to_str()).unwrap_or("") {
        "tiger-fivegram-tgrlm06-max.bin" => format!("{}-Max (tiger-fivegram-tgrlm06-max.bin)", fg.format_tag()),
        "" => fg.format_tag().to_string(),
        f => format!("{} ({f})", fg.format_tag()),
    }
}

fn describe_neural_model(nn: &TinyTransformerLm, path: Option<&Path>) -> String {
    let fname = path.and_then(Path::file_name).and_then(|n| n.to_str()).unwrap_or("");
    let friendly = match fname {
        "tiger-qwen3-tgrnn03-10l.tgrnn" => Some("Tiger-Qwen3-TGRNN03-10L"),
        "tiger-qwen3-tgrnn03-12l.tgrnn" => Some("Tiger-Qwen3-TGRNN03-12L"),
        "tiger-qwen3-tgrnn03-20l.tgrnn" => Some("Tiger-Qwen3-TGRNN03-20L"),
        _ => None,
    };
    match friendly {
        Some(name) => format!("{name} ({}, Exact-Z)", nn.format_tag()),
        None if !fname.is_empty() => format!("{} ({fname}, {}L d={})", nn.format_tag(), nn.n_layers, nn.d_model),
        None => format!("{} ({}L d={})", nn.format_tag(), nn.n_layers, nn.d_model),
    }
}

fn resolve_model_asset<T>(
    selection: ModelSelection<'_>, env_key: &str, model_dirs: &[PathBuf], candidates: &[&str],
    load: impl Fn(&Path) -> Result<T, String>,
) -> Result<Option<(T, PathBuf)>, String> {
    match selection {
        ModelSelection::Disabled => Ok(None),
        ModelSelection::Path(p) => Ok(Some((load(p)?, p.to_path_buf()))),
        ModelSelection::Auto => {
            if let Ok(env_val) = std::env::var(env_key) {
                let p = Path::new(env_val.trim());
                return if !env_val.trim().is_empty() && p.is_file() { Ok(Some((load(p)?, p.to_path_buf()))) } else { Ok(None) };
            }
            for dir in model_dirs {
                for fname in candidates {
                    let p = dir.join(fname);
                    if p.is_file() { return Ok(Some((load(&p)?, p))); }
                }
            }
            Ok(None)
        }
    }
}

static NEXT_ENGINE_REV: AtomicU64 = AtomicU64::new(1);

pub(crate) struct MohuZrmAssets {
    pub(crate) dict: TigerDict,
    pub(crate) compound2: Compound2Map,
}

pub struct Engine {
    pub(crate) dict: TigerDict, pub(crate) lexicon: EnglishLexicon, pub(crate) lm: ZhLm,
    pub(crate) companion: Arc<CompanionAssets>, pub(crate) store: Arc<UserStore>,
    pub(crate) packs: PackManager, pub(crate) fast_phrases: FastPhraseTable,
    mohu_fast_phrases: OnceLock<FastPhraseTable>,
    mohu_fast_phrases_builtin_fallback: bool,
    mohu_zrm_path: Option<PathBuf>,
    mohu_zrm_assets: OnceLock<Option<MohuZrmAssets>>,
    source_data_dir: Option<PathBuf>, source_user_dir: Option<PathBuf>,
    engine_revision: u64, stats: EngineStats,
}

impl Engine {
    pub fn load_from_dir(data_dir: &Path) -> Result<Self, String> { Self::load_from_dir_with_user_dir(data_dir, None) }
    /// Load engine assets from `data_dir` with an explicitly isolated in-memory `UserStore`
    /// (never opens or creates `data_dir/user_habits.db` and requires zero temporary directory writes).
    pub fn load_from_dir_in_memory_store(data_dir: &Path) -> Result<Self, String> {
        Self::load_from_dir_internal(
            data_dir,
            None,
            ModelSelection::Auto,
            DEFAULT_FIVEGRAM_CANDIDATES,
            ModelSelection::Auto,
            DEFAULT_NEURAL_CANDIDATES,
            true,
        )
    }
    pub fn load_from_dir_with_user_dir(data_dir: &Path, user_dir: Option<&Path>) -> Result<Self, String> {
        Self::load_from_dir_with_options(data_dir, user_dir, ModelSelection::Auto, DEFAULT_FIVEGRAM_CANDIDATES, ModelSelection::Auto, DEFAULT_NEURAL_CANDIDATES)
    }

    pub fn load_from_dir_with_options(
        data_dir: &Path, user_dir: Option<&Path>, fivegram_selection: ModelSelection<'_>, fivegram_candidates: &[&str],
        neural_selection: ModelSelection<'_>, neural_candidates: &[&str],
    ) -> Result<Self, String> {
        Self::load_from_dir_internal(
            data_dir, user_dir, fivegram_selection, fivegram_candidates, neural_selection, neural_candidates, false,
        )
    }

    fn load_from_dir_internal(
        data_dir: &Path, user_dir: Option<&Path>, fivegram_selection: ModelSelection<'_>, fivegram_candidates: &[&str],
        neural_selection: ModelSelection<'_>, neural_candidates: &[&str], in_memory_store: bool,
    ) -> Result<Self, String> {
        let has_yaml_sources = data_dir.join("tigress.dict.yaml").is_file() || data_dir.join("tiger.dict.yaml").is_file();
        let cache_paths: Vec<_> = user_dir.into_iter().chain(std::iter::once(data_dir)).map(|d| d.join("core.tigerdict")).collect();
        let cached = cache_paths.iter().enumerate().find_map(|(idx, path)| {
            let status = compiled::inspect_compiled_cache(path, data_dir, has_yaml_sources)?;
            compiled::load_compiled_with_companion(path).ok().map(|assets| (idx, assets, status))
        });
        let ((dict, lexicon, mut lm, embedded_companion), companion_status) = if let Some((idx, assets, status)) = cached {
            if idx > 0 {
                if let Some(udir) = user_dir.filter(|u| *u != data_dir) {
                    let stale_user_cache = udir.join("core.tigerdict");
                    if stale_user_cache.is_file() {
                        let _ = fs::remove_file(&stale_user_cache);
                    }
                }
            }
            (assets, Some(status))
        } else {
            let (dict, lexicon, mut lm) = Self::load_text_assets(data_dir)?;
            lm.build_compound2_index(&dict);
            let mut rebuilt = None;
            for path in &cache_paths {
                if compiled::write_compiled_for_dir(path, &dict, &lexicon, &lm, data_dir).is_ok() {
                    if let Ok(assets) = compiled::load_compiled_with_companion(path) {
                        rebuilt = Some((assets, compiled::inspect_compiled_cache(path, data_dir, has_yaml_sources)));
                        break;
                    }
                }
            }
            rebuilt.unwrap_or(((dict, lexicon, lm, None), None))
        };

        let model_dirs = build_model_search_dirs(data_dir, user_dir);
        let mut fivegram_model = None;
        if let Some((fg, fg_path)) = resolve_model_asset(fivegram_selection, "TIGER_FIVEGRAM_BIN", &model_dirs, fivegram_candidates, FivegramLm::load)? {
            fivegram_model = Some(describe_fivegram_model(&fg, Some(&fg_path)));
            lm.set_fivegram(fg);
        }

        let mut neural_model = None;
        if let Some((mut nn, nn_path)) = resolve_model_asset(neural_selection, "TIGER_NEURAL_BIN", &model_dirs, neural_candidates, TinyTransformerLm::load)? {
            let env_f32 = |k: &str| std::env::var(k).ok().and_then(|s| s.trim().parse::<f64>().ok()).filter(|v| v.is_finite()).map(|v| v as f32);
            nn.override_params(env_f32("TIGER_NEURAL_ALPHA"), env_f32("TIGER_NEURAL_EOS_W"), env_f32("TIGER_NEURAL_GATE"));
            nn.override_fusion_params(env_f32("TIGER_NEURAL_LAMBDA"), env_f32("TIGER_NEURAL_GAMMA"), env_f32("TIGER_NEURAL_BO_GATE"));
            if let Some(bos_scale) = env_f32("TIGER_NEURAL_BOS_SCALE") { nn.set_bos_first_tok_scale(bos_scale); }
            neural_model = Some(describe_neural_model(&nn, Some(&nn_path)));
            lm.set_neural(nn);
        }

        let companion = Arc::new(match companion_status {
            Some(compiled::CacheCompanionStatus::UseEmbedded) => {
                embedded_companion.unwrap_or_else(|| CompanionAssets::load_from_dir(data_dir))
            }
            Some(compiled::CacheCompanionStatus::DiskOverride) => {
                CompanionAssets::with_disk_overrides(data_dir, embedded_companion)
            }
            None => CompanionAssets::load_from_dir(data_dir),
        });
        let store = if in_memory_store {
            Arc::new(UserStore::open_in_memory()?)
        } else {
            let db_path = match user_dir {
                Some(udir) => { let _ = fs::create_dir_all(udir); udir.join("user_habits.db") }
                None => data_dir.join("user_habits.db"),
            };
            Arc::new(UserStore::open(&db_path).or_else(|_| UserStore::open_in_memory())?)
        };
        let fast_phrases = FastPhraseTable::load_from_dir(data_dir, user_dir);
        let mut engine = Self::assemble(dict, lexicon, lm, companion, store, PackManager::discover(data_dir, user_dir), fast_phrases);
        engine.source_data_dir = Some(data_dir.to_path_buf());
        engine.source_user_dir = user_dir.map(Path::to_path_buf);
        engine.mohu_fast_phrases_builtin_fallback = true;
        engine.mohu_zrm_path = user_dir
            .map(|u| u.join("mohu_zrm.dict.yaml"))
            .filter(|p| p.is_file())
            .or_else(|| Some(data_dir.join("mohu_zrm.dict.yaml")).filter(|p| p.is_file()));
        if engine.mohu_zrm_path.is_some() {
            engine.stats.available_schemes = vec![InputScheme::Tiger, InputScheme::MohuZrm];
        }
        engine.stats.fivegram_model = fivegram_model;
        engine.stats.neural_model = neural_model;
        Ok(engine)
    }

    pub fn load_text_only_for_compile(data_dir: &Path) -> Result<Self, String> {
        let (dict, lexicon, lm) = Self::load_text_assets(data_dir)?;
        let mut engine = Self::assemble(dict, lexicon, lm, Arc::new(CompanionAssets::empty()), Arc::new(UserStore::open_in_memory()?), PackManager::empty(), FastPhraseTable::empty());
        engine.source_data_dir = Some(data_dir.to_path_buf());
        Ok(engine)
    }

    fn load_text_assets(data_dir: &Path) -> Result<(TigerDict, EnglishLexicon, ZhLm), String> {
        let dict_path = ["tigress.dict.yaml", "tiger.dict.yaml"].into_iter().map(|n| data_dir.join(n)).find(|p| p.is_file())
            .ok_or_else(|| format!("Neither tigress.dict.yaml nor tiger.dict.yaml found in {}", data_dir.display()))?;
        let read = |p: &Path| fs::read_to_string(p).map_err(|e| format!("Failed reading {}: {e}", p.display()));
        let dict = TigerDict::from_yaml(&read(&dict_path)?)?;
        let en_path = data_dir.join("en_lexicon.tsv");
        let lexicon = if en_path.is_file() { EnglishLexicon::from_tsv(&read(&en_path)?) } else { EnglishLexicon::minimal_fallback() };
        let lm_path = data_dir.join("zh_lm.tsv");
        let mut lm = if lm_path.is_file() { ZhLm::from_tsv(&read(&lm_path)?) } else { ZhLm::minimal_fallback() };
        if let Ok(ci_raw) = fs::read_to_string(data_dir.join("tigress_ci.dict.yaml")) { lm.ingest_rime_phrase_dict(&ci_raw); }
        Ok((dict, lexicon, lm))
    }

    pub fn compile_to_file(&self, out_path: &Path) -> Result<CompiledStats, String> {
        let source_dir = self.source_data_dir.as_deref()
            .or_else(|| out_path.parent())
            .unwrap_or_else(|| Path::new("."));
        compiled::write_compiled_for_dir_with_companion(
            out_path,
            &self.dict,
            &self.lexicon,
            &self.lm,
            source_dir,
            Some(self.companion.as_ref()),
        )
    }

    pub fn from_compiled_bytes(core_bytes: &[u8], roots_tsv: &str, quick_symbols_tsv: &str, pinyin_tsv: &str) -> Result<Self, String> {
        let (dict, lexicon, lm, embedded_companion) = compiled::load_compiled_from_bytes_with_companion(core_bytes)?;
        let companion = if roots_tsv.is_empty() && quick_symbols_tsv.is_empty() && pinyin_tsv.is_empty() {
            embedded_companion.unwrap_or_else(CompanionAssets::empty)
        } else {
            CompanionAssets::from_strs_with_fallback(roots_tsv, quick_symbols_tsv, pinyin_tsv, embedded_companion)
        };
        let mut engine = Self::assemble(
            dict, lexicon, lm, Arc::new(companion),
            Arc::new(UserStore::open_in_memory()?), PackManager::empty(), FastPhraseTable::builtin_default(),
        );
        engine.mohu_fast_phrases_builtin_fallback = true;
        Ok(engine)
    }

    pub fn from_parts(tiger_yaml: &str, en_lexicon_tsv: &str, zh_lm_tsv: &str) -> Result<Self, String> {
        Ok(Self::assemble(
            TigerDict::from_yaml(tiger_yaml)?, EnglishLexicon::from_tsv(en_lexicon_tsv), ZhLm::from_tsv(zh_lm_tsv),
            Arc::new(CompanionAssets::empty()), Arc::new(UserStore::open_in_memory()?), PackManager::empty(), FastPhraseTable::empty(),
        ))
    }

    pub fn from_parts_for_scheme(dict_yaml: &str, en_lexicon_tsv: &str, zh_lm_tsv: &str, scheme: InputScheme) -> Result<Self, String> {
        match scheme {
            InputScheme::Tiger => Self::from_parts(dict_yaml, en_lexicon_tsv, zh_lm_tsv),
            InputScheme::MohuZrm => {
                let mut engine = Self::from_parts("...\n", en_lexicon_tsv, zh_lm_tsv)?;
                engine.stats.available_schemes.retain(|&s| s != InputScheme::Tiger);
                engine.with_mohu_zrm_yaml(dict_yaml)
            }
        }
    }

    pub fn with_mohu_zrm_yaml(mut self, mohu_yaml: &str) -> Result<Self, String> {
        let mohu_dict = TigerDict::from_yaml_for_scheme(mohu_yaml, InputScheme::MohuZrm)?;
        let compound2 = self.lm.make_mohu_zrm_compound2_index(&mohu_dict);
        self.mohu_zrm_assets = OnceLock::new();
        let _ = self.mohu_zrm_assets.set(Some(MohuZrmAssets { dict: mohu_dict, compound2 }));
        if !self.stats.available_schemes.contains(&InputScheme::MohuZrm) {
            self.stats.available_schemes.push(InputScheme::MohuZrm);
        }
        Ok(self)
    }

    fn assemble(dict: TigerDict, lexicon: EnglishLexicon, mut lm: ZhLm, companion: Arc<CompanionAssets>, store: Arc<UserStore>, packs: PackManager, fast_phrases: FastPhraseTable) -> Self {
        lm.build_compound2_index(&dict);
        let stats = EngineStats {
            tiger_char_count: dict.char_count, tiger_code_entries: dict.code_entries, en_word_count: lexicon.word_count(),
            zh_bigram_count: lm.bigram_count, zh_trigram_count: lm.trigram_count, zh_phrase_count: lm.phrase_count,
            pinyin_entry_count: companion.pinyin_entry_count(), quick_symbol_count: companion.quick_symbol_count(),
            has_fivegram: lm.has_fivegram(), has_neural: lm.has_neural(),
            fivegram_model: lm.fivegram.as_ref().map(|fg| describe_fivegram_model(fg, None)),
            neural_model: lm.neural.as_ref().map(|nn| describe_neural_model(nn, None)),
            available_schemes: vec![InputScheme::Tiger],
        };
        Self {
            dict, lexicon, lm, companion, store, packs, fast_phrases,
            mohu_fast_phrases: OnceLock::new(),
            mohu_fast_phrases_builtin_fallback: false,
            mohu_zrm_path: None, mohu_zrm_assets: OnceLock::new(),
            source_data_dir: None, source_user_dir: None,
            engine_revision: NEXT_ENGINE_REV.fetch_add(1, Ordering::Relaxed), stats,
        }
    }

    pub fn has_scheme(&self, scheme: InputScheme) -> bool {
        match scheme {
            InputScheme::Tiger => self.stats.available_schemes.contains(&InputScheme::Tiger),
            InputScheme::MohuZrm => {
                if let Some(loaded) = self.mohu_zrm_assets.get() {
                    loaded.is_some()
                } else {
                    self.mohu_zrm_path.as_deref().is_some_and(Path::is_file)
                }
            }
        }
    }

    pub fn available_schemes(&self) -> Vec<InputScheme> {
        let mut out = Vec::with_capacity(2);
        if self.has_scheme(InputScheme::Tiger) {
            out.push(InputScheme::Tiger);
        }
        if self.has_scheme(InputScheme::MohuZrm) {
            out.push(InputScheme::MohuZrm);
        }
        out
    }

    pub(crate) fn dict_and_compound2_for_scheme(
        &self,
        scheme: InputScheme,
    ) -> (&TigerDict, Option<&Compound2Map>) {
        if scheme == InputScheme::MohuZrm {
            let assets = self.mohu_zrm_assets.get_or_init(|| {
                let path = self.mohu_zrm_path.as_deref()?;
                let raw = fs::read_to_string(path).ok()?;
                let dict = TigerDict::from_yaml_for_scheme(&raw, InputScheme::MohuZrm).ok()?;
                let compound2 = self.lm.make_mohu_zrm_compound2_index(&dict);
                Some(MohuZrmAssets { dict, compound2 })
            });
            if let Some(a) = assets.as_ref() {
                return (&a.dict, Some(&a.compound2));
            }
        }
        (&self.dict, None)
    }

    #[inline]
    pub(crate) fn dict_for_scheme(&self, scheme: InputScheme) -> &TigerDict {
        self.dict_and_compound2_for_scheme(scheme).0
    }

    pub(crate) fn fast_phrases_for_scheme(&self, scheme: InputScheme) -> &FastPhraseTable {
        match scheme {
            InputScheme::Tiger => &self.fast_phrases,
            InputScheme::MohuZrm => self.mohu_fast_phrases.get_or_init(|| {
                if let Some(data_dir) = self.source_data_dir.as_deref() {
                    FastPhraseTable::load_from_dir_for_scheme(
                        data_dir,
                        self.source_user_dir.as_deref(),
                        InputScheme::MohuZrm,
                    )
                } else if self.mohu_fast_phrases_builtin_fallback {
                    FastPhraseTable::builtin_mohu_zrm()
                } else {
                    FastPhraseTable::empty_for_scheme(InputScheme::MohuZrm)
                }
            }),
        }
    }

    pub fn fast_phrase_count(&self) -> usize { self.fast_phrases.entry_count() }
    pub fn fast_phrase_count_for_scheme(&self, scheme: InputScheme) -> usize {
        if !self.has_scheme(scheme) {
            return 0;
        }
        self.fast_phrases_for_scheme(scheme).entry_count()
    }
    pub fn set_fast_phrases(&mut self, table: FastPhraseTable) {
        self.set_fast_phrases_for_scheme(InputScheme::Tiger, table);
    }
    pub fn set_fast_phrases_for_scheme(&mut self, scheme: InputScheme, table: FastPhraseTable) {
        match scheme {
            InputScheme::Tiger => self.fast_phrases = table,
            InputScheme::MohuZrm => {
                self.mohu_fast_phrases = OnceLock::new();
                let _ = self.mohu_fast_phrases.set(table);
            }
        }
        self.engine_revision = NEXT_ENGINE_REV.fetch_add(1, Ordering::Relaxed);
    }

    #[inline] pub fn engine_revision(&self) -> u64 { self.engine_revision }
    pub fn stats(&self) -> EngineStats {
        let mut stats = self.stats.clone();
        stats.available_schemes = self.available_schemes();
        stats
    }

    pub fn scheme_dict_counts(&self, scheme: InputScheme) -> (usize, usize) {
        match scheme {
            InputScheme::Tiger => (self.dict.char_count, self.dict.code_entries),
            InputScheme::MohuZrm => {
                if !self.has_scheme(InputScheme::MohuZrm) {
                    return (0, 0);
                }
                let dict = self.dict_for_scheme(InputScheme::MohuZrm);
                if dict.scheme() == InputScheme::MohuZrm {
                    (dict.char_count, dict.code_entries)
                } else {
                    (0, 0)
                }
            }
        }
    }
    pub fn has_fivegram(&self) -> bool { self.lm.has_fivegram() }
    pub fn has_neural(&self) -> bool { self.lm.has_neural() }

    pub fn set_fivegram_with_name(&mut self, fg: FivegramLm, filename: Option<&str>) {
        let label = describe_fivegram_model(&fg, filename.map(Path::new));
        self.lm.set_fivegram(fg);
        self.engine_revision = NEXT_ENGINE_REV.fetch_add(1, Ordering::Relaxed);
        self.stats.has_fivegram = true;
        self.stats.fivegram_model = Some(label);
    }
    pub fn set_neural(&mut self, nn: TinyTransformerLm) { self.set_neural_with_name(nn, None); }
    pub fn set_neural_with_name(&mut self, nn: TinyTransformerLm, filename: Option<&str>) {
        let label = describe_neural_model(&nn, filename.map(Path::new));
        self.lm.set_neural(nn);
        self.engine_revision = NEXT_ENGINE_REV.fetch_add(1, Ordering::Relaxed);
        self.stats.has_neural = true;
        self.stats.neural_model = Some(label);
    }
    pub fn override_neural_params(&mut self, alpha: Option<f32>, eos_w: Option<f32>, gate_tau: Option<f32>) {
        if let Some(nn) = self.lm.neural.as_mut() {
            nn.override_params(alpha, eos_w, gate_tau);
            self.engine_revision = NEXT_ENGINE_REV.fetch_add(1, Ordering::Relaxed);
        }
    }
    pub fn override_neural_fusion_params(&mut self, lambda_s1: Option<f32>, char_gamma: Option<f32>, backoff_gate_boost: Option<f32>) {
        if let Some(nn) = self.lm.neural.as_mut() {
            nn.override_fusion_params(lambda_s1, char_gamma, backoff_gate_boost);
            self.engine_revision = NEXT_ENGINE_REV.fetch_add(1, Ordering::Relaxed);
        }
    }
    pub fn active_neural_fusion_params(&self, is_2code_cruise: bool) -> Option<neural::NeuralFusionParams> {
        self.lm.neural.as_ref().map(|nn| nn.active_fusion_params(self.lm.has_fivegram(), is_2code_cruise))
    }
    pub fn list_packs(&self) -> Vec<PackInfo> { self.packs.list_packs() }
    pub fn enabled_packs(&self) -> Vec<String> { self.packs.enabled_packs() }
    pub fn set_enabled_packs(&self, pack_ids: &[String]) -> Vec<PackInfo> { self.packs.set_enabled_packs(pack_ids, &self.dict) }
    pub fn register_pack_from_tsv(&self, manifest_json: &str, en_tsv: Option<&str>, zh_tsv: Option<&str>) -> Result<PackInfo, String> {
        self.packs.register_pack_from_tsv(manifest_json, en_tsv, zh_tsv, &self.dict)
    }
    pub fn flush_user_store(&self) { self.store.flush(); }
    pub fn user_store(&self) -> &UserStore { &self.store }
    /// Flush the current `UserStore` and reopen from `user_dir` (or a fresh in-memory store if `None`),
    /// bumping `engine_revision` so all session decode caches invalidate cleanly without reloading LMs.
    pub fn reopen_user_store(&mut self, user_dir: Option<&Path>) -> Result<(), String> {
        self.store.flush_checked()?;
        let store = match user_dir {
            Some(dir) => {
                let _ = fs::create_dir_all(dir);
                UserStore::open(&dir.join("user_habits.db"))?
            }
            None => UserStore::open_in_memory()?,
        };
        self.store = Arc::new(store);
        self.engine_revision = NEXT_ENGINE_REV.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    /// Returns `true` if `text` is a static dictionary / pack known phrase (partitionable in `zh_lm`).
    pub fn is_known_phrase(&self, text: &str, enabled_packs: &[String], scheme: InputScheme) -> bool {
        let chars: Vec<char> = text.chars().collect();
        if chars.len() < 2 {
            return false;
        }
        let dict = self.dict_for_scheme(scheme);
        let (overlay, _) = self.packs.resolve_overlay(enabled_packs, dict);
        self.lm.is_partitionable_known_phrase(&chars, Some(&overlay))
    }
    pub fn forget_user_habit(&self, query: &str) -> Result<usize, String> { self.store.forget_habit(query) }
    pub fn forget_user_habit_for_scheme(&self, query: &str, scheme: Option<InputScheme>) -> Result<usize, String> {
        self.store.forget_habit_for_scheme(query, scheme)
    }
    /// Explicitly pin `surface` (normalized to canonical Simplified Chinese) at 1-based `pin_slot`
    /// (`1..=20`) for `(scheme, code)`. Overrides built-in `FastPhrase`, learned habits, and static LM.
    pub fn pin_candidate_at(
        &self,
        scheme: InputScheme,
        code: &str,
        surface: &str,
        pin_slot: u8,
    ) -> Result<CandidateOverrideEntry, String> {
        if !self.has_scheme(scheme) {
            return Err(format!(
                "Input scheme '{}' is not available in the loaded engine",
                scheme.as_str()
            ));
        }
        let canonical = filter::traditional_to_simplified(surface.trim());
        self.store.pin_candidate_at(scheme, code, &canonical, pin_slot)
    }
    /// Remove an active `Pin` override for `(scheme, code, surface)` (normalized to Simplified),
    /// recording a `.tigersync` deletion tombstone.
    pub fn unpin_candidate(
        &self,
        scheme: InputScheme,
        code: &str,
        surface: &str,
    ) -> Result<bool, String> {
        let canonical = filter::traditional_to_simplified(surface.trim());
        self.store.unpin_candidate(scheme, code, &canonical)
    }
    /// Explicitly hide `surface` (normalized to canonical Simplified Chinese) for `(scheme, code)`,
    /// or globally for `MohuZrm` multi-char phrases when `code` is `None`, `Some("")`, or `Some("*")`.
    /// Purges matching residual learning entries and blocks future re-learning until unhidden.
    pub fn hide_candidate(
        &self,
        scheme: InputScheme,
        code: Option<&str>,
        surface: &str,
    ) -> Result<CandidateOverrideEntry, String> {
        if !self.has_scheme(scheme) {
            return Err(format!(
                "Input scheme '{}' is not available in the loaded engine",
                scheme.as_str()
            ));
        }
        let canonical = filter::traditional_to_simplified(surface.trim());
        self.store.hide_candidate(scheme, code, &canonical)
    }
    /// Remove an active `Hide` override for `(scheme, code, surface)` (normalized to Simplified),
    /// recording a `.tigersync` deletion tombstone.
    pub fn unhide_candidate(
        &self,
        scheme: InputScheme,
        code: Option<&str>,
        surface: &str,
    ) -> Result<bool, String> {
        let canonical = filter::traditional_to_simplified(surface.trim());
        self.store.unhide_candidate(scheme, code, &canonical)
    }
    /// List active `Pin` / `Hide` overrides, optionally filtered by `scheme`.
    pub fn list_candidate_overrides(&self, scheme: Option<InputScheme>) -> Vec<CandidateOverrideEntry> {
        self.store.list_candidate_overrides(scheme)
    }
    pub fn user_store_summary(&self) -> UserStoreSummary { self.store.summary() }
    pub fn upsert_custom_phrase(&self, mut req: UpsertPhraseRequest) -> Result<UserStoreSummary, String> {
        let trimmed = req.code.trim();
        if let Some(rest) = trimmed.strip_prefix(tiger_store::MOHU_ZRM_CODE_PREFIX) {
            if !self.has_scheme(InputScheme::MohuZrm) {
                return Err(format!(
                    "Input scheme '{}' is not available in the loaded engine",
                    InputScheme::MohuZrm.as_str()
                ));
            }
            if rest.trim().is_empty() {
                return Err("Custom phrase trigger code must not be empty".to_string());
            }
        }
        if let Some(scheme) = req.input_scheme {
            if !self.has_scheme(scheme) {
                return Err(format!("Input scheme '{}' is not available in the loaded engine", scheme.as_str()));
            }
            if !trimmed.is_empty() && !trimmed.starts_with('/') && !trimmed.starts_with(';') {
                let base = trimmed
                    .strip_prefix(tiger_store::MOHU_ZRM_CODE_PREFIX)
                    .unwrap_or(trimmed)
                    .trim();
                if base.is_empty() {
                    return Err("Custom phrase trigger code must not be empty".to_string());
                }
                req.code = decoder::scheme_code_key(scheme, base).into_owned();
            }
        }
        self.store.upsert_phrase(req)?;
        Ok(self.store.summary())
    }
    pub fn delete_custom_phrase(&self, id: i64) -> Result<UserStoreSummary, String> { self.store.delete_phrase(id)?; Ok(self.store.summary()) }
    pub fn clear_user_habits(&self, clear_phrases: bool, clear_notebook: bool) -> Result<UserStoreSummary, String> {
        self.store.clear_habits(clear_phrases, clear_notebook)?;
        Ok(self.store.summary())
    }
    pub fn clear_user_habits_for_scheme(&self, scheme: InputScheme, clear_inline_phrases: bool) -> Result<usize, String> {
        self.store.clear_habits_for_scheme(scheme, clear_inline_phrases)
    }
    pub fn export_sync_snapshot(&self) -> UserSyncSnapshot { self.store.export_sync_snapshot() }
    pub fn import_sync_snapshot(&self, snapshot: &UserSyncSnapshot) -> Result<UserSyncImportReport, String> { self.store.import_sync_snapshot(snapshot) }

    pub fn lookup_chars(&self, text: &str, enable_stem2: bool) -> Vec<CharCodeInfo> {
        self.lookup_chars_for_scheme(text, enable_stem2, InputScheme::Tiger)
    }

    pub fn lookup_chars_for_scheme(&self, text: &str, enable_stem2: bool, scheme: InputScheme) -> Vec<CharCodeInfo> {
        let dict = self.dict_for_scheme(scheme);
        let primary_tier = |len: usize| match len { 1 => SpanKind::Single1, 2 => SpanKind::Primary2, 3 => SpanKind::Primary3, _ => SpanKind::Primary4 };
        text.chars().filter_map(|ch| {
            let mut info = match dict.lookup_char_info(ch, enable_stem2) {
                Some(info) => info,
                None if scheme == InputScheme::Tiger && dict.scheme() == InputScheme::Tiger => {
                    let root = self.companion.root_info(ch)?;
                    let mut codes = Vec::new();
                    if !root.short_code.is_empty() && root.short_code != root.full_code {
                        codes.push(CodeBadge { code: root.short_code.clone(), tier: primary_tier(root.short_code.len()), rank: 1 });
                    }
                    if !root.full_code.is_empty() {
                        let tier = if codes.is_empty() { primary_tier(root.full_code.len()) }
                            else if root.full_code.len() == 3 { SpanKind::Redundant3 } else { SpanKind::Redundant4 };
                        codes.push(CodeBadge { code: root.full_code.clone(), tier, rank: 1 });
                    }
                    CharCodeInfo { ch: ch.to_string(), codes, root_split: String::new(), pinyin: String::new() }
                }
                None => return None,
            };
            if let Some(root) = self.companion.root_info(ch) {
                info.root_split = root.annotated_split;
                info.pinyin = root.tone_pinyin;
            }
            Some(info)
        }).collect()
    }

    pub fn encode_sentence_hint(&self, sentence: &str, enable_stem2: bool) -> String {
        self.encode_sentence_hint_for_scheme(sentence, enable_stem2, InputScheme::Tiger)
    }

    pub fn encode_sentence_hint_for_scheme(&self, sentence: &str, enable_stem2: bool, scheme: InputScheme) -> String {
        let dict = self.dict_for_scheme(scheme);
        session::encode_sentence_hint_impl(sentence, enable_stem2, dict, &self.lexicon, &self.packs.snapshot_overlay())
    }

    pub fn diagnose_waterfall(&self, keystrokes: &str, alt_cmps: &[String], config: &DecodeConfig, live_session: Option<&Session>) -> WaterfallCaseDiag {
        let norm_alts: Vec<String> = alt_cmps.iter().map(|s| decoder::strip_spaces(s)).collect();
        let owned_replay;
        let sess = match live_session {
            Some(s) => s,
            None => { owned_replay = session::replay_keystrokes_readonly(self, keystrokes, config); &owned_replay }
        };
        let committed_prefix = sess.committed_history_str();
        let segments = sess.parsed_segments();
        let prefix_cmp = decoder::strip_spaces(committed_prefix);
        let suffix_alts: Vec<String> = if prefix_cmp.is_empty() {
            norm_alts.clone()
        } else {
            norm_alts.iter().filter_map(|alt| alt.strip_prefix(&prefix_cmp).map(str::to_string)).collect()
        };

        if !prefix_cmp.is_empty() && suffix_alts.is_empty() {
            return WaterfallCaseDiag { stage: WaterfallStage::ModelRankMiss, stage1_rank: None, score_deficit: None };
        }
        if segments.is_empty() {
            return WaterfallCaseDiag { stage: WaterfallStage::DictOrGateMiss, stage1_rank: None, score_deficit: None };
        }
        let (dict, comp2_override) = self.dict_and_compound2_for_scheme(config.input_scheme);
        let (pack_overlay, _) = self.packs.resolve_overlay(&config.enabled_packs, dict);
        decoder::diagnose_waterfall_segments(
            &segments, committed_prefix, sess.step_telemetry_ref(),
            &suffix_alts, config, dict, &self.lexicon, &self.lm, &self.companion, &self.store, &pack_overlay, comp2_override,
        )
    }

    pub fn session_step_telemetry<'a>(&self, session: &'a Session) -> &'a DecodeStepTelemetry {
        session.step_telemetry_ref()
    }
}

fn build_model_search_dirs(data_dir: &Path, user_dir: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs = Vec::with_capacity(3);
    if let Some(udir) = user_dir {
        dirs.push(udir.join("models"));
        if udir != data_dir { dirs.push(udir.to_path_buf()); }
    }
    dirs.push(data_dir.to_path_buf());
    dirs
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};
    use tiger_types::{DecodeConfig, InputMode, KeyAction, SessionSnapshot, SpanKind};

    const SAMPLE_TIGRESS_YAML: &str = concat!(
        "name: tigress\nversion: \"2026.08.14\"\nsort: by_weight\ncolumns:\n  - text\n  - weight\n  - code\n  - stem\n...\n",
        "的\t10359470\tu\tun\n的\t256\tuni\n的\t256\tunid\n一\t4346343\tf\tfi\n一\t256\tfi\n是\t3240478\to\tot\n是\t256\tots\n",
        "不\t3217018\tc\tcb\n不\t256\tcb\n在\t2565479\tn\tng\n在\t256\tnggt\n我\t2302420\tt\ttu\n我\t256\ttupg\n",
        "人\t2289348\tj\tjr\n人\t256\tjr\n仅\t92355\tjr\n层\t61523\tcb\n大\t1442576\tm\tmd\n启\t22157\tmd\n大\t256\tmd\n",
        "个\t1485568\tjg\n个\t256\tjgs\n上\t1392471\tyf\n上\t256\tyfi\n用\t607554\tty\n问\t369839\tadk\n代\t249263\tjp\n",
        "代\t256\tjpi\n提\t242654\tuo\n提\t256\tuot\n提\t256\tuots\n口\t235245\tdk\n接\t227523\tuib\n接\t397\tuibn\n",
        "目\t227134\tqm\n题\t192180\tot\n题\t256\totw\n题\t256\totwy\n务\t178334\ths\n务\t256\thsl\n交\t168754\tab\n",
        "交\t256\tabi\n服\t127960\tvz\n服\t256\tvzr\n服\t256\tvzry\n调\t121390\tsmg\n调\t397\tsmgd\n写\t109315\twf\n",
        "写\t256\twfa\n写\t256\twfaf\n皇\t94049\tun\n项\t79222\tuw\n项\t256\tuwy\n挥\t62192\tuwy\n试\t72771\tsp\n",
        "试\t256\tspug\n测\t42054\tko\n测\t256\tkop\n测\t256\tkopd\n库\t28520\txyc\n码\t19839\tmn\n码\t256\tmnm\n",
        "仓\t11533\tjzj\n竹\t18801\tru\n诉\t69483\tst\n欢\t64250\tre\n已\t474152\tvi\n须\t101515\tew\n养\t54459\tgi\n",
        "失\t142754\tth\n白\t208207\tub\n亮\t48729\tgo\n他\t2260948\tje\n鹰\t13244\txjux\n珪\t257\tnggt\n多字词\t999999\tabcd\n",
    );

    const SAMPLE_EN_TSV: &str = concat!(
        "go\tgo\t-5.8\t1\npr\tpr\t-6.8\t1\ngit\tgit\t-7.4\t1\napi\tapi\t-7.1\t1\nrpc\trpc\t-7.8\t1\nrust\trust\t-7.6\t1\n",
        "code\tcode\t-6.6\t1\nqwen\tqwen\t-7.9\t1\nreview\treview\t-6.9\t1\ngithub\tGitHub\t-7.2\t1\ndocker\tDocker\t-7.5\t1\nserver\tserver\t-6.7\t1\n",
    );

    const SAMPLE_ZH_LM_TSV: &str = concat!(
        "U\t的\t-3.2\nU\t一\t-4.1\nU\t是\t-4.3\nU\t不\t-4.3\nU\t在\t-4.6\nU\t我\t-4.7\nU\t人\t-4.7\nU\t个\t-5.1\nU\t上\t-5.2\nU\t用\t-5.9\n",
        "U\t代\t-6.8\nU\t码\t-7.8\nU\t仓\t-8.2\nU\t库\t-7.5\nU\t服\t-7.1\nU\t务\t-6.9\nU\t调\t-7.2\nU\t接\t-6.9\nU\t口\t-6.8\nU\t提\t-6.8\n",
        "U\t交\t-7.0\nU\t写\t-7.3\nU\t测\t-8.0\nU\t试\t-7.4\nU\t项\t-7.4\nU\t目\t-6.9\nU\t问\t-6.4\nU\t题\t-6.9\n",
        "B\t写个\t-2.2\nB\t代码\t-0.9\nB\t仓库\t-0.8\nB\t服务\t-1.0\nB\t调用\t-1.1\nB\t接口\t-0.9\nB\t提交\t-1.0\nB\t上的\t-1.2\nB\t测试\t-0.9\nB\t项目\t-1.0\nB\t问题\t-0.9\n",
        "T\t服务调\t-1.8\nT\t务调用\t-0.8\nW\t代码\t2.0\nW\t仓库\t2.2\nW\t服务\t2.0\nW\t调用\t2.0\nW\t接口\t2.1\nW\t提交\t2.0\nW\t上的\t1.4\nW\t测试\t2.1\nW\t项目\t2.0\nW\t问题\t2.0\n",
        "X\tL\t用\t1.1\nX\tL\t写\t0.9\nX\tL\t个\t0.9\nX\tL\t交\t0.9\nX\tR\t的\t1.0\nX\tR\t上\t1.0\nX\tR\t仓\t1.2\nX\tR\t服\t0.9\nX\tR\t接\t0.9\nX\tR\t代\t0.9\n",
    );

    fn sample_engine() -> Engine { Engine::from_parts(SAMPLE_TIGRESS_YAML, SAMPLE_EN_TSV, SAMPLE_ZH_LM_TSV).unwrap() }
    fn mk_engine(yaml: &str, en: &str, lm: &str) -> Engine { Engine::from_parts(yaml, en, lm).unwrap() }

    fn type_str(session: &mut Session, engine: &Engine, s: &str) -> SessionSnapshot {
        let mut snap = session.snapshot(engine);
        for ch in s.chars() {
            let action = match ch {
                ' ' => KeyAction::Space, '\n' => KeyAction::Enter, '\u{0008}' | '⌫' => KeyAction::Backspace,
                c => KeyAction::Char { ch: c },
            };
            snap = session.handle_key(engine, action);
        }
        snap
    }

    fn reset_and_type(session: &mut Session, engine: &Engine, s: &str) -> SessionSnapshot {
        session.reset(true, engine);
        type_str(session, engine, s)
    }

    fn decode_with(engine: &Engine, cfg: &DecodeConfig, keys: &str) -> SessionSnapshot {
        type_str(&mut Session::new(cfg.clone()), engine, keys)
    }

    fn decode_ctx(engine: &Engine, cfg: &DecodeConfig, ctx: &str, keys: &str) -> SessionSnapshot {
        let mut s = Session::new(cfg.clone());
        if !ctx.is_empty() { s.sync_context(ctx); }
        type_str(&mut s, engine, keys)
    }

    fn select_text(session: &mut Session, engine: &Engine, snap: &SessionSnapshot, target: &str) -> SessionSnapshot {
        let idx = snap.candidates.iter().position(|c| c.text == target).unwrap_or_else(|| {
            panic!("candidate `{target}` missing from {:?}", snap.candidates.iter().map(|c| &c.text).collect::<Vec<_>>())
        });
        session.handle_key(engine, KeyAction::SelectCandidate { index: idx + 1 })
    }

    fn phrase_req(code: &str, content: &str, comment: &str, input_scheme: Option<InputScheme>) -> UpsertPhraseRequest {
        UpsertPhraseRequest { id: None, code: code.into(), content: content.into(), comment: comment.into(), sort_order: 1, enabled: true, input_scheme }
    }

    fn real_data_dir() -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data") }

    fn load_real_3g(tag: &str, required: &[&str]) -> Option<(TempDir, Engine)> {
        let data_dir = real_data_dir();
        if !required.iter().all(|f| data_dir.join(f).is_file()) { return None; }
        let tmp = TempDir::new(tag);
        let mut eng = Engine::load_from_dir_with_options(&data_dir, Some(&tmp.0), ModelSelection::Disabled, &[], ModelSelection::Disabled, &[]).unwrap();
        eng.store = Arc::new(tiger_store::UserStore::open_in_memory().unwrap());
        Some((tmp, eng))
    }

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
            let dir = std::env::temp_dir().join(format!("tiger_lib_{tag}_{}_{nanos}", std::process::id()));
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
        fn write(&self, rel: &str, content: &str) -> PathBuf {
            let p = self.0.join(rel);
            if let Some(parent) = p.parent() { fs::create_dir_all(parent).unwrap(); }
            fs::write(&p, content).unwrap();
            p
        }
    }
    impl Drop for TempDir { fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); } }

    #[test]
    fn test_tier_classification_and_1jian_weight_restoration() {
        let engine = sample_engine();
        assert!(engine.lookup_chars("多", false).is_empty());
        assert_eq!(engine.lookup_chars("的", false)[0].codes.iter().map(|b| (b.code.as_str(), b.tier)).collect::<Vec<_>>(), vec![("uni", SpanKind::Primary3), ("unid", SpanKind::Redundant4)]);
        assert_eq!(engine.lookup_chars("的", true)[0].codes.iter().map(|b| (b.code.as_str(), b.tier)).collect::<Vec<_>>(), vec![("un", SpanKind::Stem2), ("uni", SpanKind::Primary3), ("unid", SpanKind::Redundant4)]);
        let bu = &engine.lookup_chars("不", true)[0];
        assert_eq!((bu.codes.len(), bu.codes[0].code.as_str(), bu.codes[0].tier, bu.codes[0].rank), (1, "cb", SpanKind::Primary2, 1));
        let zai = &engine.lookup_chars("在", false)[0];
        assert_eq!((zai.codes[0].code.as_str(), zai.codes[0].tier, zai.codes[0].rank), ("nggt", SpanKind::Primary4, 1));
        assert_eq!(engine.lookup_chars("写", false)[0].codes.iter().map(|b| b.tier).collect::<Vec<_>>(), vec![SpanKind::Primary2, SpanKind::Redundant3, SpanKind::Redundant4]);
        assert_eq!(engine.lookup_chars("鹰", false)[0].codes[0].tier, SpanKind::Primary4);

        let mut session = Session::new(DecodeConfig::default());
        let snap1 = type_str(&mut session, &engine, "u");
        assert_eq!((snap1.candidates[0].text.as_str(), snap1.candidates[0].spans[0].kind), ("的", SpanKind::Single1));
        let snap2 = type_str(&mut session, &engine, "n");
        assert_eq!((snap2.candidates[0].text.as_str(), snap2.candidates[0].spans[0].kind), ("的", SpanKind::Stem2));
    }

    #[test]
    fn test_soft_redundancy_fallback_in_context() {
        let engine = sample_engine();
        let snap = type_str(&mut Session::new(DecodeConfig::default()), &engine, "kopdspug");
        assert_eq!((snap.candidates[0].text.as_str(), snap.candidates[0].spans.len()), ("测试", 2));
        assert_eq!((snap.candidates[0].spans[0].kind, snap.candidates[0].spans[1].kind), (SpanKind::Redundant4, SpanKind::Redundant4));
        assert!(snap.candidates[0].spans[0].tier_delta < 0.0);
    }

    #[test]
    fn test_modeless_english_and_backward_disambiguation() {
        let engine = sample_engine();
        let mut session = Session::new(DecodeConfig::default());
        let snap_rust = type_str(&mut session, &engine, "rust");
        assert_eq!((snap_rust.candidates[0].text.as_str(), snap_rust.candidates[0].spans[0].kind), ("rust", SpanKind::EngAuto));
        let snap_rev = reset_and_type(&mut session, &engine, "review");
        assert!(snap_rev.candidates[0].text == "review" && snap_rev.candidates[0].score > -9.5);
        assert_eq!(reset_and_type(&mut session, &engine, "githubyfuni").candidates[0].text, "GitHub 上的");
        let snap_git = reset_and_type(&mut session, &engine, "gitjzjxyc");
        assert_eq!((snap_git.candidates[0].text.as_str(), snap_git.candidates[0].spans[0].kind, snap_git.candidates[0].spans[0].surface.as_str()), ("git 仓库", SpanKind::EngAuto, "git"));
    }

    #[test]
    fn test_scheme_a_verbatim_capsule_and_cap_span() {
        let engine = sample_engine();
        let mut session = Session::new(DecodeConfig::default());
        let hint = engine.encode_sentence_hint("写个 go 服务调用 MyRpc 接口", false);
        assert_eq!(hint, "wfjg'go'vzhssmgtyMyRpc'uibdk");
        assert_eq!(type_str(&mut session, &engine, &hint).candidates[0].text, "写个 go 服务调用 MyRpc 接口");

        let snap_open = reset_and_type(&mut session, &engine, "uoab'pr");
        assert_eq!((snap_open.mode, snap_open.candidates[0].text.as_str()), (InputMode::VerbatimSpan, "提交 pr"));
        let snap_commit = session.handle_key(&engine, KeyAction::Space);
        assert_eq!((snap_commit.committed.as_deref(), snap_commit.committed_history.as_str(), snap_commit.mode), (Some("提交 pr"), "提交 pr", InputMode::Idle));

        let snap_cap1 = reset_and_type(&mut session, &engine, "GitHubyfuni");
        assert_eq!((snap_cap1.candidates[0].text.as_str(), snap_cap1.mode), ("GitHub 上的", InputMode::DualTrack));
        let snap_cap2 = reset_and_type(&mut session, &engine, "Rustjpmn");
        assert_eq!((snap_cap2.candidates[0].text.as_str(), snap_cap2.candidates[0].spans[0].kind), ("Rust 代码", SpanKind::EngCap));
        let snap_cap3 = reset_and_type(&mut session, &engine, "Github");
        assert_eq!((snap_cap3.candidates[0].text.as_str(), snap_cap3.mode), ("GitHub", InputMode::CapSpan));

        assert_eq!(reset_and_type(&mut session, &engine, "tyqwen3wfjpmn").candidates[0].text, "用 qwen3 写代码");
        assert_eq!(reset_and_type(&mut session, &engine, "GitHubyfuniPR").candidates[0].text, "GitHub 上的 PR");
        assert_eq!(reset_and_type(&mut session, &engine, "GitHubyf'go'vzhssmgty").candidates[0].text, "GitHub 上 go 服务调用");

        let snap_empty_q = reset_and_type(&mut session, &engine, "''");
        assert_eq!((snap_empty_q.mode, snap_empty_q.active_key_count), (InputMode::Idle, 0));
        assert_eq!(type_str(&mut session, &engine, "wfjg").candidates[0].text, "写个");
    }

    #[test]
    fn test_stem2_toggle_and_scale_calibration_vs_chinese_word() {
        let engine = sample_engine();
        let mut session = Session::new(DecodeConfig::default());
        let s_stem = type_str(&mut session, &engine, "tuun");
        assert_eq!((s_stem.candidates[0].text.as_str(), s_stem.candidates[0].spans[0].kind, s_stem.candidates[0].spans[1].kind), ("我的", SpanKind::Stem2, SpanKind::Stem2));
        assert_eq!(reset_and_type(&mut session, &engine, "adkot").candidates[0].text, "问题");

        let calib_engine = mk_engine(
            "...\n这\t2256430\tvu\n个\t1485568\tjg\n欢\t64250\tre\n已\t474152\tvi\n须\t101515\tew\n",
            "vujg\tvujg\t-6.2\t0\nreview\treview\t-7.5\t0\n",
            "U\t这\t-4.5\nU\t个\t-5.0\nU\t欢\t-8.2\nU\t已\t-6.2\nU\t须\t-7.9\nB\t这个\t-1.1\nW\t这个\t1.6\n",
        );
        let mut cs = Session::new(DecodeConfig::default());
        assert_eq!(type_str(&mut cs, &calib_engine, "vujg").candidates[0].text, "这个");
        let s_en = reset_and_type(&mut cs, &calib_engine, "review");
        assert!(s_en.candidates[0].text == "review" && (-12.0..=-7.5).contains(&s_en.candidates[0].score));
    }

    #[test]
    fn test_mid_sentence_semicolon_commits_punct_and_idle_quick_symbols() {
        let engine = sample_engine();
        let mut session = Session::new(DecodeConfig::default());

        // Mid-sentence DualTrack: `;` auto-commits #1 and appends Chinese semicolon `；`.
        assert_eq!(type_str(&mut session, &engine, "jr").candidates[0].text, "人");
        let s_commit = session.handle_key(&engine, KeyAction::Char { ch: ';' });
        assert_eq!((s_commit.mode, s_commit.committed.as_deref(), s_commit.committed_history.as_str()), (InputMode::Idle, Some("人；"), "人；"));
        assert_eq!(reset_and_type(&mut session, &engine, "wfjpmn;").committed_history, "写代码；");

        // CapSpan: `;` commits English span + `；`.
        assert_eq!(reset_and_type(&mut session, &engine, "Rust;").committed_history, "Rust；");

        // VerbatimSpan: `;` stays literal ASCII `;` inside `'...'`.
        assert_eq!(reset_and_type(&mut session, &engine, "'a;b' ").committed_history, "a;b");

        // smart_punctuation = false: mid-sentence `;` commits ASCII `;`.
        let mut raw_sess = Session::new(DecodeConfig { smart_punctuation: false, ..DecodeConfig::default() });
        assert_eq!(type_str(&mut raw_sess, &engine, "jr;").committed_history, "人;");
    }

    #[test]
    fn test_long_sentence_preedit_and_enter_raw_commit() {
        let engine = sample_engine();
        let mut session = Session::new(DecodeConfig::default());
        let snap = type_str(&mut session, &engine, "wfjgvzhssmgty");
        assert_eq!(snap.candidates[0].text, "写个服务调用");
        assert_eq!(snap.preedit_segments[0].style, "active_zh");
        let enter_snap = reset_and_type(&mut session, &engine, "'go'jr\n");
        assert_eq!((enter_snap.committed.as_deref(), enter_snap.mode), (Some("gojr"), InputMode::Idle));
    }

    #[test]
    fn test_decode_config_ignores_legacy_freeze_fields() {
        let legacy_json = r#"{"freeze_horizon_keys": 12, "freeze_min_score_gap": 1.8, "beam_width": 64, "pangu_spacing": false}"#;
        let parsed: DecodeConfig = serde_json::from_str(legacy_json).expect("legacy freeze fields should be ignored");
        assert_eq!((parsed.beam_width, parsed.pangu_spacing), (64, false));
        assert_eq!(parsed.page_size, DecodeConfig::default().page_size);
    }

    #[test]
    fn test_load_real_workspace_data_dir_if_present() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        if !data_dir.join("tigress.dict.yaml").is_file() { return; }
        let tmp_user = TempDir::new("real_workspace_data");
        let engine = Engine::load_from_dir_with_user_dir(&data_dir, Some(&tmp_user.0)).expect("real data dir should load");
        let stats = engine.stats();
        assert!(stats.tiger_char_count > 50_000 && stats.tiger_code_entries > 80_000 && stats.en_word_count > 0);

        for (ch, code) in [("不", "cb"), ("一", "fi"), ("人", "jr"), ("了", "rl"), ("也", "ey"), ("大", "md"), ("可", "zk"), ("而", "le"), ("行", "px")] {
            let info = engine.lookup_chars(ch, false);
            assert_eq!((info.len(), info[0].codes[0].code.as_str(), info[0].codes[0].tier, info[0].codes[0].rank), (1, code, SpanKind::Primary2, 1));
        }
        for (ch, stem) in [("的", "un"), ("我", "tu"), ("是", "ot"), ("在", "ng")] {
            assert!(engine.lookup_chars(ch, false)[0].codes.iter().all(|b| b.tier != SpanKind::Stem2));
            assert!(engine.lookup_chars(ch, true)[0].codes.iter().any(|b| b.code == stem && b.tier == SpanKind::Stem2));
        }

        let mut session = Session::new(DecodeConfig::default());
        assert_eq!(type_str(&mut session, &engine, "wfjg'go'vzhssmgtyMyRpc'uibdk").candidates[0].text, "写个 go 服务调用 MyRpc 接口");
        let mut bench_session = Session::new(DecodeConfig::default());
        assert_eq!(type_str(&mut bench_session, &engine, "tutyzhmnxhgjyjjuabziwigg").candidates[0].text, "我用虎码整句输入效率很高");

        let dev_pack = engine.list_packs().into_iter().find(|p| p.id == "developer").expect("developer pack");
        assert!(!dev_pack.enabled && dev_pack.en_word_count >= 1030 && dev_pack.zh_phrase_count >= 76);

        let bare_mixed = reset_and_type(&mut bench_session, &engine, "tutyrediswfzhmnxhgj");
        assert_ne!(bare_mixed.candidates[0].text, "我用 Redis 写虎码整句");
        assert!(engine.set_enabled_packs(&["developer".to_string()]).iter().find(|p| p.id == "developer").unwrap().enabled);
        let mut dev_cfg = bench_session.config().clone();
        dev_cfg.enabled_packs = vec!["developer".to_string()];
        assert!(matches!(bench_session.set_config(&engine, dev_cfg.clone()).candidates[0].text.as_str(), "我用 Redis 写虎码整句" | "我用 redis 写虎码整句"));

        engine.set_enabled_packs(&[]);
        let mut clean_cfg = bench_session.config().clone();
        clean_cfg.enabled_packs.clear();
        assert_eq!(bench_session.set_config(&engine, clean_cfg).candidates[0].text, bare_mixed.candidates[0].text);

        engine.set_enabled_packs(&["developer".to_string()]);
        bench_session.set_config(&engine, dev_cfg);
        assert_eq!(reset_and_type(&mut bench_session, &engine, "tupgtyzhmnxhfsgjyjjuabziwigg").candidates[0].text, "我用虎码整句输入效率很高");

        let demo_path = data_dir.join("demo_sentences.json");
        if demo_path.is_file() {
            let scenarios: serde_json::Value = serde_json::from_str(&fs::read_to_string(&demo_path).unwrap()).unwrap();
            let mut failures = Vec::new();
            let fields = ["keystrokes", "keystrokes_2code", "keystrokes_mixed_234", "keystrokes_stem2"];
            for scen in scenarios.as_array().unwrap() {
                let id = scen["id"].as_str().unwrap_or("?");
                let mut check_obj = |obj: &serde_json::Value, prefix: &str| {
                    let expected = obj["expected_output"].as_str().unwrap();
                    for f in fields {
                        if let Some(ks) = obj.get(f).and_then(|v| v.as_str()) {
                            let s = reset_and_type(&mut bench_session, &engine, ks);
                            let got = s.candidates.first().map_or("", |c| c.text.as_str());
                            if got != expected { failures.push(format!("{prefix}{f} ({ks}): expected `{expected}`, got `{got}`")); }
                        }
                    }
                };
                check_obj(scen, &format!("{id}."));
                if let Some(vars) = scen.get("variants").and_then(|v| v.as_array()) {
                    for var in vars { check_obj(var, &format!("{id} [{}] ", var["label"].as_str().unwrap_or("?"))); }
                }
            }
            assert!(failures.is_empty(), "Demo scenario mismatches:\n{}", failures.join("\n"));
        }
    }

    #[test]
    fn test_p1_personal_entity_2code_survival_flip_and_backspace_rollback() {
        let mut yaml = String::from("...\n木\t2000000\taa\n微\t2000000\tbb\n音\t2000000\tcc\n");
        let mut lm_tsv = String::from("U\t木\t-4.2\nU\t微\t-4.2\nU\t音\t-4.2\nB\t木微\t-1.2\nB\t微音\t-1.2\n");
        for i in 0..8u32 {
            let (ca, cb, w) = (char::from_u32(0x5600 + i).unwrap(), char::from_u32(0x5700 + i).unwrap(), 900_000u64 - (i as u64) * 20_000);
            yaml.push_str(&format!("{ca}\t{w}\taa\n{cb}\t{w}\tbb\n"));
            lm_tsv.push_str(&format!("U\t{ca}\t-5.0\nU\t{cb}\t-5.0\n"));
        }
        yaml.push_str("林\t80000\taa\n徽\t15000\tbb\n因\t90000\tcc\n");
        lm_tsv.push_str("U\t林\t-6.5\nU\t徽\t-7.8\nU\t因\t-6.2\n");

        let engine = mk_engine(&yaml, "", &lm_tsv);
        let cfg = DecodeConfig { enable_user_learning: true, ..DecodeConfig::default() };
        let mut session = Session::new(cfg.clone());
        assert_eq!(type_str(&mut session, &engine, "aabbcc").candidates[0].text, "木微音");
        assert_eq!(engine.user_store_summary().commit_tick, 0);

        type_str(&mut session, &engine, " ⌫⌫⌫");
        assert_eq!(engine.user_store_summary().commit_tick, 1);
        let snap_retype = type_str(&mut session, &engine, "aabbcc");
        if let Some(idx) = snap_retype.candidates.iter().position(|c| c.text == "林徽因") {
            session.handle_key(&engine, KeyAction::SelectCandidate { index: idx + 1 });
        } else {
            assert!(!engine.store.record_personal_entity("aabbcc", "林徽因", Some(4.5)).is_empty());
        }
        assert!(engine.user_store_summary().personal_entity_count >= 1);
        let snap2 = type_str(&mut Session::new(cfg.clone()), &engine, "aabbcc");
        assert_eq!((snap2.candidates[0].text.as_str(), snap2.candidates[0].spans.len()), ("林徽因", 3));

        let engine_rb = mk_engine(
            "...\n木\t2000000\taa\n微\t2000000\tbb\n音\t2000000\tcc\n林\t400000\taa\n徽\t300000\tbb\n因\t400000\tcc\n", "",
            "U\t木\t-4.2\nU\t微\t-4.2\nU\t音\t-4.2\nB\t木微\t-1.5\nB\t微音\t-1.5\nU\t林\t-5.0\nU\t徽\t-5.2\nU\t因\t-5.0\nB\t林徽\t-2.2\nB\t徽因\t-2.2\n",
        );
        let mut s_rb = Session::new(cfg.clone());
        let snap_rb1 = type_str(&mut s_rb, &engine_rb, "aabbcc");
        assert_eq!(snap_rb1.candidates[0].text, "木微音");
        let idx_lin = snap_rb1.candidates.iter().position(|c| c.text == "林徽因").unwrap();
        assert!(idx_lin > 0);
        s_rb.handle_key(&engine_rb, KeyAction::SelectCandidate { index: idx_lin + 1 });
        assert_eq!((engine_rb.user_store_summary().personal_entity_count, engine_rb.user_store_summary().commit_tick), (1, 1));
        assert_eq!(type_str(&mut Session::new(cfg.clone()), &engine_rb, "aabbcc").candidates[0].text, "林徽因");

        let bs = s_rb.handle_key(&engine_rb, KeyAction::Backspace);
        assert!(bs.last_event_note.contains("reverted") && engine_rb.user_store_summary().personal_entity_count == 0);
        type_str(&mut s_rb, &engine_rb, "⌫⌫");
        assert_eq!(type_str(&mut Session::new(cfg), &engine_rb, "aabbcc").candidates[0].text, "木微音");
    }

    #[test]
    fn test_p1_margin_driven_one_shot_contextual_flip_on_high_gap_tie() {
        let engine = mk_engine(
            "...\n开\t1000000\taa\n锁\t1000000\tbb\n销\t300000\tbb\n", "",
            "U\t开\t-4.0\nU\t锁\t-4.5\nU\t销\t-6.0\nB\t开锁\t-1.0\nB\t开销\t-3.8\nW\t开锁\t1.60\n",
        );
        let cfg = DecodeConfig { enable_user_learning: true, ..DecodeConfig::default() };
        let mut session = Session::new(cfg.clone());
        let snap1 = type_str(&mut session, &engine, "aabb");
        assert_eq!(snap1.candidates[0].text, "开锁");
        let idx2 = snap1.candidates.iter().position(|c| c.text == "开销").unwrap();
        assert!(snap1.candidates[0].score - snap1.candidates[idx2].score >= 2.5);

        session.handle_key(&engine, KeyAction::SelectCandidate { index: idx2 + 1 });
        assert_eq!(engine.user_store_summary().commit_tick, 1);
        assert_eq!(type_str(&mut Session::new(cfg.clone()), &engine, "aabb").candidates[0].text, "开销");
        assert!(engine.forget_user_habit("开销").unwrap() >= 1);
        assert_eq!(type_str(&mut Session::new(cfg), &engine, "aabb").candidates[0].text, "开锁");
    }

    #[test]
    fn test_tiger_234_prefix_benchmark_fixture() {
        let yaml = concat!(
            "...\n我\t2302420\tt\ttu\n我\t256\ttupg\n用\t607554\tty\n其\t486240\tzh\n斯\t248281\tzht\n期\t179147\tzhv\n基\t166751\tzhg\n",
            "甚\t93107\tzha\n虎\t38896\tzhh\n虎\t256\tzh\n码\t19839\tmn\n码\t256\tmnm\n整\t127770\txhf\n整\t397\txhfs\n句\t73861\tgj\n",
            "输\t39339\tyjv\n输\t397\tyjvp\n入\t225933\tju\n交\t168754\tab\n效\t80388\tabh\n效\t397\tabhp\n率\t73107\tzi\n率\t256\tziwn\n",
            "很\t391231\twi\n很\t256\twig\n高\t386688\tgg\n写\t109315\twf\n竹\t18801\tru\n诉\t69483\tst\n",
        );
        let lm = concat!(
            "U\t我\t-4.7\nU\t用\t-5.9\nU\t其\t-5.2\nU\t斯\t-6.0\nU\t期\t-6.3\nU\t基\t-6.4\nU\t甚\t-6.9\nU\t虎\t-7.8\nU\t码\t-8.4\nU\t整\t-6.7\n",
            "U\t句\t-7.2\nU\t输\t-7.8\nU\t入\t-6.1\nU\t交\t-6.4\nU\t效\t-7.1\nU\t率\t-7.2\nU\t很\t-5.5\nU\t高\t-5.5\nU\t写\t-7.2\n",
            "B\t我用\t-1.8\nB\t虎码\t-0.7\nB\t整句\t-1.2\nB\t输入\t-0.9\nB\t效率\t-0.8\nB\t很高\t-1.0\n",
            "W\t虎码\t2.6\nW\t整句\t2.1\nW\t输入\t2.4\nW\t效率\t2.5\nW\t很高\t2.3\nX\tL\t用\t1.1\nX\tR\t写\t0.9\n",
        );
        let engine = mk_engine(yaml, SAMPLE_EN_TSV, lm);
        let mut session = Session::new(DecodeConfig::default());
        assert_eq!(type_str(&mut session, &engine, "tutyzhmnxhgjyjjuabziwigg").candidates[0].text, "我用虎码整句输入效率很高");
        assert_eq!(reset_and_type(&mut session, &engine, "tutyrustwfzhmnxhgj").candidates[0].text, "我用 rust 写虎码整句");
    }

    #[test]
    fn test_quick_symbol_and_slash_triggers() {
        let engine = sample_engine();
        let mut session = Session::new(DecodeConfig::default());
        let s_semi = session.handle_key(&engine, KeyAction::Char { ch: ';' });
        assert_eq!((s_semi.mode, s_semi.raw_display.as_str(), s_semi.preedit_segments[0].style.as_str(), s_semi.preedit_segments[0].badge.as_deref()), (InputMode::QuickSymbol, ";", "quick_sym", Some("符")));
        let s_back = session.handle_key(&engine, KeyAction::Backspace);
        assert_eq!((s_back.mode, s_back.active_key_count), (InputMode::Idle, 0));

        let s_semi_a = type_str(&mut session, &engine, ";a");
        if s_semi_a.mode == InputMode::Idle {
            assert!(!s_semi_a.committed_history.is_empty());
        } else {
            assert_eq!((s_semi_a.mode, s_semi_a.raw_display.as_str(), s_semi_a.preedit_segments[0].style.as_str()), (InputMode::QuickSymbol, ";a", "quick_sym"));
            let s_commit = session.handle_key(&engine, KeyAction::Space);
            assert!(s_commit.mode == InputMode::Idle && !s_commit.committed_history.is_empty());
        }

        let s_semi_space = reset_and_type(&mut session, &engine, "; ");
        assert_eq!((s_semi_space.mode, s_semi_space.committed_history.as_str()), (InputMode::Idle, "；"));
        let s_semi_dbl = reset_and_type(&mut session, &engine, ";;");
        assert_eq!((s_semi_dbl.mode, s_semi_dbl.committed_history.as_str()), (InputMode::Idle, "："));
        let s_semi_enter = reset_and_type(&mut session, &engine, ";\n");
        assert_eq!((s_semi_enter.mode, s_semi_enter.committed_history.as_str()), (InputMode::Idle, ";"));
        let s_semi_cap = reset_and_type(&mut session, &engine, ";A");
        assert_eq!((s_semi_cap.mode, s_semi_cap.committed_history.as_str()), (InputMode::CapSpan, "；"));

        let s_slash = reset_and_type(&mut session, &engine, "/rq");
        assert_eq!((s_slash.mode, s_slash.raw_display.as_str(), s_slash.preedit_segments[0].style.as_str(), s_slash.preedit_segments[0].badge.as_deref()), (InputMode::QuickSymbol, "/rq", "quick_sym", Some("符")));
        assert!(!s_slash.candidates.is_empty());
        assert_eq!(type_str(&mut session, &engine, "⌫").raw_display, "/r");
        let s_slash_commit = type_str(&mut session, &engine, "q ");
        assert!(s_slash_commit.mode == InputMode::Idle && !s_slash_commit.committed_history.is_empty());
        let s_mid = reset_and_type(&mut session, &engine, "jr;");
        assert_eq!((s_mid.mode, s_mid.committed_history.as_str()), (InputMode::Idle, "人；"));
    }

    #[test]
    fn test_backtick_reverse_lookup_standalone_and_mid_sentence() {
        let engine = sample_engine();
        let mut session = Session::new(DecodeConfig::default());
        let s_open = type_str(&mut session, &engine, "`");
        assert_eq!((s_open.mode, s_open.preedit_segments[0].display.as_str(), s_open.preedit_segments[0].style.as_str(), s_open.preedit_segments[0].badge.as_deref()), (InputMode::ReverseLookup, "`", "py_lookup", Some("拼·输入拼音反查拆法")));
        let s_dbl = type_str(&mut session, &engine, "`");
        assert_eq!((s_dbl.mode, s_dbl.committed_history.as_str()), (InputMode::Idle, "`"));

        let s_py = reset_and_type(&mut session, &engine, "`taotie");
        assert_eq!((s_py.mode, s_py.candidates[0].spans[0].kind, s_py.preedit_segments[0].display.as_str(), s_py.preedit_segments[0].style.as_str(), s_py.preedit_segments[0].badge.as_deref()), (InputMode::ReverseLookup, SpanKind::PinyinLookup, "`taotie", "py_lookup", Some("拼")));
        let s_dig = type_str(&mut session, &engine, "1");
        assert!(s_dig.mode == InputMode::Idle && !s_dig.committed_history.is_empty());

        let s_py_semi = reset_and_type(&mut session, &engine, "`taotie;");
        assert!(s_py_semi.mode == InputMode::Idle && s_py_semi.committed_history.ends_with('；'));
        let s_empty_py_semi = reset_and_type(&mut session, &engine, "`;");
        assert_eq!((s_empty_py_semi.mode, s_empty_py_semi.committed_history.as_str()), (InputMode::Idle, "；"));

        let s_mid = reset_and_type(&mut session, &engine, "ty`");
        assert_eq!((s_mid.mode, s_mid.committed_history.as_str()), (InputMode::Idle, "用`"));

        let s_sep = reset_and_type(&mut session, &engine, "`tao'tie");
        assert_eq!((s_sep.mode, s_sep.raw_display.as_str(), s_sep.preedit_segments[0].display.as_str(), s_sep.candidates[0].spans[0].kind), (InputMode::ReverseLookup, "`tao'tie", "`tao'tie", SpanKind::PinyinLookup));

        let s_miss = reset_and_type(&mut session, &engine, "`zzzz");
        assert_eq!((s_miss.mode, s_miss.preedit_segments[0].display.as_str(), s_miss.preedit_segments[0].raw.as_str()), (InputMode::ReverseLookup, "`zzzz", "zzzz"));

        let mut trad_cfg = DecodeConfig::default();
        trad_cfg.traditional_output = true;
        let mut trad_session = Session::new(trad_cfg);
        let s_trad = type_str(&mut trad_session, &engine, "`taotie");
        assert_eq!((s_trad.mode, s_trad.preedit_segments[0].display.as_str(), s_trad.preedit_segments[0].raw.as_str()), (InputMode::ReverseLookup, "`taotie", "taotie"));
    }

    #[test]
    fn test_standalone_pinyin_reverse_lookup_lists_all_exact_candidates_across_pages() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        if !data_dir.join("pinyin_lookup.tsv").is_file() { return; }
        let tmp_user = TempDir::new("real_pinyin_lookup");
        let engine = Engine::load_from_dir_with_user_dir(&data_dir, Some(&tmp_user.0)).expect("load real data dir");
        let mut session = Session::new(DecodeConfig::default());

        let s_p0 = type_str(&mut session, &engine, "`tao");
        assert_eq!((s_p0.mode, s_p0.page_index, s_p0.candidates.len(), s_p0.preedit_segments[0].display.as_str()), (InputMode::ReverseLookup, 0, 8, "`tao"));
        assert!(s_p0.total_pages > 10, "expected >10 pages for `tao`, got {}", s_p0.total_pages);

        let s_p1 = session.handle_key(&engine, KeyAction::PageNext);
        assert_eq!((s_p1.page_index, s_p1.candidates.len(), s_p1.candidates[0].spans[0].kind), (1, 8, SpanKind::PinyinLookup));
        assert!(s_p1.candidates[0].comment.as_deref().is_some_and(|c| c.starts_with("🔍 ")));

        let s_p2 = session.handle_key(&engine, KeyAction::PageNext);
        assert_eq!((s_p2.page_index, s_p2.candidates.len()), (2, 8));
        assert_ne!(s_p2.candidates[0].text, s_p1.candidates[0].text);

        let mut trad_cfg = DecodeConfig::default();
        trad_cfg.traditional_output = true;
        let mut trad_session = Session::new(trad_cfg);
        let s_trad = type_str(&mut trad_session, &engine, "`long");
        assert_eq!(s_trad.preedit_segments[0].display, "`long");
        assert!(s_trad.candidates.iter().any(|c| c.text == "龍"));
    }

    #[test]
    fn test_smart_punctuation_pairing_and_numeric_exemption() {
        let engine = sample_engine();
        let mut session = Session::new(DecodeConfig::default());
        assert_eq!(type_str(&mut session, &engine, "3.14").committed_history, "3.14");
        assert_eq!(reset_and_type(&mut session, &engine, "12:30").committed_history, "12:30");

        let smart_quote_probe = tiger_store::SmartPunctuator::new().map_punct('"', "", true);
        let s_dq = reset_and_type(&mut session, &engine, "wfjg\"wfjg\".");
        if smart_quote_probe.as_deref() == Some("“") {
            assert_eq!(s_dq.committed_history, "写个“写个”。");
            assert_eq!(type_str(&mut session, &engine, "⌫⌫\"").committed_history, "写个“写个”");
            assert_eq!(reset_and_type(&mut session, &engine, "''wfjg''").committed_history, "‘写个’");
        } else {
            assert_eq!(s_dq.committed_history, "写个\"写个\".");
        }
        session.set_config(&engine, DecodeConfig { smart_punctuation: false, ..DecodeConfig::default() });
        assert_eq!(reset_and_type(&mut session, &engine, "''wfjg,wfjg.").committed_history, "写个,写个.");
    }

    #[test]
    fn test_backspace_committed_history_and_user_learning_flow() {
        let engine = sample_engine();
        let mut session = Session::new(DecodeConfig::default());
        let s_jr = type_str(&mut session, &engine, "jr ");
        assert_eq!((s_jr.committed_history.as_str(), s_jr.mode), ("人", InputMode::Idle));
        let s_bs1 = session.handle_key(&engine, KeyAction::Backspace);
        assert_eq!((s_bs1.committed_history.as_str(), s_bs1.last_event_note.as_str()), ("", "Backspace: deleted committed char '人'"));
        assert_eq!(engine.store.query_span_delta(None, "jr", "人"), 0.0);
        assert_eq!(session.handle_key(&engine, KeyAction::Backspace).last_event_note, "Backspace: buffer already idle");

        if engine.upsert_custom_phrase(UpsertPhraseRequest {
            id: None, code: "mygh".into(), content: "https://github.com/tiger".into(), comment: "项目主页".into(), sort_order: 1, enabled: true, input_scheme: None,
        }).is_ok() {
            let s_cp = reset_and_type(&mut session, &engine, "mygh");
            assert_eq!((s_cp.candidates[0].text.as_str(), s_cp.candidates[0].spans[0].kind, s_cp.candidates[0].comment.as_deref()), ("https://github.com/tiger", SpanKind::CustomPhrase, Some("项目主页")));
            for _ in 0..3 {
                let s_wfjr = reset_and_type(&mut session, &engine, "wfjr");
                let idx = s_wfjr.candidates.iter().position(|c| c.text == "写仅").unwrap() + 1;
                session.handle_key(&engine, KeyAction::SelectCandidate { index: idx });
            }
            let s_ctx = reset_and_type(&mut session, &engine, "wfjr");
            assert!(s_ctx.candidates.iter().find(|c| c.text == "写仅").unwrap().spans[1].user_delta > 0.0);
            assert_eq!(reset_and_type(&mut session, &engine, "jr").candidates[0].text, "人");
            assert_eq!(engine.store.query_span_delta(None, "jr", "仅"), 0.0);
        }
    }

    #[test]
    fn test_habit_learning_p0_prefix_reuse_undo_retype_and_offset_attribution() {
        let engine = mk_engine(
            "...\n人\t2289348\tjr\n仅\t92355\tjr\n写\t109315\twf\n泻\t25000\twf\n个\t1485568\tjg\n服\t127960\tvz\n务\t178334\ths\n调\t121390\tsmg\n用\t607554\tty\n代\t249263\tjp\n码\t19839\tmn\n竹\t18801\tru\n诉\t69483\tst\n",
            "rust\tRust\t-7.0\t1\ncode\tcode\t-6.6\t1\n",
            "U\t人\t-4.7\nU\t仅\t-6.0\nU\t写\t-6.5\nU\t泻\t-8.5\nU\t个\t-5.1\nU\t服\t-7.1\nU\t务\t-6.9\nU\t调\t-7.2\nU\t用\t-5.9\nU\t代\t-6.8\nU\t码\t-7.8\nU\t竹\t-7.5\nU\t诉\t-7.5\nB\t写个\t-2.0\nB\t服务\t-1.0\nB\t调用\t-1.1\nB\t代码\t-0.9\nW\t服务\t2.0\nW\t调用\t2.0\nW\t代码\t2.0\n",
        );
        let mut session = Session::new(DecodeConfig { enable_user_learning: true, ..DecodeConfig::default() });
        let (mut prev_keys, mut reuse_hits, mut reuse_eligible) = (0, 0, 0);
        for ch in "wfjgvzhssmgty".chars() {
            let snap = session.handle_key(&engine, KeyAction::Char { ch });
            if prev_keys >= 2 {
                reuse_eligible += 1;
                reuse_hits += usize::from(session.last_prefix_reused_keys() > 0);
                assert_eq!(session.last_prefix_reused_keys(), prev_keys);
            }
            prev_keys = snap.active_key_count;
        }
        assert!(reuse_hits == 11 && reuse_eligible == 11);

        let mut bs_sess = Session::new(session.config().clone());
        type_str(&mut bs_sess, &engine, "wfjgvzhs");
        for _ in 0..2 {
            let bs = bs_sess.handle_key(&engine, KeyAction::Backspace);
            assert_eq!(bs_sess.last_prefix_reused_keys(), bs.active_key_count);
        }

        reset_and_type(&mut session, &engine, "wfjr");
        assert_eq!(session.handle_key(&engine, KeyAction::SelectCandidate { index: 2 }).committed.as_deref(), Some("写仅"));
        assert!(engine.store.query_span_delta(Some('写'), "jr", "仅") > 0.0 && engine.store.query_bigram_bonus('写', '仅') > 0.0);

        let after_undo = session.handle_key(&engine, KeyAction::Backspace);
        assert_eq!(after_undo.committed_history, "写");
        assert!(engine.store.query_span_delta(Some('写'), "jr", "仅") == 0.0 && engine.store.query_span_delta(Some('写'), "jr", "人") == 0.0 && engine.store.query_bigram_bonus('写', '仅') == 0.0);

        session.sync_context("写");
        type_str(&mut session, &engine, "jr ");
        assert_eq!(engine.user_store_summary().habit_count, 0);

        assert_eq!(reset_and_type(&mut session, &engine, "wfrust ").committed_history, "写 Rust");
        type_str(&mut session, &engine, "⌫⌫'st' ");
        assert_eq!(engine.user_store_summary().habit_count, 0);

        reset_and_type(&mut session, &engine, "wfrust ⌫⌫⌫⌫⌫");
        assert_eq!(session.snapshot(&engine).committed_history, "写");
        assert_eq!(type_str(&mut session, &engine, "'rust' ").committed_history, "写 rust");
        assert!(engine.store.paired_correction_delta("rust", "Rust") < 0.0 && engine.store.paired_correction_delta("rust", "rust") > 0.0);
        engine.clear_user_habits(false, false).unwrap();

        session.set_config(&engine, DecodeConfig { page_size: 16, ..session.config().clone() });
        let wide_snap = reset_and_type(&mut session, &engine, "wfjgvzhs");
        let p_idx = wide_snap.candidates.iter().position(|c| c.consumed_keys == 2 && c.text == "写").unwrap() + 1;
        assert_eq!(session.handle_key(&engine, KeyAction::SelectCandidate { index: p_idx }).committed.as_deref(), Some("写"));
        assert_eq!(engine.user_store_summary().habit_count, 0);

        let dup_snap = reset_and_type(&mut session, &engine, "wfjgwf");
        assert_eq!(dup_snap.candidates[0].text, "写个写");
        let alt_dup = dup_snap.candidates.iter().position(|c| c.text == "写个泻").unwrap() + 1;
        session.handle_key(&engine, KeyAction::SelectCandidate { index: alt_dup });
        assert!(engine.store.query_span_delta(None, "wf", "写") == 0.0 && engine.store.query_span_delta(Some('个'), "wf", "泻") > 0.0 && engine.store.query_span_delta(Some('个'), "wf", "写") < 0.0);
        engine.clear_user_habits(false, false).unwrap();

        let mix_snap = reset_and_type(&mut session, &engine, "wfjgrustjpmn");
        assert_eq!(mix_snap.candidates[0].text, "写个 Rust 代码");
        let zh_alt = mix_snap.candidates.iter().position(|c| c.text == "写个竹诉代码").unwrap() + 1;
        session.handle_key(&engine, KeyAction::SelectCandidate { index: zh_alt });
        assert!(engine.store.paired_correction_delta("rust", "Rust") < 0.0 && engine.store.paired_correction_delta("wfjgrustjpmn", "写个 Rust 代码") == 0.0);
    }

    #[test]
    fn test_zero_collateral_regression_first_do_no_harm() {
        let engine = mk_engine(
            "...\n今\t1800000\twx\n今\t256\twxnb\n旺\t120000\twx\n天\t1900000\tgd\n你\t1150732\tjx\n你\t256\tjxyx\n您\t70259\tjxy\n您\t397\tjxyh\n好\t1400000\tbz\n人\t2289348\tjr\n仅\t92355\tjr\n写\t109315\twf\n个\t1485568\tjg\n服\t127960\tvz\n务\t178334\ths\n代\t249263\tjp\n码\t19839\tmn\n",
            "rust\tRust\t-7.2\t1\n",
            "U\t今\t-4.8\nU\t旺\t-7.2\nU\t天\t-4.7\nU\t你\t-4.5\nU\t您\t-5.2\nU\t好\t-4.9\nU\t人\t-4.6\nU\t仅\t-6.1\nU\t写\t-6.5\nU\t个\t-5.1\nU\t服\t-7.1\nU\t务\t-6.9\nU\t代\t-6.8\nU\t码\t-7.8\nB\t今天\t-1.0\nB\t你好\t-1.1\nB\t写个\t-2.0\nB\t服务\t-1.0\nB\t代码\t-0.9\nW\t今天\t2.1\nW\t你好\t2.0\nW\t服务\t2.0\nW\t代码\t2.0\n",
        );
        let cfg = DecodeConfig { enable_user_learning: true, ..DecodeConfig::default() };
        let nolearn_cfg = DecodeConfig { enable_user_learning: false, ..cfg.clone() };
        let probe = |c: &DecodeConfig, keys: &str| {
            let snap = type_str(&mut Session::new(c.clone()), &engine, keys);
            (snap.candidates[0].text.clone(), snap.candidates[0].score)
        };
        let probes = ["wx", "jx", "jr", "wxgdwfjgvzhs", "jxbzwfjpmn"];
        let baselines: Vec<(String, f64)> = probes.iter().map(|k| probe(&nolearn_cfg, k)).collect();
        assert_eq!(baselines.iter().map(|b| b.0.as_str()).collect::<Vec<_>>(), vec!["今", "你", "人", "今天写个服务", "你好写代码"]);

        let mut session = Session::new(cfg.clone());
        for seq in ["wx ", "jx ", "jr ", "wxgd ", "wfjgvzhs.", "jxbzwfjpmn."] {
            for _ in 0..4 { type_str(&mut session, &engine, seq); }
        }
        assert_eq!((engine.user_store_summary().habit_count, engine.user_store_summary().bigram_count), (0, 0));

        for _ in 0..5 {
            let s_wx = reset_and_type(&mut session, &engine, "wx");
            let idx_wx = s_wx.candidates.iter().position(|c| c.text == "旺").unwrap() + 1;
            assert_eq!(session.handle_key(&engine, KeyAction::SelectCandidate { index: idx_wx }).committed_history, "旺");
            let s_jx = reset_and_type(&mut session, &engine, "jx");
            let idx_jx = s_jx.candidates.iter().position(|c| c.text == "您").unwrap() + 1;
            assert_eq!(session.handle_key(&engine, KeyAction::SelectCandidate { index: idx_jx }).committed_history, "您");
            let s_pwx = reset_and_type(&mut session, &engine, "wxgd.wx");
            let idx_pwx = s_pwx.candidates.iter().position(|c| c.text == "旺").unwrap() + 1;
            session.handle_key(&engine, KeyAction::SelectCandidate { index: idx_pwx });
            let s_pjx = reset_and_type(&mut session, &engine, "wxgd.jx");
            let idx_pjx = s_pjx.candidates.iter().position(|c| c.text == "您").unwrap() + 1;
            session.handle_key(&engine, KeyAction::SelectCandidate { index: idx_pjx });
        }
        assert_eq!(engine.user_store_summary().habit_count, 0);

        for _ in 0..5 { reset_and_type(&mut session, &engine, "wx ⌫jx ⌫wfrust ⌫⌫"); }
        assert_eq!(engine.user_store_summary().habit_count, 0);

        for seq in ["wfjr", "jgjr"] {
            for _ in 0..4 {
                let s = reset_and_type(&mut session, &engine, seq);
                let idx2 = s.candidates.iter().position(|c| c.text.ends_with('仅')).unwrap() + 1;
                session.handle_key(&engine, KeyAction::SelectCandidate { index: idx2 });
            }
        }
        for (code, surf) in [("wx", "今"), ("wx", "旺"), ("jx", "你"), ("jx", "您"), ("jr", "人"), ("jr", "仅")] {
            assert!(engine.store.query_span_delta(None, code, surf) == 0.0 && engine.store.paired_correction_delta(code, surf) == 0.0);
        }
        for (k, base) in probes.iter().zip(baselines.iter()) {
            let cur = probe(&cfg, k);
            assert!(cur.0 == base.0 && (cur.1 - base.1).abs() < 1e-12);
        }
        assert_eq!(probe(&cfg, "wfjr").0, "写仅");
    }

    #[test]
    fn test_waterfall_dict_gate_and_slot_cap_attribution() {
        let (mut yaml, mut chars) = (String::from("...\n"), Vec::with_capacity(40));
        for i in 0..40u32 {
            let ch = char::from_u32(0x4E00 + i).unwrap();
            chars.push(ch);
            yaml.push_str(&format!("{ch}\t{}\tab\n", 1_000_000u64 - (i as u64) * 10_000));
        }
        yaml.push_str("甲\t500000\tca\n乙\t500000\tcat\n");
        let engine = mk_engine(&yaml, "cat\tcat\t-5.0\t0\n", "U\t甲\t-4.5\nU\t乙\t-4.5\n");
        let cfg = DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() };
        let diag_oov = engine.diagnose_waterfall("ab", &["龙".to_string()], &cfg, None);
        assert_eq!((diag_oov.stage, diag_oov.stage1_rank), (WaterfallStage::DictOrGateMiss, None));
        assert_eq!(engine.diagnose_waterfall("cat", &["cat".to_string()], &cfg, None).stage, WaterfallStage::DictOrGateMiss);
        let diag_slot = engine.diagnose_waterfall("ab", &[chars[37].to_string()], &cfg, None);
        assert_eq!((diag_slot.stage, diag_slot.stage1_rank), (WaterfallStage::SlotCapMiss, None));
    }

    #[test]
    fn test_waterfall_beam_prune_attribution() {
        let (mut yaml, mut lm_tsv, mut c_chars) = (String::from("...\n"), String::new(), Vec::new());
        for i in 0..16u32 {
            let ch = char::from_u32(0x5000 + i).unwrap();
            c_chars.push(ch);
            yaml.push_str(&format!("{ch}\t{}\taa\n", 2_000_000u64 - (i as u64) * 50_000));
            lm_tsv.push_str(&format!("U\t{ch}\t{:.2}\n", if i == 15 { -18.0 } else { -4.0 - (i as f64) * 0.1 }));
        }
        yaml.push_str("丁\t1000000\tbb\n");
        lm_tsv.push_str("U\t丁\t-4.5\n");
        let engine = mk_engine(&yaml, "", &lm_tsv);
        let cfg = DecodeConfig { enable_user_learning: false, beam_width: 1, ..DecodeConfig::default() };
        let diag = engine.diagnose_waterfall("aabb", &[format!("{}丁", c_chars[15])], &cfg, None);
        assert_eq!((diag.stage, diag.stage1_rank), (WaterfallStage::BeamPruneMiss, None));
    }

    #[test]
    fn test_waterfall_neural_gate_block_flip_regression_and_guard_block() {
        use crate::neural::test_helpers::{build_deterministic_tgrnn03_for_chars, fusion_params};
        use crate::neural::TinyTransformerLm;

        let mut engine = sample_engine();
        let cfg = DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() };
        let base_snap = type_str(&mut Session::new(cfg.clone()), &engine, "jr");
        assert_eq!((base_snap.candidates[0].text.as_str(), base_snap.candidates[1].text.as_str()), ("人", "仅"));
        let gap = base_snap.candidates[0].score - base_snap.candidates[1].score;
        assert!(gap > 0.1);

        let bytes = build_deterministic_tgrnn03_for_chars(
            [fusion_params(1.0, 0.0, (gap * 0.5) as f32); 4],
            &['人', '仅'],
            &[('人', -8.0), ('仅', 8.0)],
        );
        engine.set_neural(TinyTransformerLm::from_bytes(bytes).unwrap());

        let mut sess_gated = Session::new(cfg.clone());
        assert_eq!(type_str(&mut sess_gated, &engine, "jr").candidates[0].text, "人");
        let (esc, s1_top1, s1_gap) = sess_gated.last_step_telemetry();
        assert!(!esc && s1_top1 == Some("人") && s1_gap.is_some());
        let diag_gate = engine.diagnose_waterfall("jr", &["仅".to_string()], &cfg, Some(&sess_gated));
        assert_eq!((diag_gate.stage, diag_gate.stage1_rank), (WaterfallStage::NeuralGateBlock, Some(2)));

        engine.override_neural_params(Some(1.0), Some(0.0), Some((gap + 5.0) as f32));
        let mut sess_flip = Session::new(cfg.clone());
        assert_eq!(type_str(&mut sess_flip, &engine, "jr").candidates[0].text, "仅");
        assert!(sess_flip.last_step_telemetry().0 && sess_flip.last_step_telemetry().1 == Some("人"));
        let diag_flip = engine.diagnose_waterfall("jr", &["人".to_string()], &cfg, Some(&sess_flip));
        assert_eq!((diag_flip.stage, diag_flip.stage1_rank), (WaterfallStage::NeuralFlipRegression, Some(1)));

        let mut g_engine = mk_engine(
            "...\n谢\t500000\tsz\n你\t1150732\tjx\n您\t70259\tjxy\n",
            "",
            "U\t谢\t-5.0\nU\t你\t-4.5\nU\t您\t-4.6\nB\t谢谢\t-0.8\nB\t谢你\t-2.4\nB\t谢您\t-1.2\nW\t谢谢\t1.8\n",
        );
        let g_bytes = build_deterministic_tgrnn03_for_chars(
            [fusion_params(1.0, 0.0, 50.0); 4],
            &['谢', '你', '您'],
            &[('你', -8.0), ('您', 20.0)],
        );
        g_engine.set_neural(TinyTransformerLm::from_bytes(g_bytes).unwrap());
        let mut sess_guard = Session::new(cfg.clone());
        assert_eq!(type_str(&mut sess_guard, &g_engine, "szszjx").candidates[0].text, "谢谢你");
        assert_eq!(
            g_engine.diagnose_waterfall("szszjx", &["谢谢您".to_string()], &cfg, Some(&sess_guard)).stage,
            WaterfallStage::NeuralGuardBlock
        );
    }

    #[test]
    fn test_waterfall_homocode_symmetry_tie() {
        let engine = mk_engine("...\n他\t2260948\tje\n她\t900000\tje\n", "", "U\t他\t-4.2\nU\t她\t-5.5\n");
        let cfg = DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() };
        let mut sess = Session::new(cfg.clone());
        let snap = type_str(&mut sess, &engine, "je");
        assert!(snap.candidates[0].text == "他" && snap.candidates[0].score - snap.candidates[1].score > 0.5);
        let diag = engine.diagnose_waterfall("je", &["她".to_string()], &cfg, Some(&sess));
        assert_eq!((diag.stage, diag.stage1_rank), (WaterfallStage::HomocodeSymmetryTie, Some(2)));
        assert!(diag.score_deficit.is_some_and(|d| d > 0.5));
    }

    #[test]
    fn test_model_search_dirs_and_user_dir_habits_isolation() {
        let (data_dir, user_dir) = (Path::new("/opt/tiger-mixed-ime/data"), Path::new("/home/alice/.local/share/tiger-mixed-ime"));
        assert_eq!(build_model_search_dirs(data_dir, Some(user_dir)), vec![user_dir.join("models"), user_dir.to_path_buf(), data_dir.to_path_buf()]);
        assert_eq!(build_model_search_dirs(data_dir, None), vec![data_dir.to_path_buf()]);

        let tmp = TempDir::new("user_dir");
        tmp.write("data/tigress.dict.yaml", "...\n我\t2302420\tt\ttu\n");
        tmp.write("data/en_lexicon.tsv", "rust\tRust\t-7.6\t1\n");
        tmp.write("data/zh_lm.tsv", "U\t我\t-4.7\n");
        let _engine = Engine::load_from_dir_with_user_dir(&tmp.0.join("data"), Some(&tmp.0.join("user"))).unwrap();
        assert!(tmp.0.join("user/user_habits.db").is_file() && !tmp.0.join("data/user_habits.db").exists());
    }

    #[test]
    fn test_p0_6_per_session_enabled_packs_isolation() {
        let tmp = TempDir::new("pack_iso");
        tmp.write("tigress.dict.yaml", "...\n写\t109315\twf\n竹\t50000\tto\n诉\t50000\tki\n的\t50000\to\n");
        tmp.write("en_lexicon.tsv", "");
        tmp.write("zh_lm.tsv", "U\t写\t-6.0\nU\t竹\t-7.0\nU\t诉\t-7.0\nB\t写竹\t-2.5\nB\t竹诉\t-2.5\n");
        tmp.write("packs/devpack/manifest.json", r#"{"id":"devpack","name":"Dev","en_lexicon":"en.tsv"}"#);
        tmp.write("packs/devpack/en.tsv", "tokio\tTokio\t-4.5\t1\n");

        let engine = Engine::load_from_dir(&tmp.0).unwrap();
        let mut sess_a = Session::new(DecodeConfig { enable_user_learning: false, enabled_packs: vec!["devpack".to_string()], ..DecodeConfig::default() });
        let mut sess_b = Session::new(DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() });
        assert_eq!(type_str(&mut sess_a, &engine, "wftokio").candidates[0].text, "写 Tokio");
        assert_ne!(type_str(&mut sess_b, &engine, "wftokio").candidates[0].text, "写 Tokio");
    }

    #[test]
    fn test_p0_7_and_p1_5_paired_correction_rollback_per_span_undo_and_traditional_habits() {
        let yaml = "...\n写\t500000\twf\n泻\t50000\twf\n人\t2289348\tjr\n仅\t92355\tjr\n个\t1485568\tjg\n代\t249263\tjp\n码\t200000\tmn\n竹\t50000\tru\n诉\t50000\tst\n";
        let en_tsv = "rust\tRust\t-4.5\t1\n";
        let lm_tsv = "U\t写\t-5.0\nU\t泻\t-6.5\nU\t人\t-4.7\nU\t仅\t-6.0\nU\t个\t-5.1\nU\t代\t-5.5\nU\t码\t-5.5\nU\t竹\t-7.0\nU\t诉\t-7.0\nB\t写人\t-2.0\nB\t人写\t-1.8\nB\t写仅\t-2.4\nB\t写个\t-1.5\nB\t代码\t-1.0\nB\t仅写\t-2.0\nB\t仅泻\t-2.4\nW\t代码\t1.8\n";

        let engine = mk_engine(yaml, en_tsv, lm_tsv);
        let mut session = Session::new(DecodeConfig { enable_user_learning: true, habit_half_life_ticks: 20, ..DecodeConfig::default() });
        let snap = type_str(&mut session, &engine, "wfjgrustjpmn");
        assert_eq!(snap.candidates[0].text, "写个 Rust 代码");
        let alt_idx = snap.candidates.iter().position(|c| c.text == "写个竹诉代码").unwrap() + 1;
        session.handle_key(&engine, KeyAction::SelectCandidate { index: alt_idx });
        assert!(engine.store.paired_correction_delta_with_half_life_ticks("rust", "竹诉", 20) > 0.0 && engine.store.paired_correction_delta_with_half_life_ticks("rust", "Rust", 20) < 0.0);

        type_str(&mut session, &engine, "⌫⌫⌫");
        assert!(engine.store.paired_correction_delta_with_half_life_ticks("rust", "竹诉", 20) == 0.0 && engine.store.paired_correction_delta_with_half_life_ticks("rust", "Rust", 20) == 0.0);

        engine.clear_user_habits(false, false).unwrap();
        let s_triple = reset_and_type(&mut session, &engine, "wfjrwf");
        let triple_idx = s_triple.candidates.iter().position(|c| c.text == "写仅泻").unwrap() + 1;
        assert_eq!(session.handle_key(&engine, KeyAction::SelectCandidate { index: triple_idx }).committed_history, "写仅泻");
        // P0-1 (B2 fix): multi-char diverging slice `jrwf -> 仅泻` records `personal_entities` +
        // left-boundary `写+jr->仅`, while NOT triple-stacking internal `仅+wf->泻`.
        assert!(engine.store.query_span_delta_with_half_life_ticks(Some('写'), "jr", "仅", 20) > 0.0);
        assert_eq!(engine.store.query_span_delta_with_half_life_ticks(Some('仅'), "wf", "泻", 20), 0.0);
        assert!(!engine.store.lookup_personal_entities_with_half_life_ticks("jrwf", 20).is_empty());

        session.handle_key(&engine, KeyAction::Backspace);
        assert_eq!(session.snapshot(&engine).committed_history, "写仅");
        assert!(engine.store.lookup_personal_entities_with_half_life_ticks("jrwf", 20).is_empty());
        assert!(engine.store.query_span_delta_with_half_life_ticks(Some('写'), "jr", "仅", 20) > 0.0);

        engine.clear_user_habits(false, false).unwrap();
        let c_mix = reset_and_type(&mut session, &engine, "wfjgrustjpmn ");
        assert_eq!(c_mix.committed_history, "写个 Rust 代码");
        for _ in 0..c_mix.committed_history.chars().count() { session.handle_key(&engine, KeyAction::Backspace); }
        assert!(session.snapshot(&engine).committed_history.is_empty());
        assert_eq!(type_str(&mut session, &engine, "wfjg'rust'jpmn ").committed_history, "写个 rust 代码");
        assert!(engine.store.paired_correction_delta_with_half_life_ticks("rust", "rust", 20) > 0.0 && engine.store.paired_correction_delta_with_half_life_ticks("wfjgrustjpmn", "写个 Rust 代码", 20) == 0.0);

        let engine_trad = mk_engine(yaml, en_tsv, lm_tsv);
        let mut s_trad = Session::new(DecodeConfig { enable_user_learning: true, enable_post_filters: true, traditional_output: true, ..DecodeConfig::default() });
        let snap_t1 = type_str(&mut s_trad, &engine_trad, "wfjr");
        assert_eq!(snap_t1.candidates[0].text, "寫人");
        assert_eq!(snap_t1.preedit_segments.iter().map(|s| s.display.as_str()).collect::<Vec<_>>(), vec!["wf", "jr"]);
        let trad_alt = snap_t1.candidates.iter().position(|c| c.text == "寫僅").unwrap() + 1;
        assert_eq!(s_trad.handle_key(&engine_trad, KeyAction::SelectCandidate { index: trad_alt }).committed.as_deref(), Some("寫僅"));
        assert!(engine_trad.store.query_span_delta(Some('写'), "jr", "仅") > 0.0);
        assert_eq!(reset_and_type(&mut s_trad, &engine_trad, "wfjr").candidates[0].text, "寫僅");
    }

    #[test]
    fn test_r2_engine_register_pack_from_tsv_end_to_end() {
        let engine = sample_engine();
        assert!(engine.register_pack_from_tsv(r#"{"id":"bad/id"}"#, None, None).is_err());
        let info = engine.register_pack_from_tsv(r#"{"id":"wasm_tech","name":"WASM Tech","version":"1.0"}"#, Some("tokio\tTokio\t-5.05\t1\n"), Some("写个\t1.80\n")).unwrap();
        assert_eq!((info.id.as_str(), info.en_word_count, info.zh_phrase_count, info.enabled), ("wasm_tech", 1, 1, false));

        let mut sess = Session::new(DecodeConfig { enabled_packs: vec!["wasm_tech".to_string()], ..DecodeConfig::default() });
        assert_eq!(type_str(&mut sess, &engine, "tytokiowf").candidates[0].text, "用 Tokio 写");

        engine.set_enabled_packs(&["wasm_tech".to_string()]);
        let info2 = engine.register_pack_from_tsv(r#"{"id":"wasm_tech","name":"WASM Tech v2","version":"2.0"}"#, Some("serde\tSerde\t-5.05\t1\n"), None).unwrap();
        assert!(info2.enabled && info2.en_word_count == 1 && info2.zh_phrase_count == 0);
        assert_eq!(reset_and_type(&mut sess, &engine, "tyserdewf").candidates[0].text, "用 Serde 写");
    }

    #[test]
    fn test_r3_p1_4_load_text_only_for_compile_and_stale_tigerdict_bypass() {
        let tmp = TempDir::new("stale_dict");
        let dict_path = tmp.write("tigress.dict.yaml", "...\n写\t500000\twf\n");
        tmp.write("en_lexicon.tsv", "rust\tRust\t-5.10\t1\n");
        tmp.write("zh_lm.tsv", "U\t写\t-4.0\n");
        let compiled_path = tmp.0.join("core.tigerdict");

        let for_compile = Engine::load_text_only_for_compile(&tmp.0).unwrap();
        assert!(for_compile.stats().tiger_char_count == 1 && !for_compile.has_fivegram() && !for_compile.has_neural() && !tmp.0.join("user_habits.db").exists());
        for_compile.compile_to_file(&compiled_path).unwrap();
        let compiled_mtime = fs::metadata(&compiled_path).and_then(|m| m.modified()).unwrap();

        fs::write(&dict_path, "...\n写\t500000\twf\n个\t500000\tjg\n").unwrap();
        let newer_mtime = compiled_mtime + Duration::from_secs(10);
        fs::OpenOptions::new().write(true).open(&dict_path).unwrap().set_modified(newer_mtime).unwrap();

        let reloaded = Engine::load_from_dir_with_options(&tmp.0, None, ModelSelection::Disabled, &[], ModelSelection::Disabled, &[]).unwrap();
        assert_eq!(reloaded.stats().tiger_char_count, 2);
        assert_eq!(type_str(&mut Session::new(DecodeConfig::default()), &reloaded, "wfjg").candidates[0].text, "写个");

        fs::OpenOptions::new().write(true).open(&compiled_path).unwrap().set_modified(newer_mtime + Duration::from_secs(10)).unwrap();
        assert_eq!(Engine::load_text_only_for_compile(&tmp.0).unwrap().stats().tiger_char_count, 2);
    }

    #[test]
    fn auto_cache_prefers_user_directory_and_fingerprints_sources() {
        let tmp = TempDir::new("auto_cache_fingerprint");
        let data = tmp.0.join("data");
        let user = tmp.0.join("user");
        fs::create_dir_all(&data).unwrap();
        fs::write(data.join("tigress.dict.yaml"), "...\n甲\t1000\taa\n").unwrap();
        fs::write(data.join("pinyin_lookup.tsv"), "jia\t甲\t10\nji\t己\t5\n").unwrap();
        let load = || Engine::load_from_dir_with_options(&data, Some(&user), ModelSelection::Disabled, &[], ModelSelection::Disabled, &[]).unwrap();
        let engine = load();
        let cache = user.join("core.tigerdict");
        assert!(cache.is_file());
        assert!(!data.join("core.tigerdict").exists());
        assert_eq!(engine.stats().pinyin_entry_count, 2);
        let fingerprint = compiled::source_fingerprint(&data);
        assert!(compiled::cache_metadata(&cache, fingerprint).is_some());
        compiled::verify_compiled_checksum(&cache).unwrap();
        let original_cache = fs::read(&cache).unwrap();
        drop(engine);
        assert_eq!(load().stats().pinyin_entry_count, 2);
        assert_eq!(fs::read(&cache).unwrap(), original_cache);
        // A size change with an older mtime must still invalidate the cache.
        let source = data.join("tigress.dict.yaml");
        let old_time = fs::metadata(&source).unwrap().modified().unwrap() - std::time::Duration::from_secs(30);
        fs::write(&source, "...\n甲\t1000\taa\n乙\t900\tbb\n").unwrap();
        fs::OpenOptions::new().write(true).open(&source).unwrap().set_modified(old_time).unwrap();
        assert!(compiled::cache_metadata(&cache, compiled::source_fingerprint(&data)).is_none());
        assert_eq!(load().stats().tiger_char_count, 2);
        fs::write(data.join("pinyin_lookup.tsv"), "jia\t甲\t10\n").unwrap();
        assert_eq!(load().stats().pinyin_entry_count, 1);
        assert!(!fs::read_dir(&user).unwrap().any(|e| e.unwrap().file_name().to_string_lossy().ends_with(".tmp")));
    }

    #[test]
    fn default_model_candidates_include_tgrlm06_and_tgrnn03_models() {
        assert_eq!(
            DEFAULT_FIVEGRAM_CANDIDATES,
            &[
                "tiger-fivegram-tgrlm06-max.bin",
                "tiger-fivegram-tgrlm06-25m.bin",
                "tiger-fivegram-tgrlm06-21m.bin",
            ]
        );
        assert_eq!(
            DEFAULT_NEURAL_CANDIDATES,
            &[
                "tiger-qwen3-tgrnn03-10l.tgrnn",
                "tiger-qwen3-tgrnn03-12l.tgrnn",
                "tiger-qwen3-tgrnn03-20l.tgrnn",
            ]
        );
    }

    #[test]
    fn test_auto_mount_priority_prefers_tgrlm06_and_tgrnn03_with_clean_fallback() {
        use crate::neural::NeuralFusionParams;
        let tgr6_bytes = crate::fivegram::build_sample_tgrlm06();
        let r = NeuralFusionParams { alpha: 0.5, lambda_s1: 0.1, char_gamma: 0.0, eos_w: 0.1, gate_tau: 4.0, backoff_gate_boost: 0.5 };
        let tgrnn03_bytes = crate::neural::test_helpers::build_deterministic_tgrnn03([r; 4], 0.75, 1.0, &[], &[], &[]);

        let fg6 = FivegramLm::from_bytes(tgr6_bytes.clone()).unwrap();
        let nn3 = TinyTransformerLm::from_bytes(tgrnn03_bytes.clone()).unwrap();
        for (f, exp) in [
            ("tiger-fivegram-tgrlm06-max.bin", "TGRLM06-Max (tiger-fivegram-tgrlm06-max.bin)"),
            ("tiger-fivegram-tgrlm06-25m.bin", "TGRLM06 (tiger-fivegram-tgrlm06-25m.bin)"),
            ("tiger-fivegram-tgrlm06-21m.bin", "TGRLM06 (tiger-fivegram-tgrlm06-21m.bin)"),
        ] {
            assert_eq!(describe_fivegram_model(&fg6, Some(Path::new(f))), exp);
        }
        for (f, exp) in [
            ("tiger-qwen3-tgrnn03-10l.tgrnn", "Tiger-Qwen3-TGRNN03-10L (TGRNN03, Exact-Z)"),
            ("tiger-qwen3-tgrnn03-12l.tgrnn", "Tiger-Qwen3-TGRNN03-12L (TGRNN03, Exact-Z)"),
            ("tiger-qwen3-tgrnn03-20l.tgrnn", "Tiger-Qwen3-TGRNN03-20L (TGRNN03, Exact-Z)"),
        ] {
            assert_eq!(describe_neural_model(&nn3, Some(Path::new(f))), exp);
        }
        if std::env::var_os("TIGER_FIVEGRAM_BIN").is_some() || std::env::var_os("TIGER_NEURAL_BIN").is_some() { return; }

        let tmp = TempDir::new("automount_tgrlm06_tgrnn03");
        tmp.write("tigress.dict.yaml", "...\n我\t2000000\tt\ttu\n们\t2000000\tjm\n");
        tmp.write("en_lexicon.tsv", "");
        tmp.write("zh_lm.tsv", "U\t我\t-4.0\nU\t们\t-4.2\n");
        for f in DEFAULT_FIVEGRAM_CANDIDATES { fs::write(tmp.0.join(f), &tgr6_bytes).unwrap(); }
        for f in DEFAULT_NEURAL_CANDIDATES { fs::write(tmp.0.join(f), &tgrnn03_bytes).unwrap(); }

        let tiers = [
            ("tiger-fivegram-tgrlm06-max.bin", "TGRLM06-Max (tiger-fivegram-tgrlm06-max.bin)", "tiger-qwen3-tgrnn03-10l.tgrnn", "Tiger-Qwen3-TGRNN03-10L (TGRNN03, Exact-Z)"),
            ("tiger-fivegram-tgrlm06-25m.bin", "TGRLM06 (tiger-fivegram-tgrlm06-25m.bin)", "tiger-qwen3-tgrnn03-12l.tgrnn", "Tiger-Qwen3-TGRNN03-12L (TGRNN03, Exact-Z)"),
            ("tiger-fivegram-tgrlm06-21m.bin", "TGRLM06 (tiger-fivegram-tgrlm06-21m.bin)", "tiger-qwen3-tgrnn03-20l.tgrnn", "Tiger-Qwen3-TGRNN03-20L (TGRNN03, Exact-Z)"),
        ];
        for (fg_file, exp_fg, nn_file, exp_nn) in tiers {
            let e = Engine::load_from_dir(&tmp.0).unwrap();
            assert_eq!((e.stats().fivegram_model.as_deref(), e.stats().neural_model.as_deref()), (Some(exp_fg), Some(exp_nn)));
            fs::remove_file(tmp.0.join(fg_file)).unwrap();
            fs::remove_file(tmp.0.join(nn_file)).unwrap();
        }
        // Retired filenames are ignored -> clean 3-gram-only fallback.
        fs::write(tmp.0.join("tiger-fivegram-trie98m.bin"), &tgr6_bytes).unwrap();
        fs::write(tmp.0.join("tiger-micro-6l.tgrnn"), &tgrnn03_bytes).unwrap();
        let e4 = Engine::load_from_dir(&tmp.0).unwrap();
        assert!(!e4.has_fivegram() && !e4.has_neural() && e4.stats().fivegram_model.is_none() && e4.stats().neural_model.is_none());
    }

    #[test]
    fn test_draft_phrase_3322_to_2222_recall_promotion_and_rollback() {
        let dict_tsv = "丹\tmz\t90000\n奇\tmzk\t50000\n霞\ttc\t90000\n蛋\ttcc\t50000\n物\tqn\t90000\n语\tsw\t90000\n";
        let lm_tsv = "U\t丹\t-4.0\t-0.3\nU\t奇\t-6.5\t-0.3\nU\t霞\t-4.0\t-0.3\nU\t蛋\t-6.5\t-0.3\nU\t物\t-4.0\t-0.3\nU\t语\t-4.0\t-0.3\nB\t丹\t霞\t-1.5\t0.0\nB\t霞\t物\t-2.0\t0.0\nB\t物\t语\t-1.5\t0.0\nW\t丹霞\t2.5\nW\t物语\t2.0\n";
        let cfg = DecodeConfig::default();

        // 1. Synthetic 3322 -> 2222: 1-hit draft surfaces in Top-5 without hijacking #1, 2nd pick promotes.
        let engine = mk_engine(dict_tsv, "hello\t1000\n", lm_tsv);
        assert_eq!(decode_with(&engine, &cfg, "mztcqnsw").candidates[0].text, "丹霞物语");
        let mut s1 = Session::new(cfg.clone());
        assert_eq!(type_str(&mut s1, &engine, "mzktccqnsw").candidates[0].text, "奇蛋物语");
        assert_eq!(s1.handle_key(&engine, KeyAction::Space).committed.as_deref(), Some("奇蛋物语"));
        assert!(engine.store.has_active_draft_phrase("mztcqnsw", "奇蛋物语") && engine.user_store_summary().personal_entity_count == 0);

        let mut s2 = Session::new(cfg.clone());
        let pre2 = type_str(&mut s2, &engine, "mztcqnsw");
        assert_eq!(pre2.candidates[0].text, "丹霞物语");
        let draft_idx = pre2.candidates.iter().take(5).position(|c| c.text == "奇蛋物语").unwrap();
        assert!(draft_idx >= 1);
        assert_eq!(s2.handle_key(&engine, KeyAction::SelectCandidate { index: draft_idx + 1 }).committed.as_deref(), Some("奇蛋物语"));
        assert!(!engine.store.has_active_draft_phrase("mztcqnsw", "奇蛋物语") && engine.user_store_summary().personal_entity_count == 1);
        assert_eq!(decode_with(&engine, &cfg, "mztcqnsw").candidates[0].text, "奇蛋物语");

        // Backspace rollback clears staged draft cleanly.
        let eng_rb = mk_engine(dict_tsv, "hello\t1000\n", lm_tsv);
        let mut s_rb = Session::new(cfg.clone());
        type_str(&mut s_rb, &eng_rb, "mzktccqnsw ");
        assert!(eng_rb.store.has_active_draft_phrase("mztcqnsw", "奇蛋物语"));
        type_str(&mut s_rb, &eng_rb, "⌫⌫⌫⌫");
        assert!(!eng_rb.store.has_active_draft_phrase("mztcqnsw", "奇蛋物语"));
        assert_eq!(decode_with(&eng_rb, &cfg, "mztcqnsw").candidates[0].text, "丹霞物语");

        // 1b. Passive staging guards (known partitionable, function-char boundary, jx:您) + mid-sentence promotion & rollback.
        let g_dict = format!("{dict_tsv}丹\tmzt\t90000\n了\trl\t90000\n你\tjx\t90000\n您\tjxy\t50000\n");
        let g_lm = format!("{lm_tsv}U\t了\t-3.0\t-0.3\nU\t你\t-3.5\t-0.3\nU\t您\t-6.5\t-0.3\n");
        let g_eng = mk_engine(&g_dict, "hello\t1000\n", &g_lm);
        for (keys, exp) in [("mzttcqnsw", "丹霞物语"), ("mzktccrl", "奇蛋了"), ("jxytcc", "您蛋")] {
            let mut gs = Session::new(cfg.clone());
            assert_eq!(type_str(&mut gs, &g_eng, keys).candidates[0].text, exp);
            gs.handle_key(&g_eng, KeyAction::Space);
            assert!(!g_eng.store.has_any_draft_phrases(), "{exp} must not stage a draft");
        }
        type_str(&mut Session::new(cfg.clone()), &g_eng, "mzktccqnsw ");
        assert!(g_eng.store.has_active_draft_phrase("mztcqnsw", "奇蛋物语"));
        assert_eq!(decode_with(&g_eng, &cfg, "mzmztcqnswrl").candidates[0].text, "丹丹霞物语了");
        let mut gs5 = Session::new(cfg.clone());
        assert_eq!(type_str(&mut gs5, &g_eng, "mzmzktccqnswrl").candidates[0].text, "丹奇蛋物语了");
        gs5.handle_key(&g_eng, KeyAction::Space);
        assert_eq!((g_eng.user_store_summary().personal_entity_count, g_eng.store.has_active_draft_phrase("mztcqnsw", "奇蛋物语")), (1, false));
        type_str(&mut gs5, &g_eng, "⌫⌫");
        assert_eq!((g_eng.user_store_summary().personal_entity_count, g_eng.store.has_active_draft_phrase("mztcqnsw", "奇蛋物语")), (0, true));

        // 1c. `entity_triggers_two_code` over 4-key single char (`单=aabb`) collision.
        let c_eng = mk_engine(
            "单\taabb\t90000\n高\taa\t90000\n僻\taak\t50000\n蛋\tbb\t90000\n", "hello\t1000\n",
            "U\t单\t-7.5\t-0.3\nU\t高\t-3.5\t-0.3\nU\t僻\t-5.5\t-0.3\nU\t蛋\t-7.5\t-0.3\n",
        );
        assert_eq!(decode_with(&c_eng, &cfg, "aabb").candidates[0].text, "单");
        assert_eq!(type_str(&mut Session::new(cfg.clone()), &c_eng, "aakbb ").committed.as_deref(), Some("僻蛋"));
        assert!(c_eng.store.has_active_draft_phrase("aabb", "僻蛋"));
        let mut cs2 = Session::new(cfg.clone());
        let cpre2 = type_str(&mut cs2, &c_eng, "aabb");
        assert_eq!(cpre2.candidates[0].text, "单");
        assert_eq!(select_text(&mut cs2, &c_eng, &cpre2, "僻蛋").committed.as_deref(), Some("僻蛋"));
        assert_eq!((c_eng.user_store_summary().personal_entity_count, decode_with(&c_eng, &cfg, "aabb").candidates[0].text.as_str()), (1, "僻蛋"));

        // 2. Real workspace dictionary/LM verification for `奇蛋物语` (incl. traditional output).
        let data_dir = real_data_dir();
        if data_dir.join("core.tigerdict").is_file() {
            let tmp_user = TempDir::new("real_personal_entity_draft");
            let mut real_eng = Engine::load_from_dir_with_user_dir(&data_dir, Some(&tmp_user.0)).unwrap();
            real_eng.store = Arc::new(tiger_store::UserStore::open_in_memory().unwrap());
            assert_eq!(decode_with(&real_eng, &cfg, "mztcqnsw").candidates[0].text, "丹霞物语");
            assert_eq!(type_str(&mut Session::new(cfg.clone()), &real_eng, "mzktccqnsw ").committed.as_deref(), Some("奇蛋物语"));
            assert!(real_eng.store.has_active_draft_phrase("mztcqnsw", "奇蛋物语"));

            let trad_cfg = DecodeConfig { traditional_output: true, ..cfg };
            let mut rs2 = Session::new(trad_cfg.clone());
            let rpre2 = type_str(&mut rs2, &real_eng, "mztcqnsw");
            assert_eq!(rpre2.candidates[0].text, "丹霞物語");
            assert_eq!(select_text(&mut rs2, &real_eng, &rpre2, "奇蛋物語").committed.as_deref(), Some("奇蛋物語"));
            assert_eq!((real_eng.user_store_summary().personal_entity_count, real_eng.store.has_active_draft_phrase("mztcqnsw", "奇蛋物语")), (1, false));
            assert_eq!(decode_with(&real_eng, &trad_cfg, "mztcqnsw").candidates[0].text, "奇蛋物語");
        }
    }

    #[test]
    fn test_fast_phrases_1key_and_zrm_34key_with_toggle_and_isolation() {
        let Some((_tmp, engine)) = load_real_3g("real_fast_phrases_1key", &["fast_phrases.tsv"]) else { return; };
        assert!(engine.fast_phrase_count() >= 2500);
        let cfg = DecodeConfig::default();

        let assert_norm = |cands: &[tiger_types::CandidateView], label: &str| {
            assert!(cands.windows(2).all(|p| p[0].score >= p[1].score), "{label}: non-monotonic");
            let conf_sum: f64 = cands.iter().map(|c| c.confidence).sum();
            assert!(conf_sum > 0.0 && conf_sum <= 1.0 + 1e-6 && cands.iter().filter(|c| c.confidence > 0.99).count() <= 1, "{label}");
        };

        // 1. Weak (`b`) & normal (`j`) 1-key fast phrases + pagination.
        let sb = decode_with(&engine, &cfg, "b");
        assert_eq!(sb.candidates[..6].iter().map(|c| c.text.as_str()).collect::<Vec<_>>(), vec!["如果", "希望", "如何", "好", "如", "b"]);
        assert_eq!((sb.candidates[0].spans[0].kind, sb.candidates[4].spans[0].kind), (SpanKind::FastPhrase, SpanKind::Single1));
        assert_norm(&sb.candidates, "1key-b");
        let mut s_page = Session::new(DecodeConfig { page_size: 5, ..cfg.clone() });
        let sp1 = type_str(&mut s_page, &engine, "b");
        assert_eq!((sp1.candidates.len(), sp1.total_pages, s_page.handle_key(&engine, KeyAction::PageNext).candidates[0].text.as_str()), (5, 2, "b"));

        let mut sj_sess = Session::new(cfg.clone());
        let sj = type_str(&mut sj_sess, &engine, "j");
        assert_eq!(sj.candidates[..5].iter().map(|c| c.text.as_str()).collect::<Vec<_>>(), vec!["人", "什么", "但是", "他们", "你"]);
        assert_eq!((sj.candidates[0].spans[0].kind, sj.candidates[1].spans[0].kind), (SpanKind::Single1, SpanKind::FastPhrase));
        assert_norm(&sj.candidates, "1key-j");

        // 2. Habit-store isolation across #2 FastPhrase, backspace/retype, #5 Single1 bypass, and 3-key bypass.
        assert_eq!(sj_sess.handle_key(&engine, KeyAction::SelectCandidate { index: 2 }).committed.as_deref(), Some("什么"));
        assert_eq!(type_str(&mut sj_sess, &engine, "⌫⌫j ").committed.as_deref(), Some("人"));
        type_str(&mut sj_sess, &engine, "b");
        assert_eq!(sj_sess.handle_key(&engine, KeyAction::SelectCandidate { index: 5 }).committed.as_deref(), Some("如"));
        type_str(&mut sj_sess, &engine, "wsm");
        assert!(sj_sess.handle_key(&engine, KeyAction::SelectCandidate { index: 2 }).committed.is_some());
        let sum = engine.user_store_summary();
        assert_eq!((sum.habit_count, sum.personal_entity_count, sum.bigram_count), (0, 0, 0));

        // 3. Exact 3/4-key ZRM fast phrases + traditional output + PrefixReuse extension & Backspace.
        for (code, expected) in [("wsm", "为什么"), ("bvd", "不知道"), ("yjuu", "也就是说"), ("bhys", "不好意思"), ("yhk", "银行卡"), ("diyj", "调查研究"), ("jtil", "卷土重来")] {
            let snap = decode_with(&engine, &cfg, code);
            assert_eq!((snap.candidates[0].text.as_str(), snap.candidates[0].spans[0].kind, snap.candidates[0].comment.as_deref()), (expected, SpanKind::FastPhrase, Some("快词")));
            assert_norm(&snap.candidates, code);
        }
        assert_eq!(decode_with(&engine, &DecodeConfig { traditional_output: true, ..cfg.clone() }, "yjuu").candidates[0].text, "也就是說");

        for (code, expected) in [("wsm", "为什么"), ("yjuu", "也就是说")] {
            let mut sp = Session::new(cfg.clone());
            assert_eq!(type_str(&mut sp, &engine, code).candidates[0].text, expected);
            assert_ne!(type_str(&mut sp, &engine, "ov").candidates[0].spans[0].kind, SpanKind::FastPhrase);
            let back = type_str(&mut sp, &engine, "⌫⌫");
            assert_eq!((back.candidates[0].text.as_str(), back.candidates[0].spans[0].kind), (expected, SpanKind::FastPhrase));
        }

        // 4. Live toggle & prefix vs exact CustomPhrase precedence.
        let mut s_tog = Session::new(cfg.clone());
        assert_eq!(type_str(&mut s_tog, &engine, "b").candidates[0].text, "如果");
        let off = s_tog.set_config(&engine, DecodeConfig { enable_fast_phrases: false, ..cfg.clone() });
        assert_eq!((off.candidates[0].text.as_str(), off.candidates[1].text.as_str()), ("如", "b"));
        assert_eq!(s_tog.set_config(&engine, cfg.clone()).candidates[0].text, "如果");

        engine.upsert_custom_phrase(phrase_req("ws", "前缀短语", "前缀", None)).unwrap();
        assert_eq!(decode_with(&engine, &cfg, "wsm").candidates[0].text, "为什么");
        engine.upsert_custom_phrase(phrase_req("wsm", "我的自定义", "自定义", None)).unwrap();
        let cp = decode_with(&engine, &cfg, "wsm");
        assert_eq!((cp.candidates[0].text.as_str(), cp.candidates[0].spans[0].kind), ("我的自定义", SpanKind::CustomPhrase));

        // 5. Data audit: 26x4 1-key slots, zero 3/4-key collisions with en_lexicon.
        let mut one_keys = std::collections::HashMap::<String, usize>::new();
        for line in fs::read_to_string(real_data_dir().join("fast_phrases.tsv")).unwrap().lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            let code = line.split('\t').next().unwrap();
            if code.len() == 1 { *one_keys.entry(code.to_string()).or_default() += 1; } else { assert!(engine.lexicon.exact(code).is_none(), "collision `{code}`"); }
        }
        assert!(one_keys.len() == 26 && one_keys.values().all(|&c| c == 4));
    }

    #[test]
    fn test_mohu_zrm_coexistence_polyphones_and_en_zh_collisions() {
        let data_dir = real_data_dir();
        if !data_dir.join("mohu_zrm.dict.yaml").exists() { return; }
        let tmp_user = TempDir::new("real_mohu_coexist");
        let engine = Engine::load_from_dir_with_user_dir(&data_dir, Some(&tmp_user.0)).unwrap();
        assert!(engine.has_scheme(InputScheme::Tiger) && engine.has_scheme(InputScheme::MohuZrm) && engine.stats.available_schemes.contains(&InputScheme::MohuZrm));

        let t_cfg = DecodeConfig::default();
        let m_cfg = DecodeConfig { input_scheme: InputScheme::MohuZrm, enable_user_learning: false, ..t_cfg.clone() };
        for (k, exp) in [("wsm", "为什么"), ("jx", "你")] { assert_eq!(decode_with(&engine, &t_cfg, k).candidates[0].text, exp); }
        for (k, exp) in [("vbmo", "周末"), ("lodixijx", "落地细节"), ("name", "那么"), ("like", "立刻"), ("file", "file"), ("time", "time")] {
            assert_eq!(decode_with(&engine, &m_cfg, k).candidates[0].text, exp);
        }
        let liao = decode_with(&engine, &m_cfg, "xmbulcle").candidates[0].text.clone();
        assert!(liao.ends_with("不聊了") && !liao.ends_with("不了了") && decode_with(&engine, &m_cfg, "b").candidates[0].text != "如果");
        for k in ["name", "like", "make", "code"] { assert!(decode_with(&engine, &m_cfg, k).candidates.iter().take(5).any(|c| c.text == k)); }
        assert!(engine.lookup_chars_for_scheme("你", false, InputScheme::Tiger)[0].codes.iter().any(|b| b.code == "jx"));
        assert!(engine.lookup_chars_for_scheme("你", false, InputScheme::MohuZrm)[0].codes.iter().any(|b| b.code == "ni"));
    }

    #[test]
    fn test_fast_phrases_strict_scheme_isolation_and_mohu_quick_codes() {
        let Some((_tmp, engine)) = load_real_3g("real_mohu_fast_phrases", &["mohu_zrm.dict.yaml", "mohu_zrm_fast_phrases.tsv"]) else { return; };
        assert!(engine.fast_phrase_count_for_scheme(InputScheme::Tiger) >= 2500 && engine.fast_phrase_count_for_scheme(InputScheme::MohuZrm) >= 10000);
        let mohu_cfg = DecodeConfig { input_scheme: InputScheme::MohuZrm, enable_user_learning: true, enable_fast_phrases: true, page_size: 8, ..DecodeConfig::default() };
        let tiger_cfg = DecodeConfig { input_scheme: InputScheme::Tiger, ..mohu_cfg.clone() };

        // 1. Tiger fast phrases do not leak into MohuZrm.
        for (k, exp0, forbidden) in [("b", "不", "如果"), ("i", "出", "为什么")] {
            let s = decode_with(&engine, &mohu_cfg, k);
            assert!(s.candidates[0].text == exp0 && s.candidates.iter().all(|c| c.text != forbidden));
        }
        let m_yjuu = decode_with(&engine, &mohu_cfg, "yjuu");
        assert!(m_yjuu.candidates[0].text != "也就是说" && m_yjuu.candidates[1].text == "一介书生" && m_yjuu.candidates[1].spans[0].kind == SpanKind::FastPhrase && m_yjuu.candidates[1].comment.as_deref() == Some("⚡️"));

        // 2. Mohu 1-key quick words sit at #2; Tiger keeps its own #2.
        for (k, single, word) in [("g", "个", "感觉"), ("h", "和", "还是"), ("j", "就", "觉得"), ("k", "可", "可以"), ("m", "没", "没有")] {
            let s = decode_with(&engine, &mohu_cfg, k);
            assert_eq!((s.candidates[0].text.as_str(), s.candidates[0].spans[0].kind, s.candidates[1].text.as_str(), s.candidates[1].spans[0].kind, s.candidates[1].comment.as_deref()),
                (single, SpanKind::Single1, word, SpanKind::FastPhrase, Some("⚡️")));
        }
        assert_eq!(decode_with(&engine, &tiger_cfg, "g").candidates[1].text, "就是");

        // 3. Mohu 2/3/4-key quick phrases (pin #1 & colliding #2), PrefixReuse, and non-leak to Tiger.
        for (k, exp0) in [("ab", "啊不"), ("dw", "单位"), ("we", "万恶"), ("wan", "我爱你"), ("nal", "哪里"), ("ejw", "二进制文件"), ("zusu", "综上所述"), ("zvyd", "最重要的"), ("smdb", "什么都"), ("vmdo", "这么多")] {
            let s = decode_with(&engine, &mohu_cfg, k);
            assert_eq!((s.candidates[0].text.as_str(), s.candidates[0].spans[0].kind), (exp0, SpanKind::FastPhrase), "mohu `{k}`");
        }
        for (k, exp0, exp1) in [("cx", "才行", "操作系统"), ("fs", "发送", "文件系统"), ("bbd", "不必", "巴不得"), ("ppt", "PPT", "PowerPoint"), ("mmqm", "面前", "莫名其妙"), ("lsdr", "垄断", "理所当然"), ("kill", "kill", "口齿伶俐")] {
            let s = decode_with(&engine, &mohu_cfg, k);
            assert_eq!((s.candidates[0].text.as_str(), s.candidates[1].text.as_str(), s.candidates[1].spans[0].kind), (exp0, exp1, SpanKind::FastPhrase), "mohu `{k}`");
        }
        let m_hm = decode_with(&engine, &mohu_cfg, "hm");
        assert_eq!((m_hm.candidates[0].text.as_str(), m_hm.candidates[2].text.as_str()), ("还没", "还没有"));
        let m_bh = decode_with(&engine, &mohu_cfg, "bh");
        assert!(m_bh.candidates[0].spans[0].kind != SpanKind::FastPhrase && m_bh.candidates[1].text == "不会" && m_bh.candidates[1].spans[0].kind == SpanKind::FastPhrase);

        let mut s_zj = Session::new(mohu_cfg.clone());
        assert_eq!(type_str(&mut s_zj, &engine, "zj").candidates[0].text, "自己");
        assert_eq!(type_str(&mut s_zj, &engine, "mf").candidates[0].text, "咱们");
        assert_eq!(type_str(&mut s_zj, &engine, "⌫⌫").candidates[0].text, "自己");

        for code in ["cx", "fs", "ab", "hm"] {
            assert!(decode_with(&engine, &tiger_cfg, code).candidates.iter().all(|c| c.spans.iter().all(|sp| sp.kind != SpanKind::FastPhrase)));
        }
        for (code, forbidden) in [("nal", "哪里"), ("smdb", "什么都"), ("vmdo", "这么多"), ("lmsd", "两面三刀")] {
            assert_ne!(decode_with(&engine, &tiger_cfg, code).candidates[0].text, forbidden);
        }

        // 4. Toggle, zero habit drift, user overlays, and Tiger-only fallback non-leak.
        let mut s_tog = Session::new(mohu_cfg.clone());
        assert_eq!(type_str(&mut s_tog, &engine, "cx").candidates[0].text, "才行");
        assert!(s_tog.set_config(&engine, DecodeConfig { enable_fast_phrases: false, ..mohu_cfg.clone() }).candidates.iter().all(|c| c.text != "才行" && c.text != "操作系统"));
        assert_eq!(s_tog.set_config(&engine, mohu_cfg.clone()).candidates[0].text, "才行");
        assert_eq!(s_tog.handle_key(&engine, KeyAction::SelectCandidate { index: 2 }).committed.as_deref(), Some("操作系统"));
        assert_eq!((engine.user_store_summary().habit_count, engine.user_store_summary().personal_entity_count), (0, 0));

        let tmp_ov = TempDir::new("mohu-fast-overlay");
        tmp_ov.write("mohu_zrm_fast_phrases.tsv", "cx\t魔虎自定义\t1\nnal\t-\n");
        tmp_ov.write("fast_phrases.tsv", "wsm\t虎码自定义\t1\n");
        let eng_ov = Engine::load_from_dir_with_options(&real_data_dir(), Some(&tmp_ov.0), ModelSelection::Disabled, &[], ModelSelection::Disabled, &[]).unwrap();
        assert_eq!(decode_with(&eng_ov, &mohu_cfg, "cx").candidates[0].text, "魔虎自定义");
        assert_ne!(decode_with(&eng_ov, &mohu_cfg, "nal").candidates[0].text, "哪里");
        assert_eq!(decode_with(&eng_ov, &mohu_cfg, "wsm").candidates[0].text, "为什么");
        assert_eq!(decode_with(&eng_ov, &tiger_cfg, "wsm").candidates[0].text, "虎码自定义");

        let t_dir = TempDir::new("tiger-only-no-mohu");
        t_dir.write("tiger.dict.yaml", "...\n个\t10000\tg\n啊\t10000\ta\n");
        t_dir.write("en_lexicon.tsv", "rust\tRust\t-7.6\t1\n");
        t_dir.write("zh_lm.tsv", "U\t个\t-4.0\nU\t啊\t-4.5\n");
        let t_eng = Engine::load_from_dir_with_options(&t_dir.0, None, ModelSelection::Disabled, &[], ModelSelection::Disabled, &[]).unwrap();
        assert!(!t_eng.has_scheme(InputScheme::MohuZrm) && t_eng.fast_phrase_count_for_scheme(InputScheme::MohuZrm) == 0);
        assert!(decode_with(&t_eng, &mohu_cfg, "g").candidates.iter().all(|c| c.text != "感觉"));
        assert!(decode_with(&t_eng, &mohu_cfg, "nal").candidates.iter().all(|c| c.text != "哪里"));
    }

    #[test]
    fn test_mohu_zrm_rare_polyphone_no_hijack_3g_5g_and_neural() {
        let data_dir = real_data_dir();
        if !data_dir.join("mohu_zrm.dict.yaml").is_file() { return; }
        let verify_engine = |engine: &Engine, label: &str| {
            let cfg = DecodeConfig { input_scheme: InputScheme::MohuZrm, enable_user_learning: false, enable_fast_phrases: false, page_size: 16, ..DecodeConfig::default() };
            let dec = |keys: &str, ctx: &str| decode_ctx(engine, &cfg, ctx, keys);

            // 1. `geli` never outputs `合理`, while `gejd` reaches `合` and `heli` -> `合理`.
            let geli = dec("geli", "");
            assert!(matches!(geli.candidates[0].text.as_str(), "隔离" | "格力" | "个例") && geli.candidates.iter().all(|c| c.text != "合理"), "{label}: geli");
            for (keys, ctx, bad) in [("geli", "很", "合理"), ("geli", "不", "合理"), ("hfgeli", "", "很合理"), ("bugeli", "", "不合理"), ("fzihgeli", "", "非常合理")] {
                assert!(dec(keys, ctx).candidates.iter().all(|c| c.text != bad), "{label}: ({ctx}+{keys}) produced {bad}");
            }
            assert!(dec("gejd", "").candidates.iter().any(|c| c.text == "合") && dec("heli", "").candidates[0].text == "合理", "{label}");

            // 2. Classic rare polyphone traps (`万=mo`, `说=uv`, `车/車=ju/jv`, `的=di`, `了=lc`).
            for (keys, bad_ch, at_end) in [("moyi", '万', false), ("moli", '万', false), ("uvli", '说', false), ("uvde", '说', false), ("uvhw", '说', false), ("juvj", '车', false), ("juvj", '車', false), ("vgju", '车', true), ("vgju", '車', true), ("dimi", '的', false), ("lcmi", '了', false)] {
                assert!(dec(keys, "").candidates.iter().all(|c| if at_end { !c.text.ends_with(bad_ch) } else { !c.text.starts_with(bad_ch) }), "{label}: {bad_ch} leaked in {keys}");
            }
            for (keys, ch) in [("mofp", "万"), ("uvsh", "说"), ("juy", "车"), ("juyc", "车"), ("juyc", "車")] {
                assert!(dec(keys, "").candidates.iter().any(|c| c.text == ch), "{label}: {keys} -> {ch}");
            }
            let mohu_dict = engine.dict_for_scheme(InputScheme::MohuZrm);
            for ch in ['车', '車'] {
                for c2 in ["ju", "jv"] { assert!(mohu_dict.active_entries(c2, false).find(|(_, e)| e.ch == ch).unwrap().1.cruise_only_prefix); }
                for c34 in ["juy", "juyc"] { assert!(!mohu_dict.active_entries(c34, false).find(|(_, e)| e.ch == ch).unwrap().1.cruise_only_prefix); }
            }
            for (keys, exp) in [("dixm", "底线"), ("lcyh", "辽阳"), ("hrkr", "还款"), ("mude", "目的")] {
                assert_eq!(dec(keys, "").candidates[0].text, exp, "{label}: {keys}");
            }
            assert_eq!(dec("uvjc", "去").candidates[0].text, "睡觉", "{label}: 去+uvjc");

            // 3. Genuine everyday secondary readings stay reachable / #1 across 3g/5g/neural.
            let (has_fg, has_nn) = (engine.has_fivegram(), engine.has_neural());
            let checks: &[(&str, &str, &[&str], usize)] = &[
                ("dhkyji", "", &["当会计"], if !has_fg || has_nn { 1 } else { 16 }),
                ("lcjxyixw", "", if has_fg { &["了解一下"] } else { &["了解一下", "瞭解一下"] }, 1),
                ("uvjc", "", &["睡觉"], if has_nn { 1 } else if has_fg { 3 } else { 16 }),
                ("isqi", "", &["重启"], 3),
                ("vegedsxihfpmyi", "", &["这个东西很便宜"], if has_nn { 1 } else { 2 }),
                ("moub", "", &["没收"], 8),
                ("lcjx", "", if has_nn { &["了解"] } else { &["了解", "瞭解"] }, if has_nn { 1 } else { 3 }),
                ("lcjx", "充分", &["了解"], 2),
                ("mudiu", "", &["目的"], 5),
            ];
            for &(keys, ctx, alts, max_rank) in checks {
                let snap = dec(keys, ctx);
                assert!(snap.candidates.iter().take(max_rank).any(|c| alts.contains(&c.text.as_str())), "{label}: ({ctx}+{keys}) expected {alts:?} in top {max_rank}");
            }
        };

        let tmp_user = TempDir::new("real_mohu_polyphone");
        let load = |fg, nn| Engine::load_from_dir_with_options(&data_dir, Some(&tmp_user.0), fg, &[], nn, &[]).unwrap();
        verify_engine(&load(ModelSelection::Disabled, ModelSelection::Disabled), "3g");
        let find_model = |env_key: &str, cands: &[&str]| -> Option<PathBuf> {
            std::env::var_os(env_key).map(PathBuf::from).filter(|p| p.is_file()).or_else(|| {
                std::iter::once(data_dir.clone()).chain(std::env::var_os("TIGER_MODEL_DIR").map(PathBuf::from))
                    .flat_map(|d| cands.iter().map(move |n| d.join(n))).find(|p| p.is_file())
            })
        };
        if let Some(fg) = find_model("TIGER_FIVEGRAM_BIN", DEFAULT_FIVEGRAM_CANDIDATES) {
            verify_engine(&load(ModelSelection::Path(&fg), ModelSelection::Disabled), "5g");
            if let Some(nn) = find_model("TIGER_NEURAL_BIN", DEFAULT_NEURAL_CANDIDATES) {
                verify_engine(&load(ModelSelection::Path(&fg), ModelSelection::Path(&nn)), "5g+neural");
            }
        }
    }

    #[test]
    fn test_multi_scheme_invariants_isolation_hot_switch_backspace_packs_and_legacy_json() {
        let legacy: DecodeConfig = serde_json::from_str(r#"{"beam_width":64,"page_size":5}"#).unwrap();
        assert_eq!((legacy.input_scheme, legacy.beam_width, legacy.page_size), (InputScheme::Tiger, 64, 5));

        let mohu_only = Engine::from_parts_for_scheme("---\ncolumns:\n  - text\n  - weight\n  - code\n...\n我\t1000\twopd\n", "rust\tRust\t-7.6\t1\n", "U\t我\t-4.5\n", InputScheme::MohuZrm).unwrap();
        assert!(!mohu_only.has_scheme(InputScheme::Tiger) && mohu_only.has_scheme(InputScheme::MohuZrm) && mohu_only.available_schemes() == [InputScheme::MohuZrm] && mohu_only.stats().available_schemes == [InputScheme::MohuZrm]);

        let tiger_yaml = "...\n甲\t100000\tba\n乙\t90000\tba\n丙\t100000\tdm\n丁\t90000\tdm\n吧\t50000\tdmba\n大\t100000\taa\n家\t100000\tbb\n好\t100000\tcc\n天\t100000\tdd\n气\t100000\tee\n真\t100000\tff\n棒\t100000\tgg\n";
        let mohu_yaml = "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n八\t100000\tbaab\n拔\t90000\tbacc\n点\t100000\tdmzs\n电\t90000\tdmyh\n吧\t240000\tbadm\n大\t100000\tdaxx\n家\t100000\tjxxx\n好\t100000\thcxx\n天\t100000\ttmxx\n气\t100000\tqixx\n真\t100000\tvfxx\n棒\t100000\tbhxx\n啊\t100000\taaxx\n";
        let lm_tsv = "U\t甲\t-4.5\nU\t乙\t-4.6\nU\t丙\t-4.5\nU\t丁\t-4.6\nU\t吧\t-5.0\nU\t八\t-4.5\nU\t拔\t-4.6\nU\t点\t-4.5\nU\t电\t-4.6\nU\t大\t-4.2\nU\t家\t-4.3\nU\t好\t-4.2\nU\t天\t-4.2\nU\t气\t-4.3\nU\t真\t-4.4\nU\t棒\t-4.5\nU\t啊\t-4.5\nB\t甲丙\t-1.0\nW\t甲丙\t2.0\nB\t乙丁\t-1.4\nW\t乙丁\t1.5\nB\t八点\t-1.0\nW\t八点\t2.0\nB\t拔电\t-1.4\nW\t拔电\t1.5\nB\t大家\t-0.8\nW\t大家\t2.2\nB\t家好\t-1.0\nW\t家好\t1.8\nB\t好天\t-1.2\nB\t天气\t-0.8\nW\t天气\t2.4\nB\t气真\t-1.0\nB\t真棒\t-0.9\nW\t真棒\t2.0\nB\t棒啊\t-1.1\n";
        let mut engine = mk_engine(tiger_yaml, "rust\tRust\t-7.6\t1\n", lm_tsv).with_mohu_zrm_yaml(mohu_yaml).unwrap();
        engine.companion = Arc::new(CompanionAssets::from_strs("吧\tdmba\tdm\t口(d)+巴(m)\tba\n", "", "ba\t吧\t5000\n"));
        engine.register_pack_from_tsv(r#"{"id":"developer","name":"Developer","description":"test"}"#, None, Some("八电\t3.5\n")).unwrap();

        let tiger_learn = DecodeConfig { input_scheme: InputScheme::Tiger, enable_user_learning: true, ..DecodeConfig::default() };
        let mohu_learn = DecodeConfig { input_scheme: InputScheme::MohuZrm, ..tiger_learn.clone() };

        // Habit & custom phrase isolation across schemes.
        let mut s_t = Session::new(tiger_learn.clone());
        let st_pre = type_str(&mut s_t, &engine, "badm");
        assert_eq!(st_pre.candidates[0].text, "甲丙");
        select_text(&mut s_t, &engine, &st_pre, "乙丁");
        assert_eq!((decode_with(&engine, &tiger_learn, "badm").candidates[0].text.as_str(), decode_with(&engine, &mohu_learn, "badm").candidates[0].text.as_str()), ("乙丁", "八点"));

        engine.upsert_custom_phrase(phrase_req("badm", "虎码自定义", "t", None)).unwrap();
        assert_eq!((decode_with(&engine, &tiger_learn, "badm").candidates[0].text.as_str(), decode_with(&engine, &mohu_learn, "badm").candidates[0].text.as_str()), ("虎码自定义", "八点"));

        // Extra pack overlay works in MohuZrm.
        let mohu_pack = DecodeConfig { input_scheme: InputScheme::MohuZrm, enable_user_learning: false, enabled_packs: vec!["developer".into()], ..DecodeConfig::default() };
        engine.set_enabled_packs(&mohu_pack.enabled_packs);
        assert!(decode_with(&engine, &mohu_pack, "badm").candidates.iter().any(|c| c.text == "八电"));
        engine.set_enabled_packs(&[]);

        // Hot-switching mid-preedit and post-commit.
        let mut s_hot = Session::new(tiger_learn.clone());
        type_str(&mut s_hot, &engine, "badm");
        assert_eq!(s_hot.set_config(&engine, mohu_learn.clone()).candidates[0].text, "八点");
        assert_eq!(s_hot.handle_key(&engine, KeyAction::Space).committed.as_deref(), Some("八点"));
        s_hot.set_config(&engine, tiger_learn);
        type_str(&mut s_hot, &engine, "⌫⌫");
        assert_eq!(s_hot.committed_history_str(), "");

        // Reverse lookup under MohuZrm records Mohu codes in lookup_notebook.
        let mut s_rev = Session::new(mohu_learn);
        assert!(type_str(&mut s_rev, &engine, "`ba").candidates[0].comment.as_deref().unwrap_or("").contains("ba/badm"));
        s_rev.handle_key(&engine, KeyAction::Space);
        let ba_nb = engine.user_store_summary().recent_lookups.into_iter().find(|e| e.ch == "吧").unwrap();
        assert_eq!((ba_nb.short_code.as_str(), ba_nb.full_code.as_str()), ("ba", "badm"));

        // Incremental prefix reuse + Backspace parity under MohuZrm.
        let mohu_cfg = DecodeConfig { input_scheme: InputScheme::MohuZrm, enable_user_learning: false, ..DecodeConfig::default() };
        let long_keys = "dajxhctmqivfbhaa";
        let mut s_inc = Session::new(mohu_cfg.clone());
        assert_eq!(type_str(&mut s_inc, &engine, long_keys).candidates[0].text, "大家好天气真棒啊");
        let bs12 = type_str(&mut s_inc, &engine, "⌫⌫⌫⌫");
        let fresh12 = decode_with(&engine, &mohu_cfg, &long_keys[..12]);
        assert!(bs12.candidates[0].text == fresh12.candidates[0].text && (bs12.candidates[0].score - fresh12.candidates[0].score).abs() < 1e-9);
    }

    #[test]
    fn test_bare_mohu_zrm_phrase_rejected_clear_scheme_isolation_and_dict_counts() {
        let tiger_only = mk_engine("...\n甲\t100000\taa\n乙\t80000\taa\n", "rust\trust\t-5.0\t1\n", "U\t甲\t-4.0\nU\t乙\t-4.5\n");
        for bad in ["mohu_zrm:", "mohu_zrm:aa"] { assert!(tiger_only.upsert_custom_phrase(phrase_req(bad, "x", "", None)).is_err()); }
        assert_eq!((tiger_only.scheme_dict_counts(InputScheme::Tiger), tiger_only.scheme_dict_counts(InputScheme::MohuZrm)), ((2, 2), (0, 0)));

        let (tmp_data, tmp_user) = (TempDir::new("mohu_clear_data"), TempDir::new("mohu_clear_user"));
        tmp_data.write("tigress.dict.yaml", "...\n甲\t200000\taa\n乙\t80000\taa\n丙\t200000\tbb\n丁\t80000\tbb\n");
        tmp_data.write("mohu_zrm.dict.yaml", "...\n甲\t200000\taa\n乙\t80000\taa\n丙\t200000\tbb\n丁\t80000\tbb\n戊\t60000\tcc\n戊\t60000\tccdd\n");
        tmp_data.write("en_lexicon.tsv", "rust\trust\t-5.0\t1\n");
        tmp_data.write("zh_lm.tsv", "U\t甲\t-4.0\nU\t乙\t-4.8\nU\t丙\t-4.0\nU\t丁\t-4.8\nU\t戊\t-5.0\nB\t甲丙\t-1.8\nB\t甲丁\t-2.2\nB\t乙丁\t-2.4\n");

        let reopen = || Engine::load_from_dir_with_user_dir(&tmp_data.0, Some(&tmp_user.0)).unwrap();
        let engine = reopen();
        assert_eq!((engine.scheme_dict_counts(InputScheme::Tiger), engine.scheme_dict_counts(InputScheme::MohuZrm)), ((4, 4), (5, 6)));
        for bad in ["mohu_zrm:", "mohu_zrm:   "] { assert!(engine.upsert_custom_phrase(phrase_req(bad, "dead", "", None)).is_err()); }

        for scheme in [InputScheme::Tiger, InputScheme::MohuZrm] {
            let cfg = DecodeConfig { input_scheme: scheme, enable_user_learning: true, ..DecodeConfig::default() };
            for target in ["甲丁", "乙丙"] {
                let mut s = Session::new(cfg.clone());
                let pre = type_str(&mut s, &engine, "aabb");
                select_text(&mut s, &engine, &pre, target);
            }
        }
        for (c, t, sc) in [("tt", "虎码短语", Some(InputScheme::Tiger)), ("mm", "魔虎短语", Some(InputScheme::MohuZrm)), ("/g", "全局斜杠", None), (";s", "全局分号", None)] {
            engine.upsert_custom_phrase(phrase_req(c, t, "", sc)).unwrap();
        }

        let sb = engine.user_store_summary();
        assert!(sb.personal_entity_count == 2 && sb.top_habits.iter().any(|h| h.raw_code == "bb" && h.surface == "丁") && sb.top_habits.iter().any(|h| h.raw_code == "mohu_zrm:bb" && h.surface == "丁"));

        assert!(engine.clear_user_habits_for_scheme(InputScheme::MohuZrm, true).unwrap() >= 3);
        let sm = engine.user_store_summary();
        let cm: Vec<&str> = sm.custom_phrases.iter().map(|p| p.code.as_str()).collect();
        assert!(sm.personal_entity_count == 1 && sm.top_habits.iter().all(|h| !h.raw_code.starts_with("mohu_zrm:")) && sm.top_habits.iter().any(|h| h.raw_code == "bb" && h.surface == "丁"));
        assert!(cm.contains(&"tt") && cm.contains(&"/g") && cm.contains(&";s") && !cm.contains(&"mohu_zrm:mm"));

        assert!(engine.clear_user_habits_for_scheme(InputScheme::Tiger, true).unwrap() >= 3);
        engine.flush_user_store();
        drop(engine);

        let reloaded = reopen();
        let sr = reloaded.user_store_summary();
        let cr: Vec<&str> = sr.custom_phrases.iter().map(|p| p.code.as_str()).collect();
        assert!(sr.top_habits.is_empty() && sr.personal_entity_count == 0 && cr.contains(&"/g") && cr.contains(&";s") && cr.iter().all(|c| c.starts_with('/') || c.starts_with(';')));

        // SQLite case-sensitive, literal-underscore prefix parity across reopen.
        for (c, t, sc) in [("mohu-zrm:test", "连字符虎码", Some(InputScheme::Tiger)), ("MOHU_ZRM:test", "大写虎码", Some(InputScheme::Tiger)), ("real", "真正魔虎", Some(InputScheme::MohuZrm))] {
            reloaded.upsert_custom_phrase(phrase_req(c, t, "", sc)).unwrap();
        }
        assert_eq!(reloaded.clear_user_habits_for_scheme(InputScheme::MohuZrm, true).unwrap(), 1);
        let check_codes = |e: &Engine| e.user_store_summary().custom_phrases.into_iter().map(|p| p.code).collect::<Vec<_>>();
        let mem_m = check_codes(&reloaded);
        assert!(mem_m.iter().any(|c| c == "mohu-zrm:test") && mem_m.iter().any(|c| c == "MOHU_ZRM:test") && !mem_m.iter().any(|c| c == "mohu_zrm:real"));
        reloaded.flush_user_store();
        drop(reloaded);

        let reopened_m = reopen();
        let disk_m = check_codes(&reopened_m);
        assert!(disk_m.iter().any(|c| c == "mohu-zrm:test") && disk_m.iter().any(|c| c == "MOHU_ZRM:test") && !disk_m.iter().any(|c| c == "mohu_zrm:real"));
        assert_eq!(reopened_m.clear_user_habits_for_scheme(InputScheme::Tiger, true).unwrap(), 2);
        let mem_t = check_codes(&reopened_m);
        assert!(!mem_t.iter().any(|c| c == "mohu-zrm:test" || c == "MOHU_ZRM:test"));
        reopened_m.flush_user_store();
        drop(reopened_m);

        let disk_t = check_codes(&reopen());
        assert!(!disk_t.iter().any(|c| c == "mohu-zrm:test" || c == "MOHU_ZRM:test"));
    }
}
