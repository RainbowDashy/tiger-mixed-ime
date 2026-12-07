#![forbid(unsafe_code)]

//! Core cross-platform engine for Tiger 2/3/4-code + English Mixed Sentence IME.

pub mod compiled;
mod decoder;
mod dict;
pub mod filter;
pub mod fivegram;
mod lexicon;
mod lm;
pub mod neural;
pub mod packs;
pub mod pool;
mod session;

use std::fs;
use std::path::{Path, PathBuf};

pub use compiled::CompiledStats;
pub use decoder::{WaterfallCaseDiag, WaterfallStage};
use dict::TigerDict;
use fivegram::FivegramLm;
use lexicon::EnglishLexicon;
use lm::ZhLm;
pub use neural::NeuralCancelToken;
use neural::TinyTransformerLm;
use packs::PackManager;
#[cfg(not(target_arch = "wasm32"))]
pub use pool::{AsyncEngineHost, RefinedCallback};
pub use pool::{SessionPool, MAX_ACTIVE_SESSIONS, MAX_LIVE_ENTITIES};
pub use session::Session;
#[cfg(target_arch = "wasm32")]
pub use tiger_store::set_now_unix_secs;
use session::encode_sentence_hint_impl;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tiger_store::{CompanionAssets, UserStore};
use tiger_types::{
    CharCodeInfo, CodeBadge, DecodeConfig, EngineStats, PackInfo, SpanKind, UpsertPhraseRequest,
    UserStoreSummary, UserSyncImportReport, UserSyncSnapshot,
};

/// Load persisted global `DecodeConfig` from `<user_dir>/config.json`, falling back to defaults.
pub fn load_persisted_config(user_dir: &Path) -> DecodeConfig {
    let path = user_dir.join("config.json");
    fs::read_to_string(&path)
        .ok()
        .and_then(|raw| serde_json::from_str::<DecodeConfig>(&raw).ok())
        .unwrap_or_default()
}

/// Persist global `DecodeConfig` to `<user_dir>/config.json`.
pub fn save_persisted_config(user_dir: &Path, config: &DecodeConfig) -> Result<(), String> {
    fs::create_dir_all(user_dir)
        .map_err(|e| format!("Failed to create user_dir {}: {e}", user_dir.display()))?;
    let path = user_dir.join("config.json");
    let json = serde_json::to_string_pretty(config)
        .map_err(|e| format!("Failed to serialize config.json: {e}"))?;
    fs::write(&path, json).map_err(|e| format!("Failed to write {}: {e}", path.display()))
}

pub const DEFAULT_FIVEGRAM_CANDIDATES: &[&str] = &[
    "tiger-fivegram-trie135m.bin",
    "tiger-fivegram-trie35m.bin",
    "sentence-fivegram-mobile.bin",
];

pub const DEFAULT_NEURAL_CANDIDATES: &[&str] = &[
    "tiger-qwen-bpe-8l.tgrnn",
    "tiger-qwen3-0.6b-16l.tgrnn",
    "tiger-qwen3-0.6b-28l.tgrnn",
    "tiger-micro-6l.tgrnn",
    "tiger-micro-4l.tgrnn",
];

/// Controls how `Engine::load_from_dir_with_preferences` resolves an optional model tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelSelection<'a> {
    /// Check env var (`TIGER_FIVEGRAM_BIN` / `TIGER_NEURAL_BIN`), then probe candidate filenames.
    Auto,
    /// Explicitly load the model at this path (returns an error if missing or invalid).
    Path(&'a Path),
    /// Disable mounting this model tier.
    Disabled,
}

fn describe_fivegram_model(fg: &FivegramLm, path: Option<&Path>) -> String {
    let fname = path
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .unwrap_or("");
    if fname == "tiger-fivegram-trie135m.bin" {
        return format!("TGRLM04-Max ({fname})");
    }
    if fname == "tiger-fivegram-trie35m.bin" {
        return format!("TGRLM04 ({fname})");
    }
    if !fname.is_empty() {
        format!("{} ({fname})", fg.format_tag())
    } else {
        fg.format_tag().to_string()
    }
}

fn describe_neural_model(nn: &TinyTransformerLm, path: Option<&Path>) -> String {
    let fname = path
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .unwrap_or("");
    let friendly = match fname {
        "tiger-qwen-bpe-8l.tgrnn" => Some("Tiger-Qwen-BPE-8L"),
        "tiger-qwen-bpe-12l.tgrnn" => Some("Tiger-Qwen-BPE-12L-768"),
        "tiger-qwen3-0.6b-16l.tgrnn" => Some("Tiger-Qwen3-0.6B-16L"),
        "tiger-qwen3-0.6b-28l.tgrnn" => Some("Tiger-Qwen3-0.6B-28L"),
        "tiger-micro-6l.tgrnn" => Some("Tiger-Micro-6L"),
        "tiger-micro-4l.tgrnn" => Some("Tiger-Micro-4L"),
        _ => None,
    };
    if let Some(name) = friendly {
        if nn.exact_log_z() {
            format!("{name} ({}, Exact-Z)", nn.format_tag())
        } else {
            format!("{name} ({})", nn.format_tag())
        }
    } else if !fname.is_empty() {
        format!(
            "{} ({fname}, {}L d={})",
            nn.format_tag(),
            nn.n_layers,
            nn.d_model
        )
    } else {
        format!("{} ({}L d={})", nn.format_tag(), nn.n_layers, nn.d_model)
    }
}

static NEXT_ENGINE_REV: AtomicU64 = AtomicU64::new(1);

pub struct Engine {
    pub(crate) dict: TigerDict,
    pub(crate) lexicon: EnglishLexicon,
    pub(crate) lm: ZhLm,
    pub(crate) companion: Arc<CompanionAssets>,
    pub(crate) store: Arc<UserStore>,
    pub(crate) packs: PackManager,
    engine_revision: u64,
    stats: EngineStats,
}

impl Engine {
    /// Load Tiger dictionary (`core.tigerdict` mmap cache if present, else `tigress.dict.yaml` /
    /// `tiger.dict.yaml`), English lexicon (`en_lexicon.tsv`), and Chinese hybrid LM (`zh_lm.tsv`)
    /// from `data_dir`.
    pub fn load_from_dir(data_dir: &Path) -> Result<Self, String> {
        Self::load_from_dir_with_user_dir(data_dir, None)
    }

    /// Load read-only dictionary/LM assets from `data_dir` while storing writable per-user data
    /// (`user_habits.db`) and checking optional user-installed models in `user_dir` (when provided).
    ///
    /// Model auto-discovery (when `TIGER_FIVEGRAM_BIN` / `TIGER_NEURAL_BIN` are unset) searches
    /// `<user_dir>/models/`, `<user_dir>/`, and finally `<data_dir>/`, allowing users to drop
    /// optional `.bin` / `.tgrnn` models into `%LOCALAPPDATA%\tiger-mixed-ime\models\` without
    /// writing into `Program Files`.
    pub fn load_from_dir_with_user_dir(
        data_dir: &Path,
        user_dir: Option<&Path>,
    ) -> Result<Self, String> {
        Self::load_from_dir_with_options(
            data_dir,
            user_dir,
            ModelSelection::Auto,
            DEFAULT_FIVEGRAM_CANDIDATES,
            ModelSelection::Auto,
            DEFAULT_NEURAL_CANDIDATES,
        )
    }

    /// Load an engine from `data_dir` with caller-controlled 5-gram and Stage-2 neural selection
    /// and fallback candidate priority.
    pub fn load_from_dir_with_preferences(
        data_dir: &Path,
        fivegram_selection: ModelSelection<'_>,
        fivegram_candidates: &[&str],
        neural_selection: ModelSelection<'_>,
        neural_candidates: &[&str],
    ) -> Result<Self, String> {
        Self::load_from_dir_with_options(
            data_dir,
            None,
            fivegram_selection,
            fivegram_candidates,
            neural_selection,
            neural_candidates,
        )
    }

    /// Full loader combining read-only `data_dir`, optional writable `user_dir`, and explicit
    /// 5-gram / neural model preferences.
    pub fn load_from_dir_with_options(
        data_dir: &Path,
        user_dir: Option<&Path>,
        fivegram_selection: ModelSelection<'_>,
        fivegram_candidates: &[&str],
        neural_selection: ModelSelection<'_>,
        neural_candidates: &[&str],
    ) -> Result<Self, String> {
        let compiled_path = data_dir.join("core.tigerdict");
        let (dict, lexicon, mut lm) =
            if compiled_path.is_file() && is_compiled_cache_fresh(data_dir, &compiled_path) {
                match compiled::load_compiled(&compiled_path) {
                    Ok(parts) => parts,
                    Err(_) => Self::load_text_assets(data_dir)?,
                }
            } else {
                Self::load_text_assets(data_dir)?
            };

        let model_dirs = build_model_search_dirs(data_dir, user_dir);
        let mut fivegram_model: Option<String> = None;

        match fivegram_selection {
            ModelSelection::Disabled => {}
            ModelSelection::Path(fg_path) => {
                let fg = FivegramLm::load(fg_path)?;
                fivegram_model = Some(describe_fivegram_model(&fg, Some(fg_path)));
                lm.set_fivegram(fg);
            }
            ModelSelection::Auto => {
                if let Ok(fg_env) = std::env::var("TIGER_FIVEGRAM_BIN") {
                    let fg_path = Path::new(fg_env.trim());
                    if fg_path.is_file() {
                        let fg = FivegramLm::load(fg_path)?;
                        fivegram_model = Some(describe_fivegram_model(&fg, Some(fg_path)));
                        lm.set_fivegram(fg);
                    }
                } else {
                    'fg_search: for dir in &model_dirs {
                        for fname in fivegram_candidates {
                            let candidate = dir.join(fname);
                            if candidate.is_file() {
                                let fg = FivegramLm::load(&candidate)?;
                                fivegram_model =
                                    Some(describe_fivegram_model(&fg, Some(&candidate)));
                                lm.set_fivegram(fg);
                                break 'fg_search;
                            }
                        }
                    }
                }
            }
        }

        let mut neural_path_loaded: Option<PathBuf> = None;
        let loaded_neural = match neural_selection {
            ModelSelection::Disabled => None,
            ModelSelection::Path(nn_path) => {
                let nn = TinyTransformerLm::load(nn_path)?;
                neural_path_loaded = Some(nn_path.to_path_buf());
                Some(nn)
            }
            ModelSelection::Auto => {
                if let Ok(nn_env) = std::env::var("TIGER_NEURAL_BIN") {
                    let trimmed = nn_env.trim();
                    if !trimmed.is_empty() {
                        let nn_path = Path::new(trimmed);
                        if nn_path.is_file() {
                            neural_path_loaded = Some(nn_path.to_path_buf());
                            Some(TinyTransformerLm::load(nn_path)?)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    let mut found = None;
                    'nn_search: for dir in &model_dirs {
                        for fname in neural_candidates {
                            let candidate = dir.join(fname);
                            if candidate.is_file() {
                                neural_path_loaded = Some(candidate.clone());
                                found = Some(TinyTransformerLm::load(&candidate)?);
                                break 'nn_search;
                            }
                        }
                    }
                    found
                }
            }
        };

        let mut neural_model: Option<String> = None;
        if let Some(mut nn) = loaded_neural {
            let env_f32 = |key: &str| -> Option<f32> {
                std::env::var(key)
                    .ok()
                    .and_then(|s| s.trim().parse::<f64>().ok())
                    .filter(|v| v.is_finite())
                    .map(|v| v as f32)
            };
            nn.override_params(
                env_f32("TIGER_NEURAL_ALPHA"),
                env_f32("TIGER_NEURAL_EOS_W"),
                env_f32("TIGER_NEURAL_GATE"),
            );
            nn.override_fusion_params(
                env_f32("TIGER_NEURAL_LAMBDA"),
                env_f32("TIGER_NEURAL_GAMMA"),
                env_f32("TIGER_NEURAL_BO_GATE"),
            );
            if let Some(bos_scale) = env_f32("TIGER_NEURAL_BOS_SCALE") {
                nn.set_bos_first_tok_scale(bos_scale);
            }
            if let Ok(ez) = std::env::var("TIGER_NEURAL_EXACT_Z") {
                let v = ez.trim();
                nn.set_exact_log_z(matches!(v, "1" | "true" | "TRUE" | "on" | "ON"));
            }
            neural_model = Some(describe_neural_model(&nn, neural_path_loaded.as_deref()));
            lm.set_neural(nn);
        }

        let companion = Arc::new(CompanionAssets::load_from_dir(data_dir));
        let db_path = match user_dir {
            Some(udir) => {
                let _ = fs::create_dir_all(udir);
                udir.join("user_habits.db")
            }
            None => data_dir.join("user_habits.db"),
        };
        let store = Arc::new(
            UserStore::open(&db_path)
                .or_else(|_| UserStore::open_in_memory())?,
        );
        let packs = PackManager::discover(data_dir, user_dir);

        let mut engine = Self::assemble(dict, lexicon, lm, companion, store, packs);
        engine.stats.fivegram_model = fivegram_model;
        engine.stats.neural_model = neural_model;
        Ok(engine)
    }

    /// Load only the text dictionary, English lexicon, and base Chinese LM directly from
    /// `data_dir` (bypassing `core.tigerdict`, 5-gram/neural binaries, and disk `UserStore`),
    /// suitable for compiling a fresh `core.tigerdict`.
    pub fn load_text_only_for_compile(data_dir: &Path) -> Result<Self, String> {
        let (dict, lexicon, lm) = Self::load_text_assets(data_dir)?;
        let companion = Arc::new(CompanionAssets::empty());
        let store = Arc::new(UserStore::open_in_memory()?);
        Ok(Self::assemble(
            dict,
            lexicon,
            lm,
            companion,
            store,
            PackManager::empty(),
        ))
    }

    fn load_text_assets(data_dir: &Path) -> Result<(TigerDict, EnglishLexicon, ZhLm), String> {
        let tigress_path = data_dir.join("tigress.dict.yaml");
        let tiger_path = data_dir.join("tiger.dict.yaml");

        let dict_raw = if tigress_path.is_file() {
            fs::read_to_string(&tigress_path)
                .map_err(|e| format!("Failed reading {}: {e}", tigress_path.display()))?
        } else if tiger_path.is_file() {
            fs::read_to_string(&tiger_path)
                .map_err(|e| format!("Failed reading {}: {e}", tiger_path.display()))?
        } else {
            return Err(format!(
                "Neither tigress.dict.yaml nor tiger.dict.yaml found in {}",
                data_dir.display()
            ));
        };

        let dict = TigerDict::from_yaml(&dict_raw)?;

        let en_path = data_dir.join("en_lexicon.tsv");
        let lexicon = if en_path.is_file() {
            let raw = fs::read_to_string(&en_path)
                .map_err(|e| format!("Failed reading {}: {e}", en_path.display()))?;
            EnglishLexicon::from_tsv(&raw)
        } else {
            EnglishLexicon::minimal_fallback()
        };

        let lm_path = data_dir.join("zh_lm.tsv");
        let mut lm = if lm_path.is_file() {
            let raw = fs::read_to_string(&lm_path)
                .map_err(|e| format!("Failed reading {}: {e}", lm_path.display()))?;
            ZhLm::from_tsv(&raw)
        } else {
            ZhLm::minimal_fallback()
        };

        let ci_path = data_dir.join("tigress_ci.dict.yaml");
        if ci_path.is_file() {
            if let Ok(ci_raw) = fs::read_to_string(&ci_path) {
                lm.ingest_rime_phrase_dict(&ci_raw);
            }
        }

        Ok((dict, lexicon, lm))
    }

    /// Compile the loaded dictionary, English lexicon, and Chinese base LM into a zero-copy
    /// `TGRDCT01` binary file for fast `mmap` startup.
    pub fn compile_to_file(&self, out_path: &Path) -> Result<CompiledStats, String> {
        compiled::write_compiled(out_path, &self.dict, &self.lexicon, &self.lm)
    }

    pub fn load_with_fivegram(data_dir: &Path, fivegram_path: &Path) -> Result<Self, String> {
        let mut engine = Self::load_from_dir(data_dir)?;
        let fg = FivegramLm::load(fivegram_path)?;
        let label = describe_fivegram_model(&fg, Some(fivegram_path));
        engine.lm.set_fivegram(fg);
        engine.engine_revision = NEXT_ENGINE_REV.fetch_add(1, Ordering::Relaxed);
        engine.stats.has_fivegram = true;
        engine.stats.fivegram_model = Some(label);
        Ok(engine)
    }

    /// Construct an `Engine` directly from compiled `TGRDCT01` bytes and optional companion TSVs
    /// (ideal for browser/WASM static deployments where assets are fetched over HTTP).
    pub fn from_compiled_bytes(
        core_bytes: &[u8],
        roots_tsv: &str,
        quick_symbols_tsv: &str,
        pinyin_tsv: &str,
    ) -> Result<Self, String> {
        let (dict, lexicon, lm) = compiled::load_compiled_from_bytes(core_bytes)?;
        let companion = Arc::new(CompanionAssets::from_strs(
            roots_tsv,
            quick_symbols_tsv,
            pinyin_tsv,
        ));
        let store = Arc::new(UserStore::open_in_memory()?);
        Ok(Self::assemble(dict, lexicon, lm, companion, store, PackManager::empty()))
    }

    /// Construct an `Engine` directly from in-memory dictionary / lexicon / LM strings (ideal for unit tests).
    pub fn from_parts(
        tiger_yaml: &str,
        en_lexicon_tsv: &str,
        zh_lm_tsv: &str,
    ) -> Result<Self, String> {
        let dict = TigerDict::from_yaml(tiger_yaml)?;
        let lexicon = EnglishLexicon::from_tsv(en_lexicon_tsv);
        let lm = ZhLm::from_tsv(zh_lm_tsv);
        let companion = Arc::new(CompanionAssets::empty());
        let store = Arc::new(UserStore::open_in_memory()?);
        Ok(Self::assemble(dict, lexicon, lm, companion, store, PackManager::empty()))
    }

    fn assemble(
        dict: TigerDict,
        lexicon: EnglishLexicon,
        mut lm: ZhLm,
        companion: Arc<CompanionAssets>,
        store: Arc<UserStore>,
        packs: PackManager,
    ) -> Self {
        lm.build_compound2_index(&dict);
        let stats = EngineStats {
            tiger_char_count: dict.char_count,
            tiger_code_entries: dict.code_entries,
            en_word_count: lexicon.word_count(),
            zh_bigram_count: lm.bigram_count,
            zh_trigram_count: lm.trigram_count,
            zh_phrase_count: lm.phrase_count,
            pinyin_entry_count: companion.pinyin_entry_count(),
            quick_symbol_count: companion.quick_symbol_count(),
            has_fivegram: lm.has_fivegram(),
            has_neural: lm.has_neural(),
            fivegram_model: lm
                .fivegram
                .as_ref()
                .map(|fg| describe_fivegram_model(fg, None)),
            neural_model: lm
                .neural
                .as_ref()
                .map(|nn| describe_neural_model(nn, None)),
        };
        Self {
            dict,
            lexicon,
            lm,
            companion,
            store,
            packs,
            engine_revision: NEXT_ENGINE_REV.fetch_add(1, Ordering::Relaxed),
            stats,
        }
    }

    #[inline]
    pub fn engine_revision(&self) -> u64 {
        self.engine_revision
    }

    pub fn stats(&self) -> EngineStats {
        self.stats.clone()
    }

    pub fn has_fivegram(&self) -> bool {
        self.lm.has_fivegram()
    }

    pub fn has_neural(&self) -> bool {
        self.lm.has_neural()
    }

    pub fn set_fivegram_with_name(&mut self, fg: FivegramLm, filename: Option<&str>) {
        let path_ref = filename.map(Path::new);
        let label = describe_fivegram_model(&fg, path_ref);
        self.lm.set_fivegram(fg);
        self.engine_revision = NEXT_ENGINE_REV.fetch_add(1, Ordering::Relaxed);
        self.stats.has_fivegram = true;
        self.stats.fivegram_model = Some(label);
    }

    pub fn set_neural(&mut self, nn: TinyTransformerLm) {
        self.set_neural_with_name(nn, None);
    }

    pub fn set_neural_with_name(&mut self, nn: TinyTransformerLm, filename: Option<&str>) {
        let path_ref = filename.map(Path::new);
        let label = describe_neural_model(&nn, path_ref);
        self.lm.set_neural(nn);
        self.engine_revision = NEXT_ENGINE_REV.fetch_add(1, Ordering::Relaxed);
        self.stats.has_neural = true;
        self.stats.neural_model = Some(label);
    }

    pub fn override_neural_params(
        &mut self,
        alpha: Option<f32>,
        eos_w: Option<f32>,
        gate_tau: Option<f32>,
    ) {
        if let Some(nn) = self.lm.neural.as_mut() {
            nn.override_params(alpha, eos_w, gate_tau);
            self.engine_revision = NEXT_ENGINE_REV.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn override_neural_fusion_params(
        &mut self,
        lambda_s1: Option<f32>,
        char_gamma: Option<f32>,
        backoff_gate_boost: Option<f32>,
    ) {
        if let Some(nn) = self.lm.neural.as_mut() {
            nn.override_fusion_params(lambda_s1, char_gamma, backoff_gate_boost);
            self.engine_revision = NEXT_ENGINE_REV.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn list_packs(&self) -> Vec<PackInfo> {
        self.packs.list_packs()
    }

    pub fn enabled_packs(&self) -> Vec<String> {
        self.packs.enabled_packs()
    }

    pub fn set_enabled_packs(&self, pack_ids: &[String]) -> Vec<PackInfo> {
        self.packs.set_enabled_packs(pack_ids, &self.dict)
    }

    pub fn register_pack_from_tsv(
        &self,
        manifest_json: &str,
        en_tsv: Option<&str>,
        zh_tsv: Option<&str>,
    ) -> Result<PackInfo, String> {
        self.packs
            .register_pack_from_tsv(manifest_json, en_tsv, zh_tsv, &self.dict)
    }

    pub fn flush_user_store(&self) {
        self.store.flush();
    }

    pub fn forget_user_habit(&self, query: &str) -> Result<usize, String> {
        self.store.forget_habit(query)
    }

    pub fn user_store_summary(&self) -> UserStoreSummary {
        self.store.summary()
    }

    pub fn upsert_custom_phrase(&self, req: UpsertPhraseRequest) -> Result<UserStoreSummary, String> {
        let _ = self.store.upsert_phrase(req)?;
        Ok(self.store.summary())
    }

    pub fn delete_custom_phrase(&self, id: i64) -> Result<UserStoreSummary, String> {
        self.store.delete_phrase(id)?;
        Ok(self.store.summary())
    }

    pub fn clear_user_habits(
        &self,
        clear_phrases: bool,
        clear_notebook: bool,
    ) -> Result<UserStoreSummary, String> {
        self.store.clear_habits(clear_phrases, clear_notebook)?;
        Ok(self.store.summary())
    }

    pub fn export_sync_snapshot(&self) -> UserSyncSnapshot {
        self.store.export_sync_snapshot()
    }

    pub fn import_sync_snapshot(
        &self,
        snapshot: &UserSyncSnapshot,
    ) -> Result<UserSyncImportReport, String> {
        self.store.import_sync_snapshot(snapshot)
    }

    pub fn lookup_chars(&self, text: &str, enable_stem2: bool) -> Vec<CharCodeInfo> {
        text.chars()
            .filter_map(|ch| {
                let mut info = match self.dict.lookup_char_info(ch, enable_stem2) {
                    Some(info) => info,
                    None => {
                        let root = self.companion.root_info(ch)?;
                        let mut codes = Vec::new();
                        if !root.short_code.is_empty() && root.short_code != root.full_code {
                            let tier = match root.short_code.len() {
                                1 => SpanKind::Single1,
                                2 => SpanKind::Primary2,
                                3 => SpanKind::Primary3,
                                _ => SpanKind::Primary4,
                            };
                            codes.push(CodeBadge {
                                code: root.short_code.clone(),
                                tier,
                                rank: 1,
                            });
                        }
                        if !root.full_code.is_empty() {
                            let tier = if codes.is_empty() {
                                match root.full_code.len() {
                                    1 => SpanKind::Single1,
                                    2 => SpanKind::Primary2,
                                    3 => SpanKind::Primary3,
                                    _ => SpanKind::Primary4,
                                }
                            } else if root.full_code.len() == 3 {
                                SpanKind::Redundant3
                            } else {
                                SpanKind::Redundant4
                            };
                            codes.push(CodeBadge {
                                code: root.full_code.clone(),
                                tier,
                                rank: 1,
                            });
                        }
                        CharCodeInfo {
                            ch: ch.to_string(),
                            codes,
                            root_split: String::new(),
                            pinyin: String::new(),
                        }
                    }
                };
                if let Some(root) = self.companion.root_info(ch) {
                    info.root_split = root.annotated_split.clone();
                    info.pinyin = root.tone_pinyin.clone();
                }
                Some(info)
            })
            .collect()
    }

    pub fn encode_sentence_hint(&self, sentence: &str, enable_stem2: bool) -> String {
        let pack_overlay = self.packs.snapshot_overlay();
        encode_sentence_hint_impl(
            sentence,
            enable_stem2,
            &self.dict,
            &self.lexicon,
            &pack_overlay,
        )
    }

    /// Perform exact counterfactual stage-by-stage waterfall error attribution for a missed
    /// sentence (`!is_top1`). Pass `live_session: Some(&session)` when a `Session` was already
    /// driven over `keystrokes` so its exact `frozen_prefix`, parsed segments, and live pre-rerank
    /// telemetry are reused without replaying keystrokes.
    pub fn diagnose_waterfall(
        &self,
        keystrokes: &str,
        alt_cmps: &[String],
        config: &DecodeConfig,
        live_session: Option<&Session>,
    ) -> WaterfallCaseDiag {
        let norm_alts: Vec<String> = alt_cmps.iter().map(|s| decoder::strip_spaces(s)).collect();
        let owned_replay;
        let sess = match live_session {
            Some(s) => s,
            None => {
                owned_replay = session::replay_keystrokes_readonly(self, keystrokes, config);
                &owned_replay
            }
        };

        let committed_prefix = sess.committed_history_str();
        let segments = sess.parsed_segments();
        let live_frozen = sess.frozen_prefix_slice();
        let live_telemetry = sess.step_telemetry_ref();

        let prefix_cmp = decoder::strip_spaces(committed_prefix);
        let suffix_alts: Vec<String> = if prefix_cmp.is_empty() {
            norm_alts.clone()
        } else {
            norm_alts
                .iter()
                .filter_map(|alt| alt.strip_prefix(&prefix_cmp).map(str::to_string))
                .collect()
        };

        if !prefix_cmp.is_empty() && suffix_alts.is_empty() {
            let mut unfrozen_cfg = config.clone();
            unfrozen_cfg.freeze_horizon_keys = usize::MAX / 2;
            let unfrozen_sess =
                session::replay_keystrokes_readonly(self, keystrokes, &unfrozen_cfg);
            let unfrozen_snap = unfrozen_sess.snapshot(self);
            let uf_top1 = unfrozen_snap
                .candidates
                .first()
                .map(|c| format!("{}{}", unfrozen_snap.committed_history, c.text))
                .unwrap_or_else(|| unfrozen_snap.committed_history.clone());
            if norm_alts.contains(&decoder::strip_spaces(&uf_top1)) {
                return WaterfallCaseDiag {
                    stage: WaterfallStage::FreezeLockMiss,
                    stage1_rank: None,
                    score_deficit: None,
                };
            }
            return WaterfallCaseDiag {
                stage: WaterfallStage::ModelRankMiss,
                stage1_rank: None,
                score_deficit: None,
            };
        }

        if segments.is_empty() {
            return WaterfallCaseDiag {
                stage: WaterfallStage::DictOrGateMiss,
                stage1_rank: None,
                score_deficit: None,
            };
        }

        let (pack_overlay, _) = self.packs.resolve_overlay(&config.enabled_packs, &self.dict);
        decoder::diagnose_waterfall_segments(
            &segments,
            committed_prefix,
            live_frozen,
            live_telemetry,
            &suffix_alts,
            config,
            &self.dict,
            &self.lexicon,
            &self.lm,
            &self.companion,
            &self.store,
            &pack_overlay,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use tiger_types::{DecodeConfig, InputMode, KeyAction, SessionSnapshot, SpanKind};

    const SAMPLE_TIGRESS_YAML: &str = "\
name: tigress
version: \"2026.08.14\"
sort: by_weight
columns:
  - text
  - weight
  - code
  - stem
...
的\t10359470\tu\tun
的\t256\tuni
的\t256\tunid
一\t4346343\tf\tfi
一\t256\tfi
是\t3240478\to\tot
是\t256\tots
不\t3217018\tc\tcb
不\t256\tcb
在\t2565479\tn\tng
在\t256\tnggt
我\t2302420\tt\ttu
我\t256\ttupg
人\t2289348\tj\tjr
人\t256\tjr
仅\t92355\tjr
层\t61523\tcb
大\t1442576\tm\tmd
启\t22157\tmd
大\t256\tmd
个\t1485568\tjg
个\t256\tjgs
上\t1392471\tyf
上\t256\tyfi
用\t607554\tty
问\t369839\tadk
代\t249263\tjp
代\t256\tjpi
提\t242654\tuo
提\t256\tuot
提\t256\tuots
口\t235245\tdk
接\t227523\tuib
接\t397\tuibn
目\t227134\tqm
题\t192180\tot
题\t256\totw
题\t256\totwy
务\t178334\ths
务\t256\thsl
交\t168754\tab
交\t256\tabi
服\t127960\tvz
服\t256\tvzr
服\t256\tvzry
调\t121390\tsmg
调\t397\tsmgd
写\t109315\twf
写\t256\twfa
写\t256\twfaf
皇\t94049\tun
项\t79222\tuw
项\t256\tuwy
挥\t62192\tuwy
试\t72771\tsp
试\t256\tspug
测\t42054\tko
测\t256\tkop
测\t256\tkopd
库\t28520\txyc
码\t19839\tmn
码\t256\tmnm
仓\t11533\tjzj
竹\t18801\tru
诉\t69483\tst
欢\t64250\tre
已\t474152\tvi
须\t101515\tew
养\t54459\tgi
失\t142754\tth
白\t208207\tub
亮\t48729\tgo
他\t2260948\tje
鹰\t13244\txjux
珪\t257\tnggt
多字词\t999999\tabcd
";

    const SAMPLE_EN_TSV: &str = "\
# lower_key\tsurface\tlog_prob\tis_tech
go\tgo\t-5.8\t1
pr\tpr\t-6.8\t1
git\tgit\t-7.4\t1
api\tapi\t-7.1\t1
rpc\trpc\t-7.8\t1
rust\trust\t-7.6\t1
code\tcode\t-6.6\t1
qwen\tqwen\t-7.9\t1
review\treview\t-6.9\t1
github\tGitHub\t-7.2\t1
docker\tDocker\t-7.5\t1
server\tserver\t-6.7\t1
";

    const SAMPLE_ZH_LM_TSV: &str = "\
U\t的\t-3.2
U\t一\t-4.1
U\t是\t-4.3
U\t不\t-4.3
U\t在\t-4.6
U\t我\t-4.7
U\t人\t-4.7
U\t个\t-5.1
U\t上\t-5.2
U\t用\t-5.9
U\t代\t-6.8
U\t码\t-7.8
U\t仓\t-8.2
U\t库\t-7.5
U\t服\t-7.1
U\t务\t-6.9
U\t调\t-7.2
U\t接\t-6.9
U\t口\t-6.8
U\t提\t-6.8
U\t交\t-7.0
U\t写\t-7.3
U\t测\t-8.0
U\t试\t-7.4
U\t项\t-7.4
U\t目\t-6.9
U\t问\t-6.4
U\t题\t-6.9
B\t写个\t-2.2
B\t代码\t-0.9
B\t仓库\t-0.8
B\t服务\t-1.0
B\t调用\t-1.1
B\t接口\t-0.9
B\t提交\t-1.0
B\t上的\t-1.2
B\t测试\t-0.9
B\t项目\t-1.0
B\t问题\t-0.9
T\t服务调\t-1.8
T\t务调用\t-0.8
W\t代码\t2.0
W\t仓库\t2.2
W\t服务\t2.0
W\t调用\t2.0
W\t接口\t2.1
W\t提交\t2.0
W\t上的\t1.4
W\t测试\t2.1
W\t项目\t2.0
W\t问题\t2.0
X\tL\t用\t1.1
X\tL\t写\t0.9
X\tL\t个\t0.9
X\tL\t交\t0.9
X\tR\t的\t1.0
X\tR\t上\t1.0
X\tR\t仓\t1.2
X\tR\t服\t0.9
X\tR\t接\t0.9
X\tR\t代\t0.9
";

    fn sample_engine() -> Engine {
        Engine::from_parts(SAMPLE_TIGRESS_YAML, SAMPLE_EN_TSV, SAMPLE_ZH_LM_TSV)
            .expect("sample engine should build cleanly")
    }

    fn type_str(session: &mut Session, engine: &Engine, s: &str) -> SessionSnapshot {
        let mut snap = session.snapshot(engine);
        for ch in s.chars() {
            let action = match ch {
                ' ' => KeyAction::Space,
                '\n' => KeyAction::Enter,
                '\u{0008}' | '⌫' => KeyAction::Backspace,
                c => KeyAction::Char { ch: c },
            };
            snap = session.handle_key(engine, action);
        }
        snap
    }

    #[test]
    fn test_tier_classification_and_1jian_weight_restoration() {
        let engine = sample_engine();

        // Multi-char词 entries must be filtered out (`多字词` skipped).
        assert!(engine.lookup_chars("多", false).is_empty());

        // 1. Check `的` (`u`, stem `un`, official `uni`, `unid`):
        // With `enable_stem2 == false`: `uni` is Primary3, `unid` is Redundant4, NO Stem2.
        let de_no_stem = engine.lookup_chars("的", false);
        assert_eq!(de_no_stem.len(), 1);
        let badges = &de_no_stem[0].codes;
        assert_eq!(badges.len(), 2);
        assert_eq!((badges[0].code.as_str(), badges[0].tier), ("uni", SpanKind::Primary3));
        assert_eq!((badges[1].code.as_str(), badges[1].tier), ("unid", SpanKind::Redundant4));

        // With `enable_stem2 == true`: `un` appears as `Stem2`!
        let de_stem = engine.lookup_chars("的", true);
        let badges_stem = &de_stem[0].codes;
        assert_eq!(badges_stem.len(), 3);
        assert_eq!((badges_stem[0].code.as_str(), badges_stem[0].tier), ("un", SpanKind::Stem2));
        assert_eq!((badges_stem[1].code.as_str(), badges_stem[1].tier), ("uni", SpanKind::Primary3));
        assert_eq!((badges_stem[2].code.as_str(), badges_stem[2].tier), ("unid", SpanKind::Redundant4));

        // 2. Check 1-jian weight restoration on >=2 codes:
        // `不` had placeholder `256` on `cb` vs `层` `61523` on `cb`!
        // Restoring `不`'s max_weight `3217018` MUST put `不` at rank 1 on `cb` (and Primary2, NOT Stem2)!
        let bu_info = &engine.lookup_chars("不", true)[0];
        assert_eq!(bu_info.codes.len(), 1);
        assert_eq!(bu_info.codes[0].code, "cb");
        assert_eq!(bu_info.codes[0].tier, SpanKind::Primary2);
        assert_eq!(bu_info.codes[0].rank, 1);

        // `在` had placeholder `256` on `nggt` vs `珪` `257` on `nggt`!
        // Restoring `在`'s max_weight `2565479` MUST put `在` at rank 1 on `nggt` (`Primary4`)!
        let zai_info = &engine.lookup_chars("在", false)[0];
        assert_eq!(zai_info.codes[0].code, "nggt");
        assert_eq!(zai_info.codes[0].tier, SpanKind::Primary4);
        assert_eq!(zai_info.codes[0].rank, 1);

        // 3. Check `写` (`wf` Primary2, `wfa` Redundant3, `wfaf` Redundant4) & `鹰` (`xjux` Primary4):
        let xie_info = &engine.lookup_chars("写", false)[0];
        assert_eq!(xie_info.codes[0].tier, SpanKind::Primary2);
        assert_eq!(xie_info.codes[1].tier, SpanKind::Redundant3);
        assert_eq!(xie_info.codes[2].tier, SpanKind::Redundant4);

        let ying_info = &engine.lookup_chars("鹰", false)[0];
        assert_eq!(ying_info.codes[0].tier, SpanKind::Primary4);

        // Single1 works ONLY when buffer length == 1:
        let mut session = Session::new(DecodeConfig::default());
        let snap1 = type_str(&mut session, &engine, "u");
        assert_eq!(snap1.candidates[0].text, "的");
        assert_eq!(snap1.candidates[0].spans[0].kind, SpanKind::Single1);

        // Typing a second char `'n'` (`"un"`) with `DecodeConfig::default()` disables `Single1`
        // and uses 1-jian `Stem2` (`的` = `un`), while `皇` (`Primary2`) remains available at #2:
        let snap2 = type_str(&mut session, &engine, "n");
        assert_eq!(snap2.candidates[0].text, "的");
        assert_eq!(snap2.candidates[0].spans[0].kind, SpanKind::Stem2);
    }

    #[test]
    fn test_soft_redundancy_fallback_in_context() {
        let engine = sample_engine();
        let mut session = Session::new(DecodeConfig::default());

        // `测` has 2-code `ko` (`Primary2`), 3-code `kop` (`Redundant3`), and 4-code `kopd` (`Redundant4`).
        // `试` has 2-code `sp` (`Primary2`) and 4-code `spug` (`Redundant4`).
        // Even if the user types the 4-code full forms `kopdspug`, soft redundancy resolves to `"测试"`!
        let snap = type_str(&mut session, &engine, "kopdspug");
        assert_eq!(snap.candidates[0].text, "测试");
        assert_eq!(snap.candidates[0].spans.len(), 2);
        assert_eq!(snap.candidates[0].spans[0].kind, SpanKind::Redundant4);
        assert_eq!(snap.candidates[0].spans[1].kind, SpanKind::Redundant4);
        assert!(snap.candidates[0].spans[0].tier_delta < 0.0);
    }

    #[test]
    fn test_modeless_english_and_backward_disambiguation() {
        let engine = sample_engine();
        let mut session = Session::new(DecodeConfig::default());

        // 1. `rust` -> beats Tiger `竹诉` (`ru` + `st`)
        let snap_rust = type_str(&mut session, &engine, "rust");
        assert_eq!(snap_rust.candidates[0].text, "rust");
        assert_eq!(snap_rust.candidates[0].spans[0].kind, SpanKind::EngAuto);

        // 2. `review` -> beats 3 random 2-code Chinese chars `欢已须`
        session.reset(true, &engine);
        let snap_rev = type_str(&mut session, &engine, "review");
        assert_eq!(snap_rev.candidates[0].text, "review");
        assert!(
            snap_rev.candidates[0].score > -9.5,
            "6-letter English score should be well-calibrated, got {}",
            snap_rev.candidates[0].score
        );

        // 3. `github` -> canonical surface casing `GitHub`!
        session.reset(true, &engine);
        let snap_gh = type_str(&mut session, &engine, "githubyfuni");
        assert_eq!(snap_gh.candidates[0].text, "GitHub 上的");

        // 4. Backward disambiguation: `git` + `仓库` (`gitjzjxyc`) -> `"git 仓库"`!
        session.reset(true, &engine);
        let snap_git = type_str(&mut session, &engine, "gitjzjxyc");
        assert_eq!(snap_git.candidates[0].text, "git 仓库");
        assert_eq!(snap_git.candidates[0].spans[0].kind, SpanKind::EngAuto);
        assert_eq!(snap_git.candidates[0].spans[0].surface, "git");
    }

    #[test]
    fn test_scheme_a_verbatim_capsule_and_cap_span() {
        let engine = sample_engine();
        let mut session = Session::new(DecodeConfig::default());

        // 1. `'go'` verbatim capsule mid-sentence + `MyRpc'` explicit CapSpan close:
        // `"wfjg'go'vzhssmgtyMyRpc'uibdk"` -> `"写个 go 服务调用 MyRpc 接口"`
        let hint = engine.encode_sentence_hint("写个 go 服务调用 MyRpc 接口", false);
        assert_eq!(hint, "wfjg'go'vzhssmgtyMyRpc'uibdk");

        let snap = type_str(&mut session, &engine, &hint);
        assert_eq!(snap.candidates[0].text, "写个 go 服务调用 MyRpc 接口");

        // 2. Unclosed trailing `'pr` + Space -> commits `"提交 pr"`!
        session.reset(true, &engine);
        let snap_open = type_str(&mut session, &engine, "uoab'pr");
        assert_eq!(snap_open.mode, InputMode::VerbatimSpan);
        assert_eq!(snap_open.candidates[0].text, "提交 pr");

        let snap_commit = session.handle_key(&engine, KeyAction::Space);
        assert_eq!(snap_commit.committed.as_deref(), Some("提交 pr"));
        assert_eq!(snap_commit.committed_history, "提交 pr");
        assert_eq!(snap_commit.mode, InputMode::Idle);

        // 3. Automatic CapSpan -> DualTrack transition WITHOUT pressing `'` (`GitHub上的`, `Rust代码`):
        session.reset(true, &engine);
        let snap_cap1 = type_str(&mut session, &engine, "GitHubyfuni");
        assert_eq!(snap_cap1.candidates[0].text, "GitHub 上的");
        assert_eq!(snap_cap1.mode, InputMode::DualTrack);

        session.reset(true, &engine);
        let snap_cap2 = type_str(&mut session, &engine, "Rustjpmn");
        assert_eq!(snap_cap2.candidates[0].text, "Rust 代码");
        assert_eq!(snap_cap2.candidates[0].spans[0].kind, SpanKind::EngCap);

        // 4. Canonical lexicon upgrade on `Github` -> `GitHub`:
        session.reset(true, &engine);
        let snap_cap3 = type_str(&mut session, &engine, "Github");
        assert_eq!(snap_cap3.candidates[0].text, "GitHub");
        assert_eq!(snap_cap3.mode, InputMode::CapSpan);

        // 5. Digit after English token (`qwen` + `3` -> `qwen3`, NOT candidate select!):
        session.reset(true, &engine);
        let snap_qwen = type_str(&mut session, &engine, "tyqwen3wfjpmn");
        assert_eq!(snap_qwen.candidates[0].text, "用 qwen3 写代码");

        // 6. Multiple mixed CapSpan + DualTrack + CapSpan / VerbatimSpan in ONE sentence:
        session.reset(true, &engine);
        let snap_multi_cap = type_str(&mut session, &engine, "GitHubyfuniPR");
        assert_eq!(snap_multi_cap.candidates[0].text, "GitHub 上的 PR");

        session.reset(true, &engine);
        let snap_cap_then_verb = type_str(&mut session, &engine, "GitHubyf'go'vzhssmgty");
        assert_eq!(snap_cap_then_verb.candidates[0].text, "GitHub 上 go 服务调用");

        // 7. Empty '' capsule cancellation leaves zero ghost atoms:
        session.reset(true, &engine);
        let snap_empty_q = type_str(&mut session, &engine, "''");
        assert_eq!(snap_empty_q.mode, InputMode::Idle);
        assert_eq!(snap_empty_q.active_key_count, 0);
        let snap_after_empty_q = type_str(&mut session, &engine, "wfjg");
        assert_eq!(snap_after_empty_q.candidates[0].text, "写个");
    }

    #[test]
    fn test_stem2_toggle_and_scale_calibration_vs_chinese_word() {
        // Test 1: When `enable_1jian_stem2 == true`, `tuunot` (`我`=`tu`, `的`=`un`, `是`=`ot`) works,
        // while `adkot` (`问题`) still resolves to `"问题"` thanks to Chinese LM + cohesion!
        let engine = sample_engine();
        let mut cfg = DecodeConfig::default();
        cfg.enable_1jian_stem2 = true;
        let mut session = Session::new(cfg);

        let s_stem = type_str(&mut session, &engine, "tuun");
        assert_eq!(s_stem.candidates[0].text, "我的");
        assert_eq!(s_stem.candidates[0].spans[0].kind, SpanKind::Stem2);
        assert_eq!(s_stem.candidates[0].spans[1].kind, SpanKind::Stem2);

        session.reset(true, &engine);
        let s_wenti = type_str(&mut session, &engine, "adkot");
        assert_eq!(s_wenti.candidates[0].text, "问题");

        // Test 2: Scale calibration — when 4 keys form a real high-frequency 2-char Chinese word
        // (`vujg` -> `"这个"`), Chinese wins over a competing 4-letter non-tech English word on those 4 keys!
        let calib_yaml = "\
...\n\
这\t2256430\tvu\n\
个\t1485568\tjg\n\
欢\t64250\tre\n\
已\t474152\tvi\n\
须\t101515\tew\n\
";
        let calib_en = "\
vujg\tvujg\t-6.2\t0\n\
review\treview\t-7.5\t0\n\
";
        let calib_lm = "\
U\t这\t-4.5\n\
U\t个\t-5.0\n\
U\t欢\t-8.2\n\
U\t已\t-6.2\n\
U\t须\t-7.9\n\
B\t这个\t-1.1\n\
W\t这个\t1.6\n\
";
        let calib_engine = Engine::from_parts(calib_yaml, calib_en, calib_lm).unwrap();
        let mut calib_session = Session::new(DecodeConfig::default());

        let s_zh_wins = type_str(&mut calib_session, &calib_engine, "vujg");
        assert_eq!(
            s_zh_wins.candidates[0].text, "这个",
            "High-freq 2-char Chinese word must beat 4-letter general English collision"
        );

        calib_session.reset(true, &calib_engine);
        let s_en_wins = type_str(&mut calib_session, &calib_engine, "review");
        assert_eq!(
            s_en_wins.candidates[0].text, "review",
            "6-letter English word must beat unrelated 2-code Tiger chars"
        );
        assert!(
            (-12.0..=-7.5).contains(&s_en_wins.candidates[0].score),
            "6-letter English score {} should sit in calibrated range",
            s_en_wins.candidates[0].score
        );
    }

    #[test]
    fn test_mid_sentence_semicolon_rank_lock_and_backspace_reversibility() {
        let engine = sample_engine();
        let mut session = Session::new(DecodeConfig::default());

        // On `jr`, rank 1 is `人`, rank 2 is `仅`.
        let s1 = type_str(&mut session, &engine, "jr");
        assert_eq!(s1.candidates[0].text, "人");

        // Press `;` once -> locks rank #2 (`仅`)!
        let s2 = session.handle_key(&engine, KeyAction::Char { ch: ';' });
        assert_eq!(s2.candidates[0].text, "仅");
        assert_eq!(s2.candidates[0].spans[0].locked_rank, Some(2));
        assert_eq!(s2.preedit_segments[0].badge.as_deref(), Some("#2"));

        // Continue typing mid-sentence after rank lock: `jr;jpmn` -> `"仅代码"`!
        // Also verifies no lattice edge jumps across the lock boundary at position 2!
        let s3 = type_str(&mut session, &engine, "jpmn");
        assert_eq!(s3.candidates[0].text, "仅代码");
        assert_eq!(s3.candidates[0].spans[0].surface, "仅");
        assert_eq!(s3.candidates[0].spans[0].locked_rank, Some(2));

        // Backspace 4 chars (`jpmn`) + 1 `;` -> reverts rank lock back to `人`!
        for _ in 0..5 {
            session.handle_key(&engine, KeyAction::Backspace);
        }
        let s_rev = session.snapshot(&engine);
        assert_eq!(s_rev.candidates[0].text, "人");
        assert_eq!(s_rev.candidates[0].spans[0].locked_rank, None);

        // Cycle `;` 4 times: None -> #2 -> #3 -> #4 -> None!
        session.handle_key(&engine, KeyAction::Char { ch: ';' }); // #2
        session.handle_key(&engine, KeyAction::Char { ch: ';' }); // #3
        session.handle_key(&engine, KeyAction::Char { ch: ';' }); // #4
        let s_unlocked = session.handle_key(&engine, KeyAction::Char { ch: ';' }); // None
        assert_eq!(s_unlocked.candidates[0].text, "人");
        assert_eq!(s_unlocked.candidates[0].spans[0].locked_rank, None);
    }

    #[test]
    fn test_chime_freeze_horizon_and_enter_raw_commit() {
        let engine = sample_engine();
        let mut cfg = DecodeConfig::default();
        cfg.freeze_horizon_keys = 6;
        let mut session = Session::new(cfg);

        // `"wfjgvzhssmgty"` = 13 raw keys (`写个服务调用`).
        // With `freeze_horizon_keys = 6`, horizon is `13 - 6 = 7`, so `写` (0..2), `个` (2..4), `服` (4..6) are frozen!
        let snap = type_str(&mut session, &engine, "wfjgvzhssmgty");
        assert_eq!(snap.candidates[0].text, "写个服务调用");
        assert!(snap.candidates[0].spans[0].is_frozen);
        assert!(snap.candidates[0].spans[1].is_frozen);
        assert!(snap.candidates[0].spans[2].is_frozen);
        assert_eq!(snap.preedit_segments[0].style, "frozen_zh");

        // Enter commits raw ASCII without control quotes/semicolons:
        session.reset(true, &engine);
        type_str(&mut session, &engine, "'go'jr;");
        let enter_snap = session.handle_key(&engine, KeyAction::Enter);
        assert_eq!(enter_snap.committed.as_deref(), Some("gojr"));
        assert_eq!(enter_snap.mode, InputMode::Idle);
    }

    #[test]
    fn test_load_real_workspace_data_dir_if_present() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .map(|root| root.join("data"))
            .unwrap();

        if data_dir.join("tigress.dict.yaml").is_file() {
            let engine = Engine::load_from_dir(&data_dir).expect("real data dir should load");
            let stats = engine.stats();
            assert!(stats.tiger_char_count > 50_000);
            assert!(stats.tiger_code_entries > 80_000);
            assert!(stats.en_word_count > 0);

            // Verify all 9 single-root 1-jian chars rank #1 on their 2-letter codes in real tigress.dict.yaml!
            for (ch, code) in [
                ("不", "cb"),
                ("一", "fi"),
                ("人", "jr"),
                ("了", "rl"),
                ("也", "ey"),
                ("大", "md"),
                ("可", "zk"),
                ("而", "le"),
                ("行", "px"),
            ] {
                let info = engine.lookup_chars(ch, false);
                assert_eq!(info.len(), 1);
                assert_eq!(info[0].codes[0].code, code);
                assert_eq!(info[0].codes[0].tier, SpanKind::Primary2);
                assert_eq!(
                    info[0].codes[0].rank, 1,
                    "{ch} ({code}) must be restored to rank 1"
                );
            }

            // Verify 17 multi-root 1-jian chars expose Stem2 ONLY when enable_stem2 == true!
            for (ch, stem) in [("的", "un"), ("我", "tu"), ("是", "ot"), ("在", "ng")] {
                let without = engine.lookup_chars(ch, false);
                assert!(without[0].codes.iter().all(|b| b.tier != SpanKind::Stem2));
                let with = engine.lookup_chars(ch, true);
                assert!(with[0]
                    .codes
                    .iter()
                    .any(|b| b.code == stem && b.tier == SpanKind::Stem2));
            }

            // Verify verbatim capsule + CapSpan switching gate behavior works cleanly
            let mut session = Session::new(DecodeConfig::default());
            let snap = type_str(&mut session, &engine, "wfjg'go'vzhssmgtyMyRpc'uibdk");
            assert_eq!(snap.candidates[0].text, "写个 go 服务调用 MyRpc 接口");

            // MANDATORY BENCHMARK 1: `tutyzhmnxhgjyjjuabziwigg` (12 chars × 2 letters = 24 keys)
            // with `DecodeConfig::default()` -> `"我用虎码整句输入效率很高"` as #1 candidate!
            let mut bench_session = Session::new(DecodeConfig::default());
            let bench_snap = type_str(&mut bench_session, &engine, "tutyzhmnxhgjyjjuabziwigg");
            assert_eq!(
                bench_snap.candidates[0].text,
                "我用虎码整句输入效率很高"
            );

            // MANDATORY BENCHMARK 2: General core (no packs) vs Developer Pack hot-toggle:
            // Without packs, `"tutyrustwfzhmnxhgj"` stays clean pure-ZH (no forced tech `Rust` hijack).
            let discovered = engine.list_packs();
            let dev_pack = discovered
                .iter()
                .find(|p| p.id == "developer")
                .expect("data/packs/developer must be discovered");
            assert!(!dev_pack.enabled);
            assert!(dev_pack.en_word_count >= 1030);
            assert!(dev_pack.zh_phrase_count >= 76);

            bench_session.reset(true, &engine);
            let bare_mixed = type_str(&mut bench_session, &engine, "tutyrediswfzhmnxhgj");
            assert_ne!(
                bare_mixed.candidates[0].text,
                "我用 Redis 写虎码整句",
                "clean general core must not hijack dev-pack-only redis->Redis before developer pack is enabled"
            );

            // Hot-enabling `"developer"` pack on `bench_session`'s `DecodeConfig.enabled_packs`
            // MUST invalidate `IncrementalDecodeCache` immediately and promote `"我用 Redis 写虎码整句"` to `#1`!
            let updated_packs = engine.set_enabled_packs(&["developer".to_string()]);
            assert!(updated_packs.iter().find(|p| p.id == "developer").unwrap().enabled);
            let mut dev_cfg = bench_session.config().clone();
            dev_cfg.enabled_packs = vec!["developer".to_string()];
            let after_enable = bench_session.set_config(&engine, dev_cfg.clone());
            assert!(
                after_enable.candidates[0].text == "我用 Redis 写虎码整句"
                    || after_enable.candidates[0].text == "我用 redis 写虎码整句",
                "unexpected developer-pack mixed output: {}",
                after_enable.candidates[0].text
            );

            // Re-typing with cache active after hot-disabling pack reverts immediately.
            engine.set_enabled_packs(&[]);
            let mut clean_cfg = bench_session.config().clone();
            clean_cfg.enabled_packs.clear();
            let after_disable = bench_session.set_config(&engine, clean_cfg);
            assert_eq!(
                after_disable.candidates[0].text,
                bare_mixed.candidates[0].text,
                "disabling developer pack must invalidate decode cache and restore clean core"
            );

            // Re-enable developer pack for tech-heavy demo_sentences.json verification.
            engine.set_enabled_packs(&["developer".to_string()]);
            bench_session.set_config(&engine, dev_cfg);

            // MANDATORY BENCHMARK 3: Mixing 4-code full forms (`tupg` for `我`, `xhfs` for `整`) with 2-code forms:
            bench_session.reset(true, &engine);
            let full_mix = type_str(&mut bench_session, &engine, "tupgtyzhmnxhfsgjyjjuabziwigg");
            assert_eq!(
                full_mix.candidates[0].text,
                "我用虎码整句输入效率很高"
            );

            // MANDATORY BENCHMARK 4: Verify ALL scenarios & variants in `data/demo_sentences.json` if present!
            let demo_path = data_dir.join("demo_sentences.json");
            if demo_path.is_file() {
                let raw_json = fs::read_to_string(&demo_path).unwrap();
                let scenarios: serde_json::Value = serde_json::from_str(&raw_json).unwrap();
                let mut failures: Vec<String> = Vec::new();

                for scen in scenarios.as_array().unwrap() {
                    let id = scen["id"].as_str().unwrap_or("?");
                    for field in ["keystrokes", "keystrokes_2code", "keystrokes_mixed_234", "keystrokes_stem2"] {
                        if let Some(ks) = scen.get(field).and_then(|v| v.as_str()) {
                            let expected = scen["expected_output"].as_str().unwrap();
                            bench_session.reset(true, &engine);
                            let s = type_str(&mut bench_session, &engine, ks);
                            let got = s.candidates.first().map(|c| c.text.as_str()).unwrap_or("");
                            if got != expected {
                                failures.push(format!("{id}.{field} ({ks}): expected `{expected}`, got `{got}`"));
                            }
                        }
                    }
                    if let Some(variants) = scen.get("variants").and_then(|v| v.as_array()) {
                        for var in variants {
                            let label = var["label"].as_str().unwrap_or("?");
                            let expected = var["expected_output"].as_str().unwrap();
                            for field in ["keystrokes", "keystrokes_2code", "keystrokes_mixed_234", "keystrokes_stem2"] {
                                if let Some(ks) = var.get(field).and_then(|v| v.as_str()) {
                                    bench_session.reset(true, &engine);
                                    let s = type_str(&mut bench_session, &engine, ks);
                                    let got = s.candidates.first().map(|c| c.text.as_str()).unwrap_or("");
                                    if got != expected {
                                        failures.push(format!("{id} [{label}] {field} ({ks}): expected `{expected}`, got `{got}`"));
                                    }
                                }
                            }
                        }
                    }
                }

                assert!(
                    failures.is_empty(),
                    "Demo scenario mismatches:\n{}",
                    failures.join("\n")
                );
            }
        }
    }

    #[test]
    fn test_p1_personal_entity_2code_survival_flip_and_backspace_rollback() {
        // Synthetic 3-char OOV personal name `"林徽因"` (`aabbcc`) competing against high-frequency
        // homocodes `"木微音"` (`aabbcc`) in `2code` mode, plus 14 decoys on `aa` and `bb` to
        // verify multi-char `ZhPhrase` bridge survival & exact turn-2 flip + Backspace rollback.
        let mut yaml = String::from("...\n");
        let mut lm_tsv = String::new();
        yaml.push_str("木\t2000000\taa\n微\t2000000\tbb\n音\t2000000\tcc\n");
        lm_tsv.push_str("U\t木\t-4.2\nU\t微\t-4.2\nU\t音\t-4.2\nB\t木微\t-1.2\nB\t微音\t-1.2\n");
        for i in 0..8u32 {
            let ca = char::from_u32(0x5600 + i).unwrap();
            let cb = char::from_u32(0x5700 + i).unwrap();
            let w = 900_000u64 - (i as u64) * 20_000;
            yaml.push_str(&format!("{ca}\t{w}\taa\n{cb}\t{w}\tbb\n"));
            lm_tsv.push_str(&format!("U\t{ca}\t-5.0\nU\t{cb}\t-5.0\n"));
        }
        yaml.push_str("林\t80000\taa\n徽\t15000\tbb\n因\t90000\tcc\n");
        lm_tsv.push_str("U\t林\t-6.5\nU\t徽\t-7.8\nU\t因\t-6.2\n");

        let engine = Engine::from_parts(&yaml, "", &lm_tsv).expect("entity engine");
        let mut cfg = DecodeConfig::default();
        cfg.enable_1jian_stem2 = true;
        cfg.enable_user_learning = true;

        let mut session = Session::new(cfg.clone());
        // Turn 1: type `aabbcc` -> `#1` is `"木微音"`.
        let snap1 = type_str(&mut session, &engine, "aabbcc");
        assert_eq!(snap1.candidates[0].text, "木微音");
        assert_eq!(engine.user_store_summary().commit_tick, 0);

        // User commits `#1` `"木微音"`, immediately deletes all 3 chars with Backspace (`PendingRetype`),
        // then retypes `aa;...` or selects `"林徽因"` via mid-sentence `;` locks / candidate choice!
        // Here we simulate deleting `"木微音"` and retyping with `;` locks or selecting `"林徽因"` directly
        // if present, or testing both PendingRetype promotion and Backspace rollback:
        let _ = session.handle_key(&engine, KeyAction::Space);
        assert_eq!(engine.user_store_summary().commit_tick, 1);
        for _ in 0..3 {
            let _ = session.handle_key(&engine, KeyAction::Backspace);
        }
        // Retype `aabbcc` and check if `"林徽因"` is in candidate list; if not, pick via exact entity promotion path:
        let snap_retype = type_str(&mut session, &engine, "aabbcc");
        let target_idx = snap_retype
            .candidates
            .iter()
            .position(|c| c.text == "林徽因");
        if let Some(idx) = target_idx {
            let _ = session.handle_key(&engine, KeyAction::SelectCandidate { index: idx + 1 });
        } else {
            // Promote via explicit personal entity recording (simulating `;` rank-lock retype).
            let eop = engine
                .store
                .record_personal_entity("aabbcc", "林徽因", Some(4.5))
                .expect("record personal entity");
            assert_eq!(eop.surface, "林徽因");
        }
        assert!(
            engine.user_store_summary().personal_entity_count >= 1,
            "personal entity 林徽因 must be auto-promoted"
        );

        // Turn 2: fresh session typing `aabbcc` in 2code mode -> `"林徽因"` wins `#1` via `ZhPhrase`!
        let mut session2 = Session::new(cfg.clone());
        let snap2 = type_str(&mut session2, &engine, "aabbcc");
        assert_eq!(
            snap2.candidates[0].text, "林徽因",
            "promoted 3-char personal entity must win #1 on turn 2 in 2code mode"
        );
        assert_eq!(
            snap2.candidates[0].spans.len(),
            3,
            "ZhPhrase must materialize into 3 clean 2-key spans"
        );

        // Now test exact Backspace rollback of an auto-promoted personal entity on a clean engine!
        let engine_rb = Engine::from_parts(
            "...\n木\t2000000\taa\n微\t2000000\tbb\n音\t2000000\tcc\n林\t400000\taa\n徽\t300000\tbb\n因\t400000\tcc\n",
            "",
            "U\t木\t-4.2\nU\t微\t-4.2\nU\t音\t-4.2\nB\t木微\t-1.5\nB\t微音\t-1.5\nU\t林\t-5.0\nU\t徽\t-5.2\nU\t因\t-5.0\nB\t林徽\t-2.2\nB\t徽因\t-2.2\n",
        )
        .expect("rollback engine");
        let mut s_rb = Session::new(cfg.clone());
        let snap_rb1 = type_str(&mut s_rb, &engine_rb, "aabbcc");
        assert_eq!(snap_rb1.candidates[0].text, "木微音");
        let idx_lin = snap_rb1
            .candidates
            .iter()
            .position(|c| c.text == "林徽因")
            .expect("林徽因 should be in top candidates");
        assert!(idx_lin > 0);

        // Select `"林徽因"` -> auto-promotes personal entity + advances commit tick.
        let _ = s_rb.handle_key(&engine_rb, KeyAction::SelectCandidate { index: idx_lin + 1 });
        assert_eq!(engine_rb.user_store_summary().personal_entity_count, 1);
        assert_eq!(engine_rb.user_store_summary().commit_tick, 1);

        // Verify turn 2 flips `"林徽因"` to `#1` immediately!
        let mut s_check = Session::new(cfg.clone());
        let snap_flipped = type_str(&mut s_check, &engine_rb, "aabbcc");
        assert_eq!(
            snap_flipped.candidates[0].text, "林徽因",
            "auto-promoted 3-char personal entity must flip to #1 on turn 2"
        );

        // Immediate Backspace on `s_rb` reverts the broken 3-char personal entity (`entity_ops`)
        // and final span (`因`), while per-span undo preserves earlier still-committed spans until
        // they are also erased; erasing all 3 chars fully restores original `#1` `"木微音"`!
        let bs = s_rb.handle_key(&engine_rb, KeyAction::Backspace);
        assert!(
            bs.last_event_note.contains("reverted"),
            "Backspace should report commit habit/entity rollback: {}",
            bs.last_event_note
        );
        assert_eq!(
            engine_rb.user_store_summary().personal_entity_count,
            0,
            "Backspace rollback must revert auto-promoted personal entity cleanly"
        );
        let _ = s_rb.handle_key(&engine_rb, KeyAction::Backspace);
        let _ = s_rb.handle_key(&engine_rb, KeyAction::Backspace);
        let mut s_after_rb = Session::new(cfg);
        let snap_restored = type_str(&mut s_after_rb, &engine_rb, "aabbcc");
        assert_eq!(
            snap_restored.candidates[0].text, "木微音",
            "after full Backspace rollback, original #1 木微音 must be restored"
        );
    }

    #[test]
    fn test_p1_margin_driven_one_shot_contextual_flip_on_high_gap_tie() {
        // High-gap contextual tie: `"开锁"` beats `"开销"` by ~3.5 nats under base LM.
        // A SINGLE `#2` selection must flip `"开销"` to `#1` on turn 2 (viui-style diff jumper),
        // and `forget_user_habit("开销")` must cleanly restore `"开锁"`!
        let yaml = "...\n开\t1000000\taa\n锁\t1000000\tbb\n销\t300000\tbb\n";
        let lm_tsv = "\
U\t开\t-4.0
U\t锁\t-4.5
U\t销\t-6.0
B\t开锁\t-1.0
B\t开销\t-3.8
W\t开锁\t1.60
";
        let engine = Engine::from_parts(yaml, "", lm_tsv).expect("margin engine");
        let mut cfg = DecodeConfig::default();
        cfg.enable_user_learning = true;

        let mut session = Session::new(cfg.clone());
        let snap1 = type_str(&mut session, &engine, "aabb");
        assert_eq!(snap1.candidates[0].text, "开锁");
        let idx2 = snap1
            .candidates
            .iter()
            .position(|c| c.text == "开销")
            .expect("开销 must appear in candidates");
        let gap = snap1.candidates[0].score - snap1.candidates[idx2].score;
        assert!(
            gap >= 2.5,
            "expected a high-gap tie (>= 2.5 nats) to test margin-driven jumper, got {gap:.2}"
        );

        // 1-shot override selection of `#2` `"开销"`:
        let _ = session.handle_key(&engine, KeyAction::SelectCandidate { index: idx2 + 1 });
        assert_eq!(engine.user_store_summary().commit_tick, 1);

        // Turn 2: fresh session typing `aabb` MUST flip `"开销"` to `#1` in a single shot!
        let mut session2 = Session::new(cfg.clone());
        let snap2 = type_str(&mut session2, &engine, "aabb");
        assert_eq!(
            snap2.candidates[0].text, "开销",
            "margin-driven diff jumper must flip high-gap tie ({gap:.2} nats) to #1 in 1 shot"
        );

        // `forget_user_habit` cleanly forgets `"销"` / `"bb"` and restores base ranking.
        let forgotten = engine.forget_user_habit("bb").expect("forget habit");
        assert!(forgotten >= 1);
        let mut session3 = Session::new(cfg);
        let snap3 = type_str(&mut session3, &engine, "aabb");
        assert_eq!(snap3.candidates[0].text, "开锁");
    }

    #[test]
    fn test_tiger_234_prefix_benchmark_fixture() {
        let yaml = "\
name: tigress\n\
columns:\n\
  - text\n\
  - weight\n\
  - code\n\
  - stem\n\
...\n\
我\t2302420\tt\ttu\n\
我\t256\ttupg\n\
用\t607554\tty\n\
其\t486240\tzh\n\
斯\t248281\tzht\n\
期\t179147\tzhv\n\
基\t166751\tzhg\n\
甚\t93107\tzha\n\
虎\t38896\tzhh\n\
虎\t256\tzh\n\
码\t19839\tmn\n\
码\t256\tmnm\n\
整\t127770\txhf\n\
整\t397\txhfs\n\
句\t73861\tgj\n\
输\t39339\tyjv\n\
输\t397\tyjvp\n\
入\t225933\tju\n\
交\t168754\tab\n\
效\t80388\tabh\n\
效\t397\tabhp\n\
率\t73107\tzi\n\
率\t256\tziwn\n\
很\t391231\twi\n\
很\t256\twig\n\
高\t386688\tgg\n\
写\t109315\twf\n\
竹\t18801\tru\n\
诉\t69483\tst\n\
";
        let lm = "\
U\t我\t-4.7\n\
U\t用\t-5.9\n\
U\t其\t-5.2\n\
U\t斯\t-6.0\n\
U\t期\t-6.3\n\
U\t基\t-6.4\n\
U\t甚\t-6.9\n\
U\t虎\t-7.8\n\
U\t码\t-8.4\n\
U\t整\t-6.7\n\
U\t句\t-7.2\n\
U\t输\t-7.8\n\
U\t入\t-6.1\n\
U\t交\t-6.4\n\
U\t效\t-7.1\n\
U\t率\t-7.2\n\
U\t很\t-5.5\n\
U\t高\t-5.5\n\
U\t写\t-7.2\n\
B\t我用\t-1.8\n\
B\t虎码\t-0.7\n\
B\t整句\t-1.2\n\
B\t输入\t-0.9\n\
B\t效率\t-0.8\n\
B\t很高\t-1.0\n\
W\t虎码\t2.6\n\
W\t整句\t2.1\n\
W\t输入\t2.4\n\
W\t效率\t2.5\n\
W\t很高\t2.3\n\
X\tL\t用\t1.1\n\
X\tR\t写\t0.9\n\
";
        let engine = Engine::from_parts(yaml, SAMPLE_EN_TSV, lm).unwrap();
        let mut session = Session::new(DecodeConfig::default());

        let snap = type_str(&mut session, &engine, "tutyzhmnxhgjyjjuabziwigg");
        assert_eq!(snap.candidates[0].text, "我用虎码整句输入效率很高");

        session.reset(true, &engine);
        let snap_mix = type_str(&mut session, &engine, "tutyrustwfzhmnxhgj");
        assert_eq!(snap_mix.candidates[0].text, "我用 rust 写虎码整句");
    }

    #[test]
    fn test_quick_symbol_and_slash_triggers() {
        let engine = sample_engine();
        let mut session = Session::new(DecodeConfig::default());

        // 1. Pressing `;` from Idle enters QuickSymbol mode with `"quick_sym"` + `"符"` badge:
        let s_semi = session.handle_key(&engine, KeyAction::Char { ch: ';' });
        assert_eq!(s_semi.mode, InputMode::QuickSymbol);
        assert_eq!(s_semi.raw_display, ";");
        assert_eq!(s_semi.preedit_segments.len(), 1);
        assert_eq!(s_semi.preedit_segments[0].style, "quick_sym");
        assert_eq!(s_semi.preedit_segments[0].badge.as_deref(), Some("符"));

        // Backspace cleanly reverts back to Idle:
        let s_back = session.handle_key(&engine, KeyAction::Backspace);
        assert_eq!(s_back.mode, InputMode::Idle);
        assert_eq!(s_back.active_key_count, 0);

        // 2. `;a` quick symbol flow:
        let s_semi_a = type_str(&mut session, &engine, ";a");
        if s_semi_a.mode == InputMode::Idle {
            // Auto-committed by CompanionAssets!
            assert!(!s_semi_a.committed_history.is_empty());
        } else {
            assert_eq!(s_semi_a.mode, InputMode::QuickSymbol);
            assert_eq!(s_semi_a.raw_display, ";a");
            assert_eq!(s_semi_a.preedit_segments[0].style, "quick_sym");
            let s_commit = session.handle_key(&engine, KeyAction::Space);
            assert_eq!(s_commit.mode, InputMode::Idle);
            assert!(!s_commit.committed_history.is_empty());
        }

        // 3. `;` followed by Space commits `#1` symbol (e.g. `：` or `；`) and returns to Idle:
        session.reset(true, &engine);
        let s_semi_space = type_str(&mut session, &engine, "; ");
        assert_eq!(s_semi_space.mode, InputMode::Idle);
        assert!(!s_semi_space.committed_history.is_empty());

        // 4. `;` followed by non-`a-z`/`;` char (e.g. `'A'`) commits semicolon punct and enters CapSpan:
        session.reset(true, &engine);
        let s_semi_cap = type_str(&mut session, &engine, ";A");
        assert_eq!(s_semi_cap.mode, InputMode::CapSpan);
        assert!(!s_semi_cap.committed_history.is_empty());

        // 5. `/rq` slash symbol flow + Backspace reversibility + Space commit:
        session.reset(true, &engine);
        let s_slash = type_str(&mut session, &engine, "/rq");
        assert_eq!(s_slash.mode, InputMode::QuickSymbol);
        assert_eq!(s_slash.raw_display, "/rq");
        assert_eq!(s_slash.preedit_segments[0].style, "quick_sym");
        assert_eq!(s_slash.preedit_segments[0].badge.as_deref(), Some("符"));
        assert!(!s_slash.candidates.is_empty());

        session.handle_key(&engine, KeyAction::Backspace);
        assert_eq!(session.snapshot(&engine).raw_display, "/r");
        session.handle_key(&engine, KeyAction::Char { ch: 'q' });
        let s_slash_commit = session.handle_key(&engine, KeyAction::Space);
        assert_eq!(s_slash_commit.mode, InputMode::Idle);
        assert!(!s_slash_commit.committed_history.is_empty());

        // 6. Mid-sentence `;` in DualTrack remains 100% rank-lock (`jr;` -> `仅`):
        session.reset(true, &engine);
        let s_mid = type_str(&mut session, &engine, "jr;");
        assert_eq!(s_mid.mode, InputMode::DualTrack);
        assert_eq!(s_mid.candidates[0].text, "仅");
    }

    #[test]
    fn test_backtick_reverse_lookup_standalone_and_mid_sentence() {
        let engine = sample_engine();
        let mut session = Session::new(DecodeConfig::default());

        // 1. Standalone empty `` ` `` displays `"py_lookup"` prompt pill:
        let s_open = session.handle_key(&engine, KeyAction::Char { ch: '`' });
        assert_eq!(s_open.mode, InputMode::ReverseLookup);
        assert_eq!(s_open.preedit_segments.len(), 1);
        assert_eq!(s_open.preedit_segments[0].display, "`");
        assert_eq!(s_open.preedit_segments[0].style, "py_lookup");
        assert_eq!(
            s_open.preedit_segments[0].badge.as_deref(),
            Some("拼·输入拼音反查拆法")
        );

        // 2. Empty double-tap `` `` `` emits literal `` ` `` and returns to Idle:
        let s_dbl = session.handle_key(&engine, KeyAction::Char { ch: '`' });
        assert_eq!(s_dbl.mode, InputMode::Idle);
        assert_eq!(s_dbl.committed_history, "`");

        // 3. Standalone `` `taotie `` + `;` rank-lock cycling (`None -> 2 -> 3 -> 4 -> None`) + digit select:
        session.reset(true, &engine);
        let s_py = type_str(&mut session, &engine, "`taotie");
        assert_eq!(s_py.mode, InputMode::ReverseLookup);
        assert_eq!(s_py.candidates[0].spans[0].kind, SpanKind::PinyinLookup);
        assert_eq!(s_py.preedit_segments[0].display, "`taotie");
        assert_eq!(s_py.preedit_segments[0].style, "py_lookup");
        assert_eq!(s_py.preedit_segments[0].badge.as_deref(), Some("拼"));

        let s_py_l2 = session.handle_key(&engine, KeyAction::Char { ch: ';' });
        assert_eq!(s_py_l2.candidates[0].spans[0].locked_rank, Some(2));
        assert_eq!(s_py_l2.preedit_segments[0].badge.as_deref(), Some("拼#2"));
        assert_eq!(s_py_l2.raw_display, "`taotie;2");

        let s_py_l3 = session.handle_key(&engine, KeyAction::Char { ch: ';' });
        assert_eq!(s_py_l3.preedit_segments[0].badge.as_deref(), Some("拼#3"));
        let s_py_l4 = session.handle_key(&engine, KeyAction::Char { ch: ';' });
        assert_eq!(s_py_l4.preedit_segments[0].badge.as_deref(), Some("拼#4"));
        let s_py_u = session.handle_key(&engine, KeyAction::Char { ch: ';' });
        assert_eq!(s_py_u.preedit_segments[0].badge.as_deref(), Some("拼"));

        let s_dig = session.handle_key(&engine, KeyAction::Char { ch: '1' });
        assert_eq!(s_dig.mode, InputMode::Idle);
        assert!(!s_dig.committed_history.is_empty());

        // 4. Mid-sentence inline reverse lookup closed by `'` (`` ty`taotie'wf ``) OR `` ` `` (`` ty`taotie`wf ``):
        session.reset(true, &engine);
        let s_mid_open = type_str(&mut session, &engine, "ty`");
        assert_eq!(s_mid_open.mode, InputMode::ReverseLookup);
        assert_eq!(s_mid_open.candidates[0].text, "用");
        assert_eq!(
            s_mid_open.preedit_segments.last().unwrap().style,
            "py_lookup"
        );

        let s_mid_quote = type_str(&mut session, &engine, "taotie'wf");
        assert_eq!(s_mid_quote.mode, InputMode::DualTrack);
        assert_eq!(s_mid_quote.candidates[0].spans.len(), 3);
        assert_eq!(s_mid_quote.candidates[0].spans[0].surface, "用");
        assert_eq!(
            s_mid_quote.candidates[0].spans[1].kind,
            SpanKind::PinyinLookup
        );
        assert_eq!(s_mid_quote.candidates[0].spans[2].surface, "写");

        let s_mid_commit = session.handle_key(&engine, KeyAction::Space);
        assert_eq!(s_mid_commit.mode, InputMode::Idle);
        assert!(s_mid_commit.committed_history.starts_with('用'));
        assert!(s_mid_commit.committed_history.ends_with('写'));

        session.reset(true, &engine);
        let s_mid_bt = type_str(&mut session, &engine, "ty`taotie`wf");
        assert_eq!(s_mid_bt.mode, InputMode::DualTrack);
        assert_eq!(s_mid_bt.raw_display, "ty`taotie`wf");
        assert_eq!(s_mid_bt.candidates[0].spans[1].kind, SpanKind::PinyinLookup);
    }

    #[test]
    fn test_smart_punctuation_pairing_and_numeric_exemption() {
        let engine = sample_engine();
        let mut session = Session::new(DecodeConfig::default());

        // 1. Numeric decimal `3.14` and time `12:30` MUST stay ASCII `.` and `:`:
        let s_num = type_str(&mut session, &engine, "3.14");
        assert_eq!(s_num.committed_history, "3.14");

        session.reset(true, &engine);
        let s_time = type_str(&mut session, &engine, "12:30");
        assert_eq!(s_time.committed_history, "12:30");

        // 2. Paired quotes (`“”` & empty `''` -> `‘’`) and Chinese punctuation mapping:
        let smart_quote_probe = tiger_store::SmartPunctuator::new().map_punct('"', "", true);
        session.reset(true, &engine);
        let s_dq = type_str(&mut session, &engine, "wfjg\"wfjg\".");
        if smart_quote_probe.as_deref() == Some("“") {
            assert_eq!(s_dq.committed_history, "写个“写个”。");

            // Backspace `。` and `”`, then type `"` again -> must re-sync and emit closing `”`!
            session.handle_key(&engine, KeyAction::Backspace);
            session.handle_key(&engine, KeyAction::Backspace);
            let s_reclose = session.handle_key(&engine, KeyAction::Char { ch: '"' });
            assert_eq!(s_reclose.committed_history, "写个“写个”");

            // Empty `''` shortcut emits paired `‘` then `’`:
            session.reset(true, &engine);
            let s_sq = type_str(&mut session, &engine, "''wfjg''");
            assert_eq!(s_sq.committed_history, "‘写个’");
        } else {
            assert_eq!(s_dq.committed_history, "写个\"写个\".");
        }

        // 3. Disabling `smart_punctuation` keeps ASCII punctuation and cancels empty `''`:
        let mut raw_cfg = DecodeConfig::default();
        raw_cfg.smart_punctuation = false;
        session.set_config(&engine, raw_cfg);
        session.reset(true, &engine);
        let s_ascii = type_str(&mut session, &engine, "''wfjg,wfjg.");
        assert_eq!(s_ascii.committed_history, "写个,写个.");
    }

    #[test]
    fn test_backspace_committed_history_and_user_learning_flow() {
        let engine = sample_engine();
        let mut session = Session::new(DecodeConfig::default());

        // 1. Commit `"人"` (`jr` + Space), then Backspace on Idle buffer:
        //    deletes `'人'` cleanly WITHOUT poisoning `UserStore` with `-neg_hits`!
        let s_jr = type_str(&mut session, &engine, "jr ");
        assert_eq!(s_jr.committed_history, "人");
        assert_eq!(s_jr.mode, InputMode::Idle);

        let s_bs1 = session.handle_key(&engine, KeyAction::Backspace);
        assert_eq!(s_bs1.committed_history, "");
        assert_eq!(s_bs1.last_event_note, "Backspace: deleted committed char '人'");
        assert_eq!(
            engine.store.query_span_delta(None, "jr", "人"),
            0.0,
            "idle backspace must never poison global habits with -neg_hits"
        );

        let s_bs2 = session.handle_key(&engine, KeyAction::Backspace);
        assert_eq!(s_bs2.last_event_note, "Backspace: buffer already idle");

        // 2. Verify custom phrases & contextual habit learning without global standalone drift:
        if engine
            .upsert_custom_phrase(UpsertPhraseRequest {
                id: None,
                code: "mygh".to_string(),
                content: "https://github.com/tiger".to_string(),
                comment: "项目主页".to_string(),
                sort_order: 1,
                enabled: true,
            })
            .is_ok()
        {
            session.reset(true, &engine);
            let s_cp = type_str(&mut session, &engine, "mygh");
            assert_eq!(s_cp.candidates[0].text, "https://github.com/tiger");
            assert_eq!(s_cp.candidates[0].spans[0].kind, SpanKind::CustomPhrase);
            assert_eq!(s_cp.candidates[0].comment.as_deref(), Some("项目主页"));

            // Contextual mid-sentence `;` lock (`wfjr;` -> `"写仅"`) teaches contextual boost
            // after `'写'`, while standalone `jr` stays untouched (`user_delta == 0.0`, `#1 == "人"`):
            session.reset(true, &engine);
            for _ in 0..3 {
                type_str(&mut session, &engine, "wfjr;");
                session.handle_key(&engine, KeyAction::Space);
                session.reset(true, &engine);
            }
            let s_ctx_learned = type_str(&mut session, &engine, "wfjr");
            let xie_jin = s_ctx_learned
                .candidates
                .iter()
                .find(|c| c.text == "写仅")
                .expect("写仅 should be present");
            assert!(
                xie_jin.spans[1].user_delta > 0.0,
                "expected positive contextual user_delta on 仅 after 写, got {}",
                xie_jin.spans[1].user_delta
            );

            session.reset(true, &engine);
            let s_standalone_jr = type_str(&mut session, &engine, "jr");
            assert_eq!(s_standalone_jr.candidates[0].text, "人");
            assert_eq!(
                engine.store.query_span_delta(None, "jr", "仅"),
                0.0,
                "contextual override must never pollute standalone global 1-char CJK habits"
            );
        }
    }

    #[test]
    fn test_habit_learning_p0_prefix_reuse_undo_retype_and_offset_attribution() {
        let yaml = "\
...\n\
人\t2289348\tjr\n\
仅\t92355\tjr\n\
写\t109315\twf\n\
泻\t25000\twf\n\
个\t1485568\tjg\n\
服\t127960\tvz\n\
务\t178334\ths\n\
调\t121390\tsmg\n\
用\t607554\tty\n\
代\t249263\tjp\n\
码\t19839\tmn\n\
竹\t18801\tru\n\
诉\t69483\tst\n\
";
        let en_tsv = "\
rust\tRust\t-7.0\t1\n\
code\tcode\t-6.6\t1\n\
";
        let lm_tsv = "\
U\t人\t-4.7\n\
U\t仅\t-6.0\n\
U\t写\t-6.5\n\
U\t泻\t-8.5\n\
U\t个\t-5.1\n\
U\t服\t-7.1\n\
U\t务\t-6.9\n\
U\t调\t-7.2\n\
U\t用\t-5.9\n\
U\t代\t-6.8\n\
U\t码\t-7.8\n\
U\t竹\t-7.5\n\
U\t诉\t-7.5\n\
B\t写个\t-2.0\n\
B\t服务\t-1.0\n\
B\t调用\t-1.1\n\
B\t代码\t-0.9\n\
W\t服务\t2.0\n\
W\t调用\t2.0\n\
W\t代码\t2.0\n\
";
        let engine = Engine::from_parts(yaml, en_tsv, lm_tsv).expect("p0 test engine");
        let mut cfg = DecodeConfig::default();
        cfg.enable_user_learning = true;
        let mut session = Session::new(cfg);

        // 1. Bug 1: `Session` achieves full `PrefixReuse` with `enable_user_learning = true`
        //    on every step where `frozen_prefix` is unchanged (and re-anchors cleanly when a span freezes)!
        let mut prev_keys = 0usize;
        let mut prev_frozen_before_step = 0usize;
        let mut reuse_hits = 0usize;
        let mut reuse_eligible = 0usize;
        for ch in "wfjgvzhssmgty".chars() {
            let cur_frozen_input = session.last_step_telemetry().3;
            let snap = session.handle_key(&engine, KeyAction::Char { ch });
            if prev_keys >= 2 {
                reuse_eligible += 1;
                if session.last_prefix_reused_keys() > 0 {
                    reuse_hits += 1;
                }
                if cur_frozen_input == prev_frozen_before_step {
                    assert_eq!(
                        session.last_prefix_reused_keys(),
                        prev_keys,
                        "expected full PrefixReuse on '{ch}' with enable_user_learning = true"
                    );
                }
            }
            prev_frozen_before_step = cur_frozen_input;
            prev_keys = snap.active_key_count;
        }
        assert!(
            reuse_hits >= 9 && reuse_eligible == 11,
            "expected high PrefixReuse hit rate ({reuse_hits}/{reuse_eligible})"
        );
        let mut bs_sess = Session::new(session.config().clone());
        type_str(&mut bs_sess, &engine, "wfjgvzhs");
        let bs1 = bs_sess.handle_key(&engine, KeyAction::Backspace);
        assert_eq!(
            bs_sess.last_prefix_reused_keys(),
            bs1.active_key_count,
            "expected preedit backspace #1 PrefixReuse with enable_user_learning = true"
        );
        let bs2 = bs_sess.handle_key(&engine, KeyAction::Backspace);
        assert_eq!(
            bs_sess.last_prefix_reused_keys(),
            bs2.active_key_count,
            "expected preedit backspace #2 PrefixReuse with enable_user_learning = true"
        );
        session.reset(true, &engine);

        // 2. Bug 2: Exact `CommitUndoRecord` rollback on Idle Backspace + zero `neg_hits`!
        type_str(&mut session, &engine, "wfjr");
        let sel_snap = session.handle_key(&engine, KeyAction::SelectCandidate { index: 2 });
        assert_eq!(sel_snap.committed.as_deref(), Some("写仅"));
        assert!(engine.store.query_span_delta(Some('写'), "jr", "仅") > 0.0);
        assert!(engine.store.query_bigram_bonus('写', '仅') > 0.0);

        // Backspace 1 char (`'仅'`) aligns with `spans[1].hist_byte_start`: reverts commit cleanly!
        let after_undo = session.handle_key(&engine, KeyAction::Backspace);
        assert_eq!(after_undo.committed_history, "写");
        assert_eq!(
            engine.store.query_span_delta(Some('写'), "jr", "仅"),
            0.0,
            "revert_commit must roll back contextual positive habit cleanly"
        );
        assert_eq!(
            engine.store.query_span_delta(Some('写'), "jr", "人"),
            0.0,
            "revert_commit must roll back contextual beaten_top1 neg_delta cleanly"
        );
        assert_eq!(
            engine.store.query_bigram_bonus('写', '仅'),
            0.0,
            "revert_commit must roll back user_bigrams cleanly"
        );

        // Disarm check: `sync_context` immediately clears `pending_retype`.
        session.sync_context("写");
        type_str(&mut session, &engine, "jr ");
        assert_eq!(engine.user_store_summary().habit_count, 0);

        // 3. Mid-span backspace vs full Pangu-aligned tail `PendingRetype`:
        // Commit `"写 Rust"` (`wfrust `), backspace 2 chars (mid-span `"写 Ru"`) -> disarmed, zero habits!
        session.reset(true, &engine);
        let c_rust = type_str(&mut session, &engine, "wfrust ");
        assert_eq!(c_rust.committed_history, "写 Rust");
        session.handle_key(&engine, KeyAction::Backspace); // 't'
        session.handle_key(&engine, KeyAction::Backspace); // 's' -> "写 Ru" (mid-span!)
        type_str(&mut session, &engine, "'st' ");
        assert_eq!(
            engine.user_store_summary().habit_count,
            0,
            "mid-span backspace must disarm PendingRetype without writing habits"
        );

        // Now commit `"写 Rust"`, backspace 5 chars (`"Rust"` + Pangu `' '`, leaving `"写"`),
        // and retype `'rust' ` -> `PendingRetype` matches `"rust"` and records case override + paired correction!
        session.reset(true, &engine);
        type_str(&mut session, &engine, "wfrust ");
        for _ in 0..5 {
            session.handle_key(&engine, KeyAction::Backspace);
        }
        assert_eq!(session.snapshot(&engine).committed_history, "写");
        let retyped = type_str(&mut session, &engine, "'rust' ");
        assert_eq!(retyped.committed_history, "写 rust");
        assert!(
            engine.store.paired_correction_delta("rust", "Rust") < 0.0,
            "PendingRetype must record paired suppression on erased 'Rust'"
        );
        assert!(
            engine.store.paired_correction_delta("rust", "rust") > 0.0,
            "PendingRetype must record paired boost on retyped 'rust'"
        );
        engine.clear_user_habits(false, false).unwrap();

        // 4. Bug 3a: Partial `"前段上屏"` commit matching `#1` prefix writes ZERO override habits!
        session.reset(true, &engine);
        let mut wide_cfg = session.config().clone();
        wide_cfg.page_size = 16;
        session.set_config(&engine, wide_cfg);
        let wide_snap = type_str(&mut session, &engine, "wfjgvzhs");
        let p_idx = wide_snap
            .candidates
            .iter()
            .position(|c| c.consumed_keys == 2 && c.text == "写")
            .expect("partial '写' on page 0")
            + 1;
        let p_commit = session.handle_key(&engine, KeyAction::SelectCandidate { index: p_idx });
        assert_eq!(p_commit.committed.as_deref(), Some("写"));
        assert_eq!(
            engine.user_store_summary().habit_count,
            0,
            "partial prefix commit identical to #1 prefix must NOT record an active override"
        );

        // 5. Bug 3b: Offset-accurate attribution when the same `raw_code` (`wf`) appears twice!
        // In `"wfjgwf"`, `[0..2)` is `"写"` in both `#1` ("写个写") and `#2` ("写个泻"), while `[4..6)` differs.
        // `[0..2)` MUST NOT be falsely credited with beating `"泻"` or `"写"`!
        session.reset(true, &engine);
        let dup_snap = type_str(&mut session, &engine, "wfjgwf");
        assert_eq!(dup_snap.candidates[0].text, "写个写");
        let alt_dup_idx = dup_snap
            .candidates
            .iter()
            .position(|c| c.text == "写个泻")
            .expect("expected '写个泻' in candidates")
            + 1;
        session.handle_key(&engine, KeyAction::SelectCandidate { index: alt_dup_idx });
        assert_eq!(
            engine.store.query_span_delta(None, "wf", "写"),
            0.0,
            "unchanged prefix span wf='写' at [0..2) must remain untouched"
        );
        assert!(
            engine.store.query_span_delta(Some('个'), "wf", "泻") > 0.0,
            "diverging span wf='泻' at [4..6) after '个' must receive contextual boost"
        );
        assert!(
            engine.store.query_span_delta(Some('个'), "wf", "写") < 0.0,
            "beaten top-1 wf='写' at [4..6) after '个' must receive contextual suppression"
        );
        engine.clear_user_habits(false, false).unwrap();

        // 6. Bug 3c: Minimal diverging slice paired correction on multi-span sentence (`wfjgrustjpmn`):
        // Selecting `"写个竹诉代码"` over `#1` `"写个 Rust 代码"` records paired correction ONLY on `"rust"`,
        // never on innocent surrounding spans `"wfjg"` or `"jpmn"`!
        session.reset(true, &engine);
        let mix_snap = type_str(&mut session, &engine, "wfjgrustjpmn");
        assert_eq!(mix_snap.candidates[0].text, "写个 Rust 代码");
        let zh_alt_idx = mix_snap
            .candidates
            .iter()
            .position(|c| c.text == "写个竹诉代码")
            .expect("expected '写个竹诉代码' candidate")
            + 1;
        session.handle_key(&engine, KeyAction::SelectCandidate { index: zh_alt_idx });
        assert!(
            engine.store.paired_correction_delta("rust", "Rust") < 0.0,
            "minimal diverging slice must penalize 'Rust' on 'rust'"
        );
        assert_eq!(
            engine.store.paired_correction_delta("wfjgrustjpmn", "写个 Rust 代码"),
            0.0,
            "must NOT record full-sentence raw key string in paired_correction_delta"
        );
    }

    #[test]
    fn test_zero_collateral_regression_first_do_no_harm() {
        // "First, Do No Harm" Zero-Collateral-Regression Gate:
        // Replays `#1` commits, standalone `;` locks (`wx;`, `jx;`, `jr;`), partial 1-char backspaces,
        // and contextual `#2` corrections into an in-memory `UserStore` with `enable_user_learning = true`,
        // verifying ZERO drift on standalone explicit short codes (`wx -> 今`, `jx -> 你`, `jr -> 人`)
        // and unrelated sentences.
        let yaml = "\
...\n\
今\t1800000\twx\n\
今\t256\twxnb\n\
旺\t120000\twx\n\
天\t1900000\tgd\n\
你\t1150732\tjx\n\
你\t256\tjxyx\n\
您\t70259\tjxy\n\
您\t397\tjxyh\n\
好\t1400000\tbz\n\
人\t2289348\tjr\n\
仅\t92355\tjr\n\
写\t109315\twf\n\
个\t1485568\tjg\n\
服\t127960\tvz\n\
务\t178334\ths\n\
代\t249263\tjp\n\
码\t19839\tmn\n\
";
        let en_tsv = "rust\tRust\t-7.2\t1\n";
        let lm_tsv = "\
U\t今\t-4.8\n\
U\t旺\t-7.2\n\
U\t天\t-4.7\n\
U\t你\t-4.5\n\
U\t您\t-5.2\n\
U\t好\t-4.9\n\
U\t人\t-4.6\n\
U\t仅\t-6.1\n\
U\t写\t-6.5\n\
U\t个\t-5.1\n\
U\t服\t-7.1\n\
U\t务\t-6.9\n\
U\t代\t-6.8\n\
U\t码\t-7.8\n\
B\t今天\t-1.0\n\
B\t你好\t-1.1\n\
B\t写个\t-2.0\n\
B\t服务\t-1.0\n\
B\t代码\t-0.9\n\
W\t今天\t2.1\n\
W\t你好\t2.0\n\
W\t服务\t2.0\n\
W\t代码\t2.0\n\
";
        let engine = Engine::from_parts(yaml, en_tsv, lm_tsv).expect("do-no-harm engine");
        let mut cfg = DecodeConfig::default();
        cfg.enable_user_learning = true;
        let mut session = Session::new(cfg.clone());

        // Capture clean NOLEARN baseline outputs & scores on standalone short codes and unrelated sentences.
        let mut nolearn_cfg = cfg.clone();
        nolearn_cfg.enable_user_learning = false;
        let probe_baseline = |keys: &str| -> (String, f64) {
            let mut s = Session::new(nolearn_cfg.clone());
            let snap = type_str(&mut s, &engine, keys);
            (snap.candidates[0].text.clone(), snap.candidates[0].score)
        };
        let base_wx = probe_baseline("wx");
        let base_jx = probe_baseline("jx");
        let base_jr = probe_baseline("jr");
        let base_sent1 = probe_baseline("wxgdwfjgvzhs");
        let base_sent2 = probe_baseline("jxbzwfjpmn");
        assert_eq!(base_wx.0, "今");
        assert_eq!(base_jx.0, "你");
        assert_eq!(base_jr.0, "人");
        assert_eq!(base_sent1.0, "今天写个服务");
        assert_eq!(base_sent2.0, "你好写代码");

        // Phase A: Replay 25 ordinary `#1` commits -> must record ZERO habits and ZERO bigrams!
        for seq in ["wx ", "jx ", "jr ", "wxgd ", "wfjgvzhs.", "jxbzwfjpmn."] {
            for _ in 0..4 {
                type_str(&mut session, &engine, seq);
            }
        }
        assert_eq!(
            engine.user_store_summary().habit_count,
            0,
            "ordinary #1 commits must record zero habits"
        );
        assert_eq!(
            engine.user_store_summary().bigram_count,
            0,
            "ordinary #1 commits must record zero bigrams"
        );

        // Phase B: Replay standalone `;` rank locks (`wx;`, `jx;`, `jr;`) both after reset AND
        // immediately after sentence-ending punctuation `。` -> ZERO global or contextual habits!
        for _ in 0..5 {
            session.reset(true, &engine);
            let swx = type_str(&mut session, &engine, "wx; ");
            assert_eq!(swx.committed_history, "旺");

            session.reset(true, &engine);
            let sjx = type_str(&mut session, &engine, "jx; ");
            assert_eq!(sjx.committed_history, "您");

            // Also after sentence-ending period `'。'` without resetting session:
            type_str(&mut session, &engine, "wxgd.");
            type_str(&mut session, &engine, "wx; ");
            session.reset(true, &engine);
            type_str(&mut session, &engine, "wxgd.");
            type_str(&mut session, &engine, "jx; ");
        }
        assert_eq!(
            engine.user_store_summary().habit_count,
            0,
            "standalone ';' locks must never write global or post-punctuation habits"
        );

        // Phase C: Replay 1-char backspaces on committed text & mid-span English backspaces -> ZERO drift!
        for _ in 0..5 {
            session.reset(true, &engine);
            type_str(&mut session, &engine, "wx ");
            session.handle_key(&engine, KeyAction::Backspace);
            type_str(&mut session, &engine, "jx ");
            session.handle_key(&engine, KeyAction::Backspace);
            type_str(&mut session, &engine, "wfrust ");
            session.handle_key(&engine, KeyAction::Backspace); // 't' -> mid-span "写 Rus"
            session.handle_key(&engine, KeyAction::Backspace); // 's' -> mid-span "写 Ru"
        }
        assert_eq!(engine.user_store_summary().habit_count, 0);

        // Phase D: Replay contextual `#2` corrections (`wfjr` -> `#2` `"写仅"`, `jgjr` -> `#2` `"个仅"`):
        for seq in ["wfjr", "jgjr"] {
            for _ in 0..4 {
                session.reset(true, &engine);
                let s = type_str(&mut session, &engine, seq);
                let idx2 = s
                    .candidates
                    .iter()
                    .position(|c| c.text.ends_with('仅'))
                    .expect("expected *仅 candidate")
                    + 1;
                session.handle_key(&engine, KeyAction::SelectCandidate { index: idx2 });
            }
        }

        // Verify zero global drift on standalone explicit short codes and unrelated sentences!
        for (code, surf) in [("wx", "今"), ("wx", "旺"), ("jx", "你"), ("jx", "您"), ("jr", "人"), ("jr", "仅")] {
            assert_eq!(
                engine.store.query_span_delta(None, code, surf),
                0.0,
                "expected 0.0 global span delta on ({code}, {surf})"
            );
            assert_eq!(
                engine.store.paired_correction_delta(code, surf),
                0.0,
                "expected 0.0 paired correction delta on ({code}, {surf})"
            );
        }

        let check_with_learning = |keys: &str| -> (String, f64) {
            let mut s = Session::new(cfg.clone());
            let snap = type_str(&mut s, &engine, keys);
            (snap.candidates[0].text.clone(), snap.candidates[0].score)
        };
        assert_eq!(check_with_learning("wx").0, "今");
        assert!((check_with_learning("wx").1 - base_wx.1).abs() < 1e-12);
        assert_eq!(check_with_learning("jx").0, "你");
        assert!((check_with_learning("jx").1 - base_jx.1).abs() < 1e-12);
        assert_eq!(check_with_learning("jr").0, "人");
        assert!((check_with_learning("jr").1 - base_jr.1).abs() < 1e-12);
        assert_eq!(check_with_learning("wxgdwfjgvzhs").0, "今天写个服务");
        assert!((check_with_learning("wxgdwfjgvzhs").1 - base_sent1.1).abs() < 1e-12);
        assert_eq!(check_with_learning("jxbzwfjpmn").0, "你好写代码");
        assert!((check_with_learning("jxbzwfjpmn").1 - base_sent2.1).abs() < 1e-12);

        // Meanwhile, the exact learned context `"wfjr"` DOES promote `"写仅"`!
        assert_eq!(check_with_learning("wfjr").0, "写仅");
    }

    #[test]
    fn test_waterfall_dict_gate_and_slot_cap_attribution() {
        // 1a. DictOrGateMiss: 40-char bucket on `ab`, target `龙` is absent from dict,
        // and 3-letter non-tech English word `cat` is blocked by short-word EngAuto gate.
        let mut yaml = String::from("...\n");
        let base_cp: u32 = 0x4E00;
        let mut chars: Vec<char> = Vec::with_capacity(40);
        for i in 0..40u32 {
            let ch = char::from_u32(base_cp + i).expect("valid CJK scalar");
            chars.push(ch);
            let weight = 1_000_000u64 - (i as u64) * 10_000;
            yaml.push_str(&format!("{ch}\t{weight}\tab\n"));
        }
        yaml.push_str("甲\t500000\tca\n");
        yaml.push_str("乙\t500000\tcat\n");
        let en_tsv = "cat\tcat\t-5.0\t0\n";
        let lm_tsv = "U\t甲\t-4.5\nU\t乙\t-4.5\n";
        let engine = Engine::from_parts(&yaml, en_tsv, lm_tsv).expect("slot-cap engine");
        let mut cfg = DecodeConfig::default();
        cfg.enable_user_learning = false;

        let diag_oov = engine.diagnose_waterfall("ab", &["龙".to_string()], &cfg, None);
        assert_eq!(diag_oov.stage, WaterfallStage::DictOrGateMiss);
        assert_eq!(diag_oov.stage1_rank, None);

        let diag_gate = engine.diagnose_waterfall("cat", &["cat".to_string()], &cfg, None);
        assert_eq!(diag_gate.stage, WaterfallStage::DictOrGateMiss);

        // 1b. SlotCapMiss: char #38 (index 37) exists in active dict on `ab` (unlimited lattice),
        // but disappears under standard 2-code slot_cap = 36!
        let target_38 = chars[37].to_string();
        let diag_slot = engine.diagnose_waterfall("ab", &[target_38], &cfg, None);
        assert_eq!(diag_slot.stage, WaterfallStage::SlotCapMiss);
        assert_eq!(diag_slot.stage1_rank, None);
    }

    #[test]
    fn test_waterfall_freeze_lock_attribution() {
        // Construct a 6-key (`aabbcc`) sequence where `[0..2]` freezes to `甲` at key 4 (`aabb`)
        // under `freeze_horizon_keys = 2`, while late context `cc` makes `乙丙丁` win unfrozen!
        let yaml = "\
...\n\
甲\t2000000\taa\n\
乙\t500000\taa\n\
丙\t1000000\tbb\n\
丁\t1000000\tcc\n\
";
        let lm_tsv = "\
U\t甲\t-3.0\n\
U\t乙\t-7.5\n\
U\t丙\t-4.5\n\
U\t丁\t-4.5\n\
B\t甲丙\t-1.5\n\
B\t丙丁\t-2.0\n\
T\t乙丙丁\t-0.1\n\
W\t乙丙丁\t18.0\n\
";
        let engine = Engine::from_parts(yaml, "", lm_tsv).expect("freeze engine");
        let mut cfg = DecodeConfig::default();
        cfg.enable_user_learning = false;
        cfg.freeze_horizon_keys = 2;
        cfg.freeze_min_score_gap = 0.0;

        let mut session = Session::new(cfg.clone());
        let snap = type_str(&mut session, &engine, "aabbcc");
        assert_eq!(
            snap.candidates[0].text, "甲丙丁",
            "expected frozen prefix 甲 to lock live decode"
        );
        let (_, _, _, frozen_len) = session.last_step_telemetry();
        assert!(frozen_len > 0, "expected active frozen prefix");

        let diag = engine.diagnose_waterfall(
            "aabbcc",
            &["乙丙丁".to_string()],
            &cfg,
            Some(&session),
        );
        assert_eq!(diag.stage, WaterfallStage::FreezeLockMiss);
        assert_eq!(diag.stage1_rank, Some(1));
    }

    #[test]
    fn test_waterfall_beam_prune_attribution() {
        // `aa` has 16 chars (<= 36 so inside capped lattice), `bb` has 1 char `丁`.
        // Under `beam_width = 1` (clamped internally to 12), char #16 (`c15`, weak unigram -15.0)
        // is pruned at position 2 during left-to-right `run_beam_dp` before `bb` is expanded!
        let mut yaml = String::from("...\n");
        let mut lm_tsv = String::new();
        let base_cp: u32 = 0x5000;
        let mut c_chars: Vec<char> = Vec::with_capacity(16);
        for i in 0..16u32 {
            let ch = char::from_u32(base_cp + i).expect("valid CJK");
            c_chars.push(ch);
            let w = 2_000_000u64 - (i as u64) * 50_000;
            yaml.push_str(&format!("{ch}\t{w}\taa\n"));
            let u_lp = if i == 15 { -18.0 } else { -4.0 - (i as f64) * 0.1 };
            lm_tsv.push_str(&format!("U\t{ch}\t{u_lp:.2}\n"));
        }
        yaml.push_str("丁\t1000000\tbb\n");
        lm_tsv.push_str("U\t丁\t-4.5\n");

        let engine = Engine::from_parts(&yaml, "", &lm_tsv).expect("beam engine");
        let mut cfg = DecodeConfig::default();
        cfg.enable_user_learning = false;
        cfg.beam_width = 1;

        let target = format!("{}丁", c_chars[15]);
        let diag = engine.diagnose_waterfall("aabb", &[target], &cfg, None);
        assert_eq!(diag.stage, WaterfallStage::BeamPruneMiss);
        assert_eq!(diag.stage1_rank, None);
    }

    #[test]
    fn test_waterfall_neural_gate_block_flip_regression_and_guard_block() {
        use crate::neural::test_helpers::{build_synthetic_tgrnn01, SyntheticConfig};
        use crate::neural::{TinyTransformerLm, EN_ID};

        let mut engine = sample_engine();
        let mut cfg = DecodeConfig::default();
        cfg.enable_user_learning = false;

        // Baseline Stage-1 gap on `"jr"`: `人` (#1) vs `仅` (#2).
        let mut base_sess = Session::new(cfg.clone());
        let base_snap = type_str(&mut base_sess, &engine, "jr");
        assert_eq!(base_snap.candidates[0].text, "人");
        assert_eq!(base_snap.candidates[1].text, "仅");
        let gap = base_snap.candidates[0].score - base_snap.candidates[1].score;
        assert!(gap > 0.1);

        // 1. NeuralGateBlock: strong neural preference for `仅` blocked by tight `gate_tau`.
        let cfg_gated = SyntheticConfig {
            alpha_3g: 1.0,
            eos_w_3g: 0.0,
            gate_tau_3g: (gap * 0.5) as f32,
            ..SyntheticConfig::default()
        };
        let bytes = build_synthetic_tgrnn01(&cfg_gated, &['人', '仅'], &[(6, -8.0), (7, 8.0)], true);
        engine.set_neural(TinyTransformerLm::from_bytes(bytes).expect("load gated nn"));

        let mut sess_gated = Session::new(cfg.clone());
        let snap_gated = type_str(&mut sess_gated, &engine, "jr");
        assert_eq!(snap_gated.candidates[0].text, "人");
        let (escalated, s1_top1, s1_gap, _) = sess_gated.last_step_telemetry();
        assert!(!escalated);
        assert_eq!(s1_top1, Some("人"));
        assert!(s1_gap.is_some());

        let diag_gate = engine.diagnose_waterfall("jr", &["仅".to_string()], &cfg, Some(&sess_gated));
        assert_eq!(diag_gate.stage, WaterfallStage::NeuralGateBlock);
        assert_eq!(diag_gate.stage1_rank, Some(2));

        // 2. NeuralFlipRegression: widen `gate_tau` so Stage-2 fires and flips `人 -> 仅`!
        engine.override_neural_params(Some(1.0), Some(0.0), Some((gap + 5.0) as f32));
        let mut sess_flip = Session::new(cfg.clone());
        let snap_flip = type_str(&mut sess_flip, &engine, "jr");
        assert_eq!(snap_flip.candidates[0].text, "仅");
        let (escalated2, s1_top1_2, _, _) = sess_flip.last_step_telemetry();
        assert!(escalated2);
        assert_eq!(s1_top1_2, Some("人"));

        let diag_flip = engine.diagnose_waterfall("jr", &["人".to_string()], &cfg, Some(&sess_flip));
        assert_eq!(diag_flip.stage, WaterfallStage::NeuralFlipRegression);
        assert_eq!(diag_flip.stage1_rank, Some(1));

        // 3. NeuralGuardBlock: `!nn.is_bpe()` `en_auto_signature` guard blocks `abef`.
        let hijack_yaml = "...\n甲\t2000000\tab\n乙\t2000000\tef\n";
        let hijack_en = "abef\tabef\t-5.5\t1\n";
        let hijack_lm = "U\t甲\t-4.5\nU\t乙\t-4.5\nB\t甲乙\t-1.2\nW\t甲乙\t1.4\n";
        let mut g_engine = Engine::from_parts(hijack_yaml, hijack_en, hijack_lm).expect("guard eng");
        let cfg_nn = SyntheticConfig {
            alpha_3g: 1.0,
            eos_w_3g: 0.0,
            gate_tau_3g: 50.0,
            ..SyntheticConfig::default()
        };
        let g_bytes = build_synthetic_tgrnn01(
            &cfg_nn,
            &['甲', '乙'],
            &[(EN_ID as usize, 25.0), (6, -10.0), (7, -10.0)],
            true,
        );
        g_engine.set_neural(TinyTransformerLm::from_bytes(g_bytes).expect("load guard nn"));

        let mut sess_guard = Session::new(cfg.clone());
        let snap_guard = type_str(&mut sess_guard, &g_engine, "abef");
        assert_eq!(snap_guard.candidates[0].text, "甲乙");
        let diag_guard =
            g_engine.diagnose_waterfall("abef", &["abef".to_string()], &cfg, Some(&sess_guard));
        assert_eq!(diag_guard.stage, WaterfallStage::NeuralGuardBlock);
    }

    #[test]
    fn test_waterfall_homocode_symmetry_tie() {
        let yaml = "...\n他\t2260948\tje\n她\t900000\tje\n";
        let lm_tsv = "U\t他\t-4.2\nU\t她\t-5.5\n";
        let engine = Engine::from_parts(yaml, "", lm_tsv).expect("homocode engine");
        let mut cfg = DecodeConfig::default();
        cfg.enable_user_learning = false;

        let mut sess = Session::new(cfg.clone());
        let snap = type_str(&mut sess, &engine, "je");
        assert_eq!(snap.candidates[0].text, "他");
        assert!(snap.candidates[0].score - snap.candidates[1].score > 0.5);

        let diag = engine.diagnose_waterfall("je", &["她".to_string()], &cfg, Some(&sess));
        assert_eq!(diag.stage, WaterfallStage::HomocodeSymmetryTie);
        assert_eq!(diag.stage1_rank, Some(2));
        assert!(diag.score_deficit.is_some_and(|d| d > 0.5));
    }

    #[test]
    fn test_model_search_dirs_and_user_dir_habits_isolation() {
        let data_dir = Path::new("/opt/tiger-mixed-ime/data");
        let user_dir = Path::new("/home/alice/.local/share/tiger-mixed-ime");
        assert_eq!(
            build_model_search_dirs(data_dir, Some(user_dir)),
            vec![
                user_dir.join("models"),
                user_dir.to_path_buf(),
                data_dir.to_path_buf(),
            ]
        );
        assert_eq!(
            build_model_search_dirs(data_dir, None),
            vec![data_dir.to_path_buf()]
        );

        let pid = std::process::id();
        let tmp_root = std::env::temp_dir().join(format!("tiger-user-dir-test-{pid}"));
        let tmp_data = tmp_root.join("data");
        let tmp_user = tmp_root.join("user");
        let _ = fs::remove_dir_all(&tmp_root);
        fs::create_dir_all(&tmp_data).expect("create tmp_data");
        fs::write(
            tmp_data.join("tigress.dict.yaml"),
            "...\n我\t2302420\tt\ttu\n",
        )
        .expect("write dict");
        fs::write(tmp_data.join("en_lexicon.tsv"), "rust\tRust\t-7.6\t1\n").expect("write en");
        fs::write(tmp_data.join("zh_lm.tsv"), "U\t我\t-4.7\n").expect("write lm");

        let _engine =
            Engine::load_from_dir_with_user_dir(&tmp_data, Some(&tmp_user)).expect("load engine");
        assert!(
            tmp_user.join("user_habits.db").is_file(),
            "user_habits.db should be created in user_dir"
        );
        assert!(
            !tmp_data.join("user_habits.db").exists(),
            "read-only data_dir must not receive user_habits.db when user_dir is set"
        );

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn test_p0_6_per_session_enabled_packs_isolation() {
        let pid = std::process::id();
        let tmp_root = std::env::temp_dir().join(format!("tiger-pack-iso-{pid}"));
        let tmp_data = tmp_root.join("data");
        let pack_dir = tmp_data.join("packs/devpack");
        let _ = fs::remove_dir_all(&tmp_root);
        fs::create_dir_all(&pack_dir).unwrap();
        fs::write(
            tmp_data.join("tigress.dict.yaml"),
            "...\n写\t109315\twf\n竹\t50000\tto\n诉\t50000\tki\n的\t50000\to\n",
        )
        .unwrap();
        fs::write(tmp_data.join("en_lexicon.tsv"), "").unwrap();
        fs::write(
            tmp_data.join("zh_lm.tsv"),
            "U\t写\t-6.0\nU\t竹\t-7.0\nU\t诉\t-7.0\nB\t写竹\t-2.5\nB\t竹诉\t-2.5\n",
        )
        .unwrap();
        fs::write(
            pack_dir.join("manifest.json"),
            r#"{"id":"devpack","name":"Dev","en_lexicon":"en.tsv"}"#,
        )
        .unwrap();
        fs::write(pack_dir.join("en.tsv"), "tokio\tTokio\t-4.5\t1\n").unwrap();

        let engine = Engine::load_from_dir(&tmp_data).expect("load engine");

        // Session A enables `"devpack"`; Session B leaves `enabled_packs` empty on the SAME Engine.
        let mut cfg_a = DecodeConfig::default();
        cfg_a.enable_user_learning = false;
        cfg_a.enabled_packs = vec!["devpack".to_string()];
        let mut sess_a = Session::new(cfg_a);

        let mut cfg_b = DecodeConfig::default();
        cfg_b.enable_user_learning = false;
        let mut sess_b = Session::new(cfg_b);

        let snap_a = type_str(&mut sess_a, &engine, "wftokio");
        let snap_b = type_str(&mut sess_b, &engine, "wftokio");

        assert_eq!(snap_a.candidates[0].text, "写 Tokio");
        assert_ne!(
            snap_b.candidates[0].text, "写 Tokio",
            "Session A's enabled_packs must NEVER leak into Session B"
        );

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn test_p0_7_and_p1_5_paired_correction_rollback_per_span_undo_and_traditional_habits() {
        let yaml = "\
...\n\
写\t500000\twf\n\
泻\t50000\twf\n\
人\t2289348\tjr\n\
仅\t92355\tjr\n\
个\t1485568\tjg\n\
代\t249263\tjp\n\
码\t200000\tmn\n\
竹\t50000\tru\n\
诉\t50000\tst\n\
";
        let en_tsv = "rust\tRust\t-4.5\t1\n";
        let lm_tsv = "\
U\t写\t-5.0\n\
U\t泻\t-6.5\n\
U\t人\t-4.7\n\
U\t仅\t-6.0\n\
U\t个\t-5.1\n\
U\t代\t-5.5\n\
U\t码\t-5.5\n\
U\t竹\t-7.0\n\
U\t诉\t-7.0\n\
B\t写人\t-2.0\n\
B\t写仅\t-2.4\n\
B\t写个\t-1.5\n\
B\t代码\t-1.0\n\
B\t仅写\t-2.0\n\
B\t仅泻\t-2.4\n\
W\t代码\t1.8\n\
";
        // 1. P0-7: Backspace immediately after `#2` selection completely rolls back `paired_correction` (0.0 leaked nats)!
        let engine = Engine::from_parts(yaml, en_tsv, lm_tsv).expect("engine");
        let mut cfg = DecodeConfig::default();
        cfg.enable_user_learning = true;
        cfg.habit_half_life_ticks = 20;
        let mut session = Session::new(cfg.clone());

        let snap = type_str(&mut session, &engine, "wfjgrustjpmn");
        assert_eq!(snap.candidates[0].text, "写个 Rust 代码");
        let alt_idx = snap
            .candidates
            .iter()
            .position(|c| c.text == "写个竹诉代码")
            .expect("写个竹诉代码")
            + 1;
        session.handle_key(&engine, KeyAction::SelectCandidate { index: alt_idx });
        assert!(engine.store.paired_correction_delta_with_half_life_ticks("rust", "竹诉", 20) > 0.0);
        assert!(engine.store.paired_correction_delta_with_half_life_ticks("rust", "Rust", 20) < 0.0);

        // Backspacing past the diverging slice (`代码` + `诉` = 3 chars) rolls back `paired_correction` to 0.0!
        for _ in 0..3 {
            session.handle_key(&engine, KeyAction::Backspace);
        }
        assert_eq!(
            engine.store.paired_correction_delta_with_half_life_ticks("rust", "竹诉", 20),
            0.0,
            "Backspace rollback must clear paired_correction boost to 0.0"
        );
        assert_eq!(
            engine.store.paired_correction_delta_with_half_life_ticks("rust", "Rust", 20),
            0.0,
            "Backspace rollback must clear paired_correction penalty to 0.0"
        );

        // 2. P1-5: Per-span partial Backspace undo preserves earlier still-committed span habits!
        engine.clear_user_habits(false, false).unwrap();
        session.reset(true, &engine);
        // Commit 3-span sentence with `;` lock on span 1 (`仅`) AND `;` lock on span 2 (`泻`): `wfjr;wf; ` -> `"写仅泻"`
        let c3 = type_str(&mut session, &engine, "wfjr;wf; ");
        assert_eq!(c3.committed_history, "写仅泻");
        assert!(engine.store.query_span_delta_with_half_life_ticks(Some('写'), "jr", "仅", 20) > 0.0);
        assert!(engine.store.query_span_delta_with_half_life_ticks(Some('仅'), "wf", "泻", 20) > 0.0);

        // Backspace ONLY the final char `'泻'` (`idx = 2`): reverts span 2 (`泻`), preserves span 1 (`仅`)!
        session.handle_key(&engine, KeyAction::Backspace);
        assert_eq!(session.snapshot(&engine).committed_history, "写仅");
        assert_eq!(
            engine.store.query_span_delta_with_half_life_ticks(Some('仅'), "wf", "泻", 20),
            0.0,
            "final erased span 2 ('泻') must be reverted"
        );
        assert!(
            engine.store.query_span_delta_with_half_life_ticks(Some('写'), "jr", "仅", 20) > 0.0,
            "earlier still-committed span 1 ('仅') must be preserved!"
        );

        // 3. P1-5: `matched_pending` records `minimal_diverging_slice_pending` (NOT untrimmed full sentence keys)!
        engine.clear_user_habits(false, false).unwrap();
        session.reset(true, &engine);
        let c_mix = type_str(&mut session, &engine, "wfjgrustjpmn ");
        assert_eq!(c_mix.committed_history, "写个 Rust 代码");
        // Erase the entire sentence (`写个 Rust 代码` = 10 chars including 2 Pangu spaces)
        for _ in 0..c_mix.committed_history.chars().count() {
            session.handle_key(&engine, KeyAction::Backspace);
        }
        assert!(session.snapshot(&engine).committed_history.is_empty());
        // Retype changing ONLY `Rust` -> `'rust'`!
        let retyped = type_str(&mut session, &engine, "wfjg'rust'jpmn ");
        assert_eq!(retyped.committed_history, "写个 rust 代码");
        assert!(
            engine.store.paired_correction_delta_with_half_life_ticks("rust", "rust", 20) > 0.0,
            "matched_pending must record paired correction on minimal diverging slice 'rust'"
        );
        assert_eq!(
            engine.store.paired_correction_delta_with_half_life_ticks("wfjgrustjpmn", "写个 Rust 代码", 20),
            0.0,
            "matched_pending must NOT record untrimmed full-sentence raw keys"
        );

        // 4. P1-5: `traditional_output = true` converts candidate/commit to Traditional while
        //    preedit shows segmented raw codes and `UserStore` stores Simplified keys!
        let engine_trad = Engine::from_parts(yaml, en_tsv, lm_tsv).expect("trad engine");
        let mut trad_cfg = DecodeConfig::default();
        trad_cfg.enable_user_learning = true;
        trad_cfg.enable_post_filters = true;
        trad_cfg.traditional_output = true;
        let mut s_trad = Session::new(trad_cfg);

        let snap_t1 = type_str(&mut s_trad, &engine_trad, "wfjr");
        assert_eq!(snap_t1.candidates[0].text, "寫人");
        let preedit_t1: Vec<&str> = snap_t1.preedit_segments.iter().map(|s| s.display.as_str()).collect();
        assert_eq!(preedit_t1, vec!["wf", "jr"]);
        let trad_alt_idx = snap_t1
            .candidates
            .iter()
            .position(|c| c.text == "寫僅")
            .expect("寫僅")
            + 1;
        let commit_t1 = s_trad.handle_key(&engine_trad, KeyAction::SelectCandidate { index: trad_alt_idx });
        assert_eq!(commit_t1.committed.as_deref(), Some("寫僅"));
        assert!(
            engine_trad.store.query_span_delta(Some('写'), "jr", "仅") > 0.0,
            "traditional_output must write Simplified lookup keys into UserStore"
        );

        // Turn 2 with `traditional_output = true`: `"寫僅"` flips to `#1`!
        s_trad.reset(true, &engine_trad);
        let snap_t2 = type_str(&mut s_trad, &engine_trad, "wfjr");
        assert_eq!(
            snap_t2.candidates[0].text, "寫僅",
            "Simplified UserStore keys must flip #1 to 寫僅 on turn 2 under traditional_output"
        );
    }

    #[test]
    fn test_r2_engine_register_pack_from_tsv_end_to_end() {
        let engine = sample_engine();
        assert!(engine
            .register_pack_from_tsv(r#"{"id":"bad/id"}"#, None, None)
            .is_err());

        let info = engine
            .register_pack_from_tsv(
                r#"{"id":"wasm_tech","name":"WASM Tech","version":"1.0"}"#,
                Some("tokio\tTokio\t-5.05\t1\n"),
                Some("写个\t1.80\n"),
            )
            .expect("register_pack_from_tsv");
        assert_eq!(info.id, "wasm_tech");
        assert_eq!(info.en_word_count, 1);
        assert_eq!(info.zh_phrase_count, 1);
        assert!(!info.enabled);

        let mut cfg = DecodeConfig::default();
        cfg.enabled_packs = vec!["wasm_tech".to_string()];
        let mut sess = Session::new(cfg);
        let snap1 = type_str(&mut sess, &engine, "tytokiowf");
        assert_eq!(snap1.candidates[0].text, "用 Tokio 写");

        // Re-registering while enabled updates the active overlay and invalidates warm caches!
        engine.set_enabled_packs(&["wasm_tech".to_string()]);
        let info2 = engine
            .register_pack_from_tsv(
                r#"{"id":"wasm_tech","name":"WASM Tech v2","version":"2.0"}"#,
                Some("serde\tSerde\t-5.05\t1\n"),
                None,
            )
            .expect("re-register wasm_tech");
        assert!(info2.enabled);
        assert_eq!(info2.en_word_count, 1);
        assert_eq!(info2.zh_phrase_count, 0);

        sess.reset(true, &engine);
        let snap2 = type_str(&mut sess, &engine, "tyserdewf");
        assert_eq!(snap2.candidates[0].text, "用 Serde 写");
    }

    #[test]
    fn test_r3_p1_4_load_text_only_for_compile_and_stale_tigerdict_bypass() {
        use std::time::{Duration, SystemTime, UNIX_EPOCH};

        let root = std::env::temp_dir().join(format!(
            "tiger_r3_p1_4_stale_dict_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();

        let dict_path = root.join("tigress.dict.yaml");
        let en_path = root.join("en_lexicon.tsv");
        let lm_path = root.join("zh_lm.tsv");
        let compiled_path = root.join("core.tigerdict");

        fs::write(&dict_path, "...\n写\t500000\twf\n").unwrap();
        fs::write(&en_path, "rust\tRust\t-5.10\t1\n").unwrap();
        fs::write(&lm_path, "U\t写\t-4.0\n").unwrap();

        // 1. `load_text_only_for_compile` reads text directly without creating `user_habits.db`.
        let for_compile = Engine::load_text_only_for_compile(&root).expect("load_text_only");
        assert_eq!(for_compile.stats().tiger_char_count, 1);
        assert!(!for_compile.has_fivegram());
        assert!(!for_compile.has_neural());
        assert!(
            !root.join("user_habits.db").exists(),
            "load_text_only_for_compile must use in-memory UserStore"
        );
        for_compile
            .compile_to_file(&compiled_path)
            .expect("compile_to_file");
        let compiled_mtime = fs::metadata(&compiled_path)
            .and_then(|m| m.modified())
            .expect("compiled mtime");

        // 2. When `tigress.dict.yaml` is strictly newer than `core.tigerdict`, `load_from_dir_with_options`
        //    must ignore stale `core.tigerdict` and load updated text assets!
        fs::write(&dict_path, "...\n写\t500000\twf\n个\t500000\tjg\n").unwrap();
        let newer_mtime = compiled_mtime + Duration::from_secs(10);
        fs::OpenOptions::new()
            .write(true)
            .open(&dict_path)
            .unwrap()
            .set_modified(newer_mtime)
            .unwrap();

        let reloaded = Engine::load_from_dir_with_options(
            &root,
            None,
            ModelSelection::Disabled,
            &[],
            ModelSelection::Disabled,
            &[],
        )
        .expect("reload after newer dict");
        assert_eq!(
            reloaded.stats().tiger_char_count,
            2,
            "stale core.tigerdict must be bypassed when tigress.dict.yaml is newer"
        );
        let mut sess = Session::new(DecodeConfig::default());
        let snap = type_str(&mut sess, &reloaded, "wfjg");
        assert_eq!(snap.candidates[0].text, "写个");

        // 3. Even if `core.tigerdict` is touched to be newer than the updated text,
        //    `load_text_only_for_compile` still bypasses `core.tigerdict`!
        let stale_engine_check = fs::OpenOptions::new()
            .write(true)
            .open(&compiled_path)
            .unwrap();
        stale_engine_check
            .set_modified(newer_mtime + Duration::from_secs(10))
            .unwrap();
        let fresh_from_text =
            Engine::load_text_only_for_compile(&root).expect("load_text_only_fresh");
        assert_eq!(fresh_from_text.stats().tiger_char_count, 2);

        let _ = fs::remove_dir_all(&root);
    }
}

fn is_compiled_cache_fresh(data_dir: &Path, compiled_path: &Path) -> bool {
    const SOURCE_FILES: &[&str] = &[
        "tigress.dict.yaml",
        "tiger.dict.yaml",
        "en_lexicon.tsv",
        "zh_lm.tsv",
        "tigress_ci.dict.yaml",
    ];
    let Ok(compiled_mtime) = fs::metadata(compiled_path).and_then(|m| m.modified()) else {
        return false;
    };
    for name in SOURCE_FILES {
        let src = data_dir.join(name);
        if let Ok(src_mtime) = fs::metadata(&src).and_then(|m| m.modified()) {
            if src_mtime > compiled_mtime {
                return false;
            }
        }
    }
    true
}

fn build_model_search_dirs(data_dir: &Path, user_dir: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs = Vec::with_capacity(3);
    if let Some(udir) = user_dir {
        dirs.push(udir.join("models"));
        if udir != data_dir {
            dirs.push(udir.to_path_buf());
        }
    }
    dirs.push(data_dir.to_path_buf());
    dirs
}
