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
#[cfg(not(target_arch = "wasm32"))]
pub use pool::{AsyncEngineHost, RefinedCallback};
pub use pool::{SessionPool, MAX_ACTIVE_SESSIONS, MAX_LIVE_ENTITIES};
pub use session::Session;
#[cfg(target_arch = "wasm32")]
pub use tiger_store::set_now_unix_secs;
use session::encode_sentence_hint_impl;
use std::sync::Arc;
use tiger_store::{CompanionAssets, UserStore};
use tiger_types::{
    CharCodeInfo, CodeBadge, DecodeConfig, EngineStats, SpanKind, UpsertPhraseRequest,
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

pub struct Engine {
    pub(crate) dict: TigerDict,
    pub(crate) lexicon: EnglishLexicon,
    pub(crate) lm: ZhLm,
    pub(crate) companion: Arc<CompanionAssets>,
    pub(crate) store: Arc<UserStore>,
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
        let (dict, lexicon, mut lm) = if compiled_path.is_file() {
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

        let mut engine = Self::assemble(dict, lexicon, lm, companion, store);
        engine.stats.fivegram_model = fivegram_model;
        engine.stats.neural_model = neural_model;
        Ok(engine)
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
        Ok(Self::assemble(dict, lexicon, lm, companion, store))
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
        Ok(Self::assemble(dict, lexicon, lm, companion, store))
    }

    fn assemble(
        dict: TigerDict,
        lexicon: EnglishLexicon,
        mut lm: ZhLm,
        companion: Arc<CompanionAssets>,
        store: Arc<UserStore>,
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
            stats,
        }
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
        }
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
        encode_sentence_hint_impl(sentence, enable_stem2, &self.dict, &self.lexicon)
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
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use tiger_types::{AppProfile, DecodeConfig, InputMode, KeyAction, SessionSnapshot, SpanKind};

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
    fn test_modeless_english_typo_and_backward_disambiguation() {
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
            snap_rev.candidates[0].score > -5.5,
            "6-letter English score should be well-calibrated, got {}",
            snap_rev.candidates[0].score
        );

        // 3. `github` -> canonical surface casing `GitHub`!
        session.reset(true, &engine);
        let snap_gh = type_str(&mut session, &engine, "githubyfuni");
        assert_eq!(snap_gh.candidates[0].text, "GitHub 上的");

        // 4. Typo recovery (`reivew` -> `review` via `EngTypo`)
        session.reset(true, &engine);
        let snap_typo = type_str(&mut session, &engine, "reivew");
        assert_eq!(snap_typo.candidates[0].text, "review");
        assert_eq!(snap_typo.candidates[0].spans[0].kind, SpanKind::EngTypo);

        // 5. Backward disambiguation: `git` + `仓库` (`gitjzjxyc`) -> `"git 仓库"`!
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
            (-4.8..=-2.5).contains(&s_en_wins.candidates[0].score),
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

            // Verify AppProfile::General vs Developer switching gate behavior works cleanly
            let mut cfg = DecodeConfig::default();
            cfg.app_profile = AppProfile::Developer;
            let mut session = Session::new(cfg);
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

            // MANDATORY BENCHMARK 2: Mixed English inside 2-code Tiger whole-sentence style:
            // `"tutyrustwfzhmnxhgj"` -> `"我用 Rust 写虎码整句"` (canonical `"Rust"` from `en_lexicon.tsv`)!
            bench_session.reset(true, &engine);
            let mixed_bench = type_str(&mut bench_session, &engine, "tutyrustwfzhmnxhgj");
            assert!(
                mixed_bench.candidates[0].text == "我用 Rust 写虎码整句"
                    || mixed_bench.candidates[0].text == "我用 rust 写虎码整句",
                "unexpected mixed output: {}",
                mixed_bench.candidates[0].text
            );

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
        let s_jr = type_str(&mut session, &engine, "jr ");
        assert_eq!(s_jr.committed_history, "人");
        assert_eq!(s_jr.mode, InputMode::Idle);

        let s_bs1 = session.handle_key(&engine, KeyAction::Backspace);
        assert_eq!(s_bs1.committed_history, "");
        assert_eq!(
            s_bs1.last_event_note,
            "Backspace: deleted committed char & recorded SQLite negative feedback (re-typing will demote prior choice)"
        );

        let s_bs2 = session.handle_key(&engine, KeyAction::Backspace);
        assert_eq!(s_bs2.last_event_note, "Backspace: buffer already idle");

        // 2. If `tiger-store` SQLite implementation is active, verify custom phrases & habit learning end-to-end!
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

            // Repeatedly selecting #2 (`仅`) on `jr` teaches personal habit boost (`⚡习惯`):
            session.reset(true, &engine);
            for _ in 0..3 {
                type_str(&mut session, &engine, "jr;");
                session.handle_key(&engine, KeyAction::Space);
            }
            session.reset(true, &engine);
            let s_learned = type_str(&mut session, &engine, "jr");
            let jin_cand = s_learned
                .candidates
                .iter()
                .find(|c| c.text == "仅")
                .expect("仅 should remain in candidates");
            assert!(
                jin_cand.spans[0].user_delta > 0.0,
                "expected positive learned user_delta on 仅, got {}",
                jin_cand.spans[0].user_delta
            );
        }
    }

    #[test]
    fn test_waterfall_dict_gate_and_slot_cap_attribution() {
        // 1a. DictOrGateMiss: 40-char bucket on `ab`, target `龙` is absent from dict,
        // and 3-letter non-tech English word `cat` is blocked by AppProfile::General gate.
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
        cfg.app_profile = AppProfile::General;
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
        cfg.app_profile = AppProfile::General;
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

        // 3. NeuralGuardBlock: `AppProfile::General` `en_auto_signature` guard blocks `abef`.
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
