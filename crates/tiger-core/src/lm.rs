use std::collections::HashMap;
use tiger_types::SpanKind;
use crate::dict::TigerDict;
pub use crate::fivegram::FivegramProbCache;
use crate::fivegram::{FivegramLm, EOS_CP};
use crate::neural::TinyTransformerLm;
use crate::packs::PackOverlay;

/// Hybrid context token: a single Chinese char is `Zh(c)`, and an ENTIRE English span
/// (`EngAuto`, `EngCap`, `EngVerbatim`) collapses to a single `En` token so
/// multi-letter English words never flush Chinese left-context!
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ContextToken {
    Bos,
    Zh(char),
    En,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CharLmMeta {
    pub ln_true_u: f64,
    pub ln_kn_u: f64,
    pub ln_bow1: f64,
    pub ln_bos_bi: f64,
    pub ln_eos: f64,
}

impl CharLmMeta {
    pub const fn from_legacy_unigram(ln_true_u: f64) -> Self {
        Self {
            ln_true_u,
            ln_kn_u: ln_true_u,
            ln_bow1: -1.35,
            ln_bos_bi: ln_true_u,
            ln_eos: 0.0,
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct ZhStepBreakdown {
    /// Exact total score (`ngram_ln_prob + seg_delta`), identical to `score_zh_5g*` / `score_zh_char`.
    pub total: f64,
    /// Pure n-gram conditional log-probability (`base` in 5g, `base_ln` in 3g) without lexical `W` or OOV guard.
    pub ngram_ln_prob: f64,
    /// Lexical `W` cohesion / rescue bonus minus OOV guard (`total - ngram_ln_prob`).
    pub seg_delta: f64,
    /// Positive lexical compound cohesion `best_w` (`0.0` if no `words_short` compound matched).
    pub matched_word_w: f64,
    /// Highest matched n-gram order (`0` for `<unk>`, `1..=5` in 5g; `1..=3` in 3g).
    pub matched_order: u8,
    /// Available CJK/BOS history depth queried (`0..=4` in 5g; `0..=2` in 3g).
    pub hist_depth: u8,
}

const COMPOUND2_MIN_W: f64 = 1.05;
const COMPOUND2_MAX_PER_KEY: usize = 6;
const COMPOUND2_MAX_SLOT_RANK: usize = 36;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Compound2Entry {
    pub c1: char,
    pub c2: char,
    pub kind1: SpanKind,
    pub cruise_only1: bool,
    pub dict_rank1: u16,
    pub kind2: SpanKind,
    pub cruise_only2: bool,
    pub dict_rank2: u16,
}

pub struct ZhLm {
    char_meta: HashMap<char, CharLmMeta>,
    has_kn_meta: bool,
    bigrams: HashMap<(char, char), f64>,
    trigrams: HashMap<(char, char, char), f64>,
    words_short: HashMap<[char; 5], f64>,
    pair_cohesion: HashMap<(char, char), f32>,
    max_pair_cohesion_first: HashMap<char, f32>,
    compound2_index: HashMap<[u8; 4], Box<[Compound2Entry]>>,
    x_left: HashMap<char, f64>,
    x_right: HashMap<char, f64>,
    pub fivegram: Option<FivegramLm>,
    pub neural: Option<TinyTransformerLm>,
    pub bigram_count: usize,
    pub trigram_count: usize,
    pub phrase_count: usize,
}

impl ZhLm {
    pub fn from_tsv(content: &str) -> Self {
        let mut char_meta = HashMap::new();
        let mut has_kn_meta = false;
        let mut bigrams = HashMap::new();
        let mut trigrams = HashMap::new();
        let mut words_short = HashMap::new();
        let mut long_word_count = 0usize;
        let mut x_left = HashMap::new();
        let mut x_right = HashMap::new();

        for raw_line in content.lines() {
            let line = raw_line.trim_end_matches('\r').trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() < 3 {
                continue;
            }
            match parts[0].trim() {
                "U" => {
                    let mut chars = parts[1].chars();
                    if let (Some(c), None) = (chars.next(), chars.next()) {
                        let parsed_kn = if parts.len() >= 7 {
                            match (
                                parts[2].trim().parse::<f64>(),
                                parts[3].trim().parse::<f64>(),
                                parts[4].trim().parse::<f64>(),
                                parts[5].trim().parse::<f64>(),
                                parts[6].trim().parse::<f64>(),
                            ) {
                                (
                                    Ok(ln_true_u),
                                    Ok(ln_kn_u),
                                    Ok(ln_bow1),
                                    Ok(ln_bos_bi),
                                    Ok(ln_eos),
                                ) if ln_true_u.is_finite()
                                    && ln_kn_u.is_finite()
                                    && ln_bow1.is_finite()
                                    && ln_bos_bi.is_finite()
                                    && ln_eos.is_finite() =>
                                {
                                    Some(CharLmMeta {
                                        ln_true_u,
                                        ln_kn_u,
                                        ln_bow1,
                                        ln_bos_bi,
                                        ln_eos,
                                    })
                                }
                                _ => None,
                            }
                        } else {
                            None
                        };
                        if let Some(meta) = parsed_kn {
                            char_meta.insert(c, meta);
                            has_kn_meta = true;
                        } else if let Ok(val) = parts[2].trim().parse::<f64>() {
                            if val.is_finite() {
                                char_meta.insert(c, CharLmMeta::from_legacy_unigram(val));
                            }
                        }
                    }
                }
                "B" => {
                    let mut chars = parts[1].chars();
                    if let (Some(c1), Some(c2), None) = (chars.next(), chars.next(), chars.next())
                    {
                        if let Ok(val) = parts[2].trim().parse::<f64>() {
                            bigrams.insert((c1, c2), val);
                        }
                    }
                }
                "T" => {
                    let mut chars = parts[1].chars();
                    if let (Some(c1), Some(c2), Some(c3), None) =
                        (chars.next(), chars.next(), chars.next(), chars.next())
                    {
                        if let Ok(val) = parts[2].trim().parse::<f64>() {
                            trigrams.insert((c1, c2, c3), val);
                        }
                    }
                }
                "W" => {
                    let word = parts[1].trim();
                    if let Ok(val) = parts[2].trim().parse::<f64>() {
                        let chars: Vec<char> = word.chars().collect();
                        if (2..=5).contains(&chars.len()) {
                            let mut key = ['\0'; 5];
                            for (i, &c) in chars.iter().enumerate() {
                                key[i] = c;
                            }
                            let cur = words_short.entry(key).or_insert(val);
                            if val > *cur {
                                *cur = val;
                            }
                        } else if chars.len() > 5 {
                            long_word_count += 1;
                        }
                    }
                }
                "X" => {
                    if parts.len() >= 4 {
                        let side = parts[1].trim();
                        let mut chars = parts[2].chars();
                        if let (Some(c), None) = (chars.next(), chars.next()) {
                            if let Ok(val) = parts[3].trim().parse::<f64>() {
                                match side {
                                    "L" => {
                                        x_left.insert(c, val);
                                    }
                                    "R" => {
                                        x_right.insert(c, val);
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        let bigram_count = bigrams.len();
        let trigram_count = trigrams.len();
        let phrase_count = words_short.len() + long_word_count;

        let mut lm = Self {
            char_meta,
            has_kn_meta,
            bigrams,
            trigrams,
            words_short,
            pair_cohesion: HashMap::new(),
            max_pair_cohesion_first: HashMap::new(),
            compound2_index: HashMap::new(),
            x_left,
            x_right,
            fivegram: None,
            neural: None,
            bigram_count,
            trigram_count,
            phrase_count,
        };
        lm.rebuild_pair_cohesion_index();
        lm
    }

    #[allow(dead_code)]
    pub(crate) fn char_meta_map(&self) -> &HashMap<char, CharLmMeta> {
        &self.char_meta
    }

    #[allow(dead_code)]
    pub(crate) fn has_kn_meta(&self) -> bool {
        self.has_kn_meta
    }

    #[allow(dead_code)]
    pub(crate) fn bigrams(&self) -> &HashMap<(char, char), f64> {
        &self.bigrams
    }

    #[allow(dead_code)]
    pub(crate) fn trigrams(&self) -> &HashMap<(char, char, char), f64> {
        &self.trigrams
    }

    #[allow(dead_code)]
    pub(crate) fn words_short(&self) -> &HashMap<[char; 5], f64> {
        &self.words_short
    }

    #[allow(dead_code)]
    pub(crate) fn x_left(&self) -> &HashMap<char, f64> {
        &self.x_left
    }

    #[allow(dead_code)]
    pub(crate) fn x_right(&self) -> &HashMap<char, f64> {
        &self.x_right
    }

    #[allow(dead_code)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_compiled_parts(
        char_meta: HashMap<char, CharLmMeta>,
        has_kn_meta: bool,
        bigrams: HashMap<(char, char), f64>,
        trigrams: HashMap<(char, char, char), f64>,
        words_short: HashMap<[char; 5], f64>,
        x_left: HashMap<char, f64>,
        x_right: HashMap<char, f64>,
        phrase_count: usize,
    ) -> Self {
        let bigram_count = bigrams.len();
        let trigram_count = trigrams.len();
        let phrase_count = phrase_count.max(words_short.len());
        let mut lm = Self {
            char_meta,
            has_kn_meta,
            bigrams,
            trigrams,
            words_short,
            pair_cohesion: HashMap::new(),
            max_pair_cohesion_first: HashMap::new(),
            compound2_index: HashMap::new(),
            x_left,
            x_right,
            fivegram: None,
            neural: None,
            bigram_count,
            trigram_count,
            phrase_count,
        };
        lm.rebuild_pair_cohesion_index();
        lm
    }

    fn rebuild_pair_cohesion_index(&mut self) {
        self.pair_cohesion.clear();
        self.max_pair_cohesion_first.clear();
        for (&key, &w) in &self.words_short {
            let c0 = key[0];
            let c1 = key[1];
            if c0 == '\0' || c1 == '\0' {
                continue;
            }
            let wlen = key.iter().filter(|&&c| c != '\0').count();
            let eff = if wlen == 2 {
                w as f32
            } else {
                (0.78 * w) as f32
            };
            if eff >= 0.80 {
                self.pair_cohesion
                    .entry((c0, c1))
                    .and_modify(|v| *v = v.max(eff))
                    .or_insert(eff);
                self.max_pair_cohesion_first
                    .entry(c0)
                    .and_modify(|v| *v = v.max(eff))
                    .or_insert(eff);
            }
            if wlen >= 3 && key[2] != '\0' {
                let eff2 = (0.70 * w) as f32;
                if eff2 >= 0.85 {
                    self.pair_cohesion
                        .entry((c1, key[2]))
                        .and_modify(|v| *v = v.max(eff2))
                        .or_insert(eff2);
                    self.max_pair_cohesion_first
                        .entry(c1)
                        .and_modify(|v| *v = v.max(eff2))
                        .or_insert(eff2);
                }
            }
            if wlen == 4 && key[3] != '\0' {
                let eff3 = (0.70 * w) as f32;
                if eff3 >= 0.85 {
                    self.pair_cohesion
                        .entry((key[2], key[3]))
                        .and_modify(|v| *v = v.max(eff3))
                        .or_insert(eff3);
                    self.max_pair_cohesion_first
                        .entry(key[2])
                        .and_modify(|v| *v = v.max(eff3))
                        .or_insert(eff3);
                }
            }
        }
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn max_pair_cohesion(&self, c1: char) -> f32 {
        self.max_pair_cohesion_first.get(&c1).copied().unwrap_or(0.0)
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn pair_cohesion(&self, c1: char, c2: char) -> f32 {
        self.pair_cohesion.get(&(c1, c2)).copied().unwrap_or(0.0)
    }

    /// Build 4-key (`2+2`) compound lattice bridge index for `2code` cruise mode.
    /// Indexes 2-char CJK words (`W >= 1.05`) where at least one char has 2-code `dict_rank >= 3`,
    /// retaining up to top 6 compounds per 4-byte ASCII key sorted descending by `w + 0.25 * (u(c1) + u(c2))`.
    pub(crate) fn build_compound2_index(&mut self, dict: &TigerDict) {
        self.compound2_index.clear();
        let char_2codes = dict.collect_char_2codes(COMPOUND2_MAX_SLOT_RANK);
        if char_2codes.is_empty() {
            return;
        }

        let mut buckets: HashMap<[u8; 4], Vec<(f64, Compound2Entry)>> = HashMap::new();
        for (&key, &w) in &self.words_short {
            if w < COMPOUND2_MIN_W || key[0] == '\0' || key[1] == '\0' || key[2] != '\0' {
                continue;
            }
            let c1 = key[0];
            let c2 = key[1];
            if !is_cjk_char(c1) || !is_cjk_char(c2) {
                continue;
            }
            let (Some(codes1), Some(codes2)) = (char_2codes.get(&c1), char_2codes.get(&c2)) else {
                continue;
            };
            let u1 = self.unigram_ln_prob(c1, dict);
            let u2 = self.unigram_ln_prob(c2, dict);
            let priority = w + 0.25 * (u1 + u2);

            for &(code1, rank1, kind1, cruise_only1) in codes1 {
                for &(code2, rank2, kind2, cruise_only2) in codes2 {
                    if rank1 <= 2 && rank2 <= 2 {
                        continue;
                    }
                    let key4 = [code1[0], code1[1], code2[0], code2[1]];
                    buckets.entry(key4).or_default().push((
                        priority,
                        Compound2Entry {
                            c1,
                            c2,
                            kind1,
                            cruise_only1,
                            dict_rank1: rank1,
                            kind2,
                            cruise_only2,
                            dict_rank2: rank2,
                        },
                    ));
                }
            }
        }

        self.compound2_index.reserve(buckets.len());
        for (key4, mut list) in buckets {
            list.sort_by(|(pa, a), (pb, b)| {
                pb.total_cmp(pa)
                    .then_with(|| a.c1.cmp(&b.c1))
                    .then_with(|| a.c2.cmp(&b.c2))
                    .then_with(|| a.dict_rank1.cmp(&b.dict_rank1))
                    .then_with(|| a.dict_rank2.cmp(&b.dict_rank2))
            });
            let mut kept: Vec<Compound2Entry> =
                Vec::with_capacity(list.len().min(COMPOUND2_MAX_PER_KEY));
            for (_, entry) in list {
                if kept.iter().any(|e| e.c1 == entry.c1 && e.c2 == entry.c2) {
                    continue;
                }
                kept.push(entry);
                if kept.len() >= COMPOUND2_MAX_PER_KEY {
                    break;
                }
            }
            if !kept.is_empty() {
                self.compound2_index.insert(key4, kept.into_boxed_slice());
            }
        }
    }

    #[inline]
    pub(crate) fn lookup_compound2(&self, key4: [u8; 4]) -> &[Compound2Entry] {
        self.compound2_index
            .get(&key4)
            .map(|b| &**b)
            .unwrap_or(&[])
    }

    pub fn set_fivegram(&mut self, fg: FivegramLm) {
        self.fivegram = Some(fg);
    }

    #[inline]
    pub fn has_fivegram(&self) -> bool {
        self.fivegram.is_some()
    }

    pub fn set_neural(&mut self, nn: TinyTransformerLm) {
        self.neural = Some(nn);
    }

    #[inline]
    pub fn has_neural(&self) -> bool {
        self.neural.is_some()
    }

    #[inline]
    pub fn is_oov_or_ext_5g(&self, ch: char) -> bool {
        self.fivegram
            .as_ref()
            .is_some_and(|fg| (ch as u32) > 0x9FFF || !fg.is_known_cp(ch as u32))
    }

    #[inline]
    pub fn is_common_char_for_2code(&self, ch: char) -> bool {
        if (ch as u32) > 0x9FFF {
            return false;
        }
        if let Some(fg) = &self.fivegram {
            if fg.freq_rank(ch as u32) <= 4500 {
                return true;
            }
        }
        self.char_meta
            .get(&ch)
            .is_some_and(|m| m.ln_true_u > -8.8)
    }

    #[inline]
    fn word_cohesion_with_overlay(
        &self,
        key: &[char; 5],
        pack_overlay: Option<&PackOverlay>,
    ) -> Option<f64> {
        let base = self.words_short.get(key).copied();
        let pack = pack_overlay.and_then(|po| {
            let key6 = [key[0], key[1], key[2], key[3], key[4], '\0'];
            po.zh_phrase_weight(&key6)
        });
        match (base, pack) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    #[inline]
    fn word_cohesion_6_with_overlay(
        &self,
        key: &[char; 6],
        pack_overlay: Option<&PackOverlay>,
    ) -> Option<f64> {
        let base = if key[5] == '\0' {
            self.words_short
                .get(&[key[0], key[1], key[2], key[3], key[4]])
                .copied()
        } else {
            None
        };
        let pack = pack_overlay.and_then(|po| po.zh_phrase_weight(key));
        match (base, pack) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn apply_oov_compound_rescue_with_match(
        &self,
        base: f64,
        matched_order: u8,
        hist_depth: u8,
        ch: char,
        zh_tail: &[char],
        zh_tail_len: u8,
        pack_overlay: Option<&PackOverlay>,
    ) -> (f64, f64) {
        // OOV & pruned-backoff compound rescue:
        // - When the 5-gram has NO observed bigram (`!observed`), apply full OOV rescue.
        // - When the 5-gram hits a full 4/5-gram (`matched_order >= 4`), cap lexical boost at `<= 0.60`
        //   so unpruned 5-grams never double-count.
        // - When a compact/pruned 5-gram backs off (`matched_order <= 2` despite `hist_depth >= 2`,
        //   or `matched_order < best_w_len` inside a `>= 3`-char word), apply a monotonic `W` boost
        //   proportional to backoff severity.
        let tlen = (zh_tail_len as usize).min(zh_tail.len()).min(5);
        let mut best_w = 0.0_f64;
        let mut best_w_len = 0_u8;
        if tlen >= 1 {
            let prev_c = zh_tail[tlen - 1];
            let observed = self
                .fivegram
                .as_ref()
                .is_some_and(|fg| fg.has_bigram(prev_c as u32, ch as u32));
            for prefix_take in 1..=tlen {
                let start = tlen - prefix_take;
                let cohesion = if prefix_take == 5 {
                    if pack_overlay.is_none() {
                        None
                    } else {
                        let key6 = [
                            zh_tail[start],
                            zh_tail[start + 1],
                            zh_tail[start + 2],
                            zh_tail[start + 3],
                            zh_tail[start + 4],
                            ch,
                        ];
                        self.word_cohesion_6_with_overlay(&key6, pack_overlay)
                    }
                } else {
                    let mut key = ['\0'; 5];
                    for j in 0..prefix_take {
                        key[j] = zh_tail[start + j];
                    }
                    key[prefix_take] = ch;
                    self.word_cohesion_with_overlay(&key, pack_overlay)
                };
                if let Some(b) = cohesion {
                    let wlen = prefix_take as u8 + 1;
                    if b > best_w || (b == best_w && wlen > best_w_len) {
                        best_w = b;
                        best_w_len = wlen;
                    }
                }
            }
            if !observed {
                if best_w >= 1.2 {
                    return (base + 4.6 + 0.5 * (best_w - 1.2), best_w);
                } else if best_w >= 0.72 {
                    return (base + 3.2 + 1.5 * (best_w - 0.72), best_w);
                } else if best_w >= 0.45 {
                    return (base + 1.6 + 3.2 * (best_w - 0.45), best_w);
                }
            } else if best_w >= 2.08 && matched_order < 4 {
                let extra = if matched_order <= 2 && hist_depth >= 2 {
                    2.05
                } else {
                    1.20
                };
                return (base.max(-3.0) + extra, best_w);
            } else {
                let gentle = if best_w >= 0.68 {
                    ((best_w - 0.62) * 0.58).clamp(0.0, 0.60)
                } else {
                    0.0
                };
                let backoff_word_boost = if best_w >= 0.52 && matched_order < 4 {
                    let inside_long_word = best_w_len >= 3 && matched_order < best_w_len;
                    if inside_long_word {
                        ((best_w - 0.45) * 1.45 + 0.45).clamp(0.0, 1.75)
                    } else if matched_order <= 2 && hist_depth >= 2 && base < -3.0 {
                        let sev = ((-3.0 - base) * 0.25).clamp(0.0, 1.0);
                        let w_term = ((best_w - 0.50) * 1.35).clamp(0.0, 1.35);
                        0.30 * w_term + 0.70 * w_term * sev
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let boost = gentle.max(backoff_word_boost);
                if boost > 0.0 {
                    return (base + boost, best_w);
                }
            }
        }
        (base, best_w)
    }

    #[inline]
    #[cfg_attr(not(test), allow(dead_code))]
    fn apply_oov_compound_rescue(
        &self,
        base: f64,
        ch: char,
        zh_tail: &[char],
        zh_tail_len: u8,
    ) -> f64 {
        self.apply_oov_compound_rescue_with_match(base, 1, 1, ch, zh_tail, zh_tail_len, None)
            .0
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn finish_score_zh_5g_detailed(
        &self,
        base: f64,
        matched_order: u8,
        hist_depth: u8,
        ch: char,
        zh_tail: &[char],
        zh_tail_len: u8,
        apply_oov_guard: bool,
        pack_overlay: Option<&PackOverlay>,
    ) -> ZhStepBreakdown {
        let (rescued, best_w) = self.apply_oov_compound_rescue_with_match(
            base,
            matched_order,
            hist_depth,
            ch,
            zh_tail,
            zh_tail_len,
            pack_overlay,
        );
        let total = if apply_oov_guard && best_w == 0.0 && self.is_oov_or_ext_5g(ch) {
            rescued - 4.5
        } else {
            rescued
        };
        ZhStepBreakdown {
            total,
            ngram_ln_prob: base,
            seg_delta: total - base,
            matched_word_w: best_w,
            matched_order,
            hist_depth,
        }
    }

    #[inline]
    pub fn score_zh_5g(
        &self,
        ch: char,
        h_cps: &[u32],
        zh_tail: &[char],
        zh_tail_len: u8,
    ) -> f64 {
        self.score_zh_5g_with_guard(ch, h_cps, zh_tail, zh_tail_len, true)
    }

    #[inline]
    pub(crate) fn score_zh_5g_detailed(
        &self,
        ch: char,
        h_cps: &[u32],
        zh_tail: &[char],
        zh_tail_len: u8,
        apply_oov_guard: bool,
        pack_overlay: Option<&PackOverlay>,
    ) -> ZhStepBreakdown {
        let (base, matched_order) = if let Some(fg) = &self.fivegram {
            fg.step_ln_prob_with_order(h_cps, ch as u32)
        } else {
            (-8.0, 1)
        };
        let hist_depth = h_cps.len().min(4) as u8;
        self.finish_score_zh_5g_detailed(
            base,
            matched_order,
            hist_depth,
            ch,
            zh_tail,
            zh_tail_len,
            apply_oov_guard,
            pack_overlay,
        )
    }

    #[inline]
    pub(crate) fn score_zh_5g_with_guard(
        &self,
        ch: char,
        h_cps: &[u32],
        zh_tail: &[char],
        zh_tail_len: u8,
        apply_oov_guard: bool,
    ) -> f64 {
        self.score_zh_5g_detailed(ch, h_cps, zh_tail, zh_tail_len, apply_oov_guard, None)
            .total
    }

    #[inline]
    pub fn step_ln_prob_cached(
        &self,
        h_cps: &[u32],
        next_cp: u32,
        cache: &mut FivegramProbCache,
    ) -> f64 {
        if let Some(fg) = &self.fivegram {
            fg.step_ln_prob_cached(h_cps, next_cp, cache)
        } else {
            -8.0
        }
    }

    #[inline]
    pub fn step_ln_prob_cached_with_order(
        &self,
        h_cps: &[u32],
        next_cp: u32,
        cache: &mut FivegramProbCache,
    ) -> (f64, u8) {
        if let Some(fg) = &self.fivegram {
            fg.step_ln_prob_cached_with_order(h_cps, next_cp, cache)
        } else {
            (-8.0, 1)
        }
    }

    #[inline]
    pub fn score_zh_5g_cached(
        &self,
        ch: char,
        h_cps: &[u32],
        zh_tail: &[char],
        zh_tail_len: u8,
        cache: &mut FivegramProbCache,
    ) -> f64 {
        self.score_zh_5g_cached_with_guard(ch, h_cps, zh_tail, zh_tail_len, true, cache)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn score_zh_5g_cached_detailed(
        &self,
        ch: char,
        h_cps: &[u32],
        zh_tail: &[char],
        zh_tail_len: u8,
        apply_oov_guard: bool,
        pack_overlay: Option<&PackOverlay>,
        cache: &mut FivegramProbCache,
    ) -> ZhStepBreakdown {
        let (base, matched_order) =
            self.step_ln_prob_cached_with_order(h_cps, ch as u32, cache);
        let hist_depth = h_cps.len().min(4) as u8;
        self.finish_score_zh_5g_detailed(
            base,
            matched_order,
            hist_depth,
            ch,
            zh_tail,
            zh_tail_len,
            apply_oov_guard,
            pack_overlay,
        )
    }

    #[inline]
    pub(crate) fn score_zh_5g_cached_with_guard(
        &self,
        ch: char,
        h_cps: &[u32],
        zh_tail: &[char],
        zh_tail_len: u8,
        apply_oov_guard: bool,
        cache: &mut FivegramProbCache,
    ) -> f64 {
        self.score_zh_5g_cached_detailed(
            ch,
            h_cps,
            zh_tail,
            zh_tail_len,
            apply_oov_guard,
            None,
            cache,
        )
        .total
    }

    #[inline]
    pub fn eos_ln_prob_5g(&self, h_cps: &[u32]) -> f64 {
        if let Some(fg) = &self.fivegram {
            fg.step_ln_prob(h_cps, EOS_CP)
        } else {
            0.0
        }
    }

    #[inline]
    pub fn eos_ln_prob_5g_cached(&self, h_cps: &[u32], cache: &mut FivegramProbCache) -> f64 {
        if let Some(fg) = &self.fivegram {
            fg.step_ln_prob_cached(h_cps, EOS_CP, cache)
        } else {
            0.0
        }
    }

    #[inline]
    pub fn char_isolation_penalty_5g(
        &self,
        ch: char,
        left_zh: Option<char>,
        right_zh: Option<char>,
    ) -> f64 {
        let Some(fg) = &self.fivegram else {
            return 0.0;
        };
        let cp = ch as u32;
        let rank = fg.freq_rank(cp);
        if rank <= 3200 && cp <= 0x9FFF {
            return 0.0;
        }
        let left_hit = left_zh.is_some_and(|l| fg.has_bigram(l as u32, cp));
        let right_hit = right_zh.is_some_and(|r| fg.has_bigram(cp, r as u32));
        if left_hit || right_hit {
            0.0
        } else if self.is_oov_or_ext_5g(ch) {
            1.0
        } else if cp > 0x9FFF || rank > 9000 {
            5.5
        } else {
            2.2
        }
    }

    pub fn minimal_fallback() -> Self {
        const FALLBACK_LM: &str = "\
B\t写个\t-2.4
B\t我用\t-1.8
B\t虎码\t-0.7
B\t整句\t-1.1
B\t输入\t-0.9
B\t句输\t-2.8
B\t入效\t-3.2
B\t效率\t-0.8
B\t率很\t-2.2
B\t很高\t-1.0
B\t代码\t-1.1
B\t仓库\t-1.0
B\t服务\t-1.2
B\t调用\t-1.3
B\t接口\t-1.1
B\t提交\t-1.2
B\t上的\t-1.4
B\t项目\t-1.2
B\t测试\t-1.2
B\t问题\t-1.1
B\t我们\t-1.1
B\t这个\t-1.3
B\t可以\t-1.1
B\t需要\t-1.3
W\t虎码\t2.6
W\t整句\t2.2
W\t输入\t2.4
W\t效率\t2.5
W\t很高\t2.3
W\t代码\t1.8
W\t仓库\t2.0
W\t服务\t1.8
W\t调用\t1.8
W\t接口\t1.9
W\t提交\t1.8
W\t上的\t1.2
W\t项目\t1.8
W\t测试\t1.8
W\t问题\t1.8
W\t我们\t1.5
W\t这个\t1.4
W\t可以\t1.5
X\tL\t用\t1.1
X\tL\t写\t0.9
X\tL\t个\t0.9
X\tL\t在\t1.0
X\tL\t把\t0.9
X\tL\t调\t0.8
X\tL\t交\t0.9
X\tL\t看\t0.7
X\tR\t的\t1.0
X\tR\t上\t1.0
X\tR\t中\t0.9
X\tR\t了\t0.8
X\tR\t里\t0.9
X\tR\t仓\t1.1
X\tR\t服\t0.9
X\tR\t接\t0.9
X\tR\t代\t0.9
X\tR\t项\t0.8
X\tR\t写\t0.9
";
        Self::from_tsv(FALLBACK_LM)
    }

    /// Supplement Chinese phrase cohesion (`W`) and conditional bigrams (`B`) from `tigress_ci.dict.yaml`
    /// when present in `data_dir` (never overwriting explicit entries already loaded from `zh_lm.tsv`).
    pub fn ingest_rime_phrase_dict(&mut self, content: &str) {
        let mut in_body = false;
        let mut c1_totals: HashMap<char, u64> = HashMap::new();
        let mut pair_weights: HashMap<(char, char), u64> = HashMap::new();
        let mut added_long = 0usize;

        for raw_line in content.lines() {
            let line = raw_line.trim_end_matches('\r');
            if !in_body {
                if line.trim() == "..." {
                    in_body = true;
                }
                continue;
            }
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut split = line.split('\t');
            let Some(word) = split.next().map(str::trim) else {
                continue;
            };
            let weight: u64 = split
                .next()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .unwrap_or(0);
            if weight == 0 {
                continue;
            }

            let chars: Vec<char> = word.chars().collect();
            if chars.len() < 2 || !chars.iter().all(|&c| is_cjk_char(c)) {
                continue;
            }

            if !self.has_kn_meta {
                for win in chars.windows(2) {
                    let c1 = win[0];
                    let c2 = win[1];
                    *c1_totals.entry(c1).or_insert(0) += weight;
                    *pair_weights.entry((c1, c2)).or_insert(0) += weight;
                }
            }

            let bonus = (0.155 * (weight as f64 + 1.0).ln() - 0.20
                + 0.22 * (chars.len() as f64 - 2.0))
                .clamp(0.05, 1.92);
            if chars.len() <= 5 {
                let mut key = ['\0'; 5];
                for (i, &c) in chars.iter().enumerate() {
                    key[i] = c;
                }
                self.words_short.entry(key).or_insert(bonus);
            } else {
                added_long += 1;
            }
        }

        if !self.has_kn_meta {
            for ((c1, c2), pw) in pair_weights {
                if pw >= 25 && !self.bigrams.contains_key(&(c1, c2)) {
                    let denom = (c1_totals.get(&c1).copied().unwrap_or(pw) as f64) + 2500.0;
                    let ln_cond = ((pw as f64) / denom).ln().clamp(-8.50, -1.20);
                    self.bigrams.insert((c1, c2), ln_cond);
                }
            }
        }

        self.bigram_count = self.bigrams.len();
        self.phrase_count = self.words_short.len() + added_long;
        self.rebuild_pair_cohesion_index();
    }

    #[inline]
    pub(crate) fn char_lm_meta(&self, ch: char, dict: &TigerDict) -> CharLmMeta {
        if let Some(&meta) = self.char_meta.get(&ch) {
            return meta;
        }
        let fb = dict.fallback_unigram_ln_prob(ch);
        if self.has_kn_meta {
            CharLmMeta {
                ln_true_u: fb,
                ln_kn_u: (0.30 * fb - 6.40).clamp(-10.8, -8.8),
                ln_bow1: 0.0,
                ln_bos_bi: (0.45 * fb - 5.20).clamp(-14.5, -7.5),
                ln_eos: -4.5,
            }
        } else {
            CharLmMeta::from_legacy_unigram(fb)
        }
    }

    pub fn unigram_ln_prob(&self, ch: char, dict: &TigerDict) -> f64 {
        self.char_lm_meta(ch, dict).ln_true_u
    }

    #[inline]
    pub(crate) fn eos_ln_prob_3g(&self, ch: char, dict: &TigerDict) -> f64 {
        if self.has_kn_meta {
            self.char_lm_meta(ch, dict).ln_eos
        } else {
            0.0
        }
    }

    /// Interpolated trigram/bigram/unigram log-probability + 2..=6 char word cohesion bonus (`W`).
    pub fn score_zh_char(
        &self,
        ch: char,
        prev2: ContextToken,
        prev1: ContextToken,
        zh_tail: &[char],
        zh_tail_len: u8,
        dict: &TigerDict,
    ) -> f64 {
        self.score_zh_char_detailed(ch, prev2, prev1, zh_tail, zh_tail_len, dict, None)
            .total
    }

    /// Detailed 3-gram scoring breakdown separating pure n-gram log-prob from lexical `W` bonus.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn score_zh_char_detailed(
        &self,
        ch: char,
        prev2: ContextToken,
        prev1: ContextToken,
        zh_tail: &[char],
        zh_tail_len: u8,
        dict: &TigerDict,
        pack_overlay: Option<&PackOverlay>,
    ) -> ZhStepBreakdown {
        let m_ch = self.char_lm_meta(ch, dict);
        let u_kn = m_ch.ln_kn_u.exp();

        let hist_depth: u8 = match (prev2, prev1) {
            (ContextToken::Zh(_), ContextToken::Zh(_)) => 2,
            (_, ContextToken::Zh(_)) => 1,
            _ => 0,
        };

        let (base_ln, matched_order): (f64, u8) = match prev1 {
            ContextToken::Zh(c1) => {
                let m_c1 = self.char_lm_meta(c1, dict);
                let bo_u = if self.has_kn_meta {
                    0.60 * m_ch.ln_kn_u + 0.40 * m_ch.ln_true_u
                } else {
                    m_ch.ln_kn_u
                };
                let bo_ln = m_c1.ln_bow1 + bo_u;
                if let ContextToken::Zh(c0) = prev2 {
                    if let Some(&ln_t) = self.trigrams.get(&(c0, c1, ch)) {
                        if self.has_kn_meta {
                            let b = self.bigrams.get(&(c1, ch)).copied().unwrap_or(bo_ln).exp();
                            ((0.88 * ln_t.exp() + 0.11 * b + 0.01 * u_kn).ln(), 3)
                        } else {
                            let b = self
                                .bigrams
                                .get(&(c1, ch))
                                .map(|&v| v.exp())
                                .unwrap_or(u_kn);
                            ((0.80 * ln_t.exp() + 0.18 * b + 0.02 * u_kn).ln(), 3)
                        }
                    } else if let Some(&ln_b) = self.bigrams.get(&(c1, ch)) {
                        if self.has_kn_meta {
                            ((0.98 * ln_b.exp() + 0.02 * u_kn).ln(), 2)
                        } else {
                            ((0.94 * ln_b.exp() + 0.06 * u_kn).ln(), 2)
                        }
                    } else {
                        (bo_ln, 1)
                    }
                } else if let Some(&ln_b) = self.bigrams.get(&(c1, ch)) {
                    if self.has_kn_meta {
                        ((0.98 * ln_b.exp() + 0.02 * u_kn).ln(), 2)
                    } else {
                        ((0.94 * ln_b.exp() + 0.06 * u_kn).ln(), 2)
                    }
                } else {
                    (bo_ln, 1)
                }
            }
            ContextToken::En => {
                // Hybrid skip-bigram across an English span: `[Zh(c0), En] -> Zh(ch)`!
                if let ContextToken::Zh(c0) = prev2 {
                    if let Some(&ln_b) = self.bigrams.get(&(c0, ch)) {
                        ((0.30 * ln_b.exp() + 0.70 * u_kn).ln(), 1)
                    } else {
                        (m_ch.ln_kn_u, 1)
                    }
                } else {
                    (m_ch.ln_kn_u, 1)
                }
            }
            ContextToken::Bos => (m_ch.ln_bos_bi, 1),
        };
        let matched_ngram = matched_order >= 2;

        // Check 2..=6 char contiguous Chinese word suffixes ending at `ch` (6-char via pack overlay).
        let tlen = (zh_tail_len as usize).min(zh_tail.len()).min(5);
        let mut best_word_bonus = 0.0_f64;
        let mut raw_best_w_matched = 0.0_f64;
        for prefix_take in 1..=tlen {
            let start = tlen - prefix_take;
            let raw_bonus_opt = if prefix_take == 5 {
                if pack_overlay.is_none() {
                    None
                } else {
                    let key6 = [
                        zh_tail[start],
                        zh_tail[start + 1],
                        zh_tail[start + 2],
                        zh_tail[start + 3],
                        zh_tail[start + 4],
                        ch,
                    ];
                    self.word_cohesion_6_with_overlay(&key6, pack_overlay)
                }
            } else {
                let mut key = ['\0'; 5];
                for j in 0..prefix_take {
                    key[j] = zh_tail[start + j];
                }
                key[prefix_take] = ch;
                self.word_cohesion_with_overlay(&key, pack_overlay)
            };
            if let Some(raw_bonus) = raw_bonus_opt {
                let bonus = if prefix_take == 1 && matched_ngram {
                    if raw_bonus >= 1.6 {
                        raw_bonus
                    } else {
                        raw_bonus * 0.75
                    }
                } else {
                    raw_bonus
                };
                if bonus > best_word_bonus {
                    best_word_bonus = bonus;
                    raw_best_w_matched = raw_bonus;
                }
            }
        }

        ZhStepBreakdown {
            total: base_ln + best_word_bonus,
            ngram_ln_prob: base_ln,
            seg_delta: best_word_bonus,
            matched_word_w: raw_best_w_matched,
            matched_order,
            hist_depth,
        }
    }

    /// 3-gram rare-character isolation penalty (mirrors `char_isolation_penalty_5g`).
    pub(crate) fn char_isolation_penalty_3g(
        &self,
        left: Option<char>,
        ch: char,
        right: Option<char>,
        dict: &TigerDict,
    ) -> f64 {
        let ln_u = self.unigram_ln_prob(ch, dict);
        let non_bmp = (ch as u32) > 0xFFFF;
        if !non_bmp && ln_u >= -11.2 {
            return 0.0;
        }
        if let Some(l) = left {
            if self.bigrams.contains_key(&(l, ch)) {
                return 0.0;
            }
        }
        if let Some(r) = right {
            if self.bigrams.contains_key(&(ch, r)) {
                return 0.0;
            }
        }
        if non_bmp || ln_u < -13.0 {
            4.5
        } else {
            2.5
        }
    }

    /// Non-overlapping optimal word-partition adjustment (`dp_best - overlapping_sum <= 0.0`)
    /// to penalize overlapping `W` double-counts in 3-gram N-best reranking.
    pub(crate) fn nbest_partition_adjustment(
        &self,
        zh_run: &[char],
        pack_overlay: Option<&PackOverlay>,
    ) -> f64 {
        let n = zh_run.len();
        if n < 3 {
            return 0.0;
        }
        let mut dp = [0.0_f64; 65];
        let mut heap_dp = Vec::new();
        let dp_slice: &mut [f64] = if n <= 64 {
            &mut dp[..=n]
        } else {
            heap_dp.resize(n + 1, 0.0_f64);
            &mut heap_dp[..]
        };

        let mut overlapping_sum = 0.0_f64;
        for end in 1..=n {
            let mut best = dp_slice[end - 1];
            let mut max_ending_here = 0.0_f64;
            let max_len = end.min(6);
            for wlen in 2..=max_len {
                let start = end - wlen;
                let mut key = ['\0'; 6];
                for j in 0..wlen {
                    key[j] = zh_run[start + j];
                }
                if let Some(w) = self.word_cohesion_6_with_overlay(&key, pack_overlay) {
                    if w > max_ending_here {
                        max_ending_here = w;
                    }
                    let cand = dp_slice[start] + w;
                    if cand > best {
                        best = cand;
                    }
                }
            }
            dp_slice[end] = best;
            overlapping_sum += max_ending_here;
        }

        (dp_slice[n] - overlapping_sum).min(0.0)
    }

    pub fn cross_left_bonus(&self, prev1: ContextToken) -> f64 {
        if let ContextToken::Zh(c) = prev1 {
            self.x_left.get(&c).copied().unwrap_or(0.0)
        } else {
            0.0
        }
    }

    pub fn cross_right_bonus(&self, prev1: ContextToken, next_zh: char) -> f64 {
        if prev1 == ContextToken::En {
            self.x_right.get(&next_zh).copied().unwrap_or(0.0)
        } else {
            0.0
        }
    }
}

/// Seed `[prev2, prev1]` and `zh_tail` from `committed_history` so left-context carries across commits!
pub fn seed_context_from_history(history: &str) -> ([ContextToken; 2], [char; 5], u8) {
    let trimmed = history.trim_end_matches(' ');
    if trimmed.is_empty() {
        return ([ContextToken::Bos, ContextToken::Bos], ['\0'; 5], 0);
    }

    // Inspect at most the last 64 characters of `committed_history` for O(1) left-context LM scoring.
    let char_count = trimmed.chars().count();
    let skip = char_count.saturating_sub(64);
    let window: String = trimmed.chars().skip(skip).collect();

    // Tokenize tail of committed_history into collapsed ContextTokens + trailing contiguous CJK chars.
    let mut tokens: Vec<ContextToken> = Vec::new();
    let mut zh_run: Vec<char> = Vec::new();
    let mut in_en = false;

    for ch in window.chars() {
        if is_cjk_char(ch) {
            in_en = false;
            tokens.push(ContextToken::Zh(ch));
            zh_run.push(ch);
        } else if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.' | '/') {
            zh_run.clear();
            if !in_en {
                tokens.push(ContextToken::En);
                in_en = true;
            }
        } else if ch == ' ' {
            in_en = false;
            zh_run.clear();
        } else {
            // Punctuation resets sentence boundary to Bos
            tokens.clear();
            zh_run.clear();
            in_en = false;
        }
    }

    let prev1 = tokens.last().copied().unwrap_or(ContextToken::Bos);
    let prev2 = if tokens.len() >= 2 {
        tokens[tokens.len() - 2]
    } else {
        ContextToken::Bos
    };

    let take = zh_run.len().min(5);
    let mut tail = ['\0'; 5];
    for (i, &c) in zh_run[zh_run.len() - take..].iter().enumerate() {
        tail[i] = c;
    }

    ([prev2, prev1], tail, take as u8)
}

pub fn is_cjk_char(c: char) -> bool {
    matches!(
        c,
        '\u{4E00}'..='\u{9FFF}'
            | '\u{3400}'..='\u{4DBF}'
            | '\u{20000}'..='\u{323AF}'
            | '\u{F900}'..='\u{FAFF}'
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_curated_tech_compounds_injected_and_oov_rescue_tiers() {
        let mut lm = ZhLm::from_tsv(
            "\
W\t高内聚\t1.90
W\t词库\t2.12
W\t回滚\t1.00
W\t短词\t0.55
",
        );

        // Bare core must NOT silently inject hardcoded developer tech compounds (`内核态` absent until pack enabled).
        let key_neih = ['内', '核', '态', '\0', '\0'];
        assert!(lm.words_short.get(&key_neih).is_none());

        // Explicit W rows & Rime phrase dict ingestion populate monotonic W weights.
        lm.ingest_rime_phrase_dict("---\nname: test\n...\n内存池\t500000\n");
        let key_ciku = ['词', '库', '\0', '\0', '\0'];
        let key_neicunchi = ['内', '存', '池', '\0', '\0'];
        assert!((lm.words_short[&key_ciku] - 2.12).abs() < 1e-12);
        assert!(lm.words_short[&key_neicunchi] >= 1.85);

        // Monotonic OOV rescue tiers when fivegram is absent (observed == false):
        let high_boost = lm.apply_oov_compound_rescue(-6.0, '库', &['词', '\0', '\0', '\0'], 1);
        let mid_boost = lm.apply_oov_compound_rescue(-6.0, '滚', &['回', '\0', '\0', '\0'], 1);
        let low_boost = lm.apply_oov_compound_rescue(-6.0, '词', &['短', '\0', '\0', '\0'], 1);
        let unchanged = lm.apply_oov_compound_rescue(-6.0, '木', &['词', '\0', '\0', '\0'], 1);
        assert!(high_boost > mid_boost && mid_boost > low_boost && low_boost > unchanged);
        assert!((unchanged - (-6.0)).abs() < 1e-12);
    }

    #[test]
    fn test_unobserved_bigram_backoff_penalty() {
        let lm = ZhLm::from_tsv("U\t测\t-5.0\n");
        let dict = TigerDict::from_yaml("...\n测\tce\t100\n木\tmu\t100\n").expect("dict");
        let bos_score = lm.score_zh_char(
            '测',
            ContextToken::Bos,
            ContextToken::Bos,
            &['\0'; 4],
            0,
            &dict,
        );
        let unobs_score = lm.score_zh_char(
            '测',
            ContextToken::Bos,
            ContextToken::Zh('木'),
            &['木', '\0', '\0', '\0'],
            1,
            &dict,
        );
        assert!(
            ((bos_score - unobs_score) - 1.35).abs() < 1e-9,
            "expected 1.35 unobserved-bigram backoff, got diff {}",
            bos_score - unobs_score
        );
    }

    #[test]
    fn test_kn_interpolation_and_2char_w_multiplier() {
        let lm = ZhLm::from_tsv(
            "\
U\t件\t-8.0
B\t文件\t-1.5
T\t写文件\t-0.7
W\t文件\t1.80
U\t个\t-5.0
B\t写个\t-2.0
W\t写个\t1.20
",
        );
        let dict = TigerDict::from_yaml("...\n写\twf\t100\n文\tyy\t100\n件\tjq\t100\n个\tjg\t100\n")
            .expect("dict");

        // Observed bigram + W >= 1.6 keeps full raw_bonus (1.80) and uses 0.94*b + 0.06*u.
        let s_bi = lm.score_zh_char(
            '件',
            ContextToken::Bos,
            ContextToken::Zh('文'),
            &['文', '\0', '\0', '\0'],
            1,
            &dict,
        );
        let exp_bi = (0.94 * (-1.5_f64).exp() + 0.06 * (-8.0_f64).exp()).ln() + 1.80;
        assert!((s_bi - exp_bi).abs() < 1e-12);

        // Observed trigram + W >= 1.6 uses 0.80*t + 0.18*b + 0.02*u + full raw_bonus (1.80).
        let s_tri = lm.score_zh_char(
            '件',
            ContextToken::Zh('写'),
            ContextToken::Zh('文'),
            &['写', '文', '\0', '\0'],
            2,
            &dict,
        );
        let exp_tri = (0.80 * (-0.7_f64).exp() + 0.18 * (-1.5_f64).exp() + 0.02 * (-8.0_f64).exp())
            .ln()
            + 1.80;
        assert!((s_tri - exp_tri).abs() < 1e-12);

        // Observed bigram + W < 1.6 (`写个` W=1.20) scales by 0.75.
        let s_low_w = lm.score_zh_char(
            '个',
            ContextToken::Bos,
            ContextToken::Zh('写'),
            &['写', '\0', '\0', '\0'],
            1,
            &dict,
        );
        let exp_low_w = (0.94 * (-2.0_f64).exp() + 0.06 * (-5.0_f64).exp()).ln() + 1.20 * 0.75;
        assert!((s_low_w - exp_low_w).abs() < 1e-12);
    }

    #[test]
    fn test_7col_kn_meta_parsing_backoff_bos_eos() {
        let lm = ZhLm::from_tsv(
            "\
U\t写\t-6.5\t-7.2\t-0.90\t-5.1\t-3.4
U\t文\t-6.0\t-6.8\t-1.10\t-5.8\t-3.9
U\t件\t-7.4\t-8.2\t-0.75\t-7.9\t-2.2
B\t文件\t-1.4
T\t写文件\t-0.6
T\t写木件\t-1.1
",
        );
        let dict = TigerDict::from_yaml(
            "...\n写\twf\t100\n文\tyy\t100\n件\tjq\t100\n木\tmu\t100\n",
        )
        .expect("dict");

        assert!(lm.has_kn_meta());
        let meta_jian = lm.char_lm_meta('件', &dict);
        assert!((meta_jian.ln_true_u - (-7.4)).abs() < 1e-12);
        assert!((meta_jian.ln_kn_u - (-8.2)).abs() < 1e-12);
        assert!((meta_jian.ln_bow1 - (-0.75)).abs() < 1e-12);
        assert!((meta_jian.ln_bos_bi - (-7.9)).abs() < 1e-12);
        assert!((meta_jian.ln_eos - (-2.2)).abs() < 1e-12);
        assert!((lm.unigram_ln_prob('件', &dict) - (-7.4)).abs() < 1e-12);

        // BOS uses ln_bos_bi
        let bos_score = lm.score_zh_char(
            '写',
            ContextToken::Bos,
            ContextToken::Bos,
            &['\0'; 4],
            0,
            &dict,
        );
        assert!((bos_score - (-5.1)).abs() < 1e-12);

        // Unobserved bigram backoff uses m_c1.ln_bow1 + (0.60 * ln_kn_u + 0.40 * ln_true_u)
        let bo_score = lm.score_zh_char(
            '文',
            ContextToken::Bos,
            ContextToken::Zh('写'),
            &['写', '\0', '\0', '\0'],
            1,
            &dict,
        );
        let expected_bo = -0.90 + (0.60 * -6.8 + 0.40 * -6.0);
        assert!((bo_score - expected_bo).abs() < 1e-12);

        // Observed bigram under KN uses 0.98 * b + 0.02 * u_kn
        let bi_score = lm.score_zh_char(
            '件',
            ContextToken::Bos,
            ContextToken::Zh('文'),
            &['文', '\0', '\0', '\0'],
            1,
            &dict,
        );
        let exp_bi = (0.98 * (-1.4_f64).exp() + 0.02 * (-8.2_f64).exp()).ln();
        assert!((bi_score - exp_bi).abs() < 1e-12);

        // Observed trigram with observed bigram under KN uses 0.88 * t + 0.11 * b + 0.01 * u_kn
        let tri_score = lm.score_zh_char(
            '件',
            ContextToken::Zh('写'),
            ContextToken::Zh('文'),
            &['写', '文', '\0', '\0'],
            2,
            &dict,
        );
        let exp_tri =
            (0.88 * (-0.6_f64).exp() + 0.11 * (-1.4_f64).exp() + 0.01 * (-8.2_f64).exp()).ln();
        assert!((tri_score - exp_tri).abs() < 1e-12);

        // Observed trigram with UNOBSERVED bigram falls back to bo_ln = m_c1.ln_bow1 + m_ch.ln_kn_u
        let m_mu = lm.char_lm_meta('木', &dict);
        assert!((m_mu.ln_bow1 - 0.0).abs() < 1e-12);
        let tri_unobs_bi = lm.score_zh_char(
            '件',
            ContextToken::Zh('写'),
            ContextToken::Zh('木'),
            &['写', '木', '\0', '\0'],
            2,
            &dict,
        );
        let bo_ln_mu_jian = m_mu.ln_bow1 + (0.60 * -8.2 + 0.40 * -7.4);
        let exp_tri_unobs_bi =
            (0.88 * (-1.1_f64).exp() + 0.11 * bo_ln_mu_jian.exp() + 0.01 * (-8.2_f64).exp()).ln();
        assert!((tri_unobs_bi - exp_tri_unobs_bi).abs() < 1e-12);

        // eos_ln_prob_3g returns ln_eos for in-vocab and -4.5 for OOV when has_kn_meta == true
        assert!((lm.eos_ln_prob_3g('件', &dict) - (-2.2)).abs() < 1e-12);
        assert!((lm.eos_ln_prob_3g('木', &dict) - (-4.5)).abs() < 1e-12);

        // Legacy 3-col LM returns 0.0 for eos_ln_prob_3g
        let legacy = ZhLm::from_tsv("U\t件\t-7.4\n");
        assert!(!legacy.has_kn_meta());
        assert!((legacy.eos_ln_prob_3g('件', &dict) - 0.0).abs() < 1e-12);
    }

    #[test]
    fn test_ingest_rime_phrase_dict_guards_bigrams_under_kn_meta() {
        let rime_dict = "\
---
name: tigress_ci
...
测试词组\t500000
";

        // Under 7-col KN metadata: W is ingested (with upper clamp 1.92), synthetic bigrams are NOT.
        let mut lm_kn = ZhLm::from_tsv("U\t测\t-6.0\t-7.0\t-1.0\t-6.0\t-3.0\n");
        assert!(lm_kn.has_kn_meta());
        lm_kn.ingest_rime_phrase_dict(rime_dict);
        let key = ['测', '试', '词', '组', '\0'];
        let w_kn = lm_kn.words_short.get(&key).copied().expect("W should be ingested");
        assert!((w_kn - 1.92).abs() < 1e-12, "expected 1.92 clamp, got {w_kn}");
        assert!(
            !lm_kn.bigrams.contains_key(&('测', '试')),
            "synthetic bigram must not be inserted when has_kn_meta is true"
        );

        // Under legacy 3-col metadata: both W and synthetic bigrams are ingested.
        let mut lm_legacy = ZhLm::from_tsv("U\t测\t-6.0\n");
        assert!(!lm_legacy.has_kn_meta());
        lm_legacy.ingest_rime_phrase_dict(rime_dict);
        let w_leg = lm_legacy
            .words_short
            .get(&key)
            .copied()
            .expect("W should be ingested");
        assert!((w_leg - 1.92).abs() < 1e-12);
        assert!(
            lm_legacy.bigrams.contains_key(&('测', '试')),
            "synthetic bigram should be inserted when has_kn_meta is false"
        );
    }

    #[test]
    fn test_detailed_step_breakdown_and_pair_cohesion_index() {
        let mut lm = ZhLm::from_tsv(
            "\
U\t写\t-6.0
U\t文\t-6.5
U\t件\t-7.0
U\t木\t-8.0
B\t文件\t-1.5
T\t写文件\t-0.7
W\t文件\t1.80
W\t写木\t1.20
W\t轻词\t0.65
W\t高内聚\t1.90
W\t词表\t2.12
W\t高可用\t2.18
W\t内存\t2.12
W\t内存池\t2.18
W\t内核态\t2.18
",
        );
        let dict = TigerDict::from_yaml(
            "...\n写\twf\t100\n文\tyy\t100\n件\tjq\t100\n木\tmu\t100\n",
        )
        .expect("dict");

        // 1-gram (BOS): matched_order=1, hist_depth=0, seg_delta=0
        let b1 = lm.score_zh_char_detailed(
            '件',
            ContextToken::Bos,
            ContextToken::Bos,
            &['\0'; 4],
            0,
            &dict,
            None,
        );
        assert_eq!(b1.matched_order, 1);
        assert_eq!(b1.hist_depth, 0);
        assert_eq!(b1.matched_word_w, 0.0);
        assert_eq!(b1.seg_delta, 0.0);
        assert!((b1.ngram_ln_prob + b1.seg_delta - b1.total).abs() < 1e-12);
        assert!(
            (b1.total
                - lm.score_zh_char(
                    '件',
                    ContextToken::Bos,
                    ContextToken::Bos,
                    &['\0'; 4],
                    0,
                    &dict,
                ))
            .abs()
                < 1e-12
        );

        // 2-gram hit: matched_order=2, hist_depth=1, W=1.80
        let b2 = lm.score_zh_char_detailed(
            '件',
            ContextToken::Bos,
            ContextToken::Zh('文'),
            &['文', '\0', '\0', '\0'],
            1,
            &dict,
            None,
        );
        assert_eq!(b2.matched_order, 2);
        assert_eq!(b2.hist_depth, 1);
        assert!((b2.matched_word_w - 1.80).abs() < 1e-12);
        assert!((b2.seg_delta - 1.80).abs() < 1e-12);
        assert!((b2.ngram_ln_prob + b2.seg_delta - b2.total).abs() < 1e-12);

        // 3-gram hit: matched_order=3, hist_depth=2
        let b3 = lm.score_zh_char_detailed(
            '件',
            ContextToken::Zh('写'),
            ContextToken::Zh('文'),
            &['写', '文', '\0', '\0'],
            2,
            &dict,
            None,
        );
        assert_eq!(b3.matched_order, 3);
        assert_eq!(b3.hist_depth, 2);
        assert!((b3.matched_word_w - 1.80).abs() < 1e-12);
        assert!((b3.seg_delta - 1.80).abs() < 1e-12);
        assert!((b3.ngram_ln_prob + b3.seg_delta - b3.total).abs() < 1e-12);

        // Unobserved bigram with W=1.20: matched_order=1, hist_depth=1, raw W=1.20
        let b_bo = lm.score_zh_char_detailed(
            '木',
            ContextToken::Bos,
            ContextToken::Zh('写'),
            &['写', '\0', '\0', '\0'],
            1,
            &dict,
            None,
        );
        assert_eq!(b_bo.matched_order, 1);
        assert_eq!(b_bo.hist_depth, 1);
        assert!((b_bo.matched_word_w - 1.20).abs() < 1e-12);
        assert!((b_bo.seg_delta - 1.20).abs() < 1e-12);
        assert!((b_bo.ngram_ln_prob + b_bo.seg_delta - b_bo.total).abs() < 1e-12);

        // 5-gram detailed breakdown (fallback base=-8.0 + OOV compound rescue)
        let b5 = lm.score_zh_5g_detailed(
            '表',
            &['词' as u32],
            &['词', '\0', '\0', '\0'],
            1,
            true,
            None,
        );
        assert_eq!(b5.matched_order, 1);
        assert_eq!(b5.hist_depth, 1);
        assert!((b5.ngram_ln_prob - (-8.0)).abs() < 1e-12);
        assert!(b5.matched_word_w >= 2.12 - 1e-12);
        assert!(b5.seg_delta > 4.5);
        assert!((b5.ngram_ln_prob + b5.seg_delta - b5.total).abs() < 1e-12);
        assert!(
            (b5.total
                - lm.score_zh_5g_with_guard(
                    '表',
                    &['词' as u32],
                    &['词', '\0', '\0', '\0'],
                    1,
                    true,
                ))
            .abs()
                < 1e-12
        );

        let mut fg_cache = FivegramProbCache::new();
        let b5_cached = lm.score_zh_5g_cached_detailed(
            '表',
            &['词' as u32],
            &['词', '\0', '\0', '\0'],
            1,
            true,
            None,
            &mut fg_cache,
        );
        assert_eq!(b5_cached, b5);

        // Pair cohesion index: 2-char curated compound `词表` (2.12), 3-char curated `内存池` vs 2-char `内存` (2.12),
        // 3-char `内核态` (0.78*2.18), 3-char `高内聚` (0.78*1.90) vs curated `高可用` (0.78*2.18),
        // and below-threshold `轻词` (0.65 < 0.80 -> excluded).
        assert!((lm.pair_cohesion('词', '表') - 2.12_f32).abs() < 1e-5);
        assert!(lm.max_pair_cohesion('词') >= 2.12_f32 - 1e-5);
        assert!((lm.pair_cohesion('高', '内') - (0.78 * 1.90) as f32).abs() < 1e-5);
        assert!((lm.pair_cohesion('高', '可') - (0.78 * 2.18) as f32).abs() < 1e-5);
        assert!((lm.max_pair_cohesion('高') - (0.78 * 2.18) as f32).abs() < 1e-5);
        // `内存` (2.12) vs `内存池` (0.78 * 2.18 = 1.7004): max is 2.12.
        assert!((lm.pair_cohesion('内', '存') - 2.12_f32).abs() < 1e-5);
        // `内核态` (3-char, 2.18) -> 0.78 * 2.18 = 1.7004.
        assert!((lm.pair_cohesion('内', '核') - (0.78 * 2.18) as f32).abs() < 1e-5);
        assert_eq!(lm.pair_cohesion('轻', '词'), 0.0);
        assert_eq!(lm.max_pair_cohesion('轻'), 0.0);

        // Ingesting a RIME phrase dict rebuilds the pair cohesion index.
        lm.ingest_rime_phrase_dict("---\nname: test\n...\n测算器\t500000\n");
        let expected_eff = (0.78 * 1.92) as f32;
        assert!((lm.pair_cohesion('测', '算') - expected_eff).abs() < 1e-4);
        assert!((lm.max_pair_cohesion('测') - expected_eff).abs() < 1e-4);
    }

    #[test]
    fn test_internal_pair_cohesion_indexing_for_3_and_4_char_compounds() {
        // 3-char word `红领巾` (w=1.80 -> eff0=1.404, eff2=1.26 >= 0.85),
        // 4-char word `半角空格` (w=1.60 -> eff0=1.248, eff2=1.12, eff3=1.12 >= 0.85),
        // 3-char below-threshold internal pair `微弱词` (w=1.20 -> eff0=0.936 >= 0.80, eff2=0.84 < 0.85).
        let lm = ZhLm::from_tsv(
            "\
W\t红领巾\t1.80
W\t半角空格\t1.60
W\t微弱词\t1.20
",
        );

        assert!((lm.pair_cohesion('红', '领') - (0.78 * 1.80) as f32).abs() < 1e-5);
        assert!((lm.pair_cohesion('领', '巾') - (0.70 * 1.80) as f32).abs() < 1e-5);
        assert!(lm.max_pair_cohesion('领') >= (0.70 * 1.80) as f32 - 1e-5);

        assert!((lm.pair_cohesion('半', '角') - (0.78 * 1.60) as f32).abs() < 1e-5);
        assert!((lm.pair_cohesion('角', '空') - (0.70 * 1.60) as f32).abs() < 1e-5);
        assert!((lm.pair_cohesion('空', '格') - (0.70 * 1.60) as f32).abs() < 1e-5);
        assert!(lm.max_pair_cohesion('角') >= (0.70 * 1.60) as f32 - 1e-5);
        assert!(lm.max_pair_cohesion('空') >= (0.70 * 1.60) as f32 - 1e-5);

        // Leading pair (0.78 * 1.20 = 0.936 >= 0.80) is indexed, internal pair (0.70 * 1.20 = 0.84 < 0.85) is excluded.
        assert!((lm.pair_cohesion('微', '弱') - (0.78 * 1.20) as f32).abs() < 1e-5);
        assert_eq!(lm.pair_cohesion('弱', '词'), 0.0);
        assert_eq!(lm.max_pair_cohesion('弱'), 0.0);
    }

    #[test]
    fn test_compound2_index_thresholds_rank_filter_and_top6_cap() {
        // Bucket `aa`: 10 chars at ranks #1..#10; bucket `bb`: 2 chars at ranks #1..#2.
        let mut yaml = String::from("...\n");
        let mut lm_tsv = String::new();
        let a_chars: Vec<char> = (0..10u32)
            .map(|i| char::from_u32(0x5400 + i).expect("valid cjk"))
            .collect();
        let b_chars: Vec<char> = (0..2u32)
            .map(|i| char::from_u32(0x5500 + i).expect("valid cjk"))
            .collect();
        for (i, &c) in a_chars.iter().enumerate() {
            let w = 1_000_000u64 - (i as u64) * 50_000;
            yaml.push_str(&format!("{c}\t{w}\taa\n"));
            lm_tsv.push_str(&format!("U\t{c}\t-5.0\n"));
        }
        for (i, &c) in b_chars.iter().enumerate() {
            let w = 1_000_000u64 - (i as u64) * 50_000;
            yaml.push_str(&format!("{c}\t{w}\tbb\n"));
            lm_tsv.push_str(&format!("U\t{c}\t-5.0\n"));
        }
        // Rank #1 + #1 (both <= 2): MUST be skipped even with high W.
        lm_tsv.push_str(&format!("W\t{}{}\t2.50\n", a_chars[0], b_chars[0]));
        // Rank #3 + #1 with W = 1.00 (< 1.05): MUST be skipped.
        lm_tsv.push_str(&format!("W\t{}{}\t1.00\n", a_chars[2], b_chars[0]));
        // 8 valid compounds (ranks #3..#10 paired with b_chars[0]) with ascending W in 1.10..=1.80:
        // top 6 (indices 4..10 -> a_chars[9] down to a_chars[4]) must be retained in descending order.
        for i in 2..10usize {
            let w = 1.10 + ((i - 2) as f64) * 0.10;
            if i == 2 {
                // Skip overwrite of a_chars[2]+b_chars[0] (stays 1.00); pair with b_chars[1] instead.
                lm_tsv.push_str(&format!("W\t{}{}\t{w:.2}\n", a_chars[i], b_chars[1]));
            } else {
                lm_tsv.push_str(&format!("W\t{}{}\t{w:.2}\n", a_chars[i], b_chars[0]));
            }
        }

        let dict = TigerDict::from_yaml(&yaml).expect("dict");
        let mut lm = ZhLm::from_tsv(&lm_tsv);
        lm.build_compound2_index(&dict);

        let entries = lm.lookup_compound2(*b"aabb");
        assert_eq!(entries.len(), 6, "expected top-6 cap per 4-key bucket");
        // Highest priority is a_chars[9] (W=1.80, rank=10), down to a_chars[4] (W=1.30, rank=5).
        assert_eq!(entries[0].c1, a_chars[9]);
        assert_eq!(entries[0].c2, b_chars[0]);
        assert_eq!(entries[0].dict_rank1, 10);
        assert_eq!(entries[0].dict_rank2, 1);
        assert_eq!(entries[5].c1, a_chars[4]);
        assert_eq!(entries[5].dict_rank1, 5);
        // Confirm rank<=2 pair (a_chars[0], b_chars[0]) and low-W pair (a_chars[2], b_chars[0]) excluded.
        assert!(entries.iter().all(|e| e.c1 != a_chars[0] && e.c1 != a_chars[2]));
    }

    #[test]
    fn test_p0_4_matched_order_ge4_strict_w_cap_no_base_clamp_bypass() {
        // Build minimal TCSKNM03 v2 5-gram containing observed bigram `内 -> 存`.
        const HDR: usize = 256;
        const BMETA: usize = 40;
        let vocab: &[(&str, u8)] = &[
            ("<unk>", 10),
            ("<s>", 20),
            ("</s>", 20),
            ("内", 180),
            ("存", 180),
        ];
        let mut buf = vec![0u8; HDR];
        let vocab_off = buf.len() as u64;
        for &(tok, qp) in vocab {
            let b = tok.as_bytes();
            buf.extend_from_slice(&(b.len() as u16).to_le_bytes());
            buf.extend_from_slice(b);
            buf.push(qp);
            buf.push(0u8);
        }
        let vocab_bytes = (buf.len() as u64) - vocab_off;

        // Order 2: [3 (`内`)] -> (4 `存`, q=200)
        let bi_block_off = buf.len() as u64;
        buf.extend_from_slice(&3u16.to_le_bytes());
        buf.push(0u8);
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&4u16.to_le_bytes());
        buf.push(200u8);

        let bi_idx_off = buf.len() as u64;
        buf.extend_from_slice(&3u16.to_le_bytes());
        buf.extend_from_slice(&[0u8; 6]);
        buf.extend_from_slice(&bi_block_off.to_le_bytes());

        let mut dir_offsets = [0u64; 4];
        for o in 0..4 {
            dir_offsets[o] = buf.len() as u64;
            let start = buf.len();
            buf.resize(start + 256 * BMETA, 0);
            if o == 0 {
                let p = start + 3 * BMETA;
                buf[p + 16..p + 24].copy_from_slice(&bi_idx_off.to_le_bytes());
                buf[p + 24..p + 28].copy_from_slice(&1u32.to_le_bytes());
                buf[p + 28..p + 32].copy_from_slice(&1u32.to_le_bytes());
            }
        }

        let total_len = buf.len() as u64;
        buf[0..8].copy_from_slice(b"TCSKNM03");
        buf[8..12].copy_from_slice(&2u32.to_le_bytes());
        buf[12..16].copy_from_slice(&(HDR as u32).to_le_bytes());
        buf[16..24].copy_from_slice(&total_len.to_le_bytes());
        buf[24..28].copy_from_slice(&5u32.to_le_bytes());
        buf[28..32].copy_from_slice(&(vocab.len() as u32).to_le_bytes());
        buf[32..36].copy_from_slice(&256u32.to_le_bytes());
        buf[36..40].copy_from_slice(&16u32.to_le_bytes());
        buf[40..48].copy_from_slice(&vocab_off.to_le_bytes());
        buf[48..56].copy_from_slice(&vocab_bytes.to_le_bytes());
        buf[56..58].copy_from_slice(&0u16.to_le_bytes());
        buf[58..60].copy_from_slice(&1u16.to_le_bytes());
        buf[60..62].copy_from_slice(&2u16.to_le_bytes());
        for o in 0..4 {
            let p = 64 + o * 24;
            buf[p..p + 8].copy_from_slice(&dir_offsets[o].to_le_bytes());
        }
        for i in 0..5 {
            let p = 160 + i * 16;
            buf[p..p + 4].copy_from_slice(&((-60_000_000i32) as u32).to_le_bytes());
            buf[p + 4..p + 8].copy_from_slice(&20_000_000u32.to_le_bytes());
            buf[p + 8..p + 12].copy_from_slice(&((-20_000_000i32) as u32).to_le_bytes());
            buf[p + 12..p + 16].copy_from_slice(&10_000_000u32.to_le_bytes());
        }

        let mut lm = ZhLm::from_tsv("W\t内存\t2.18\n");
        let fg = FivegramLm::from_bytes(buf).expect("synthetic 5g");
        assert!(fg.has_bigram('内' as u32, '存' as u32));
        lm.set_fivegram(fg);

        // Observed bigram + `best_w >= 2.08` + `matched_order >= 4`:
        // Core Invariant #2 MUST cap W boost at `<= 0.60` WITHOUT `base.max(-3.0)` clamping!
        let (rescued_o4, best_w) = lm.apply_oov_compound_rescue_with_match(
            -6.0,
            4,
            4,
            '存',
            &['内', '\0', '\0', '\0'],
            1,
            None,
        );
        assert!((best_w - 2.18).abs() < 1e-12);
        assert!(
            (rescued_o4 - (-5.40)).abs() < 1e-12,
            "matched_order=4 must cap W boost to <= 0.60 without base.max(-3.0) bypass, got {rescued_o4}"
        );

        let (rescued_o5, _) = lm.apply_oov_compound_rescue_with_match(
            -7.5,
            5,
            4,
            '存',
            &['内', '\0', '\0', '\0'],
            1,
            None,
        );
        assert!(
            (rescued_o5 - (-6.90)).abs() < 1e-12,
            "matched_order=5 must cap W boost to <= 0.60, got {rescued_o5}"
        );

        // Pruned backoff (`matched_order == 2`, `hist_depth == 2`) still receives backoff rescue.
        let (rescued_bo, _) = lm.apply_oov_compound_rescue_with_match(
            -6.0,
            2,
            2,
            '存',
            &['内', '\0', '\0', '\0'],
            1,
            None,
        );
        assert!(
            rescued_bo > rescued_o4 + 2.0,
            "pruned backoff matched_order=2 should still receive backoff rescue, got {rescued_bo}"
        );
    }

    #[test]
    fn test_r2_6char_pack_phrase_forward_w_3g_5g_and_nbest_partition() {
        let dict = TigerDict::from_yaml(
            "...\n人\t50000\taa\n工\t50000\tbb\n智\t50000\tcc\n能\t50000\tdd\n技\t50000\tee\n术\t50000\tff\n",
        )
        .unwrap();
        let lm = ZhLm::from_tsv("");
        let mut ov = PackOverlay::default();
        ov.zh_phrases_short
            .insert(['人', '工', '智', '能', '技', '术'], 1.85);

        let tail5 = ['人', '工', '智', '能', '技'];
        // 1. Forward 3-gram scoring with 5-char `zh_tail` fires 6-char pack `W` cohesion!
        let bd3_no_pack = lm.score_zh_char_detailed(
            '术',
            ContextToken::Zh('能'),
            ContextToken::Zh('技'),
            &tail5,
            5,
            &dict,
            None,
        );
        let bd3_with_pack = lm.score_zh_char_detailed(
            '术',
            ContextToken::Zh('能'),
            ContextToken::Zh('技'),
            &tail5,
            5,
            &dict,
            Some(&ov),
        );
        assert!(
            (bd3_with_pack.matched_word_w - 1.85).abs() < 1e-12,
            "expected 6-char pack W=1.85 in 3-gram, got {}",
            bd3_with_pack.matched_word_w
        );
        assert!(
            (bd3_with_pack.total - bd3_no_pack.total - 1.85).abs() < 1e-12,
            "expected +1.85 forward 3-gram cohesion boost"
        );

        // 2. Forward 5-gram OOV/backoff rescue with 5-char `zh_tail` fires 6-char pack `W`!
        let (rescued_no_pack, w_no_pack) =
            lm.apply_oov_compound_rescue_with_match(-6.0, 2, 4, '术', &tail5, 5, None);
        let (rescued_with_pack, w_with_pack) =
            lm.apply_oov_compound_rescue_with_match(-6.0, 2, 4, '术', &tail5, 5, Some(&ov));
        assert_eq!(w_no_pack, 0.0);
        assert!((w_with_pack - 1.85).abs() < 1e-12);
        assert!(
            rescued_with_pack > rescued_no_pack + 4.0,
            "expected strong 6-char pack W rescue in 5-gram, got {rescued_with_pack} vs {rescued_no_pack}"
        );

        // 3. `nbest_partition_adjustment` over the 6-char phrase has zero phantom penalty!
        let run6 = ['人', '工', '智', '能', '技', '术'];
        let adj = lm.nbest_partition_adjustment(&run6, Some(&ov));
        assert!(
            adj.abs() < 1e-12,
            "6-char pack phrase must have zero phantom penalty in nbest_partition_adjustment, got {adj}"
        );
    }
}
