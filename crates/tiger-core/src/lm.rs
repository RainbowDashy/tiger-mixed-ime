use std::sync::{Arc, OnceLock};
use crate::compiled::{
    FrozenMap, LmVocab, MappedCharMeta, MappedIdVal, MappedPairCsr, MappedTrigramCsr,
    MappedWordsShort, QUANT_COUNT, QuantScale, Table,
};
use std::collections::HashMap;
use tiger_types::SpanKind;

use crate::dict::TigerDict;
pub use crate::fivegram::FivegramProbCache;
use crate::fivegram::{FivegramLm, ResolvedFgCtx, EOS_CP};
use crate::neural::TinyTransformerLm;
use crate::packs::PackOverlay;

/// Hybrid context token: an entire English span collapses to a single `En` token
/// so multi-letter English words do not flush Chinese left-context.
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
        Self { ln_true_u, ln_kn_u: ln_true_u, ln_bow1: -1.35, ln_bos_bi: ln_true_u, ln_eos: 0.0 }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct ZhStepBreakdown {
    pub total: f64,
    pub ngram_ln_prob: f64,
    pub matched_word_w: f64,
    pub matched_order: u8,
    pub hist_depth: u8,
}

const COMPOUND2_MIN_W: f64 = 1.05;
const COMPOUND2_MAX_PER_KEY: usize = 6;
const COMPOUND2_MAX_SLOT_RANK: usize = 36;
const COMPOUND2_BLOCK: usize = 64;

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

#[derive(Debug)]
struct Compound2Block {
    ranges: Vec<(usize, usize)>,
    entries: Vec<Compound2Entry>,
}

#[derive(Debug)]
struct MappedCompound2 {
    dir: Table,
    entries: Table,
    blocks: OnceLock<Box<[OnceLock<Compound2Block>]>>,
}

#[derive(Debug)]
pub struct ZhLm {
    pub(crate) char_meta: FrozenMap<char, CharLmMeta, MappedCharMeta>,
    has_kn_meta: bool,
    pub(crate) bigrams: FrozenMap<(char, char), f64, MappedPairCsr<f64>>,
    pub(crate) trigrams: FrozenMap<(char, char, char), f64, MappedTrigramCsr>,
    pub(crate) words_short: FrozenMap<[char; 5], f64, MappedWordsShort>,
    pub(crate) pair_cohesion: FrozenMap<(char, char), f32, MappedPairCsr<f32>>,
    pub(crate) max_pair_cohesion_first: FrozenMap<char, f32, MappedIdVal<f32>>,
    compound2_index: HashMap<[u8; 4], Box<[Compound2Entry]>>,
    mapped_compound2: Option<MappedCompound2>,
    pub(crate) x_left: FrozenMap<char, f64, MappedIdVal<f64>>,
    pub(crate) x_right: FrozenMap<char, f64, MappedIdVal<f64>>,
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
                        let parsed_kn = (parts.len() >= 7).then(|| {
                            let fs: [f64; 5] = (0..5)
                                .map(|i| parts[2 + i].trim().parse::<f64>().ok().filter(|v| v.is_finite()))
                                .collect::<Option<Vec<_>>>()?
                                .try_into()
                                .ok()?;
                            Some(CharLmMeta {
                                ln_true_u: fs[0],
                                ln_kn_u: fs[1],
                                ln_bow1: fs[2],
                                ln_bos_bi: fs[3],
                                ln_eos: fs[4],
                            })
                        }).flatten();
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
                    if let (Some(c1), Some(c2), None, Ok(val)) =
                        (chars.next(), chars.next(), chars.next(), parts[2].trim().parse::<f64>())
                    {
                        bigrams.insert((c1, c2), val);
                    }
                }
                "T" => {
                    let mut chars = parts[1].chars();
                    if let (Some(c1), Some(c2), Some(c3), None, Ok(val)) = (
                        chars.next(),
                        chars.next(),
                        chars.next(),
                        chars.next(),
                        parts[2].trim().parse::<f64>(),
                    ) {
                        trigrams.insert((c1, c2, c3), val);
                    }
                }
                "W" => {
                    if let Ok(val) = parts[2].trim().parse::<f64>() {
                        let chars: Vec<char> = parts[1].trim().chars().collect();
                        if (2..=5).contains(&chars.len()) {
                            let mut key = ['\0'; 5];
                            key[..chars.len()].copy_from_slice(&chars);
                            words_short.entry(key).and_modify(|cur: &mut f64| *cur = cur.max(val)).or_insert(val);
                        } else if chars.len() > 5 {
                            long_word_count += 1;
                        }
                    }
                }
                "X" if parts.len() >= 4 => {
                    let mut chars = parts[2].chars();
                    if let (Some(c), None, Ok(val)) =
                        (chars.next(), chars.next(), parts[3].trim().parse::<f64>())
                    {
                        match parts[1].trim() {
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
                _ => {}
            }
        }

        let phrase_count = words_short.len() + long_word_count;
        Self::from_compiled_parts(
            char_meta, has_kn_meta, bigrams, trigrams, words_short, x_left, x_right, phrase_count,
        )
    }

    #[allow(dead_code)]
    pub(crate) fn char_meta_map(&self) -> &HashMap<char, CharLmMeta> { &self.char_meta }
    pub(crate) fn has_kn_meta(&self) -> bool { self.has_kn_meta }
    #[allow(dead_code)]
    pub(crate) fn bigrams(&self) -> &HashMap<(char, char), f64> { &self.bigrams }
    #[allow(dead_code)]
    pub(crate) fn trigrams(&self) -> &HashMap<(char, char, char), f64> { &self.trigrams }
    #[allow(dead_code)]
    pub(crate) fn words_short(&self) -> &HashMap<[char; 5], f64> { &self.words_short }
    #[allow(dead_code)]
    pub(crate) fn x_left(&self) -> &HashMap<char, f64> { &self.x_left }
    #[allow(dead_code)]
    pub(crate) fn x_right(&self) -> &HashMap<char, f64> { &self.x_right }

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
        let (bigram_count, trigram_count) = (bigrams.len(), trigrams.len());
        let phrase_count = phrase_count.max(words_short.len());
        let mut lm = Self {
            char_meta: char_meta.into(),
            has_kn_meta,
            bigrams: bigrams.into(),
            trigrams: trigrams.into(),
            words_short: words_short.into(),
            pair_cohesion: HashMap::new().into(),
            max_pair_cohesion_first: HashMap::new().into(),
            compound2_index: HashMap::new(),
            mapped_compound2: None,
            x_left: x_left.into(),
            x_right: x_right.into(),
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
        let mut record = |a: char, b: char, eff: f32, floor: f32| {
            if eff >= floor {
                self.pair_cohesion.entry((a, b)).and_modify(|v| *v = v.max(eff)).or_insert(eff);
                self.max_pair_cohesion_first.entry(a).and_modify(|v| *v = v.max(eff)).or_insert(eff);
            }
        };
        for (&key, &w) in &self.words_short {
            if key[0] == '\0' || key[1] == '\0' {
                continue;
            }
            let wlen = key.iter().filter(|&&c| c != '\0').count();
            record(key[0], key[1], if wlen == 2 { w as f32 } else { (0.78 * w) as f32 }, 0.80);
            if wlen >= 3 && key[2] != '\0' {
                record(key[1], key[2], (0.70 * w) as f32, 0.85);
            }
            if wlen == 4 && key[3] != '\0' {
                record(key[2], key[3], (0.70 * w) as f32, 0.85);
            }
        }
    }

    #[inline]
    pub(crate) fn max_pair_cohesion(&self, c1: char) -> f32 {
        self.max_pair_cohesion_first.lookup(&c1).unwrap_or(0.0)
    }

    #[inline]
    pub(crate) fn pair_cohesion(&self, c1: char, c2: char) -> f32 {
        self.pair_cohesion.lookup(&(c1, c2)).unwrap_or(0.0)
    }

    /// Build 4-key (`2+2`) compound lattice bridge index for `2code` cruise mode:
    /// 2-char CJK words (`W >= 1.05`) with at least one `dict_rank >= 3`, top 6 per key.
    pub(crate) fn build_compound2_index(&mut self, dict: &TigerDict) {
        if self.mapped_compound2.is_some() { return; }
        self.compound2_index = self.make_compound2_index(dict);
    }

    fn make_compound2_index(&self, dict: &TigerDict) -> HashMap<[u8; 4], Box<[Compound2Entry]>> {
        let mut index = HashMap::new();
        let char_2codes = dict.collect_char_2codes(COMPOUND2_MAX_SLOT_RANK);
        if char_2codes.is_empty() {
            return index;
        }

        let mut buckets: HashMap<[u8; 4], Vec<(f64, Compound2Entry)>> = HashMap::new();
        for (&key, &w) in &self.words_short {
            if w < COMPOUND2_MIN_W || key[0] == '\0' || key[1] == '\0' || key[2] != '\0' {
                continue;
            }
            let (c1, c2) = (key[0], key[1]);
            if !is_cjk_char(c1) || !is_cjk_char(c2) {
                continue;
            }
            let (Some(codes1), Some(codes2)) = (char_2codes.get(&c1), char_2codes.get(&c2)) else {
                continue;
            };
            let priority = w + 0.25 * (self.unigram_ln_prob(c1, dict) + self.unigram_ln_prob(c2, dict));
            for &(code1, dict_rank1, kind1, cruise_only1) in codes1 {
                for &(code2, dict_rank2, kind2, cruise_only2) in codes2 {
                    if dict_rank1 <= 2 && dict_rank2 <= 2 {
                        continue;
                    }
                    buckets.entry([code1[0], code1[1], code2[0], code2[1]]).or_default().push((
                        priority,
                        Compound2Entry { c1, c2, kind1, cruise_only1, dict_rank1, kind2, cruise_only2, dict_rank2 },
                    ));
                }
            }
        }

        index.reserve(buckets.len());
        for (key4, mut list) in buckets {
            list.sort_by(|(pa, a), (pb, b)| {
                pb.total_cmp(pa)
                    .then_with(|| a.c1.cmp(&b.c1))
                    .then_with(|| a.c2.cmp(&b.c2))
                    .then_with(|| a.dict_rank1.cmp(&b.dict_rank1))
                    .then_with(|| a.dict_rank2.cmp(&b.dict_rank2))
            });
            let mut kept: Vec<Compound2Entry> = Vec::with_capacity(COMPOUND2_MAX_PER_KEY);
            for (_, entry) in list {
                if !kept.iter().any(|e| e.c1 == entry.c1 && e.c2 == entry.c2) {
                    kept.push(entry);
                    if kept.len() >= COMPOUND2_MAX_PER_KEY {
                        break;
                    }
                }
            }
            if !kept.is_empty() {
                index.insert(key4, kept.into_boxed_slice());
            }
        }
        index
    }

    pub(crate) fn compound2_tables(&self, dict: &TigerDict) -> (Vec<(u32,u32,u32)>, Vec<Compound2Entry>) {
        if let Some(mc) = &self.mapped_compound2 {
            return ((0..mc.dir.count).filter_map(|i| mc.dir.read(i)).collect(), (0..mc.entries.count).filter_map(|i| mc.entries.read(i)).collect());
        }
        let built;
        let index = if self.compound2_index.is_empty() { built = self.make_compound2_index(dict); &built } else { &self.compound2_index };
        let mut buckets: Vec<_> = index.iter().collect(); buckets.sort_unstable_by_key(|(key,_)| **key);
        let (mut directory, mut entries) = (Vec::new(), Vec::new());
        for (key, values) in buckets {
            directory.push((u32::from_be_bytes(*key), entries.len() as u32, values.len() as u32));
            entries.extend_from_slice(values);
        }
        (directory, entries)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_mapped(
        tables: Vec<Table>,
        csrs: Vec<Table>,
        scales: [QuantScale; QUANT_COUNT],
        char_meta_present: usize,
        has_kn_meta: bool,
        phrase_count: usize,
        validate: bool,
    ) -> Result<Self, String> {
        let mut t = tables.into_iter();
        let mut c = csrs.into_iter();
        let vocab_table = t.next().unwrap();
        if vocab_table.count > 65_534 {
            return Err("Compiled LM vocab exceeds 65534 entries".into());
        }
        let vocab = Arc::new(LmVocab::new(vocab_table));
        let char_meta_table = t.next().unwrap();
        if char_meta_table.count != 0 && char_meta_table.count != vocab.len() {
            return Err("Compiled char_meta length does not match LM vocab".into());
        }
        let char_meta = FrozenMap::mapped(MappedCharMeta::new(
            Arc::clone(&vocab),
            char_meta_table,
            [scales[0], scales[1], scales[2], scales[3], scales[4]],
            char_meta_present,
        ));
        let bigrams = FrozenMap::mapped(MappedPairCsr::new(
            Arc::clone(&vocab),
            t.next().unwrap(),
            c.next().unwrap(),
            scales[5],
        ));
        let trigrams = FrozenMap::mapped(MappedTrigramCsr::new(
            Arc::clone(&vocab),
            t.next().unwrap(),
            c.next().unwrap(),
            scales[6],
        ));
        let words2 = MappedPairCsr::new(
            Arc::clone(&vocab),
            t.next().unwrap(),
            c.next().unwrap(),
            scales[7],
        );
        let words_short = FrozenMap::mapped(MappedWordsShort::new(
            Arc::clone(&vocab),
            words2,
            t.next().unwrap(),
            c.next().unwrap(),
            scales[8],
        ));
        let x_left = FrozenMap::mapped(MappedIdVal::new(
            Arc::clone(&vocab),
            t.next().unwrap(),
            scales[9],
        ));
        let x_right = FrozenMap::mapped(MappedIdVal::new(
            Arc::clone(&vocab),
            t.next().unwrap(),
            scales[10],
        ));
        let pair_cohesion = FrozenMap::mapped(MappedPairCsr::new(
            Arc::clone(&vocab),
            t.next().unwrap(),
            c.next().unwrap(),
            scales[11],
        ));
        let max_pair_cohesion_first = FrozenMap::mapped(MappedIdVal::new(
            Arc::clone(&vocab),
            t.next().unwrap(),
            scales[12],
        ));
        let dir = t.next().unwrap();
        let entries = t.next().unwrap();
        if validate {
            vocab.validate()?;
            char_meta.validate()?;
            bigrams.validate()?;
            trigrams.validate()?;
            words_short.validate()?;
            x_left.validate()?;
            x_right.validate()?;
            pair_cohesion.validate()?;
            max_pair_cohesion_first.validate()?;
            for i in 0..dir.count {
                let (_, start, len) = dir.read::<(u32, u32, u32)>(i).unwrap();
                if (start as usize).checked_add(len as usize).is_none_or(|end| end > entries.count) {
                    return Err("Invalid compiled compound range".into());
                }
            }
            for i in 0..entries.count {
                entries.read::<Compound2Entry>(i).ok_or("Invalid compiled compound entry")?;
            }
        }
        Ok(Self {
            bigram_count: bigrams.len(),
            trigram_count: trigrams.len(),
            char_meta,
            has_kn_meta,
            bigrams,
            trigrams,
            words_short,
            x_left,
            x_right,
            pair_cohesion,
            max_pair_cohesion_first,
            compound2_index: HashMap::new(),
            mapped_compound2: Some(MappedCompound2 { dir, entries, blocks: OnceLock::new() }),
            fivegram: None,
            neural: None,
            phrase_count,
        })
    }

    #[inline]
    pub(crate) fn lookup_compound2(&self, key4: [u8; 4]) -> &[Compound2Entry] {
        if let Some(mc) = &self.mapped_compound2 {
            let Some(dir_idx) = mc.dir.find(&u32::from_be_bytes(key4)) else { return &[]; };
            let blocks = mc.blocks.get_or_init(|| {
                (0..mc.dir.count.div_ceil(COMPOUND2_BLOCK))
                    .map(|_| OnceLock::new())
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
            });
            let block_idx = dir_idx / COMPOUND2_BLOCK;
            let local_idx = dir_idx % COMPOUND2_BLOCK;
            let block = blocks[block_idx].get_or_init(|| {
                let row_start = block_idx * COMPOUND2_BLOCK;
                let row_end = (row_start + COMPOUND2_BLOCK).min(mc.dir.count);
                let mut ranges = Vec::with_capacity(row_end - row_start);
                let mut entries = Vec::new();
                for r in row_start..row_end {
                    let lo = entries.len();
                    if let Some((_, start, len)) = mc.dir.read::<(u32, u32, u32)>(r) {
                        let s = start as usize;
                        let e = s.saturating_add(len as usize).min(mc.entries.count);
                        for idx in s..e {
                            if let Some(item) = mc.entries.read::<Compound2Entry>(idx) {
                                entries.push(item);
                            }
                        }
                    }
                    ranges.push((lo, entries.len()));
                }
                Compound2Block { ranges, entries }
            });
            return block.ranges.get(local_idx).and_then(|&(lo, hi)| block.entries.get(lo..hi)).unwrap_or(&[]);
        }
        self.compound2_index.get(&key4).map(|b| &**b).unwrap_or(&[])
    }

    pub fn set_fivegram(&mut self, fg: FivegramLm) { self.fivegram = Some(fg); }
    pub fn has_fivegram(&self) -> bool { self.fivegram.is_some() }
    pub fn set_neural(&mut self, nn: TinyTransformerLm) { self.neural = Some(nn); }
    pub fn has_neural(&self) -> bool { self.neural.is_some() }

    #[inline]
    pub fn is_oov_or_ext_5g(&self, ch: char) -> bool {
        self.fivegram.as_ref().is_some_and(|fg| (ch as u32) > 0x9FFF || !fg.is_known_cp(ch as u32))
    }

    #[inline]
    pub fn is_common_char_for_2code(&self, ch: char) -> bool {
        (ch as u32) <= 0x9FFF
            && (self.fivegram.as_ref().is_some_and(|fg| fg.freq_rank(ch as u32) <= 4500)
                || self.char_meta.lookup(&ch).is_some_and(|m| m.ln_true_u > -8.8))
    }

    #[inline]
    pub(crate) fn is_partitionable_known_phrase(&self, chars: &[char], pack_overlay: Option<&PackOverlay>) -> bool {
        let n = chars.len();
        if !(2..=6).contains(&n) {
            return false;
        }
        let mut dp = [false; 7];
        dp[0] = true;
        for i in 0..n {
            if !dp[i] {
                continue;
            }
            for wlen in 2..=(n - i).min(6) {
                let mut key = ['\0'; 6];
                for (k, &ch) in chars[i..i + wlen].iter().enumerate() {
                    key[k] = ch;
                }
                if self.word_cohesion_6_with_overlay(&key, pack_overlay).is_some_and(|w| w > 0.0) {
                    dp[i + wlen] = true;
                }
            }
        }
        dp[n]
    }

    #[inline]
    fn word_cohesion_6_with_overlay(&self, key: &[char; 6], pack_overlay: Option<&PackOverlay>) -> Option<f64> {
        let base = (key[5] == '\0')
            .then(|| self.words_short.lookup(&[key[0], key[1], key[2], key[3], key[4]]))
            .flatten();
        let pack = pack_overlay.and_then(|po| po.zh_phrase_weight(key));
        match (base, pack) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        }
    }

    #[inline]
    fn suffix_cohesion(
        &self,
        zh_tail: &[char],
        tlen: usize,
        prefix_take: usize,
        ch: char,
        pack_overlay: Option<&PackOverlay>,
    ) -> Option<f64> {
        if prefix_take == 5 && pack_overlay.is_none() {
            return None;
        }
        let start = tlen - prefix_take;
        let mut key6 = ['\0'; 6];
        key6[..prefix_take].copy_from_slice(&zh_tail[start..start + prefix_take]);
        key6[prefix_take] = ch;
        self.word_cohesion_6_with_overlay(&key6, pack_overlay)
    }

    /// Monotonic `W` compound rescue: full rescue when bigram is unobserved, capped at `<= 0.60`
    /// on full 4/5-gram hits (`matched_order >= 4`), and proportional rescue on pruned backoffs.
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
        let tlen = (zh_tail_len as usize).min(zh_tail.len()).min(5);
        if tlen == 0 {
            return (base, 0.0);
        }
        let observed = self
            .fivegram
            .as_ref()
            .is_some_and(|fg| fg.has_bigram(zh_tail[tlen - 1] as u32, ch as u32));

        let mut best_w = 0.0_f64;
        let mut best_w_len = 0_u8;
        for prefix_take in 1..=tlen {
            if let Some(b) = self.suffix_cohesion(zh_tail, tlen, prefix_take, ch, pack_overlay) {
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
            let extra = if matched_order <= 2 && hist_depth >= 2 { 2.05 } else { 1.20 };
            return (base.max(-3.0) + extra, best_w);
        } else {
            let gentle = if best_w >= 0.68 { ((best_w - 0.62) * 0.58).clamp(0.0, 0.60) } else { 0.0 };
            let backoff_word_boost = if best_w >= 0.52 && matched_order < 4 {
                if best_w_len >= 3 && matched_order < best_w_len {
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
        (base, best_w)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn finish_score_zh_5g_detailed(
        &self,
        (base, matched_order): (f64, u8),
        hist_depth: u8,
        ch: char,
        zh_tail: &[char],
        zh_tail_len: u8,
        apply_oov_guard: bool,
        pack_overlay: Option<&PackOverlay>,
    ) -> ZhStepBreakdown {
        let (rescued, best_w) = self.apply_oov_compound_rescue_with_match(
            base, matched_order, hist_depth, ch, zh_tail, zh_tail_len, pack_overlay,
        );
        let total = if apply_oov_guard && best_w == 0.0 && self.is_oov_or_ext_5g(ch) {
            rescued - 4.5
        } else {
            rescued
        };
        ZhStepBreakdown { total, ngram_ln_prob: base, matched_word_w: best_w, matched_order, hist_depth }
    }

    #[inline]
    pub fn resolve_fivegram_ctx(&self, h_cps: &[u32]) -> Option<ResolvedFgCtx> {
        self.fivegram.as_ref().map(|fg| fg.resolve_ctx(h_cps))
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
        let step = self.fivegram.as_ref().map_or((-8.0, 1), |fg| fg.step_ln_prob_with_order(h_cps, ch as u32));
        self.finish_score_zh_5g_detailed(step, h_cps.len().min(4) as u8, ch, zh_tail, zh_tail_len, apply_oov_guard, pack_overlay)
    }

    #[inline]
    pub(crate) fn score_zh_5g_with_ctx_detailed(
        &self,
        ch: char,
        ctx: &ResolvedFgCtx,
        zh_tail: &[char],
        zh_tail_len: u8,
        apply_oov_guard: bool,
        pack_overlay: Option<&PackOverlay>,
    ) -> ZhStepBreakdown {
        let step = self.fivegram.as_ref().map_or((-8.0, 1), |fg| fg.step_ln_prob_with_resolved_ctx(ctx, ch as u32));
        self.finish_score_zh_5g_detailed(step, ctx.hist_len(), ch, zh_tail, zh_tail_len, apply_oov_guard, pack_overlay)
    }

    #[cfg(test)]
    pub(crate) fn score_zh_5g_with_guard(&self, ch: char, h_cps: &[u32], zh_tail: &[char], zh_tail_len: u8, apply_oov_guard: bool) -> f64 {
        self.score_zh_5g_detailed(ch, h_cps, zh_tail, zh_tail_len, apply_oov_guard, None).total
    }

    #[inline]
    pub fn step_ln_prob_cached(&self, h_cps: &[u32], next_cp: u32, cache: &mut FivegramProbCache) -> f64 {
        self.fivegram.as_ref().map_or(-8.0, |fg| fg.step_ln_prob_cached(h_cps, next_cp, cache))
    }

    #[inline]
    pub fn step_ln_prob_cached_with_order(&self, h_cps: &[u32], next_cp: u32, cache: &mut FivegramProbCache) -> (f64, u8) {
        self.fivegram.as_ref().map_or((-8.0, 1), |fg| fg.step_ln_prob_cached_with_order(h_cps, next_cp, cache))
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
        let step = self.fivegram.as_ref().map_or((-8.0, 1), |fg| fg.step_ln_prob_cached_with_order(h_cps, ch as u32, cache));
        self.finish_score_zh_5g_detailed(step, h_cps.len().min(4) as u8, ch, zh_tail, zh_tail_len, apply_oov_guard, pack_overlay)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn score_zh_5g_cached_with_ctx_detailed(
        &self,
        ch: char,
        ctx: &ResolvedFgCtx,
        zh_tail: &[char],
        zh_tail_len: u8,
        apply_oov_guard: bool,
        pack_overlay: Option<&PackOverlay>,
        cache: &mut FivegramProbCache,
    ) -> ZhStepBreakdown {
        let step = self.fivegram.as_ref().map_or((-8.0, 1), |fg| fg.step_ln_prob_cached_with_resolved_ctx(ctx, ch as u32, cache));
        self.finish_score_zh_5g_detailed(step, ctx.hist_len(), ch, zh_tail, zh_tail_len, apply_oov_guard, pack_overlay)
    }

    #[inline]
    pub fn eos_ln_prob_5g(&self, h_cps: &[u32]) -> f64 {
        self.fivegram.as_ref().map_or(0.0, |fg| fg.step_ln_prob(h_cps, EOS_CP))
    }

    #[inline]
    pub fn eos_ln_prob_5g_cached(&self, h_cps: &[u32], cache: &mut FivegramProbCache) -> f64 {
        self.fivegram.as_ref().map_or(0.0, |fg| fg.step_ln_prob_cached(h_cps, EOS_CP, cache))
    }

    #[inline]
    pub fn char_isolation_penalty_5g(&self, ch: char, left_zh: Option<char>, right_zh: Option<char>) -> f64 {
        let Some(fg) = &self.fivegram else { return 0.0 };
        let cp = ch as u32;
        let rank = fg.freq_rank(cp);
        if rank <= 3200 && cp <= 0x9FFF {
            return 0.0;
        }
        if left_zh.is_some_and(|l| fg.has_bigram(l as u32, cp))
            || right_zh.is_some_and(|r| fg.has_bigram(cp, r as u32))
        {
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
        const FALLBACK_LM: &str = concat!(
            "B\t写个\t-2.4\nB\t我用\t-1.8\nB\t虎码\t-0.7\nB\t整句\t-1.1\nB\t输入\t-0.9\n",
            "B\t句输\t-2.8\nB\t入效\t-3.2\nB\t效率\t-0.8\nB\t率很\t-2.2\nB\t很高\t-1.0\n",
            "B\t代码\t-1.1\nB\t仓库\t-1.0\nB\t服务\t-1.2\nB\t调用\t-1.3\nB\t接口\t-1.1\n",
            "B\t提交\t-1.2\nB\t上的\t-1.4\nB\t项目\t-1.2\nB\t测试\t-1.2\nB\t问题\t-1.1\n",
            "B\t我们\t-1.1\nB\t这个\t-1.3\nB\t可以\t-1.1\nB\t需要\t-1.3\n",
            "W\t虎码\t2.6\nW\t整句\t2.2\nW\t输入\t2.4\nW\t效率\t2.5\nW\t很高\t2.3\n",
            "W\t代码\t1.8\nW\t仓库\t2.0\nW\t服务\t1.8\nW\t调用\t1.8\nW\t接口\t1.9\n",
            "W\t提交\t1.8\nW\t上的\t1.2\nW\t项目\t1.8\nW\t测试\t1.8\nW\t问题\t1.8\n",
            "W\t我们\t1.5\nW\t这个\t1.4\nW\t可以\t1.5\n",
            "X\tL\t用\t1.1\nX\tL\t写\t0.9\nX\tL\t个\t0.9\nX\tL\t在\t1.0\n",
            "X\tL\t把\t0.9\nX\tL\t调\t0.8\nX\tL\t交\t0.9\nX\tL\t看\t0.7\n",
            "X\tR\t的\t1.0\nX\tR\t上\t1.0\nX\tR\t中\t0.9\nX\tR\t了\t0.8\n",
            "X\tR\t里\t0.9\nX\tR\t仓\t1.1\nX\tR\t服\t0.9\nX\tR\t接\t0.9\n",
            "X\tR\t代\t0.9\nX\tR\t项\t0.8\nX\tR\t写\t0.9\n",
        );
        Self::from_tsv(FALLBACK_LM)
    }

    /// Supplement Chinese phrase cohesion (`W`) and conditional bigrams (`B`) from `tigress_ci.dict.yaml`
    /// without overwriting explicit entries already loaded from `zh_lm.tsv`.
    pub fn ingest_rime_phrase_dict(&mut self, content: &str) {
        self.mapped_compound2 = None;
        self.compound2_index.clear();
        let (cols, body) = crate::dict::parse_rime_yaml(content);
        let prior_long = self.phrase_count.saturating_sub(self.words_short.len());
        let mut c1_totals: HashMap<char, u64> = HashMap::new();
        let mut pair_weights: HashMap<(char, char), u64> = HashMap::new();
        let mut added_long = 0usize;

        for (_, line) in body {
            let parts: Vec<&str> = line.split('\t').collect();
            let word_opt = if cols.has_cols {
                cols.text.or(Some(0)).and_then(|i| parts.get(i).copied())
            } else {
                parts.first().copied()
            };
            let Some(word) = word_opt.map(str::trim) else { continue };
            let weight_s = if cols.has_cols {
                cols.weight.and_then(|i| parts.get(i).copied())
            } else if let Some(&p1) = parts.get(1) {
                if p1.trim().parse::<u64>().is_ok() { Some(p1) } else { parts.get(2).copied() }
            } else {
                None
            };
            let weight: u64 = weight_s.and_then(|s| s.trim().parse().ok()).unwrap_or(0);
            if weight == 0 {
                continue;
            }
            let chars: Vec<char> = word.chars().collect();
            if chars.len() < 2 || !chars.iter().all(|&c| is_cjk_char(c)) {
                continue;
            }
            if !self.has_kn_meta {
                for win in chars.windows(2) {
                    let t = c1_totals.entry(win[0]).or_insert(0);
                    *t = t.saturating_add(weight);
                    let p = pair_weights.entry((win[0], win[1])).or_insert(0);
                    *p = p.saturating_add(weight);
                }
            }
            let bonus = (0.155 * (weight as f64 + 1.0).ln() - 0.20 + 0.22 * (chars.len() as f64 - 2.0))
                .clamp(0.05, 1.92);
            if chars.len() <= 5 {
                let mut key = ['\0'; 5];
                key[..chars.len()].copy_from_slice(&chars);
                self.words_short.entry(key).or_insert(bonus);
            } else {
                added_long = added_long.saturating_add(1);
            }
        }

        if !self.has_kn_meta {
            for ((c1, c2), pw) in pair_weights {
                if pw >= 25 && !self.bigrams.contains_key(&(c1, c2)) {
                    let denom = (c1_totals.get(&c1).copied().unwrap_or(pw) as f64) + 2500.0;
                    self.bigrams.insert((c1, c2), ((pw as f64) / denom).ln().clamp(-8.50, -1.20));
                }
            }
        }

        self.bigram_count = self.bigrams.len();
        self.phrase_count = self.words_short.len().saturating_add(prior_long).saturating_add(added_long);
        self.rebuild_pair_cohesion_index();
    }

    #[inline]
    pub(crate) fn char_lm_meta(&self, ch: char, dict: &TigerDict) -> CharLmMeta {
        if let Some(meta) = self.char_meta.lookup(&ch) {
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
        if self.has_kn_meta { self.char_lm_meta(ch, dict).ln_eos } else { 0.0 }
    }

    pub fn score_zh_char(&self, ch: char, prev2: ContextToken, prev1: ContextToken, zh_tail: &[char], zh_tail_len: u8, dict: &TigerDict) -> f64 {
        self.score_zh_char_detailed(ch, prev2, prev1, zh_tail, zh_tail_len, dict, None).total
    }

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
                let bo_u = if self.has_kn_meta { 0.60 * m_ch.ln_kn_u + 0.40 * m_ch.ln_true_u } else { m_ch.ln_kn_u };
                let bo_ln = m_c1.ln_bow1 + bo_u;
                let tri_hit = if let ContextToken::Zh(c0) = prev2 { self.trigrams.lookup(&(c0, c1, ch)) } else { None };
                if let Some(ln_t) = tri_hit {
                    if self.has_kn_meta {
                        let b = self.bigrams.lookup(&(c1, ch)).unwrap_or(bo_ln).exp();
                        ((0.88 * ln_t.exp() + 0.11 * b + 0.01 * u_kn).ln(), 3)
                    } else {
                        let b = self.bigrams.lookup(&(c1, ch)).map_or(u_kn, |v| v.exp());
                        ((0.80 * ln_t.exp() + 0.18 * b + 0.02 * u_kn).ln(), 3)
                    }
                } else if let Some(ln_b) = self.bigrams.lookup(&(c1, ch)) {
                    let (w_b, w_u) = if self.has_kn_meta { (0.98, 0.02) } else { (0.94, 0.06) };
                    ((w_b * ln_b.exp() + w_u * u_kn).ln(), 2)
                } else {
                    (bo_ln, 1)
                }
            }
            ContextToken::En => match prev2 {
                ContextToken::Zh(c0) => match self.bigrams.lookup(&(c0, ch)) {
                    Some(ln_b) => ((0.30 * ln_b.exp() + 0.70 * u_kn).ln(), 1),
                    None => (m_ch.ln_kn_u, 1),
                },
                _ => (m_ch.ln_kn_u, 1),
            },
            ContextToken::Bos => (m_ch.ln_bos_bi, 1),
        };

        let tlen = (zh_tail_len as usize).min(zh_tail.len()).min(5);
        let (mut best_word_bonus, mut raw_best_w_matched) = (0.0_f64, 0.0_f64);
        for prefix_take in 1..=tlen {
            if let Some(raw_bonus) = self.suffix_cohesion(zh_tail, tlen, prefix_take, ch, pack_overlay) {
                let bonus = if prefix_take == 1 && matched_order >= 2 && raw_bonus < 1.6 { raw_bonus * 0.75 } else { raw_bonus };
                if bonus > best_word_bonus {
                    best_word_bonus = bonus;
                    raw_best_w_matched = raw_bonus;
                }
            }
        }

        ZhStepBreakdown {
            total: base_ln + best_word_bonus,
            ngram_ln_prob: base_ln,
            matched_word_w: raw_best_w_matched,
            matched_order,
            hist_depth,
        }
    }

    pub(crate) fn char_isolation_penalty_3g(&self, left: Option<char>, ch: char, right: Option<char>, dict: &TigerDict) -> f64 {
        let ln_u = self.unigram_ln_prob(ch, dict);
        let non_bmp = (ch as u32) > 0xFFFF;
        if (!non_bmp && ln_u >= -11.2)
            || left.is_some_and(|l| self.bigrams.contains_key(&(l, ch)))
            || right.is_some_and(|r| self.bigrams.contains_key(&(ch, r)))
        {
            0.0
        } else if non_bmp || ln_u < -13.0 {
            4.5
        } else {
            2.5
        }
    }

    /// Non-overlapping optimal word-partition adjustment (`dp_best - overlapping_sum <= 0.0`)
    /// penalizing overlapping `W` double-counts in 3-gram N-best reranking.
    pub(crate) fn nbest_partition_adjustment(&self, zh_run: &[char], pack_overlay: Option<&PackOverlay>) -> f64 {
        let n = zh_run.len();
        if n < 3 {
            return 0.0;
        }
        let mut stack_dp = [0.0_f64; 65];
        let mut heap_dp = Vec::new();
        let dp_slice: &mut [f64] = if n <= 64 {
            &mut stack_dp[..=n]
        } else {
            heap_dp.resize(n + 1, 0.0);
            &mut heap_dp
        };

        let mut overlapping_sum = 0.0_f64;
        for end in 1..=n {
            let (mut best, mut max_ending_here) = (dp_slice[end - 1], 0.0_f64);
            for wlen in 2..=end.min(6) {
                let start = end - wlen;
                let mut key = ['\0'; 6];
                key[..wlen].copy_from_slice(&zh_run[start..end]);
                if let Some(w) = self.word_cohesion_6_with_overlay(&key, pack_overlay) {
                    max_ending_here = max_ending_here.max(w);
                    best = best.max(dp_slice[start] + w);
                }
            }
            dp_slice[end] = best;
            overlapping_sum += max_ending_here;
        }
        (dp_slice[n] - overlapping_sum).min(0.0)
    }

    pub fn cross_left_bonus(&self, prev1: ContextToken) -> f64 {
        if let ContextToken::Zh(c) = prev1 { self.x_left.lookup(&c).unwrap_or(0.0) } else { 0.0 }
    }

    pub fn cross_right_bonus(&self, prev1: ContextToken, next_zh: char) -> f64 {
        if prev1 == ContextToken::En { self.x_right.lookup(&next_zh).unwrap_or(0.0) } else { 0.0 }
    }
}

pub fn seed_context_from_history(history: &str) -> ([ContextToken; 2], [char; 5], u8) {
    let trimmed = history.trim_end_matches(' ');
    if trimmed.is_empty() {
        return ([ContextToken::Bos, ContextToken::Bos], ['\0'; 5], 0);
    }
    let skip = trimmed.chars().count().saturating_sub(64);
    let mut tokens: Vec<ContextToken> = Vec::new();
    let mut zh_run: Vec<char> = Vec::new();
    let mut in_en = false;

    for ch in trimmed.chars().skip(skip) {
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
            tokens.clear();
            zh_run.clear();
            in_en = false;
        }
    }

    let prev1 = tokens.last().copied().unwrap_or(ContextToken::Bos);
    let prev2 = if tokens.len() >= 2 { tokens[tokens.len() - 2] } else { ContextToken::Bos };
    let take = zh_run.len().min(5);
    let mut tail = ['\0'; 5];
    tail[..take].copy_from_slice(&zh_run[zh_run.len() - take..]);
    ([prev2, prev1], tail, take as u8)
}

pub fn is_cjk_char(c: char) -> bool {
    matches!(c, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}' | '\u{20000}'..='\u{323AF}' | '\u{F900}'..='\u{FAFF}')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resolve_fivegram_ctx_and_score_with_ctx_parity_across_all_backends() {
        let mut lm_none = ZhLm::from_tsv("W\t朋友\t2.10\nW\t我们\t1.95\n");
        assert!(lm_none.resolve_fivegram_ctx(&['我' as u32]).is_none());
        let no_fg_direct = lm_none.score_zh_5g_detailed('友', &['朋' as u32], &['朋', '\0', '\0', '\0', '\0'], 1, true, None);
        let no_fg_cached = lm_none.score_zh_5g_cached_detailed('友', &['朋' as u32], &['朋', '\0', '\0', '\0', '\0'], 1, true, None, &mut FivegramProbCache::with_capacity(16));
        assert_eq!(no_fg_direct, no_fg_cached);

        let (tcs, tgr4, tgr5, tgr6) = crate::fivegram::build_matched_fivegram_backends();
        let backends = [
            FivegramLm::from_bytes(tcs).unwrap(),
            FivegramLm::from_bytes(tgr4).unwrap(),
            FivegramLm::from_bytes(tgr5).unwrap(),
            FivegramLm::from_bytes(tgr6).unwrap(),
        ];
        let (bos, wo, men, de, peng, you, jia, guo, oov) = (
            crate::fivegram::BOS_CP, '我' as u32, '们' as u32, '的' as u32,
            '朋' as u32, '友' as u32, '家' as u32, '国' as u32, '龙' as u32,
        );
        let cases: &[(&[u32], [char; 5], u8)] = &[
            (&[bos], ['\0'; 5], 0),
            (&[bos, wo], ['我', '\0', '\0', '\0', '\0'], 1),
            (&[bos, wo, men], ['我', '们', '\0', '\0', '\0'], 2),
            (&[bos, wo, men, de], ['我', '们', '的', '\0', '\0'], 3),
            (&[wo, men, de, peng], ['我', '们', '的', '朋', '\0'], 4),
            (&[men, de, peng, you], ['们', '的', '朋', '友', '\0'], 4),
            (&[de, jia], ['的', '家', '\0', '\0', '\0'], 2),
            (&[jia, guo], ['家', '国', '\0', '\0', '\0'], 2),
            (&[oov], ['龙', '\0', '\0', '\0', '\0'], 1),
        ];
        let targets = ['我', '们', '的', '朋', '友', '家', '国', '龙'];

        let mut baseline_scores: Vec<Vec<ZhStepBreakdown>> = Vec::new();
        for fg in backends {
            let tag = fg.format_tag();
            lm_none.set_fivegram(fg);
            let mut cache = FivegramProbCache::with_capacity(64);
            let mut per_backend = Vec::new();
            for &(hist, tail, tlen) in cases {
                let ctx = lm_none.resolve_fivegram_ctx(hist).expect("5g mounted");
                for &ch in &targets {
                    let direct = lm_none.score_zh_5g_detailed(ch, hist, &tail, tlen, true, None);
                    let with_ctx = lm_none.score_zh_5g_with_ctx_detailed(ch, &ctx, &tail, tlen, true, None);
                    let cached_ctx = lm_none.score_zh_5g_cached_with_ctx_detailed(ch, &ctx, &tail, tlen, true, None, &mut cache);
                    let cached_hit = lm_none.score_zh_5g_cached_with_ctx_detailed(ch, &ctx, &tail, tlen, true, None, &mut cache);
                    assert_eq!((with_ctx.matched_order, with_ctx.hist_depth), (direct.matched_order, direct.hist_depth), "{tag}");
                    assert!((with_ctx.total - direct.total).abs() < 1e-12, "{tag}: {} vs {}", with_ctx.total, direct.total);
                    assert!((with_ctx.ngram_ln_prob - direct.ngram_ln_prob).abs() < 1e-12, "{tag}");
                    assert_eq!(cached_ctx.total.to_bits(), with_ctx.total.to_bits(), "{tag}");
                    assert_eq!(cached_hit.total.to_bits(), with_ctx.total.to_bits(), "{tag}");
                    per_backend.push(with_ctx);
                }
            }
            baseline_scores.push(per_backend);
        }
        // Cross-backend parity: TGRLM04/05/06/TCSKNM03 agree to < 1e-6 (f32 codebook in 05/06 vs f64 in 04/TCS).
        for b in 1..baseline_scores.len() {
            for (i, (got, ref_bd)) in baseline_scores[b].iter().zip(baseline_scores[0].iter()).enumerate() {
                assert_eq!((got.matched_order, got.hist_depth), (ref_bd.matched_order, ref_bd.hist_depth), "case {i}");
                assert!((got.total - ref_bd.total).abs() < 1e-5, "backend {b} case {i}: {} vs {}", got.total, ref_bd.total);
            }
        }
    }

    #[test]
    fn test_curated_tech_compounds_injected_and_oov_rescue_tiers() {
        let mut lm = ZhLm::from_tsv("W\t高内聚\t1.90\nW\t词库\t2.12\nW\t回滚\t1.00\nW\t短词\t0.55\n");
        assert!(!lm.words_short.contains_key(&['内', '核', '态', '\0', '\0']));

        lm.ingest_rime_phrase_dict("---\nname: test\n...\n内存池\t500000\n");
        assert!((lm.words_short[&['词', '库', '\0', '\0', '\0']] - 2.12).abs() < 1e-12);
        assert!(lm.words_short[&['内', '存', '池', '\0', '\0']] >= 1.85);

        let rescue = |ch, c0| {
            lm.apply_oov_compound_rescue_with_match(-6.0, 1, 1, ch, &[c0, '\0', '\0', '\0'], 1, None).0
        };
        let (high, mid, low, none) = (rescue('库', '词'), rescue('滚', '回'), rescue('词', '短'), rescue('木', '词'));
        assert!(high > mid && mid > low && low > none && (none - (-6.0)).abs() < 1e-12);
    }

    #[test]
    fn test_unobserved_bigram_backoff_penalty() {
        let lm = ZhLm::from_tsv("U\t测\t-5.0\n");
        let dict = TigerDict::from_yaml("...\n测\tce\t100\n木\tmu\t100\n").unwrap();
        let bos = lm.score_zh_char('测', ContextToken::Bos, ContextToken::Bos, &['\0'; 4], 0, &dict);
        let unobs = lm.score_zh_char('测', ContextToken::Bos, ContextToken::Zh('木'), &['木', '\0', '\0', '\0'], 1, &dict);
        assert!(((bos - unobs) - 1.35).abs() < 1e-9);
    }

    #[test]
    fn test_kn_interpolation_and_2char_w_multiplier() {
        let lm = ZhLm::from_tsv(
            "U\t件\t-8.0\nB\t文件\t-1.5\nT\t写文件\t-0.7\nW\t文件\t1.80\nU\t个\t-5.0\nB\t写个\t-2.0\nW\t写个\t1.20\n",
        );
        let dict = TigerDict::from_yaml("...\n写\twf\t100\n文\tyy\t100\n件\tjq\t100\n个\tjg\t100\n").unwrap();

        let s_bi = lm.score_zh_char('件', ContextToken::Bos, ContextToken::Zh('文'), &['文', '\0', '\0', '\0'], 1, &dict);
        assert!((s_bi - ((0.94 * (-1.5_f64).exp() + 0.06 * (-8.0_f64).exp()).ln() + 1.80)).abs() < 1e-12);

        let s_tri = lm.score_zh_char('件', ContextToken::Zh('写'), ContextToken::Zh('文'), &['写', '文', '\0', '\0'], 2, &dict);
        let exp_tri = (0.80 * (-0.7_f64).exp() + 0.18 * (-1.5_f64).exp() + 0.02 * (-8.0_f64).exp()).ln() + 1.80;
        assert!((s_tri - exp_tri).abs() < 1e-12);

        let s_low_w = lm.score_zh_char('个', ContextToken::Bos, ContextToken::Zh('写'), &['写', '\0', '\0', '\0'], 1, &dict);
        assert!((s_low_w - ((0.94 * (-2.0_f64).exp() + 0.06 * (-5.0_f64).exp()).ln() + 1.20 * 0.75)).abs() < 1e-12);
    }

    #[test]
    fn test_7col_kn_meta_parsing_backoff_bos_eos() {
        let lm = ZhLm::from_tsv(concat!(
            "U\t写\t-6.5\t-7.2\t-0.90\t-5.1\t-3.4\nU\t文\t-6.0\t-6.8\t-1.10\t-5.8\t-3.9\n",
            "U\t件\t-7.4\t-8.2\t-0.75\t-7.9\t-2.2\nB\t文件\t-1.4\nT\t写文件\t-0.6\nT\t写木件\t-1.1\n",
        ));
        let dict = TigerDict::from_yaml("...\n写\twf\t100\n文\tyy\t100\n件\tjq\t100\n木\tmu\t100\n").unwrap();

        assert!(lm.has_kn_meta());
        assert_eq!(
            lm.char_lm_meta('件', &dict),
            CharLmMeta { ln_true_u: -7.4, ln_kn_u: -8.2, ln_bow1: -0.75, ln_bos_bi: -7.9, ln_eos: -2.2 }
        );
        assert!((lm.unigram_ln_prob('件', &dict) - (-7.4)).abs() < 1e-12);
        assert!((lm.score_zh_char('写', ContextToken::Bos, ContextToken::Bos, &['\0'; 4], 0, &dict) - (-5.1)).abs() < 1e-12);

        let bo_score = lm.score_zh_char('文', ContextToken::Bos, ContextToken::Zh('写'), &['写', '\0', '\0', '\0'], 1, &dict);
        assert!((bo_score - (-0.90 + (0.60 * -6.8 + 0.40 * -6.0))).abs() < 1e-12);

        let bi_score = lm.score_zh_char('件', ContextToken::Bos, ContextToken::Zh('文'), &['文', '\0', '\0', '\0'], 1, &dict);
        assert!((bi_score - (0.98 * (-1.4_f64).exp() + 0.02 * (-8.2_f64).exp()).ln()).abs() < 1e-12);

        let tri_score = lm.score_zh_char('件', ContextToken::Zh('写'), ContextToken::Zh('文'), &['写', '文', '\0', '\0'], 2, &dict);
        assert!((tri_score - (0.88 * (-0.6_f64).exp() + 0.11 * (-1.4_f64).exp() + 0.01 * (-8.2_f64).exp()).ln()).abs() < 1e-12);

        let m_mu = lm.char_lm_meta('木', &dict);
        assert!((m_mu.ln_bow1 - 0.0).abs() < 1e-12);
        let tri_unobs = lm.score_zh_char('件', ContextToken::Zh('写'), ContextToken::Zh('木'), &['写', '木', '\0', '\0'], 2, &dict);
        let bo_mu = m_mu.ln_bow1 + (0.60 * -8.2 + 0.40 * -7.4);
        assert!((tri_unobs - (0.88 * (-1.1_f64).exp() + 0.11 * bo_mu.exp() + 0.01 * (-8.2_f64).exp()).ln()).abs() < 1e-12);

        assert!((lm.eos_ln_prob_3g('件', &dict) - (-2.2)).abs() < 1e-12);
        assert!((lm.eos_ln_prob_3g('木', &dict) - (-4.5)).abs() < 1e-12);
        let legacy = ZhLm::from_tsv("U\t件\t-7.4\n");
        assert!(!legacy.has_kn_meta() && (legacy.eos_ln_prob_3g('件', &dict) - 0.0).abs() < 1e-12);
    }

    #[test]
    fn test_ingest_rime_phrase_dict_guards_bigrams_under_kn_meta() {
        let rime_dict = "---\nname: tigress_ci\n...\n测试词组\t500000\n";
        let key = ['测', '试', '词', '组', '\0'];

        let mut lm_kn = ZhLm::from_tsv("U\t测\t-6.0\t-7.0\t-1.0\t-6.0\t-3.0\n");
        assert!(lm_kn.has_kn_meta());
        lm_kn.ingest_rime_phrase_dict(rime_dict);
        assert!((lm_kn.words_short[&key] - 1.92).abs() < 1e-12 && !lm_kn.bigrams.contains_key(&('测', '试')));

        let mut lm_legacy = ZhLm::from_tsv("U\t测\t-6.0\nW\t超级长词测试六字\t1.5\n");
        assert!(!lm_legacy.has_kn_meta() && lm_legacy.phrase_count == 1);
        lm_legacy.ingest_rime_phrase_dict("---\nname: tigress_ci\ncolumns:\n  - code\n  - text\n  - weight\n...\nabcd\t测试词组\t500000\nefgh\t第二个六字超长词\t100\n");
        assert!((lm_legacy.words_short[&key] - 1.92).abs() < 1e-12 && lm_legacy.bigrams.contains_key(&('测', '试')) && lm_legacy.phrase_count == 3);
    }

    #[test]
    fn test_detailed_step_breakdown_and_pair_cohesion_index() {
        let mut lm = ZhLm::from_tsv(concat!(
            "U\t写\t-6.0\nU\t文\t-6.5\nU\t件\t-7.0\nU\t木\t-8.0\nB\t文件\t-1.5\nT\t写文件\t-0.7\n",
            "W\t文件\t1.80\nW\t写木\t1.20\nW\t轻词\t0.65\nW\t高内聚\t1.90\n",
            "W\t词表\t2.12\nW\t高可用\t2.18\nW\t内存\t2.12\nW\t内存池\t2.18\nW\t内核态\t2.18\n",
        ));
        let dict = TigerDict::from_yaml("...\n写\twf\t100\n文\tyy\t100\n件\tjq\t100\n木\tmu\t100\n").unwrap();

        let b1 = lm.score_zh_char_detailed('件', ContextToken::Bos, ContextToken::Bos, &['\0'; 4], 0, &dict, None);
        assert_eq!((b1.matched_order, b1.hist_depth, b1.matched_word_w), (1, 0, 0.0));
        assert!((b1.total - b1.ngram_ln_prob).abs() < 1e-12);
        assert!((b1.total - lm.score_zh_char('件', ContextToken::Bos, ContextToken::Bos, &['\0'; 4], 0, &dict)).abs() < 1e-12);

        let b2 = lm.score_zh_char_detailed('件', ContextToken::Bos, ContextToken::Zh('文'), &['文', '\0', '\0', '\0'], 1, &dict, None);
        assert_eq!((b2.matched_order, b2.hist_depth), (2, 1));
        assert!((b2.matched_word_w - 1.80).abs() < 1e-12 && (b2.total - b2.ngram_ln_prob - 1.80).abs() < 1e-12);

        let b3 = lm.score_zh_char_detailed('件', ContextToken::Zh('写'), ContextToken::Zh('文'), &['写', '文', '\0', '\0'], 2, &dict, None);
        assert_eq!((b3.matched_order, b3.hist_depth), (3, 2));
        assert!((b3.matched_word_w - 1.80).abs() < 1e-12 && (b3.total - b3.ngram_ln_prob - 1.80).abs() < 1e-12);

        let b_bo = lm.score_zh_char_detailed('木', ContextToken::Bos, ContextToken::Zh('写'), &['写', '\0', '\0', '\0'], 1, &dict, None);
        assert_eq!((b_bo.matched_order, b_bo.hist_depth), (1, 1));
        assert!((b_bo.matched_word_w - 1.20).abs() < 1e-12 && (b_bo.total - b_bo.ngram_ln_prob - 1.20).abs() < 1e-12);

        let b5 = lm.score_zh_5g_detailed('表', &['词' as u32], &['词', '\0', '\0', '\0'], 1, true, None);
        assert_eq!((b5.matched_order, b5.hist_depth), (1, 1));
        assert!((b5.ngram_ln_prob - (-8.0)).abs() < 1e-12 && b5.matched_word_w >= 2.12 - 1e-12 && (b5.total - b5.ngram_ln_prob) > 4.5);
        assert!((b5.total - lm.score_zh_5g_with_guard('表', &['词' as u32], &['词', '\0', '\0', '\0'], 1, true)).abs() < 1e-12);

        let mut fg_cache = FivegramProbCache::new();
        assert_eq!(lm.score_zh_5g_cached_detailed('表', &['词' as u32], &['词', '\0', '\0', '\0'], 1, true, None, &mut fg_cache), b5);

        assert!((lm.pair_cohesion('词', '表') - 2.12_f32).abs() < 1e-5 && lm.max_pair_cohesion('词') >= 2.12_f32 - 1e-5);
        assert!((lm.pair_cohesion('高', '内') - (0.78 * 1.90) as f32).abs() < 1e-5);
        assert!((lm.pair_cohesion('高', '可') - (0.78 * 2.18) as f32).abs() < 1e-5);
        assert!((lm.max_pair_cohesion('高') - (0.78 * 2.18) as f32).abs() < 1e-5);
        assert!((lm.pair_cohesion('内', '存') - 2.12_f32).abs() < 1e-5);
        assert!((lm.pair_cohesion('内', '核') - (0.78 * 2.18) as f32).abs() < 1e-5);
        assert_eq!((lm.pair_cohesion('轻', '词'), lm.max_pair_cohesion('轻')), (0.0, 0.0));

        lm.ingest_rime_phrase_dict("---\nname: test\n...\n测算器\t500000\n");
        let expected_eff = (0.78 * 1.92) as f32;
        assert!((lm.pair_cohesion('测', '算') - expected_eff).abs() < 1e-4);
        assert!((lm.max_pair_cohesion('测') - expected_eff).abs() < 1e-4);
    }

    #[test]
    fn test_internal_pair_cohesion_indexing_for_3_and_4_char_compounds() {
        let lm = ZhLm::from_tsv("W\t红领巾\t1.80\nW\t半角空格\t1.60\nW\t微弱词\t1.20\n");
        assert!((lm.pair_cohesion('红', '领') - (0.78 * 1.80) as f32).abs() < 1e-5);
        assert!((lm.pair_cohesion('领', '巾') - (0.70 * 1.80) as f32).abs() < 1e-5);
        assert!(lm.max_pair_cohesion('领') >= (0.70 * 1.80) as f32 - 1e-5);
        assert!((lm.pair_cohesion('半', '角') - (0.78 * 1.60) as f32).abs() < 1e-5);
        assert!((lm.pair_cohesion('角', '空') - (0.70 * 1.60) as f32).abs() < 1e-5);
        assert!((lm.pair_cohesion('空', '格') - (0.70 * 1.60) as f32).abs() < 1e-5);
        assert!(lm.max_pair_cohesion('角') >= (0.70 * 1.60) as f32 - 1e-5);
        assert!(lm.max_pair_cohesion('空') >= (0.70 * 1.60) as f32 - 1e-5);
        assert!((lm.pair_cohesion('微', '弱') - (0.78 * 1.20) as f32).abs() < 1e-5);
        assert_eq!((lm.pair_cohesion('弱', '词'), lm.max_pair_cohesion('弱')), (0.0, 0.0));
    }

    #[test]
    fn test_compound2_index_thresholds_rank_filter_and_top6_cap() {
        let mut yaml = String::from("...\n");
        let mut lm_tsv = String::new();
        let a_chars: Vec<char> = (0..10u32).map(|i| char::from_u32(0x5400 + i).unwrap()).collect();
        let b_chars: Vec<char> = (0..2u32).map(|i| char::from_u32(0x5500 + i).unwrap()).collect();
        for (i, &c) in a_chars.iter().enumerate() {
            yaml.push_str(&format!("{c}\t{}\taa\n", 1_000_000 - i * 50_000));
            lm_tsv.push_str(&format!("U\t{c}\t-5.0\n"));
        }
        for (i, &c) in b_chars.iter().enumerate() {
            yaml.push_str(&format!("{c}\t{}\tbb\n", 1_000_000 - i * 50_000));
            lm_tsv.push_str(&format!("U\t{c}\t-5.0\n"));
        }
        lm_tsv.push_str(&format!("W\t{}{}\t2.50\nW\t{}{}\t1.00\n", a_chars[0], b_chars[0], a_chars[2], b_chars[0]));
        for (i, &ac) in a_chars.iter().enumerate().take(10).skip(2) {
            let w = 1.10 + ((i - 2) as f64) * 0.10;
            lm_tsv.push_str(&format!("W\t{ac}{}\t{w:.2}\n", if i == 2 { b_chars[1] } else { b_chars[0] }));
        }

        let dict = TigerDict::from_yaml(&yaml).unwrap();
        let mut lm = ZhLm::from_tsv(&lm_tsv);
        lm.build_compound2_index(&dict);

        let entries = lm.lookup_compound2(*b"aabb");
        assert_eq!(entries.len(), 6);
        assert_eq!((entries[0].c1, entries[0].c2, entries[0].dict_rank1, entries[0].dict_rank2), (a_chars[9], b_chars[0], 10, 1));
        assert_eq!((entries[5].c1, entries[5].dict_rank1), (a_chars[4], 5));
        assert!(entries.iter().all(|e| e.c1 != a_chars[0] && e.c1 != a_chars[2]));
    }

    #[test]
    fn test_p0_4_matched_order_ge4_strict_w_cap_no_base_clamp_bypass() {
        let buf = crate::fivegram::build_test_tcsknm03(
            &[("<unk>", 10), ("<s>", 20), ("</s>", 20), ("内", 180), ("存", 180)],
            [&[(&[3], 0, &[(4, 200)])], &[], &[], &[]],
        );
        let mut lm = ZhLm::from_tsv("W\t内存\t2.18\n");
        let fg = FivegramLm::from_bytes(buf).expect("synthetic 5g");
        assert!(fg.has_bigram('内' as u32, '存' as u32));
        lm.set_fivegram(fg);

        let tail = ['内', '\0', '\0', '\0'];
        let (rescued_o4, best_w) = lm.apply_oov_compound_rescue_with_match(-6.0, 4, 4, '存', &tail, 1, None);
        assert!((best_w - 2.18).abs() < 1e-12 && (rescued_o4 - (-5.40)).abs() < 1e-12);

        let (rescued_o5, _) = lm.apply_oov_compound_rescue_with_match(-7.5, 5, 4, '存', &tail, 1, None);
        assert!((rescued_o5 - (-6.90)).abs() < 1e-12);

        let (rescued_bo, _) = lm.apply_oov_compound_rescue_with_match(-6.0, 2, 2, '存', &tail, 1, None);
        assert!(rescued_bo > rescued_o4 + 2.0);
    }

    #[test]
    fn test_r2_6char_pack_phrase_forward_w_3g_5g_and_nbest_partition() {
        let dict = TigerDict::from_yaml(
            "...\n人\t50000\taa\n工\t50000\tbb\n智\t50000\tcc\n能\t50000\tdd\n技\t50000\tee\n术\t50000\tff\n",
        )
        .unwrap();
        let lm = ZhLm::from_tsv("");
        let mut ov = PackOverlay::default();
        ov.zh_phrases_short.insert(['人', '工', '智', '能', '技', '术'], 1.85);

        let tail5 = ['人', '工', '智', '能', '技'];
        let bd3_no = lm.score_zh_char_detailed('术', ContextToken::Zh('能'), ContextToken::Zh('技'), &tail5, 5, &dict, None);
        let bd3_pk = lm.score_zh_char_detailed('术', ContextToken::Zh('能'), ContextToken::Zh('技'), &tail5, 5, &dict, Some(&ov));
        assert!((bd3_pk.matched_word_w - 1.85).abs() < 1e-12 && (bd3_pk.total - bd3_no.total - 1.85).abs() < 1e-12);

        let (rescued_no, w_no) = lm.apply_oov_compound_rescue_with_match(-6.0, 2, 4, '术', &tail5, 5, None);
        let (rescued_pk, w_pk) = lm.apply_oov_compound_rescue_with_match(-6.0, 2, 4, '术', &tail5, 5, Some(&ov));
        assert_eq!(w_no, 0.0);
        assert!((w_pk - 1.85).abs() < 1e-12 && rescued_pk > rescued_no + 4.0);
        assert!(lm.nbest_partition_adjustment(&['人', '工', '智', '能', '技', '术'], Some(&ov)).abs() < 1e-12);
    }
}
