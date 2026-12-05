use std::collections::{HashMap, HashSet};
use tiger_types::{CharCodeInfo, CodeBadge, SpanKind};

/// Top-N frequent characters eligible for automatic 2-letter and 3-letter prefix derivation
/// in standard Tiger 2/3/4-code whole-sentence mode ("虎码二三四码整句").
const DERIVED_PREFIX_TOP_CHARS: usize = 3500;

/// Extended Top-N frequent characters eligible for automatic prefix derivation
/// in 2-code cruise mode (`enable_1jian_stem2 = true`; ranks `3501..=7500` carry
/// `cruise_only_prefix = true`).
const DERIVED_PREFIX_CRUISE_TOP_CHARS: usize = 7500;

#[derive(Debug, Clone)]
pub struct DictEntry {
    pub ch: char,
    pub kind: SpanKind,
    /// True if this entry was an explicit primary short/full code in `tigress.dict.yaml`
    /// (as opposed to a derived 2/3-letter prefix of a longer code).
    pub is_explicit_short: bool,
    /// True if this entry is a derived prefix of a character ranked `3501..=7500`,
    /// intended only for 2-code cruise mode (`enable_1jian_stem2 = true`).
    pub cruise_only_prefix: bool,
    pub weight: u64,
    pub file_order: usize,
}

#[derive(Debug, Clone)]
pub struct CharMeta {
    pub max_weight: u64,
    pub is_one_jian: bool,
    pub one_jian_code: Option<String>,
    pub stem2: Option<String>,
}

#[derive(Debug, Clone, Copy)]
pub struct PrefixCompletion {
    pub ch: char,
    pub weight: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ColKind {
    Text,
    Weight,
    Code,
    Stem,
    Other,
}

#[derive(Debug, Clone)]
struct CharCodeItem {
    code: String,
    kind: SpanKind,
    is_explicit_short: bool,
    cruise_only_prefix: bool,
}

pub struct TigerDict {
    by_code: HashMap<String, Vec<DictEntry>>,
    by_char: HashMap<char, Vec<CharCodeItem>>,
    char_meta: HashMap<char, CharMeta>,
    prefix_map: HashMap<String, PrefixCompletion>,
    total_char_weight: f64,
    pub char_count: usize,
    pub code_entries: usize,
}

impl TigerDict {
    pub fn from_yaml(content: &str) -> Result<Self, String> {
        let has_doc_end = content
            .lines()
            .any(|line| line.trim_end_matches('\r').trim() == "...");

        let mut in_body = !has_doc_end;
        let mut in_columns = false;
        let mut columns: Vec<ColKind> = Vec::new();

        struct RawRow {
            ch: char,
            code: String,
            weight: u64,
            order: usize,
        }

        let mut raw_rows: Vec<RawRow> = Vec::new();
        let mut char_max_weight: HashMap<char, u64> = HashMap::new();
        let mut char_first_order: HashMap<char, usize> = HashMap::new();
        let mut one_jian_best: [Option<(char, u64, usize, Option<String>)>; 26] =
            std::array::from_fn(|_| None);

        for (line_idx, raw_line) in content.lines().enumerate() {
            let line = raw_line.trim_end_matches('\r');
            if !in_body {
                let trimmed = line.trim();
                if trimmed == "..." {
                    in_body = true;
                    continue;
                }
                if trimmed == "columns:" {
                    in_columns = true;
                    continue;
                }
                if in_columns {
                    if let Some(rest) = trimmed.strip_prefix('-') {
                        let col_name = rest.trim();
                        let kind = match col_name {
                            "text" => ColKind::Text,
                            "weight" => ColKind::Weight,
                            "code" => ColKind::Code,
                            "stem" => ColKind::Stem,
                            _ => ColKind::Other,
                        };
                        columns.push(kind);
                        continue;
                    } else if !trimmed.is_empty() && !trimmed.starts_with('#') {
                        in_columns = false;
                    }
                }
                continue;
            }

            if line.is_empty() || line.starts_with('#') {
                continue;
            }

            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() < 2 {
                continue;
            }

            let (text_s, code_s, weight_s, stem_s) = if !columns.is_empty() {
                let mut t = None;
                let mut c = None;
                let mut w = None;
                let mut s = None;
                for (i, col) in columns.iter().enumerate() {
                    if i >= parts.len() {
                        break;
                    }
                    match col {
                        ColKind::Text => t = Some(parts[i]),
                        ColKind::Code => c = Some(parts[i]),
                        ColKind::Weight => w = Some(parts[i]),
                        ColKind::Stem => s = Some(parts[i]),
                        ColKind::Other => {}
                    }
                }
                (t, c, w, s)
            } else if parts.len() >= 3 && parts[1].bytes().all(|b| b.is_ascii_digit()) {
                (
                    Some(parts[0]),
                    Some(parts[2]),
                    Some(parts[1]),
                    parts.get(3).copied(),
                )
            } else {
                (Some(parts[0]), Some(parts[1]), parts.get(2).copied(), None)
            };

            let (Some(text_s), Some(code_s)) = (text_s, code_s) else {
                continue;
            };
            let text_s = text_s.trim();
            let code_s = code_s.trim();

            // Keep ONLY single characters with valid 1..=4 a-z Tiger codes.
            let mut chars = text_s.chars();
            let Some(ch) = chars.next() else {
                continue;
            };
            if chars.next().is_some() {
                continue;
            }
            if !(1..=4).contains(&code_s.len())
                || !code_s.bytes().all(|b| b.is_ascii_lowercase())
            {
                continue;
            }

            let weight: u64 = weight_s
                .and_then(|w| w.trim().parse::<u64>().ok())
                .unwrap_or(0);
            let stem_clean = stem_s
                .map(str::trim)
                .filter(|s| s.len() == 2 && s.bytes().all(|b| b.is_ascii_lowercase()))
                .map(str::to_string);

            let entry_max = char_max_weight.entry(ch).or_insert(0);
            if weight > *entry_max {
                *entry_max = weight;
            }
            char_first_order.entry(ch).or_insert(line_idx);

            if code_s.len() == 1 {
                let idx = (code_s.as_bytes()[0] - b'a') as usize;
                let replace = match &one_jian_best[idx] {
                    None => true,
                    Some((_, best_w, best_ord, _)) => {
                        weight > *best_w || (weight == *best_w && line_idx < *best_ord)
                    }
                };
                if replace {
                    one_jian_best[idx] = Some((ch, weight, line_idx, stem_clean));
                }
            }

            raw_rows.push(RawRow {
                ch,
                code: code_s.to_string(),
                weight,
                order: line_idx,
            });
        }

        let mut char_official_codes: HashMap<char, Vec<(String, u64, usize)>> = HashMap::new();
        for row in &raw_rows {
            let list = char_official_codes.entry(row.ch).or_default();
            if let Some(existing) = list.iter_mut().find(|(c, _, _)| c == &row.code) {
                if row.weight > existing.1 {
                    existing.1 = row.weight;
                }
                if row.order < existing.2 {
                    existing.2 = row.order;
                }
            } else {
                list.push((row.code.clone(), row.weight, row.order));
            }
        }

        let mut one_jian_map: HashMap<char, (String, Option<String>)> = HashMap::new();
        for (idx, slot) in one_jian_best.iter().enumerate() {
            if let Some((ch, _, _, stem_opt)) = slot {
                let code1 = String::from((b'a' + idx as u8) as char);
                one_jian_map.insert(*ch, (code1, stem_opt.clone()));
            }
        }

        let mut char_meta: HashMap<char, CharMeta> = HashMap::with_capacity(char_max_weight.len());
        let mut total_weight_u128: u128 = 0;

        for (&ch, &max_w) in &char_max_weight {
            total_weight_u128 += max_w as u128;
            if let Some((code1, explicit_stem)) = one_jian_map.get(&ch) {
                let inferred_stem = explicit_stem.clone().or_else(|| {
                    char_official_codes
                        .get(&ch)
                        .and_then(|codes| {
                            codes
                                .iter()
                                .filter(|(c, _, _)| c.len() >= 2)
                                .min_by_key(|(c, _, ord)| (c.len(), *ord))
                        })
                        .map(|(c, _, _)| c[..2].to_string())
                });
                char_meta.insert(
                    ch,
                    CharMeta {
                        max_weight: max_w,
                        is_one_jian: true,
                        one_jian_code: Some(code1.clone()),
                        stem2: inferred_stem,
                    },
                );
            } else {
                char_meta.insert(
                    ch,
                    CharMeta {
                        max_weight: max_w,
                        is_one_jian: false,
                        one_jian_code: None,
                        stem2: None,
                    },
                );
            }
        }

        // Determine Top 3,500 standard chars and ranks 3,501..=7,500 cruise-only chars
        // eligible for automatic 2/3-prefix derivation.
        let mut ranked_chars: Vec<(char, u64, usize)> = char_max_weight
            .iter()
            .filter(|(_, &w)| w > 0)
            .map(|(&ch, &w)| (ch, w, char_first_order.get(&ch).copied().unwrap_or(usize::MAX)))
            .collect();
        ranked_chars.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)));

        let mut prefix_eligible: HashSet<char> = ranked_chars
            .iter()
            .take(DERIVED_PREFIX_TOP_CHARS)
            .map(|&(ch, _, _)| ch)
            .collect();
        for &ch in one_jian_map.keys() {
            prefix_eligible.insert(ch);
        }
        let cruise_prefix_eligible: HashSet<char> = ranked_chars
            .iter()
            .skip(DERIVED_PREFIX_TOP_CHARS)
            .take(DERIVED_PREFIX_CRUISE_TOP_CHARS.saturating_sub(DERIVED_PREFIX_TOP_CHARS))
            .map(|&(ch, _, _)| ch)
            .filter(|ch| !prefix_eligible.contains(ch))
            .collect();

        let mut by_code: HashMap<String, Vec<DictEntry>> = HashMap::new();
        let mut by_char: HashMap<char, Vec<CharCodeItem>> =
            HashMap::with_capacity(char_official_codes.len());
        let mut code_entries: usize = 0;

        for (&ch, codes) in &char_official_codes {
            let meta = &char_meta[&ch];

            // For non-1-jian chars with `max_weight > 500` (e.g. `虎 38896 zhh` + placeholder `虎 256 zh`),
            // the true primary code length is the shortest >=2 code carrying full/primary weight!
            let primary_ge2_len = if meta.is_one_jian || meta.max_weight <= 500 {
                codes
                    .iter()
                    .filter(|(c, _, _)| (2..=4).contains(&c.len()))
                    .map(|(c, _, _)| c.len())
                    .min()
            } else {
                codes
                    .iter()
                    .filter(|(c, w, _)| (2..=4).contains(&c.len()) && *w > 500)
                    .map(|(c, _, _)| c.len())
                    .min()
                    .or_else(|| {
                        codes
                            .iter()
                            .filter(|(c, _, _)| (2..=4).contains(&c.len()))
                            .map(|(c, _, _)| c.len())
                            .min()
                    })
            };

            let char_list = by_char.entry(ch).or_default();
            let mut seen_codes_for_char: HashSet<String> = HashSet::new();

            for (code, row_weight, order) in codes {
                let len = code.len();
                let p_len = primary_ge2_len.unwrap_or(len);

                let (kind, is_explicit_short) = if len == 1 {
                    (SpanKind::Single1, true)
                } else if len < p_len {
                    // e.g. `虎 256 zh` where `zhh` (`p_len = 3`) is primary: treat `zh` as derived 2-prefix!
                    let k = match len {
                        2 => SpanKind::Primary2,
                        _ => SpanKind::Primary3,
                    };
                    (k, false)
                } else if len == p_len {
                    let k = match len {
                        2 => SpanKind::Primary2,
                        3 => SpanKind::Primary3,
                        _ => SpanKind::Primary4,
                    };
                    (k, true)
                } else {
                    let k = match len {
                        3 => SpanKind::Redundant3,
                        _ => SpanKind::Redundant4,
                    };
                    (k, false)
                };

                let effective_weight = if len >= 2 && meta.is_one_jian {
                    meta.max_weight
                } else if len < p_len && prefix_eligible.contains(&ch) {
                    // Restore true character weight on secondary short-prefix rows like `虎 256 zh`!
                    meta.max_weight
                } else if !meta.is_one_jian
                    && matches!(kind, SpanKind::Redundant3 | SpanKind::Redundant4)
                    && *row_weight == meta.max_weight
                    && *row_weight > 397
                {
                    if kind == SpanKind::Redundant3 {
                        256
                    } else {
                        397
                    }
                } else {
                    *row_weight
                };

                seen_codes_for_char.insert(code.clone());
                by_code.entry(code.clone()).or_default().push(DictEntry {
                    ch,
                    kind,
                    is_explicit_short,
                    cruise_only_prefix: false,
                    weight: effective_weight,
                    file_order: *order,
                });
                char_list.push(CharCodeItem {
                    code: code.clone(),
                    kind,
                    is_explicit_short,
                    cruise_only_prefix: false,
                });
                code_entries += 1;
            }

            let min_order = codes.iter().map(|(_, _, ord)| *ord).min().unwrap_or(0);

            // 1. Always synthesize `Stem2` for the 17 multi-root 1-jian chars (`我=tu`, `的=un`, `是=ot`, etc.)!
            if meta.is_one_jian {
                if let Some(stem) = &meta.stem2 {
                    if !seen_codes_for_char.contains(stem) {
                        seen_codes_for_char.insert(stem.clone());
                        by_code.entry(stem.clone()).or_default().push(DictEntry {
                            ch,
                            kind: SpanKind::Stem2,
                            is_explicit_short: false,
                            cruise_only_prefix: false,
                            weight: meta.max_weight,
                            file_order: min_order,
                        });
                        char_list.push(CharCodeItem {
                            code: stem.clone(),
                            kind: SpanKind::Stem2,
                            is_explicit_short: false,
                            cruise_only_prefix: false,
                        });
                    }
                }
            }

            // 2. Mode-aware Tiger 2/3/4-code prefix derivation (`full[0..2]` and `full[0..3]`):
            //    ranks 1..=3500 (`cruise_only_prefix = false`) + ranks 3501..=7500 (`cruise_only_prefix = true`).
            let is_std_prefix = prefix_eligible.contains(&ch);
            let is_cruise_prefix = !is_std_prefix && cruise_prefix_eligible.contains(&ch);
            if is_std_prefix || is_cruise_prefix {
                let cruise_only_prefix = is_cruise_prefix;
                if let Some((longest_code, _, _)) = codes
                    .iter()
                    .filter(|(c, _, _)| c.len() >= 3)
                    .max_by_key(|(c, _, _)| c.len())
                {
                    let p_len = primary_ge2_len.unwrap_or(longest_code.len());

                    // Derive 2-letter prefix `full[0..2]` (e.g. `整` `xhf` -> `xh`, `输` `yjv` -> `yj`, `效` `abh` -> `ab`)
                    let p2 = &longest_code[..2];
                    if !seen_codes_for_char.contains(p2) {
                        seen_codes_for_char.insert(p2.to_string());
                        by_code.entry(p2.to_string()).or_default().push(DictEntry {
                            ch,
                            kind: SpanKind::Primary2,
                            is_explicit_short: false,
                            cruise_only_prefix,
                            weight: meta.max_weight,
                            file_order: min_order,
                        });
                        char_list.push(CharCodeItem {
                            code: p2.to_string(),
                            kind: SpanKind::Primary2,
                            is_explicit_short: false,
                            cruise_only_prefix,
                        });
                    }

                    // Derive 3-letter prefix `full[0..3]` when `longest_code` has length 4 (e.g. `我` `tupg` -> `tup`, `在` `nggt` -> `ngg`)
                    if longest_code.len() == 4 {
                        let p3 = &longest_code[..3];
                        if !seen_codes_for_char.contains(p3) {
                            seen_codes_for_char.insert(p3.to_string());
                            let p3_kind = if p_len >= 3 {
                                SpanKind::Primary3
                            } else {
                                SpanKind::Redundant3
                            };
                            let p3_weight = if p3_kind == SpanKind::Primary3 {
                                meta.max_weight
                            } else {
                                256
                            };
                            by_code.entry(p3.to_string()).or_default().push(DictEntry {
                                ch,
                                kind: p3_kind,
                                is_explicit_short: false,
                                cruise_only_prefix,
                                weight: p3_weight,
                                file_order: min_order,
                            });
                            char_list.push(CharCodeItem {
                                code: p3.to_string(),
                                kind: p3_kind,
                                is_explicit_short: false,
                                cruise_only_prefix,
                            });
                        }
                    }
                }
            }
        }

        // Sort each code bucket:
        // 1. Non-redundant tiers ahead of redundant tiers.
        // 2. Official explicit codes (and 1-jian Stem2) ahead of standard derived 2/3-prefixes,
        //    which in turn rank ahead of cruise-only (`3501..=7500`) derived prefixes so explicit
        //    Rime dictionary ranks (`uks;` -> #2 `汞`, `rui;` -> #2 `帷`) and standard prefix ranks
        //    are 100% preserved!
        // 3. True character weight DESC, then file_order ASC.
        for list in by_code.values_mut() {
            list.sort_by(|a, b| {
                let subtier = |e: &DictEntry| -> u8 {
                    if e.is_explicit_short && e.weight > 0 {
                        4
                    } else if e.kind == SpanKind::Stem2 {
                        3
                    } else if !e.cruise_only_prefix && e.weight > 0 {
                        2
                    } else if e.weight > 0 {
                        1
                    } else {
                        0
                    }
                };
                is_primary_tier(b.kind)
                    .cmp(&is_primary_tier(a.kind))
                    .then_with(|| subtier(b).cmp(&subtier(a)))
                    .then_with(|| b.weight.cmp(&a.weight))
                    .then_with(|| a.file_order.cmp(&b.file_order))
            });
        }

        // Build O(1) prefix completion table (len 1..=3) for IncompleteTail.
        let mut prefix_map: HashMap<String, PrefixCompletion> = HashMap::new();
        for (code, entries) in &by_code {
            if code.len() < 2 {
                continue;
            }
            for entry in entries {
                let char_w = char_meta
                    .get(&entry.ch)
                    .map(|m| m.max_weight)
                    .unwrap_or(entry.weight);
                let max_p = code.len().min(3);
                for plen in 1..=max_p {
                    update_prefix_best(&mut prefix_map, &code[..plen], entry.ch, char_w);
                }
            }
        }

        let total_char_weight = (total_weight_u128 as f64).max(1.0);
        let char_count = char_meta.len();

        Ok(Self {
            by_code,
            by_char,
            char_meta,
            prefix_map,
            total_char_weight,
            char_count,
            code_entries,
        })
    }

    #[allow(dead_code)]
    pub(crate) fn by_code(&self) -> &HashMap<String, Vec<DictEntry>> {
        &self.by_code
    }

    #[allow(dead_code)]
    pub(crate) fn char_meta_map(&self) -> &HashMap<char, CharMeta> {
        &self.char_meta
    }

    #[allow(dead_code)]
    pub(crate) fn prefix_map(&self) -> &HashMap<String, PrefixCompletion> {
        &self.prefix_map
    }

    #[allow(dead_code)]
    pub(crate) fn total_char_weight(&self) -> f64 {
        self.total_char_weight
    }

    #[allow(dead_code)]
    pub(crate) fn from_compiled_parts(
        by_code: HashMap<String, Vec<DictEntry>>,
        char_meta: HashMap<char, CharMeta>,
        prefix_map: HashMap<String, PrefixCompletion>,
        total_char_weight: f64,
        char_count: usize,
        code_entries: usize,
    ) -> Self {
        let mut by_char: HashMap<char, Vec<CharCodeItem>> =
            HashMap::with_capacity(char_meta.len());
        for (code, entries) in &by_code {
            for entry in entries {
                by_char.entry(entry.ch).or_default().push(CharCodeItem {
                    code: code.clone(),
                    kind: entry.kind,
                    is_explicit_short: entry.is_explicit_short,
                    cruise_only_prefix: entry.cruise_only_prefix,
                });
            }
        }
        Self {
            by_code,
            by_char,
            char_meta,
            prefix_map,
            total_char_weight,
            char_count,
            code_entries,
        }
    }

    pub fn char_meta(&self, ch: char) -> Option<&CharMeta> {
        self.char_meta.get(&ch)
    }

    pub fn contains_char(&self, ch: char) -> bool {
        self.char_meta.contains_key(&ch)
    }

    pub fn fallback_unigram_ln_prob(&self, ch: char) -> f64 {
        match self.char_meta.get(&ch) {
            Some(meta) if meta.max_weight > 0 => {
                ((meta.max_weight as f64) / self.total_char_weight)
                    .ln()
                    .clamp(-16.5, -2.5)
            }
            _ => -17.5,
        }
    }

    /// Iterate active entries for `code` in whole-sentence mode!
    /// Note: 1-jian `Stem2` (`我=tu`, `的=un`, `是=ot`) and derived 2/3-prefixes are ALWAYS active
    /// in Tiger 2/3/4-code whole-sentence decoding!
    pub fn active_entries<'a>(
        &'a self,
        code: &str,
        allow_single1: bool,
    ) -> impl Iterator<Item = (usize, &'a DictEntry)> {
        let slice = self.by_code.get(code).map(Vec::as_slice).unwrap_or(&[]);
        slice
            .iter()
            .filter(move |e| match e.kind {
                SpanKind::Single1 => allow_single1,
                _ => true,
            })
            .enumerate()
            .map(|(idx, e)| (idx + 1, e))
    }

    pub fn active_rank_of(&self, code: &str, ch: char, kind: SpanKind) -> usize {
        let allow_single1 = kind == SpanKind::Single1;
        for (rank, entry) in self.active_entries(code, allow_single1) {
            if entry.ch == ch && entry.kind == kind {
                return rank;
            }
        }
        1
    }

    /// Collect active 2-letter cruise codes `(code_bytes, dict_rank, kind)` per character
    /// up to `max_rank` for 2code 4-key compound lattice bridge indexing.
    pub(crate) fn collect_char_2codes(
        &self,
        max_rank: usize,
    ) -> HashMap<char, Vec<([u8; 2], u16, SpanKind, bool)>> {
        let mut out: HashMap<char, Vec<([u8; 2], u16, SpanKind, bool)>> = HashMap::new();
        for code in self.by_code.keys() {
            if code.len() != 2 {
                continue;
            }
            let b = code.as_bytes();
            let code2 = [b[0], b[1]];
            for (dict_rank, entry) in self.active_entries(code, false).take(max_rank) {
                if dict_rank > u16::MAX as usize {
                    break;
                }
                out.entry(entry.ch).or_default().push((
                    code2,
                    dict_rank as u16,
                    entry.kind,
                    entry.cruise_only_prefix,
                ));
            }
        }
        out
    }

    pub fn best_prefix_completion(&self, prefix: &str) -> Option<PrefixCompletion> {
        self.prefix_map.get(prefix).copied()
    }

    /// Reverse lookup for UI inspector (`lookup_chars`).
    /// Shows explicit codes + optional `Stem2` and derived prefixes (including `cruise_only_prefix`
    /// for ranks `3501..=7500`) when `enable_stem2` is true.
    pub fn lookup_char_info(&self, ch: char, enable_stem2: bool) -> Option<CharCodeInfo> {
        let items = self.by_char.get(&ch)?;
        let mut badges: Vec<CodeBadge> = items
            .iter()
            .filter(|item| match item.kind {
                SpanKind::Single1 => false,
                SpanKind::Stem2 => enable_stem2,
                SpanKind::Primary2 | SpanKind::Primary3 => {
                    // Show official explicit codes always; show derived prefixes (including
                    // `cruise_only_prefix` ranks 3501..=7500) when `enable_stem2` is true.
                    item.is_explicit_short || enable_stem2
                }
                _ => !item.cruise_only_prefix || enable_stem2,
            })
            .map(|item| CodeBadge {
                code: item.code.clone(),
                tier: item.tier_for_badge(),
                rank: self.active_rank_of(&item.code, ch, item.kind),
            })
            .collect();

        badges.sort_by(|a, b| {
            tier_sort_order(a.tier)
                .cmp(&tier_sort_order(b.tier))
                .then_with(|| a.code.len().cmp(&b.code.len()))
                .then_with(|| a.rank.cmp(&b.rank))
                .then_with(|| a.code.cmp(&b.code))
        });

        Some(CharCodeInfo {
            ch: ch.to_string(),
            codes: badges,
            root_split: String::new(),
            pinyin: String::new(),
        })
    }

    /// Optimal whole-sentence Tiger code for `encode_sentence_hint` (prefers unambiguous official primary codes,
    /// plus `Stem2` and derived 2-prefixes — including `cruise_only_prefix` ranks `3501..=7500` — when `enable_stem2 == true`).
    pub fn optimal_sentence_code(&self, ch: char, enable_stem2: bool) -> Option<String> {
        let items = self.by_char.get(&ch)?;
        items
            .iter()
            .filter(|item| match item.kind {
                SpanKind::Primary2 => item.is_explicit_short || enable_stem2,
                SpanKind::Primary3 | SpanKind::Primary4 => item.is_explicit_short,
                SpanKind::Stem2 => enable_stem2,
                _ => false,
            })
            .min_by(|a, b| {
                a.code
                    .len()
                    .cmp(&b.code.len())
                    .then_with(|| tier_sort_order(a.kind).cmp(&tier_sort_order(b.kind)))
                    .then_with(|| {
                        let ra = self.active_rank_of(&a.code, ch, a.kind);
                        let rb = self.active_rank_of(&b.code, ch, b.kind);
                        ra.cmp(&rb)
                    })
                    .then_with(|| a.code.cmp(&b.code))
            })
            .map(|item| item.code.clone())
    }
}

impl CharCodeItem {
    fn tier_for_badge(&self) -> SpanKind {
        self.kind
    }
}

fn is_primary_tier(kind: SpanKind) -> bool {
    matches!(
        kind,
        SpanKind::Single1
            | SpanKind::Primary2
            | SpanKind::Stem2
            | SpanKind::Primary3
            | SpanKind::Primary4
    )
}

fn tier_sort_order(kind: SpanKind) -> u8 {
    match kind {
        SpanKind::Primary2 => 0,
        SpanKind::Stem2 => 1,
        SpanKind::Primary3 => 2,
        SpanKind::Primary4 => 3,
        SpanKind::Redundant3 => 4,
        SpanKind::Redundant4 => 5,
        SpanKind::Single1 => 6,
        _ => 7,
    }
}

fn update_prefix_best(
    map: &mut HashMap<String, PrefixCompletion>,
    prefix: &str,
    ch: char,
    weight: u64,
) {
    if let Some(existing) = map.get_mut(prefix) {
        if weight > existing.weight {
            existing.ch = ch;
            existing.weight = weight;
        }
    } else {
        map.insert(prefix.to_string(), PrefixCompletion { ch, weight });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mode_aware_derived_prefixes_3500_vs_7500() {
        let mut yaml = String::from("...\n");
        for rank in 1..=7600usize {
            let ch = char::from_u32(0x4E00 + rank as u32).unwrap();
            let weight = 100_000usize.saturating_sub(rank);
            yaml.push_str(&format!("{ch}\t{weight}\tabcd\n"));
        }
        let dict = TigerDict::from_yaml(&yaml).expect("parse synthetic dict");

        let ch_3500 = char::from_u32(0x4E00 + 3500).unwrap();
        let ch_3501 = char::from_u32(0x4E00 + 3501).unwrap();
        let ch_7500 = char::from_u32(0x4E00 + 7500).unwrap();
        let ch_7501 = char::from_u32(0x4E00 + 7501).unwrap();

        let ab_entries = dict.by_code().get("ab").expect("ab bucket");
        let e_3500 = ab_entries.iter().find(|e| e.ch == ch_3500).expect("3500 in ab");
        assert!(!e_3500.cruise_only_prefix);

        let e_3501 = ab_entries.iter().find(|e| e.ch == ch_3501).expect("3501 in ab");
        assert!(e_3501.cruise_only_prefix);

        let e_7500 = ab_entries.iter().find(|e| e.ch == ch_7500).expect("7500 in ab");
        assert!(e_7500.cruise_only_prefix);

        assert!(ab_entries.iter().all(|e| e.ch != ch_7501));

        // lookup_char_info & optimal_sentence_code honor enable_stem2
        let info_std = dict.lookup_char_info(ch_3501, false).unwrap();
        assert_eq!(info_std.codes.len(), 1);
        assert_eq!(info_std.codes[0].code, "abcd");
        assert_eq!(dict.optimal_sentence_code(ch_3501, false).as_deref(), Some("abcd"));

        let info_cruise = dict.lookup_char_info(ch_3501, true).unwrap();
        assert!(info_cruise.codes.iter().any(|b| b.code == "ab" && b.tier == SpanKind::Primary2));
        assert_eq!(dict.optimal_sentence_code(ch_3501, true).as_deref(), Some("ab"));
        assert_eq!(dict.optimal_sentence_code(ch_7500, true).as_deref(), Some("ab"));
        assert_eq!(dict.optimal_sentence_code(ch_7501, true).as_deref(), Some("abcd"));
    }
}
