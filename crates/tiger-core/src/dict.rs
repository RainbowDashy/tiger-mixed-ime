use std::collections::{HashMap, HashSet};
use tiger_types::{CharCodeInfo, CodeBadge, SpanKind};

const DERIVED_PREFIX_TOP_CHARS: usize = 3500;
const DERIVED_PREFIX_CRUISE_TOP_CHARS: usize = 7500;

#[derive(Debug, Clone)]
pub struct DictEntry {
    pub ch: char,
    pub kind: SpanKind,
    pub is_explicit_short: bool,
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

#[derive(Debug, Clone, Default)]
pub(crate) struct RimeColumns {
    pub text: Option<usize>,
    pub weight: Option<usize>,
    pub code: Option<usize>,
    pub stem: Option<usize>,
    pub has_cols: bool,
}

pub(crate) fn parse_rime_yaml(content: &str) -> (RimeColumns, Vec<(usize, &str)>) {
    let has_doc_end = content.lines().any(|l| l.trim_end_matches('\r').trim() == "...");
    let (mut in_body, mut in_columns, mut col_idx) = (!has_doc_end, false, 0usize);
    let (mut cols, mut body) = (RimeColumns::default(), Vec::new());

    for (line_idx, raw_line) in content.lines().enumerate() {
        let line = raw_line.trim_end_matches('\r');
        if !in_body {
            let trimmed = line.trim();
            if trimmed == "..." {
                in_body = true;
            } else if trimmed == "columns:" {
                in_columns = true;
                col_idx = 0;
            } else if in_columns {
                if let Some(rest) = trimmed.strip_prefix('-') {
                    cols.has_cols = true;
                    match rest.trim() {
                        "text" => cols.text = Some(col_idx),
                        "weight" => cols.weight = Some(col_idx),
                        "code" => cols.code = Some(col_idx),
                        "stem" => cols.stem = Some(col_idx),
                        _ => {}
                    }
                    col_idx += 1;
                } else if !trimmed.is_empty() && !trimmed.starts_with('#') {
                    in_columns = false;
                }
            }
            continue;
        }
        if !line.is_empty() && !line.starts_with('#') {
            body.push((line_idx, line));
        }
    }
    (cols, body)
}

type OneJianCandidate = (char, u64, usize, Option<String>);
pub(crate) type Char2CodeEntry = ([u8; 2], u16, SpanKind, bool);

#[derive(Debug, Clone)]
struct CharCodeItem {
    code: String,
    kind: SpanKind,
    is_explicit_short: bool,
    cruise_only_prefix: bool,
}

pub struct TigerDict {
    pub(crate) by_code: HashMap<String, Vec<DictEntry>>,
    by_char: HashMap<char, Vec<CharCodeItem>>,
    pub(crate) char_meta: HashMap<char, CharMeta>,
    pub(crate) prefix_map: HashMap<String, PrefixCompletion>,
    pub(crate) total_char_weight: f64,
    pub char_count: usize,
    pub code_entries: usize,
}

impl TigerDict {
    pub fn from_yaml(content: &str) -> Result<Self, String> {
        let (cols, body_lines) = parse_rime_yaml(content);
        let mut char_official_codes: HashMap<char, Vec<(String, u64, usize)>> = HashMap::new();
        let mut char_max_weight: HashMap<char, u64> = HashMap::new();
        let mut char_first_order: HashMap<char, usize> = HashMap::new();
        let mut one_jian_best: [Option<OneJianCandidate>; 26] = std::array::from_fn(|_| None);

        for (line_idx, line) in body_lines {
            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() < 2 {
                continue;
            }
            let (text_s, code_s, weight_s, stem_s) = if cols.has_cols {
                (
                    cols.text.and_then(|i| parts.get(i).copied()),
                    cols.code.and_then(|i| parts.get(i).copied()),
                    cols.weight.and_then(|i| parts.get(i).copied()),
                    cols.stem.and_then(|i| parts.get(i).copied()),
                )
            } else if parts.len() >= 3 && parts[1].bytes().all(|b| b.is_ascii_digit()) {
                (Some(parts[0]), Some(parts[2]), Some(parts[1]), parts.get(3).copied())
            } else {
                (Some(parts[0]), Some(parts[1]), parts.get(2).copied(), None)
            };

            let (Some(text_s), Some(code_s)) = (text_s.map(str::trim), code_s.map(str::trim)) else { continue };
            let mut chars = text_s.chars();
            let (Some(ch), None) = (chars.next(), chars.next()) else { continue };
            if !(1..=4).contains(&code_s.len()) || !code_s.bytes().all(|b| b.is_ascii_lowercase()) {
                continue;
            }

            let weight = weight_s.and_then(|w| w.trim().parse::<u64>().ok()).unwrap_or(0);
            let stem_clean = stem_s
                .map(str::trim)
                .filter(|s| s.len() == 2 && s.bytes().all(|b| b.is_ascii_lowercase()))
                .map(str::to_string);

            let entry_max = char_max_weight.entry(ch).or_insert(0);
            *entry_max = (*entry_max).max(weight);
            char_first_order.entry(ch).or_insert(line_idx);

            if code_s.len() == 1 {
                let slot = &mut one_jian_best[(code_s.as_bytes()[0] - b'a') as usize];
                if slot.as_ref().is_none_or(|(_, bw, bo, _)| weight > *bw || (weight == *bw && line_idx < *bo)) {
                    *slot = Some((ch, weight, line_idx, stem_clean));
                }
            }

            let list = char_official_codes.entry(ch).or_default();
            if let Some(ex) = list.iter_mut().find(|(c, _, _)| c == code_s) {
                ex.1 = ex.1.max(weight);
                ex.2 = ex.2.min(line_idx);
            } else {
                list.push((code_s.to_string(), weight, line_idx));
            }
        }

        let one_jian_map: HashMap<char, (String, Option<String>)> = one_jian_best
            .into_iter()
            .enumerate()
            .filter_map(|(i, slot)| slot.map(|(ch, _, _, stem)| (ch, (String::from((b'a' + i as u8) as char), stem))))
            .collect();

        let mut char_meta = HashMap::with_capacity(char_max_weight.len());
        let mut total_weight_u128: u128 = 0;
        for (&ch, &max_w) in &char_max_weight {
            total_weight_u128 += max_w as u128;
            let meta = if let Some((code1, explicit_stem)) = one_jian_map.get(&ch) {
                let stem2 = explicit_stem.clone().or_else(|| {
                    char_official_codes
                        .get(&ch)?
                        .iter()
                        .filter(|(c, _, _)| c.len() >= 2)
                        .min_by_key(|(c, _, ord)| (c.len(), *ord))
                        .map(|(c, _, _)| c[..2].to_string())
                });
                CharMeta { max_weight: max_w, is_one_jian: true, one_jian_code: Some(code1.clone()), stem2 }
            } else {
                CharMeta { max_weight: max_w, is_one_jian: false, one_jian_code: None, stem2: None }
            };
            char_meta.insert(ch, meta);
        }

        let mut ranked_chars: Vec<(char, u64, usize)> = char_max_weight
            .iter()
            .filter(|(_, &w)| w > 0)
            .map(|(&ch, &w)| (ch, w, char_first_order.get(&ch).copied().unwrap_or(usize::MAX)))
            .collect();
        ranked_chars.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)));

        let mut prefix_eligible: HashSet<char> = ranked_chars.iter().take(DERIVED_PREFIX_TOP_CHARS).map(|&(ch, _, _)| ch).collect();
        prefix_eligible.extend(one_jian_map.keys().copied());
        let cruise_prefix_eligible: HashSet<char> = ranked_chars
            .iter()
            .skip(DERIVED_PREFIX_TOP_CHARS)
            .take(DERIVED_PREFIX_CRUISE_TOP_CHARS.saturating_sub(DERIVED_PREFIX_TOP_CHARS))
            .map(|&(ch, _, _)| ch)
            .filter(|ch| !prefix_eligible.contains(ch))
            .collect();

        let mut by_code: HashMap<String, Vec<DictEntry>> = HashMap::new();
        let mut by_char: HashMap<char, Vec<CharCodeItem>> = HashMap::with_capacity(char_official_codes.len());
        let mut code_entries: usize = 0;

        for (&ch, codes) in &char_official_codes {
            let meta = &char_meta[&ch];
            let any_ge2 = || codes.iter().filter(|(c, _, _)| (2..=4).contains(&c.len())).map(|(c, _, _)| c.len()).min();
            let primary_ge2_len = if meta.is_one_jian || meta.max_weight <= 500 {
                any_ge2()
            } else {
                codes
                    .iter()
                    .filter(|(c, w, _)| (2..=4).contains(&c.len()) && *w > 500)
                    .map(|(c, _, _)| c.len())
                    .min()
                    .or_else(any_ge2)
            };

            let char_list = by_char.entry(ch).or_default();
            let mut seen: HashSet<String> = HashSet::new();
            let mut record = |code: &str, kind: SpanKind, is_exp: bool, cruise: bool, weight: u64, file_order: usize| {
                if seen.insert(code.to_string()) {
                    by_code.entry(code.to_string()).or_default().push(DictEntry {
                        ch, kind, is_explicit_short: is_exp, cruise_only_prefix: cruise, weight, file_order,
                    });
                    char_list.push(CharCodeItem {
                        code: code.to_string(), kind, is_explicit_short: is_exp, cruise_only_prefix: cruise,
                    });
                }
            };

            for (code, row_weight, order) in codes {
                let len = code.len();
                let p_len = primary_ge2_len.unwrap_or(len);
                let (kind, is_exp) = if len == 1 {
                    (SpanKind::Single1, true)
                } else if len < p_len {
                    (if len == 2 { SpanKind::Primary2 } else { SpanKind::Primary3 }, false)
                } else if len == p_len {
                    (match len { 2 => SpanKind::Primary2, 3 => SpanKind::Primary3, _ => SpanKind::Primary4 }, true)
                } else {
                    (if len == 3 { SpanKind::Redundant3 } else { SpanKind::Redundant4 }, false)
                };

                let weight = if (len >= 2 && meta.is_one_jian) || (len < p_len && prefix_eligible.contains(&ch)) {
                    meta.max_weight
                } else if !meta.is_one_jian
                    && matches!(kind, SpanKind::Redundant3 | SpanKind::Redundant4)
                    && *row_weight == meta.max_weight
                    && *row_weight > 397
                {
                    if kind == SpanKind::Redundant3 { 256 } else { 397 }
                } else {
                    *row_weight
                };
                record(code, kind, is_exp, false, weight, *order);
                code_entries += 1;
            }

            let min_order = codes.iter().map(|(_, _, ord)| *ord).min().unwrap_or(0);
            if meta.is_one_jian {
                if let Some(stem) = &meta.stem2 {
                    record(stem, SpanKind::Stem2, false, false, meta.max_weight, min_order);
                }
            }

            let is_std = prefix_eligible.contains(&ch);
            let is_cruise = !is_std && cruise_prefix_eligible.contains(&ch);
            if is_std || is_cruise {
                if let Some((longest, _, _)) = codes.iter().filter(|(c, _, _)| c.len() >= 3).max_by_key(|(c, _, _)| c.len()) {
                    let p_len = primary_ge2_len.unwrap_or(longest.len());
                    record(&longest[..2], SpanKind::Primary2, false, is_cruise, meta.max_weight, min_order);
                    if longest.len() == 4 {
                        let (p3_kind, p3_w) = if p_len >= 3 { (SpanKind::Primary3, meta.max_weight) } else { (SpanKind::Redundant3, 256) };
                        record(&longest[..3], p3_kind, false, is_cruise, p3_w, min_order);
                    }
                }
            }
        }

        // Invariant #3: primary tiers > redundant; explicit_short > Stem2 > std prefix > cruise prefix.
        for list in by_code.values_mut() {
            list.sort_by(|a, b| {
                let subtier = |e: &DictEntry| -> u8 {
                    if e.is_explicit_short && e.weight > 0 { 4 }
                    else if e.kind == SpanKind::Stem2 && e.weight > 0 { 3 }
                    else if !e.cruise_only_prefix && e.weight > 0 { 2 }
                    else { u8::from(e.weight > 0) }
                };
                is_primary_tier(b.kind)
                    .cmp(&is_primary_tier(a.kind))
                    .then_with(|| subtier(b).cmp(&subtier(a)))
                    .then_with(|| b.weight.cmp(&a.weight))
                    .then_with(|| a.file_order.cmp(&b.file_order))
            });
        }

        let mut prefix_map: HashMap<String, PrefixCompletion> = HashMap::new();
        for (code, entries) in by_code.iter().filter(|(c, _)| c.len() >= 2) {
            for entry in entries {
                let char_w = char_meta.get(&entry.ch).map_or(entry.weight, |m| m.max_weight);
                for plen in 1..=code.len().min(3) {
                    match prefix_map.get_mut(&code[..plen]) {
                        Some(ex) if (char_w, std::cmp::Reverse(entry.ch)) > (ex.weight, std::cmp::Reverse(ex.ch)) => {
                            *ex = PrefixCompletion { ch: entry.ch, weight: char_w };
                        }
                        Some(_) => {}
                        None => { prefix_map.insert(code[..plen].to_string(), PrefixCompletion { ch: entry.ch, weight: char_w }); }
                    }
                }
            }
        }

        let char_count = char_meta.len();
        Ok(Self {
            by_code, by_char, char_meta, prefix_map,
            total_char_weight: (total_weight_u128 as f64).max(1.0),
            char_count, code_entries,
        })
    }

    pub(crate) fn from_compiled_parts(
        by_code: HashMap<String, Vec<DictEntry>>,
        char_meta: HashMap<char, CharMeta>,
        prefix_map: HashMap<String, PrefixCompletion>,
        total_char_weight: f64,
        char_count: usize,
        code_entries: usize,
    ) -> Self {
        let mut by_char: HashMap<char, Vec<CharCodeItem>> = HashMap::with_capacity(char_meta.len());
        for (code, entries) in &by_code {
            for e in entries {
                by_char.entry(e.ch).or_default().push(CharCodeItem {
                    code: code.clone(), kind: e.kind, is_explicit_short: e.is_explicit_short, cruise_only_prefix: e.cruise_only_prefix,
                });
            }
        }
        Self { by_code, by_char, char_meta, prefix_map, total_char_weight, char_count, code_entries }
    }

    pub fn char_meta(&self, ch: char) -> Option<&CharMeta> { self.char_meta.get(&ch) }
    pub fn contains_char(&self, ch: char) -> bool { self.char_meta.contains_key(&ch) }
    pub fn best_prefix_completion(&self, prefix: &str) -> Option<PrefixCompletion> { self.prefix_map.get(prefix).copied() }

    pub fn fallback_unigram_ln_prob(&self, ch: char) -> f64 {
        match self.char_meta.get(&ch) {
            Some(meta) if meta.max_weight > 0 => ((meta.max_weight as f64) / self.total_char_weight).ln().clamp(-16.5, -2.5),
            _ => -17.5,
        }
    }

    pub fn active_entries<'a>(&'a self, code: &str, allow_single1: bool) -> impl Iterator<Item = (usize, &'a DictEntry)> {
        self.by_code
            .get(code)
            .map_or(&[][..], Vec::as_slice)
            .iter()
            .filter(move |e| e.kind != SpanKind::Single1 || allow_single1)
            .enumerate()
            .map(|(idx, e)| (idx + 1, e))
    }

    pub fn active_rank_of(&self, code: &str, ch: char, kind: SpanKind) -> usize {
        self.active_entries(code, kind == SpanKind::Single1)
            .find(|(_, e)| e.ch == ch && e.kind == kind)
            .map_or(1, |(rank, _)| rank)
    }

    pub(crate) fn collect_char_2codes(&self, max_rank: usize) -> HashMap<char, Vec<Char2CodeEntry>> {
        let mut out: HashMap<char, Vec<Char2CodeEntry>> = HashMap::new();
        for code in self.by_code.keys().filter(|c| c.len() == 2) {
            let b = code.as_bytes();
            for (dict_rank, entry) in self.active_entries(code, false).take(max_rank) {
                if dict_rank > u16::MAX as usize {
                    break;
                }
                out.entry(entry.ch).or_default().push(([b[0], b[1]], dict_rank as u16, entry.kind, entry.cruise_only_prefix));
            }
        }
        out
    }

    pub fn lookup_char_info(&self, ch: char, enable_stem2: bool) -> Option<CharCodeInfo> {
        let mut badges: Vec<CodeBadge> = self
            .by_char
            .get(&ch)?
            .iter()
            .filter(|item| match item.kind {
                SpanKind::Single1 => false,
                SpanKind::Stem2 => enable_stem2,
                SpanKind::Primary2 | SpanKind::Primary3 => item.is_explicit_short || enable_stem2,
                _ => !item.cruise_only_prefix || enable_stem2,
            })
            .map(|item| CodeBadge {
                code: item.code.clone(),
                tier: item.kind,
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

        Some(CharCodeInfo { ch: ch.to_string(), codes: badges, root_split: String::new(), pinyin: String::new() })
    }

    pub fn optimal_sentence_code(&self, ch: char, enable_stem2: bool) -> Option<String> {
        self.by_char
            .get(&ch)?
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
                    .then_with(|| self.active_rank_of(&a.code, ch, a.kind).cmp(&self.active_rank_of(&b.code, ch, b.kind)))
                    .then_with(|| a.code.cmp(&b.code))
            })
            .map(|item| item.code.clone())
    }
}

fn is_primary_tier(kind: SpanKind) -> bool {
    matches!(kind, SpanKind::Single1 | SpanKind::Primary2 | SpanKind::Stem2 | SpanKind::Primary3 | SpanKind::Primary4)
}

fn tier_sort_order(kind: SpanKind) -> u8 {
    match kind {
        SpanKind::Primary2 => 0, SpanKind::Stem2 => 1, SpanKind::Primary3 => 2,
        SpanKind::Primary4 => 3, SpanKind::Redundant3 => 4, SpanKind::Redundant4 => 5,
        SpanKind::Single1 => 6, _ => 7,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mode_aware_derived_prefixes_3500_vs_7500() {
        let mut yaml = String::from("...\n");
        for rank in 1..=7600usize {
            yaml.push_str(&format!("{}\t{}\tabcd\n", char::from_u32(0x4E00 + rank as u32).unwrap(), 100_000usize.saturating_sub(rank)));
        }
        let dict = TigerDict::from_yaml(&yaml).unwrap();
        let [ch_3500, ch_3501, ch_7500, ch_7501] = [3500u32, 3501, 7500, 7501].map(|r| char::from_u32(0x4E00 + r).unwrap());

        let ab = dict.by_code.get("ab").unwrap();
        assert!(!ab.iter().find(|e| e.ch == ch_3500).unwrap().cruise_only_prefix);
        assert!(ab.iter().find(|e| e.ch == ch_3501).unwrap().cruise_only_prefix);
        assert!(ab.iter().find(|e| e.ch == ch_7500).unwrap().cruise_only_prefix);
        assert!(ab.iter().all(|e| e.ch != ch_7501));

        let info_std = dict.lookup_char_info(ch_3501, false).unwrap();
        assert_eq!((info_std.codes.len(), info_std.codes[0].code.as_str()), (1, "abcd"));
        assert_eq!(dict.optimal_sentence_code(ch_3501, false).as_deref(), Some("abcd"));

        assert!(dict.lookup_char_info(ch_3501, true).unwrap().codes.iter().any(|b| b.code == "ab" && b.tier == SpanKind::Primary2));
        assert_eq!(dict.optimal_sentence_code(ch_3501, true).as_deref(), Some("ab"));
        assert_eq!(dict.optimal_sentence_code(ch_7500, true).as_deref(), Some("ab"));
        assert_eq!(dict.optimal_sentence_code(ch_7501, true).as_deref(), Some("abcd"));
    }
}
