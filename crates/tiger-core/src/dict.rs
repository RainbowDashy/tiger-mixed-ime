use std::borrow::Cow;
use std::sync::OnceLock;
use crate::compiled::{
    Cp24, Fixed, Table, pack_code24, pack_entry_flags, read_le_u16, read_le_u24, read_le_u32,
    unpack_code24, unpack_entry_flags, write_le_u24,
};
use std::collections::{HashMap, HashSet};
use tiger_types::{CharCodeInfo, CodeBadge, InputScheme, SpanKind};

const DERIVED_PREFIX_TOP_CHARS: usize = 3500;
const DERIVED_PREFIX_CRUISE_TOP_CHARS: usize = 7500;

#[derive(Debug, Clone, Copy)]
pub struct DictEntry {
    pub ch: char,
    pub kind: SpanKind,
    pub is_explicit_short: bool,
    pub cruise_only_prefix: bool,
    pub weight: u64,
    pub file_order: usize,
}

#[derive(Debug, Clone, Copy)]
pub enum DictEntryRef<'a> {
    Borrowed(&'a DictEntry),
    Value(DictEntry),
}

impl std::ops::Deref for DictEntryRef<'_> {
    type Target = DictEntry;
    #[inline]
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Borrowed(e) => e,
            Self::Value(e) => e,
        }
    }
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
pub(crate) type Char2CodeEntry = ([u8; 2], u16, SpanKind, bool, f32);

#[derive(Debug, Clone)]
struct CharCodeItem {
    code: String,
    kind: SpanKind,
    is_explicit_short: bool,
    cruise_only_prefix: bool,
    weight: u64,
}

const CHAR_META_BLOCK: usize = 16;
type CharMetaBlock = OnceLock<Vec<Option<CharMeta>>>;

struct MetaBmpIndex {
    bmp: Box<[u16; 65_536]>,
    non_bmp_start: usize,
}

struct MappedDict {
    meta: Table,
    codes: Table,
    entries: Table,
    chars: Table,
    prefixes: Table,
    meta_bmp: OnceLock<MetaBmpIndex>,
    code_prefix2: OnceLock<Box<[u32; 677]>>,
    prefix_prefix2: OnceLock<Box<[u32; 677]>>,
    meta_values: OnceLock<Box<[CharMetaBlock]>>,
}

impl MappedDict {
    fn build_meta_bmp(meta: &Table) -> MetaBmpIndex {
        let mut bmp: Box<[u16; 65_536]> = vec![u16::MAX; 65_536].into_boxed_slice().try_into().unwrap();
        let mut non_bmp_start = meta.count;
        if let Some(data) = meta.data() {
            for (i, row) in data.as_chunks::<12>().0.iter().enumerate() {
                let cp = read_le_u24(row);
                if cp < 65_536 {
                    // Valid BMP scalar values have at most 63,488 entries (< u16::MAX).
                    if i < usize::from(u16::MAX) {
                        bmp[cp as usize] = i as u16;
                    }
                } else {
                    non_bmp_start = i;
                    break;
                }
            }
        }
        MetaBmpIndex { bmp, non_bmp_start }
    }

    #[inline]
    fn find_meta_idx(&self, ch: char) -> Option<usize> {
        if self.meta.count == 0 {
            return None;
        }
        let cp = ch as u32;
        let idx = self.meta_bmp.get_or_init(|| Self::build_meta_bmp(&self.meta));
        if cp < 65_536 {
            let v = idx.bmp[cp as usize];
            return (v != u16::MAX).then_some(usize::from(v));
        }
        self.meta.find_u24_in_range::<12>(cp, idx.non_bmp_start, self.meta.count)
    }

    fn build_code24_prefix2<const STRIDE: usize>(table: &Table) -> Box<[u32; 677]> {
        let mut starts = Box::new([0u32; 677]);
        let Some(rows) = table.data().map(|d| d.as_chunks::<STRIDE>().0) else {
            return starts;
        };
        let count = rows.len();
        let mut lo = 0usize;
        for b0 in 0u8..26 {
            for b1 in 0u8..26 {
                let target = (u32::from(b0 + 1) * 27 + u32::from(b1 + 1)) * 27 * 27;
                let mut step = 1usize;
                let mut hi = lo;
                while hi < count && read_le_u24(&rows[hi]) < target {
                    lo = hi + 1;
                    hi = lo.saturating_add(step).min(count);
                    step <<= 1;
                }
                lo += rows[lo..hi].partition_point(|r| read_le_u24(r) < target);
                starts[b0 as usize * 26 + b1 as usize] = lo as u32;
            }
        }
        starts[676] = count as u32;
        starts
    }

    #[inline]
    fn find_code24<const STRIDE: usize>(
        table: &Table,
        index: &OnceLock<Box<[u32; 677]>>,
        code: &str,
    ) -> Option<usize> {
        let bytes = code.as_bytes();
        let len = bytes.len();
        if len == 0 || len > 4 || !bytes.iter().all(|b| b.is_ascii_lowercase()) {
            return None;
        }
        let key = pack_code24(code);
        let starts = index.get_or_init(|| Self::build_code24_prefix2::<STRIDE>(table));
        let rows = table.data()?.as_chunks::<STRIDE>().0;
        if len == 1 {
            let b0 = (bytes[0] - b'a') as usize;
            let hi = starts[b0 * 26] as usize;
            if hi > 0 && read_le_u24(&rows[hi - 1]) == key {
                return Some(hi - 1);
            }
            let lo = if b0 == 0 { 0 } else { starts[b0 * 26 - 1] as usize };
            let slice = rows.get(lo..hi)?;
            let pos = slice.partition_point(|r| read_le_u24(r) < key);
            return (pos < slice.len() && read_le_u24(&slice[pos]) == key).then_some(lo + pos);
        }
        let idx = (bytes[0] - b'a') as usize * 26 + (bytes[1] - b'a') as usize;
        let lo = starts[idx] as usize;
        if len == 2 {
            return rows.get(lo).filter(|r| read_le_u24(*r) == key).map(|_| lo);
        }
        let hi = starts[idx + 1] as usize;
        let search_lo = if lo < hi && read_le_u24(&rows[lo]) < key { lo + 1 } else { lo };
        let slice = rows.get(search_lo..hi)?;
        let pos = slice.partition_point(|r| read_le_u24(r) < key);
        (pos < slice.len() && read_le_u24(&slice[pos]) == key).then_some(search_lo + pos)
    }

    #[inline]
    fn find_code(&self, code: &str) -> Option<usize> {
        Self::find_code24::<6>(&self.codes, &self.code_prefix2, code)
    }

    #[inline]
    fn find_prefix(&self, prefix: &str) -> Option<usize> {
        Self::find_code24::<10>(&self.prefixes, &self.prefix_prefix2, prefix)
    }
}

enum EntrySource<'a> {
    Slice(std::slice::Iter<'a, DictEntry>),
    Mapped(std::slice::Iter<'a, [u8; DictEntry::SIZE]>),
    Empty,
}

impl<'a> Iterator for EntrySource<'a> {
    type Item = DictEntryRef<'a>;
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Slice(it) => it.next().map(DictEntryRef::Borrowed),
            Self::Mapped(chunks) => loop {
                let row = chunks.next()?;
                if let Some(entry) = DictEntry::read(row) {
                    return Some(DictEntryRef::Value(entry));
                }
            },
            Self::Empty => None,
        }
    }
}

pub struct TigerDict {
    scheme: InputScheme,
    mapped: Option<MappedDict>,
    pub(crate) by_code: HashMap<String, Vec<DictEntry>>,
    by_char: HashMap<char, Vec<CharCodeItem>>,
    pub(crate) char_meta: HashMap<char, CharMeta>,
    pub(crate) prefix_map: HashMap<String, PrefixCompletion>,
    mohu_valid_y2_mask: [u32; 26],
    pub(crate) total_char_weight: f64,
    pub char_count: usize,
    pub code_entries: usize,
}

impl TigerDict {
    /// Raw 26-bit mask of valid second keys (`'a'..='z'`) following `first_key` in `MohuZrm`,
    /// where at least one non-`cruise_only_prefix` 2-code CJK entry exists.
    /// Returns `0` for `Tiger` or non-lowercase ASCII bytes.
    #[inline]
    pub fn mohu_valid_y2_mask(&self, first_key: u8) -> u32 {
        if self.scheme != InputScheme::MohuZrm || !first_key.is_ascii_lowercase() {
            return 0;
        }
        self.mohu_valid_y2_mask[(first_key - b'a') as usize]
    }

    #[inline]
    pub fn scheme(&self) -> InputScheme {
        self.scheme
    }

    pub fn from_yaml(content: &str) -> Result<Self, String> {
        Self::from_yaml_for_scheme(content, InputScheme::Tiger)
    }

    pub fn from_yaml_for_scheme(content: &str, scheme: InputScheme) -> Result<Self, String> {
        if scheme == InputScheme::MohuZrm {
            return Self::from_mohu_zrm_yaml(content);
        }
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
                        code: code.to_string(), kind, is_explicit_short: is_exp, cruise_only_prefix: cruise, weight,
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
            scheme: InputScheme::Tiger,
            mapped: None, by_code, by_char, char_meta, prefix_map,
            mohu_valid_y2_mask: [0u32; 26],
            total_char_weight: (total_weight_u128 as f64).max(1.0),
            char_count, code_entries,
        })
    }

    /// Build a Mohu ZRM (`YYXX` = Ziranma double pinyin `YY` + first two Huma radical keys `XX`)
    /// dictionary with full polyphone support and reading-prior-aware weights across `YY`, `YYX`,
    /// and `YYXX`, without Tiger's 26 one-jian `Stem2` overrides.
    fn from_mohu_zrm_yaml(content: &str) -> Result<Self, String> {
        let (cols, body_lines) = parse_rime_yaml(content);
        // Compute `char_max_weight` from 2..=4-key entries only (falling back to Single1 only if
        // a char has no 2..=4-key entries) so Single1 rows never inflate reading_prior_ln.
        let mut char_raw_codes: HashMap<char, Vec<(String, u64, usize)>> = HashMap::new();
        let mut char_max_weight_24: HashMap<char, u64> = HashMap::new();
        let mut char_max_weight_1: HashMap<char, u64> = HashMap::new();

        for (line_idx, line) in body_lines {
            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() < 2 {
                continue;
            }
            let (text_s, code_s, weight_s) = if cols.has_cols {
                (
                    cols.text.and_then(|i| parts.get(i).copied()),
                    cols.code.and_then(|i| parts.get(i).copied()),
                    cols.weight.and_then(|i| parts.get(i).copied()),
                )
            } else if parts.len() >= 3 && parts[1].bytes().all(|b| b.is_ascii_digit()) {
                (Some(parts[0]), Some(parts[2]), Some(parts[1]))
            } else {
                (Some(parts[0]), Some(parts[1]), parts.get(2).copied())
            };

            let (Some(text_s), Some(code_s)) = (text_s.map(str::trim), code_s.map(str::trim)) else { continue };
            let mut chars = text_s.chars();
            let (Some(ch), None) = (chars.next(), chars.next()) else { continue };
            if !(1..=4).contains(&code_s.len()) || !code_s.bytes().all(|b| b.is_ascii_lowercase()) {
                continue;
            }
            let weight = weight_s.and_then(|w| w.trim().parse::<u64>().ok()).unwrap_or(0);
            if code_s.len() == 1 {
                let entry_max = char_max_weight_1.entry(ch).or_insert(0);
                *entry_max = (*entry_max).max(weight);
            } else {
                let entry_max = char_max_weight_24.entry(ch).or_insert(0);
                *entry_max = (*entry_max).max(weight);
            }

            let list = char_raw_codes.entry(ch).or_default();
            if let Some(ex) = list.iter_mut().find(|(c, _, _)| c == code_s) {
                ex.1 = ex.1.max(weight);
                ex.2 = ex.2.min(line_idx);
            } else {
                list.push((code_s.to_string(), weight, line_idx));
            }
        }

        let mut char_meta = HashMap::with_capacity(char_raw_codes.len());
        let mut total_weight_u128: u128 = 0;
        for &ch in char_raw_codes.keys() {
            let max_w = char_max_weight_24
                .get(&ch)
                .copied()
                .unwrap_or_else(|| char_max_weight_1.get(&ch).copied().unwrap_or(0));
            total_weight_u128 += max_w as u128;
            char_meta.insert(ch, CharMeta {
                max_weight: max_w,
                is_one_jian: false,
                one_jian_code: None,
                stem2: None,
            });
        }

        let mut by_code: HashMap<String, Vec<DictEntry>> = HashMap::new();
        let mut by_char: HashMap<char, Vec<CharCodeItem>> = HashMap::with_capacity(char_raw_codes.len());
        let mut code_entries: usize = 0;

        for (&ch, codes) in &char_raw_codes {
            // Aggregate per-reading (sub_code) -> (kind, max_reading_weight, min_file_order).
            let mut derived: HashMap<String, (SpanKind, u64, usize)> = HashMap::new();
            let mut upsert = |sub: &str, kind: SpanKind, weight: u64, order: usize| {
                if let Some(ex) = derived.get_mut(sub) {
                    if weight > ex.1 {
                        ex.1 = weight;
                    }
                    ex.2 = ex.2.min(order);
                } else {
                    derived.insert(sub.to_string(), (kind, weight, order));
                }
            };

            for (code, row_weight, order) in codes {
                let len = code.len();
                if len == 1 {
                    upsert(code, SpanKind::Single1, *row_weight, *order);
                    code_entries += 1;
                    continue;
                }
                code_entries += 1;
                if len >= 2 {
                    upsert(&code[..2], SpanKind::Primary2, *row_weight, *order);
                }
                if len >= 3 {
                    upsert(&code[..3], SpanKind::Primary3, *row_weight, *order);
                }
                if len == 4 {
                    upsert(code, SpanKind::Primary4, *row_weight, *order);
                }
            }

            let char_max_w = char_meta.get(&ch).map_or(0, |m| m.max_weight);
            let char_list = by_char.entry(ch).or_default();
            for (code, (kind, weight, file_order)) in derived {
                // Keep weight-0 ultra-rare extended BMP chars and weight<=1 rare polyphone
                // secondary readings of common chars out of normal 2-key YY slots, while still
                // keeping them directly reachable via 3-key YYX, 4-key YYXX, or 2-code cruise.
                let cruise_only_prefix = kind == SpanKind::Primary2
                    && (weight == 0 || (weight <= 1 && char_max_w >= 1000));
                by_code.entry(code.clone()).or_default().push(DictEntry {
                    ch,
                    kind,
                    is_explicit_short: true,
                    cruise_only_prefix,
                    weight,
                    file_order,
                });
                char_list.push(CharCodeItem {
                    code,
                    kind,
                    is_explicit_short: true,
                    cruise_only_prefix,
                    weight,
                });
            }
        }

        for list in by_code.values_mut() {
            list.sort_by(|a, b| {
                a.cruise_only_prefix
                    .cmp(&b.cruise_only_prefix)
                    .then_with(|| b.weight.cmp(&a.weight))
                    .then_with(|| a.file_order.cmp(&b.file_order))
            });
        }

        // Prefix completion uses per-reading entry weight so rare readings (e.g. 万=mo) never win `mo`.
        let mut prefix_map: HashMap<String, PrefixCompletion> = HashMap::new();
        for (code, entries) in by_code.iter().filter(|(c, _)| c.len() >= 2) {
            for entry in entries {
                let w = entry.weight;
                for plen in 1..=code.len().min(3) {
                    match prefix_map.get_mut(&code[..plen]) {
                        Some(ex) if (w, std::cmp::Reverse(entry.ch)) > (ex.weight, std::cmp::Reverse(ex.ch)) => {
                            *ex = PrefixCompletion { ch: entry.ch, weight: w };
                        }
                        Some(_) => {}
                        None => {
                            prefix_map.insert(code[..plen].to_string(), PrefixCompletion { ch: entry.ch, weight: w });
                        }
                    }
                }
            }
        }

        let mut mohu_valid_y2_mask = [0u32; 26];
        for (code, entries) in &by_code {
            let bytes = code.as_bytes();
            if bytes.len() == 2
                && bytes[0].is_ascii_lowercase()
                && bytes[1].is_ascii_lowercase()
                && entries.iter().any(|e| e.kind != SpanKind::Single1 && !e.cruise_only_prefix)
            {
                mohu_valid_y2_mask[(bytes[0] - b'a') as usize] |= 1u32 << (bytes[1] - b'a');
            }
        }

        let char_count = char_meta.len();
        Ok(Self {
            scheme: InputScheme::MohuZrm,
            mapped: None,
            by_code,
            by_char,
            char_meta,
            prefix_map,
            mohu_valid_y2_mask,
            total_char_weight: (total_weight_u128 as f64).max(1.0),
            char_count,
            code_entries,
        })
    }

    fn char_items(&self, ch: char) -> Option<Cow<'_, [CharCodeItem]>> {
        if let Some(m) = &self.mapped {
            let idx = m.find_meta_idx(ch)?;
            let lo = read_le_u24(&m.meta.row(idx)?[9..]) as usize;
            let hi = if idx + 1 < m.meta.count {
                read_le_u24(&m.meta.row(idx + 1)?[9..]) as usize
            } else {
                m.chars.count
            };
            if lo > hi || hi > m.chars.count {
                return None;
            }
            let items = (lo..hi)
                .filter_map(|i| {
                    let row = m.chars.row(i)?;
                    let code = unpack_code24(read_le_u24(row))?;
                    let (kind, is_explicit_short, cruise_only_prefix) = unpack_entry_flags(row[3])?;
                    Some(CharCodeItem { code, kind, is_explicit_short, cruise_only_prefix, weight: 0 })
                })
                .collect();
            Some(Cow::Owned(items))
        } else {
            self.by_char.get(&ch).map(|v| Cow::Borrowed(v.as_slice()))
        }
    }

    pub(crate) fn from_mapped(tables: Vec<Table>, total_char_weight: f64, char_count: usize, code_entries: usize, validate: bool) -> Result<Self, String> {
        if !total_char_weight.is_finite() || total_char_weight <= 0.0 {
            return Err("Invalid compiled total_char_weight".into());
        }
        let mut t = tables.into_iter();
        let (meta, codes, entries, chars, prefixes) = (t.next().unwrap(), t.next().unwrap(), t.next().unwrap(), t.next().unwrap(), t.next().unwrap());
        if validate {
            let mut prev_meta: Option<char> = None;
            let mut prev_char_csr = 0usize;
            for i in 0..meta.count {
                let row = meta.row(i).ok_or("Invalid compiled character metadata")?;
                let (ch, _) = decode_meta(row).ok_or("Invalid compiled character metadata")?;
                if prev_meta.is_some_and(|p| p >= ch) {
                    return Err("Unsorted compiled character metadata".into());
                }
                let csr_start = read_le_u24(&row[9..]) as usize;
                if (i == 0 && csr_start != 0) || csr_start < prev_char_csr || csr_start > chars.count {
                    return Err("Invalid compiled reverse dictionary CSR range".into());
                }
                prev_char_csr = csr_start;
                prev_meta = Some(ch);
            }
            for i in 0..entries.count {
                entries.read::<DictEntry>(i).ok_or("Invalid compiled dictionary entry")?;
            }
            let mut prev_code: Option<u32> = None;
            let mut prev_entry_csr = 0usize;
            for i in 0..codes.count {
                let row = codes.row(i).ok_or("Invalid compiled dictionary codes")?;
                let code24 = read_le_u24(row);
                if unpack_code24(code24).is_none() {
                    return Err("Invalid compiled dictionary code24".into());
                }
                if prev_code.is_some_and(|p| p >= code24) {
                    return Err("Unsorted compiled dictionary codes".into());
                }
                prev_code = Some(code24);
                let start = read_le_u24(&row[3..]) as usize;
                if (i == 0 && start != 0) || start < prev_entry_csr || start > entries.count {
                    return Err("Invalid compiled dictionary range".into());
                }
                prev_entry_csr = start;
            }
            for i in 0..chars.count {
                let row = chars.row(i).ok_or("Invalid compiled reverse dictionary")?;
                if unpack_code24(read_le_u24(row)).is_none() || unpack_entry_flags(row[3]).is_none() {
                    return Err("Invalid compiled reverse dictionary".into());
                }
            }
            let mut prev_pref: Option<u32> = None;
            for i in 0..prefixes.count {
                let row = prefixes.row(i).ok_or("Invalid compiled prefix completion")?;
                let code24 = read_le_u24(row);
                if unpack_code24(code24).is_none() {
                    return Err("Invalid compiled prefix completion".into());
                }
                if prev_pref.is_some_and(|p| p >= code24) {
                    return Err("Unsorted compiled prefix completions".into());
                }
                prev_pref = Some(code24);
                Cp24::read(&row[3..]).ok_or("Invalid compiled prefix completion")?;
                u32::read(&row[6..]).ok_or("Invalid compiled prefix completion")?;
            }
        }
        Ok(Self {
            scheme: InputScheme::Tiger,
            mapped: Some(MappedDict {
                meta,
                codes,
                entries,
                chars,
                prefixes,
                meta_bmp: OnceLock::new(),
                code_prefix2: OnceLock::new(),
                prefix_prefix2: OnceLock::new(),
                meta_values: OnceLock::new(),
            }),
            by_code: HashMap::new(), by_char: HashMap::new(), char_meta: HashMap::new(), prefix_map: HashMap::new(),
            mohu_valid_y2_mask: [0u32; 26],
            total_char_weight, char_count, code_entries,
        })
    }

    pub(crate) fn encode_tables(&self, data: &mut Vec<u8>, sections: &mut Vec<(usize,usize,usize)>) -> Result<(), String> {
        if let Some(m) = &self.mapped {
            for t in [&m.meta, &m.codes, &m.entries, &m.chars, &m.prefixes] {
                sections.push((data.len(), t.count, t.stride));
                data.extend_from_slice(&t.bytes[t.offset..t.offset + t.count * t.stride]);
            }
            return Ok(());
        }

        let mut buckets: Vec<_> = self.by_code.iter().collect();
        buckets.sort_unstable_by_key(|(c, _)| pack_code24(c));

        let mut entries: Vec<DictEntry> = Vec::new();
        let mut code_rows: Vec<(u32, u32)> = Vec::with_capacity(buckets.len());
        let mut by_char_rows: HashMap<char, Vec<(u32, u8)>> = HashMap::with_capacity(self.char_meta.len());
        for (code, bucket) in buckets {
            let code24 = pack_code24(code);
            if unpack_code24(code24).is_none() {
                return Err(format!("Invalid Tiger code {code:?} for v5 encoding"));
            }
            code_rows.push((code24, entries.len() as u32));
            for e in bucket {
                let pf = pack_entry_flags(e.kind, e.is_explicit_short, e.cruise_only_prefix);
                by_char_rows.entry(e.ch).or_default().push((code24, pf));
                entries.push(*e);
            }
        }
        if entries.len() > 0x00FF_FFFF {
            return Err("TigerDict entry count exceeds v5 24-bit index limit".into());
        }

        let mut meta: Vec<_> = self.char_meta.iter().collect();
        meta.sort_unstable_by_key(|(c, _)| **c);
        let mut flat_chars: Vec<(u32, u8)> = Vec::with_capacity(entries.len());

        // Table 0: dict.meta (stride 12: Cp24 + max_weight u32 + packed_jian_stem u16 + char_csr_start u24)
        sections.push((data.len(), meta.len(), 12));
        for (&ch, m) in meta {
            if flat_chars.len() > 0x00FF_FFFF {
                return Err("TigerDict reverse char count exceeds v5 24-bit index limit".into());
            }
            Cp24(ch).write(data);
            (m.max_weight.min(u64::from(u32::MAX)) as u32).write(data);
            encode_jian_stem(m).write(data);
            write_le_u24(flat_chars.len() as u32, data);
            if let Some(mut rows) = by_char_rows.remove(&ch) {
                rows.sort_unstable();
                flat_chars.extend(rows);
            }
        }
        if flat_chars.len() > 0x00FF_FFFF {
            return Err("TigerDict reverse char count exceeds v5 24-bit index limit".into());
        }

        // Table 1: dict.codes (stride 6: code24 u24 + entry_csr_start u24)
        sections.push((data.len(), code_rows.len(), 6));
        for (code24, start) in code_rows {
            write_le_u24(code24, data);
            write_le_u24(start, data);
        }

        // Table 2: dict.entries (stride 4: Cp24 + packed_kind_flags u8)
        sections.push((data.len(), entries.len(), DictEntry::SIZE));
        for e in entries {
            e.write(data);
        }

        // Table 3: dict.chars (stride 4: code24 u24 + packed_kind_flags u8)
        sections.push((data.len(), flat_chars.len(), 4));
        for (code24, pf) in flat_chars {
            write_le_u24(code24, data);
            data.push(pf);
        }

        // Table 4: dict.prefixes (stride 10: code24 u24 + Cp24 + weight u32)
        let mut prefixes: Vec<_> = self.prefix_map.iter().collect();
        prefixes.sort_unstable_by_key(|(c, _)| pack_code24(c));
        sections.push((data.len(), prefixes.len(), 10));
        for (code, p) in prefixes {
            let code24 = pack_code24(code);
            if unpack_code24(code24).is_none() {
                return Err(format!("Invalid Tiger prefix {code:?} for v5 encoding"));
            }
            write_le_u24(code24, data);
            Cp24(p.ch).write(data);
            (p.weight.min(u64::from(u32::MAX)) as u32).write(data);
        }
        Ok(())
    }

    pub fn char_meta(&self, ch: char) -> Option<&CharMeta> {
        if let Some(m) = &self.mapped {
            let index = m.find_meta_idx(ch)?;
            let blocks = m.meta_values.get_or_init(|| {
                (0..m.meta.count.div_ceil(CHAR_META_BLOCK))
                    .map(|_| OnceLock::new())
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
            });
            let block = index / CHAR_META_BLOCK;
            return blocks[block].get_or_init(|| {
                (block * CHAR_META_BLOCK..((block + 1) * CHAR_META_BLOCK).min(m.meta.count))
                    .map(|i| m.meta.row(i).and_then(decode_meta).map(|(_, meta)| meta))
                    .collect()
            }).get(index % CHAR_META_BLOCK).and_then(Option::as_ref);
        }
        self.char_meta.get(&ch)
    }
    #[inline]
    pub fn contains_char(&self, ch: char) -> bool {
        self.mapped.as_ref().map_or_else(|| self.char_meta.contains_key(&ch), |m| m.find_meta_idx(ch).is_some())
    }

    /// Character-level max dictionary weight across both compiled zero-copy (`mapped`)
    /// and in-memory (`char_meta`) dictionaries.
    #[inline]
    pub fn char_max_weight(&self, ch: char) -> u64 {
        if let Some(m) = &self.mapped {
            m.find_meta_idx(ch)
                .and_then(|idx| m.meta.row(idx))
                .map_or(0, |row| u64::from(read_le_u32(&row[3..])))
        } else {
            self.char_meta.get(&ch).map_or(0, |meta| meta.max_weight)
        }
    }

    /// Scheme- and storage-aware weight for an entry:
    /// - `MohuZrm`: per-reading `e.weight` (preserves polyphone primary/secondary reading weights).
    /// - `Tiger`: character-level `char_max_weight(e.ch)` so compiled `TGRDCT01` v5 (`core.tigerdict`,
    ///   where per-row `DictEntry.weight == 0`) matches text-loaded `TigerDict` identically.
    #[inline]
    pub fn entry_weight(&self, e: &DictEntry) -> u64 {
        if self.scheme == InputScheme::MohuZrm {
            e.weight
        } else {
            self.char_max_weight(e.ch)
        }
    }

    /// Active-tier eligibility predicate for Plan-B smart-amend global scanning:
    /// - `Tiger`: excludes `cruise_only_prefix` and zero-weight rare chars.
    /// - `MohuZrm`: excludes zero-weight extended chars and rare secondary polyphone readings
    ///   (`weight <= 1 && char_max_weight >= 1000`) even in 3/4-key buckets where `cruise_only_prefix` is false.
    #[inline]
    pub fn is_active_amend_entry(&self, e: &DictEntry) -> bool {
        if self.scheme == InputScheme::MohuZrm {
            e.weight > 0 && !(e.weight <= 1 && self.char_max_weight(e.ch) >= 1000)
        } else {
            !e.cruise_only_prefix && self.entry_weight(e) > 0
        }
    }
    #[inline]
    pub fn best_prefix_completion(&self, prefix: &str) -> Option<PrefixCompletion> {
        if let Some(m) = &self.mapped {
            let row = m.prefixes.row(m.find_prefix(prefix)?)?;
            let ch = Cp24::read(&row[3..])?.0;
            let weight = read_le_u32(&row[6..]);
            return Some(PrefixCompletion { ch, weight: u64::from(weight) });
        }
        self.prefix_map.get(prefix).copied()
    }

    /// Bayesian reading-prior log-probability `ln(P(reading | char))` for polyphone
    /// phonetic schemes (`MohuZrm`). Returns `0.0` for `Tiger` or primary readings.
    #[inline]
    pub fn reading_prior_ln(&self, ch: char, entry_weight: u64) -> f64 {
        if self.scheme != InputScheme::MohuZrm {
            return 0.0;
        }
        let Some(max_w) = self.char_meta.get(&ch).map(|m| m.max_weight) else {
            return 0.0;
        };
        if max_w == 0 || entry_weight >= max_w {
            return 0.0;
        }
        ((entry_weight.max(1) as f64) / (max_w as f64)).ln().clamp(-14.0, 0.0)
    }

    /// Look up the Bayesian reading-prior log-probability for `(code, ch)`.
    #[inline]
    pub fn reading_prior_ln_for_code(&self, code: &str, ch: char) -> f64 {
        if self.scheme != InputScheme::MohuZrm {
            return 0.0;
        }
        self.by_code
            .get(code)
            .and_then(|v| v.iter().find(|e| e.ch == ch))
            .map_or(0.0, |e| self.reading_prior_ln(ch, e.weight))
    }

    #[inline]
    pub(crate) fn fallback_unigram_ln_prob_for_weight(&self, weight: u64) -> f64 {
        if weight > 0 {
            ((weight as f64) / self.total_char_weight).ln().clamp(-16.5, -2.5)
        } else {
            -17.5
        }
    }

    #[inline]
    pub fn fallback_unigram_ln_prob(&self, ch: char) -> f64 {
        let weight = if let Some(m) = &self.mapped {
            m.find_meta_idx(ch)
                .and_then(|idx| m.meta.row(idx))
                .map(|row| u64::from(read_le_u32(&row[3..])))
        } else {
            self.char_meta.get(&ch).map(|m| m.max_weight)
        };
        match weight {
            Some(w) => self.fallback_unigram_ln_prob_for_weight(w),
            None => -17.5,
        }
    }

    /// Populate `out` with all active `DictEntry` rows for `code` (reusing `out`'s buffer).
    #[inline]
    pub(crate) fn active_entries_into(&self, code: &str, allow_single1: bool, out: &mut Vec<DictEntry>) {
        out.clear();
        if let Some(m) = &self.mapped {
            let Some(i) = m.find_code(code) else { return; };
            let Some(codes_rows) = m.codes.data().map(|d| d.as_chunks::<6>().0) else { return; };
            let s = read_le_u24(&codes_rows[i][3..]) as usize;
            let e = if i + 1 < codes_rows.len() {
                read_le_u24(&codes_rows[i + 1][3..]) as usize
            } else {
                m.entries.count
            };
            if s > e || e > m.entries.count || m.entries.stride != DictEntry::SIZE {
                return;
            }
            let Some(entries_rows) = m.entries.data().map(|d| d.as_chunks::<{ DictEntry::SIZE }>().0) else {
                return;
            };
            for row in &entries_rows[s..e] {
                if !allow_single1 && (row[3] & 0x0F) == 0 {
                    continue;
                }
                if let Some(entry) = DictEntry::read(row) {
                    out.push(entry);
                }
            }
        } else if let Some(v) = self.by_code.get(code) {
            for &e in v {
                if allow_single1 || e.kind != SpanKind::Single1 {
                    out.push(e);
                }
            }
        }
    }

    #[inline]
    pub fn active_entries<'a>(&'a self, code: &str, allow_single1: bool) -> impl Iterator<Item = (usize, DictEntryRef<'a>)> {
        let source = if let Some(m) = &self.mapped {
            m.find_code(code)
                .and_then(|i| {
                    let codes_rows = m.codes.data()?.as_chunks::<6>().0;
                    let s = read_le_u24(&codes_rows[i][3..]) as usize;
                    let e = if i + 1 < codes_rows.len() {
                        read_le_u24(&codes_rows[i + 1][3..]) as usize
                    } else {
                        m.entries.count
                    };
                    if s > e || e > m.entries.count || m.entries.stride != DictEntry::SIZE {
                        return None;
                    }
                    let entries_rows = m.entries.data()?.as_chunks::<{ DictEntry::SIZE }>().0;
                    entries_rows.get(s..e)
                })
                .map_or(EntrySource::Empty, |chunks| EntrySource::Mapped(chunks.iter()))
        } else {
            self.by_code.get(code).map_or(EntrySource::Empty, |v| EntrySource::Slice(v.iter()))
        };
        source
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
        let codes: Vec<String> = if let Some(m) = &self.mapped {
            (0..m.codes.count)
                .filter_map(|i| m.codes.read_u24(i).and_then(unpack_code24))
                .filter(|c| c.len() == 2)
                .collect()
        } else {
            self.by_code.keys().filter(|c| c.len() == 2).cloned().collect()
        };
        let is_mohu = self.scheme == InputScheme::MohuZrm;
        for code in &codes {
            let b = code.as_bytes();
            for (dict_rank, entry) in self.active_entries(code, false).take(max_rank) {
                if dict_rank > u16::MAX as usize {
                    break;
                }
                if is_mohu && entry.cruise_only_prefix {
                    continue;
                }
                let rp = if is_mohu { self.reading_prior_ln(entry.ch, entry.weight) as f32 } else { 0.0 };
                out.entry(entry.ch).or_default().push(([b[0], b[1]], dict_rank as u16, entry.kind, entry.cruise_only_prefix, rp));
            }
        }
        out
    }

    pub fn lookup_char_info(&self, ch: char, enable_stem2: bool) -> Option<CharCodeInfo> {
        let items = self.char_items(ch)?;
        if self.scheme == InputScheme::MohuZrm {
            let mut scored: Vec<(u64, CodeBadge)> = items
                .iter()
                .filter(|item| item.kind != SpanKind::Single1 && !item.cruise_only_prefix)
                .map(|item| {
                    (
                        item.weight,
                        CodeBadge {
                            code: item.code.clone(),
                            tier: item.kind,
                            rank: self.active_rank_of(&item.code, ch, item.kind),
                        },
                    )
                })
                .collect();
            scored.sort_by(|(wa, a), (wb, b)| {
                wb.cmp(wa)
                    .then_with(|| a.code.len().cmp(&b.code.len()))
                    .then_with(|| a.rank.cmp(&b.rank))
                    .then_with(|| a.code.cmp(&b.code))
            });
            let badges: Vec<CodeBadge> = scored.into_iter().map(|(_, b)| b).collect();
            return Some(CharCodeInfo { ch: ch.to_string(), codes: badges, root_split: String::new(), pinyin: String::new() });
        }
        let mut badges: Vec<CodeBadge> = items.iter()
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
        let items = self.char_items(ch)?;
        if self.scheme == InputScheme::MohuZrm {
            let max_w = items.iter().filter(|i| i.kind != SpanKind::Single1).map(|i| i.weight).max()?;
            let primary: Vec<&CharCodeItem> = items
                .iter()
                .filter(|i| i.kind != SpanKind::Single1 && i.weight == max_w)
                .collect();
            let pick_len = |target_len: usize, max_rank: Option<usize>| -> Option<String> {
                primary
                    .iter()
                    .filter(|i| i.code.len() == target_len && !i.cruise_only_prefix)
                    .map(|i| (self.active_rank_of(&i.code, ch, i.kind), i.code.as_str()))
                    .filter(|&(rank, _)| max_rank.is_none_or(|mr| rank <= mr))
                    .min_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)))
                    .map(|(_, c)| c.to_string())
            };
            if enable_stem2 {
                // Bare 2-key ZRM mode: prefer primary 2-key YY.
                return pick_len(2, None)
                    .or_else(|| pick_len(3, None))
                    .or_else(|| pick_len(4, None));
            }
            // Standard disambiguated Mohu ZRM: 2-key YY if rank <= 2, else 3-key YYX if rank <= 2, else 4-key YYXX.
            return pick_len(2, Some(2))
                .or_else(|| pick_len(3, Some(2)))
                .or_else(|| pick_len(4, None))
                .or_else(|| pick_len(3, None))
                .or_else(|| pick_len(2, None));
        }
        items.iter()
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

fn encode_jian_stem(m: &CharMeta) -> u16 {
    let one_idx: u16 = m.one_jian_code.as_deref()
        .filter(|s| s.len() == 1 && s.as_bytes()[0].is_ascii_lowercase())
        .map_or(0, |s| u16::from(s.as_bytes()[0] - b'a') + 1);
    let stem2_idx: u16 = m.stem2.as_deref()
        .filter(|s| s.len() == 2 && s.bytes().all(|b| b.is_ascii_lowercase()))
        .map_or(0, |s| {
            let b = s.as_bytes();
            1 + u16::from(b[0] - b'a') * 26 + u16::from(b[1] - b'a')
        });
    (u16::from(m.is_one_jian) * 27 + one_idx) * 677 + stem2_idx
}

fn decode_meta(b: &[u8]) -> Option<(char, CharMeta)> {
    if b.len() < 12 { return None; }
    let ch = Cp24::read(b)?.0;
    let max_weight = u64::from(u32::read(&b[3..])?);
    let packed = read_le_u16(&b[7..]);
    if packed >= 2 * 27 * 677 { return None; }
    let stem2_idx = packed % 677;
    let rem = packed / 677;
    let one_idx = rem % 27;
    let is_one_jian = rem / 27 != 0;
    let one_jian_code = if one_idx == 0 {
        None
    } else {
        Some(String::from((b'a' + (one_idx - 1) as u8) as char))
    };
    let stem2 = if stem2_idx == 0 {
        None
    } else {
        let v = stem2_idx - 1;
        let mut s = String::with_capacity(2);
        s.push((b'a' + (v / 26) as u8) as char);
        s.push((b'a' + (v % 26) as u8) as char);
        Some(s)
    };
    Some((ch, CharMeta { max_weight, is_one_jian, one_jian_code, stem2 }))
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

        let mut buf = Vec::new();
        dict.active_entries_into("ab", false, &mut buf);
        let iter_entries: Vec<char> = dict.active_entries("ab", false).map(|(_, e)| e.ch).collect();
        let buf_entries: Vec<char> = buf.iter().map(|e| e.ch).collect();
        assert_eq!(buf_entries, iter_entries);
    }

    #[test]
    fn test_mohu_zrm_polyphone_derivation_and_reading_prior() {
        let yaml = concat!(
            "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
            "了\t3481243\tlezy\n",
            "了\t16638\tlczy\n",
            "聊\t200000\tlcer\n",
            "没\t7560391\tmzss\n",
            "没\t99019\tmoss\n",
            "末\t500000\tmomh\n",
            "万\t1201402\twjyh\n",
            "万\t1\tmoyh\n",
            "車\t774\tieyc\n",
            "車\t0\tjuyc\n",
            "車\t0\tjvyc\n",
            "㖠\t0\tbadm\n",
        );
        let dict = TigerDict::from_yaml_for_scheme(yaml, InputScheme::MohuZrm).unwrap();
        assert_eq!(dict.scheme(), InputScheme::MohuZrm);
        assert!(dict.char_meta('了').is_some_and(|m| !m.is_one_jian && m.stem2.is_none()));

        // Primary reading prior is 0.0; secondary reading prior reflects true log-ratio clamped at -14.0.
        assert!((dict.reading_prior_ln_for_code("le", '了') - 0.0).abs() < 1e-12);
        let lc_prior = dict.reading_prior_ln_for_code("lc", '了');
        assert!(lc_prior < -5.0 && lc_prior > -5.5, "got {lc_prior}");
        assert!((dict.reading_prior_ln_for_code("lc", '聊') - 0.0).abs() < 1e-12);
        let wan_mo_prior = dict.reading_prior_ln_for_code("mo", '万');
        assert!(
            (wan_mo_prior - (1.0f64 / 1_201_402.0).ln()).abs() < 1e-9 && wan_mo_prior >= -14.0,
            "got {wan_mo_prior}"
        );
        assert!((dict.reading_prior_ln('万', 0) - (1.0f64 / 1_201_402.0).ln()).abs() < 1e-9);

        // `lc` bucket ranks `聊` (weight 200k) above secondary reading `了` (weight 16k).
        let lc_chars: Vec<char> = dict.active_entries("lc", false).map(|(_, e)| e.ch).collect();
        assert_eq!(lc_chars, vec!['聊', '了']);

        // Weight-0 extended char and weight<=1 rare secondary reading of a common char are
        // both marked `cruise_only_prefix` on Primary2, not on Primary4.
        let p2_rare = dict.active_entries("ba", false).find(|(_, e)| e.ch == '㖠').unwrap().1;
        assert!(p2_rare.cruise_only_prefix);
        let p4_rare = dict.active_entries("badm", false).find(|(_, e)| e.ch == '㖠').unwrap().1;
        assert!(!p4_rare.cruise_only_prefix);
        let p2_wan_mo = dict.active_entries("mo", false).find(|(_, e)| e.ch == '万').unwrap().1;
        assert!(p2_wan_mo.cruise_only_prefix, "weight<=1 rare secondary reading on max_w>=1000 char must be cruise_only_prefix");
        for code2 in ["ju", "jv"] {
            let p2_trad_che = dict.active_entries(code2, false).find(|(_, e)| e.ch == '車').unwrap().1;
            assert!(p2_trad_che.cruise_only_prefix, "weight=0 secondary reading on char_max_w<1000 (`車={code2}`) must be cruise_only_prefix");
        }
        for code34 in ["juy", "juyc"] {
            let p34_trad_che = dict.active_entries(code34, false).find(|(_, e)| e.ch == '車').unwrap().1;
            assert!(!p34_trad_che.cruise_only_prefix, "`車={code34}` must remain directly decodable");
        }

        // P1 #2: `optimal_sentence_code` under MohuZrm must skip blocked `cruise_only_prefix` 2-key codes
        // even when `enable_stem2 == true`, falling through to decodable 3-key / 4-key codes (`嗲 -> dwd`, `㖠 -> bad`).
        let dia_dict = TigerDict::from_yaml_for_scheme(
            "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n嗲\t0\tdwdb\n",
            InputScheme::MohuZrm,
        )
        .unwrap();
        assert_eq!(dia_dict.optimal_sentence_code('嗲', true).as_deref(), Some("dwd"));
        assert_eq!(dia_dict.optimal_sentence_code('嗲', false).as_deref(), Some("dwd"));
        assert_eq!(dict.optimal_sentence_code('㖠', true).as_deref(), Some("bad"));

        // Single1 rows must NOT inflate `char_max_weight` for `reading_prior_ln`.
        let s1_yaml = concat!(
            "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
            "我\t99999999\tw\n",
            "我\t500000\twopd\n",
        );
        let s1_dict = TigerDict::from_yaml_for_scheme(s1_yaml, InputScheme::MohuZrm).unwrap();
        assert_eq!(s1_dict.char_meta('我').unwrap().max_weight, 500_000);
        assert!((s1_dict.reading_prior_ln_for_code("wo", '我') - 0.0).abs() < 1e-12);

        // Tiger dictionary always returns 0.0 reading prior.
        let tiger = TigerDict::from_yaml("...\n了\t3481243\tle\n").unwrap();
        assert_eq!(tiger.reading_prior_ln_for_code("le", '了'), 0.0);
        assert_eq!(tiger.mohu_valid_y2_mask(b'l'), 0);
    }

    #[test]
    fn test_mohu_valid_y2_mask_matches_cruise_only_prefix_rules() {
        let yaml = concat!(
            "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
            "你\t500000\tniwx\n",
            "呐\t100000\tnax\n",
            "㖠\t0\tnpxx\n",
            "万\t1200000\twaj\n",
            "万\t1\tnwxx\n",
            "啊\t500000\ta\n",
            "安\t500000\tanx\n",
            "二\t500000\tee\n",
        );
        let dict = TigerDict::from_yaml_for_scheme(yaml, InputScheme::MohuZrm).unwrap();
        // `n` has valid `ni` (i) and `na` (a); `np` (weight=0) and `nw` (weight<=1 && char_max_w>=1000) are cruise_only_prefix.
        let n_mask = dict.mohu_valid_y2_mask(b'n');
        assert_eq!(n_mask, (1u32 << (b'i' - b'a')) | (1u32 << (b'a' - b'a')));
        // `a` Single1 must not mark anything; `anx` contributes `n`.
        assert_eq!(dict.mohu_valid_y2_mask(b'a'), 1u32 << (b'n' - b'a'));
        assert_eq!(dict.mohu_valid_y2_mask(b'e'), 1u32 << (b'e' - b'a'));
        // Unused initial and non-lowercase bytes return 0.
        assert_eq!(dict.mohu_valid_y2_mask(b'z'), 0);
        assert_eq!(dict.mohu_valid_y2_mask(b'N'), 0);
        assert_eq!(dict.mohu_valid_y2_mask(b'1'), 0);

        // Verify against real repo `data/mohu_zrm.dict.yaml` if present.
        let real_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/mohu_zrm.dict.yaml");
        if let Ok(content) = std::fs::read_to_string(&real_path) {
            let real = TigerDict::from_yaml_for_scheme(&content, InputScheme::MohuZrm).unwrap();
            for y1 in b'a'..=b'z' {
                let mut expected = 0u32;
                let mut buf = [y1, 0u8];
                for y2 in b'a'..=b'z' {
                    buf[1] = y2;
                    let code = std::str::from_utf8(&buf).unwrap();
                    if real.active_entries(code, false).any(|(_, e)| !e.cruise_only_prefix) {
                        expected |= 1u32 << (y2 - b'a');
                    }
                }
                assert_eq!(
                    real.mohu_valid_y2_mask(y1),
                    expected,
                    "mohu_valid_y2_mask mismatch for first key '{}'",
                    y1 as char
                );
            }
            // Spot-check zh/ch/sh initials and known cruise-only-empty syllables (`dw`, `iw`, `nw`, `pp`, `pw`).
            assert_ne!(real.mohu_valid_y2_mask(b'v'), 0);
            assert_ne!(real.mohu_valid_y2_mask(b'i'), 0);
            assert_ne!(real.mohu_valid_y2_mask(b'u'), 0);
            assert_eq!(real.mohu_valid_y2_mask(b'd') & (1u32 << (b'w' - b'a')), 0);
            assert_eq!(real.mohu_valid_y2_mask(b'i') & (1u32 << (b'w' - b'a')), 0);
            assert_eq!(real.mohu_valid_y2_mask(b'n') & (1u32 << (b'w' - b'a')), 0);
            assert_eq!(real.mohu_valid_y2_mask(b'p') & (1u32 << (b'p' - b'a')), 0);
            assert_eq!(real.mohu_valid_y2_mask(b'p') & (1u32 << (b'w' - b'a')), 0);
        }
    }
}
