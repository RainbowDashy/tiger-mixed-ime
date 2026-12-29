#![allow(dead_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use tiger_core::Engine;
use tiger_types::{CandidateView, InputScheme, KeyAction, SpanKind};

pub struct ArgCursor {
    argv: Vec<String>,
    idx: usize,
}

impl ArgCursor {
    pub fn new<I: IntoIterator<Item = String>>(iter: I) -> Self {
        Self { argv: iter.into_iter().collect(), idx: 0 }
    }
    pub fn next_flag(&mut self) -> Option<&str> {
        let s = self.argv.get(self.idx).map(String::as_str)?;
        self.idx += 1;
        Some(s)
    }
    pub fn val(&mut self, flag: &str) -> Result<&str, String> {
        let v = self.argv.get(self.idx).ok_or_else(|| format!("{flag} requires a value"))?;
        self.idx += 1;
        Ok(v.as_str())
    }
    pub fn path(&mut self, flag: &str) -> Result<PathBuf, String> { Ok(PathBuf::from(self.val(flag)?)) }
    pub fn parse_val<T: FromStr>(&mut self, flag: &str) -> Result<T, String> {
        let v = self.val(flag)?;
        v.parse::<T>().map_err(|_| format!("invalid {flag}: {v}"))
    }
    pub fn finite_f32(&mut self, flag: &str) -> Result<Option<f32>, String> {
        let v: f32 = self.parse_val(flag)?;
        v.is_finite().then_some(Some(v)).ok_or_else(|| format!("{flag} must be finite"))
    }
    pub fn pos_usize(&mut self, flag: &str) -> Result<Option<usize>, String> {
        let v: usize = self.parse_val(flag)?;
        (v >= 1).then_some(Some(v)).ok_or_else(|| format!("{flag} must be >= 1"))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodeMode {
    Standard,
    TwoCode,
    Full,
}

impl CodeMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::TwoCode => "2code",
            Self::Full => "full",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "standard" | "std" | "234" => Ok(Self::Standard),
            "2code" | "two" | "2" => Ok(Self::TwoCode),
            "full" | "4code" | "4" => Ok(Self::Full),
            _ => Err(format!("invalid --code-mode '{s}' (expected: standard | 2code | full)")),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SentenceCase {
    pub category: String,
    pub left_ctx: String,
    pub alternatives: Vec<String>,
}

pub struct Rng64(u64);

impl Rng64 {
    pub fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9e3779b97f4a7c15 } else { seed })
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

pub fn parse_pipe_alternatives(expected_col: &str) -> Vec<String> {
    expected_col
        .split('|')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

pub fn parse_corpus_bytes(
    bytes: &[u8],
    source_label: &Path,
    only_category: Option<&str>,
) -> Result<Vec<SentenceCase>, String> {
    let raw = std::str::from_utf8(bytes)
        .map_err(|e| format!("corpus {} is not valid UTF-8: {e}", source_label.display()))?;
    let mut cases = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        let (category, left_ctx, expected_raw) = if cols.len() >= 6 {
            (cols[0].trim().to_string(), cols[3].trim().to_string(), cols[5].trim())
        } else if cols.len() >= 2 {
            (cols[0].trim().to_string(), String::new(), cols[1].trim())
        } else {
            ("general".to_string(), String::new(), trimmed)
        };
        let alternatives = parse_pipe_alternatives(expected_raw);
        if !alternatives.is_empty() && !only_category.is_some_and(|f| category != f) {
            cases.push(SentenceCase { category, left_ctx, alternatives });
        }
    }
    Ok(cases)
}

pub fn load_corpus(path: &Path, only_category: Option<&str>) -> Result<Vec<SentenceCase>, String> {
    let bytes = fs::read(path).map_err(|e| format!("failed reading corpus {}: {e}", path.display()))?;
    parse_corpus_bytes(&bytes, path, only_category)
}

pub fn normalize_target_sentence(s: &str) -> String {
    s.chars()
        .filter(|&c| {
            !matches!(
                c,
                '，' | '。' | '！' | '？' | '、' | '；' | '：' | '“' | '”' | '‘' | '’'
                    | '（' | '）' | '《' | '》' | '【' | '】' | '—' | '…' | ',' | '.' | '!' | '?'
            )
        })
        .collect::<String>()
        .trim()
        .to_string()
}

pub fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2EBEF)
}

pub fn strip_spaces(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

fn flush_ascii_segment(engine: &Engine, buf: &mut String, out: &mut String, before_cjk: bool, scheme: InputScheme) {
    let trimmed = buf.trim_end();
    if !trimmed.is_empty() {
        let encoded_ascii = engine.encode_sentence_hint_for_scheme(trimmed, false, scheme);
        out.push_str(&encoded_ascii);
        if before_cjk && !encoded_ascii.ends_with('\'') {
            if let Some(last_tok) = trimmed.split_whitespace().last() {
                let is_open_cap = last_tok.chars().next().is_some_and(|c| c.is_ascii_uppercase())
                    && last_tok
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'));
                if is_open_cap {
                    out.push('\'');
                }
            }
        }
    }
    buf.clear();
}

pub fn encode_sentence(engine: &Engine, sentence: &str, mode: CodeMode, scheme: InputScheme) -> Option<String> {
    let encoded = match mode {
        CodeMode::Standard => engine.encode_sentence_hint_for_scheme(sentence, false, scheme),
        CodeMode::TwoCode | CodeMode::Full => {
            let (mut out, mut ascii_buf) = (String::new(), String::new());
            for ch in sentence.chars() {
                if is_cjk(ch) {
                    flush_ascii_segment(engine, &mut ascii_buf, &mut out, true, scheme);
                    let info = engine.lookup_chars_for_scheme(&ch.to_string(), true, scheme);
                    let codes = info.first().map(|i| &i.codes).filter(|c| !c.is_empty())?;
                    let chosen = if mode == CodeMode::TwoCode {
                        codes
                            .iter()
                            .find(|b| b.code.len() == 2)
                            .map_or_else(|| codes[0].code.chars().take(2).collect(), |b| b.code.clone())
                    } else if scheme == InputScheme::MohuZrm {
                        let max_len = codes
                            .iter()
                            .filter(|b| b.tier != SpanKind::Single1)
                            .map(|b| b.code.len())
                            .max()
                            .unwrap_or(0);
                        codes
                            .iter()
                            .find(|b| b.tier != SpanKind::Single1 && b.code.len() == max_len)
                            .unwrap_or(&codes[0])
                            .code
                            .clone()
                    } else {
                        codes
                            .iter()
                            .filter(|b| b.tier != SpanKind::Single1)
                            .max_by_key(|b| b.code.len())
                            .unwrap_or(&codes[0])
                            .code
                            .clone()
                    };
                    out.push_str(&chosen);
                } else if ch != ' ' || !ascii_buf.is_empty() {
                    ascii_buf.push(ch);
                }
            }
            flush_ascii_segment(engine, &mut ascii_buf, &mut out, false, scheme);
            out
        }
    };
    (!encoded.is_empty() && encoded.is_ascii()).then_some(encoded)
}

/// Selective auxiliary-code encoder simulating real `MohuZrm` / `Tiger` user gestures:
/// keep bare 2-code on CJK positions that already match `baseline_top1`, and append 3rd (or 4th if
/// 3-key still collides with the competing baseline char) auxiliary keys ONLY on diverging positions.
pub fn encode_selective_aux(
    engine: &Engine,
    target: &str,
    baseline_top1: &str,
    scheme: InputScheme,
) -> Option<String> {
    let t_cjk: Vec<char> = target.chars().filter(|&c| is_cjk(c)).collect();
    let b_cjk: Vec<char> = baseline_top1.chars().filter(|&c| is_cjk(c)).collect();

    // Mark diverging CJK indices in `t_cjk` with optional competing char from `b_cjk`.
    let mut diverging: Vec<Option<Option<char>>> = vec![None; t_cjk.len()];
    if t_cjk.len() == b_cjk.len() {
        for i in 0..t_cjk.len() {
            if t_cjk[i] != b_cjk[i] {
                diverging[i] = Some(Some(b_cjk[i]));
            }
        }
    } else {
        let (m, n) = (t_cjk.len(), b_cjk.len());
        let mut dp = vec![vec![0usize; n + 1]; m + 1];
        for i in (0..m).rev() {
            for j in (0..n).rev() {
                dp[i][j] = if t_cjk[i] == b_cjk[j] {
                    dp[i + 1][j + 1] + 1
                } else {
                    dp[i + 1][j].max(dp[i][j + 1])
                };
            }
        }
        let mut matched = vec![false; m];
        let (mut i, mut j) = (0, 0);
        while i < m && j < n {
            if t_cjk[i] == b_cjk[j] {
                matched[i] = true;
                i += 1;
                j += 1;
            } else if dp[i + 1][j] >= dp[i][j + 1] {
                i += 1;
            } else {
                j += 1;
            }
        }
        for (idx, &ok) in matched.iter().enumerate() {
            if !ok {
                diverging[idx] = Some(None);
            }
        }
    }

    let (mut out, mut ascii_buf) = (String::new(), String::new());
    let mut cjk_pos = 0usize;
    for ch in target.chars() {
        if is_cjk(ch) {
            flush_ascii_segment(engine, &mut ascii_buf, &mut out, true, scheme);
            let info = engine.lookup_chars_for_scheme(&ch.to_string(), true, scheme);
            let codes = info.first().map(|i| &i.codes).filter(|c| !c.is_empty())?;
            let div_info = diverging.get(cjk_pos).copied().flatten();
            cjk_pos += 1;

            let chosen = match div_info {
                None => codes
                    .iter()
                    .find(|b| b.code.len() == 2)
                    .map_or_else(|| codes[0].code.chars().take(2).collect(), |b| b.code.clone()),
                Some(comp_opt) => {
                    let comp_codes: Vec<String> = comp_opt
                        .and_then(|cc| engine.lookup_chars_for_scheme(&cc.to_string(), true, scheme).into_iter().next())
                        .map(|ci| ci.codes.into_iter().map(|b| b.code).collect())
                        .unwrap_or_default();
                    let code3 = codes.iter().find(|b| b.tier != SpanKind::Single1 && b.code.len() == 3);
                    let code4 = codes.iter().find(|b| b.tier != SpanKind::Single1 && b.code.len() == 4);
                    if let Some(c3) = code3 {
                        if !comp_codes.iter().any(|cc| cc == &c3.code) {
                            c3.code.clone()
                        } else if let Some(c4) = code4 {
                            c4.code.clone()
                        } else {
                            c3.code.clone()
                        }
                    } else if let Some(c4) = code4 {
                        c4.code.clone()
                    } else {
                        codes
                            .iter()
                            .filter(|b| b.tier != SpanKind::Single1)
                            .max_by_key(|b| b.code.len())
                            .unwrap_or(&codes[0])
                            .code
                            .clone()
                    }
                }
            };
            out.push_str(&chosen);
        } else if ch != ' ' || !ascii_buf.is_empty() {
            ascii_buf.push(ch);
        }
    }
    flush_ascii_segment(engine, &mut ascii_buf, &mut out, false, scheme);
    (!out.is_empty() && out.is_ascii()).then_some(out)
}

pub fn filter_full_candidates(candidates: &[CandidateView], active_key_count: usize) -> Vec<&CandidateView> {
    candidates
        .iter()
        .filter(|c| active_key_count == 0 || c.consumed_keys == active_key_count)
        .collect()
}

pub fn wilson_95_ci(hits: usize, total: usize) -> (f64, f64) {
    if total == 0 {
        return (0.0, 0.0);
    }
    let (n, p, z) = (total as f64, hits as f64 / total as f64, 1.959963984540054f64);
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = (p + z2 / (2.0 * n)) / denom;
    let margin = (z * ((p * (1.0 - p) + z2 / (4.0 * n)) / n).sqrt()) / denom;
    ((center - margin).max(0.0), (center + margin).min(1.0))
}

pub fn char_to_action(ch: char) -> KeyAction {
    match ch {
        ' ' => KeyAction::Space,
        '\n' => KeyAction::Enter,
        '\u{0008}' | '⌫' => KeyAction::Backspace,
        c => KeyAction::Char { ch: c },
    }
}

pub fn levenshtein_chars(a: &str, b: &str) -> usize {
    let (av, bv): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    if av.is_empty() {
        return bv.len();
    }
    if bv.is_empty() {
        return av.len();
    }
    let (mut prev, mut curr) = ((0..=bv.len()).collect::<Vec<_>>(), vec![0usize; bv.len() + 1]);
    for (i, &ca) in av.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in bv.iter().enumerate() {
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + usize::from(ca != cb));
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[bv.len()]
}

pub fn percentile_us(sorted_ns: &[u128], p: f64) -> f64 {
    if sorted_ns.is_empty() {
        return 0.0;
    }
    let idx = ((sorted_ns.len() as f64 - 1.0) * p).round() as usize;
    sorted_ns[idx.min(sorted_ns.len() - 1)] as f64 / 1000.0
}
