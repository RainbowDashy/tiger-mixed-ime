#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use tiger_types::InputScheme;

const BUILTIN_TIGER_FAST_PHRASES_TSV: &str = include_str!("../../../data/fast_phrases.tsv");
const BUILTIN_MOHU_ZRM_FAST_PHRASES_TSV: &str = include_str!("../../../data/mohu_zrm_fast_phrases.tsv");
static NEXT_FAST_PHRASE_REV: AtomicU64 = AtomicU64::new(1);

fn next_revision() -> u64 {
    NEXT_FAST_PHRASE_REV.fetch_add(1, Ordering::Relaxed)
}

/// A single fixed 1-key or exact 3/4-key fast-phrase entry loaded from `fast_phrases.tsv`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FastPhraseEntry {
    pub text: String,
    /// `1` pins at candidate `#1`; `2` (or higher) places immediately after `#1`.
    pub pin_slot: u8,
}

/// Exact-match fast-phrase lookup table (strictly scheme-isolated):
/// - `InputScheme::Tiger`: 1-key Tiger-root words/chars + 3/4-key ZRM fast phrases (`1 | 3 | 4`).
/// - `InputScheme::MohuZrm`: original Mohu 1/2/3/4-key quick codes (`1 | 2 | 3 | 4`).
#[derive(Debug, Clone)]
pub struct FastPhraseTable {
    by_code: HashMap<String, Vec<FastPhraseEntry>>,
    prefix1_masks: [u32; 26],
    prefix3_masks: HashMap<[u8; 3], u32>,
    entry_count: usize,
    revision: u64,
    scheme: InputScheme,
}

impl Default for FastPhraseTable {
    fn default() -> Self {
        Self::empty()
    }
}

impl FastPhraseTable {
    pub fn empty() -> Self {
        Self::empty_for_scheme(InputScheme::Tiger)
    }

    pub fn empty_for_scheme(scheme: InputScheme) -> Self {
        Self {
            by_code: HashMap::new(),
            prefix1_masks: [0u32; 26],
            prefix3_masks: HashMap::new(),
            entry_count: 0,
            revision: 0,
            scheme,
        }
    }

    /// Built-in default Tiger table embedded from `data/fast_phrases.tsv` so packaged native
    /// builds and WASM always have fast phrases even when external TSV files are absent.
    pub fn builtin_default() -> Self {
        Self::from_tsv_for_scheme(BUILTIN_TIGER_FAST_PHRASES_TSV, InputScheme::Tiger)
    }

    /// Built-in Mohu ZRM 简快码 table embedded from `data/mohu_zrm_fast_phrases.tsv`.
    pub fn builtin_mohu_zrm() -> Self {
        Self::from_tsv_for_scheme(BUILTIN_MOHU_ZRM_FAST_PHRASES_TSV, InputScheme::MohuZrm)
    }

    pub fn builtin_for_scheme(scheme: InputScheme) -> Self {
        match scheme {
            InputScheme::Tiger => Self::builtin_default(),
            InputScheme::MohuZrm => Self::builtin_mohu_zrm(),
        }
    }

    pub fn from_tsv(raw: &str) -> Self {
        Self::from_tsv_for_scheme(raw, InputScheme::Tiger)
    }

    pub fn from_tsv_for_scheme(raw: &str, scheme: InputScheme) -> Self {
        let mut tbl = Self::empty_for_scheme(scheme);
        tbl.apply_overlay_tsv(raw);
        tbl
    }

    /// Overlay entries from a TSV string onto this table per-code:
    /// - Any code appearing in `raw` replaces that code's existing entries (in row order).
    /// - Writing `code<TAB>-` explicitly disables/removes that code from the table.
    /// - Leading UTF-8 BOM (`\u{feff}`) is stripped automatically.
    pub fn apply_overlay_tsv(&mut self, raw: &str) {
        let content = raw.strip_prefix('\u{feff}').unwrap_or(raw);
        let mut grouped: HashMap<String, Vec<FastPhraseEntry>> = HashMap::new();
        let mut disabled: HashSet<String> = HashSet::new();
        let mut seen: HashMap<String, HashSet<String>> = HashMap::new();

        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let mut parts = trimmed.split('\t');
            let Some(code_raw) = parts.next() else { continue };
            let Some(text_raw) = parts.next() else { continue };
            let code = code_raw.trim().to_ascii_lowercase();
            let text = text_raw.trim();
            let valid_len = match code.len() {
                1 | 3 | 4 => true,
                2 => self.allows_two_key(),
                _ => false,
            };
            if text.is_empty()
                || !valid_len
                || !code.bytes().all(|b| b.is_ascii_lowercase())
            {
                continue;
            }
            if text == "-" {
                disabled.insert(code.clone());
                grouped.remove(&code);
                seen.remove(&code);
                continue;
            }
            disabled.remove(&code);
            let default_pin = if code.len() == 1 { 2u8 } else { 1u8 };
            let pin_slot = parts
                .next()
                .and_then(|s| s.trim().parse::<u8>().ok())
                .filter(|&p| p >= 1)
                .unwrap_or(default_pin);

            let seen_set = seen.entry(code.clone()).or_default();
            if !seen_set.insert(text.to_string()) {
                continue;
            }
            grouped
                .entry(code)
                .or_default()
                .push(FastPhraseEntry { text: text.to_string(), pin_slot });
        }

        if grouped.is_empty() && disabled.is_empty() {
            return;
        }
        for code in disabled {
            self.by_code.remove(&code);
        }
        for (code, entries) in grouped {
            self.by_code.insert(code, entries);
        }
        self.rebuild_prefix_masks();
        self.entry_count = self.by_code.values().map(Vec::len).sum();
        self.revision = next_revision();
    }

    fn rebuild_prefix_masks(&mut self) {
        self.prefix1_masks = [0u32; 26];
        self.prefix3_masks.clear();
        for (code, entries) in &self.by_code {
            if entries.is_empty() {
                continue;
            }
            let b = code.as_bytes();
            if b.len() >= 2 && b[0].is_ascii_lowercase() && b[1].is_ascii_lowercase() {
                self.prefix1_masks[(b[0] - b'a') as usize] |= 1u32 << (b[1] - b'a');
            }
            if b.len() == 4 && b[..4].iter().all(|c| c.is_ascii_lowercase()) {
                *self.prefix3_masks.entry([b[0], b[1], b[2]]).or_insert(0) |= 1u32 << (b[3] - b'a');
            }
        }
    }

    /// Load base Tiger `fast_phrases.tsv` from `data_dir` (falling back to `builtin_default()`),
    /// then overlay `<user_dir>/fast_phrases.tsv` per-code if present.
    pub fn load_from_dir(data_dir: &Path, user_dir: Option<&Path>) -> Self {
        Self::load_from_dir_for_scheme(data_dir, user_dir, InputScheme::Tiger)
    }

    /// Load scheme-specific base fast phrases (`fast_phrases.tsv` for `Tiger`,
    /// `mohu_zrm_fast_phrases.tsv` for `MohuZrm`, falling back to embedded defaults),
    /// then overlay `<user_dir>/<filename>` per-code if present.
    pub fn load_from_dir_for_scheme(data_dir: &Path, user_dir: Option<&Path>, scheme: InputScheme) -> Self {
        let filename = match scheme {
            InputScheme::Tiger => "fast_phrases.tsv",
            InputScheme::MohuZrm => "mohu_zrm_fast_phrases.tsv",
        };
        let data_path = data_dir.join(filename);
        let mut table = if data_path.is_file() {
            fs::read_to_string(&data_path)
                .map(|raw| Self::from_tsv_for_scheme(&raw, scheme))
                .unwrap_or_else(|_| Self::builtin_for_scheme(scheme))
        } else {
            Self::builtin_for_scheme(scheme)
        };
        if let Some(udir) = user_dir.filter(|u| *u != data_dir) {
            let user_path = udir.join(filename);
            if user_path.is_file() {
                if let Ok(raw) = fs::read_to_string(&user_path) {
                    table.apply_overlay_tsv(&raw);
                }
            }
        }
        table
    }

    #[inline]
    pub fn scheme(&self) -> InputScheme {
        self.scheme
    }

    #[inline]
    pub fn allows_two_key(&self) -> bool {
        self.scheme == InputScheme::MohuZrm
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entry_count == 0
    }

    #[inline]
    pub fn entry_count(&self) -> usize {
        self.entry_count
    }

    #[inline]
    pub fn revision(&self) -> u64 {
        self.revision
    }

    #[inline]
    pub fn lookup(&self, code: &str) -> Option<&[FastPhraseEntry]> {
        self.by_code.get(code).map(Vec::as_slice)
    }

    /// Return a 26-bit lowercase ASCII mask of valid next keys from enabled fast phrases.
    /// - For `prefix.len() == 1`: covers the 2nd key of all enabled 2/3/4-key phrases.
    /// - For `prefix.len() == 3`: covers the 4th key of all enabled 4-key phrases.
    /// Disabled codes (`code<TAB>-`) are absent from `by_code` and never contribute bits.
    #[inline]
    pub fn valid_next_key_mask(&self, prefix: &[u8]) -> u32 {
        match prefix.len() {
            1 if prefix[0].is_ascii_lowercase() => self.prefix1_masks[(prefix[0] - b'a') as usize],
            3 if prefix.iter().all(|b| b.is_ascii_lowercase()) => {
                self.prefix3_masks.get(&[prefix[0], prefix[1], prefix[2]]).copied().unwrap_or(0)
            }
            _ => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_tsv_bom_dedup_overlay_and_disable() {
        let raw = "\u{feff}b\t如果\t1\nb\t希望\t2\nb\t如果\t2\nab\t不应加载二键\t1\nwsm\t为什么\t1\nyjuu\t也就是说\t1\nabcde\t不应加载五键\t1\n";
        let mut tbl = FastPhraseTable::from_tsv(raw);
        let rev1 = tbl.revision();
        assert!(rev1 > 0);
        assert_eq!(tbl.entry_count(), 4);
        assert_eq!(tbl.lookup("b").unwrap().len(), 2);
        assert_eq!(tbl.lookup("b").unwrap()[0], FastPhraseEntry { text: "如果".into(), pin_slot: 1 });
        assert_eq!(tbl.lookup("b").unwrap()[1], FastPhraseEntry { text: "希望".into(), pin_slot: 2 });
        assert!(tbl.lookup("ab").is_none());
        assert!(tbl.lookup("abcde").is_none());
        assert_eq!(tbl.lookup("wsm").unwrap()[0].text, "为什么");
        assert_eq!(tbl.lookup("yjuu").unwrap()[0].text, "也就是说");

        // Overlay replaces per-code and disables via `-` without wiping unrelated entries.
        tbl.apply_overlay_tsv("\u{feff}wsm\t为啥嘛\t1\nyjuu\t-\n");
        assert!(tbl.revision() > rev1);
        assert_eq!(tbl.lookup("b").unwrap().len(), 2, "unrelated 1-key entries preserved");
        assert_eq!(tbl.lookup("wsm").unwrap()[0].text, "为啥嘛");
        assert!(tbl.lookup("yjuu").is_none(), "`-` disables code");
        assert_eq!(tbl.entry_count(), 3);
    }

    #[test]
    fn mohu_zrm_table_allows_two_key_and_isolates_user_overlay() {
        let mut tbl = FastPhraseTable::from_tsv_for_scheme(
            "g\t感觉\t2\ncx\t才行\t1\ncx\t操作系统\t1\nnal\t哪里\t1\nmmqm\t莫名其妙\t2\nabcde\t忽略\t1\n",
            InputScheme::MohuZrm,
        );
        assert!(tbl.allows_two_key());
        assert_eq!(tbl.lookup("g").unwrap()[0], FastPhraseEntry { text: "感觉".into(), pin_slot: 2 });
        assert_eq!(tbl.lookup("cx").unwrap().len(), 2);
        assert_eq!(tbl.lookup("cx").unwrap()[1].text, "操作系统");
        assert_eq!(tbl.lookup("nal").unwrap()[0].text, "哪里");
        assert_eq!(tbl.lookup("mmqm").unwrap()[0], FastPhraseEntry { text: "莫名其妙".into(), pin_slot: 2 });
        assert!(tbl.lookup("abcde").is_none());

        tbl.apply_overlay_tsv("cx\t自定义系统\t1\nmmqm\t-\n");
        assert_eq!(tbl.lookup("cx").unwrap().len(), 1);
        assert_eq!(tbl.lookup("cx").unwrap()[0].text, "自定义系统");
        assert!(tbl.lookup("mmqm").is_none());

        let builtin_mohu = FastPhraseTable::builtin_mohu_zrm();
        assert!(builtin_mohu.allows_two_key());
        assert!(builtin_mohu.entry_count() > 5000);
        assert!(builtin_mohu.lookup("b").is_none(), "Tiger 1-key b->如果 must not exist in Mohu builtin");
        assert_eq!(builtin_mohu.lookup("g").unwrap()[0].text, "感觉");
        assert_eq!(builtin_mohu.lookup("cx").unwrap()[1].text, "操作系统");
    }

    #[test]
    fn valid_next_key_mask_respects_enabled_codes_and_disables() {
        let mut tbl = FastPhraseTable::from_tsv_for_scheme(
            "n\t你\t2\nnw\t内外\t1\nnab\t三码\t1\nabcd\t四码\t1\nxyzq\t-\n",
            InputScheme::MohuZrm,
        );
        let bit = |ch: u8| 1u32 << (ch - b'a');
        assert_eq!(tbl.valid_next_key_mask(b"n"), bit(b'w') | bit(b'a'));
        assert_eq!(tbl.valid_next_key_mask(b"a"), bit(b'b'));
        assert_eq!(tbl.valid_next_key_mask(b"abc"), bit(b'd'));
        assert_eq!(tbl.valid_next_key_mask(b"xyz"), 0, "pure disable entry must not add mask bits");
        assert_eq!(tbl.valid_next_key_mask(b"ab"), 0);
        assert_eq!(tbl.valid_next_key_mask(b"abcd"), 0);
        assert_eq!(tbl.valid_next_key_mask(b""), 0);

        // Disabling `nw` removes its bit while preserving `nab`'s 2nd-key `a` bit.
        tbl.apply_overlay_tsv("nw\t-\nabcd\t-\n");
        assert_eq!(tbl.valid_next_key_mask(b"n"), bit(b'a'));
        assert_eq!(tbl.valid_next_key_mask(b"abc"), 0);
    }
}
