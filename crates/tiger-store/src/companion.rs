use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use tiger_types::CustomPhraseEntry;

use crate::{PinyinCandidate, RootEntry, SymbolCandidate};

#[derive(Debug, Clone)]
struct PinyinRecord {
    pinyin: String,
    text: String,
    weight: u64,
    tone_pinyin: String,
    char_len: u16,
}

#[derive(Debug, Clone)]
struct QuickSymbolRecord {
    trigger: String,
    surface: String,
    label: String,
    sort_order: i32,
}

#[derive(Debug, Clone)]
pub struct CompanionAssets {
    roots: HashMap<char, RootEntry>,
    pinyin_entries: Vec<PinyinRecord>,
    single_char_by_syl: HashMap<String, Vec<u32>>,
    valid_syllables: HashSet<String>,
    abbr_index: HashMap<String, Vec<u32>>,
    quick_symbols: Vec<QuickSymbolRecord>,
}

impl CompanionAssets {
    pub fn empty() -> Self {
        Self {
            roots: HashMap::new(),
            pinyin_entries: Vec::new(),
            single_char_by_syl: HashMap::new(),
            valid_syllables: builtin_pinyin_syllables(),
            abbr_index: HashMap::new(),
            quick_symbols: default_quick_symbols(),
        }
    }

    pub fn load_from_dir(data_dir: &Path) -> Self {
        let read_opt = |name: &str| fs::read_to_string(data_dir.join(name)).unwrap_or_default();
        Self::from_strs(&read_opt("tiger_roots.tsv"), &read_opt("quick_symbols.tsv"), &read_opt("pinyin_lookup.tsv"))
    }

    pub fn from_strs(roots_tsv: &str, quick_symbols_tsv: &str, pinyin_tsv: &str) -> Self {
        let roots = if roots_tsv.is_empty() { HashMap::new() } else { parse_tiger_roots(roots_tsv) };
        let parsed_syms = if quick_symbols_tsv.is_empty() { Vec::new() } else { parse_quick_symbols(quick_symbols_tsv) };
        let quick_symbols = if parsed_syms.is_empty() { default_quick_symbols() } else { parsed_syms };

        let mut pinyin_entries = if pinyin_tsv.is_empty() { Vec::new() } else { parse_pinyin_lookup(pinyin_tsv) };
        pinyin_entries.sort_by(|a, b| a.pinyin.cmp(&b.pinyin).then_with(|| b.weight.cmp(&a.weight)));

        let mut valid_syllables = builtin_pinyin_syllables();
        let mut single_char_by_syl: HashMap<String, Vec<u32>> = HashMap::new();
        for (idx, rec) in pinyin_entries.iter().enumerate() {
            if rec.char_len == 1 {
                if rec.pinyin.len() >= 2 || matches!(rec.pinyin.as_str(), "a" | "e" | "o") {
                    valid_syllables.insert(rec.pinyin.clone());
                }
                single_char_by_syl.entry(rec.pinyin.clone()).or_default().push(idx as u32);
            }
        }

        let mut abbr_index: HashMap<String, Vec<u32>> = HashMap::new();
        for (idx, rec) in pinyin_entries.iter().enumerate() {
            if rec.char_len >= 2 {
                if let Some(abbr) = compute_phrase_abbreviation(rec, &valid_syllables).filter(|a| a.len() >= 2) {
                    abbr_index.entry(abbr).or_default().push(idx as u32);
                }
            }
        }
        for indices in abbr_index.values_mut() {
            indices.sort_by(|&a, &b| pinyin_entries[b as usize].weight.cmp(&pinyin_entries[a as usize].weight));
        }

        Self { roots, pinyin_entries, single_char_by_syl, valid_syllables, abbr_index, quick_symbols }
    }

    pub fn pinyin_entry_count(&self) -> usize { self.pinyin_entries.len() }
    pub fn quick_symbol_count(&self) -> usize { self.quick_symbols.len() }
    pub fn root_info(&self, ch: char) -> Option<&RootEntry> { self.roots.get(&ch) }
    pub fn expand_macros(template: &str) -> String { expand_macros_now(template) }

    pub fn format_tiger_annotation(&self, text: &str) -> String {
        let chars: Vec<char> = text.chars().collect();
        if chars.is_empty() { return String::new(); }
        if chars.len() == 1 {
            let Some(info) = self.roots.get(&chars[0]) else { return String::new() };
            let code_part = format_code_pair(&info.short_code, &info.full_code);
            let py = info.tone_pinyin.split_whitespace().next().unwrap_or("");
            let parts: Vec<&str> = [py, &code_part, &info.annotated_split]
                .into_iter()
                .filter(|s| !s.is_empty())
                .collect();
            return parts.join(" · ");
        }

        let mut per_char = Vec::with_capacity(chars.len().min(4) + 1);
        let mut any_found = false;
        for &ch in chars.iter().take(4) {
            if let Some(info) = self.roots.get(&ch) {
                any_found = true;
                let code_part = format_code_pair(&info.short_code, &info.full_code);
                let split = truncate_split_tokens(&info.annotated_split, 3);
                per_char.push(if split.is_empty() { format!("{ch}[{code_part}]") } else { format!("{ch}[{code_part}: {split}]") });
            } else if is_cjk_char(ch) {
                per_char.push(ch.to_string());
            }
        }
        if !any_found { return String::new(); }
        if chars.len() > 4 { per_char.push("…".to_string()); }
        per_char.join(" · ")
    }

    pub fn lookup_pinyin(&self, query: &str, limit: usize) -> Vec<PinyinCandidate> {
        if limit == 0 { return Vec::new(); }
        let mut raw_clean = String::with_capacity(query.len());
        for ch in query.chars() {
            if ch.is_ascii_alphabetic() {
                raw_clean.push(ch.to_ascii_lowercase());
            } else if matches!(ch, 'ü' | 'Ü') {
                raw_clean.push('v');
            } else if ch == '\'' && !raw_clean.is_empty() && !raw_clean.ends_with('\'') {
                raw_clean.push('\'');
            }
        }
        let raw_clean = raw_clean.trim_matches('\'');
        if raw_clean.is_empty() { return Vec::new(); }
        let explicit_parts: Vec<&str> = if raw_clean.contains('\'') {
            raw_clean.split('\'').filter(|s| !s.is_empty()).collect()
        } else {
            Vec::new()
        };
        let clean: String = raw_clean.chars().filter(|&c| c != '\'').collect();
        if clean.is_empty() { return Vec::new(); }

        let mut results: Vec<PinyinCandidate> = Vec::with_capacity(limit.min(32));
        let mut seen: HashSet<String> = HashSet::with_capacity(limit.min(32) * 2);
        let push_rec = |rec: &PinyinRecord, res: &mut Vec<PinyinCandidate>, seen: &mut HashSet<String>| {
            if res.len() < limit && seen.insert(rec.text.clone()) {
                res.push(self.to_pinyin_candidate(rec));
            }
        };

        let exact_start = self.pinyin_entries.partition_point(|e| e.pinyin.as_str() < clean.as_str());
        let exact_end = self.pinyin_entries[exact_start..].partition_point(|e| e.pinyin.as_str() == clean.as_str()) + exact_start;
        let exact_slice = &self.pinyin_entries[exact_start..exact_end];

        if !explicit_parts.is_empty() {
            let expected = explicit_parts.len() as u16;
            for rec in exact_slice.iter().filter(|r| r.char_len == expected) {
                push_rec(rec, &mut results, &mut seen);
                if results.len() >= limit { return results; }
            }
        }
        for rec in exact_slice {
            push_rec(rec, &mut results, &mut seen);
            if results.len() >= limit { return results; }
        }

        let mut prefix_indices: Vec<usize> = self.pinyin_entries[exact_end..]
            .iter()
            .take_while(|rec| rec.pinyin.starts_with(&clean))
            .enumerate()
            .map(|(off, _)| exact_end + off)
            .collect();
        prefix_indices.sort_by(|&a, &b| self.pinyin_entries[b].weight.cmp(&self.pinyin_entries[a].weight));
        for idx in prefix_indices {
            push_rec(&self.pinyin_entries[idx], &mut results, &mut seen);
            if results.len() >= limit { return results; }
        }

        if exact_slice.len() < 3 && results.len() < limit {
            let segmented = if (2..=4).contains(&explicit_parts.len())
                && explicit_parts.iter().all(|p| self.valid_syllables.contains(*p))
            {
                Some(explicit_parts.iter().map(|s| (*s).to_string()).collect())
            } else {
                segment_pinyin(&clean, &self.valid_syllables).filter(|s| (2..=4).contains(&s.len()))
            };
            if let Some(syls) = segmented {
                if let Some(composed) = self.synthesize_composed_candidate(&syls, &clean) {
                    if seen.insert(composed.text.clone()) {
                        results.push(composed);
                    }
                }
                if let Some(first_indices) = self.single_char_by_syl.get(&syls[0]) {
                    for &idx in first_indices.iter().take(6) {
                        if results.len() >= limit { break; }
                        push_rec(&self.pinyin_entries[idx as usize], &mut results, &mut seen);
                    }
                }
            }
        }

        if results.len() < limit && clean.len() >= 2 && explicit_parts.is_empty() {
            if let Some(abbr_hits) = self.abbr_index.get(&clean) {
                for &idx in abbr_hits {
                    if results.len() >= limit { break; }
                    push_rec(&self.pinyin_entries[idx as usize], &mut results, &mut seen);
                }
            }
        }
        results
    }

    pub fn lookup_symbols(&self, trigger_prefix: &str, custom: &[CustomPhraseEntry], limit: usize) -> Vec<SymbolCandidate> {
        if limit == 0 || trigger_prefix.is_empty() { return Vec::new(); }
        let mut out: Vec<SymbolCandidate> = Vec::with_capacity(limit.min(32));
        let mut seen: HashSet<(String, String)> = HashSet::new();

        let (mut c_exact, mut c_prefix) = (Vec::new(), Vec::new());
        for e in custom.iter().filter(|e| e.enabled && (e.code.starts_with(';') || e.code.starts_with('/'))) {
            if e.code == trigger_prefix { c_exact.push(e); } else if e.code.starts_with(trigger_prefix) { c_prefix.push(e); }
        }
        c_exact.sort_by(|a, b| a.sort_order.cmp(&b.sort_order).then_with(|| a.id.cmp(&b.id)));
        c_prefix.sort_by(|a, b| a.sort_order.cmp(&b.sort_order).then_with(|| a.code.cmp(&b.code)).then_with(|| a.id.cmp(&b.id)));

        for e in c_exact.into_iter().chain(c_prefix) {
            if out.len() >= limit { return out; }
            let surface = expand_macros_now(&e.content);
            if seen.insert((e.code.clone(), surface.clone())) {
                let label = if e.comment.is_empty() { format!("自定义 {}", e.code) } else { e.comment.clone() };
                out.push(SymbolCandidate { trigger: e.code.clone(), surface, label, is_custom: true });
            }
        }

        let (mut b_exact, mut b_prefix) = (Vec::new(), Vec::new());
        for (idx, sym) in self.quick_symbols.iter().enumerate() {
            if sym.trigger == trigger_prefix { b_exact.push((idx, sym)); } else if sym.trigger.starts_with(trigger_prefix) { b_prefix.push((idx, sym)); }
        }
        b_exact.sort_by(|a, b| a.1.sort_order.cmp(&b.1.sort_order).then_with(|| a.0.cmp(&b.0)));
        b_prefix.sort_by(|a, b| a.1.sort_order.cmp(&b.1.sort_order).then_with(|| a.0.cmp(&b.0)));

        for (_, sym) in b_exact.into_iter().chain(b_prefix) {
            if out.len() >= limit { return out; }
            let surface = expand_macros_now(&sym.surface);
            if seen.insert((sym.trigger.clone(), surface.clone())) {
                out.push(SymbolCandidate { trigger: sym.trigger.clone(), surface, label: sym.label.clone(), is_custom: false });
            }
        }
        out
    }

    fn to_pinyin_candidate(&self, rec: &PinyinRecord) -> PinyinCandidate {
        PinyinCandidate {
            text: rec.text.clone(),
            pinyin: rec.pinyin.clone(),
            tone_pinyin: rec.tone_pinyin.clone(),
            weight: rec.weight,
            tiger_hint: self.format_tiger_annotation(&rec.text),
        }
    }

    fn synthesize_composed_candidate(&self, syls: &[String], clean_pinyin: &str) -> Option<PinyinCandidate> {
        let mut composed_text = String::new();
        let mut composed_tones = Vec::with_capacity(syls.len());
        let mut min_weight = u64::MAX;

        for (pos, syl) in syls.iter().enumerate() {
            let candidates = self.single_char_by_syl.get(syl)?;
            if candidates.is_empty() { return None; }
            let chosen_idx = candidates
                .iter()
                .copied()
                .find(|&idx| {
                    let rec = &self.pinyin_entries[idx as usize];
                    primary_toneless_reading(&rec.tone_pinyin).is_some_and(|p| p == syl.as_str())
                        && !(pos > 0 && is_modal_particle(&rec.text))
                })
                .or_else(|| candidates.iter().copied().find(|&idx| !(pos > 0 && is_modal_particle(&self.pinyin_entries[idx as usize].text))))
                .unwrap_or(candidates[0]);

            let rec = &self.pinyin_entries[chosen_idx as usize];
            composed_text.push_str(&rec.text);
            composed_tones.push(rec.tone_pinyin.split_whitespace().next().unwrap_or(&rec.pinyin).to_string());
            min_weight = min_weight.min(rec.weight);
        }

        let tiger_hint = self.format_tiger_annotation(&composed_text);
        Some(PinyinCandidate {
            text: composed_text,
            pinyin: clean_pinyin.to_string(),
            tone_pinyin: composed_tones.join(" "),
            weight: (min_weight / 2).max(1),
            tiger_hint,
        })
    }
}

fn format_code_pair(short_code: &str, full_code: &str) -> String {
    if short_code.is_empty() || short_code == full_code {
        full_code.to_string()
    } else if full_code.is_empty() {
        short_code.to_string()
    } else {
        format!("{short_code}/{full_code}")
    }
}

fn truncate_split_tokens(annotated_split: &str, max_tokens: usize) -> String {
    let tokens: Vec<&str> = annotated_split.split_whitespace().collect();
    if tokens.len() <= max_tokens { annotated_split.to_string() } else { format!("{}…", tokens[..max_tokens].join(" ")) }
}

fn is_modal_particle(text: &str) -> bool {
    matches!(text, "吗" | "嘛" | "呢" | "吧" | "啊" | "呀" | "啦" | "哦" | "呗")
}

pub(crate) fn is_cjk_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{3007}' | '\u{3400}'..='\u{4DBF}' | '\u{4E00}'..='\u{9FFF}' | '\u{F900}'..='\u{FAFF}'
            | '\u{20000}'..='\u{2CEAF}' | '\u{2CEB0}'..='\u{2EBEF}' | '\u{2EBF0}'..='\u{2EE5F}'
            | '\u{2F800}'..='\u{2FA1F}' | '\u{30000}'..='\u{323AF}'
    )
}

fn strip_tone_char(ch: char) -> Option<char> {
    match ch {
        'a'..='z' => Some(ch),
        'A'..='Z' => Some(ch.to_ascii_lowercase()),
        'ā' | 'á' | 'ǎ' | 'à' => Some('a'),
        'ē' | 'é' | 'ě' | 'è' | 'ê' => Some('e'),
        'ī' | 'í' | 'ǐ' | 'ì' => Some('i'),
        'ō' | 'ó' | 'ǒ' | 'ò' => Some('o'),
        'ū' | 'ú' | 'ǔ' | 'ù' => Some('u'),
        'ǖ' | 'ǘ' | 'ǚ' | 'ǜ' | 'ü' => Some('v'),
        'ń' | 'ň' | 'ǹ' => Some('n'),
        'ḿ' => Some('m'),
        _ => None,
    }
}

fn primary_toneless_reading(tone_pinyin: &str) -> Option<String> {
    let out: String = tone_pinyin.split_whitespace().next()?.chars().filter_map(strip_tone_char).collect();
    (!out.is_empty()).then_some(out)
}

fn compute_phrase_abbreviation(rec: &PinyinRecord, valid_syllables: &HashSet<String>) -> Option<String> {
    let tone_parts: Vec<&str> = rec.tone_pinyin.split_whitespace().collect();
    if tone_parts.len() == rec.char_len as usize {
        if let Some(abbr) = tone_parts.iter().map(|p| p.chars().next().and_then(strip_tone_char)).collect::<Option<String>>() {
            if rec.pinyin.starts_with(abbr.chars().next().unwrap_or('\0')) {
                return Some(abbr);
            }
        }
    }
    let syls = segment_pinyin(&rec.pinyin, valid_syllables)?;
    (syls.len() >= 2).then(|| syls.into_iter().map(|s| s.chars().next()).collect())?
}

fn segment_pinyin(s: &str, valid_syllables: &HashSet<String>) -> Option<Vec<String>> {
    if s.is_empty() || !s.is_ascii() { return None; }
    let (mut out, mut failed_mask) = (Vec::with_capacity(4), 0u64);
    segment_backtrack(s, 0, valid_syllables, &mut out, &mut failed_mask)
        .then(|| out.into_iter().map(str::to_string).collect())
}

fn segment_backtrack<'a>(s: &'a str, pos: usize, valid: &HashSet<String>, out: &mut Vec<&'a str>, failed: &mut u64) -> bool {
    if pos == s.len() { return true; }
    if pos < 64 && (*failed & (1u64 << pos)) != 0 { return false; }
    for len in (1..=(s.len() - pos).min(6)).rev() {
        let cand = &s[pos..pos + len];
        if (len > 1 || matches!(cand, "a" | "e" | "o")) && valid.contains(cand) {
            out.push(cand);
            if segment_backtrack(s, pos + len, valid, out, failed) { return true; }
            out.pop();
        }
    }
    if pos < 64 { *failed |= 1u64 << pos; }
    false
}

fn tsv_rows(raw: &str) -> impl Iterator<Item = &str> {
    raw.lines()
        .map(|l| l.trim_start_matches('\u{feff}').trim_end_matches(&['\r', '\n'][..]))
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
}

fn parse_tiger_roots(raw: &str) -> HashMap<char, RootEntry> {
    let mut map = HashMap::with_capacity(108_000);
    for line in tsv_rows(raw) {
        let mut cols = line.split('\t');
        let Some(ch_str) = cols.next() else { continue };
        let mut chars = ch_str.chars();
        let (Some(ch), None) = (chars.next(), chars.next()) else { continue };
        map.entry(ch).or_insert(RootEntry {
            full_code: cols.next().unwrap_or("").trim().to_string(),
            short_code: cols.next().unwrap_or("").trim().to_string(),
            annotated_split: cols.next().unwrap_or("").trim().to_string(),
            tone_pinyin: cols.next().unwrap_or("").trim().to_string(),
        });
    }
    map
}

fn parse_pinyin_lookup(raw: &str) -> Vec<PinyinRecord> {
    let mut entries = Vec::with_capacity(100_000);
    for line in tsv_rows(raw) {
        let mut cols = line.split('\t');
        let (Some(py_raw), Some(text_raw)) = (cols.next(), cols.next()) else { continue };
        let (pinyin, text) = (py_raw.trim().to_ascii_lowercase(), text_raw.trim().trim_start_matches('\u{feff}').to_string());
        if pinyin.is_empty() || text.is_empty() { continue; }
        let weight = cols.next().and_then(|w| w.trim().parse::<u64>().ok()).unwrap_or(0);
        let tone_pinyin = cols.next().unwrap_or("").trim().to_string();
        let char_len = text.chars().count().min(u16::MAX as usize) as u16;
        entries.push(PinyinRecord { pinyin, text, weight, tone_pinyin, char_len });
    }
    entries
}

fn parse_quick_symbols(raw: &str) -> Vec<QuickSymbolRecord> {
    let mut list = Vec::with_capacity(720);
    for line in tsv_rows(raw) {
        let mut cols = line.split('\t');
        let (Some(trig), Some(surf)) = (cols.next(), cols.next()) else { continue };
        let (trigger, surface) = (trig.trim().to_string(), surf.trim_start_matches('\u{feff}').to_string());
        if trigger.is_empty() || surface.is_empty() { continue; }
        let label = cols.next().unwrap_or("").trim().to_string();
        let sort_order = cols.next().and_then(|s| s.trim().parse::<i32>().ok()).unwrap_or(10);
        list.push(QuickSymbolRecord { trigger, surface, label, sort_order });
    }
    list
}

fn default_quick_symbols() -> Vec<QuickSymbolRecord> {
    [
        ("/rq", "{DATE_ISO}", "当前日期 (YYYY-MM-DD)", 1), ("/rq", "{DATE_CN}", "中文日期 (YYYY年MM月DD日)", 2),
        ("/rq", "{DATE_COMPACT}", "紧凑日期 (YYYYMMDD)", 3), ("/sj", "{TIME_HM}", "当前时间 (HH:MM)", 1),
        ("/sj", "{TIME_HMS}", "精确时间 (HH:MM:SS)", 2), ("/dt", "{DATETIME_ISO}", "日期时间", 1),
        ("/xq", "{WEEKDAY_CN}", "当前星期 (星期X)", 1), ("/xq", "{WEEKDAY_ZHOU}", "当前周几 (周X)", 2),
        (";a", "！", "虎码快符 ;a", 2), (";b", "》", "虎码快符 ;b", 3), (";c", "】", "虎码快符 ;c", 4),
        (";d", "、", "虎码快符 ;d", 5), (";e", "（", "虎码快符 ;e", 6), (";f", "“", "虎码快符 ;f", 7),
        (";g", "”", "虎码快符 ;g", 8), (";h", "『", "虎码快符 ;h", 9), (";i", "——", "虎码快符 ;i", 10),
        (";j", "』", "虎码快符 ;j", 11), (";k", "￥", "虎码快符 ;k", 12), (";l", "%", "虎码快符 ;l", 13),
        (";m", "」", "虎码快符 ;m", 14), (";n", "「", "虎码快符 ;n", 15), (";o", "〖", "虎码快符 ;o", 16),
        (";p", "〗", "虎码快符 ;p", 17), (";q", "：“", "虎码快符 ;q", 18), (";r", "）", "虎码快符 ;r", 19),
        (";s", "……", "虎码快符 ;s", 20), (";t", "→", "虎码快符 ;t", 21), (";u", "~", "虎码快符 ;u", 22),
        (";v", "《", "虎码快符 ;v", 23), (";w", "？", "虎码快符 ;w", 24), (";x", "【", "虎码快符 ;x", 25),
        (";y", "·", "虎码快符 ;y", 26), (";z", "|", "虎码快符 ;z", 27), (";;", "：", "双击分号快符", 1),
        (";", "：", "分号快符 (空格直出)", 1), ("/dui", "✅", "符号 /dui", 10), ("/cuo", "❌", "符号 /cuo", 10),
        ("/pi", "π", "符号 /pi", 10),
    ]
    .into_iter()
    .map(|(t, s, l, o)| QuickSymbolRecord { trigger: t.to_string(), surface: s.to_string(), label: l.to_string(), sort_order: o })
    .collect()
}

fn builtin_pinyin_syllables() -> HashSet<String> {
    "a ai an ang ao ba bai ban bang bao bei ben beng bi bian biao bie bin bing bo bu ca cai can cang cao \
     ce cen ceng cha chai chan chang chao che chen cheng chi chong chou chu chua chuai chuan chuang chui chun chuo ci \
     cong cou cu cuan cui cun cuo da dai dan dang dao de dei den deng di dia dian diao die ding diu dong dou \
     du duan dui dun duo e ei en eng er fa fan fang fei fen feng fiao fo fou fu ga gai gan gang gao ge \
     gei gen geng gong gou gu gua guai guan guang gui gun guo ha hai han hang hao he hei hen heng hong hou hu \
     hua huai huan huang hui hun huo ji jia jian jiang jiao jie jin jing jiong jiu ju juan jue jun ka kai kan \
     kang kao ke kei ken keng kong kou ku kua kuai kuan kuang kui kun kuo la lai lan lang lao le lei leng li \
     lia lian liang liao lie lin ling liu lo long lou lu luan lue lun luo lv lve ma mai man mang mao me mei \
     men meng mi mian miao mie min ming miu mo mou mu na nai nan nang nao ne nei nen neng ni nian niang niao \
     nie nin ning niu nong nou nu nuan nue nuo nv nve o ou pa pai pan pang pao pei pen peng pi pian piao pie \
     pin ping po pou pu qi qia qian qiang qiao qie qin qing qiong qiu qu quan que qun ran rang rao re ren \
     reng ri rong rou ru rua ruan rui run ruo sa sai san sang sao se sen seng sha shai shan shang shao she shei \
     shen sheng shi shou shu shua shuai shuan shuang shui shun shuo si song sou su suan sui sun suo ta tai tan tang \
     tao te tei teng ti tian tiao tie ting tong tou tu tuan tui tun tuo wa wai wan wang wei wen weng wo wu \
     xi xia xian xiang xiao xie xin xing xiong xiu xu xuan xue xun ya yan yang yao ye yi yin ying yo yong you \
     yu yuan yue yun za zai zan zang zao ze zei zen zeng zha zhai zhan zhang zhao zhe zhei zhen zheng zhi zhong \
     zhou zhu zhua zhuai zhuan zhuang zhui zhun zhuo zi zong zou zu zuan zui zun zuo"
        .split_whitespace()
        .map(str::to_string)
        .collect()
}

pub(crate) fn expand_macros_now(template: &str) -> String {
    if !template.contains('{') { template.to_string() } else { expand_macros_at(template, crate::now_unix_secs() as i64) }
}

pub(crate) fn expand_macros_at(template: &str, unix_secs: i64) -> String {
    if !template.contains('{') { return template.to_string(); }
    let local_secs = unix_secs + 8 * 3600;
    let (days, rem) = (local_secs.div_euclid(86_400), local_secs.rem_euclid(86_400) as u32);
    let (hour, minute, second) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    let (year, month, day) = civil_from_days(days);
    let wd = ["一", "二", "三", "四", "五", "六", "日"][(days + 3).rem_euclid(7) as usize];

    let mut out = template.to_string();
    for (pat, val) in [
        ("{DATE_ISO}", format!("{year:04}-{month:02}-{day:02}")),
        ("{DATE_CN}", format!("{year:04}年{month:02}月{day:02}日")),
        ("{DATE_COMPACT}", format!("{year:04}{month:02}{day:02}")),
        ("{TIME_HM}", format!("{hour:02}:{minute:02}")),
        ("{TIME_HMS}", format!("{hour:02}:{minute:02}:{second:02}")),
        ("{DATETIME_ISO}", format!("{year:04}-{month:02}-{day:02} {hour:02}:{minute:02}")),
        ("{WEEKDAY_CN}", format!("星期{wd}")),
        ("{WEEKDAY_ZHOU}", format!("周{wd}")),
    ] {
        if out.contains(pat) { out = out.replace(pat, &val); }
    }
    out
}

fn civil_from_days(days_since_unix_epoch: i64) -> (i32, u32, u32) {
    let z = days_since_unix_epoch + 719_468;
    let era = (if z >= 0 { z } else { z - 146_096 }) / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    ((y + i64::from(m <= 2)) as i32, m as u32, d as u32)
}
