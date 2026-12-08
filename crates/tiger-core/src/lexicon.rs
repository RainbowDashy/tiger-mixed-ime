use std::sync::OnceLock;
use crate::compiled::{Fixed, Table, read_le_u24, write_le_u24};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct EnEntry {
    pub lower: String,
    pub surface: String,
    pub log_prob: f64,
    pub is_tech: bool,
}

#[derive(Debug, Clone, Default)]
struct TrieNode {
    children: [u32; 26],
    entry_idx: Option<u32>,
    subtree_words: u32,
}

const LEXICON_BLOCK: usize = 8;
type LexiconBlock = OnceLock<Vec<Option<EnEntry>>>;

struct MappedLexicon {
    entries: Table,
    strings: Table,
    prefix2: OnceLock<Box<[u32; 677]>>,
    blocks: OnceLock<Box<[LexiconBlock]>>,
}

pub struct EnglishLexicon {
    mapped: Option<MappedLexicon>,
    pub(crate) entries: Vec<EnEntry>,
    exact_map: HashMap<String, u32>,
    trie: Vec<TrieNode>,
}

pub(crate) fn parse_en_tsv(
    content: &str,
    default_is_tech: bool,
) -> (Vec<EnEntry>, HashMap<String, u32>) {
    let mut entries: Vec<EnEntry> = Vec::new();
    let mut exact_map: HashMap<String, u32> = HashMap::new();
    for raw_line in content.lines() {
        let line = raw_line.trim_end_matches('\r').trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split('\t');
        let (Some(p0), Some(p1), Some(p2)) = (parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        let lower = p0.trim().to_ascii_lowercase();
        let surface = p1.trim();
        if lower.is_empty() || lower == "lower_key" || surface.is_empty() {
            continue;
        }
        let Ok(log_prob) = p2.trim().parse::<f64>() else {
            continue;
        };
        if !log_prob.is_finite() {
            continue;
        }
        let is_tech = match parts.next().map(str::trim).filter(|s| !s.is_empty()) {
            Some(s) if default_is_tech => !matches!(s, "0" | "false" | "FALSE" | "no" | "NO"),
            Some(s) => matches!(s, "1" | "true" | "True" | "TRUE" | "yes" | "tech"),
            None => default_is_tech,
        };
        if let Some(&idx) = exact_map.get(&lower) {
            let cur = &mut entries[idx as usize];
            if log_prob > cur.log_prob {
                cur.log_prob = log_prob;
                cur.surface = surface.to_string();
                cur.is_tech = if default_is_tech { is_tech } else { cur.is_tech | is_tech };
            }
        } else {
            let idx = entries.len() as u32;
            entries.push(EnEntry {
                lower: lower.clone(),
                surface: surface.to_string(),
                log_prob,
                is_tech,
            });
            exact_map.insert(lower, idx);
        }
    }
    (entries, exact_map)
}

impl EnglishLexicon {
    pub fn from_tsv(content: &str) -> Self {
        let (entries, exact_map) = parse_en_tsv(content, false);
        Self::build_indices(entries, exact_map)
    }

    pub fn minimal_fallback() -> Self {
        const FALLBACK_TSV: &str = concat!(
            "go\tgo\t-5.8\t1\npr\tpr\t-6.8\t1\nid\tid\t-6.5\t1\nos\tos\t-7.2\t1\ndb\tdb\t-7.0\t1\n",
            "ui\tui\t-7.0\t1\nai\tai\t-6.4\t1\nci\tci\t-7.2\t1\ngit\tgit\t-7.4\t1\napi\tapi\t-7.1\t1\n",
            "rpc\trpc\t-7.8\t1\ncli\tcli\t-7.8\t1\nsql\tsql\t-7.5\t1\nssh\tssh\t-7.8\t1\ncpu\tcpu\t-7.4\t1\n",
            "gpu\tgpu\t-7.3\t1\nurl\turl\t-7.3\t1\nweb\tweb\t-6.8\t1\napp\tapp\t-6.6\t1\nbug\tbug\t-7.2\t1\n",
            "log\tlog\t-7.1\t1\nenv\tenv\t-7.8\t1\nrust\trust\t-7.6\t1\ncode\tcode\t-6.6\t1\nhttp\thttp\t-7.2\t1\n",
            "json\tjson\t-7.3\t1\nyaml\tyaml\t-7.8\t1\ntest\ttest\t-6.5\t1\nmain\tmain\t-6.4\t1\nnode\tnode\t-7.2\t1\n",
            "repo\trepo\t-7.6\t1\nsync\tsync\t-7.5\t1\npush\tpush\t-7.2\t1\npull\tpull\t-7.2\t1\ndiff\tdiff\t-7.6\t1\n",
            "lint\tlint\t-8.0\t1\nmock\tmock\t-7.9\t1\ntype\ttype\t-6.3\t1\ntime\ttime\t-5.6\t0\nwork\twork\t-5.8\t0\n",
            "user\tuser\t-6.5\t1\nopen\topen\t-6.2\t0\ndata\tdata\t-6.2\t1\nfile\tfile\t-6.4\t1\nline\tline\t-6.3\t0\n",
            "build\tbuild\t-6.8\t1\nmerge\tmerge\t-7.3\t1\ndebug\tdebug\t-7.4\t1\nasync\tasync\t-7.6\t1\nawait\tawait\t-7.8\t1\n",
            "token\ttoken\t-7.2\t1\nmodel\tmodel\t-6.6\t1\ncache\tcache\t-7.4\t1\nquery\tquery\t-7.1\t1\nindex\tindex\t-7.0\t1\n",
            "linux\tLinux\t-7.3\t1\nreact\tReact\t-7.5\t1\ntokio\ttokio\t-8.2\t1\nserde\tserde\t-8.3\t1\nreview\treview\t-6.9\t1\n",
            "github\tGitHub\t-7.2\t1\ndocker\tDocker\t-7.5\t1\nserver\tserver\t-6.7\t1\nclient\tclient\t-6.8\t1\ncommit\tcommit\t-7.1\t1\n",
            "branch\tbranch\t-7.2\t1\nconfig\tconfig\t-7.1\t1\npython\tPython\t-7.2\t1\ngolang\tGolang\t-7.8\t1\nschema\tschema\t-7.6\t1\n",
            "deploy\tdeploy\t-7.4\t1\nstatus\tstatus\t-6.7\t1\nupdate\tupdate\t-6.5\t1\nsystem\tsystem\t-6.0\t1\nmemory\tmemory\t-6.8\t1\n",
            "thread\tthread\t-7.3\t1\nservice\tservice\t-6.5\t1\nrequest\trequest\t-6.7\t1\nrelease\trelease\t-6.8\t1\npackage\tpackage\t-7.0\t1\n",
            "feature\tfeature\t-6.8\t1\nversion\tversion\t-6.5\t1\nbackend\tbackend\t-7.4\t1\nfrontend\tfrontend\t-7.5\t1\ndatabase\tdatabase\t-6.9\t1\n",
            "function\tfunction\t-6.6\t1\nrefactor\trefactor\t-7.8\t1\nmarkdown\tMarkdown\t-7.6\t1\ntypescript\tTypeScript\t-7.5\t1\n",
            "javascript\tJavaScript\t-7.3\t1\nkubernetes\tKubernetes\t-7.9\t1\n",
        );
        Self::from_tsv(FALLBACK_TSV)
    }

    fn build_indices(entries: Vec<EnEntry>, exact_map: HashMap<String, u32>) -> Self {
        let mut trie = vec![TrieNode::default()];
        for (idx, entry) in entries.iter().enumerate() {
            if entry.lower.bytes().all(|b| b.is_ascii_lowercase()) {
                let mut node = 0usize;
                trie[node].subtree_words += 1;
                for b in entry.lower.bytes() {
                    let c_idx = (b - b'a') as usize;
                    let mut next = trie[node].children[c_idx] as usize;
                    if next == 0 {
                        next = trie.len();
                        trie.push(TrieNode::default());
                        trie[node].children[c_idx] = next as u32;
                    }
                    node = next;
                    trie[node].subtree_words += 1;
                }
                trie[node].entry_idx = Some(idx as u32);
            }
        }
        Self { mapped: None, entries, exact_map, trie }
    }

    pub fn word_count(&self) -> usize {
        self.mapped.as_ref().map_or(self.entries.len(), |m| m.entries.count)
    }

    #[allow(dead_code)]
    pub(crate) fn from_entries(entries: Vec<EnEntry>) -> Self {
        let exact_map = entries
            .iter()
            .enumerate()
            .map(|(i, e)| (e.lower.clone(), i as u32))
            .collect();
        Self::build_indices(entries, exact_map)
    }

    pub(crate) fn from_mapped(entries: Table, strings: Table, validate: bool) -> Result<Self, String> {
        let mapped = MappedLexicon {
            entries,
            strings,
            prefix2: OnceLock::new(),
            blocks: OnceLock::new(),
        };
        if validate {
            let mut previous = None;
            for i in 0..mapped.entries.count {
                let key = mapped.key(i).ok_or("Invalid compiled English key")?;
                if previous.is_some_and(|p| p >= key) || mapped.entry(i).is_none() { return Err("Invalid compiled English entry".into()); }
                previous = Some(key);
            }
        }
        Ok(Self { mapped: Some(mapped), entries: Vec::new(), exact_map: HashMap::new(), trie: Vec::new() })
    }

    pub(crate) fn encode_tables(&self, data: &mut Vec<u8>, sections: &mut Vec<(usize,usize,usize)>) -> Result<(), String> {
        if let Some(m) = &self.mapped {
            for t in [&m.entries, &m.strings] {
                sections.push((data.len(), t.count, t.stride));
                data.extend_from_slice(&t.bytes[t.offset..t.offset + t.count * t.stride]);
            }
            return Ok(());
        }
        let mut entries: Vec<_> = self.entries.iter().collect(); entries.sort_unstable_by_key(|e| &e.lower);
        let mut strings = Vec::new();
        sections.push((data.len(), entries.len(), 15));
        for e in entries {
            let key_len = u16::try_from(e.lower.len()).map_err(|_| "English lexicon key exceeds u16 length")?;
            let surf_len = u16::try_from(e.surface.len()).map_err(|_| "English lexicon surface exceeds u16 length")?;
            let key_off = strings.len();
            strings.extend_from_slice(e.lower.as_bytes());
            let surf_off = if e.surface == e.lower {
                key_off
            } else {
                let off = strings.len();
                strings.extend_from_slice(e.surface.as_bytes());
                off
            };
            if key_off > 0x00FF_FFFF || surf_off > 0x00FF_FFFF {
                return Err("English lexicon string pool exceeds v4 24-bit offset limit".into());
            }
            write_le_u24(key_off as u32, data);
            write_le_u24(surf_off as u32, data);
            key_len.write(data);
            surf_len.write(data);
            (e.log_prob as f32).write(data);
            data.push(u8::from(e.is_tech));
        }
        sections.push((data.len(), strings.len(), 1)); data.extend_from_slice(&strings);
        Ok(())
    }

    #[inline]
    pub fn exact(&self, lower: &str) -> Option<&EnEntry> {
        if let Some(m) = &self.mapped {
            let target = lower.as_bytes();
            let (lo, hi) = m.search_bounds(target);
            if lo >= hi { return None; }
            let index = m.lower_bound_in_range(target, lo, hi);
            if m.key_bytes(index)? != target { return None; }
            let blocks = m.blocks.get_or_init(|| {
                (0..m.entries.count.div_ceil(LEXICON_BLOCK))
                    .map(|_| OnceLock::new())
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
            });
            let block = index / LEXICON_BLOCK;
            return blocks[block].get_or_init(|| {
                (block * LEXICON_BLOCK..((block + 1) * LEXICON_BLOCK).min(m.entries.count))
                    .map(|i| m.entry(i))
                    .collect()
            }).get(index % LEXICON_BLOCK).and_then(Option::as_ref);
        }
        self.exact_map.get(lower).map(|&idx| &self.entries[idx as usize])
    }

    #[inline]
    pub fn has_prefix(&self, lower_prefix: &str) -> bool {
        if let Some(m) = &self.mapped {
            let target = lower_prefix.as_bytes();
            if !target.iter().all(|b| b.is_ascii_lowercase()) { return false; }
            let (lo, hi) = m.search_bounds(target);
            if lo >= hi { return false; }
            let mut index = m.lower_bound_in_range(target, lo, hi);
            while let Some(key) = m.key_bytes(index).filter(|key| key.starts_with(target)) {
                if key.iter().all(|b| b.is_ascii_lowercase()) { return true; }
                index += 1;
            }
            return false;
        }
        let mut node = 0usize;
        for b in lower_prefix.bytes() {
            if !b.is_ascii_lowercase() {
                return false;
            }
            node = self.trie[node].children[(b - b'a') as usize] as usize;
            if node == 0 {
                return false;
            }
        }
        self.trie[node].subtree_words > 0
    }
}

pub fn resolve_cap_surface(typed: &str, lex_entry: Option<&EnEntry>) -> String {
    if let Some(entry) = lex_entry {
        if !typed.chars().skip(1).any(|c| c.is_ascii_uppercase())
            && entry.surface.chars().skip(1).any(|c| c.is_ascii_uppercase())
        {
            return entry.surface.clone();
        }
    }
    typed.to_string()
}

impl MappedLexicon {
    #[inline]
    fn bytes_at(&self, row: &[u8], off_pos: usize, len_pos: usize) -> Option<&[u8]> {
        let start = read_le_u24(row.get(off_pos..off_pos + 3)?) as usize;
        let len = u16::read(row.get(len_pos..len_pos + 2)?)? as usize;
        if start.checked_add(len)? > self.strings.count { return None; }
        self.strings.bytes.get(self.strings.offset + start..self.strings.offset + start + len)
    }
    #[inline]
    fn string(&self, row: &[u8], off_pos: usize, len_pos: usize) -> Option<&str> {
        std::str::from_utf8(self.bytes_at(row, off_pos, len_pos)?).ok()
    }
    #[inline]
    fn key_bytes(&self, i: usize) -> Option<&[u8]> { self.bytes_at(self.entries.row(i)?, 0, 6) }
    fn key(&self, i: usize) -> Option<&str> { self.string(self.entries.row(i)?, 0, 6) }
    fn build_prefix2(&self) -> Box<[u32; 677]> {
        let mut starts = Box::new([0u32; 677]);
        let mut lo = self.lower_bound_in_range(b"aa", 0, self.entries.count);
        for b0 in 0u8..26 {
            for b1 in 0u8..26 {
                let target = [b'a' + b0, b'a' + b1];
                let mut step = 1usize;
                let mut hi = lo;
                while hi < self.entries.count && self.key_bytes(hi).is_some_and(|k| k < target.as_slice()) {
                    lo = hi + 1;
                    hi = lo.saturating_add(step).min(self.entries.count);
                    step <<= 1;
                }
                lo = self.lower_bound_in_range(&target, lo, hi);
                starts[b0 as usize * 26 + b1 as usize] = lo as u32;
            }
        }
        starts[676] = self.lower_bound_in_range(b"{", lo, self.entries.count) as u32;
        starts
    }
    #[inline]
    fn search_bounds(&self, target: &[u8]) -> (usize, usize) {
        if target.len() >= 2 && target[0].is_ascii_lowercase() && target[1].is_ascii_lowercase() {
            let starts = self.prefix2.get_or_init(|| self.build_prefix2());
            let idx = (target[0] - b'a') as usize * 26 + (target[1] - b'a') as usize;
            return (starts[idx] as usize, starts[idx + 1] as usize);
        }
        (0, self.entries.count)
    }
    #[inline]
    fn lower_bound_in_range(&self, target: &[u8], mut lo: usize, mut hi: usize) -> usize {
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.key_bytes(mid).is_some_and(|key| key < target) { lo = mid + 1; } else { hi = mid; }
        }
        lo
    }
    fn entry(&self, i: usize) -> Option<EnEntry> {
        let row = self.entries.row(i)?;
        if row.len() < 15 { return None; }
        let log_prob = f64::from(f32::read(&row[10..])?);
        if !log_prob.is_finite() || row[14] > 1 { return None; }
        Some(EnEntry {
            lower: self.string(row, 0, 6)?.to_string(),
            surface: self.string(row, 3, 8)?.to_string(),
            log_prob,
            is_tech: row[14] != 0,
        })
    }
}
