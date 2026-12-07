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

pub struct EnglishLexicon {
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
        Self { entries, exact_map, trie }
    }

    pub fn word_count(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn from_entries(entries: Vec<EnEntry>) -> Self {
        let exact_map = entries
            .iter()
            .enumerate()
            .map(|(i, e)| (e.lower.clone(), i as u32))
            .collect();
        Self::build_indices(entries, exact_map)
    }

    pub fn exact(&self, lower: &str) -> Option<&EnEntry> {
        self.exact_map.get(lower).map(|&idx| &self.entries[idx as usize])
    }

    pub fn has_prefix(&self, lower_prefix: &str) -> bool {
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
