use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct EnEntry {
    pub lower: String,
    pub surface: String,
    pub log_prob: f64,
    pub is_tech: bool,
}

#[derive(Debug, Clone)]
struct TrieNode {
    children: [u32; 26],
    entry_idx: Option<u32>,
    subtree_words: u32,
}

impl Default for TrieNode {
    fn default() -> Self {
        Self {
            children: [0; 26],
            entry_idx: None,
            subtree_words: 0,
        }
    }
}

pub struct EnglishLexicon {
    entries: Vec<EnEntry>,
    exact_map: HashMap<String, u32>,
    trie: Vec<TrieNode>,
}

impl EnglishLexicon {
    pub fn from_tsv(content: &str) -> Self {
        let mut entries: Vec<EnEntry> = Vec::new();
        let mut exact_map: HashMap<String, u32> = HashMap::new();

        for raw_line in content.lines() {
            let line = raw_line.trim_end_matches('\r').trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() < 3 {
                continue;
            }
            let lower = parts[0].trim().to_ascii_lowercase();
            if lower.is_empty() || lower == "lower_key" {
                continue;
            }
            let surface = parts[1].trim();
            if surface.is_empty() {
                continue;
            }
            let Ok(log_prob) = parts[2].trim().parse::<f64>() else {
                continue;
            };
            let is_tech = parts
                .get(3)
                .map(|s| {
                    matches!(
                        s.trim(),
                        "1" | "true" | "True" | "TRUE" | "yes" | "tech"
                    )
                })
                .unwrap_or(false);

            if let Some(&idx) = exact_map.get(&lower) {
                let cur = &mut entries[idx as usize];
                if log_prob > cur.log_prob {
                    cur.log_prob = log_prob;
                    cur.surface = surface.to_string();
                    cur.is_tech |= is_tech;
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

        Self::build_indices(entries, exact_map)
    }

    pub fn minimal_fallback() -> Self {
        const FALLBACK_TSV: &str = "\
go\tgo\t-5.8\t1
pr\tpr\t-6.8\t1
id\tid\t-6.5\t1
os\tos\t-7.2\t1
db\tdb\t-7.0\t1
ui\tui\t-7.0\t1
ai\tai\t-6.4\t1
ci\tci\t-7.2\t1
git\tgit\t-7.4\t1
api\tapi\t-7.1\t1
rpc\trpc\t-7.8\t1
cli\tcli\t-7.8\t1
sql\tsql\t-7.5\t1
ssh\tssh\t-7.8\t1
cpu\tcpu\t-7.4\t1
gpu\tgpu\t-7.3\t1
url\turl\t-7.3\t1
web\tweb\t-6.8\t1
app\tapp\t-6.6\t1
bug\tbug\t-7.2\t1
log\tlog\t-7.1\t1
env\tenv\t-7.8\t1
rust\trust\t-7.6\t1
code\tcode\t-6.6\t1
http\thttp\t-7.2\t1
json\tjson\t-7.3\t1
yaml\tyaml\t-7.8\t1
test\ttest\t-6.5\t1
main\tmain\t-6.4\t1
node\tnode\t-7.2\t1
repo\trepo\t-7.6\t1
sync\tsync\t-7.5\t1
push\tpush\t-7.2\t1
pull\tpull\t-7.2\t1
diff\tdiff\t-7.6\t1
lint\tlint\t-8.0\t1
mock\tmock\t-7.9\t1
type\ttype\t-6.3\t1
time\ttime\t-5.6\t0
work\twork\t-5.8\t0
user\tuser\t-6.5\t1
open\topen\t-6.2\t0
data\tdata\t-6.2\t1
file\tfile\t-6.4\t1
line\tline\t-6.3\t0
build\tbuild\t-6.8\t1
merge\tmerge\t-7.3\t1
debug\tdebug\t-7.4\t1
async\tasync\t-7.6\t1
await\tawait\t-7.8\t1
token\ttoken\t-7.2\t1
model\tmodel\t-6.6\t1
cache\tcache\t-7.4\t1
query\tquery\t-7.1\t1
index\tindex\t-7.0\t1
linux\tLinux\t-7.3\t1
react\tReact\t-7.5\t1
tokio\ttokio\t-8.2\t1
serde\tserde\t-8.3\t1
review\treview\t-6.9\t1
github\tGitHub\t-7.2\t1
docker\tDocker\t-7.5\t1
server\tserver\t-6.7\t1
client\tclient\t-6.8\t1
commit\tcommit\t-7.1\t1
branch\tbranch\t-7.2\t1
config\tconfig\t-7.1\t1
python\tPython\t-7.2\t1
golang\tGolang\t-7.8\t1
schema\tschema\t-7.6\t1
deploy\tdeploy\t-7.4\t1
status\tstatus\t-6.7\t1
update\tupdate\t-6.5\t1
system\tsystem\t-6.0\t1
memory\tmemory\t-6.8\t1
thread\tthread\t-7.3\t1
service\tservice\t-6.5\t1
request\trequest\t-6.7\t1
release\trelease\t-6.8\t1
package\tpackage\t-7.0\t1
feature\tfeature\t-6.8\t1
version\tversion\t-6.5\t1
backend\tbackend\t-7.4\t1
frontend\tfrontend\t-7.5\t1
database\tdatabase\t-6.9\t1
function\tfunction\t-6.6\t1
refactor\trefactor\t-7.8\t1
markdown\tMarkdown\t-7.6\t1
typescript\tTypeScript\t-7.5\t1
javascript\tJavaScript\t-7.3\t1
kubernetes\tKubernetes\t-7.9\t1
";
        Self::from_tsv(FALLBACK_TSV)
    }

    fn build_indices(entries: Vec<EnEntry>, exact_map: HashMap<String, u32>) -> Self {
        let mut trie = vec![TrieNode::default()];

        for (idx, entry) in entries.iter().enumerate() {
            let idx_u32 = idx as u32;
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
                trie[node].entry_idx = Some(idx_u32);
            }
        }

        Self {
            entries,
            exact_map,
            trie,
        }
    }

    pub fn word_count(&self) -> usize {
        self.entries.len()
    }

    #[allow(dead_code)]
    pub(crate) fn entries(&self) -> &[EnEntry] {
        &self.entries
    }

    #[allow(dead_code)]
    pub(crate) fn from_entries(entries: Vec<EnEntry>) -> Self {
        let mut exact_map = HashMap::with_capacity(entries.len());
        for (idx, entry) in entries.iter().enumerate() {
            exact_map.insert(entry.lower.clone(), idx as u32);
        }
        Self::build_indices(entries, exact_map)
    }

    pub fn exact(&self, lower: &str) -> Option<&EnEntry> {
        self.exact_map
            .get(lower)
            .map(|&idx| &self.entries[idx as usize])
    }

    /// Returns true if `lower_prefix` (all lowercase a-z) is a prefix of at least one lexicon word.
    pub fn has_prefix(&self, lower_prefix: &str) -> bool {
        self.walk_trie(lower_prefix)
            .map(|node| self.trie[node].subtree_words > 0)
            .unwrap_or(false)
    }

    fn walk_trie(&self, s: &str) -> Option<usize> {
        let mut node = 0usize;
        for b in s.bytes() {
            if !b.is_ascii_lowercase() {
                return None;
            }
            let next = self.trie[node].children[(b - b'a') as usize] as usize;
            if next == 0 {
                return None;
            }
            node = next;
        }
        Some(node)
    }
}

/// Resolve canonical display casing for an uppercase-started `CapSpan` token.
pub fn resolve_cap_surface(typed: &str, lex_entry: Option<&EnEntry>) -> String {
    if let Some(entry) = lex_entry {
        let user_has_internal_caps = typed.chars().skip(1).any(|c| c.is_ascii_uppercase());
        let lex_has_internal_caps = entry
            .surface
            .chars()
            .skip(1)
            .any(|c| c.is_ascii_uppercase());
        if !user_has_internal_caps && lex_has_internal_caps {
            // e.g. user typed `Github`, lexicon has `GitHub` -> upgrade to `GitHub`!
            return entry.surface.clone();
        }
    }
    typed.to_string()
}
