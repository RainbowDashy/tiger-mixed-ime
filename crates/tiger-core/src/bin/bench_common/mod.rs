use std::path::PathBuf;
use std::str::FromStr;
use tiger_types::KeyAction;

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
    #[allow(dead_code)]
    pub fn finite_f32(&mut self, flag: &str) -> Result<Option<f32>, String> {
        let v: f32 = self.parse_val(flag)?;
        v.is_finite().then_some(Some(v)).ok_or_else(|| format!("{flag} must be finite"))
    }
    #[allow(dead_code)]
    pub fn pos_usize(&mut self, flag: &str) -> Result<Option<usize>, String> {
        let v: usize = self.parse_val(flag)?;
        (v >= 1).then_some(Some(v)).ok_or_else(|| format!("{flag} must be >= 1"))
    }
}

pub fn char_to_action(ch: char) -> KeyAction {
    match ch {
        ' ' => KeyAction::Space, '\n' => KeyAction::Enter, '\u{0008}' | '⌫' => KeyAction::Backspace,
        c => KeyAction::Char { ch: c },
    }
}

pub fn levenshtein_chars(a: &str, b: &str) -> usize {
    let (av, bv): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    if av.is_empty() { return bv.len(); }
    if bv.is_empty() { return av.len(); }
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
    if sorted_ns.is_empty() { return 0.0; }
    let idx = ((sorted_ns.len() as f64 - 1.0) * p).round() as usize;
    sorted_ns[idx.min(sorted_ns.len() - 1)] as f64 / 1000.0
}
