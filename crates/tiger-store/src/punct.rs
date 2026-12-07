use crate::SmartPunctuator;

impl SmartPunctuator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn sync_from_history(&mut self, history: &str) {
        let (mut dq_open, mut dq_close, mut sq_open, mut sq_close) = (0usize, 0usize, 0usize, 0usize);
        for ch in history.chars() {
            match ch {
                '“' => dq_open += 1,
                '”' => dq_close += 1,
                '‘' => sq_open += 1,
                '’' => sq_close += 1,
                _ => {}
            }
        }
        self.double_quote_open = dq_open > dq_close;
        self.single_quote_open = sq_open > sq_close;
    }

    pub fn next_paired_single_quote(&mut self) -> &'static str {
        self.single_quote_open = !self.single_quote_open;
        if self.single_quote_open { "‘" } else { "’" }
    }

    pub fn map_punct(&mut self, ch: char, left_history: &str, smart_enabled: bool) -> Option<String> {
        if ch.is_alphanumeric() || ch.is_control() || matches!(ch, ' ' | '\'' | '`') {
            return None;
        }
        if !smart_enabled {
            return Some(ch.to_string());
        }
        let last_ch = left_history.chars().last();
        if last_ch.is_some_and(|c| c.is_ascii_digit()) && matches!(ch, '.' | ':') {
            return Some(ch.to_string());
        }
        if last_ch.is_some_and(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '/' | ':' | '.'))
            && matches!(ch, '_' | '-' | '/')
        {
            return Some(ch.to_string());
        }
        let mapped = match ch {
            ',' => "，",
            '.' => "。",
            '?' => "？",
            '!' => "！",
            ':' => "：",
            ';' => "；",
            '"' => {
                self.double_quote_open = !self.double_quote_open;
                if self.double_quote_open { "“" } else { "”" }
            }
            '(' => "（",
            ')' => "）",
            '[' => "【",
            ']' => "】",
            '<' => "《",
            '>' => "》",
            '\\' => "、",
            '^' => "……",
            '_' => "——",
            '$' => "￥",
            '~' => "～",
            _ => return Some(ch.to_string()),
        };
        Some(mapped.to_string())
    }
}
