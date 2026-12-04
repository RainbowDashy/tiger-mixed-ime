use crate::SmartPunctuator;

impl SmartPunctuator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn sync_from_history(&mut self, history: &str) {
        let mut dq_open = 0usize;
        let mut dq_close = 0usize;
        let mut sq_open = 0usize;
        let mut sq_close = 0usize;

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
        if self.single_quote_open {
            self.single_quote_open = false;
            "’"
        } else {
            self.single_quote_open = true;
            "‘"
        }
    }

    pub fn map_punct(&mut self, ch: char, left_history: &str, smart_enabled: bool) -> Option<String> {
        if ch.is_alphanumeric() || ch.is_control() || matches!(ch, ' ' | '\'' | '`') {
            return None;
        }

        if !smart_enabled {
            return Some(ch.to_string());
        }

        let last_ch = left_history.chars().last();

        // Numeric context exemption (`3.14`, `12:30` stay ASCII).
        if last_ch.is_some_and(|c| c.is_ascii_digit()) && matches!(ch, '.' | ':') {
            return Some(ch.to_string());
        }

        // Code & URL context exemption (`snake_case`, kebab-case, URLs stay ASCII).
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
                if self.double_quote_open {
                    self.double_quote_open = false;
                    "”"
                } else {
                    self.double_quote_open = true;
                    "“"
                }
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
