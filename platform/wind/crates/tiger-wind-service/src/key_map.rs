//! Windows VK + modifier mapping to `tiger_types::KeyAction` and navigation actions.

use tiger_types::{InputMode, KeyAction};
use wind_bridge::handler::KeyEventData;
use wind_ipc::protocol::{MOD_SHIFT, MOD_SHORTCUT, TOGGLE_CAPSLOCK};
use wind_keys::keymap;

/// High-level interpreted action from a single key-down event.
#[derive(Debug, Clone)]
pub enum MappedKey {
    /// Forward to `tiger-core`.
    Engine(KeyAction),
    /// Move candidate highlight up/down (delta = -1 or +1) within the page.
    MoveHighlight(i32),
    /// Clear active preedit/candidates and let the host handle the shortcut/navigation key.
    ClearAndPassThrough,
    /// Do not consume; let the host application handle the key.
    PassThrough,
}

/// Returns true for ASCII scalars that can initiate a Tiger Mixed IME session from Idle.
pub fn is_idle_trigger_char(ch: char) -> bool {
    matches!(
        ch,
        'a'..='z'
            | 'A'..='Z'
            | '\''
            | ';'
            | '`'
            | '/'
            | '\\'
            | '^'
            | '_'
            | '$'
            | '~'
            | ','
            | '.'
            | '?'
            | '!'
            | ':'
            | '"'
            | '('
            | ')'
            | '['
            | ']'
            | '<'
            | '>'
    )
}

/// Convert a Windows virtual key code + Shift/CapsLock state into a printable ASCII char.
pub fn vk_to_ascii(vk: u32, shift: bool, caps_lock: bool) -> Option<char> {
    if (keymap::VK_A..=keymap::VK_Z).contains(&vk) {
        let base = (b'a' + (vk - keymap::VK_A) as u8) as char;
        let upper = shift ^ caps_lock;
        return Some(if upper { base.to_ascii_uppercase() } else { base });
    }
    if (keymap::VK_0..=keymap::VK_9).contains(&vk) {
        const SHIFTED: [char; 10] = [')', '!', '@', '#', '$', '%', '^', '&', '*', '('];
        let idx = (vk - keymap::VK_0) as usize;
        return Some(if shift {
            SHIFTED[idx]
        } else {
            (b'0' + idx as u8) as char
        });
    }
    if (keymap::VK_NUMPAD0..=keymap::VK_NUMPAD9).contains(&vk) {
        let idx = (vk - keymap::VK_NUMPAD0) as u8;
        return Some((b'0' + idx) as char);
    }
    match vk {
        keymap::VK_MULTIPLY => return Some('*'),
        keymap::VK_ADD => return Some('+'),
        keymap::VK_SUBTRACT => return Some('-'),
        keymap::VK_DECIMAL => return Some('.'),
        keymap::VK_DIVIDE => return Some('/'),
        _ => {}
    }
    let pair = match vk {
        keymap::VK_SEMICOLON => (';', ':'),
        keymap::VK_EQUAL => ('=', '+'),
        keymap::VK_COMMA => (',', '<'),
        keymap::VK_MINUS => ('-', '_'),
        keymap::VK_PERIOD => ('.', '>'),
        keymap::VK_SLASH => ('/', '?'),
        keymap::VK_BACKTICK => ('`', '~'),
        keymap::VK_LBRACKET => ('[', '{'),
        keymap::VK_BACKSLASH => ('\\', '|'),
        keymap::VK_RBRACKET => (']', '}'),
        keymap::VK_QUOTE => ('\'', '"'),
        _ => return None,
    };
    Some(if shift { pair.1 } else { pair.0 })
}

/// Map a key-down `KeyEventData` into a `MappedKey` given current composing state & input mode.
pub fn map_key_down(
    data: &KeyEventData,
    has_preedit: bool,
    mode: InputMode,
    selected_index: usize,
) -> MappedKey {
    if (data.modifiers & MOD_SHORTCUT) != 0 {
        return if has_preedit {
            MappedKey::ClearAndPassThrough
        } else {
            MappedKey::PassThrough
        };
    }

    let shift = (data.modifiers & MOD_SHIFT) != 0;
    let caps = (data.toggles & TOGGLE_CAPSLOCK) != 0;

    match data.key_code {
        keymap::VK_SPACE => {
            if !has_preedit {
                return MappedKey::PassThrough;
            }
            if selected_index > 0 {
                return MappedKey::Engine(KeyAction::SelectCandidate {
                    index: selected_index + 1,
                });
            }
            return MappedKey::Engine(KeyAction::Space);
        }
        keymap::VK_TAB => {
            return if has_preedit {
                MappedKey::Engine(if shift {
                    KeyAction::PagePrev
                } else {
                    KeyAction::PageNext
                })
            } else {
                MappedKey::PassThrough
            };
        }
        keymap::VK_HOME | keymap::VK_END | keymap::VK_DELETE => {
            return if has_preedit {
                MappedKey::ClearAndPassThrough
            } else {
                MappedKey::PassThrough
            };
        }
        keymap::VK_RETURN => {
            return if has_preedit {
                MappedKey::Engine(KeyAction::Enter)
            } else {
                MappedKey::PassThrough
            };
        }
        keymap::VK_ESCAPE => {
            return if has_preedit {
                MappedKey::Engine(KeyAction::Escape)
            } else {
                MappedKey::PassThrough
            };
        }
        keymap::VK_BACK => {
            return if has_preedit {
                MappedKey::Engine(KeyAction::Backspace)
            } else {
                MappedKey::PassThrough
            };
        }
        keymap::VK_PRIOR => {
            return if has_preedit {
                MappedKey::Engine(KeyAction::PagePrev)
            } else {
                MappedKey::PassThrough
            };
        }
        keymap::VK_NEXT => {
            return if has_preedit {
                MappedKey::Engine(KeyAction::PageNext)
            } else {
                MappedKey::PassThrough
            };
        }
        keymap::VK_UP | keymap::VK_LEFT => {
            return if has_preedit {
                MappedKey::MoveHighlight(-1)
            } else {
                MappedKey::PassThrough
            };
        }
        keymap::VK_DOWN | keymap::VK_RIGHT => {
            return if has_preedit {
                MappedKey::MoveHighlight(1)
            } else {
                MappedKey::PassThrough
            };
        }
        _ => {}
    }

    let Some(ch) = vk_to_ascii(data.key_code, shift, caps) else {
        return MappedKey::PassThrough;
    };

    let in_verbatim_or_cap = matches!(mode, InputMode::VerbatimSpan | InputMode::CapSpan);
    if has_preedit && !in_verbatim_or_cap && !shift {
        if ch == '=' {
            return MappedKey::Engine(KeyAction::PageNext);
        }
        if ch == '-' {
            return MappedKey::Engine(KeyAction::PagePrev);
        }
    }

    if has_preedit || is_idle_trigger_char(ch) {
        MappedKey::Engine(KeyAction::Char { ch })
    } else {
        MappedKey::PassThrough
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(vk: u32, modifiers: u32) -> KeyEventData {
        KeyEventData {
            key_code: vk,
            scan_code: 0,
            modifiers,
            event_type: 0,
            toggles: 0,
            event_seq: 1,
            prev_char: 0,
            seq_char: 0,
        }
    }

    #[test]
    fn idle_triggers_and_passthrough() {
        assert!(matches!(
            map_key_down(&key(keymap::VK_A, 0), false, InputMode::Idle, 0),
            MappedKey::Engine(KeyAction::Char { ch: 'a' })
        ));
        assert!(matches!(
            map_key_down(&key(keymap::VK_A, MOD_SHIFT), false, InputMode::Idle, 0),
            MappedKey::Engine(KeyAction::Char { ch: 'A' })
        ));
        assert!(matches!(
            map_key_down(&key(keymap::VK_SPACE, 0), false, InputMode::Idle, 0),
            MappedKey::PassThrough
        ));
        assert!(matches!(
            map_key_down(&key(keymap::VK_1, 0), false, InputMode::Idle, 0),
            MappedKey::PassThrough
        ));
        assert!(matches!(
            map_key_down(&key(keymap::VK_A, MOD_SHORTCUT), true, InputMode::DualTrack, 0),
            MappedKey::ClearAndPassThrough
        ));
        assert!(matches!(
            map_key_down(&key(keymap::VK_A, MOD_SHORTCUT), false, InputMode::Idle, 0),
            MappedKey::PassThrough
        ));
        let mut caps_key = key(keymap::VK_A, 0);
        caps_key.toggles = TOGGLE_CAPSLOCK;
        assert!(matches!(
            map_key_down(&caps_key, false, InputMode::Idle, 0),
            MappedKey::Engine(KeyAction::Char { ch: 'A' })
        ));
        for ch in ['\\', '^', '_', '$', '~'] {
            assert!(is_idle_trigger_char(ch), "expected idle trigger for {ch}");
        }
        assert!(matches!(
            map_key_down(&key(keymap::VK_TAB, 0), true, InputMode::DualTrack, 0),
            MappedKey::Engine(KeyAction::PageNext)
        ));
        assert!(matches!(
            map_key_down(&key(keymap::VK_NUMPAD0 + 3, 0), true, InputMode::DualTrack, 0),
            MappedKey::Engine(KeyAction::Char { ch: '3' })
        ));
    }

    #[test]
    fn composing_paging_and_highlight_selection() {
        assert!(matches!(
            map_key_down(&key(keymap::VK_EQUAL, 0), true, InputMode::DualTrack, 0),
            MappedKey::Engine(KeyAction::PageNext)
        ));
        assert!(matches!(
            map_key_down(&key(keymap::VK_MINUS, 0), true, InputMode::DualTrack, 0),
            MappedKey::Engine(KeyAction::PagePrev)
        ));
        assert!(matches!(
            map_key_down(&key(keymap::VK_SEMICOLON, 0), true, InputMode::DualTrack, 0),
            MappedKey::Engine(KeyAction::Char { ch: ';' })
        ));
        assert!(matches!(
            map_key_down(&key(keymap::VK_SPACE, 0), true, InputMode::DualTrack, 2),
            MappedKey::Engine(KeyAction::SelectCandidate { index: 3 })
        ));
        assert!(matches!(
            map_key_down(&key(keymap::VK_MINUS, 0), true, InputMode::VerbatimSpan, 0),
            MappedKey::Engine(KeyAction::Char { ch: '-' })
        ));
    }
}
