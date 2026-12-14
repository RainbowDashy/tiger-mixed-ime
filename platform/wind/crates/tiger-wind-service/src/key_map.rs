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
    /// Commit pending `#1` preedit synchronously (or clear empty control capsule) and let the host
    /// handle the shortcut / navigation key.
    CommitAndPassThrough,
    /// Do not consume; let the host application handle the key.
    PassThrough,
}

impl PartialEq for MappedKey {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Engine(a), Self::Engine(b)) => match (a, b) {
                (KeyAction::Char { ch: a }, KeyAction::Char { ch: b }) => a == b,
                (KeyAction::Backspace, KeyAction::Backspace)
                | (KeyAction::Space, KeyAction::Space)
                | (KeyAction::Enter, KeyAction::Enter)
                | (KeyAction::Escape, KeyAction::Escape)
                | (KeyAction::PageNext, KeyAction::PageNext)
                | (KeyAction::PagePrev, KeyAction::PagePrev) => true,
                (
                    KeyAction::SelectCandidate { index: a },
                    KeyAction::SelectCandidate { index: b },
                ) => a == b,
                _ => false,
            },
            (Self::MoveHighlight(a), Self::MoveHighlight(b)) => a == b,
            (Self::CommitAndPassThrough, Self::CommitAndPassThrough)
            | (Self::PassThrough, Self::PassThrough) => true,
            _ => false,
        }
    }
}

impl Eq for MappedKey {}

/// Standalone modifier, lock, and F-keys that must never mutate or wipe active preedit.
pub fn is_bare_modifier_or_function_vk(vk: u32) -> bool {
    matches!(
        vk,
        0x10..=0x12 // VK_SHIFT, VK_CONTROL, VK_MENU
            | keymap::VK_CAPITAL
            | 0x5B..=0x5C // VK_LWIN, VK_RWIN
            | keymap::VK_F1..=keymap::VK_F24
            | 0xA0..=0xA5 // VK_LSHIFT..=VK_RMENU
    )
}

/// Physical numeric keypad range (`VK_NUMPAD0..=VK_DIVIDE`).
pub fn is_numpad_vk(vk: u32) -> bool {
    (keymap::VK_NUMPAD0..=keymap::VK_DIVIDE).contains(&vk)
}

/// Returns true for main-keyboard ASCII scalars that can initiate a Tiger Mixed IME session from Idle.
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

/// Extract the literal ASCII character written to the host document by an idle passthrough key,
/// or `None` for shortcuts / navigation keys.
pub fn passthrough_char_for(data: &KeyEventData) -> Option<char> {
    if (data.modifiers & MOD_SHORTCUT) != 0 || is_bare_modifier_or_function_vk(data.key_code) {
        return None;
    }
    match data.key_code {
        keymap::VK_SPACE => return Some(' '),
        keymap::VK_RETURN => return Some('\n'),
        keymap::VK_TAB => return Some('\t'),
        _ => {}
    }
    let shift = (data.modifiers & MOD_SHIFT) != 0;
    let caps = (data.toggles & TOGGLE_CAPSLOCK) != 0;
    vk_to_ascii(data.key_code, shift, caps)
}

/// Map a key-down `KeyEventData` into a `MappedKey` given current composing state & input mode.
pub fn map_key_down(
    data: &KeyEventData,
    has_preedit: bool,
    mode: InputMode,
    selected_index: usize,
) -> MappedKey {
    if is_bare_modifier_or_function_vk(data.key_code) {
        return MappedKey::PassThrough;
    }

    if (data.modifiers & MOD_SHORTCUT) != 0 {
        return if has_preedit {
            MappedKey::CommitAndPassThrough
        } else {
            MappedKey::PassThrough
        };
    }

    // Physical numeric keypad is always numeric/math entry from Idle (never hijack `/` or `.`).
    if !has_preedit && is_numpad_vk(data.key_code) {
        return MappedKey::PassThrough;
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
                MappedKey::CommitAndPassThrough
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
    if has_preedit && !in_verbatim_or_cap && !shift && !is_numpad_vk(data.key_code) {
        if data.key_code == keymap::VK_EQUAL && ch == '=' {
            return MappedKey::Engine(KeyAction::PageNext);
        }
        if data.key_code == keymap::VK_MINUS && ch == '-' {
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
    use wind_ipc::protocol::MOD_ALT;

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
    fn idle_triggers_numpad_passthrough_and_modifier_safety() {
        assert_eq!(
            map_key_down(&key(keymap::VK_A, 0), false, InputMode::Idle, 0),
            MappedKey::Engine(KeyAction::Char { ch: 'a' })
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_A, MOD_SHIFT), false, InputMode::Idle, 0),
            MappedKey::Engine(KeyAction::Char { ch: 'A' })
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_SPACE, 0), false, InputMode::Idle, 0),
            MappedKey::PassThrough
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_1, 0), false, InputMode::Idle, 0),
            MappedKey::PassThrough
        );
        // Physical numpad `/` and `.` must pass through in Idle instead of opening `/rq` or `。`.
        assert_eq!(
            map_key_down(&key(keymap::VK_DIVIDE, 0), false, InputMode::Idle, 0),
            MappedKey::PassThrough
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_DECIMAL, 0), false, InputMode::Idle, 0),
            MappedKey::PassThrough
        );
        // Bare Option / Ctrl / F1 during preedit must never wipe or commit the sentence.
        assert_eq!(
            map_key_down(&key(0xA4, MOD_ALT), true, InputMode::DualTrack, 0),
            MappedKey::PassThrough
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_F1, 0), true, InputMode::DualTrack, 0),
            MappedKey::PassThrough
        );
        // Real host shortcut during preedit commits pending composition before passing through.
        assert_eq!(
            map_key_down(&key(keymap::VK_A, MOD_SHORTCUT), true, InputMode::DualTrack, 0),
            MappedKey::CommitAndPassThrough
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_A, MOD_SHORTCUT), false, InputMode::Idle, 0),
            MappedKey::PassThrough
        );
        let mut caps_key = key(keymap::VK_A, 0);
        caps_key.toggles = TOGGLE_CAPSLOCK;
        assert_eq!(
            map_key_down(&caps_key, false, InputMode::Idle, 0),
            MappedKey::Engine(KeyAction::Char { ch: 'A' })
        );
        for ch in ['\\', '^', '_', '$', '~'] {
            assert!(is_idle_trigger_char(ch), "expected idle trigger for {ch}");
        }
        assert_eq!(
            map_key_down(&key(keymap::VK_TAB, 0), true, InputMode::DualTrack, 0),
            MappedKey::Engine(KeyAction::PageNext)
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_NUMPAD0 + 3, 0), true, InputMode::DualTrack, 0),
            MappedKey::Engine(KeyAction::Char { ch: '3' })
        );
    }

    #[test]
    fn composing_paging_and_highlight_selection() {
        assert_eq!(
            map_key_down(&key(keymap::VK_EQUAL, 0), true, InputMode::DualTrack, 0),
            MappedKey::Engine(KeyAction::PageNext)
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_MINUS, 0), true, InputMode::DualTrack, 0),
            MappedKey::Engine(KeyAction::PagePrev)
        );
        // Numpad subtract during composition must NOT hijack candidate paging.
        assert_eq!(
            map_key_down(&key(keymap::VK_SUBTRACT, 0), true, InputMode::DualTrack, 0),
            MappedKey::Engine(KeyAction::Char { ch: '-' })
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_SEMICOLON, 0), true, InputMode::DualTrack, 0),
            MappedKey::Engine(KeyAction::Char { ch: ';' })
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_SPACE, 0), true, InputMode::DualTrack, 2),
            MappedKey::Engine(KeyAction::SelectCandidate { index: 3 })
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_MINUS, 0), true, InputMode::VerbatimSpan, 0),
            MappedKey::Engine(KeyAction::Char { ch: '-' })
        );
    }
}
