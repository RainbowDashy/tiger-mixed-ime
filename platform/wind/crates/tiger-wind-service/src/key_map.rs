//! Windows VK + modifier mapping to `tiger_types::KeyAction` and navigation actions.

use tiger_types::{InputMode, KeyAction};
use wind_bridge::handler::KeyEventData;
use wind_ipc::protocol::{
    MOD_LCTRL, MOD_LSHIFT, MOD_RCTRL, MOD_RSHIFT, MOD_SHIFT, MOD_SHORTCUT, TOGGLE_CAPSLOCK,
};
use wind_keys::keymap;

/// High-level interpreted action from a single key-down event.
#[derive(Debug, Clone, PartialEq, Eq)]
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

/// Shifted-digit and OEM punctuation characters that `tiger-wind-service` returns `PassThrough`
/// for when Idle (exact complement of `is_idle_trigger_char` over Windows TSF `HotkeyType::Punctuation`).
/// Pushed to Windows TSF via `CONFIG_KEY_CN_PASSTHROUGH_PUNCT` / `CONFIG_KEY_EN_PASSTHROUGH_PUNCT`
/// so `OnTestKeyDown` leaves `*pfEaten = FALSE` instead of eating and spitting back.
#[cfg(any(windows, test))]
pub const IDLE_PASSTHROUGH_PUNCT_CHARS: &[char] = &[
    '#', '%', '&', '*', '+', '-', '=', '@', '{', '|', '}',
];

pub use wind_keys::keymap::{is_idle_trigger_char, vk_to_ascii};

#[inline]
pub(crate) fn is_shift_held(modifiers: u32) -> bool {
    (modifiers & (MOD_SHIFT | MOD_LSHIFT | MOD_RSHIFT)) != 0
}

#[inline]
pub(crate) fn is_shortcut_held(modifiers: u32) -> bool {
    (modifiers & (MOD_SHORTCUT | MOD_LCTRL | MOD_RCTRL)) != 0
}

/// Extract the literal ASCII character written to the host document by an idle passthrough key,
/// or `None` for shortcuts / navigation keys.
pub fn passthrough_char_for(data: &KeyEventData) -> Option<char> {
    if is_shortcut_held(data.modifiers) || is_bare_modifier_or_function_vk(data.key_code) {
        return None;
    }
    match data.key_code {
        keymap::VK_SPACE => return Some(' '),
        keymap::VK_RETURN => return Some('\n'),
        keymap::VK_TAB => return Some('\t'),
        _ => {}
    }
    let shift = is_shift_held(data.modifiers);
    let caps = (data.toggles & TOGGLE_CAPSLOCK) != 0;
    vk_to_ascii(data.key_code, shift, caps)
}

/// Map a key-down `KeyEventData` into a `MappedKey` given current composing state, input mode,
/// whether the orthogonal smart-amend state machine is active (`phase != AmendPhase::Normal`),
/// and whether the focused amend slot is an isolated non-CJK `SlotDraft` (`editing_raw` on a
/// non-CJK span where `-` is a literal identifier character rather than `PagePrev`).
pub fn map_key_down(
    data: &KeyEventData,
    has_preedit: bool,
    mode: InputMode,
    in_amend_mode: bool,
    in_non_cjk_slot_draft: bool,
    selected_index: usize,
) -> MappedKey {
    if is_bare_modifier_or_function_vk(data.key_code) {
        return MappedKey::PassThrough;
    }

    if is_shortcut_held(data.modifiers) {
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

    let shift = is_shift_held(data.modifiers);
    let caps = (data.toggles & TOGGLE_CAPSLOCK) != 0;

    match data.key_code {
        keymap::VK_SPACE => {
            if !has_preedit {
                return MappedKey::PassThrough;
            }
            // Global Amend invariant (`docs/AMEND.md` §2.1): Space ALWAYS commits the whole
            // sentence in Amend sub-states and must never degrade into single-char pin selection
            // even if Up/Down moved visual highlight (`selected_index > 0`).
            if !in_amend_mode && selected_index > 0 {
                return MappedKey::Engine(KeyAction::SelectCandidate {
                    index: selected_index + 1,
                });
            }
            return MappedKey::Engine(KeyAction::Space);
        }
        keymap::VK_TAB => {
            return if has_preedit {
                MappedKey::Engine(if shift {
                    KeyAction::ShiftTab
                } else {
                    KeyAction::Tab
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
        keymap::VK_LEFT => {
            return if has_preedit {
                MappedKey::Engine(if shift {
                    KeyAction::ShiftLeft
                } else {
                    KeyAction::Left
                })
            } else {
                MappedKey::PassThrough
            };
        }
        keymap::VK_RIGHT => {
            return if has_preedit {
                MappedKey::Engine(if shift {
                    KeyAction::ShiftRight
                } else {
                    KeyAction::Right
                })
            } else {
                MappedKey::PassThrough
            };
        }
        keymap::VK_UP => {
            return if has_preedit {
                MappedKey::MoveHighlight(-1)
            } else {
                MappedKey::PassThrough
            };
        }
        keymap::VK_DOWN => {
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
    if has_preedit
        && !in_non_cjk_slot_draft
        && (in_amend_mode || !in_verbatim_or_cap)
        && !shift
        && !is_numpad_vk(data.key_code)
    {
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
            map_key_down(&key(keymap::VK_A, 0), false, InputMode::Idle, false, false, 0),
            MappedKey::Engine(KeyAction::Char { ch: 'a' })
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_A, MOD_SHIFT), false, InputMode::Idle, false, false, 0),
            MappedKey::Engine(KeyAction::Char { ch: 'A' })
        );
        // Empty preedit MUST pass through all navigation/control/select/page keys untouched.
        for vk in [
            keymap::VK_TAB,
            keymap::VK_LEFT,
            keymap::VK_RIGHT,
            keymap::VK_UP,
            keymap::VK_DOWN,
            keymap::VK_SPACE,
            keymap::VK_RETURN,
            keymap::VK_ESCAPE,
            keymap::VK_BACK,
            keymap::VK_PRIOR,
            keymap::VK_NEXT,
            keymap::VK_1,
            keymap::VK_9,
            keymap::VK_MINUS,
            keymap::VK_EQUAL,
        ] {
            assert_eq!(
                map_key_down(&key(vk, 0), false, InputMode::Idle, false, false, 0),
                MappedKey::PassThrough,
                "expected idle PassThrough for vk={vk:#x}"
            );
        }
        assert_eq!(
            map_key_down(&key(keymap::VK_TAB, MOD_SHIFT), false, InputMode::Idle, false, false, 0),
            MappedKey::PassThrough
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_LEFT, MOD_SHIFT), false, InputMode::Idle, false, false, 0),
            MappedKey::PassThrough
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_RIGHT, MOD_SHIFT), false, InputMode::Idle, false, false, 0),
            MappedKey::PassThrough
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_HOME, 0), false, InputMode::Idle, false, false, 0),
            MappedKey::PassThrough
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_END, 0), false, InputMode::Idle, false, false, 0),
            MappedKey::PassThrough
        );
        // Physical numpad `/` and `.` must pass through in Idle instead of opening `/rq` or `。`.
        assert_eq!(
            map_key_down(&key(keymap::VK_DIVIDE, 0), false, InputMode::Idle, false, false, 0),
            MappedKey::PassThrough
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_DECIMAL, 0), false, InputMode::Idle, false, false, 0),
            MappedKey::PassThrough
        );
        // Bare Option / Ctrl / F1 during preedit must never wipe or commit the sentence.
        assert_eq!(
            map_key_down(&key(0xA4, MOD_ALT), true, InputMode::DualTrack, false, false, 0),
            MappedKey::PassThrough
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_F1, 0), true, InputMode::DualTrack, false, false, 0),
            MappedKey::PassThrough
        );
        // Real host shortcut during preedit commits pending composition before passing through.
        assert_eq!(
            map_key_down(&key(keymap::VK_A, MOD_SHORTCUT), true, InputMode::DualTrack, false, false, 0),
            MappedKey::CommitAndPassThrough
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_A, MOD_SHORTCUT), false, InputMode::Idle, false, false, 0),
            MappedKey::PassThrough
        );
        let mut caps_key = key(keymap::VK_A, 0);
        caps_key.toggles = TOGGLE_CAPSLOCK;
        assert_eq!(
            map_key_down(&caps_key, false, InputMode::Idle, false, false, 0),
            MappedKey::Engine(KeyAction::Char { ch: 'A' })
        );
        for ch in ['\\', '^', '_', '$', '~'] {
            assert!(is_idle_trigger_char(ch), "expected idle trigger for {ch}");
        }
        assert_eq!(
            map_key_down(&key(keymap::VK_TAB, 0), true, InputMode::DualTrack, false, false, 0),
            MappedKey::Engine(KeyAction::Tab)
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_TAB, MOD_SHIFT), true, InputMode::DualTrack, false, false, 0),
            MappedKey::Engine(KeyAction::ShiftTab)
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_LEFT, 0), true, InputMode::DualTrack, false, false, 0),
            MappedKey::Engine(KeyAction::Left)
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_LEFT, MOD_SHIFT), true, InputMode::DualTrack, false, false, 0),
            MappedKey::Engine(KeyAction::ShiftLeft)
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_RIGHT, 0), true, InputMode::DualTrack, false, false, 0),
            MappedKey::Engine(KeyAction::Right)
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_RIGHT, MOD_SHIFT), true, InputMode::DualTrack, false, false, 0),
            MappedKey::Engine(KeyAction::ShiftRight)
        );
        // Home/End are NOT intercepted for Amend; they commit and pass through.
        assert_eq!(
            map_key_down(&key(keymap::VK_HOME, 0), true, InputMode::DualTrack, false, false, 0),
            MappedKey::CommitAndPassThrough
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_END, 0), true, InputMode::DualTrack, true, false, 0),
            MappedKey::CommitAndPassThrough
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_UP, 0), true, InputMode::DualTrack, false, false, 0),
            MappedKey::MoveHighlight(-1)
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_DOWN, 0), true, InputMode::DualTrack, false, false, 0),
            MappedKey::MoveHighlight(1)
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_NUMPAD0 + 3, 0), true, InputMode::DualTrack, false, false, 0),
            MappedKey::Engine(KeyAction::Char { ch: '3' })
        );
    }

    #[test]
    fn composing_paging_highlight_and_amend_space_invariants() {
        assert_eq!(
            map_key_down(&key(keymap::VK_EQUAL, 0), true, InputMode::DualTrack, false, false, 0),
            MappedKey::Engine(KeyAction::PageNext)
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_MINUS, 0), true, InputMode::DualTrack, false, false, 0),
            MappedKey::Engine(KeyAction::PagePrev)
        );
        // Numpad subtract during composition must NOT hijack candidate paging.
        assert_eq!(
            map_key_down(&key(keymap::VK_SUBTRACT, 0), true, InputMode::DualTrack, false, false, 0),
            MappedKey::Engine(KeyAction::Char { ch: '-' })
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_SEMICOLON, 0), true, InputMode::DualTrack, false, false, 0),
            MappedKey::Engine(KeyAction::Char { ch: ';' })
        );
        // Normal mode: Space with moved highlight selects highlighted candidate.
        assert_eq!(
            map_key_down(&key(keymap::VK_SPACE, 0), true, InputMode::DualTrack, false, false, 2),
            MappedKey::Engine(KeyAction::SelectCandidate { index: 3 })
        );
        // Amend mode: Space MUST ALWAYS dispatch KeyAction::Space (whole-sentence commit)
        // even when Up/Down moved selected_index > 0!
        assert_eq!(
            map_key_down(&key(keymap::VK_SPACE, 0), true, InputMode::DualTrack, true, false, 2),
            MappedKey::Engine(KeyAction::Space)
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_MINUS, 0), true, InputMode::VerbatimSpan, false, false, 0),
            MappedKey::Engine(KeyAction::Char { ch: '-' })
        );
        // In SlotFocus, `-`/`=`/`PageUp`/`PageDown` page, Shift+Tab/Left/Right dispatch
        // chunk navigation, and `[`/`]` pass through as raw Char for span-boundary nudge.
        assert_eq!(
            map_key_down(&key(keymap::VK_MINUS, 0), true, InputMode::DualTrack, true, false, 0),
            MappedKey::Engine(KeyAction::PagePrev)
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_EQUAL, 0), true, InputMode::DualTrack, true, false, 0),
            MappedKey::Engine(KeyAction::PageNext)
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_PRIOR, 0), true, InputMode::DualTrack, true, false, 0),
            MappedKey::Engine(KeyAction::PagePrev)
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_NEXT, 0), true, InputMode::DualTrack, true, false, 0),
            MappedKey::Engine(KeyAction::PageNext)
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_TAB, 0), true, InputMode::DualTrack, true, false, 0),
            MappedKey::Engine(KeyAction::Tab)
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_TAB, MOD_SHIFT), true, InputMode::DualTrack, true, false, 0),
            MappedKey::Engine(KeyAction::ShiftTab)
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_LEFT, MOD_SHIFT), true, InputMode::DualTrack, true, false, 0),
            MappedKey::Engine(KeyAction::ShiftLeft)
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_RIGHT, MOD_SHIFT), true, InputMode::DualTrack, true, false, 0),
            MappedKey::Engine(KeyAction::ShiftRight)
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_LBRACKET, 0), true, InputMode::DualTrack, true, false, 0),
            MappedKey::Engine(KeyAction::Char { ch: '[' })
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_RBRACKET, 0), true, InputMode::DualTrack, true, false, 0),
            MappedKey::Engine(KeyAction::Char { ch: ']' })
        );
    }

    #[test]
    fn non_cjk_slot_draft_keeps_minus_and_equal_as_literal_chars() {
        // Editing a non-CJK span inside SlotDraft must pass `-` and `=` as literal chars
        // (supporting hyphenated English like `foo-bar` / `rust-lang`), while preserving
        // physical PageUp/PageDown paging and Amend Space whole-sentence commit.
        assert_eq!(
            map_key_down(&key(keymap::VK_MINUS, 0), true, InputMode::DualTrack, true, true, 0),
            MappedKey::Engine(KeyAction::Char { ch: '-' })
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_EQUAL, 0), true, InputMode::DualTrack, true, true, 0),
            MappedKey::Engine(KeyAction::Char { ch: '=' })
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_PRIOR, 0), true, InputMode::DualTrack, true, true, 0),
            MappedKey::Engine(KeyAction::PagePrev)
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_NEXT, 0), true, InputMode::DualTrack, true, true, 0),
            MappedKey::Engine(KeyAction::PageNext)
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_SPACE, 0), true, InputMode::DualTrack, true, true, 2),
            MappedKey::Engine(KeyAction::Space)
        );
        // CJK SlotFocus / SlotDraft (`in_non_cjk_slot_draft == false`) continues to map `-`/`=` to paging.
        assert_eq!(
            map_key_down(&key(keymap::VK_MINUS, 0), true, InputMode::DualTrack, true, false, 0),
            MappedKey::Engine(KeyAction::PagePrev)
        );
        assert_eq!(
            map_key_down(&key(keymap::VK_EQUAL, 0), true, InputMode::DualTrack, true, false, 0),
            MappedKey::Engine(KeyAction::PageNext)
        );
    }

    #[test]
    fn shift_slash_maps_to_question_mark_across_shift_modifier_bits() {
        assert_eq!(
            map_key_down(&key(keymap::VK_SLASH, 0), false, InputMode::Idle, false, false, 0),
            MappedKey::Engine(KeyAction::Char { ch: '/' })
        );
        for mods in [
            MOD_SHIFT,
            MOD_SHIFT | MOD_LSHIFT,
            MOD_SHIFT | MOD_RSHIFT,
            MOD_LSHIFT,
            MOD_RSHIFT,
        ] {
            assert_eq!(
                map_key_down(&key(keymap::VK_SLASH, mods), false, InputMode::Idle, false, false, 0),
                MappedKey::Engine(KeyAction::Char { ch: '?' }),
                "expected '?' for VK_SLASH with mods={mods:#x}"
            );
            assert_eq!(
                passthrough_char_for(&key(keymap::VK_SLASH, mods)),
                Some('?'),
                "expected passthrough_char_for '?' with mods={mods:#x}"
            );
        }
        // Left/right Ctrl without generic MOD_CTRL must still be recognized as a shortcut.
        for ctrl_mods in [MOD_LCTRL, MOD_RCTRL] {
            assert_eq!(passthrough_char_for(&key(keymap::VK_SLASH, ctrl_mods)), None);
            assert_eq!(
                map_key_down(&key(keymap::VK_A, ctrl_mods), false, InputMode::Idle, false, false, 0),
                MappedKey::PassThrough
            );
            assert_eq!(
                map_key_down(&key(keymap::VK_A, ctrl_mods), true, InputMode::DualTrack, false, false, 0),
                MappedKey::CommitAndPassThrough
            );
        }
    }

    #[test]
    fn idle_passthrough_punct_chars_matches_exact_complement_of_tsf_punctuation() {
        let mut tsf_punct_chars = Vec::new();
        for vk in keymap::VK_0..=keymap::VK_9 {
            tsf_punct_chars.push(vk_to_ascii(vk, true, false).unwrap());
        }
        for vk in [
            keymap::VK_SEMICOLON,
            keymap::VK_EQUAL,
            keymap::VK_COMMA,
            keymap::VK_MINUS,
            keymap::VK_PERIOD,
            keymap::VK_SLASH,
            keymap::VK_BACKTICK,
            keymap::VK_LBRACKET,
            keymap::VK_BACKSLASH,
            keymap::VK_RBRACKET,
            keymap::VK_QUOTE,
        ] {
            tsf_punct_chars.push(vk_to_ascii(vk, false, false).unwrap());
            tsf_punct_chars.push(vk_to_ascii(vk, true, false).unwrap());
        }
        let mut expected_passthrough: Vec<char> = tsf_punct_chars
            .into_iter()
            .filter(|&ch| !is_idle_trigger_char(ch))
            .collect();
        expected_passthrough.sort_unstable();
        expected_passthrough.dedup();
        assert_eq!(IDLE_PASSTHROUGH_PUNCT_CHARS, expected_passthrough.as_slice());
    }
}
