//! Pure, testable translation from Win32 `WPARAM` virtual keys + modifier state
//! into `tiger_types::KeyAction`.

use tiger_types::{InputMode, KeyAction};

// Standard Win32 Virtual-Key codes (defined directly so this module compiles
// and runs unit tests on non-Windows hosts as well).
pub const VK_BACK: u16 = 0x08;
pub const VK_RETURN: u16 = 0x0D;
pub const VK_ESCAPE: u16 = 0x1B;
pub const VK_SPACE: u16 = 0x20;
pub const VK_PRIOR: u16 = 0x21; // PageUp
pub const VK_NEXT: u16 = 0x22; // PageDown
pub const VK_0: u16 = 0x30;
pub const VK_1: u16 = 0x31;
pub const VK_9: u16 = 0x39;
pub const VK_A: u16 = 0x41;
pub const VK_Z: u16 = 0x5A;
pub const VK_OEM_1: u16 = 0xBA; // ; :
pub const VK_OEM_PLUS: u16 = 0xBB; // = +
pub const VK_OEM_COMMA: u16 = 0xBC; // , <
pub const VK_OEM_MINUS: u16 = 0xBD; // - _
pub const VK_OEM_PERIOD: u16 = 0xBE; // . >
pub const VK_OEM_2: u16 = 0xBF; // / ?
pub const VK_OEM_3: u16 = 0xC0; // ` ~
pub const VK_OEM_4: u16 = 0xDB; // [ {
pub const VK_OEM_5: u16 = 0xDC; // \ |
pub const VK_OEM_6: u16 = 0xDD; // ] }
pub const VK_OEM_7: u16 = 0xDE; // ' "

/// Snapshot of keyboard modifier state at the time of a key event.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Modifiers {
    pub shift: bool,
    pub ctrl: bool,
    pub alt: bool,
    pub caps_lock: bool,
}

/// Query live Win32 keyboard modifier state via `GetKeyState`.
#[cfg(windows)]
pub fn query_modifiers() -> Modifiers {
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        GetKeyState, VK_CAPITAL, VK_CONTROL, VK_MENU, VK_SHIFT,
    };

    unsafe {
        let is_down = |vk: i32| (GetKeyState(vk) as u16 & 0x8000) != 0;
        let is_toggled = |vk: i32| (GetKeyState(vk) as u16 & 0x0001) != 0;
        Modifiers {
            shift: is_down(VK_SHIFT.0 as i32),
            ctrl: is_down(VK_CONTROL.0 as i32),
            alt: is_down(VK_MENU.0 as i32),
            caps_lock: is_toggled(VK_CAPITAL.0 as i32),
        }
    }
}

/// Map a Win32 `WPARAM` virtual key code, modifier state, and current session
/// composition state (`is_composing`, `mode`) to an optional `tiger_types::KeyAction`.
///
/// Returns `None` when the keystroke should be passed straight through to the
/// host application (for example, Ctrl/Alt shortcuts, navigation keys, control
/// keys while idle, or bare digits/operators while idle).
pub fn map_virtual_key(
    wparam: usize,
    mods: Modifiers,
    is_composing: bool,
    mode: InputMode,
) -> Option<KeyAction> {
    // Always pass through Ctrl / Alt keyboard shortcuts to the host app.
    if mods.ctrl || mods.alt {
        return None;
    }

    let vk = (wparam & 0xFFFF) as u16;
    let in_verbatim_or_cap = matches!(mode, InputMode::VerbatimSpan | InputMode::CapSpan);

    match vk {
        VK_SPACE => is_composing.then_some(KeyAction::Space),
        VK_RETURN => is_composing.then_some(KeyAction::Enter),
        VK_BACK => is_composing.then_some(KeyAction::Backspace),
        VK_ESCAPE => is_composing.then_some(KeyAction::Escape),
        VK_PRIOR => is_composing.then_some(KeyAction::PagePrev),
        VK_NEXT => is_composing.then_some(KeyAction::PageNext),

        // Letters a-z / A-Z
        VK_A..=VK_Z => {
            let offset = (vk - VK_A) as u8;
            let upper = mods.shift ^ mods.caps_lock;
            let base = if upper { b'A' } else { b'a' };
            Some(KeyAction::Char {
                ch: (base + offset) as char,
            })
        }

        // Digits 1..=9: pass through bare digits when idle; while composing,
        // route as `KeyAction::Char` so `Session::handle_printable_char` uniformly
        // handles `VerbatimSpan`, `CapSpan`, `Ident`, `EngAuto`, and `SelectCandidate`.
        // Shifted symbols: `!` and `(` are ZH punctuation triggers even when idle;
        // operators `@#$%^&*` pass through untouched when idle.
        VK_1..=VK_9 => {
            if mods.shift {
                let shifted = match vk {
                    0x31 => '!',
                    0x32 => '@',
                    0x33 => '#',
                    0x34 => '$',
                    0x35 => '%',
                    0x36 => '^',
                    0x37 => '&',
                    0x38 => '*',
                    0x39 => '(',
                    _ => return None,
                };
                if !is_composing && !matches!(shifted, '!' | '(') {
                    return None;
                }
                Some(KeyAction::Char { ch: shifted })
            } else if is_composing {
                Some(KeyAction::Char {
                    ch: (b'0' + (vk - VK_0) as u8) as char,
                })
            } else {
                None
            }
        }

        // Digit 0 (pass through when idle) / ')' (smart punct trigger)
        VK_0 => {
            if mods.shift {
                Some(KeyAction::Char { ch: ')' })
            } else if is_composing {
                Some(KeyAction::Char { ch: '0' })
            } else {
                None
            }
        }

        // US-layout OEM punctuation keys (including `;`, `'`, `` ` ``, `/`)
        VK_OEM_1 => Some(KeyAction::Char {
            ch: if mods.shift { ':' } else { ';' },
        }),
        VK_OEM_PLUS => {
            if mods.shift {
                is_composing.then_some(KeyAction::Char { ch: '+' })
            } else if !is_composing {
                None
            } else if !in_verbatim_or_cap {
                Some(KeyAction::PageNext)
            } else {
                Some(KeyAction::Char { ch: '=' })
            }
        }
        VK_OEM_COMMA => Some(KeyAction::Char {
            ch: if mods.shift { '<' } else { ',' },
        }),
        VK_OEM_MINUS => {
            if mods.shift {
                is_composing.then_some(KeyAction::Char { ch: '_' })
            } else if !is_composing {
                None
            } else if !in_verbatim_or_cap {
                Some(KeyAction::PagePrev)
            } else {
                Some(KeyAction::Char { ch: '-' })
            }
        }
        VK_OEM_PERIOD => Some(KeyAction::Char {
            ch: if mods.shift { '>' } else { '.' },
        }),
        VK_OEM_2 => Some(KeyAction::Char {
            ch: if mods.shift { '?' } else { '/' },
        }),
        VK_OEM_3 => {
            if mods.shift {
                is_composing.then_some(KeyAction::Char { ch: '~' })
            } else {
                Some(KeyAction::Char { ch: '`' })
            }
        }
        VK_OEM_4 => {
            if mods.shift {
                is_composing.then_some(KeyAction::Char { ch: '{' })
            } else {
                Some(KeyAction::Char { ch: '[' })
            }
        }
        VK_OEM_5 => is_composing.then_some(KeyAction::Char {
            ch: if mods.shift { '|' } else { '\\' },
        }),
        VK_OEM_6 => {
            if mods.shift {
                is_composing.then_some(KeyAction::Char { ch: '}' })
            } else {
                Some(KeyAction::Char { ch: ']' })
            }
        }
        VK_OEM_7 => Some(KeyAction::Char {
            ch: if mods.shift { '"' } else { '\'' },
        }),

        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_letters_with_shift_and_caps_lock() {
        let none = Modifiers::default();
        assert!(matches!(
            map_virtual_key(VK_A as usize, none, false, InputMode::Idle),
            Some(KeyAction::Char { ch: 'a' })
        ));

        let shift = Modifiers {
            shift: true,
            ..Default::default()
        };
        assert!(matches!(
            map_virtual_key(VK_A as usize, shift, false, InputMode::Idle),
            Some(KeyAction::Char { ch: 'A' })
        ));

        let both = Modifiers {
            shift: true,
            caps_lock: true,
            ..Default::default()
        };
        assert!(matches!(
            map_virtual_key(VK_A as usize, both, false, InputMode::Idle),
            Some(KeyAction::Char { ch: 'a' })
        ));
    }

    #[test]
    fn passes_through_ctrl_and_alt_shortcuts() {
        let ctrl = Modifiers {
            ctrl: true,
            ..Default::default()
        };
        let alt = Modifiers {
            alt: true,
            ..Default::default()
        };
        assert!(map_virtual_key(b'C' as usize, ctrl, true, InputMode::DualTrack).is_none());
        assert!(map_virtual_key(b'F' as usize, alt, true, InputMode::DualTrack).is_none());
        assert!(map_virtual_key(VK_SPACE as usize, ctrl, true, InputMode::DualTrack).is_none());
    }

    #[test]
    fn control_keys_only_captured_while_composing() {
        let none = Modifiers::default();
        assert!(map_virtual_key(VK_SPACE as usize, none, false, InputMode::Idle).is_none());
        assert!(map_virtual_key(VK_RETURN as usize, none, false, InputMode::Idle).is_none());
        assert!(map_virtual_key(VK_BACK as usize, none, false, InputMode::Idle).is_none());
        assert!(map_virtual_key(VK_ESCAPE as usize, none, false, InputMode::Idle).is_none());

        assert!(matches!(
            map_virtual_key(VK_SPACE as usize, none, true, InputMode::DualTrack),
            Some(KeyAction::Space)
        ));
        assert!(matches!(
            map_virtual_key(VK_RETURN as usize, none, true, InputMode::DualTrack),
            Some(KeyAction::Enter)
        ));
        assert!(matches!(
            map_virtual_key(VK_BACK as usize, none, true, InputMode::DualTrack),
            Some(KeyAction::Backspace)
        ));
        assert!(matches!(
            map_virtual_key(VK_ESCAPE as usize, none, true, InputMode::DualTrack),
            Some(KeyAction::Escape)
        ));
    }

    #[test]
    fn idle_digits_and_operators_pass_through_while_composing_digits_route_as_char() {
        let none = Modifiers::default();
        let shift = Modifiers {
            shift: true,
            ..Default::default()
        };

        // Idle bare digits 0..=9 pass through untouched
        for vk in VK_0..=VK_9 {
            assert!(
                map_virtual_key(vk as usize, none, false, InputMode::Idle).is_none(),
                "expected idle digit VK 0x{vk:X} to pass through"
            );
        }

        // Idle operators (-, =, +, _, @#$%^&*, \{}|~) pass through untouched
        for (vk, m) in [
            (VK_OEM_MINUS, none),
            (VK_OEM_PLUS, none),
            (VK_OEM_PLUS, shift),
            (VK_OEM_MINUS, shift),
            (0x32, shift), // @
            (0x33, shift), // #
            (0x34, shift), // $
            (0x35, shift), // %
            (0x36, shift), // ^
            (0x37, shift), // &
            (0x38, shift), // *
            (VK_OEM_5, none),
            (VK_OEM_5, shift),
            (VK_OEM_4, shift),
            (VK_OEM_6, shift),
            (VK_OEM_3, shift),
        ] {
            assert!(
                map_virtual_key(vk as usize, m, false, InputMode::Idle).is_none(),
                "expected idle operator VK 0x{vk:X} (shift={}) to pass through",
                m.shift
            );
        }

        // Composing digits route as KeyAction::Char so Session handles mode-aware selection/verbatim
        assert!(matches!(
            map_virtual_key(VK_1 as usize, none, true, InputMode::DualTrack),
            Some(KeyAction::Char { ch: '1' })
        ));
        assert!(matches!(
            map_virtual_key(VK_1 as usize, none, true, InputMode::VerbatimSpan),
            Some(KeyAction::Char { ch: '1' })
        ));
        assert!(matches!(
            map_virtual_key(VK_0 as usize, none, true, InputMode::CapSpan),
            Some(KeyAction::Char { ch: '0' })
        ));
    }

    #[test]
    fn maps_tiger_special_punctuation() {
        let none = Modifiers::default();
        assert!(matches!(
            map_virtual_key(VK_OEM_1 as usize, none, true, InputMode::DualTrack),
            Some(KeyAction::Char { ch: ';' })
        ));
        assert!(matches!(
            map_virtual_key(VK_OEM_7 as usize, none, true, InputMode::DualTrack),
            Some(KeyAction::Char { ch: '\'' })
        ));
        assert!(matches!(
            map_virtual_key(VK_OEM_3 as usize, none, true, InputMode::DualTrack),
            Some(KeyAction::Char { ch: '`' })
        ));
        assert!(matches!(
            map_virtual_key(VK_OEM_2 as usize, none, true, InputMode::DualTrack),
            Some(KeyAction::Char { ch: '/' })
        ));
    }

    #[test]
    fn paging_keys_respect_composing_and_verbatim_or_cap_mode() {
        let none = Modifiers::default();
        let shift = Modifiers {
            shift: true,
            ..Default::default()
        };

        // PageDown / PageUp pass through when idle, page while composing.
        assert!(map_virtual_key(VK_NEXT as usize, none, false, InputMode::Idle).is_none());
        assert!(map_virtual_key(VK_PRIOR as usize, none, false, InputMode::Idle).is_none());
        assert!(matches!(
            map_virtual_key(VK_NEXT as usize, none, true, InputMode::DualTrack),
            Some(KeyAction::PageNext)
        ));
        assert!(matches!(
            map_virtual_key(VK_PRIOR as usize, none, true, InputMode::DualTrack),
            Some(KeyAction::PagePrev)
        ));

        // Unshifted `=` / `-` page in DualSentence, emit literal chars in VerbatimSpan / CapSpan,
        // pass through when idle, and emit `+` / `_` when shifted while composing.
        assert!(matches!(
            map_virtual_key(VK_OEM_PLUS as usize, none, true, InputMode::DualTrack),
            Some(KeyAction::PageNext)
        ));
        assert!(matches!(
            map_virtual_key(VK_OEM_MINUS as usize, none, true, InputMode::DualTrack),
            Some(KeyAction::PagePrev)
        ));
        assert!(matches!(
            map_virtual_key(VK_OEM_PLUS as usize, none, true, InputMode::VerbatimSpan),
            Some(KeyAction::Char { ch: '=' })
        ));
        assert!(matches!(
            map_virtual_key(VK_OEM_MINUS as usize, none, true, InputMode::VerbatimSpan),
            Some(KeyAction::Char { ch: '-' })
        ));
        assert!(matches!(
            map_virtual_key(VK_OEM_PLUS as usize, none, true, InputMode::CapSpan),
            Some(KeyAction::Char { ch: '=' })
        ));
        assert!(matches!(
            map_virtual_key(VK_OEM_MINUS as usize, none, true, InputMode::CapSpan),
            Some(KeyAction::Char { ch: '-' })
        ));
        assert!(map_virtual_key(VK_OEM_PLUS as usize, none, false, InputMode::Idle).is_none());
        assert!(map_virtual_key(VK_OEM_MINUS as usize, none, false, InputMode::Idle).is_none());
        assert!(matches!(
            map_virtual_key(VK_OEM_PLUS as usize, shift, true, InputMode::DualTrack),
            Some(KeyAction::Char { ch: '+' })
        ));
        assert!(matches!(
            map_virtual_key(VK_OEM_MINUS as usize, shift, true, InputMode::DualTrack),
            Some(KeyAction::Char { ch: '_' })
        ));
    }
}
