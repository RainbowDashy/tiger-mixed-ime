//! 虚拟键码常量（Windows Virtual-Key Codes）。
//! 统一在此定义，杜绝散落各处的 `0xBA` 之类裸十六进制字面量。

pub const VK_SEMICOLON: u32 = 0xBA; // ; :  VK_OEM_1
pub const VK_EQUAL: u32 = 0xBB; // = +  VK_OEM_PLUS
pub const VK_COMMA: u32 = 0xBC; // , <  VK_OEM_COMMA
pub const VK_MINUS: u32 = 0xBD; // - _  VK_OEM_MINUS
pub const VK_PERIOD: u32 = 0xBE; // . >  VK_OEM_PERIOD
pub const VK_SLASH: u32 = 0xBF; // / ?  VK_OEM_2
pub const VK_BACKTICK: u32 = 0xC0; // ` ~  VK_OEM_3
pub const VK_LBRACKET: u32 = 0xDB; // [ {  VK_OEM_4
pub const VK_BACKSLASH: u32 = 0xDC; // \ |  VK_OEM_5
pub const VK_RBRACKET: u32 = 0xDD; // ] }  VK_OEM_6
pub const VK_QUOTE: u32 = 0xDE; // ' "  VK_OEM_7

// 控制 / 编辑 / 导航虚拟键码。
pub const VK_BACK: u32 = 0x08; // 退格
pub const VK_TAB: u32 = 0x09;
pub const VK_RETURN: u32 = 0x0D; // 回车
pub const VK_ESCAPE: u32 = 0x1B;
pub const VK_SPACE: u32 = 0x20;
pub const VK_PRIOR: u32 = 0x21; // PageUp
pub const VK_NEXT: u32 = 0x22; // PageDown
pub const VK_END: u32 = 0x23;
pub const VK_HOME: u32 = 0x24;
pub const VK_LEFT: u32 = 0x25;
pub const VK_UP: u32 = 0x26;
pub const VK_RIGHT: u32 = 0x27;
pub const VK_DOWN: u32 = 0x28;
pub const VK_DELETE: u32 = 0x2E; // 前删（光标后一字符）
pub const VK_INSERT: u32 = 0x2D;
// 功能键 F1..=F24 与小键盘，连号。
pub const VK_F1: u32 = 0x70;
pub const VK_F24: u32 = 0x87;
pub const VK_NUMPAD0: u32 = 0x60;
pub const VK_NUMPAD9: u32 = 0x69;
pub const VK_MULTIPLY: u32 = 0x6A;
pub const VK_ADD: u32 = 0x6B;
pub const VK_SUBTRACT: u32 = 0x6D;
pub const VK_DECIMAL: u32 = 0x6E;
pub const VK_DIVIDE: u32 = 0x6F;
// 字母 / 数字区间端点（VK 与 ASCII 大写/数字一致）。
pub const VK_A: u32 = 0x41;
pub const VK_Z: u32 = 0x5A;
pub const VK_0: u32 = 0x30;
pub const VK_9: u32 = 0x39;
pub const VK_1: u32 = 0x31;
// 通用 Shift 键码（WebView2 / Chromium / 合成事件可能只报 0x10 而不区分左右）。
pub const VK_SHIFT: u32 = 0x10;
// 纯修饰键的左右具体键码（0xA0..=0xA3）。
pub const VK_LSHIFT: u32 = 0xA0;
pub const VK_RSHIFT: u32 = 0xA1;
pub const VK_LCONTROL: u32 = 0xA2;
pub const VK_RCONTROL: u32 = 0xA3;
/// CapsLock。
pub const VK_CAPITAL: u32 = 0x14;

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
    if (VK_A..=VK_Z).contains(&vk) {
        let base = (b'a' + (vk - VK_A) as u8) as char;
        let upper = shift ^ caps_lock;
        return Some(if upper { base.to_ascii_uppercase() } else { base });
    }
    if (VK_0..=VK_9).contains(&vk) {
        const SHIFTED: [char; 10] = [')', '!', '@', '#', '$', '%', '^', '&', '*', '('];
        let idx = (vk - VK_0) as usize;
        return Some(if shift {
            SHIFTED[idx]
        } else {
            (b'0' + idx as u8) as char
        });
    }
    if (VK_NUMPAD0..=VK_NUMPAD9).contains(&vk) {
        return Some((b'0' + (vk - VK_NUMPAD0) as u8) as char);
    }
    match vk {
        VK_MULTIPLY => return Some('*'),
        VK_ADD => return Some('+'),
        VK_SUBTRACT => return Some('-'),
        VK_DECIMAL => return Some('.'),
        VK_DIVIDE => return Some('/'),
        _ => {}
    }
    let pair = match vk {
        VK_SEMICOLON => (';', ':'),
        VK_EQUAL => ('=', '+'),
        VK_COMMA => (',', '<'),
        VK_MINUS => ('-', '_'),
        VK_PERIOD => ('.', '>'),
        VK_SLASH => ('/', '?'),
        VK_BACKTICK => ('`', '~'),
        VK_LBRACKET => ('[', '{'),
        VK_BACKSLASH => ('\\', '|'),
        VK_RBRACKET => (']', '}'),
        VK_QUOTE => ('\'', '"'),
        _ => return None,
    };
    Some(if shift { pair.1 } else { pair.0 })
}
