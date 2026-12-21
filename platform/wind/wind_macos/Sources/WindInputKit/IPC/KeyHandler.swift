// Modified 2026-12-14 for tiger-mixed-ime: add layout-aware ASCII -> Windows VK
// resolution in encodeKeyEvent for non-QWERTY layouts (Dvorak, Colemak, ISO, JIS).
import Carbon.HIToolbox
import Cocoa


// KeyHandler — 把 NSEvent 翻译成服务端期望的 KeyEvent payload.
//
// 设计要点:
//   - 服务端把按键当 Windows VK 编码处理 (跨平台镜像), 因此 macOS 这边需要把
//     NSEvent.keyCode (Carbon kVK_*) 映射到 Win VK_*.
//   - Modifier 也按 Win 端 ModShift/ModCtrl/ModAlt/ModWin 的 bit 位编码.
//   - macOS 上 Cmd ↔ Win 端 ModWin (Apple 物理 Cmd 键 ≈ Win 键的角色).
//   - 不在这一层做任何"中英判定"逻辑; 让服务端决定怎么处理.
public enum KeyHandler {

    /// 把 NSEvent.keyCode (Carbon kVK_*) 翻译为 Win VK_*.
    /// 未覆盖的键返回 0; 调用方需要丢弃或按 PassThrough 走.
    public static func toWindowsVK(_ macKeyCode: UInt16) -> UInt32 {
        // 映射表参考 Carbon HIToolbox/Events.h 与 Windows VK_* 常量.
        // 注: macOS 字母键 keyCode 与字母在 ASCII 中的位置无关 (历史原因).
        switch macKeyCode {
        // 字母 A-Z (按 keyCode 顺序填表; ASCII 'A'=0x41)
        case 0x00: return 0x41 // A
        case 0x0B: return 0x42 // B
        case 0x08: return 0x43 // C
        case 0x02: return 0x44 // D
        case 0x0E: return 0x45 // E
        case 0x03: return 0x46 // F
        case 0x05: return 0x47 // G
        case 0x04: return 0x48 // H
        case 0x22: return 0x49 // I
        case 0x26: return 0x4A // J
        case 0x28: return 0x4B // K
        case 0x25: return 0x4C // L
        case 0x2E: return 0x4D // M
        case 0x2D: return 0x4E // N
        case 0x1F: return 0x4F // O
        case 0x23: return 0x50 // P
        case 0x0C: return 0x51 // Q
        case 0x0F: return 0x52 // R
        case 0x01: return 0x53 // S
        case 0x11: return 0x54 // T
        case 0x20: return 0x55 // U
        case 0x09: return 0x56 // V
        case 0x0D: return 0x57 // W
        case 0x07: return 0x58 // X
        case 0x10: return 0x59 // Y
        case 0x06: return 0x5A // Z

        // 顶排数字 0-9 (Carbon kVK_ANSI_0..9, 注意 0 在 9 之后)
        case 0x1D: return 0x30 // 0
        case 0x12: return 0x31 // 1
        case 0x13: return 0x32 // 2
        case 0x14: return 0x33 // 3
        case 0x15: return 0x34 // 4
        case 0x17: return 0x35 // 5
        case 0x16: return 0x36 // 6
        case 0x1A: return 0x37 // 7
        case 0x1C: return 0x38 // 8
        case 0x19: return 0x39 // 9

        // 控制键
        case 0x33: return 0x08 // VK_BACK (Delete on Mac keyboard)
        case 0x30: return 0x09 // VK_TAB
        case 0x24: return 0x0D // VK_RETURN
        case 0x35: return 0x1B // VK_ESCAPE
        case 0x31: return 0x20 // VK_SPACE
        case 0x75: return 0x2E // VK_DELETE (Forward Delete)
        case 0x73: return 0x24 // VK_HOME
        case 0x77: return 0x23 // VK_END
        case 0x74: return 0x21 // VK_PRIOR (Page Up)
        case 0x79: return 0x22 // VK_NEXT  (Page Down)
        case 0x7B: return 0x25 // VK_LEFT
        case 0x7E: return 0x26 // VK_UP
        case 0x7C: return 0x27 // VK_RIGHT
        case 0x7D: return 0x28 // VK_DOWN
        // 功能键只收 F1（注释切换键的出厂值）。其余 F 键不映射：映射了组字中就会送到服务端、
        // 被当作组字中的非字符键吃掉，改变它们在宿主里的原义。
        case 0x7A: return 0x70 // VK_F1

        // 标点 / OEM
        case 0x29: return 0xBA // VK_OEM_1   ;:
        case 0x18: return 0xBB // VK_OEM_PLUS  =+
        case 0x2B: return 0xBC // VK_OEM_COMMA ,<
        case 0x1B: return 0xBD // VK_OEM_MINUS -_
        case 0x2F: return 0xBE // VK_OEM_PERIOD .>
        case 0x2C: return 0xBF // VK_OEM_2   /?
        case 0x32: return 0xC0 // VK_OEM_3   `~
        case 0x21: return 0xDB // VK_OEM_4   [{
        case 0x2A: return 0xDC // VK_OEM_5   \|
        case 0x1E: return 0xDD // VK_OEM_6   ]}
        case 0x27: return 0xDE // VK_OEM_7   '"

        // 小键盘 (kVK_ANSI_Keypad*) 必须映射成 VK_NUMPAD* 而不是主键盘数字: input.numpad_behavior
        // 的归一化在服务端 (`numpad_to_main` 只认 0x60..0x69), 就地折算等于把那个开关架空。
        // macOS 没有 NumLock (小键盘恒出数字), 不像 Windows 还要分 VK_HOME/VK_END 一路。
        case 0x52: return 0x60 // VK_NUMPAD0
        case 0x53: return 0x61 // VK_NUMPAD1
        case 0x54: return 0x62 // VK_NUMPAD2
        case 0x55: return 0x63 // VK_NUMPAD3
        case 0x56: return 0x64 // VK_NUMPAD4
        case 0x57: return 0x65 // VK_NUMPAD5
        case 0x58: return 0x66 // VK_NUMPAD6
        case 0x59: return 0x67 // VK_NUMPAD7
        case 0x5B: return 0x68 // VK_NUMPAD8 (注: 0x5A 是 F20, 不是小键盘)
        case 0x5C: return 0x69 // VK_NUMPAD9
        case 0x43: return 0x6A // VK_MULTIPLY *
        case 0x45: return 0x6B // VK_ADD      +
        case 0x4E: return 0x6D // VK_SUBTRACT -
        case 0x41: return 0x6E // VK_DECIMAL  .
        case 0x4B: return 0x6F // VK_DIVIDE   /
        case 0x4C: return 0x0D // 小键盘 Enter → VK_RETURN (与 Windows 同, 那边也不单列)
        // 刻意不映射: KeypadClear(0x47) 在 Windows 对位 NumLock, macOS 无此语义;
        // KeypadEquals(0x51) 在 Windows 没有对应键。保持 VK=0 透传, 好过映射到语义不同的键。

        default:
            return 0
        }
    }

    /// 把 NSEvent.modifierFlags 编码为服务端的 Win 风格 modifier bit 位.
    /// macOS Cmd 映射为 Win ModWin (与 Win 端 ModWin 0x0008 一致).
    public static func toModifiers(_ flags: NSEvent.ModifierFlags) -> UInt32 {
        var m: UInt32 = 0
        // 0x0001 ModShift / 0x0002 ModCtrl / 0x0004 ModAlt / 0x0008 ModWin
        if flags.contains(.shift)    { m |= 0x0001 }
        if flags.contains(.control)  { m |= 0x0002 }
        if flags.contains(.option)   { m |= 0x0004 }
        if flags.contains(.command)  { m |= 0x0008 }
        // CapsLock 由 Toggles 字段单独表达 (0x0100 ModCapsLock 是 hotkey hash 用,
        // KeyEvent 走 Toggles), 这里不放进 modifiers.
        return m
    }

    /// 这一键是否带宿主快捷键修饰键 (⌘ / ⌃ / ⌥)。
    ///
    /// 这类键先问服务 (热键表在那边), 但未命中热键时必须交还宿主 (⌘C/⌘V 等),
    /// 判定在 `BridgeResponseRouter.apply(hostShortcut:)` 落地。
    /// Shift 不算: Shift+字母/标点都是正经输入。
    public static func isHostShortcut(_ flags: NSEvent.ModifierFlags) -> Bool {
        return flags.contains(.command) || flags.contains(.control) || flags.contains(.option)
    }

    /// 判断物理 keyCode 是否为小键盘 (0x41...0x5C) 或控制/导航/功能键 (不走字符布局重映射)。
    public static func isKeypadOrControlKeyCode(_ macKeyCode: UInt16) -> Bool {
        if (0x41...0x5C).contains(macKeyCode) { return true }
        if (0x60...0x7E).contains(macKeyCode) { return true }
        switch macKeyCode {
        case 0x24, 0x30, 0x31, 0x33, 0x35: // Return, Tab, Space, Backspace, Escape
            return true
        default:
            return false
        }
    }

    /// 把键盘布局翻译出的单个可打印 ASCII 字符映射为服务端 `vk_to_ascii` 期望的 `(Win VK, 是否带 Shift)`。
    /// 字母键返回 `shiftedSymbol = nil`，保留物理 Shift / CapsLock 原有修饰位。
    public static func asciiToWindowsVK(_ scalar: UnicodeScalar) -> (vk: UInt32, shiftedSymbol: Bool?)? {
        let v = scalar.value
        if (0x61...0x7A).contains(v) { // a-z
            return (0x41 + (v - 0x61), nil)
        }
        if (0x41...0x5A).contains(v) { // A-Z
            return (0x41 + (v - 0x41), nil)
        }
        if (0x30...0x39).contains(v) { // 0-9
            return (0x30 + (v - 0x30), false)
        }
        switch scalar {
        // 标准 OEM 标点（未按 Shift 态）
        case ";":  return (0xBA, false) // VK_OEM_1
        case "=":  return (0xBB, false) // VK_OEM_PLUS
        case ",":  return (0xBC, false) // VK_OEM_COMMA
        case "-":  return (0xBD, false) // VK_OEM_MINUS
        case ".":  return (0xBE, false) // VK_OEM_PERIOD
        case "/":  return (0xBF, false) // VK_OEM_2
        case "`":  return (0xC0, false) // VK_OEM_3
        case "[":  return (0xDB, false) // VK_OEM_4
        case "\\": return (0xDC, false) // VK_OEM_5
        case "]":  return (0xDD, false) // VK_OEM_6
        case "'":  return (0xDE, false) // VK_OEM_7
        // 标准 OEM 标点与顶排数字在 Shift (或 JIS/ISO 独立键位) 下产出的 ASCII 符号：
        // 优先用 `NSEvent.characters`（IMKit 下 `charactersIgnoringModifiers` 可能不含 Shift），
        // 同步对齐 ModShift 位让服务端 `vk_to_ascii` 还原出用户键盘布局真实打出的字符（如 Dvorak `:`、JIS `"` / `_` / `^`）。
        case ":":  return (0xBA, true)
        case "+":  return (0xBB, true)
        case "<":  return (0xBC, true)
        case "_":  return (0xBD, true)
        case ">":  return (0xBE, true)
        case "?":  return (0xBF, true)
        case "~":  return (0xC0, true)
        case "{":  return (0xDB, true)
        case "|":  return (0xDC, true)
        case "}":  return (0xDD, true)
        case "\"": return (0xDE, true)
        case ")":  return (0x30, true)
        case "!":  return (0x31, true)
        case "@":  return (0x32, true)
        case "#":  return (0x33, true)
        case "$":  return (0x34, true)
        case "%":  return (0x35, true)
        case "^":  return (0x36, true)
        case "&":  return (0x37, true)
        case "*":  return (0x38, true)
        case "(":  return (0x39, true)
        default:
            return nil
        }
    }

    /// 使用当前（或指定的）键盘布局 `'uchr'` 数据，在 `kUCKeyTranslateNoDeadKeysMask` 下把物理
    /// `keyCode` + `Shift`/`CapsLock` 翻译成非死键独立字符，供死键在 `characters` 和
    /// `characters(byApplyingModifiers:)` 均为空串时准确还原布局字符并保留真实 Shift 语义。
    public static func translateKeyCodeWithoutDeadKeys(_ keyCode: UInt16,
                                                       modifierFlags: NSEvent.ModifierFlags,
                                                       layoutData: Data? = nil) -> String? {
        let resolvedData: Data
        if let explicit = layoutData {
            resolvedData = explicit
        } else {
            guard Thread.isMainThread,
                  let source = TISCopyCurrentKeyboardLayoutInputSource()?.takeRetainedValue(),
                  let rawPtr = TISGetInputSourceProperty(source, kTISPropertyUnicodeKeyLayoutData) else {
                return nil
            }
            resolvedData = Unmanaged<CFData>.fromOpaque(rawPtr).takeUnretainedValue() as Data
        }

        var modState: UInt32 = 0
        if modifierFlags.contains(.shift) {
            modState |= UInt32((shiftKey >> 8) & 0xFF)
        }
        if modifierFlags.contains(.capsLock) {
            modState |= UInt32((alphaLock >> 8) & 0xFF)
        }

        return resolvedData.withUnsafeBytes { rawBuf -> String? in
            guard rawBuf.count >= MemoryLayout<UCKeyboardLayout>.size,
                  let ptr = rawBuf.baseAddress?.assumingMemoryBound(to: UCKeyboardLayout.self) else {
                return nil
            }
            var deadKeyState: UInt32 = 0
            var chars = [UniChar](repeating: 0, count: 8)
            var actualLength = 0
            let status = UCKeyTranslate(
                ptr,
                keyCode,
                UInt16(kUCKeyActionDown),
                modState,
                UInt32(LMGetKbdType()),
                OptionBits(kUCKeyTranslateNoDeadKeysMask),
                &deadKeyState,
                chars.count,
                &actualLength,
                &chars)
            guard status == noErr, actualLength > 0 else { return nil }
            return String(utf16CodeUnits: chars, count: actualLength)
        }
    }

    /// 从 `NSEvent` 提取当前键盘布局在「仅考虑 Shift / CapsLock」下实际产出的字符。
    ///
    /// IMKit 下 `event.charactersIgnoringModifiers` 对标点与顶排数字可能不含 Shift 效果（如 `Shift + /`
    /// 仍返回 `"/"`），直接喂给 `resolveLayoutVK` 会误清 `ModShift` 而变成未按 Shift 的 `/`（触发快符模式）。
    /// 非宿主快捷键时优先取 `event.characters`；若按下 Shift 但 `event.characters` 仍与无修饰字符相同
    /// （异常合成事件）或为空（死键），再依次通过 `characters(byApplyingModifiers:)` 与
    /// `UCKeyTranslate(..., kUCKeyTranslateNoDeadKeysMask, ...)` 按当前布局重算。
    public static func layoutCharacters(for event: NSEvent) -> String? {
        guard event.type == .keyDown || event.type == .keyUp else { return nil }
        let flags = event.modifierFlags
        if isHostShortcut(flags) || isKeypadOrControlKeyCode(event.keyCode) {
            return nil
        }
        let inputMods = flags.intersection([.shift, .capsLock])
        if let chars = event.characters, !chars.isEmpty {
            if flags.contains(.shift),
               let unshifted = event.characters(byApplyingModifiers: []),
               chars == unshifted {
                if let shifted = event.characters(byApplyingModifiers: inputMods),
                   !shifted.isEmpty,
                   shifted != chars {
                    return shifted
                }
                if let translated = translateKeyCodeWithoutDeadKeys(event.keyCode, modifierFlags: inputMods),
                   !translated.isEmpty,
                   translated != chars {
                    return translated
                }
            }
            return chars
        }
        if let applied = event.characters(byApplyingModifiers: inputMods), !applied.isEmpty {
            return applied
        }
        if let translated = translateKeyCodeWithoutDeadKeys(event.keyCode, modifierFlags: inputMods),
           !translated.isEmpty {
            return translated
        }
        return nil
    }

    /// 结合当前键盘布局 (`characters` / `charactersIgnoringModifiers`) 与物理 `keyCode` 解析 `(Win VK, modifiers)`。
    /// 非宿主快捷键且非小键盘/控制键时优先按布局产出的 ASCII 字符映射，支持 Dvorak / Colemak / ISO / JIS。
    public static func resolveLayoutVK(keyCode: UInt16,
                                       modifierFlags: NSEvent.ModifierFlags,
                                       characters: String? = nil,
                                       charactersIgnoringModifiers: String?) -> (vk: UInt32, modifiers: UInt32) {
        var mods = toModifiers(modifierFlags)
        guard !isHostShortcut(modifierFlags),
              !isKeypadOrControlKeyCode(keyCode) else {
            return (toWindowsVK(keyCode), mods)
        }

        if let chars = characters, !chars.isEmpty {
            if chars.unicodeScalars.count == 1,
               let scalar = chars.unicodeScalars.first,
               let mapped = asciiToWindowsVK(scalar) {
                if let needShift = mapped.shiftedSymbol {
                    if needShift {
                        mods |= 0x0001
                    } else {
                        mods &= ~UInt32(0x0001)
                    }
                }
                return (mapped.vk, mods)
            }
            // 非 ASCII（如全角标点、重音符或死键独立符）直接回退物理键码并保留真实 Shift 位，
            // 避免再读可能丢失 Shift 的 `charactersIgnoringModifiers`。
            return (toWindowsVK(keyCode), mods)
        }

        if let chars = charactersIgnoringModifiers,
           chars.unicodeScalars.count == 1,
           let scalar = chars.unicodeScalars.first,
           let mapped = asciiToWindowsVK(scalar) {
            if let needShift = mapped.shiftedSymbol {
                if needShift {
                    mods |= 0x0001
                } else {
                    mods &= ~UInt32(0x0001)
                }
            }
            return (mapped.vk, mods)
        }
        return (toWindowsVK(keyCode), mods)
    }

    /// 把 NSEvent 编码成可发送的 KeyEvent 帧字节 (含 header).
    /// `seq` 由调用方维护自增, 用于服务端 stale 检测.
    ///
    /// `prevChar`: 光标前一字符 (UTF-16, 0 = 不可用), 服务端据此判「数字后智能标点」。
    /// 传 `router.digitTracker.prevChar` (见 [`SmartPunctDigitTracker`]); 不要在这里读宿主文档,
    /// 跨进程同步调用每键都读会压在按键延迟上。
    ///
    /// `seqChar`: 输入序列末字符代表值, 传 `router.seqTracker.seqChar`（见 [`InputSequenceTracker`]）。
    public static func encodeKeyEvent(_ event: NSEvent, seq: UInt16, prevChar: UInt16 = 0,
                                      seqChar: UInt16 = 0) -> Data? {
        let kind: KeyEventType
        switch event.type {
        case .keyDown: kind = .down
        case .keyUp:   kind = .up
        default:       return nil
        }

        let (vk, mods) = resolveLayoutVK(
            keyCode: event.keyCode,
            modifierFlags: event.modifierFlags,
            characters: layoutCharacters(for: event),
            charactersIgnoringModifiers: nil)
        // VK==0 的键我们不发, 让 IMKit 自行 PassThrough.
        // (Modifier keys 本身的 keyDown/keyUp 在 IMKit 通常以 .flagsChanged 走, 这里 nil)
        guard vk != 0 else { return nil }

        var toggles: UInt8 = 0
        if event.modifierFlags.contains(.capsLock) {
            toggles |= 0x01 // ToggleCapsLock
        }

        let payload = KeyEventPayload(
            keyCode: vk,
            scanCode: 0,             // macOS 不暴露 PS/2 scan code; 留 0
            modifiers: mods,
            eventType: kind,
            toggles: toggles,
            eventSeq: seq,
            prevChar: prevChar,
            seqChar: seqChar
        )
        return BinaryCodec.encodeKeyEventFrame(payload)
    }
}
