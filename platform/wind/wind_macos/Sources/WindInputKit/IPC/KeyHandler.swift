import Carbon.HIToolbox
import Cocoa

/// Translates `NSEvent` into cross-platform Windows VK + modifier `KeyEventPayload` frames.
public enum KeyHandler {

    private static let macToWinVK: [UInt16: UInt32] = [
        // A-Z
        0x00: 0x41, 0x0B: 0x42, 0x08: 0x43, 0x02: 0x44, 0x0E: 0x45, 0x03: 0x46, 0x05: 0x47,
        0x04: 0x48, 0x22: 0x49, 0x26: 0x4A, 0x28: 0x4B, 0x25: 0x4C, 0x2E: 0x4D, 0x2D: 0x4E,
        0x1F: 0x4F, 0x23: 0x50, 0x0C: 0x51, 0x0F: 0x52, 0x01: 0x53, 0x11: 0x54, 0x20: 0x55,
        0x09: 0x56, 0x0D: 0x57, 0x07: 0x58, 0x10: 0x59, 0x06: 0x5A,
        // Top-row digits 0-9
        0x1D: 0x30, 0x12: 0x31, 0x13: 0x32, 0x14: 0x33, 0x15: 0x34,
        0x17: 0x35, 0x16: 0x36, 0x1A: 0x37, 0x1C: 0x38, 0x19: 0x39,
        // Control / navigation / F1 only
        0x33: 0x08, 0x30: 0x09, 0x24: 0x0D, 0x35: 0x1B, 0x31: 0x20, 0x75: 0x2E, 0x73: 0x24,
        0x77: 0x23, 0x74: 0x21, 0x79: 0x22, 0x7B: 0x25, 0x7E: 0x26, 0x7C: 0x27, 0x7D: 0x28, 0x7A: 0x70,
        // OEM punctuation
        0x29: 0xBA, 0x18: 0xBB, 0x2B: 0xBC, 0x1B: 0xBD, 0x2F: 0xBE, 0x2C: 0xBF,
        0x32: 0xC0, 0x21: 0xDB, 0x2A: 0xDC, 0x1E: 0xDD, 0x27: 0xDE,
        // Numpad (preserve VK_NUMPAD* so server-side numpad_behavior works; 0x5A=F20, 0x47/0x51 unmapped)
        0x52: 0x60, 0x53: 0x61, 0x54: 0x62, 0x55: 0x63, 0x56: 0x64,
        0x57: 0x65, 0x58: 0x66, 0x59: 0x67, 0x5B: 0x68, 0x5C: 0x69,
        0x43: 0x6A, 0x45: 0x6B, 0x4E: 0x6D, 0x41: 0x6E, 0x4B: 0x6F, 0x4C: 0x0D,
    ]

    private static let asciiSymbolMap: [UnicodeScalar: (UInt32, Bool)] = [
        ";": (0xBA, false), "=": (0xBB, false), ",": (0xBC, false), "-": (0xBD, false),
        ".": (0xBE, false), "/": (0xBF, false), "`": (0xC0, false), "[": (0xDB, false),
        "\\": (0xDC, false), "]": (0xDD, false), "'": (0xDE, false),
        ":": (0xBA, true), "+": (0xBB, true), "<": (0xBC, true), "_": (0xBD, true),
        ">": (0xBE, true), "?": (0xBF, true), "~": (0xC0, true), "{": (0xDB, true),
        "|": (0xDC, true), "}": (0xDD, true), "\"": (0xDE, true),
        ")": (0x30, true), "!": (0x31, true), "@": (0x32, true), "#": (0x33, true), "$": (0x34, true),
        "%": (0x35, true), "^": (0x36, true), "&": (0x37, true), "*": (0x38, true), "(": (0x39, true),
    ]

    public static func toWindowsVK(_ macKeyCode: UInt16) -> UInt32 {
        macToWinVK[macKeyCode] ?? 0
    }

    public static func toModifiers(_ flags: NSEvent.ModifierFlags) -> UInt32 {
        var m: UInt32 = 0
        if flags.contains(.shift)   { m |= 0x0001 }
        if flags.contains(.control) { m |= 0x0002 }
        if flags.contains(.option)  { m |= 0x0004 }
        if flags.contains(.command) { m |= 0x0008 }
        return m
    }

    public static func isHostShortcut(_ flags: NSEvent.ModifierFlags) -> Bool {
        flags.contains(.command) || flags.contains(.control) || flags.contains(.option)
    }

    public static func isKeypadOrControlKeyCode(_ macKeyCode: UInt16) -> Bool {
        if (0x41...0x5C).contains(macKeyCode) || (0x60...0x7E).contains(macKeyCode) { return true }
        switch macKeyCode {
        case 0x24, 0x30, 0x31, 0x33, 0x35: return true
        default: return false
        }
    }

    public static func asciiToWindowsVK(_ scalar: UnicodeScalar) -> (vk: UInt32, shiftedSymbol: Bool?)? {
        let v = scalar.value
        if (0x61...0x7A).contains(v) { return (0x41 + (v - 0x61), nil) }
        if (0x41...0x5A).contains(v) { return (0x41 + (v - 0x41), nil) }
        if (0x30...0x39).contains(v) { return (0x30 + (v - 0x30), false) }
        if let entry = asciiSymbolMap[scalar] { return (entry.0, entry.1) }
        return nil
    }

    /// Translates `keyCode` under `'uchr'` with `kUCKeyTranslateNoDeadKeysMask` to recover dead-key ASCII chars.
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
        if modifierFlags.contains(.shift)    { modState |= UInt32((shiftKey >> 8) & 0xFF) }
        if modifierFlags.contains(.capsLock) { modState |= UInt32((alphaLock >> 8) & 0xFF) }

        return resolvedData.withUnsafeBytes { rawBuf -> String? in
            guard rawBuf.count >= MemoryLayout<UCKeyboardLayout>.size,
                  let ptr = rawBuf.baseAddress?.assumingMemoryBound(to: UCKeyboardLayout.self) else {
                return nil
            }
            var deadKeyState: UInt32 = 0
            var chars = [UniChar](repeating: 0, count: 8)
            var actualLength = 0
            let status = UCKeyTranslate(
                ptr, keyCode, UInt16(kUCKeyActionDown), modState,
                UInt32(LMGetKbdType()), OptionBits(kUCKeyTranslateNoDeadKeysMask),
                &deadKeyState, chars.count, &actualLength, &chars)
            guard status == noErr, actualLength > 0 else { return nil }
            return String(utf16CodeUnits: chars, count: actualLength)
        }
    }

    public static func layoutCharacters(for event: NSEvent) -> String? {
        guard event.type == .keyDown || event.type == .keyUp else { return nil }
        let flags = event.modifierFlags
        if isHostShortcut(flags) || isKeypadOrControlKeyCode(event.keyCode) { return nil }
        let inputMods = flags.intersection([.shift, .capsLock])
        if let chars = event.characters, !chars.isEmpty {
            if flags.contains(.shift),
               let unshifted = event.characters(byApplyingModifiers: []),
               chars == unshifted {
                if let shifted = event.characters(byApplyingModifiers: inputMods), !shifted.isEmpty, shifted != chars {
                    return shifted
                }
                if let translated = translateKeyCodeWithoutDeadKeys(event.keyCode, modifierFlags: inputMods),
                   !translated.isEmpty, translated != chars {
                    return translated
                }
            }
            return chars
        }
        if let applied = event.characters(byApplyingModifiers: inputMods), !applied.isEmpty { return applied }
        if let translated = translateKeyCodeWithoutDeadKeys(event.keyCode, modifierFlags: inputMods), !translated.isEmpty {
            return translated
        }
        return nil
    }

    private static func mapASCII(_ chars: String, baseMods: UInt32) -> (vk: UInt32, modifiers: UInt32)? {
        guard chars.unicodeScalars.count == 1,
              let scalar = chars.unicodeScalars.first,
              let mapped = asciiToWindowsVK(scalar) else { return nil }
        var mods = baseMods
        if let needShift = mapped.shiftedSymbol {
            if needShift { mods |= 0x0001 } else { mods &= ~UInt32(0x0001) }
        }
        return (mapped.vk, mods)
    }

    public static func resolveLayoutVK(keyCode: UInt16,
                                       modifierFlags: NSEvent.ModifierFlags,
                                       characters: String? = nil,
                                       charactersIgnoringModifiers: String?) -> (vk: UInt32, modifiers: UInt32) {
        let mods = toModifiers(modifierFlags)
        guard !isHostShortcut(modifierFlags), !isKeypadOrControlKeyCode(keyCode) else {
            return (toWindowsVK(keyCode), mods)
        }
        if let chars = characters, !chars.isEmpty {
            // Non-ASCII chars fall back directly to physical keyCode + real Shift (never unshifted raw chars).
            return mapASCII(chars, baseMods: mods) ?? (toWindowsVK(keyCode), mods)
        }
        if let chars = charactersIgnoringModifiers, let mapped = mapASCII(chars, baseMods: mods) {
            return mapped
        }
        return (toWindowsVK(keyCode), mods)
    }

    public static func encodeKeyEvent(_ event: NSEvent, seq: UInt16, prevChar: UInt16 = 0) -> Data? {
        let kind: KeyEventType
        switch event.type {
        case .keyDown: kind = .down
        case .keyUp:   kind = .up
        default:       return nil
        }
        let (vk, mods) = resolveLayoutVK(
            keyCode: event.keyCode, modifierFlags: event.modifierFlags,
            characters: layoutCharacters(for: event), charactersIgnoringModifiers: nil)
        guard vk != 0 else { return nil }
        let toggles: UInt8 = event.modifierFlags.contains(.capsLock) ? 0x01 : 0
        return BinaryCodec.encodeKeyEventFrame(KeyEventPayload(
            keyCode: vk, scanCode: 0, modifiers: mods,
            eventType: kind, toggles: toggles, eventSeq: seq, prevChar: prevChar))
    }
}
