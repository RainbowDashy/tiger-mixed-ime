import Foundation

/// Tracks the last committed or passed-through ASCII digit for smart post-digit punctuation on macOS.
public final class SmartPunctDigitTracker {
    public private(set) var prevChar: UInt16 = 0

    public init() {}

    public func reset() { prevChar = 0 }

    public static func digitChar(vk: UInt32, modifiers: UInt32) -> UInt16 {
        let modShift: UInt32 = 0x0001
        let modNonShift: UInt32 = 0x0002 | 0x0004 | 0x0008
        if modifiers & modNonShift != 0 { return 0 }
        if vk >= 0x30 && vk <= 0x39 { return (modifiers & modShift) != 0 ? 0 : UInt16(vk) }
        if vk >= 0x60 && vk <= 0x69 { return UInt16(0x30 + (vk - 0x60)) }
        return 0
    }

    public func noteKeyPassthrough(vk: UInt32, modifiers: UInt32) {
        prevChar = Self.digitChar(vk: vk, modifiers: modifiers)
    }

    public func noteCommittedText(_ text: String) {
        guard let last = text.unicodeScalars.last else { return }
        prevChar = (last.value >= 0x30 && last.value <= 0x39) ? UInt16(last.value) : 0
    }
}
