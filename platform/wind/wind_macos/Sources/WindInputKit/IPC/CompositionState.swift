import Foundation

/// Active marked-text composition state (`caretUTF16` is in UTF-16 units matching both server and IMKit `NSRange`).
public struct CompositionState: Equatable {
    public var text: String
    public var caretUTF16: Int

    public init(text: String = "", caretUTF16: Int = 0) {
        self.text = text
        self.caretUTF16 = caretUTF16
    }

    public var isEmpty: Bool { text.isEmpty }
    public var utf16Length: Int { text.utf16.count }

    public mutating func clear() {
        text = ""
        caretUTF16 = 0
    }

    /// Clamps `caretUTF16` to `0...utf16Length` so out-of-range offsets land at tail rather than 0.
    public func caretInUTF16() -> Int {
        max(0, min(caretUTF16, utf16Length))
    }
}
