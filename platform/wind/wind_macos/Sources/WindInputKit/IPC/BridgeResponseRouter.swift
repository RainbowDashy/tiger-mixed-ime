import Foundation

/// Routes downstream IPC frames to `TextInputClient`, keeping `CompositionState` and `SmartPunctDigitTracker` in sync.
public final class BridgeResponseRouter {
    public private(set) var composition = CompositionState()
    public let digitTracker = SmartPunctDigitTracker()
    private static let notFoundRange = NSRange(location: NSNotFound, length: 0)

    public init() {}

    private func insertCommitted(_ text: String, replacementRange: NSRange, client: TextInputClient?) {
        guard let client = client else { return }
        client.insertText(text, replacementRange: replacementRange)
        digitTracker.noteCommittedText(text)
    }

    public func reset() {
        composition.clear()
        digitTracker.reset()
    }

    public func apply(_ frame: Frame, to client: TextInputClient?, hostShortcut: Bool = false) -> Bool {
        switch frame.cmd {
        case DownstreamCmd.passThrough:
            return false
        case DownstreamCmd.consumed, DownstreamCmd.ack:
            return true
        case DownstreamCmd.statusUpdate:
            if !composition.text.isEmpty { applyClearComposition(client: client) }
            return true
        case DownstreamCmd.commitText:
            if let p = try? BinaryCodec.decodeCommitTextPayload(frame.payload) {
                applyCommitText(p, client: client)
                return !(hostShortcut && p.newComposition.isEmpty)
            }
            return !hostShortcut
        case DownstreamCmd.updateComposition:
            if let p = try? BinaryCodec.decodeUpdateCompositionPayload(frame.payload) {
                applyUpdateComposition(p, client: client)
            }
            return true
        case DownstreamCmd.clearComposition:
            applyClearComposition(client: client)
            return !hostShortcut
        default:
            return true
        }
    }

    public func applyCommitText(_ p: BinaryCodec.CommitTextPayload, client: TextInputClient?) {
        insertCommitted(p.text, replacementRange: Self.notFoundRange, client: client)
        if !p.newComposition.isEmpty {
            composition.text = p.newComposition
            composition.caretUTF16 = p.newComposition.utf16.count
            applyMarkedText(text: p.newComposition, caretUTF16InText: composition.caretUTF16, client: client)
        } else {
            composition.clear()
        }
    }

    public func applyUpdateComposition(_ p: BinaryCodec.UpdateCompositionPayload, client: TextInputClient?) {
        let caret = Int(p.caretPos)
        composition.text = p.text
        composition.caretUTF16 = caret
        applyMarkedText(text: p.text, caretUTF16InText: caret, client: client)
    }

    public func applyClearComposition(client: TextInputClient?) {
        client?.setMarkedText("", selectionRange: NSRange(location: 0, length: 0), replacementRange: Self.notFoundRange)
        composition.clear()
    }

    private func applyMarkedText(text: String, caretUTF16InText: Int, client: TextInputClient?) {
        guard let client = client else { return }
        let caret = CompositionState(text: text, caretUTF16: caretUTF16InText).caretInUTF16()
        client.setMarkedText(text, selectionRange: NSRange(location: caret, length: 0), replacementRange: Self.notFoundRange)
        if caretUTF16InText >= text.utf16.count {
            digitTracker.noteCommittedText(text)
        } else {
            digitTracker.reset()
        }
    }
}
