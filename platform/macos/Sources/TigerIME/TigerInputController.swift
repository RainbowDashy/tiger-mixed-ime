import AppKit
import Carbon
import InputMethodKit

/// RAII token that destroys its Rust session ID when released.
private final class SessionToken: @unchecked Sendable {
    let id: UInt64
    private let engine: TigerEngineBridge

    init(engine: TigerEngineBridge, id: UInt64) {
        self.engine = engine
        self.id = id
    }

    deinit {
        engine.destroySession(id)
    }
}

/// Native macOS `IMKInputController` for `tiger-mixed-ime`.
@MainActor
@objc(TigerInputController)
final class TigerInputController: IMKInputController {
    private var sessionToken: SessionToken?
    private var lastSnapshot: SessionSnapshot?
    private var hasRecentCommit = false
    private weak var lastClientObj: AnyObject?

    private static var sharedPanel: CandidatePanel?

    private var candidatePanel: CandidatePanel {
        if let existing = Self.sharedPanel {
            return existing
        }
        let panel = CandidatePanel()
        Self.sharedPanel = panel
        return panel
    }

    // MARK: - Lifecycle

    nonisolated override init!(server: IMKServer!, delegate: Any!, client inputClient: Any!) {
        super.init(server: server, delegate: delegate, client: inputClient)
        MainActor.assumeIsolated {
            self.ensureSession()
        }
    }

    nonisolated override func activateServer(_ sender: Any!) {
        super.activateServer(sender)
        MainActor.assumeIsolated {
            self.lastClientObj = sender as AnyObject?
            self.ensureSession()
            self.syncSurroundingContext(from: sender)
            self.candidatePanel.onSelectCandidate = { [weak self] index in
                self?.handleCandidateClick(index: index)
            }
        }
    }

    nonisolated override func deactivateServer(_ sender: Any!) {
        MainActor.assumeIsolated {
            if let textClient = sender as? IMKTextInput, self.hasActivePreedit {
                self.commitPendingComposition(to: textClient)
            }
            self.candidatePanel.hide()
        }
        super.deactivateServer(sender)
    }

    nonisolated override func commitComposition(_ sender: Any!) {
        MainActor.assumeIsolated {
            if let textClient = sender as? IMKTextInput {
                self.commitPendingComposition(to: textClient)
            }
            self.candidatePanel.hide()
        }
    }

    // MARK: - Key Event Handling

    nonisolated override func handle(_ event: NSEvent!, client sender: Any!) -> Bool {
        MainActor.assumeIsolated {
            self.handleOnMainActor(event, client: sender)
        }
    }

    private func handleOnMainActor(_ event: NSEvent?, client sender: Any?) -> Bool {
        // Hardware secure-input bypass: immediately pass through without buffering or recording habits.
        if IsSecureEventInputEnabled() {
            candidatePanel.hide()
            return false
        }

        guard let event, event.type == .keyDown else {
            return false
        }

        // Pass through Command / Control / Option shortcuts untouched.
        let blockedModifiers: NSEvent.ModifierFlags = [.command, .control, .option]
        if !event.modifierFlags.intersection(blockedModifiers).isEmpty {
            return false
        }

        guard let textClient = sender as? IMKTextInput else {
            return false
        }
        lastClientObj = sender as AnyObject?

        ensureSession()
        guard let token = sessionToken, let engine = TigerEngineRuntime.shared.engine else {
            return false
        }

        let keyCode = Int(event.keyCode)

        // When idle, let navigation/whitespace/return pass through natively; notify engine on Backspace for negative feedback.
        if !hasActivePreedit {
            if keyCode == kVK_Delete {
                if hasRecentCommit {
                    _ = try? engine.processKey(sessionId: token.id, action: .backspace, secureInput: false)
                    hasRecentCommit = false
                }
                return false
            }
            if keyCode == kVK_Space || keyCode == kVK_Return || keyCode == kVK_ANSI_KeypadEnter || keyCode == kVK_Escape || keyCode == kVK_PageDown || keyCode == kVK_PageUp {
                return false
            }
        }

        guard let action = mapKeyEvent(event) else {
            return false
        }

        do {
            let snapshot = try engine.processKey(
                sessionId: token.id,
                action: action,
                secureInput: false
            )
            apply(snapshot: snapshot, to: textClient)

            // If idle and engine neither committed nor opened preedit, let host app handle the key.
            let producedOutput = snapshot.committed != nil || !snapshot.preeditSegments.isEmpty || !snapshot.rawDisplay.isEmpty
            if !producedOutput && !hasActivePreedit {
                return false
            }
            return true
        } catch {
            candidatePanel.hide()
            return false
        }
    }

    // MARK: - Key Mapping

    private var hasActivePreedit: Bool {
        guard let snapshot = lastSnapshot else { return false }
        return !snapshot.preeditSegments.isEmpty || !snapshot.rawDisplay.isEmpty
    }

    private func mapKeyEvent(_ event: NSEvent) -> KeyAction? {
        let keyCode = Int(event.keyCode)
        switch keyCode {
        case kVK_Space:
            return .space
        case kVK_Return, kVK_ANSI_KeypadEnter:
            return .enter
        case kVK_Delete:
            return .backspace
        case kVK_Escape:
            return .escape
        case kVK_PageDown:
            return hasActivePreedit ? .pageNext : nil
        case kVK_PageUp:
            return hasActivePreedit ? .pagePrev : nil
        default:
            break
        }

        guard let chars = event.characters, chars.count == 1, let ch = chars.first else {
            return nil
        }

        let inVerbatimOrCap = lastSnapshot?.mode == .verbatimSpan || lastSnapshot?.mode == .capSpan

        // Candidate paging via `=` / `-` while composing (except inside verbatim/cap English spans).
        if hasActivePreedit,
           !inVerbatimOrCap,
           !event.modifierFlags.contains(.shift)
        {
            if ch == "=" {
                return .pageNext
            }
            if ch == "-" {
                return .pagePrev
            }
        }

        guard ch.unicodeScalars.count == 1,
              let scalar = ch.unicodeScalars.first,
              scalar.isASCII,
              scalar.value >= 0x21,
              scalar.value <= 0x7E
        else {
            return nil
        }

        // While composing, route all printable ASCII (including digits '1'..'9') as `.char(ch)`
        // so `Session` uniformly handles `VerbatimSpan`, `CapSpan`, `Ident`, `EngAuto`, and
        // `SelectCandidate` (supporting `python3`/`http2`/`sha256` and `page_size = 9`).
        if hasActivePreedit {
            return .char(ch)
        }

        // When idle, only consume Tiger/English triggers and Chinese smart punctuation;
        // pass bare digits (`0`..`9`) and ASCII operators/symbols through natively.
        if Self.isIdleTriggerChar(ch) {
            return .char(ch)
        }

        return nil
    }

    private static func isIdleTriggerChar(_ ch: Character) -> Bool {
        guard ch.unicodeScalars.count == 1,
              let scalar = ch.unicodeScalars.first,
              scalar.isASCII
        else {
            return false
        }
        switch scalar.value {
        case 0x61...0x7A, 0x41...0x5A: // 'a'...'z', 'A'...'Z'
            return true
        default:
            break
        }
        switch ch {
        case "'", ";", "`", "/", ",", ".", "?", "!", ":", "\"", "(", ")", "[", "]", "<", ">":
            return true
        default:
            return false
        }
    }

    // MARK: - Snapshot Application

    private func apply(snapshot: SessionSnapshot, to client: IMKTextInput) {
        if let committed = snapshot.committed, !committed.isEmpty {
            client.insertText(
                committed,
                replacementRange: NSRange(location: NSNotFound, length: 0)
            )
            hasRecentCommit = true
        }

        let hasPreedit = !snapshot.preeditSegments.isEmpty || !snapshot.rawDisplay.isEmpty
        if hasPreedit {
            let marked = buildMarkedText(snapshot: snapshot)
            let length = marked.length
            client.setMarkedText(
                marked,
                selectionRange: NSRange(location: length, length: 0),
                replacementRange: NSRange(location: NSNotFound, length: 0)
            )
            let cursorRect = queryCursorRect(from: client)
            candidatePanel.onSelectCandidate = { [weak self] index in
                self?.handleCandidateClick(index: index)
            }
            candidatePanel.update(snapshot: snapshot, cursorRect: cursorRect)
        } else {
            client.setMarkedText(
                "",
                selectionRange: NSRange(location: 0, length: 0),
                replacementRange: NSRange(location: NSNotFound, length: 0)
            )
            candidatePanel.hide()
        }

        lastSnapshot = snapshot
    }

    private func buildMarkedText(snapshot: SessionSnapshot) -> NSAttributedString {
        if snapshot.preeditSegments.isEmpty {
            return NSAttributedString(
                string: snapshot.rawDisplay,
                attributes: [
                    .underlineStyle: NSUnderlineStyle.single.rawValue,
                    .foregroundColor: NSColor.secondaryLabelColor,
                ]
            )
        }

        let result = NSMutableAttributedString()
        for segment in snapshot.preeditSegments {
            if segment.display.isEmpty {
                continue
            }
            if result.length > 0 {
                result.append(NSAttributedString(
                    string: " ",
                    attributes: [
                        .underlineStyle: NSUnderlineStyle.single.rawValue,
                        .underlineColor: NSColor.tertiaryLabelColor,
                    ]
                ))
            }
            let attrs = attributes(for: segment)
            result.append(NSAttributedString(string: segment.display, attributes: attrs))
        }
        return result
    }

    private func attributes(for segment: PreeditSegment) -> [NSAttributedString.Key: Any] {
        switch segment.style {
        case "frozen_zh":
            return [
                .underlineStyle: NSUnderlineStyle.single.rawValue,
                .underlineColor: NSColor.tertiaryLabelColor,
                .foregroundColor: NSColor.secondaryLabelColor,
            ]
        case "active_zh":
            return [
                .underlineStyle: NSUnderlineStyle.thick.rawValue,
                .underlineColor: NSColor.controlAccentColor,
                .foregroundColor: NSColor.labelColor,
            ]
        case "en_auto":
            return [
                .underlineStyle: NSUnderlineStyle.single.rawValue,
                .underlineColor: NSColor.systemBlue,
                .foregroundColor: NSColor.systemBlue,
            ]
        case "en_cap":
            return [
                .underlineStyle: NSUnderlineStyle.single.rawValue,
                .underlineColor: NSColor.systemIndigo,
                .foregroundColor: NSColor.systemIndigo,
            ]
        case "en_verbatim":
            return [
                .underlineStyle: NSUnderlineStyle.patternDot.union(.single).rawValue,
                .underlineColor: NSColor.systemTeal,
                .foregroundColor: NSColor.systemTeal,
            ]
        case "py_lookup":
            return [
                .underlineStyle: NSUnderlineStyle.single.rawValue,
                .underlineColor: NSColor.systemPurple,
                .foregroundColor: NSColor.systemPurple,
            ]
        default:
            return [
                .underlineStyle: (segment.frozen ? NSUnderlineStyle.single : NSUnderlineStyle.thick).rawValue,
                .foregroundColor: segment.frozen ? NSColor.secondaryLabelColor : NSColor.labelColor,
            ]
        }
    }

    private func handleCandidateClick(index: Int) {
        guard !IsSecureEventInputEnabled() else {
            candidatePanel.hide()
            return
        }
        guard let token = sessionToken,
              let engine = TigerEngineRuntime.shared.engine,
              let textClient = lastClientObj as? IMKTextInput
        else {
            return
        }

        if let snapshot = try? engine.processKey(
            sessionId: token.id,
            action: .selectCandidate(index: index),
            secureInput: false
        ) {
            apply(snapshot: snapshot, to: textClient)
        }
    }

    private func commitPendingComposition(to client: IMKTextInput) {
        guard let token = sessionToken, let engine = TigerEngineRuntime.shared.engine else {
            return
        }
        guard hasActivePreedit else { return }

        if let snapshot = try? engine.processKey(sessionId: token.id, action: .space, secureInput: false) {
            apply(snapshot: snapshot, to: client)
        }
    }

    // MARK: - Session & Context Helpers

    private func ensureSession() {
        guard sessionToken == nil, let engine = TigerEngineRuntime.shared.engine else {
            return
        }
        let sid = engine.createSession()
        if sid != 0 {
            sessionToken = SessionToken(engine: engine, id: sid)
        }
    }

    private func syncSurroundingContext(from sender: Any?) {
        guard !IsSecureEventInputEnabled(),
              let token = sessionToken,
              let engine = TigerEngineRuntime.shared.engine,
              let textClient = sender as? IMKTextInput
        else {
            return
        }

        let sel = textClient.selectedRange()
        guard sel.location != NSNotFound, sel.location > 0 else { return }

        let lookback = min(sel.location, 32)
        let queryRange = NSRange(location: sel.location - lookback, length: lookback)
        if let attr = textClient.attributedSubstring(from: queryRange) {
            let leftText = attr.string
            if !leftText.isEmpty {
                engine.syncContext(sessionId: token.id, surroundingLeft: leftText)
            }
        }
    }

    private func queryCursorRect(from client: IMKTextInput) -> NSRect {
        var lineRect = NSRect.zero
        _ = client.attributes(forCharacterIndex: 0, lineHeightRectangle: &lineRect)
        if lineRect == .zero {
            let mouse = NSEvent.mouseLocation
            return NSRect(x: mouse.x, y: mouse.y, width: 1, height: 18)
        }
        return lineRect
    }
}
