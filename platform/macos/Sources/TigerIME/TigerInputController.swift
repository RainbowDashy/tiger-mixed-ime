import AppKit
import Carbon
import InputMethodKit

private final class SessionToken: @unchecked Sendable {
    let id: UInt64
    private let engine: TigerEngineBridge

    init(engine: TigerEngineBridge, id: UInt64) {
        self.engine = engine
        self.id = id
    }

    deinit { engine.destroySession(id) }
}

@MainActor
@objc(TigerInputController)
final class TigerInputController: IMKInputController {
    private var sessionToken: SessionToken?
    private var lastSnapshot: SessionSnapshot?
    private var hasRecentCommit = false
    private weak var lastClientObj: AnyObject?
    private var latestRevision: UInt64 = 0
    private var pendingNeuralRevision: UInt64?
    private var refinePollTimer: Timer?
    private var refinePollTicks = 0

    private static let refinePollInterval: TimeInterval = 0.015
    private static let maxRefinePollTicks = 200

    private static weak var activeController: TigerInputController?
    private static var sharedPanel: CandidatePanel {
        let panel = CandidatePanel.shared
        if panel.onSelectCandidate == nil {
            panel.onSelectCandidate = { activeController?.handleCandidateClick(index: $0) }
        }
        return panel
    }

    nonisolated override init!(server: IMKServer!, delegate: Any!, client inputClient: Any!) {
        super.init(server: server, delegate: delegate, client: inputClient)
        MainActor.assumeIsolated { self.ensureSession() }
    }

    nonisolated override func activateServer(_ sender: Any!) {
        super.activateServer(sender)
        MainActor.assumeIsolated {
            Self.activeController = self
            self.lastClientObj = sender as AnyObject?
            self.ensureSession()
            self.syncSurroundingContext(from: sender)
        }
    }

    nonisolated override func deactivateServer(_ sender: Any!) {
        MainActor.assumeIsolated {
            self.stopRefinePolling()
            if let textClient = sender as? IMKTextInput, self.hasActivePreedit {
                self.commitPendingComposition(to: textClient)
            }
            CandidatePanel.shared.hide()
        }
        super.deactivateServer(sender)
    }

    nonisolated override func hidePalettes() {
        MainActor.assumeIsolated {
            self.stopRefinePolling()
            CandidatePanel.shared.hide()
        }
        super.hidePalettes()
    }

    nonisolated override func commitComposition(_ sender: Any!) {
        MainActor.assumeIsolated {
            self.stopRefinePolling()
            if let textClient = sender as? IMKTextInput {
                self.commitPendingComposition(to: textClient)
            }
            CandidatePanel.shared.hide()
        }
    }

    nonisolated override func handle(_ event: NSEvent!, client sender: Any!) -> Bool {
        MainActor.assumeIsolated { self.handleOnMainActor(event, client: sender) }
    }

    private func handleOnMainActor(_ event: NSEvent?, client sender: Any?) -> Bool {
        if IsSecureEventInputEnabled() {
            stopRefinePolling()
            CandidatePanel.shared.hide()
            return false
        }
        guard let event, event.type == .keyDown,
              event.modifierFlags.intersection([.command, .control, .option]).isEmpty,
              let textClient = sender as? IMKTextInput
        else { return false }

        Self.activeController = self
        lastClientObj = sender as AnyObject?
        ensureSession()
        guard let token = sessionToken, let engine = TigerEngineRuntime.shared.engine else { return false }

        let hadPreedit = hasActivePreedit
        let keyCode = Int(event.keyCode)
        if !hadPreedit {
            if keyCode == kVK_Delete {
                if hasRecentCommit {
                    _ = try? engine.processKeyFast(sessionId: token.id, action: .backspace, secureInput: false)
                    hasRecentCommit = false
                }
                return false
            }
            switch keyCode {
            case kVK_Space, kVK_Return, kVK_ANSI_KeypadEnter, kVK_Escape, kVK_PageDown, kVK_PageUp:
                return false
            default:
                break
            }
        }

        guard let action = mapKeyEvent(event) else { return false }
        if !hadPreedit {
            syncSurroundingContext(from: textClient)
        }
        do {
            let snapshot = try engine.processKeyFast(sessionId: token.id, action: action, secureInput: false)
            apply(snapshot: snapshot, to: textClient)
            return hadPreedit || snapshot.committed != nil || hasActivePreedit
        } catch {
            stopRefinePolling()
            CandidatePanel.shared.hide()
            return false
        }
    }

    private var hasActivePreedit: Bool {
        guard let snapshot = lastSnapshot else { return false }
        return !snapshot.preeditSegments.isEmpty || !snapshot.rawDisplay.isEmpty
    }

    private func mapKeyEvent(_ event: NSEvent) -> KeyAction? {
        switch Int(event.keyCode) {
        case kVK_Space: return .space
        case kVK_Return, kVK_ANSI_KeypadEnter: return .enter
        case kVK_Delete: return .backspace
        case kVK_Escape: return .escape
        case kVK_PageDown: return hasActivePreedit ? .pageNext : nil
        case kVK_PageUp: return hasActivePreedit ? .pagePrev : nil
        default: break
        }

        guard let chars = event.characters, chars.count == 1, let ch = chars.first,
              ch.unicodeScalars.count == 1, let scalar = ch.unicodeScalars.first,
              scalar.value >= 0x21, scalar.value <= 0x7E
        else { return nil }

        let inVerbatimOrCap = lastSnapshot?.mode == .verbatimSpan || lastSnapshot?.mode == .capSpan
        if hasActivePreedit, !inVerbatimOrCap, !event.modifierFlags.contains(.shift) {
            if ch == "=" { return .pageNext }
            if ch == "-" { return .pagePrev }
        }
        return (hasActivePreedit || Self.isIdleTriggerScalar(scalar.value)) ? .char(ch) : nil
    }

    private static func isIdleTriggerScalar(_ v: UInt32) -> Bool {
        switch v {
        case 0x61...0x7A, 0x41...0x5A,
             0x27, 0x3B, 0x60, 0x2F, 0x2C, 0x2E, 0x3F, 0x21, 0x3A, 0x22,
             0x28, 0x29, 0x5B, 0x5D, 0x3C, 0x3E:
            return true
        default:
            return false
        }
    }

    private func apply(snapshot: SessionSnapshot, to client: IMKTextInput) {
        let hadPreedit = hasActivePreedit
        let committedText = snapshot.committed ?? ""
        let didInsert = !committedText.isEmpty
        if didInsert {
            client.insertText(committedText, replacementRange: NSRange(location: NSNotFound, length: 0))
            hasRecentCommit = true
        }
        lastSnapshot = snapshot
        latestRevision = snapshot.revision
        if hasActivePreedit {
            let marked = buildMarkedText(snapshot: snapshot)
            client.setMarkedText(
                marked,
                selectionRange: NSRange(location: marked.length, length: 0),
                replacementRange: NSRange(location: NSNotFound, length: 0)
            )
            Self.sharedPanel.update(snapshot: snapshot, cursorRect: queryCursorRect(from: client))
            if snapshot.neuralPending {
                startRefinePolling(for: snapshot.revision)
            } else {
                stopRefinePolling()
            }
        } else {
            stopRefinePolling()
            if hadPreedit && !didInsert && !hasActivePreedit {
                client.setMarkedText(
                    "",
                    selectionRange: NSRange(location: NSNotFound, length: 0),
                    replacementRange: NSRange(location: NSNotFound, length: 0)
                )
            }
            CandidatePanel.shared.hide()
        }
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
        let sepAttrs: [NSAttributedString.Key: Any] = [
            .underlineStyle: NSUnderlineStyle.single.rawValue,
            .underlineColor: NSColor.tertiaryLabelColor,
        ]
        for segment in snapshot.preeditSegments where !segment.display.isEmpty {
            if result.length > 0 {
                result.append(NSAttributedString(string: " ", attributes: sepAttrs))
            }
            result.append(NSAttributedString(string: segment.display, attributes: attributes(for: segment)))
        }
        return result
    }

    private func attributes(for segment: PreeditSegment) -> [NSAttributedString.Key: Any] {
        func style(_ u: NSUnderlineStyle, _ uColor: NSColor?, _ fg: NSColor) -> [NSAttributedString.Key: Any] {
            var dict: [NSAttributedString.Key: Any] = [.underlineStyle: u.rawValue, .foregroundColor: fg]
            if let uColor { dict[.underlineColor] = uColor }
            return dict
        }
        switch segment.style {
        case "frozen_zh": return style(.single, .tertiaryLabelColor, .secondaryLabelColor)
        case "active_zh": return style(.thick, .controlAccentColor, .labelColor)
        case "en_auto": return style(.single, .systemBlue, .systemBlue)
        case "en_cap": return style(.single, .systemOrange, .systemOrange)
        case "en_verbatim": return style(.patternDot.union(.single), .systemTeal, .systemTeal)
        case "py_lookup": return style(.single, .systemBrown, .systemBrown)
        default:
            return style(segment.frozen ? .single : .thick, nil, segment.frozen ? .secondaryLabelColor : .labelColor)
        }
    }

    private func startRefinePolling(for revision: UInt64) {
        pendingNeuralRevision = revision
        refinePollTicks = 0
        guard refinePollTimer == nil else { return }
        let timer = Timer(timeInterval: Self.refinePollInterval, repeats: true) { [weak self] timer in
            MainActor.assumeIsolated {
                guard let self else {
                    timer.invalidate()
                    return
                }
                self.pollRefinedTick()
            }
        }
        RunLoop.main.add(timer, forMode: .common)
        refinePollTimer = timer
    }

    private func stopRefinePolling() {
        pendingNeuralRevision = nil
        refinePollTicks = 0
        refinePollTimer?.invalidate()
        refinePollTimer = nil
    }

    private func pollRefinedTick() {
        guard Self.activeController === self,
              !IsSecureEventInputEnabled(),
              hasActivePreedit,
              let targetRev = pendingNeuralRevision,
              targetRev == latestRevision,
              let token = sessionToken,
              let engine = TigerEngineRuntime.shared.engine,
              let textClient = lastClientObj as? IMKTextInput
        else {
            stopRefinePolling()
            return
        }
        refinePollTicks += 1
        if refinePollTicks > Self.maxRefinePollTicks {
            stopRefinePolling()
            return
        }
        guard let response = try? engine.pollRefined(sessionId: token.id, afterRevision: targetRev) else {
            stopRefinePolling()
            return
        }
        guard response.ready else { return }
        stopRefinePolling()
        guard let refined = response.snapshot, refined.revision == latestRevision else { return }
        if let prev = lastSnapshot,
           prev.preeditSegments == refined.preeditSegments,
           prev.candidates == refined.candidates,
           prev.pageIndex == refined.pageIndex,
           prev.totalPages == refined.totalPages,
           prev.rawDisplay == refined.rawDisplay
        {
            lastSnapshot = refined
            return
        }
        apply(snapshot: refined, to: textClient)
    }

    private func handleCandidateClick(index: Int) {
        guard !IsSecureEventInputEnabled() else {
            stopRefinePolling()
            Self.sharedPanel.hide()
            return
        }
        guard let token = sessionToken,
              let engine = TigerEngineRuntime.shared.engine,
              let textClient = lastClientObj as? IMKTextInput
        else { return }
        if let snapshot = try? engine.processKeyFast(sessionId: token.id, action: .selectCandidate(index: index)) {
            apply(snapshot: snapshot, to: textClient)
        }
    }

    private func commitPendingComposition(to client: IMKTextInput) {
        guard hasActivePreedit,
              let token = sessionToken,
              let engine = TigerEngineRuntime.shared.engine,
              let snapshot = try? engine.processKeyFast(sessionId: token.id, action: .space)
        else { return }
        apply(snapshot: snapshot, to: client)
    }

    private func ensureSession() {
        guard sessionToken == nil, let engine = TigerEngineRuntime.shared.engine else { return }
        let sid = engine.createSession()
        if sid != 0 { sessionToken = SessionToken(engine: engine, id: sid) }
    }

    private func syncSurroundingContext(from sender: Any?) {
        guard !IsSecureEventInputEnabled(),
              let token = sessionToken,
              let engine = TigerEngineRuntime.shared.engine,
              let textClient = sender as? IMKTextInput
        else { return }
        let sel = textClient.selectedRange()
        guard sel.location != NSNotFound, sel.location > 0 else { return }
        let lookback = min(sel.location, 32)
        let queryRange = NSRange(location: sel.location - lookback, length: lookback)
        if let leftText = textClient.attributedSubstring(from: queryRange)?.string, !leftText.isEmpty {
            engine.syncContext(sessionId: token.id, surroundingLeft: leftText)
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
