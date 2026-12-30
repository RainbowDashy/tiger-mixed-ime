import Cocoa
import InputMethodKit
import WindInputKit
import Carbon.HIToolbox
import os

@objc(WindInputController)
public class InputController: IMKInputController {

    private static let requestIOTimeoutMs = BridgeEndpoints.requestIOTimeoutMs
    private static let maxShiftTapDuration: TimeInterval = 0.35
    private static let inputScopePasswordBit: UInt64 = UInt64(1) << 31

    private var bridge: BridgeClient?
    private var keySeq: UInt16 = 0
    private let router = BridgeResponseRouter()
    private let imkMenuBuilder = UnifiedMenuBuilder()
    private var composition: CompositionState { router.composition }
    private weak var currentClient: (IMKTextInput & NSObjectProtocol)?

    private var pendingModVK: UInt32?
    private var pendingModSawOther = false
    private var pendingModMouseCount: UInt32 = 0
    private var pendingModDownAt: TimeInterval = 0
    private var lastReportedSecureInput = false
    private var needsFocusResync = true
    private var eatenFnKeyCode: UInt16?

    private static weak var lastActivated: InputController?

    private static func mouseDownCount() -> UInt32 {
        let src = CGEventSourceStateID.combinedSessionState
        return CGEventSource.counterForEventType(src, eventType: .leftMouseDown)
            &+ CGEventSource.counterForEventType(src, eventType: .rightMouseDown)
            &+ CGEventSource.counterForEventType(src, eventType: .otherMouseDown)
    }

    public override init!(server: IMKServer!, delegate: Any!, client inputClient: Any!) {
        super.init(server: server, delegate: delegate, client: inputClient)
        let path = BridgeEndpoints.requestSocket
        do {
            bridge = try BridgeClient(socketPath: path, ioTimeoutMs: Self.requestIOTimeoutMs)
            NSLog("TigerMixedIME[InputController] bridge connected path=\(path)")
        } catch {
            NSLog("TigerMixedIME[InputController] bridge connect FAILED path=\(path) err=\(error)")
            bridge = nil
        }
    }

    deinit { bridge?.close() }

    // MARK: - IMKit lifecycle

    public override func activateServer(_ sender: Any!) {
        super.activateServer(sender)
        currentClient = sender as? (IMKTextInput & NSObjectProtocol)
        CandidatePanelHost.shared.activeResponder = self
        router.digitTracker.reset()
        ensureConnected()
        if let prev = Self.lastActivated, prev !== self { sendEmpty(UpstreamCmd.focusLost) }
        Self.lastActivated = self
        sendFocusGained()
        let switchedIn = InputSourceMonitor.shared.consumeSwitchIn()
        switchInLog.info("activateServer switchedIn=\(switchedIn, privacy: .public)")
        if switchedIn { sendImeActivated() }
        if !IsSecureEventInputEnabled() { syncSurroundingContext(client: currentClient) }
    }

    static func inputSourceSwitchedIn() {
        guard let active = lastActivated, InputSourceMonitor.shared.consumeSwitchIn() else { return }
        switchInLog.info("notification after activateServer, send IME_ACTIVATED now")
        active.sendImeActivated()
    }

    private func commitPendingComposition(client sender: Any?) {
        guard !composition.isEmpty else { return }
        let adapter = ((sender as? IMKTextInput) ?? currentClient).map { IMKClientAdapter(imkClient: $0, controller: self) }
        if ensureConnected(), let bridge = bridge {
            resyncFocusIfNeeded()
            keySeq &+= 1
            let frame = BinaryCodec.encodeKeyEventFrame(KeyEventPayload(keyCode: 0x20, eventType: .down, eventSeq: keySeq))
            do {
                try bridge.send(frame)
                _ = router.apply(try bridge.readFrame(), to: adapter)
                if !composition.isEmpty { router.applyClearComposition(client: adapter) }
                return
            } catch {
                NSLog("TigerMixedIME[commitPendingComposition] io error: \(error)")
                reconnect()
            }
        }
        router.applyClearComposition(client: adapter)
    }

    public override func commitComposition(_ sender: Any!) {
        commitPendingComposition(client: sender)
    }

    public override func deactivateServer(_ sender: Any!) {
        performDeactivation(sender)
        super.deactivateServer(sender)
    }

    private func performDeactivation(_ sender: Any?) {
        commitPendingComposition(client: sender)
        if let newer = Self.lastActivated, newer !== self { return }
        Self.lastActivated = nil
        sendEmpty(UpstreamCmd.focusLost)
    }

    private func sendFocusGained() {
        guard let bridge = bridge, bridge.isConnected else {
            needsFocusResync = true
            return
        }
        let secure = IsSecureEventInputEnabled()
        lastReportedSecureInput = secure
        let mask: UInt64 = secure ? Self.inputScopePasswordBit : 0
        let bundleID = currentClient?.bundleIdentifier() ?? ""
        needsFocusResync = false
        do {
            try bridge.send(BinaryCodec.encodeFocusGainedFrame(
                clientToken: currentClientToken(), inputScopeMask: mask, bundleID: bundleID))
            _ = try bridge.readFrame()
        } catch {
            NSLog("TigerMixedIME[sendFocusGained] io error: \(error)")
            reconnect()
        }
    }

    private func resyncFocusIfNeeded() {
        if needsFocusResync { sendFocusGained() }
    }

    private func currentClientToken() -> UInt64 {
        let bundleID = currentClient?.bundleIdentifier() ?? ""
        return Self.clientToken(pid: hostPid(for: bundleID), client: currentClient)
    }

    private func sendImeActivated() {
        guard let bridge = bridge, bridge.isConnected else { return }
        do {
            try bridge.send(BinaryCodec.encodeTokenFrame(
                cmd: UpstreamCmd.imeActivated, clientToken: currentClientToken(), async: true))
        } catch {
            NSLog("TigerMixedIME[sendImeActivated] io error: \(error)")
            reconnect()
        }
    }

    private func hostPid(for bundleID: String) -> UInt32 { Self.stableHash(bundleID) }

    private static func stableHash(_ s: String) -> UInt32 {
        if s.isEmpty { return 0 }
        var h: UInt32 = 2_166_136_261
        for b in s.utf8 { h = (h ^ UInt32(b)) &* 16_777_619 }
        return h == 0 ? 1 : h
    }

    private static func clientToken(pid: UInt32, client: (IMKTextInput & NSObjectProtocol)?) -> UInt64 {
        let low: UInt32 = client.map {
            UInt32(truncatingIfNeeded: UInt(bitPattern: ObjectIdentifier($0).hashValue))
        } ?? 0
        return (UInt64(pid) << 32) | UInt64(low)
    }

    /// Syncs up to 48 UTF-16 units before the caret via `host.surrounding_left` (never when secure input is active).
    private func syncSurroundingContext(client: (IMKTextInput & NSObjectProtocol)?) {
        guard !IsSecureEventInputEnabled(),
              let client = client, let bridge = bridge, bridge.isConnected else { return }
        let sel = client.selectedRange()
        guard sel.location != NSNotFound, sel.location > 0 else { return }
        let len = min(sel.location, 48)
        let start = sel.location - len
        guard var leftText = client.attributedSubstring(from: NSRange(location: start, length: len))?.string,
              !leftText.isEmpty else { return }
        if start > 0, let firstUnit = leftText.utf16.first, (0xDC00...0xDFFF).contains(firstUnit) {
            leftText = String(decoding: leftText.utf16.dropFirst(), as: UTF16.self)
        }
        guard !leftText.isEmpty else { return }
        do {
            try bridge.send(BinaryCodec.encodeExtFrame(kind: ExtKind.hostSurroundingLeft, body: Data(leftText.utf8)))
            _ = try bridge.readFrame()
        } catch {
            NSLog("TigerMixedIME[syncSurroundingContext] io error: \(error)")
            reconnect()
        }
    }

    private func syncSecureInputIfChanged() {
        let nowSecure = IsSecureEventInputEnabled()
        if nowSecure != lastReportedSecureInput {
            if ensureConnected() {
                sendFocusGained()
            } else {
                lastReportedSecureInput = nowSecure
                needsFocusResync = true
            }
        }
    }

    private func sendEmpty(_ cmd: UInt16) {
        guard let bridge = bridge, bridge.isConnected else { return }
        do {
            try bridge.send(BinaryCodec.encodeEmptyFrame(cmd: cmd))
            _ = try bridge.readFrame()
        } catch {
            NSLog("TigerMixedIME[sendEmpty] cmd=\(cmd) io error: \(error)")
            reconnect()
        }
    }

    // MARK: - Solitary Shift tap detection

    private func handleFlagsChanged(_ event: NSEvent, client sender: Any!) -> Bool {
        let vk: UInt32
        let deviceShiftMask: UInt
        switch event.keyCode {
        case 56: vk = 0xA0; deviceShiftMask = 0x0002 // Left Shift
        case 60: vk = 0xA1; deviceShiftMask = 0x0004 // Right Shift
        default:
            pendingModVK = nil; pendingModSawOther = true
            return false
        }
        if !event.modifierFlags.intersection([.command, .control, .option]).isEmpty {
            pendingModVK = nil; pendingModSawOther = true
            return false
        }
        let raw = event.modifierFlags.rawValue
        let pressed = (raw & 0x0006) != 0 ? (raw & deviceShiftMask) != 0 : event.modifierFlags.contains(.shift)
        if pressed {
            if pendingModVK != nil {
                pendingModVK = nil; pendingModSawOther = true
            } else {
                pendingModVK = vk
                pendingModSawOther = false
                pendingModMouseCount = Self.mouseDownCount()
                pendingModDownAt = ProcessInfo.processInfo.systemUptime
            }
        } else {
            let elapsed = ProcessInfo.processInfo.systemUptime - pendingModDownAt
            if pendingModVK == vk, !pendingModSawOther,
               Self.mouseDownCount() == pendingModMouseCount,
               elapsed <= Self.maxShiftTapDuration {
                sendModifierTap(vk, sender: sender)
            }
            pendingModVK = nil; pendingModSawOther = false
        }
        return false
    }

    private func sendModifierTap(_ vk: UInt32, sender: Any!) {
        guard ensureConnected(), let bridge = bridge else { return }
        resyncFocusIfNeeded()
        if !composition.isEmpty { sendCaretUpdateIfAvailable(client: sender as? IMKTextInput) }
        keySeq &+= 1
        let frame = BinaryCodec.encodeKeyEventFrame(KeyEventPayload(
            keyCode: vk, scanCode: 0, modifiers: 0, eventType: .up, eventSeq: keySeq,
            prevChar: router.digitTracker.prevChar))
        do {
            try bridge.send(frame)
            _ = applyResponse(try bridge.readFrame(), sender: sender)
        } catch {
            NSLog("TigerMixedIME[modTap] vk=\(vk) io error: \(error)")
            reconnect()
        }
    }

    // MARK: - IMKit event & menu hooks

    public override func recognizedEvents(_ sender: Any!) -> Int {
        Int(NSEvent.EventTypeMask.keyDown.rawValue
            | NSEvent.EventTypeMask.flagsChanged.rawValue
            | NSEvent.EventTypeMask.keyUp.rawValue)
    }

    private func noteEatenFnKey(_ event: NSEvent, consumed: Bool, hostShortcut: Bool) {
        let vk = KeyHandler.toWindowsVK(event.keyCode)
        if consumed && !hostShortcut && (0x70...0x7B).contains(vk) { eatenFnKeyCode = event.keyCode }
    }

    private func handleKeyUp(_ event: NSEvent, client sender: Any!) -> Bool {
        guard let code = eatenFnKeyCode, code == event.keyCode else { return false }
        eatenFnKeyCode = nil
        guard let bridge = bridge else { return true }
        keySeq &+= 1
        if let frame = KeyHandler.encodeKeyEvent(event, seq: keySeq) {
            _ = try? sendAndApply(frame, on: bridge, sender: sender)
        }
        return true
    }

    public override func menu() -> NSMenu! {
        guard let items = CandidatePanelHost.shared.unifiedMenuItems(), !items.isEmpty else {
            return imkFallbackMenu()
        }
        return imkMenuBuilder.build(flattenForIMK(items), dispatch: .imkCommand(action: #selector(imkMenuCommand(_:))))
    }

    private func flattenForIMK(_ items: [MenuItemData], prefix: String = "") -> [MenuItemData] {
        var out: [MenuItemData] = []
        for it in items {
            let label = prefix.isEmpty ? it.label : "\(prefix)·\(it.label)"
            if !it.children.isEmpty {
                out.append(contentsOf: flattenForIMK(it.children, prefix: label))
            } else if it.separator {
                out.append(it)
            } else {
                out.append(MenuItemData(id: it.id, label: label, separator: false,
                                        checked: it.checked, disabled: it.disabled, children: []))
            }
        }
        return out
    }

    @objc public func imkMenuCommand(_ sender: Any!) {
        guard let info = sender as? NSDictionary,
              let item = info[kIMKCommandMenuItemName as Any] as? NSMenuItem else { return }
        CandidatePanelHost.shared.sendMenuAction(item.tag)
    }

    private func imkFallbackMenu() -> NSMenu {
        let menu = NSMenu()
        menu.autoenablesItems = false
        let item = NSMenuItem(title: "打开配置与数据目录…", action: #selector(imkOpenSettings(_:)), keyEquivalent: "")
        item.target = nil
        menu.addItem(item)
        return menu
    }

    @objc public func imkOpenSettings(_ sender: Any!) {
        ModeStatusController.shared.openSettings(arguments: [])
    }

    public override func handle(_ event: NSEvent!, client sender: Any!) -> Bool {
        guard let event = event else { return false }
        if let imkClient = sender as? (IMKTextInput & NSObjectProtocol) { currentClient = imkClient }
        CandidatePanelHost.shared.activeResponder = self

        syncSecureInputIfChanged()
        if IsSecureEventInputEnabled() {
            pendingModVK = nil
            if !composition.isEmpty {
                let adapter = ((sender as? IMKTextInput) ?? currentClient).map { IMKClientAdapter(imkClient: $0, controller: self) }
                router.applyClearComposition(client: adapter)
            }
            return false
        }

        if event.type == .flagsChanged { return handleFlagsChanged(event, client: sender) }
        if event.type == .keyUp { return handleKeyUp(event, client: sender) }
        guard event.type == .keyDown else { return false }
        pendingModVK = nil; pendingModSawOther = true

        let hostShortcut = KeyHandler.isHostShortcut(event.modifierFlags)
        if composition.isEmpty && hostShortcut { return passThroughToHost(event) }

        guard ensureConnected(), let bridge = bridge else {
            NSLog("TigerMixedIME[handle] bridge not connected, pass through")
            return passThroughToHost(event)
        }

        keySeq &+= 1
        guard let frame = KeyHandler.encodeKeyEvent(event, seq: keySeq, prevChar: router.digitTracker.prevChar) else {
            return passThroughToHost(event)
        }

        do {
            let consumed = try sendAndApply(frame, on: bridge, sender: sender, hostShortcut: hostShortcut)
            noteEatenFnKey(event, consumed: consumed, hostShortcut: hostShortcut)
            return consumed ? true : passThroughToHost(event)
        } catch {
            NSLog("TigerMixedIME[handle] bridge io error: \(error), reconnecting")
            reconnect()
            if error as? IPCError == .timeout { return passThroughToHost(event) }
            guard let fresh = self.bridge else { return passThroughToHost(event) }
            do {
                let consumed = try sendAndApply(frame, on: fresh, sender: sender, hostShortcut: hostShortcut)
                noteEatenFnKey(event, consumed: consumed, hostShortcut: hostShortcut)
                return consumed ? true : passThroughToHost(event)
            } catch {
                NSLog("TigerMixedIME[handle] retry failed: \(error)")
                return passThroughToHost(event)
            }
        }
    }

    @discardableResult
    private func passThroughToHost(_ event: NSEvent) -> Bool {
        let (vk, mods) = KeyHandler.resolveLayoutVK(
            keyCode: event.keyCode, modifierFlags: event.modifierFlags,
            characters: KeyHandler.layoutCharacters(for: event), charactersIgnoringModifiers: nil)
        router.digitTracker.noteKeyPassthrough(vk: vk, modifiers: mods)
        return false
    }

    private func sendAndApply(_ frame: Data, on bridge: BridgeClient, sender: Any?,
                              hostShortcut: Bool = false) throws -> Bool {
        resyncFocusIfNeeded()
        try bridge.send(frame)
        let consumed = applyResponse(try bridge.readFrame(), sender: sender, hostShortcut: hostShortcut)
        if !composition.isEmpty { sendCaretUpdateIfAvailable(client: sender as? IMKTextInput) }
        return consumed
    }

    // MARK: - Caret update

    private static func isValidCaretRect(_ rect: NSRect) -> Bool {
        guard rect.origin.x.isFinite, rect.origin.y.isFinite,
              rect.size.width.isFinite, rect.size.height.isFinite,
              rect.size.height > 0 else { return false }
        return !(rect.origin.x == 0 && rect.origin.y == 0 && rect.size.width == 0)
    }

    internal func sendCaretUpdateIfAvailable(client: IMKTextInput?) {
        guard let client = client, let bridge = bridge, bridge.isConnected else { return }

        var rect = NSRect.zero
        let markedRange = client.markedRange()
        let primaryLoc: Int
        if markedRange.location != NSNotFound {
            primaryLoc = markedRange.location + markedRange.length
        } else {
            let sel = client.selectedRange()
            primaryLoc = sel.location != NSNotFound ? sel.location : 0
        }
        _ = client.attributes(forCharacterIndex: primaryLoc, lineHeightRectangle: &rect)
        if !Self.isValidCaretRect(rect), markedRange.location != NSNotFound, markedRange.location != primaryLoc {
            rect = .zero
            _ = client.attributes(forCharacterIndex: markedRange.location, lineHeightRectangle: &rect)
        }
        if !Self.isValidCaretRect(rect), primaryLoc != 0, markedRange.location != 0 {
            rect = .zero
            _ = client.attributes(forCharacterIndex: 0, lineHeightRectangle: &rect)
        }
        if !Self.isValidCaretRect(rect) {
            let mouse = NSEvent.mouseLocation
            rect = NSRect(x: mouse.x, y: mouse.y, width: 1, height: 16)
        }

        let screenHeight = PanelGeometry.referenceHeight
        guard screenHeight > 0 else { return }
        let (x, y, h) = CaretCoords.caretRectToWire(rect, screenHeight: screenHeight)
        do {
            try bridge.send(BinaryCodec.encodeCaretUpdateFrame(x: x, y: y, height: h))
            _ = try bridge.readFrame()
        } catch {
            NSLog("TigerMixedIME[caretUpdate] send/read error: \(error)")
        }
    }

    // MARK: - Response routing & IMKit adapter

    internal func applyResponse(_ frame: Frame, sender: Any?, hostShortcut: Bool = false) -> Bool {
        let adapter = (sender as? IMKTextInput).map { IMKClientAdapter(imkClient: $0, controller: self) }
        return router.apply(frame, to: adapter, hostShortcut: hostShortcut)
    }

    public func applyPushResponse(_ frame: Frame) {
        guard !IsSecureEventInputEnabled() else { return }
        guard let client = currentClient else {
            NSLog("TigerMixedIME[applyPushResponse] no current client, drop cmd=\(frame.cmd)")
            return
        }
        _ = router.apply(frame, to: IMKClientAdapter(imkClient: client, controller: self))
        if !composition.isEmpty { sendCaretUpdateIfAvailable(client: client) }
    }

    private final class IMKClientAdapter: TextInputClient {
        let imkClient: IMKTextInput
        private weak var controller: IMKInputController?

        init(imkClient: IMKTextInput, controller: IMKInputController?) {
            self.imkClient = imkClient
            self.controller = controller
        }

        func insertText(_ text: String, replacementRange: NSRange) {
            imkClient.insertText(text, replacementRange: replacementRange)
        }

        func setMarkedText(_ text: String, selectionRange: NSRange, replacementRange: NSRange) {
            imkClient.setMarkedText(Self.markedText(text, controller: controller),
                                    selectionRange: selectionRange, replacementRange: replacementRange)
        }

        private static func markedText(_ text: String, controller: IMKInputController?) -> NSAttributedString {
            let full = NSRange(location: 0, length: (text as NSString).length)
            guard full.length > 0 else { return NSAttributedString(string: text) }
            var base: [NSAttributedString.Key: Any] = [:]
            if let raw = controller?.mark(forStyle: Int(kTSMHiliteRawText), at: full) {
                for (key, value) in raw {
                    guard let name = key as? String else { continue }
                    base[NSAttributedString.Key(name)] = value
                }
            }
            return NSAttributedString(string: text, attributes: MarkedTextAttributes.ensureClauseSegment(base))
        }
    }

    // MARK: - Reconnect

    @discardableResult
    private func ensureConnected() -> Bool {
        if let b = bridge, b.isConnected { return true }
        return reconnect()
    }

    @discardableResult
    private func reconnect() -> Bool {
        bridge?.close()
        bridge = nil
        needsFocusResync = true
        do {
            bridge = try BridgeClient(socketPath: BridgeEndpoints.requestSocket, ioTimeoutMs: Self.requestIOTimeoutMs)
            NSLog("TigerMixedIME[reconnect] bridge connected")
            return true
        } catch {
            NSLog("TigerMixedIME[reconnect] still down: \(error)")
            return false
        }
    }
}

extension InputController: PushResponder {}
