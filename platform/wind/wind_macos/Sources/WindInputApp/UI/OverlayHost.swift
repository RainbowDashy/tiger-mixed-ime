import Cocoa
import os
import WindInputKit

/// Main-thread host for SHM-backed Toast and custom popup menu overlay levels.
final class OverlayHost: OverlayPanelDelegate {
    var sendExt: ((String, [String: Any]) -> Void)?
    var sendMenuPointer: ((UInt32, UInt32, Int32, Int32) -> Void)?

    private static let log = Logger(subsystem: "dev.tigerime.inputmethod.TigerMixedIME", category: "overlay")
    private static let menuWait: TimeInterval = 2
    private static let menuIdle: TimeInterval = 60
    private static let menuCap: TimeInterval = 120

    private var panels: [UInt32: OverlayPanel] = [:]
    private var readers: [UInt32: SharedMemoryReader] = [:]
    private var hideTimers: [UInt32: Timer] = [:]
    private var durations: [UInt32: Int32] = [:]
    private var hovering: Set<UInt32> = []
    private var gates: [UInt32: HoverGate] = [:]

    private var menuCatchers: [MenuCatcherPanel] = []
    private var pendingMotion: (x: Int32, y: Int32)?
    private var menuLevels: Set<UInt32> = []
    private var menuIdleTimer: Timer?
    private var menuCapTimer: Timer?
    private var menuWaitTimer: Timer?
    private var screenObserver: NSObjectProtocol?

    var isMenuOpen: Bool { !menuLevels.isEmpty }
    func isShown(_ kind: UInt32) -> Bool { panels[kind]?.isVisible ?? false }

    func apply(_ f: OverlayFrame) {
        let kind = f.kind
        guard kind == OverlayKind.toast || OverlayKind.isMenu(kind) else { return }
        if !f.isVisible || f.width == 0 || f.height == 0 {
            hide(kind)
            return
        }
        guard PanelGeometry.referenceScreen != nil, let image = loadImage(f) else {
            if kind == OverlayKind.menu, !isMenuOpen {
                sendExt?(ExtKind.menuDismiss, ["reason": "present_failed"])
            }
            return
        }
        let panel = panelFor(kind)
        let wasVisible = panel.isVisible
        panel.present(frame: f, image: image, wireRect: OverlayPlacer.place(f, workArea: workArea(for: f)))
        if OverlayKind.isMenu(kind) {
            menuLevelShown(kind)
        } else {
            if !wasVisible { gates[kind] = Self.newGate() }
            durations[kind] = f.durationMs
            armHide(kind)
        }
    }

    func serviceRestarted() {
        readers.values.forEach { $0.closeReader() }
        readers.removeAll()
        if isMenuOpen { dismissMenu(reason: "service_restart") }
        hideAll()
    }

    func hideAll() { Array(panels.keys).forEach { hide($0) } }

    func hide(_ kind: UInt32) {
        hideTimers[kind]?.invalidate(); hideTimers[kind] = nil
        durations[kind] = nil
        hovering.remove(kind)
        gates[kind] = nil
        panels[kind]?.hidePanel()
        if OverlayKind.isMenu(kind) { menuLevelHidden(kind) }
    }

    private func panelFor(_ kind: UInt32) -> OverlayPanel {
        if let p = panels[kind] { return p }
        let p = OverlayPanel(kind: kind)
        p.panelDelegate = self
        panels[kind] = p
        return p
    }

    static func shmName(for kind: UInt32) -> String {
        let tail = kind == OverlayKind.toast ? "_TST" : "_MN\(kind - OverlayKind.menu)"
        return "\(BridgeEndpoints.shmName)\(tail)"
    }

    private func reader(for kind: UInt32) -> SharedMemoryReader? {
        if let r = readers[kind] { return r }
        do {
            let r = try SharedMemoryReader(name: Self.shmName(for: kind), size: 4 * 1024 * 1024)
            readers[kind] = r
            return r
        } catch {
            Self.log.error("overlay SHM open failed kind=\(kind, privacy: .public): \(String(describing: error), privacy: .public)")
            return nil
        }
    }

    private func loadImage(_ f: OverlayFrame) -> NSImage? {
        guard let r = reader(for: f.kind), let snap = r.snapshot(),
              snap.width == Int(f.width), snap.height == Int(f.height) else { return nil }
        return CandidatePanelHost.makeNSImage(from: snap, scale: CGFloat(max(f.scale, 1)))
    }

    private func workArea(for f: OverlayFrame) -> WireRect {
        let ref = PanelGeometry.referenceHeight
        let screen = f.place == OverlayPlace.anchor
            ? PanelGeometry.anchorScreen(wireX: CGFloat(f.x), wireY: CGFloat(f.y))
            : PanelGeometry.screen(wireX: CGFloat(f.x), wireY: CGFloat(f.y))
        return Self.wireWorkArea(of: screen ?? PanelGeometry.referenceScreen, referenceHeight: ref)
    }

    static func wireWorkArea(of screen: NSScreen?, referenceHeight ref: CGFloat) -> WireRect {
        let vf = screen?.visibleFrame ?? .zero
        return WireRect(x: vf.minX, y: ref - vf.maxY, w: vf.width, h: vf.height)
    }

    private static func newGate() -> HoverGate {
        var g = HoverGate()
        let m = NSEvent.mouseLocation
        g.rebase(m.x, WireGeometry.flipY(m.y, screenHeight: PanelGeometry.referenceHeight))
        return g
    }

    private func armHide(_ kind: UInt32) {
        hideTimers[kind]?.invalidate(); hideTimers[kind] = nil
        guard let ms = durations[kind], ms > 0, !hovering.contains(kind) else { return }
        hideTimers[kind] = Timer.scheduledTimer(withTimeInterval: Double(ms) / 1000.0, repeats: false) { [weak self] _ in
            guard let self = self else { return }
            self.hideTimers[kind] = nil
            if !self.hovering.contains(kind) { self.hide(kind) }
        }
    }

    func overlayMouseExited(_ panel: OverlayPanel) {
        if hovering.remove(panel.kind) != nil { armHide(panel.kind) }
    }

    func overlayMouseMoved(_ panel: OverlayPanel, wireX: CGFloat, wireY: CGFloat) {
        let kind = panel.kind
        guard kind == OverlayKind.toast else { return }
        var g = gates[kind] ?? Self.newGate()
        let real = g.accept(wireX, wireY)
        gates[kind] = g
        if real, hovering.insert(kind).inserted {
            hideTimers[kind]?.invalidate(); hideTimers[kind] = nil
        }
    }

    func overlayMouseDown(_ panel: OverlayPanel, button: Int, wireX: CGFloat, wireY: CGFloat) {
        if OverlayInput.pressAction(kind: panel.kind, button: button) == .close { hide(panel.kind) }
    }

    func requestMenu(target: Int, at p: (CGFloat, CGFloat)) {
        let wa = Self.wireWorkArea(
            of: PanelGeometry.screen(wireX: p.0, wireY: p.1), referenceHeight: PanelGeometry.referenceHeight)
        sendExt?(ExtKind.menuOpen, [
            "target": target,
            "x": Int(p.0.rounded()),
            "y": Int(p.1.rounded()),
            "work": [Int(wa.x.rounded()), Int(wa.y.rounded()), Int(wa.right.rounded()), Int(wa.bottom.rounded())],
        ])
        armMenuWait()
    }

    private func menuLevelShown(_ kind: UInt32) {
        let first = menuLevels.isEmpty
        menuLevels.insert(kind)
        if first {
            menuWaitTimer?.invalidate(); menuWaitTimer = nil
            screenObserver = NotificationCenter.default.addObserver(
                forName: NSApplication.didChangeScreenParametersNotification, object: nil, queue: .main
            ) { [weak self] _ in self?.dismissMenu(reason: "screen_change") }
            menuCatchers.forEach { $0.uncover() }
            menuCatchers = NSScreen.screens.map { screen in
                let c = MenuCatcherPanel()
                c.onPointer = { [weak self] event, button, x, y in self?.menuPointer(event, button, x, y) }
                c.cover(screen)
                return c
            }
            menuCapTimer?.invalidate()
            menuCapTimer = Timer.scheduledTimer(withTimeInterval: Self.menuCap, repeats: false) { [weak self] _ in
                self?.dismissMenu(reason: "grab_cap")
            }
        }
        touchMenu()
    }

    private func menuLevelHidden(_ kind: UInt32) {
        guard menuLevels.remove(kind) != nil, menuLevels.isEmpty else { return }
        closeMenuUI()
    }

    private func closeMenuUI() {
        menuCatchers.forEach { $0.uncover() }
        menuCatchers.removeAll()
        menuIdleTimer?.invalidate(); menuIdleTimer = nil
        menuCapTimer?.invalidate(); menuCapTimer = nil
        menuWaitTimer?.invalidate(); menuWaitTimer = nil
        if let o = screenObserver { NotificationCenter.default.removeObserver(o); screenObserver = nil }
        pendingMotion = nil
        let m = NSEvent.mouseLocation
        let (wx, wy) = (m.x, WireGeometry.flipY(m.y, screenHeight: PanelGeometry.referenceHeight))
        if isShown(OverlayKind.toast) {
            if panels[OverlayKind.toast]?.containsWire(wx, wy) ?? false {
                hovering.insert(OverlayKind.toast)
            } else {
                hovering.remove(OverlayKind.toast)
            }
            gates[OverlayKind.toast] = Self.newGate()
            armHide(OverlayKind.toast)
        }
    }

    private func armMenuWait() {
        menuWaitTimer?.invalidate()
        menuWaitTimer = Timer.scheduledTimer(withTimeInterval: Self.menuWait, repeats: false) { [weak self] _ in
            guard let self = self else { return }
            self.menuWaitTimer = nil
            if !self.isMenuOpen { self.sendExt?(ExtKind.menuDismiss, ["reason": "no_frame"]) }
        }
    }

    private func touchMenu() {
        menuIdleTimer?.invalidate()
        menuIdleTimer = Timer.scheduledTimer(withTimeInterval: Self.menuIdle, repeats: false) { [weak self] _ in
            self?.dismissMenu(reason: "idle")
        }
    }

    private func menuPointer(_ event: UInt32, _ button: UInt32, _ x: CGFloat, _ y: CGFloat) {
        let (px, py) = (Int32(x.rounded()), Int32(y.rounded()))
        if event == 2 {
            touchMenu()
            flushMotion()
            sendMenuPointer?(event, button, px, py)
            return
        }
        let scheduled = pendingMotion != nil
        pendingMotion = (px, py)
        if !scheduled { DispatchQueue.main.async { [weak self] in self?.flushMotion() } }
    }

    private func flushMotion() {
        guard let m = pendingMotion else { return }
        pendingMotion = nil
        sendMenuPointer?(1, 0, m.x, m.y)
    }

    func dismissMenu(reason: String) {
        guard isMenuOpen else { return }
        menuLevels.forEach { panels[$0]?.hidePanel() }
        menuLevels.removeAll()
        closeMenuUI()
        sendExt?(ExtKind.menuDismiss, ["reason": reason])
    }
}
