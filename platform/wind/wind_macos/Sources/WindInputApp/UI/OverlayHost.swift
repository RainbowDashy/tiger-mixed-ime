// Modified 2026-12-14 for tiger-mixed-ime: use UID-scoped BridgeEndpoints.shmName for overlay SHM segments.
import Cocoa
import os
import WindInputKit

// OverlayHost — 光栅浮层（Toast / 自绘菜单各级）的承载层。
//
// 服务进程把这两类窗口按主题光栅化进各自的 SHM 段，`CMD_OVERLAY_FRAME` 通知这里；本类
// 读像素、按屏幕几何落位、管自动隐藏计时、把鼠标事件转成服务端认得的上行消息。
//
// 线程：只在主线程使用（AppKit 窗口、Timer）。`CandidatePanelHost` 收到 push 帧后
// `DispatchQueue.main.async` 再调进来。

final class OverlayHost: OverlayPanelDelegate {

    // MARK: 注入（由 CandidatePanelHost 接线）

    /// 上行扩展信封（kind, JSON 对象）。
    var sendExt: ((String, [String: Any]) -> Void)?
    /// 上行菜单指针事件（event, button, wireX, wireY）。
    var sendMenuPointer: ((UInt32, UInt32, Int32, Int32) -> Void)?

    private static let log = Logger(subsystem: "dev.tigerime.inputmethod.TigerMixedIME", category: "overlay")

    private var panels: [UInt32: OverlayPanel] = [:]
    private var readers: [UInt32: SharedMemoryReader] = [:]

    // MARK: Toast 自动隐藏与悬停保持

    private var hideTimers: [UInt32: Timer] = [:]
    private var durations: [UInt32: Int32] = [:]
    /// 指针正悬停在该层上（Toast；经 `HoverGate` 过滤静止指针）。
    private var hovering: Set<UInt32> = []
    private var gates: [UInt32: HoverGate] = [:]

    // MARK: 菜单

    /// 每块屏一个捕获窗（见 `MenuCatcherPanel`）。
    private var menuCatchers: [MenuCatcherPanel] = []
    /// 菜单指针移动的合并：每个 runloop 轮次最多发一条最新位置，免得主线程被阻塞写拖慢。
    private var pendingMotion: (x: Int32, y: Int32)?
    private var menuLevels: Set<UInt32> = []
    private var menuIdleTimer: Timer?
    private var menuCapTimer: Timer?
    /// 请求打开菜单后等第 0 级帧的计时：帧迟迟不来（解码失败 / 没开成），就地收口并通知服务端复位。
    private var menuWaitTimer: Timer?
    private var screenObserver: NSObjectProtocol?
    private static let menuWait: TimeInterval = 2
    private static let menuIdle: TimeInterval = 60
    private static let menuCap: TimeInterval = 120

    var isMenuOpen: Bool { !menuLevels.isEmpty }

    // MARK: - 查询

    func isShown(_ kind: UInt32) -> Bool {
        panels[kind]?.isVisible ?? false
    }

    // MARK: - 帧入口

    /// 处理一帧浮层通知。主线程。
    func apply(_ f: OverlayFrame) {
        let kind = f.kind
        guard kind == OverlayKind.toast || OverlayKind.isMenu(kind) else { return }
        if !f.isVisible || f.width == 0 || f.height == 0 {
            hide(kind)
            return
        }
        guard PanelGeometry.referenceScreen != nil, let image = loadImage(f) else {
            // 菜单第 0 级贴不出来：屏上没有菜单，服务端却已标记 menu_open 并在吞方向键 / 回车。
            if kind == OverlayKind.menu, !isMenuOpen {
                sendExt?(ExtKind.menuDismiss, ["reason": "present_failed"])
            }
            return
        }

        let panel = panelFor(kind)
        let wasVisible = panel.isVisible
        let rect = OverlayPlacer.place(f, workArea: workArea(for: f))
        panel.present(frame: f, image: image, wireRect: rect)

        if OverlayKind.isMenu(kind) {
            menuLevelShown(kind)
        } else {
            if !wasVisible { gates[kind] = Self.newGate() }
            durations[kind] = f.durationMs
            armHide(kind)
        }
    }

    /// 服务重启：旧 SHM 段被 unlink 重建，旧映射读到失效内存，须全部重开；菜单与 Toast 一并收掉。
    func serviceRestarted() {
        for r in readers.values { r.closeReader() }
        readers.removeAll()
        if isMenuOpen { dismissMenu(reason: "service_restart") }
        hideAll()
    }

    func hideAll() {
        for k in Array(panels.keys) { hide(k) }
    }

    func hide(_ kind: UInt32) {
        hideTimers[kind]?.invalidate()
        hideTimers[kind] = nil
        durations[kind] = nil
        hovering.remove(kind)
        gates[kind] = nil
        panels[kind]?.hidePanel()
        if OverlayKind.isMenu(kind) {
            menuLevelHidden(kind)
        }
    }

    // MARK: - SHM 与图像

    private func panelFor(_ kind: UInt32) -> OverlayPanel {
        if let p = panels[kind] { return p }
        let p = OverlayPanel(kind: kind)
        p.panelDelegate = self
        panels[kind] = p
        return p
    }

    static func shmName(for kind: UInt32) -> String {
        let tail: String
        if kind == OverlayKind.toast {
            tail = "_TST"
        } else {
            tail = "_MN\(kind - OverlayKind.menu)"
        }
        // 与 Rust `wind_bridge::endpoint::overlay_shm_name` 对齐：UID 隔离基名 + 层后缀。
        return "\(BridgeEndpoints.shmName)\(tail)"
    }

    private func reader(for kind: UInt32) -> SharedMemoryReader? {
        if let r = readers[kind] { return r }
        do {
            let r = try SharedMemoryReader(name: Self.shmName(for: kind), size: 4 * 1024 * 1024)
            readers[kind] = r
            return r
        } catch {
            Self.log.error("overlay SHM 打开失败 kind=\(kind, privacy: .public): \(String(describing: error), privacy: .public)")
            return nil
        }
    }

    private func loadImage(_ f: OverlayFrame) -> NSImage? {
        guard let r = reader(for: f.kind), let snap = r.snapshot() else { return nil }
        guard snap.width == Int(f.width), snap.height == Int(f.height) else { return nil }
        return CandidatePanelHost.makeNSImage(from: snap, scale: CGFloat(max(f.scale, 1)))
    }

    // MARK: - 落位

    /// 本帧落点所在屏的可见区（避开菜单栏 / Dock），换成 wire 坐标。
    private func workArea(for f: OverlayFrame) -> WireRect {
        let ref = PanelGeometry.referenceHeight
        let screen: NSScreen?
        if f.place == OverlayPlace.anchor {
            screen = PanelGeometry.anchorScreen(wireX: CGFloat(f.x), wireY: CGFloat(f.y))
        } else {
            screen = PanelGeometry.screen(wireX: CGFloat(f.x), wireY: CGFloat(f.y))
        }
        return Self.wireWorkArea(of: screen ?? PanelGeometry.referenceScreen, referenceHeight: ref)
    }

    static func wireWorkArea(of screen: NSScreen?, referenceHeight ref: CGFloat) -> WireRect {
        let vf = screen?.visibleFrame ?? .zero
        return WireRect(x: vf.minX, y: ref - vf.maxY, w: vf.width, h: vf.height)
    }

    // MARK: - 自动隐藏

    private static func newGate() -> HoverGate {
        var g = HoverGate()
        let m = NSEvent.mouseLocation
        g.rebase(m.x, WireGeometry.flipY(m.y, screenHeight: PanelGeometry.referenceHeight))
        return g
    }

    private func armHide(_ kind: UInt32) {
        hideTimers[kind]?.invalidate()
        hideTimers[kind] = nil
        guard let ms = durations[kind], ms > 0, !hovering.contains(kind) else { return }
        hideTimers[kind] = Timer.scheduledTimer(withTimeInterval: Double(ms) / 1000.0, repeats: false) {
            [weak self] _ in
            guard let self = self else { return }
            self.hideTimers[kind] = nil
            if !self.hovering.contains(kind) { self.hide(kind) }
        }
    }

    // MARK: - OverlayPanelDelegate

    func overlayMouseExited(_ panel: OverlayPanel) {
        let kind = panel.kind
        if hovering.remove(kind) != nil { armHide(kind) }
    }

    func overlayMouseMoved(_ panel: OverlayPanel, wireX: CGFloat, wireY: CGFloat) {
        let kind = panel.kind
        guard kind == OverlayKind.toast else { return }
        var g = gates[kind] ?? Self.newGate()
        let real = g.accept(wireX, wireY)
        gates[kind] = g
        if real, hovering.insert(kind).inserted {
            hideTimers[kind]?.invalidate()
            hideTimers[kind] = nil
        }
    }

    func overlayMouseDown(_ panel: OverlayPanel, button: Int, wireX: CGFloat, wireY: CGFloat) {
        let kind = panel.kind
        if OverlayInput.pressAction(kind: kind, button: button) == .close {
            hide(kind)
        }
    }

    // MARK: - 菜单请求

    /// 请求服务端打开自绘菜单。`at` 是菜单左上角的锚点（wire 点）；工作区取锚点所在屏的可见区。
    func requestMenu(target: Int, at p: (CGFloat, CGFloat)) {
        let wa = Self.wireWorkArea(
            of: PanelGeometry.screen(wireX: p.0, wireY: p.1), referenceHeight: PanelGeometry.referenceHeight)
        let body: [String: Any] = [
            "target": target,
            "x": Int(p.0.rounded()),
            "y": Int(p.1.rounded()),
            "work": [Int(wa.x.rounded()), Int(wa.y.rounded()),
                     Int(wa.right.rounded()), Int(wa.bottom.rounded())],
        ]
        sendExt?(ExtKind.menuOpen, body)
        armMenuWait()
    }

    // MARK: - 菜单生命周期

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
                c.onPointer = { [weak self] event, button, x, y in
                    self?.menuPointer(event, button, x, y)
                }
                c.cover(screen)
                return c
            }
            menuCapTimer?.invalidate()
            menuCapTimer = Timer.scheduledTimer(withTimeInterval: Self.menuCap, repeats: false) {
                [weak self] _ in self?.dismissMenu(reason: "grab_cap")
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
        menuWaitTimer = Timer.scheduledTimer(withTimeInterval: Self.menuWait, repeats: false) {
            [weak self] _ in
            guard let self = self else { return }
            self.menuWaitTimer = nil
            guard !self.isMenuOpen else { return }
            self.sendExt?(ExtKind.menuDismiss, ["reason": "no_frame"])
        }
    }

    private func touchMenu() {
        menuIdleTimer?.invalidate()
        menuIdleTimer = Timer.scheduledTimer(withTimeInterval: Self.menuIdle, repeats: false) {
            [weak self] _ in self?.dismissMenu(reason: "idle")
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
        if !scheduled {
            DispatchQueue.main.async { [weak self] in self?.flushMotion() }
        }
    }

    private func flushMotion() {
        guard let m = pendingMotion else { return }
        pendingMotion = nil
        sendMenuPointer?(1, 0, m.x, m.y)
    }

    func dismissMenu(reason: String) {
        guard isMenuOpen else { return }
        for k in menuLevels { panels[k]?.hidePanel() }
        menuLevels.removeAll()
        closeMenuUI()
        sendExt?(ExtKind.menuDismiss, ["reason": reason])
    }
}
