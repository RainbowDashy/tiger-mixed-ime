// Modified 2026-12-14 for tiger-mixed-ime: add .fullScreenAuxiliary, prevent
// CandidatePanel from becoming key/main window, and clamp live drag
// origin to target screen visibleFrame.
import Cocoa
import WindInputKit

// CandidatePanel — IMKit `.app` 候选框浮窗 (含鼠标点选).
//
// 设计要点 (与 rime/squirrel SquirrelPanel.m 对齐):
//   - styleMask: [.borderless, .nonactivatingPanel] — 无标题栏, 不抢键盘焦点
//   - level = .popUpMenu — 浮在普通窗上, 不抢全屏窗
//   - collectionBehavior 含 .canJoinAllSpaces — 跟随用户切 Space
//   - isOpaque=false + backgroundColor=clear — 让候选框 RGBA alpha 走起
//   - hidesOnDeactivate=false — 切到别的 .app 时不消失 (IME 全局)

/// 自绘候选框 bitmap + 处理鼠标命中的内容视图。
final class CandidateContentView: NSView {
    private var image: NSImage?
    private var hitRects: [CandidateHitRect] = []
    /// 无悬停哨兵：须区别于翻页器 hover(-1 上页 / -2 下页)，故不能复用 -1。
    static let noHover = Int(Int32.min)
    private var lastHover: Int = CandidateContentView.noHover
    var onSelect: ((Int) -> Void)?
    var onHover: ((Int) -> Void)?
    /// 右键：候选上 → 该候选页内下标（≥0）；空白 / 翻页区 → -1（主菜单）。
    var onContextMenu: ((Int) -> Void)?
    var onScroll: ((Int32) -> Void)?
    var onDragMoved: (() -> Void)?
    private var dragAnchor: NSPoint?
    private var dragOrigin: NSPoint?
    private var dragMoved = false
    private static let dragThreshold: CGFloat = 3
    /// 按下时命中的候选/翻页键。选词等到**松开**且仍落在同一项上才发, 见 `mouseUp`。
    private var pressedIndex: Int?
    override var isFlipped: Bool { true }

    func update(image: NSImage, rects: [CandidateHitRect]) {
        self.image = image
        self.hitRects = rects
        needsDisplay = true
    }

    func setRects(_ rects: [CandidateHitRect]) {
        self.hitRects = rects
    }

    override func draw(_ dirtyRect: NSRect) {
        image?.draw(in: bounds)
    }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        trackingAreas.forEach { removeTrackingArea($0) }
        addTrackingArea(NSTrackingArea(rect: .zero,
                                       options: [.activeAlways, .mouseMoved, .mouseEnteredAndExited, .inVisibleRect],
                                       owner: self, userInfo: nil))
    }

    private func hitIndex(_ event: NSEvent) -> Int? {
        let p = convert(event.locationInWindow, from: nil)
        for r in hitRects where r.contains(px: p.x, py: p.y) { return Int(r.index) }
        return nil
    }

    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override func mouseDown(with event: NSEvent) {
        pressedIndex = nil
        dragAnchor = nil
        dragOrigin = nil
        dragMoved = false
        if let idx = hitIndex(event) { pressedIndex = idx; return }
        guard let win = window else { return }
        dragAnchor = NSEvent.mouseLocation
        dragOrigin = win.frame.origin
        dragMoved = false
    }

    override func mouseDragged(with event: NSEvent) {
        guard let anchor = dragAnchor, let origin = dragOrigin, let win = window else { return }
        let now = NSEvent.mouseLocation
        let (dx, dy) = (now.x - anchor.x, now.y - anchor.y)
        if !dragMoved {
            guard abs(dx) >= Self.dragThreshold || abs(dy) >= Self.dragThreshold else { return }
            dragMoved = true
        }
        let rawNext = NSPoint(x: origin.x + dx, y: origin.y + dy)
        let targetScreen = NSScreen.screens.first(where: { $0.frame.contains(now) })
            ?? PanelGeometry.screen(containing: NSRect(origin: rawNext, size: win.frame.size))
        let next = targetScreen.map {
            WireGeometry.clamp(origin: rawNext, size: win.frame.size, visibleFrame: $0.visibleFrame)
        } ?? rawNext
        win.setFrameOrigin(next)
        onDragMoved?()
    }

    override func mouseUp(with event: NSEvent) {
        defer { dragAnchor = nil; dragOrigin = nil; dragMoved = false }
        if let idx = pressedIndex {
            pressedIndex = nil
            if hitIndex(event) == idx { onSelect?(idx) }
        }
    }

    override func rightMouseDown(with event: NSEvent) {
        if let idx = hitIndex(event), idx >= 0 {
            onContextMenu?(idx)
        } else {
            onContextMenu?(-1)
        }
    }

    override func mouseMoved(with event: NSEvent) {
        let report = hitIndex(event) ?? CandidateContentView.noHover
        if report != lastHover { lastHover = report; onHover?(report) }
    }

    override func scrollWheel(with event: NSEvent) {
        let dy = event.scrollingDeltaY
        guard dy != 0 else { return }
        if event.phase == .began || event.momentumPhase == .began {
            scrollAccum = 0
        }
        scrollAccum += dy
        let step = event.hasPreciseScrollingDeltas ? Self.preciseStep : 1
        let notches = (scrollAccum / step).rounded(.towardZero)
        guard notches != 0 else { return }
        scrollAccum -= notches * step
        onScroll?(Int32(notches) * 120)
    }

    private var scrollAccum: CGFloat = 0
    private static let preciseStep: CGFloat = 10

    override func mouseExited(with event: NSEvent) {
        let none = CandidateContentView.noHover
        if lastHover != none { lastHover = none; onHover?(none) }
    }
}

final class CandidatePanel: NSPanel {
    private let content = CandidateContentView()

    var onSelect: ((Int) -> Void)? {
        get { content.onSelect }
        set { content.onSelect = newValue }
    }
    var onHover: ((Int) -> Void)? {
        get { content.onHover }
        set { content.onHover = newValue }
    }
    var onContextMenu: ((Int) -> Void)? {
        get { content.onContextMenu }
        set { content.onContextMenu = newValue }
    }
    var onScroll: ((Int32) -> Void)? {
        get { content.onScroll }
        set { content.onScroll = newValue }
    }

    /// 本次组合内用户拖动后的落点 (wire 左上角)。
    private var dragPin: (x: CGFloat, y: CGFloat)?

    init() {
        super.init(contentRect: NSRect(x: 0, y: 0, width: 200, height: 60),
                   styleMask: [.borderless, .nonactivatingPanel],
                   backing: .buffered,
                   defer: false)
        self.isOpaque = false
        self.backgroundColor = .clear
        self.hasShadow = true
        self.level = .popUpMenu
        self.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        self.hidesOnDeactivate = false
        self.becomesKeyOnlyIfNeeded = true
        self.contentView = content
        content.onDragMoved = { [weak self] in self?.pinCurrentPosition() }
        if windowNumber == 0 {
            NSLog("CandidatePanel: windowNumber == 0, 窗口未注册到窗口服务器, 候选框将不会显示; 须在 NSApplication.shared 之后构造")
        }
    }

    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }

    private func pinCurrentPosition() {
        guard let p = PanelGeometry.wireTopLeft(of: frame) else { return }
        dragPin = (CGFloat(p.x), CGFloat(p.y))
    }

    func show(image: NSImage, atScreenPoint p: NSPoint, rects: [CandidateHitRect],
              absolute: Bool = false, above: CGPoint? = nil, placeBox: CGRect? = nil) {
        content.frame = NSRect(origin: .zero, size: image.size)
        content.update(image: image, rects: rects)
        self.setContentSize(image.size)

        guard let screen = PanelGeometry.referenceScreen else {
            self.orderFrontRegardless()
            return
        }
        let size = image.size

        if let pin = dragPin {
            if let origin = PanelGeometry.cocoaOrigin(wireX: pin.x, wireY: pin.y, size: size) {
                self.setFrameOrigin(origin)
            }
        } else if absolute {
            if let origin = PanelGeometry.cocoaOrigin(wireX: p.x, wireY: p.y, size: size) {
                self.setFrameOrigin(origin)
            }
        } else {
            let probeX = p.x + (placeBox?.minX ?? 0), probeY = p.y + (placeBox?.minY ?? 0)
            let caretScreen = PanelGeometry.screen(wireX: probeX, wireY: probeY - 4) ?? screen
            let origin = WireGeometry.followCaretOrigin(
                wireX: p.x, wireY: p.y, size: size,
                screenHeight: screen.frame.height, visibleFrame: caretScreen.visibleFrame,
                above: above, box: placeBox)
            self.setFrameOrigin(origin)
        }
        self.orderFrontRegardless()
        if self.hasShadow { self.invalidateShadow() }
    }

    func updateRects(_ rects: [CandidateHitRect]) {
        content.setRects(rects)
    }

    func hidePanel() {
        dragPin = nil
        self.orderOut(nil)
    }
}
