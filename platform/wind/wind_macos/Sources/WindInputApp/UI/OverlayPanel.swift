// Modified 2026-12-14 for tiger-mixed-ime: add .fullScreenAuxiliary to collectionBehavior.
import Cocoa
import WindInputKit

// OverlayPanel — 一层光栅浮层（Toast / 自绘菜单的一级）的窗口。
//
// 只贴图：像素是服务进程按主题画好、经各层独立的 SHM 段推来的，落位、计时、鼠标转发由 `OverlayHost` 做。

protocol OverlayPanelDelegate: AnyObject {
    func overlayMouseExited(_ panel: OverlayPanel)
    func overlayMouseMoved(_ panel: OverlayPanel, wireX: CGFloat, wireY: CGFloat)
    func overlayMouseDown(_ panel: OverlayPanel, button: Int, wireX: CGFloat, wireY: CGFloat)
}

final class OverlayContentView: NSView {
    private var image: NSImage?
    weak var owner: OverlayPanel?

    override var isFlipped: Bool { true }   // 左上原点，与位图行序一致
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    func setImage(_ img: NSImage) {
        image = img
        needsDisplay = true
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

    private var wirePoint: (CGFloat, CGFloat) {
        let m = NSEvent.mouseLocation
        return (m.x, WireGeometry.flipY(m.y, screenHeight: PanelGeometry.referenceHeight))
    }

    override func mouseExited(with event: NSEvent) {
        guard let o = owner else { return }
        o.panelDelegate?.overlayMouseExited(o)
    }

    override func mouseMoved(with event: NSEvent) {
        guard let o = owner else { return }
        let (x, y) = wirePoint
        o.panelDelegate?.overlayMouseMoved(o, wireX: x, wireY: y)
    }

    private func down(_ event: NSEvent, button: Int) {
        guard let o = owner else { return }
        let (x, y) = wirePoint
        o.panelDelegate?.overlayMouseDown(o, button: button, wireX: x, wireY: y)
    }

    override func mouseDown(with event: NSEvent) { down(event, button: 1) }
    override func rightMouseDown(with event: NSEvent) { down(event, button: 3) }
    override func otherMouseDown(with event: NSEvent) { down(event, button: 2) }
}

final class OverlayPanel: NSPanel {
    let kind: UInt32
    weak var panelDelegate: OverlayPanelDelegate?
    private(set) var frameInfo: OverlayFrame?
    private(set) var wireRect: WireRect?
    private let content = OverlayContentView()

    init(kind: UInt32) {
        self.kind = kind
        super.init(contentRect: NSRect(x: 0, y: 0, width: 40, height: 20),
                   styleMask: [.borderless, .nonactivatingPanel],
                   backing: .buffered,
                   defer: false)
        isOpaque = false
        backgroundColor = .clear
        hasShadow = false
        level = OverlayKind.isMenu(kind)
            ? NSWindow.Level(rawValue: NSWindow.Level.popUpMenu.rawValue + 2)
            : .popUpMenu
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        hidesOnDeactivate = false
        becomesKeyOnlyIfNeeded = true
        ignoresMouseEvents = OverlayKind.isMenu(kind)
        content.owner = self
        contentView = content
    }

    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }

    func present(frame f: OverlayFrame, image: NSImage, wireRect r: WireRect) {
        frameInfo = f
        wireRect = r
        content.frame = NSRect(origin: .zero, size: image.size)
        content.setImage(image)
        setContentSize(image.size)
        let origin = WireGeometry.cocoaOrigin(wireX: r.x, wireY: r.y, size: image.size,
                                              screenHeight: PanelGeometry.referenceHeight)
        setFrameOrigin(origin)
        orderFrontRegardless()
    }

    func hidePanel() {
        frameInfo = nil
        wireRect = nil
        orderOut(nil)
    }

    func containsWire(_ x: CGFloat, _ y: CGFloat) -> Bool {
        isVisible && (wireRect?.contains(x, y) ?? false)
    }
}
