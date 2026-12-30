import Cocoa
import WindInputKit

/// Per-screen nearly transparent catcher panel that forwards pointer events while a custom menu is open.
final class MenuCatcherPanel: NSPanel {
    var onPointer: ((UInt32, UInt32, CGFloat, CGFloat) -> Void)?
    private let catcher = CatcherView()

    init() {
        super.init(contentRect: .zero, styleMask: [.borderless, .nonactivatingPanel],
                   backing: .buffered, defer: false)
        isOpaque = false
        backgroundColor = NSColor(calibratedWhite: 0, alpha: 0.01)
        hasShadow = false
        level = NSWindow.Level(rawValue: NSWindow.Level.popUpMenu.rawValue + 1)
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        hidesOnDeactivate = false
        becomesKeyOnlyIfNeeded = true
        acceptsMouseMovedEvents = true
        ignoresMouseEvents = false
        catcher.owner = self
        contentView = catcher
    }

    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }

    func cover(_ screen: NSScreen) {
        setFrame(screen.frame, display: false)
        catcher.frame = NSRect(origin: .zero, size: screen.frame.size)
        orderFrontRegardless()
    }

    func uncover() { orderOut(nil) }

    fileprivate func report(_ event: UInt32, _ button: UInt32) {
        let m = NSEvent.mouseLocation
        onPointer?(event, button, m.x, WireGeometry.flipY(m.y, screenHeight: PanelGeometry.referenceHeight))
    }
}

private final class CatcherView: NSView {
    weak var owner: MenuCatcherPanel?

    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        trackingAreas.forEach { removeTrackingArea($0) }
        addTrackingArea(NSTrackingArea(
            rect: .zero, options: [.activeAlways, .mouseMoved, .inVisibleRect], owner: self, userInfo: nil))
    }

    override func mouseMoved(with event: NSEvent)        { owner?.report(1, 0) }
    override func mouseDragged(with event: NSEvent)      { owner?.report(1, 0) }
    override func rightMouseDragged(with event: NSEvent) { owner?.report(1, 0) }
    override func otherMouseDragged(with event: NSEvent) { owner?.report(1, 0) }
    override func mouseDown(with event: NSEvent)         { owner?.report(2, 1) }
    override func rightMouseDown(with event: NSEvent)    { owner?.report(2, 3) }
    override func otherMouseDown(with event: NSEvent)    { owner?.report(2, 2) }
}
