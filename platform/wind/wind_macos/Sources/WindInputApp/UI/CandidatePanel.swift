import Cocoa
import WindInputKit

final class CandidateContentView: NSView {
    static let noHover = Int(Int32.min)
    private static let dragThreshold: CGFloat = 3
    private static let preciseStep: CGFloat = 10

    private var image: NSImage?
    private var hitRects: [CandidateHitRect] = []
    private var lastHover: Int = CandidateContentView.noHover
    private var dragAnchor: NSPoint?
    private var dragOrigin: NSPoint?
    private var dragMoved = false
    private var pressedIndex: Int?
    private var scrollAccum: CGFloat = 0

    var onSelect: ((Int) -> Void)?
    var onHover: ((Int) -> Void)?
    var onContextMenu: ((Int) -> Void)?
    var onScroll: ((Int32) -> Void)?
    var onDragMoved: (() -> Void)?

    override var isFlipped: Bool { true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    func update(image: NSImage, rects: [CandidateHitRect]) {
        self.image = image
        self.hitRects = rects
        needsDisplay = true
    }

    func setRects(_ rects: [CandidateHitRect]) { hitRects = rects }

    override func draw(_ dirtyRect: NSRect) { image?.draw(in: bounds) }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        trackingAreas.forEach { removeTrackingArea($0) }
        addTrackingArea(NSTrackingArea(
            rect: .zero, options: [.activeAlways, .mouseMoved, .mouseEnteredAndExited, .inVisibleRect],
            owner: self, userInfo: nil))
    }

    private func hitIndex(_ event: NSEvent) -> Int? {
        let p = convert(event.locationInWindow, from: nil)
        return hitRects.first { $0.contains(px: p.x, py: p.y) }.map { Int($0.index) }
    }

    override func mouseDown(with event: NSEvent) {
        pressedIndex = nil; dragAnchor = nil; dragOrigin = nil; dragMoved = false
        if let idx = hitIndex(event) { pressedIndex = idx; return }
        guard let win = window else { return }
        dragAnchor = NSEvent.mouseLocation
        dragOrigin = win.frame.origin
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
        onContextMenu?(hitIndex(event).flatMap { $0 >= 0 ? $0 : nil } ?? -1)
    }

    override func mouseMoved(with event: NSEvent) {
        let report = hitIndex(event) ?? CandidateContentView.noHover
        if report != lastHover { lastHover = report; onHover?(report) }
    }

    override func scrollWheel(with event: NSEvent) {
        let dy = event.scrollingDeltaY
        guard dy != 0 else { return }
        if event.phase == .began || event.momentumPhase == .began { scrollAccum = 0 }
        scrollAccum += dy
        let step = event.hasPreciseScrollingDeltas ? Self.preciseStep : 1
        let notches = (scrollAccum / step).rounded(.towardZero)
        guard notches != 0 else { return }
        scrollAccum -= notches * step
        onScroll?(Int32(notches) * 120)
    }

    override func mouseExited(with event: NSEvent) {
        if lastHover != CandidateContentView.noHover {
            lastHover = CandidateContentView.noHover
            onHover?(CandidateContentView.noHover)
        }
    }
}

final class CandidatePanel: NSPanel {
    private let content = CandidateContentView()
    private var dragPin: (x: CGFloat, y: CGFloat)?

    var onSelect: ((Int) -> Void)?      { get { content.onSelect }      set { content.onSelect = newValue } }
    var onHover: ((Int) -> Void)?       { get { content.onHover }       set { content.onHover = newValue } }
    var onContextMenu: ((Int) -> Void)? { get { content.onContextMenu } set { content.onContextMenu = newValue } }
    var onScroll: ((Int32) -> Void)?    { get { content.onScroll }      set { content.onScroll = newValue } }

    init() {
        super.init(contentRect: NSRect(x: 0, y: 0, width: 200, height: 60),
                   styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        isOpaque = false
        backgroundColor = .clear
        hasShadow = true
        level = .popUpMenu
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        hidesOnDeactivate = false
        becomesKeyOnlyIfNeeded = true
        contentView = content
        content.onDragMoved = { [weak self] in self?.pinCurrentPosition() }
        if windowNumber == 0 {
            NSLog("CandidatePanel: windowNumber == 0; must construct after NSApplication.shared")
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
        setContentSize(image.size)

        guard let screen = PanelGeometry.referenceScreen else {
            orderFrontRegardless()
            return
        }
        let size = image.size
        if let pin = dragPin {
            if let origin = PanelGeometry.cocoaOrigin(wireX: pin.x, wireY: pin.y, size: size) { setFrameOrigin(origin) }
        } else if absolute {
            if let origin = PanelGeometry.cocoaOrigin(wireX: p.x, wireY: p.y, size: size) { setFrameOrigin(origin) }
        } else {
            let probeX = p.x + (placeBox?.minX ?? 0), probeY = p.y + (placeBox?.minY ?? 0)
            let caretScreen = PanelGeometry.screen(wireX: probeX, wireY: probeY - 4) ?? screen
            setFrameOrigin(WireGeometry.followCaretOrigin(
                wireX: p.x, wireY: p.y, size: size,
                screenHeight: screen.frame.height, visibleFrame: caretScreen.visibleFrame,
                above: above, box: placeBox))
        }
        orderFrontRegardless()
        if hasShadow { invalidateShadow() }
    }

    func updateRects(_ rects: [CandidateHitRect]) { content.setRects(rects) }

    func hidePanel() {
        dragPin = nil
        orderOut(nil)
    }
}
