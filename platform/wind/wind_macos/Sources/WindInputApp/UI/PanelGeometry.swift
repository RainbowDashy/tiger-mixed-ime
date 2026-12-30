import Cocoa
import WindInputKit

/// Connects `WireGeometry` to real `NSScreen` frames (primary screen for Y-flip, target screen for clamping).
enum PanelGeometry {
    static var referenceScreen: NSScreen? { NSScreen.screens.first }
    static var referenceHeight: CGFloat { referenceScreen?.frame.height ?? 0 }

    static func screen(containing rect: NSRect) -> NSScreen? {
        NSScreen.screens.first { $0.frame.intersects(rect) } ?? referenceScreen
    }

    static func screen(wireX: CGFloat, wireY: CGFloat) -> NSScreen? {
        guard let ref = referenceScreen else { return nil }
        let p = NSPoint(x: wireX, y: WireGeometry.flipY(wireY, screenHeight: ref.frame.height))
        if let s = NSScreen.screens.first(where: { $0.frame.contains(p) }) { return s }
        func dist2(_ r: NSRect) -> CGFloat {
            let dx = max(r.minX - p.x, 0, p.x - r.maxX)
            let dy = max(r.minY - p.y, 0, p.y - r.maxY)
            return dx * dx + dy * dy
        }
        return NSScreen.screens.min(by: { dist2($0.frame) < dist2($1.frame) }) ?? ref
    }

    static func anchorScreen(wireX: CGFloat, wireY: CGFloat) -> NSScreen? {
        let mouse = NSEvent.mouseLocation
        if let s = NSScreen.screens.first(where: { $0.frame.contains(mouse) }) { return s }
        if let ref = referenceScreen {
            let p = NSPoint(x: wireX, y: WireGeometry.flipY(wireY, screenHeight: ref.frame.height))
            if let s = NSScreen.screens.first(where: { $0.frame.contains(p) }) { return s }
        }
        return referenceScreen
    }

    static func wireTopLeft(of frame: NSRect) -> (x: Int32, y: Int32)? {
        referenceScreen.map { WireGeometry.wireTopLeft(of: frame, screenHeight: $0.frame.height) }
    }

    static func cocoaOrigin(wireX: CGFloat, wireY: CGFloat, size: NSSize) -> NSPoint? {
        guard let ref = referenceScreen else { return nil }
        let o = WireGeometry.cocoaOrigin(wireX: wireX, wireY: wireY, size: size, screenHeight: ref.frame.height)
        return clamped(o, size: size)
    }

    static func clamped(_ origin: NSPoint, size: NSSize) -> NSPoint {
        guard let s = screen(containing: NSRect(origin: origin, size: size)) else { return origin }
        return WireGeometry.clamp(origin: origin, size: size, visibleFrame: s.visibleFrame)
    }
}
