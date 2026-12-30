import Foundation
import CoreGraphics

/// Rasterized overlay (Toast / custom popup menu) wire protocol and placement logic.
public enum OverlayKind {
    public static let toast: UInt32 = 3
    public static let menu: UInt32 = 4
    public static let menuLevels: UInt32 = 6

    public static func isMenu(_ kind: UInt32) -> Bool {
        kind >= menu && kind < menu + menuLevels
    }
}

public enum OverlayPlace {
    public static let absolute: UInt32 = 0
    public static let flip: UInt32 = 1
    public static let anchor: UInt32 = 3
    public static let exact: UInt32 = 4
}

public enum OverlayAnchor {
    public static let center: UInt32 = 1
    public static let topLeft: UInt32 = 2
    public static let topRight: UInt32 = 3
    public static let bottomLeft: UInt32 = 4
    public static let bottomRight: UInt32 = 5
    public static let topCenter: UInt32 = 6
    public static let bottomCenter: UInt32 = 7
}

public struct OverlayFrame: Equatable {
    public var kind: UInt32 = 0
    public var seq: UInt32 = 0
    public var width: UInt32 = 0
    public var height: UInt32 = 0
    public var flags: UInt32 = 0
    public var place: UInt32 = 0
    public var x: Int32 = 0
    public var y: Int32 = 0
    public var altX: Int32 = 0
    public var altY: Int32 = 0
    public var anchor: UInt32 = 0
    public var margin: Int32 = 0
    public var contentX: Int32 = 0
    public var contentY: Int32 = 0
    public var contentW: UInt32 = 0
    public var contentH: UInt32 = 0
    public var durationMs: Int32 = 0
    public var scale: Float = 1

    public init() {}

    public var isVisible: Bool { (flags & 0x1) != 0 }
    public var hasSoftwareShadow: Bool { (flags & 0x4) != 0 }
    public static let baseSize = 68

    public static func decode(_ p: Data) -> OverlayFrame? {
        guard p.count >= baseSize else { return nil }
        var f = OverlayFrame()
        func u(_ o: Int) -> UInt32 { p.readUInt32LE(at: o) }
        func i(_ o: Int) -> Int32 { Int32(bitPattern: p.readUInt32LE(at: o)) }
        f.kind = u(0); f.seq = u(4); f.width = u(8); f.height = u(12)
        f.flags = u(16); f.place = u(20)
        f.x = i(24); f.y = i(28); f.altX = i(32); f.altY = i(36)
        f.anchor = u(40); f.margin = i(44)
        f.contentX = i(48); f.contentY = i(52)
        f.contentW = u(56); f.contentH = u(60)
        f.durationMs = i(64)
        if p.count >= baseSize + 4 {
            let s = Float(bitPattern: u(baseSize))
            if s.isFinite && s >= 1 { f.scale = s }
        }
        return f
    }
}

public struct WireRect: Equatable {
    public var x: CGFloat
    public var y: CGFloat
    public var w: CGFloat
    public var h: CGFloat

    public init(x: CGFloat, y: CGFloat, w: CGFloat, h: CGFloat) {
        self.x = x; self.y = y; self.w = w; self.h = h
    }

    public var right: CGFloat { x + w }
    public var bottom: CGFloat { y + h }

    public func contains(_ px: CGFloat, _ py: CGFloat) -> Bool {
        px >= x && px < right && py >= y && py < bottom
    }
}

public enum OverlayPlacer {
    public struct Metrics: Equatable {
        public var width: CGFloat, height: CGFloat
        public var contentX: CGFloat, contentY: CGFloat
        public var contentW: CGFloat, contentH: CGFloat
    }

    public static func metrics(of f: OverlayFrame) -> Metrics {
        let s = CGFloat(max(f.scale, 1))
        let w = CGFloat(f.width) / s, h = CGFloat(f.height) / s
        return Metrics(
            width: w, height: h,
            contentX: CGFloat(f.contentX) / s, contentY: CGFloat(f.contentY) / s,
            contentW: f.contentW != 0 ? CGFloat(f.contentW) / s : w,
            contentH: f.contentH != 0 ? CGFloat(f.contentH) / s : h)
    }

    public static func place(_ f: OverlayFrame, workArea wa: WireRect) -> WireRect {
        let m = metrics(of: f)
        if f.place == OverlayPlace.exact {
            return WireRect(x: CGFloat(f.x) - m.contentX, y: CGFloat(f.y) - m.contentY, w: m.width, h: m.height)
        }
        let (cw, ch) = (m.contentW, m.contentH)
        let (left, top, right, bottom) = (wa.x, wa.y, wa.right, wa.bottom)
        var x = CGFloat(f.x), y = CGFloat(f.y)
        switch f.place {
        case OverlayPlace.flip:
            if x + cw > right { x = CGFloat(f.altX) }
            if y + ch > bottom {
                let alt = CGFloat(f.altY)
                y = alt >= top ? alt : bottom - ch
            }
        case OverlayPlace.anchor:
            let mg = CGFloat(f.margin)
            let cx = ((left + right) / 2 - cw / 2).rounded()
            let cy = ((top + bottom) / 2 - ch / 2).rounded()
            let l = left + mg, r = right - mg - cw, t = top + mg, b = bottom - mg - ch
            switch f.anchor {
            case OverlayAnchor.topLeft:      (x, y) = (l, t)
            case OverlayAnchor.topRight:     (x, y) = (r, t)
            case OverlayAnchor.bottomLeft:   (x, y) = (l, b)
            case OverlayAnchor.bottomRight:  (x, y) = (r, b)
            case OverlayAnchor.topCenter:    (x, y) = (cx, t)
            case OverlayAnchor.bottomCenter: (x, y) = (cx, b)
            default:                         (x, y) = (cx, cy)
            }
        default:
            break
        }
        if x + cw > right { x = right - cw }
        if x < left { x = left }
        if y + ch > bottom { y = bottom - ch }
        if y < top { y = top }
        return WireRect(x: x - m.contentX, y: y - m.contentY, w: m.width, h: m.height)
    }
}

public enum OverlayPress: Equatable {
    case none, close
}

public enum OverlayInput {
    public static func pressAction(kind: UInt32, button: Int) -> OverlayPress {
        (kind == OverlayKind.toast && (1...3).contains(button)) ? .close : .none
    }
}

/// Filters stationary pointer events delivered when a Toast appears directly under the cursor.
public struct HoverGate {
    private var x = CGFloat.nan
    private var y = CGFloat.nan

    public init() {}

    public mutating func rebase(_ px: CGFloat, _ py: CGFloat) { x = px; y = py }

    public mutating func accept(_ px: CGFloat, _ py: CGFloat) -> Bool {
        if px == x && py == y { return false }
        x = px; y = py
        return true
    }
}
