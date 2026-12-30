import Foundation
import CoreGraphics

// OverlayProtocol — 光栅浮层（Toast / 自绘菜单）的 wire 与纯逻辑。
//
// 服务进程把浮层按主题光栅化进各自的 SHM 段，`CMD_OVERLAY_FRAME` 只带「某层有新帧 /
// 该隐藏」与落位规则；`.app` 只负责贴图、按屏幕几何落位、计时、转发鼠标。
// 布局见 Rust `wind_ipc::codec::encode_overlay_frame`。
//
// 坐标单位：与候选窗一致，x/y/alt/margin 是 wire 点（原点在主屏左上、y 向下）；
// 位图尺寸与内容盒偏移 / 尺寸是位图像素，换算成点要除以帧里带的 `scale`。

public enum OverlayKind {
    public static let toast: UInt32 = 3
    /// 自绘菜单第 0 级；第 k 级子菜单是 `menu + k`。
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
    /// 服务端已按宿主报来的工作区算定，宿主原样摆放、不再夹回。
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

/// `CMD_OVERLAY_FRAME` (0x0513) 载荷。68 字节基础布局，72 字节版在末尾多一个 `scale`（f32 位型）。
public struct OverlayFrame: Equatable {
    public var kind: UInt32 = 0
    public var seq: UInt32 = 0
    /// 位图尺寸（像素，含软阴影扩边）。隐藏帧为 0。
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
    /// 内容盒在位图内的偏移与尺寸（像素）。
    public var contentX: Int32 = 0
    public var contentY: Int32 = 0
    public var contentW: UInt32 = 0
    public var contentH: UInt32 = 0
    /// 自动隐藏时长（毫秒）；0 = 常驻到下一帧或隐藏帧。计时归 `.app`。
    public var durationMs: Int32 = 0
    /// 位图像素 / wire 点；旧 68 字节帧缺省 1。
    public var scale: Float = 1

    public init() {}

    public var isVisible: Bool { (flags & 0x1) != 0 }
    public var hasSoftwareShadow: Bool { (flags & 0x4) != 0 }

    public static let baseSize = 68

    /// 解载荷；不足 68 字节返回 nil。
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

/// wire 下的矩形（点，原点在主屏左上，y 向下）。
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

    /// 位图 / 内容盒换算成点后的尺寸。
    public struct Metrics: Equatable {
        public var width: CGFloat, height: CGFloat
        public var contentX: CGFloat, contentY: CGFloat
        public var contentW: CGFloat, contentH: CGFloat
    }

    public static func metrics(of f: OverlayFrame) -> Metrics {
        let s = CGFloat(max(f.scale, 1))
        let w = CGFloat(f.width) / s, h = CGFloat(f.height) / s
        let cw = f.contentW != 0 ? CGFloat(f.contentW) / s : w
        let ch = f.contentH != 0 ? CGFloat(f.contentH) / s : h
        return Metrics(width: w, height: h,
                       contentX: CGFloat(f.contentX) / s, contentY: CGFloat(f.contentY) / s,
                       contentW: cw, contentH: ch)
    }

    /// 浮层窗口（含软阴影扩边）的 wire 矩形。`wa` 是落点所在屏的工作区（wire 坐标）。
    public static func place(_ f: OverlayFrame, workArea wa: WireRect) -> WireRect {
        let m = metrics(of: f)
        if f.place == OverlayPlace.exact {
            return WireRect(x: CGFloat(f.x) - m.contentX, y: CGFloat(f.y) - m.contentY,
                            w: m.width, h: m.height)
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
            let l = left + mg, r = right - mg - cw
            let t = top + mg, b = bottom - mg - ch
            switch f.anchor {
            case OverlayAnchor.topLeft: (x, y) = (l, t)
            case OverlayAnchor.topRight: (x, y) = (r, t)
            case OverlayAnchor.bottomLeft: (x, y) = (l, b)
            case OverlayAnchor.bottomRight: (x, y) = (r, b)
            case OverlayAnchor.topCenter: (x, y) = (cx, t)
            case OverlayAnchor.bottomCenter: (x, y) = (cx, b)
            default: (x, y) = (cx, cy)
            }
        default:
            break
        }
        // 夹回：先右/下再左/上，内容比工作区还大时保住左上角可见。
        if x + cw > right { x = right - cw }
        if x < left { x = left }
        if y + ch > bottom { y = bottom - ch }
        if y < top { y = top }
        return WireRect(x: x - m.contentX, y: y - m.contentY, w: m.width, h: m.height)
    }
}

// MARK: - 鼠标交互纯逻辑

public enum OverlayPress: Equatable {
    case none, close
}

public enum OverlayInput {

    /// 指针在某层浮层上按下时做什么。`button`：1 左 / 2 中 / 3 右。
    /// Toast 任意键点一下提前关掉。
    public static func pressAction(kind: UInt32, button: Int) -> OverlayPress {
        if kind == OverlayKind.toast && (1...3).contains(button) {
            return .close
        }
        return .none
    }
}

/// 悬停门控：「收到移动事件」不等于「用户动了鼠标」。Toast 弹在静止的指针下面时系统一样会发
/// 进入 / 移动事件，把它当悬停，Toast 就永远不会自动消失。以窗口出现那一刻的指针位置为基线，
/// 位置真变了才算。
public struct HoverGate {
    private var x = CGFloat.nan
    private var y = CGFloat.nan

    public init() {}

    /// 窗口从隐藏变为显示时调用。已显示时不要调（会抹掉真实悬停）。
    public mutating func rebase(_ px: CGFloat, _ py: CGFloat) { x = px; y = py }

    public mutating func accept(_ px: CGFloat, _ py: CGFloat) -> Bool {
        if px == x && py == y { return false }
        x = px; y = py
        return true
    }
}
