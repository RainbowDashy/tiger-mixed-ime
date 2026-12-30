import Foundation
import CoreGraphics

/// Bidirectional wire (top-left, y-down) <-> Cocoa (bottom-left, y-up) geometry using the primary screen height.
public enum WireGeometry {

    public static func flipY(_ y: CGFloat, screenHeight: CGFloat) -> CGFloat {
        screenHeight - y
    }

    public static func wireTopLeft(of frame: CGRect, screenHeight: CGFloat) -> (x: Int32, y: Int32) {
        (Int32(frame.origin.x.rounded()), Int32(flipY(frame.maxY, screenHeight: screenHeight).rounded()))
    }

    public static func cocoaOrigin(wireX: CGFloat, wireY: CGFloat, size: CGSize,
                                   screenHeight: CGFloat) -> CGPoint {
        CGPoint(x: wireX, y: flipY(wireY, screenHeight: screenHeight) - size.height)
    }

    public static func followCaretOrigin(wireX: CGFloat, wireY: CGFloat, size: CGSize,
                                         screenHeight: CGFloat, visibleFrame vf: CGRect,
                                         aboveGap: CGFloat = 18,
                                         above: CGPoint? = nil, box: CGRect? = nil) -> CGPoint {
        let b = box.flatMap { $0.width > 0 && $0.height > 0 ? $0 : nil } ?? CGRect(origin: .zero, size: size)
        let dx = b.minX, dy = size.height - b.maxY
        var x = wireX
        var y = flipY(wireY, screenHeight: screenHeight) - size.height
        if y + dy < vf.minY {
            if let a = above {
                x = a.x
                y = flipY(a.y, screenHeight: screenHeight) - size.height
            } else {
                y = flipY(wireY, screenHeight: screenHeight) + aboveGap
            }
        }
        if x + dx + b.width > vf.maxX { x = vf.maxX - b.width - dx }
        if x + dx < vf.minX { x = vf.minX - dx }
        if y + dy + b.height > vf.maxY { y = vf.maxY - b.height - dy }
        if y + dy < vf.minY { y = vf.minY - dy }
        return CGPoint(x: x, y: y)
    }

    public static func clamp(origin: CGPoint, size: CGSize, visibleFrame vf: CGRect) -> CGPoint {
        var x = origin.x, y = origin.y
        if x + size.width > vf.maxX { x = vf.maxX - size.width }
        if x < vf.minX { x = vf.minX }
        if y + size.height > vf.maxY { y = vf.maxY - size.height }
        if y < vf.minY { y = vf.minY }
        return CGPoint(x: x, y: y)
    }
}
