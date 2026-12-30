import Foundation
import CoreGraphics

/// Cocoa bottom-left caret rect -> wire top-left `(x, y, height)`, guarding non-finite/overflow values.
public enum CaretCoords {
    private static let minClamp = CGFloat(Int32.min + 1)
    private static let maxClamp = CGFloat(Int32.max - 1)

    private static func clampToInt32(_ value: CGFloat) -> Int32 {
        if value.isNaN { return 0 }
        return Int32(min(max(value.rounded(), minClamp), maxClamp))
    }

    public static func caretRectToWire(_ rect: CGRect,
                                       screenHeight: CGFloat) -> (x: Int32, y: Int32, height: Int32) {
        guard rect.origin.x.isFinite, rect.origin.y.isFinite,
              rect.size.height.isFinite, screenHeight.isFinite else {
            return (x: 0, y: 0, height: 0)
        }
        let topLeftY = screenHeight - (rect.origin.y + rect.size.height)
        return (x: clampToInt32(rect.origin.x), y: clampToInt32(topLeftY), height: clampToInt32(rect.size.height))
    }
}
