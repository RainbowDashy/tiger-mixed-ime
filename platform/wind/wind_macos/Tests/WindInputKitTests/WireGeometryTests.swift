import XCTest
@testable import WindInputKit

final class WireGeometryTests: XCTestCase {
    private let H: CGFloat = 1080
    private let vf = CGRect(x: 0, y: 0, width: 1920, height: 1055)
    private let sideVF = CGRect(x: 1920, y: 0, width: 2560, height: 1415)
    private let skinSize = CGSize(width: 300, height: 100)
    private let skinBox = CGRect(x: 20, y: 30, width: 260, height: 50)

    private func contentWireTopBottom(_ o: CGPoint) -> (top: CGFloat, bottom: CGFloat) {
        let windowTop = WireGeometry.flipY(o.y + skinSize.height, screenHeight: H)
        return (windowTop + skinBox.minY, windowTop + skinBox.maxY)
    }

    func testFlipYIsSelfInverse() {
        for y in [CGFloat(0), 1, 540, 1079, 1080] {
            XCTAssertEqual(WireGeometry.flipY(WireGeometry.flipY(y, screenHeight: H), screenHeight: H), y)
        }
    }

    func testWireTopLeftMapsScreenTopToZero() {
        let size = CGSize(width: 200, height: 60)
        let p = WireGeometry.wireTopLeft(of: CGRect(origin: CGPoint(x: 30, y: H - size.height), size: size), screenHeight: H)
        XCTAssertEqual(p.x, 30); XCTAssertEqual(p.y, 0)
    }

    func testWireAndCocoaRoundTrip() {
        let size = CGSize(width: 240, height: 72)
        for (wx, wy) in [(CGFloat(0), CGFloat(0)), (100, 200), (1680, 1008), (-40, 13)] {
            let origin = WireGeometry.cocoaOrigin(wireX: wx, wireY: wy, size: size, screenHeight: H)
            let back = WireGeometry.wireTopLeft(of: CGRect(origin: origin, size: size), screenHeight: H)
            XCTAssertEqual(CGFloat(back.x), wx); XCTAssertEqual(CGFloat(back.y), wy)
        }
    }

    func testClampPullsBackFromRightAndBottom() {
        let size = CGSize(width: 200, height: 60)
        let out = WireGeometry.clamp(origin: CGPoint(x: 1900, y: -30), size: size, visibleFrame: vf)
        XCTAssertEqual(out.x, vf.maxX - size.width); XCTAssertEqual(out.y, vf.minY)
    }

    func testClampRespectsTopOfVisibleFrame() {
        let size = CGSize(width: 200, height: 60)
        let out = WireGeometry.clamp(origin: CGPoint(x: 10, y: 1040), size: size, visibleFrame: vf)
        XCTAssertEqual(out.y, vf.maxY - size.height)
    }

    func testClampKeepsTopLeftVisibleWhenOversized() {
        let huge = CGSize(width: 3000, height: 2000)
        let out = WireGeometry.clamp(origin: CGPoint(x: 500, y: 500), size: huge, visibleFrame: vf)
        XCTAssertEqual(out.x, vf.minX); XCTAssertEqual(out.y, vf.minY)
    }

    func testFollowCaretStaysOnSecondaryScreen() {
        let size = CGSize(width: 300, height: 60)
        let out = WireGeometry.followCaretOrigin(wireX: 2500, wireY: 400, size: size, screenHeight: H, visibleFrame: sideVF)
        XCTAssertEqual(out.x, 2500)
        XCTAssertEqual(out.y, WireGeometry.flipY(400, screenHeight: H) - size.height)
    }

    func testFollowCaretPullsBackAtSecondaryRightEdge() {
        let size = CGSize(width: 300, height: 60)
        let out = WireGeometry.followCaretOrigin(wireX: 4400, wireY: 400, size: size, screenHeight: H, visibleFrame: sideVF)
        XCTAssertEqual(out.x, sideVF.maxX - size.width)
    }

    func testFollowCaretFlipsAboveNearBottom() {
        let size = CGSize(width: 300, height: 60)
        let out = WireGeometry.followCaretOrigin(wireX: 100, wireY: 1060, size: size, screenHeight: H, visibleFrame: vf)
        XCTAssertEqual(out.y, WireGeometry.flipY(1060, screenHeight: H) + 18)
    }

    func testFollowCaretAboveGapIsConfigurable() {
        let size = CGSize(width: 120, height: 34)
        let out = WireGeometry.followCaretOrigin(wireX: 100, wireY: 1060, size: size, screenHeight: H, visibleFrame: vf, aboveGap: 2)
        XCTAssertEqual(out.y, WireGeometry.flipY(1060, screenHeight: H) + 2)
    }

    func testSkinBelowKeepsContentUnderCaret() {
        let out = WireGeometry.followCaretOrigin(
            wireX: 480, wireY: 572, size: skinSize, screenHeight: H, visibleFrame: vf,
            above: CGPoint(x: 480, y: 498), box: skinBox)
        XCTAssertEqual(out.x, 480); XCTAssertEqual(contentWireTopBottom(out).top, 602)
    }

    func testSkinFlipDecidedByContentBox() {
        let out = WireGeometry.followCaretOrigin(
            wireX: 480, wireY: 990, size: skinSize, screenHeight: H, visibleFrame: vf,
            above: CGPoint(x: 480, y: 916), box: skinBox)
        XCTAssertEqual(contentWireTopBottom(out).top, 1020)
        XCTAssertEqual(out.y, WireGeometry.flipY(990, screenHeight: H) - skinSize.height)
    }

    func testSkinFlipAboveUsesServerAbovePoint() {
        let out = WireGeometry.followCaretOrigin(
            wireX: 480, wireY: 1030, size: skinSize, screenHeight: H, visibleFrame: vf,
            above: CGPoint(x: 470, y: 956), box: skinBox)
        XCTAssertEqual(out.x, 470); XCTAssertEqual(contentWireTopBottom(out).bottom, 1036)
    }

    func testSkinClampUsesContentBox() {
        let out = WireGeometry.followCaretOrigin(
            wireX: 1650, wireY: 572, size: skinSize, screenHeight: H, visibleFrame: vf,
            above: CGPoint(x: 1650, y: 498), box: skinBox)
        XCTAssertEqual(out.x + skinBox.maxX, vf.maxX)
        let top = WireGeometry.followCaretOrigin(
            wireX: 480, wireY: -20, size: skinSize, screenHeight: H, visibleFrame: vf,
            above: CGPoint(x: 480, y: -100), box: skinBox)
        XCTAssertEqual(contentWireTopBottom(top).top, H - vf.maxY)
    }
}
