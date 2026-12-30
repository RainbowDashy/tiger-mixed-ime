import XCTest
import CoreGraphics
@testable import WindInputKit

final class CaretCoordsTests: XCTestCase {

    func testCaretRectToWire_SingleMonitor_BottomLeftToTopLeft() {
        let (x, y, h) = CaretCoords.caretRectToWire(CGRect(x: 100, y: 800, width: 18, height: 18), screenHeight: 1000)
        XCTAssertEqual(x, 100); XCTAssertEqual(y, 182); XCTAssertEqual(h, 18)
    }

    func testCaretRectToWire_AtBottomOfScreen() {
        let (_, y, h) = CaretCoords.caretRectToWire(CGRect(x: 0, y: 0, width: 10, height: 20), screenHeight: 1000)
        XCTAssertEqual(y, 980); XCTAssertEqual(h, 20)
    }

    func testCaretRectToWire_AtTopOfScreen() {
        let (_, y, _) = CaretCoords.caretRectToWire(CGRect(x: 0, y: 980, width: 10, height: 20), screenHeight: 1000)
        XCTAssertEqual(y, 0)
    }

    func testCaretRectToWire_FractionalRounding() {
        let (x, _, h) = CaretCoords.caretRectToWire(CGRect(x: 100.7, y: 800.3, width: 18, height: 18.4), screenHeight: 1000)
        XCTAssertEqual(x, 101); XCTAssertEqual(h, 18)
    }

    func testCaretRectToWire_NonFiniteAndOverflowNeverTrap() {
        XCTAssertTrue(CaretCoords.caretRectToWire(CGRect(x: CGFloat.nan, y: 100, width: 10, height: 18), screenHeight: 1000) == (0, 0, 0))
        XCTAssertTrue(CaretCoords.caretRectToWire(CGRect(x: 100, y: CGFloat.infinity, width: 10, height: 18), screenHeight: 1000) == (0, 0, 0))
        XCTAssertTrue(CaretCoords.caretRectToWire(.null, screenHeight: 1000) == (0, 0, 0))
        XCTAssertTrue(CaretCoords.caretRectToWire(CGRect(x: 10, y: 20, width: 2, height: 16), screenHeight: -.infinity) == (0, 0, 0))

        let clampedInf = CaretCoords.caretRectToWire(.infinite, screenHeight: 1000)
        XCTAssertEqual(clampedInf.x, Int32.min + 1)
        XCTAssertEqual(clampedInf.y, Int32.min + 1)
        XCTAssertEqual(clampedInf.height, Int32.max - 1)

        let clampedHuge = CaretCoords.caretRectToWire(CGRect(x: 1e20, y: -1e20, width: 10, height: 1e20), screenHeight: 1000)
        XCTAssertEqual(clampedHuge.x, Int32.max - 1)
        XCTAssertEqual(clampedHuge.height, Int32.max - 1)
    }

    func testEncodeCaretUpdateFrame_12BytePayload() throws {
        let frame = BinaryCodec.encodeCaretUpdateFrame(x: 100, y: 200, height: 18)
        XCTAssertEqual(frame.count, 20)
        let (cmd, length, isAsync) = try BinaryCodec.decodeHeader(frame)
        XCTAssertEqual(cmd, UpstreamCmd.caretUpdate); XCTAssertEqual(length, 12); XCTAssertFalse(isAsync)
        let p = frame.subdata(in: WireProtocol.headerSize..<frame.count)
        XCTAssertEqual(Int32(bitPattern: p.readUInt32LE(at: 0)), 100)
        XCTAssertEqual(Int32(bitPattern: p.readUInt32LE(at: 4)), 200)
        XCTAssertEqual(Int32(bitPattern: p.readUInt32LE(at: 8)), 18)
    }

    func testEncodeCaretUpdateFrame_20ByteWithCompositionStart() throws {
        let frame = BinaryCodec.encodeCaretUpdateFrame(x: 100, y: 200, height: 18, compositionStartX: 50, compositionStartY: 200)
        XCTAssertEqual(frame.count, 28)
        let (cmd, length, _) = try BinaryCodec.decodeHeader(frame)
        XCTAssertEqual(cmd, UpstreamCmd.caretUpdate); XCTAssertEqual(length, 20)
        let p = frame.subdata(in: WireProtocol.headerSize..<frame.count)
        XCTAssertEqual([0, 4, 8, 12, 16].map { Int32(bitPattern: p.readUInt32LE(at: $0)) }, [100, 200, 18, 50, 200])
    }

    func testEncodeCaretUpdateFrame_NegativeCoordinates() {
        let frame = BinaryCodec.encodeCaretUpdateFrame(x: -50, y: -100, height: 18)
        let p = frame.subdata(in: WireProtocol.headerSize..<frame.count)
        XCTAssertEqual(Int32(bitPattern: p.readUInt32LE(at: 0)), -50)
        XCTAssertEqual(Int32(bitPattern: p.readUInt32LE(at: 4)), -100)
    }
}
