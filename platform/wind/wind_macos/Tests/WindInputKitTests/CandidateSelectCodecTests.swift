import XCTest
@testable import WindInputKit

final class CandidateSelectCodecTests: XCTestCase {

    func testEncodeCandidateSelectFrame() throws {
        let frame = BinaryCodec.encodeCandidateSelectFrame(index: 3)
        XCTAssertEqual(frame.count, 12)
        let (cmd, length, _) = try BinaryCodec.decodeHeader(frame)
        XCTAssertEqual(cmd, UpstreamCmd.candidateSelect)
        XCTAssertEqual(length, 4)
        XCTAssertEqual(frame.subdata(in: WireProtocol.headerSize..<frame.count).readUInt32LE(at: 0), 3)
    }

    func testEncodeCandidateSelectFrame_NegativeClampedToZero() {
        let frame = BinaryCodec.encodeCandidateSelectFrame(index: -5)
        XCTAssertEqual(frame.subdata(in: WireProtocol.headerSize..<frame.count).readUInt32LE(at: 0), 0)
    }

    func testDecodeCandidateRectsPayload() throws {
        let vals: [UInt32] = [2, 0, 10, 20, 30, 40, 1, 50, 20, 30, 40]
        var buf = Data(count: vals.count * 4)
        for (i, v) in vals.enumerated() { buf.writeUInt32LE(v, at: i * 4) }

        let rects = try BinaryCodec.decodeCandidateRectsPayload(buf)
        XCTAssertEqual(rects, [
            CandidateHitRect(index: 0, x: 10, y: 20, w: 30, h: 40),
            CandidateHitRect(index: 1, x: 50, y: 20, w: 30, h: 40),
        ])
        XCTAssertTrue(rects[0].contains(px: 15, py: 25))
        XCTAssertFalse(rects[0].contains(px: 45, py: 25))
        XCTAssertTrue(rects[1].contains(px: 55, py: 25))
    }

    func testDecodeCandidateRectsPayload_Empty() throws {
        XCTAssertEqual(try BinaryCodec.decodeCandidateRectsPayload(Data(count: 4)).count, 0)
    }

    func testHostRenderFrameDecodesTailByLength() throws {
        let vals: [Int32] = [7, -3, 20, 100, 40, 0x3, 2, 12, -5, -3, -70, 12, 6, 76, 30]
        var buf = Data(count: vals.count * 4)
        for (i, v) in vals.enumerated() { buf.writeUInt32LE(UInt32(bitPattern: v), at: i * 4) }
        let full = try BinaryCodec.decodeHostRenderFramePayload(buf)
        XCTAssertEqual(full.scale, 2)
        XCTAssertEqual(full.contentX, 12); XCTAssertEqual(full.contentY, -5)
        XCTAssertEqual(full.above, CGPoint(x: -3, y: -70))
        XCTAssertEqual(full.placeBox, CGRect(x: 12, y: 6, width: 76, height: 30))

        let mid = try BinaryCodec.decodeHostRenderFramePayload(buf.prefix(36))
        XCTAssertEqual(mid.contentY, -5)
        XCTAssertNil(mid.above); XCTAssertNil(mid.placeBox)
        let old = try BinaryCodec.decodeHostRenderFramePayload(buf.prefix(28))
        XCTAssertEqual(old.contentX, 0); XCTAssertNil(old.above)
    }
}
