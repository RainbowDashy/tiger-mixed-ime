import XCTest
@testable import WindInputKit

/// CmdCandidateSelect 编码 + CmdCandidateRects 解码 (M5 鼠标点选协议).
final class CandidateSelectCodecTests: XCTestCase {

    func testEncodeCandidateSelectFrame() {
        let frame = BinaryCodec.encodeCandidateSelectFrame(index: 3)
        XCTAssertEqual(frame.count, 8 + 4)
        let (cmd, length, _) = try! BinaryCodec.decodeHeader(frame)
        XCTAssertEqual(cmd, UpstreamCmd.candidateSelect)
        XCTAssertEqual(length, 4)
        let payload = frame.subdata(in: WireProtocol.headerSize..<frame.count)
        XCTAssertEqual(payload.readUInt32LE(at: 0), 3)
    }

    func testEncodeCandidateSelectFrame_NegativeClampedToZero() {
        let frame = BinaryCodec.encodeCandidateSelectFrame(index: -5)
        let payload = frame.subdata(in: WireProtocol.headerSize..<frame.count)
        XCTAssertEqual(payload.readUInt32LE(at: 0), 0)
    }

    func testDecodeCandidateRectsPayload() throws {
        // count=2 + 2×(index,x,y,w,h)
        var buf = Data(count: 4 + 2 * 20)
        buf.writeUInt32LE(2, at: 0)
        // rect0: index=0, x=10,y=20,w=30,h=40
        buf.writeUInt32LE(0, at: 4)
        buf.writeUInt32LE(10, at: 8)
        buf.writeUInt32LE(20, at: 12)
        buf.writeUInt32LE(30, at: 16)
        buf.writeUInt32LE(40, at: 20)
        // rect1: index=1, x=50,y=20,w=30,h=40
        buf.writeUInt32LE(1, at: 24)
        buf.writeUInt32LE(50, at: 28)
        buf.writeUInt32LE(20, at: 32)
        buf.writeUInt32LE(30, at: 36)
        buf.writeUInt32LE(40, at: 40)

        let rects = try BinaryCodec.decodeCandidateRectsPayload(buf)
        XCTAssertEqual(rects.count, 2)
        XCTAssertEqual(rects[0], CandidateHitRect(index: 0, x: 10, y: 20, w: 30, h: 40))
        XCTAssertEqual(rects[1].x, 50)
        // hit-test
        XCTAssertTrue(rects[0].contains(px: 15, py: 25))
        XCTAssertFalse(rects[0].contains(px: 45, py: 25))
        XCTAssertTrue(rects[1].contains(px: 55, py: 25))
    }

    func testDecodeCandidateRectsPayload_Empty() throws {
        var buf = Data(count: 4)
        buf.writeUInt32LE(0, at: 0)
        let rects = try BinaryCodec.decodeCandidateRectsPayload(buf)
        XCTAssertEqual(rects.count, 0)
    }

    /// 候选帧按长度逐段取：60 字节带内容偏移、上方点与落位框，对照 Rust `encode_host_render_frame` 的布局。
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
