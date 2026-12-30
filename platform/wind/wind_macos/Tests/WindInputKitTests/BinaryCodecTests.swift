import XCTest
@testable import WindInputKit

final class BinaryCodecTests: XCTestCase {

    func testHeaderRoundtrip_KeyEvent() throws {
        let h = BinaryCodec.encodeHeader(cmd: UpstreamCmd.keyEvent, payloadLen: 20)
        XCTAssertEqual(h.count, WireProtocol.headerSize)
        let (cmd, len, isAsync) = try BinaryCodec.decodeHeader(h)
        XCTAssertEqual(cmd, UpstreamCmd.keyEvent)
        XCTAssertEqual(len, 20)
        XCTAssertFalse(isAsync)
    }

    func testHeaderAsyncFlag() throws {
        let h = BinaryCodec.encodeHeader(cmd: UpstreamCmd.modeNotify, payloadLen: 0, async: true)
        let (cmd, len, isAsync) = try BinaryCodec.decodeHeader(h)
        XCTAssertEqual(cmd, UpstreamCmd.modeNotify)
        XCTAssertEqual(len, 0)
        XCTAssertTrue(isAsync)
    }

    func testHeaderVersionMismatch() {
        var h = BinaryCodec.encodeHeader(cmd: UpstreamCmd.keyEvent, payloadLen: 0)
        h[0] = 0x01; h[1] = 0x20
        XCTAssertThrowsError(try BinaryCodec.decodeHeader(h)) {
            XCTAssertEqual($0 as? IPCError, .versionMismatch(0x2001))
        }
    }

    func testHeaderPayloadTooLarge() {
        var h = BinaryCodec.encodeHeader(cmd: UpstreamCmd.keyEvent, payloadLen: 0)
        let bad: UInt32 = WireProtocol.maxPayloadSize + 1
        h.writeUInt32LE(bad, at: 4)
        XCTAssertThrowsError(try BinaryCodec.decodeHeader(h)) {
            XCTAssertEqual($0 as? IPCError, .payloadTooLarge(bad))
        }
    }

    func testKeyEventFrameRoundtrip() throws {
        let original = KeyEventPayload(
            keyCode: 0x41, scanCode: 0x1E, modifiers: 0x0001,
            eventType: .down, toggles: 0x01, eventSeq: 42, prevChar: 0x4E2D, seqChar: 0x0061)
        let frame = BinaryCodec.encodeKeyEventFrame(original)
        XCTAssertEqual(frame.count, WireProtocol.headerSize + 20)
        let (cmd, len, _) = try BinaryCodec.decodeHeader(frame.prefix(WireProtocol.headerSize))
        XCTAssertEqual(cmd, UpstreamCmd.keyEvent)
        XCTAssertEqual(len, 20)
        XCTAssertEqual(try BinaryCodec.decodeKeyEventPayload(frame.subdata(in: WireProtocol.headerSize..<frame.count)), original)
    }

    func testEmptyFrame_AckHeader() throws {
        let f = BinaryCodec.encodeEmptyFrame(cmd: DownstreamCmd.ack)
        XCTAssertEqual(f.count, WireProtocol.headerSize)
        let (cmd, len, _) = try BinaryCodec.decodeHeader(f)
        XCTAssertEqual(cmd, DownstreamCmd.ack)
        XCTAssertEqual(len, 0)
    }

    func testTokenFrame_ImeActivated() throws {
        let token: UInt64 = (UInt64(0x1234) << 32) | 7
        let f = BinaryCodec.encodeTokenFrame(cmd: UpstreamCmd.imeActivated, clientToken: token, async: true)
        XCTAssertEqual(f.count, WireProtocol.headerSize + 8)
        let (cmd, len, isAsync) = try BinaryCodec.decodeHeader(f)
        XCTAssertEqual(cmd, UpstreamCmd.imeActivated)
        XCTAssertEqual(len, 8)
        XCTAssertTrue(isAsync)
        XCTAssertEqual(f.subdata(in: WireProtocol.headerSize..<f.count).readUInt64LE(at: 0), token)
    }

    func testFocusGainedFrame_InputScopeMask() throws {
        let mask: UInt64 = UInt64(1) << 31
        let token: UInt64 = (UInt64(4321) << 32) | 7
        let f = BinaryCodec.encodeFocusGainedFrame(
            clientToken: token, inputScopeMask: mask, bundleID: "com.apple.TextEdit")
        let (cmd, len, _) = try BinaryCodec.decodeHeader(f)
        XCTAssertEqual(cmd, UpstreamCmd.focusGained)
        XCTAssertEqual(len, UInt32(43 + "com.apple.TextEdit".utf8.count))
        let payload = f.subdata(in: WireProtocol.headerSize..<f.count)
        for i in 0..<20 { XCTAssertEqual(payload[payload.startIndex + i], 0) }
        XCTAssertEqual(payload.readUInt64LE(at: 20), token)
        XCTAssertEqual(payload.readUInt64LE(at: 28), mask)
        XCTAssertEqual(payload[payload.startIndex + 38], 0)
        let n = Int(payload.readUInt32LE(at: 39))
        XCTAssertEqual(
            String(data: payload.subdata(in: (payload.startIndex + 43)..<(payload.startIndex + 43 + n)), encoding: .utf8),
            "com.apple.TextEdit")
    }

    func testFocusGainedFrame_MeetsRustMinimumLength() throws {
        let f = BinaryCodec.encodeFocusGainedFrame(clientToken: 0, inputScopeMask: 0, bundleID: "")
        let (_, len, _) = try BinaryCodec.decodeHeader(f)
        XCTAssertGreaterThanOrEqual(len, 39)
        XCTAssertEqual(f.subdata(in: WireProtocol.headerSize..<f.count).readUInt32LE(at: 39), 0)
    }

    func testDecodeKeyEventPayloadTooShort() {
        XCTAssertThrowsError(try BinaryCodec.decodeKeyEventPayload(Data(repeating: 0, count: 8))) {
            if case .payloadTooShort = $0 as? IPCError {} else { XCTFail("wrong error: \($0)") }
        }
    }

    func testDecodeKeyEventPayload_16Bytes_NoPrevChar() throws {
        var p = Data(count: 16)
        p.writeUInt32LE(0x41, at: 0); p.writeUInt32LE(0x1E, at: 4); p.writeUInt32LE(0x0001, at: 8)
        p.writeUInt16LE(7, at: 14)
        let decoded = try BinaryCodec.decodeKeyEventPayload(p)
        XCTAssertEqual(decoded.keyCode, 0x41)
        XCTAssertEqual(decoded.eventSeq, 7)
        XCTAssertEqual(decoded.prevChar, 0)
    }

    func testCandidateScrollFrame_NegativeDeltaKeepsSign() throws {
        let f = BinaryCodec.encodeCandidateScrollFrame(delta: -240)
        let (cmd, len, _) = try BinaryCodec.decodeHeader(f)
        XCTAssertEqual(cmd, UpstreamCmd.candidateScroll)
        XCTAssertEqual(len, 4)
        let payload = f.subdata(in: WireProtocol.headerSize..<f.count)
        XCTAssertEqual(Int32(bitPattern: payload.readUInt32LE(at: 0)), -240)
    }

    func testExtEnvelope_Roundtrip() throws {
        let body = Data(#"{"args":["--page=dict","--schema=wubi86"]}"#.utf8)
        let f = BinaryCodec.encodeExtFrame(kind: ExtKind.settingsOpen, body: body)
        let (cmd, _, _) = try BinaryCodec.decodeHeader(f)
        XCTAssertEqual(cmd, UpstreamCmd.ext)
        let got = BinaryCodec.decodeExt(f.subdata(in: WireProtocol.headerSize..<f.count))
        XCTAssertEqual(got?.kind, ExtKind.settingsOpen)
        XCTAssertEqual(got?.body, body)
    }

    func testExtEnvelope_EmptyBody() throws {
        let f = BinaryCodec.encodeExtFrame(kind: "diag.hud", body: Data())
        let got = BinaryCodec.decodeExt(f.subdata(in: WireProtocol.headerSize..<f.count))
        XCTAssertEqual(got?.kind, "diag.hud")
        XCTAssertEqual(got?.body.count, 0)
    }

    func testExtEnvelope_TruncatedReturnsNil() {
        var bad = Data(count: 4)
        bad.writeUInt32LE(99, at: 0)
        bad.append(contentsOf: Array("abc".utf8))
        XCTAssertNil(BinaryCodec.decodeExt(bad))
        XCTAssertNil(BinaryCodec.decodeExt(Data()))
    }

    func testExtEnvelope_SettingsArgsAreStructured() throws {
        let body = Data(#"{"args":["--page=add-word","--text=\u4f60 \u597d"]}"#.utf8)
        let f = BinaryCodec.encodeExtFrame(kind: ExtKind.settingsOpen, body: body)
        let got = try XCTUnwrap(BinaryCodec.decodeExt(f.subdata(in: WireProtocol.headerSize..<f.count)))
        let obj = try JSONSerialization.jsonObject(with: got.body) as? [String: Any]
        let argv = try XCTUnwrap(obj?["args"] as? [String])
        XCTAssertEqual(argv.count, 2)
        XCTAssertEqual(argv[1], "--text=\u{4f60} \u{597d}")
    }
}
