import XCTest
import AppKit
@testable import WindInputKit

final class PayloadCodecTests: XCTestCase {

    func testDecodeCommitText_PlainAscii() throws {
        var buf = Data(count: 12)
        buf.writeUInt32LE(5, at: 4)
        buf.append(contentsOf: "hello".utf8)
        let p = try BinaryCodec.decodeCommitTextPayload(buf)
        XCTAssertEqual(p.text, "hello"); XCTAssertEqual(p.newComposition, "")
        XCTAssertFalse(p.modeChanged); XCTAssertFalse(p.hasNewComposition); XCTAssertFalse(p.chineseMode)
    }

    func testDecodeCommitText_UTF8WithFlagsAndComposition() throws {
        let text = "你好", comp = "world"
        var buf = Data(count: 12)
        buf.writeUInt32LE(0x0001 | 0x0002 | 0x0004, at: 0)
        buf.writeUInt32LE(UInt32(text.utf8.count), at: 4)
        buf.writeUInt32LE(UInt32(comp.utf8.count), at: 8)
        buf.append(contentsOf: text.utf8); buf.append(contentsOf: comp.utf8)
        let p = try BinaryCodec.decodeCommitTextPayload(buf)
        XCTAssertEqual(p.text, text); XCTAssertEqual(p.newComposition, comp)
        XCTAssertTrue(p.modeChanged); XCTAssertTrue(p.hasNewComposition); XCTAssertTrue(p.chineseMode)
    }

    func testDecodeCommitText_TooShort() {
        XCTAssertThrowsError(try BinaryCodec.decodeCommitTextPayload(Data([0x00, 0x00]))) {
            if case .payloadTooShort = $0 as? IPCError {} else { XCTFail("wrong: \($0)") }
        }
    }

    func testDecodeUpdateComposition_Roundtrip() throws {
        var buf = Data(count: 4)
        buf.writeUInt32LE(3, at: 0)
        buf.append(contentsOf: "ni'hao".utf8)
        let p = try BinaryCodec.decodeUpdateCompositionPayload(buf)
        XCTAssertEqual(p.caretPos, 3); XCTAssertEqual(p.text, "ni'hao")
    }

    func testDecodeUpdateComposition_EmptyText() throws {
        let p = try BinaryCodec.decodeUpdateCompositionPayload(Data(count: 4))
        XCTAssertEqual(p.caretPos, 0); XCTAssertEqual(p.text, "")
    }

    func testDecodeStatePush_AllFlags() throws {
        var buf = Data(count: 12)
        buf.writeUInt32LE(0x0001 | 0x0008 | 0x0020, at: 0)
        buf.append(contentsOf: "中".utf8)
        let p = try BinaryCodec.decodeStatePushPayload(buf)
        XCTAssertEqual(p.iconLabel, "中")
        XCTAssertTrue(p.chineseMode); XCTAssertTrue(p.toolbarVisible); XCTAssertTrue(p.capsLock)
        XCTAssertFalse(p.fullWidth); XCTAssertFalse(p.chinesePunct)
    }

    func testCompositionState_CaretMapping_ASCII() {
        let s = CompositionState(text: "abc", caretUTF16: 2)
        XCTAssertEqual(s.caretInUTF16(), 2); XCTAssertEqual(s.utf16Length, 3)
    }

    func testCompositionState_CaretMapping_CJK() {
        let s = CompositionState(text: "你好", caretUTF16: 1)
        XCTAssertEqual(s.caretInUTF16(), 1); XCTAssertEqual(s.utf16Length, 2)
    }

    func testCompositionState_CaretIsUTF16NotCharacterIndex() {
        let s = CompositionState(text: "𠮷zh", caretUTF16: 2)
        XCTAssertEqual(s.utf16Length, 4)
        XCTAssertEqual(s.caretInUTF16(), 2)
    }

    func testCompositionState_CaretClampsToTailNotZero() {
        XCTAssertEqual(CompositionState(text: "ab", caretUTF16: 99).caretInUTF16(), 2)
        XCTAssertEqual(CompositionState(text: "ab", caretUTF16: -1).caretInUTF16(), 0)
    }

    func testCompositionState_Clear() {
        var s = CompositionState(text: "ni", caretUTF16: 2)
        s.clear()
        XCTAssertTrue(s.isEmpty); XCTAssertEqual(s.caretUTF16, 0)
    }

    func testMarkedTextAttributes_AlwaysDeclaresClauseSegment() {
        XCTAssertTrue(MarkedTextAttributes.declaresClauseSegment(MarkedTextAttributes.ensureClauseSegment()))
        XCTAssertTrue(MarkedTextAttributes.declaresClauseSegment(MarkedTextAttributes.ensureClauseSegment([.underlineStyle: 9])))
    }

    func testMarkedTextAttributes_PreservesBaseValues() {
        let attrs = MarkedTextAttributes.ensureClauseSegment([.markedClauseSegment: 3, .underlineStyle: 9])
        XCTAssertEqual(attrs[.markedClauseSegment] as? Int, 3)
        XCTAssertEqual(attrs[.underlineStyle] as? Int, 9)
    }
}
