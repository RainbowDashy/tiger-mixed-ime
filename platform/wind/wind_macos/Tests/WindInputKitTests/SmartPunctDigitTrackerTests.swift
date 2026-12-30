import XCTest
@testable import WindInputKit

final class SmartPunctDigitTrackerTests: XCTestCase {

    func testPassthroughMainDigit_Recorded() {
        let t = SmartPunctDigitTracker()
        t.noteKeyPassthrough(vk: 0x33, modifiers: 0)
        XCTAssertEqual(t.prevChar, 0x33)
    }

    func testPassthroughNumpadDigit_Recorded() {
        let t = SmartPunctDigitTracker()
        t.noteKeyPassthrough(vk: 0x63, modifiers: 0)
        XCTAssertEqual(t.prevChar, 0x33)
    }

    func testPassthroughShiftDigit_NotRecorded() {
        let t = SmartPunctDigitTracker()
        t.noteKeyPassthrough(vk: 0x33, modifiers: 0x0001)
        XCTAssertEqual(t.prevChar, 0)
    }

    func testPassthroughNonDigit_Clears() {
        let t = SmartPunctDigitTracker()
        t.noteKeyPassthrough(vk: 0x33, modifiers: 0)
        t.noteKeyPassthrough(vk: 0x41, modifiers: 0)
        XCTAssertEqual(t.prevChar, 0)
    }

    func testPassthroughBackspace_Clears() {
        let t = SmartPunctDigitTracker()
        t.noteKeyPassthrough(vk: 0x33, modifiers: 0)
        t.noteKeyPassthrough(vk: 0x08, modifiers: 0)
        XCTAssertEqual(t.prevChar, 0)
    }

    func testPassthroughCommandDigit_NotRecorded() {
        let t = SmartPunctDigitTracker()
        let cases: [(UInt32, UInt32)] = [(0x32, 0x0008), (0x33, 0x0002), (0x62, 0x0004)]
        for (vk, mod) in cases {
            t.noteKeyPassthrough(vk: vk, modifiers: mod)
            XCTAssertEqual(t.prevChar, 0)
        }
    }

    func testCommittedTextEndingInDigit_Recorded() {
        let t = SmartPunctDigitTracker()
        t.noteCommittedText("2024")
        XCTAssertEqual(t.prevChar, 0x34)
    }

    func testCommittedTextEndingInHan_Clears() {
        let t = SmartPunctDigitTracker()
        t.noteKeyPassthrough(vk: 0x33, modifiers: 0)
        t.noteCommittedText("你好")
        XCTAssertEqual(t.prevChar, 0)
    }

    func testCommittedFullWidthDigit_Clears() {
        let t = SmartPunctDigitTracker()
        t.noteKeyPassthrough(vk: 0x33, modifiers: 0)
        t.noteCommittedText("３")
        XCTAssertEqual(t.prevChar, 0)
    }

    func testCommittedEmptyText_KeepsState() {
        let t = SmartPunctDigitTracker()
        t.noteKeyPassthrough(vk: 0x33, modifiers: 0)
        t.noteCommittedText("")
        XCTAssertEqual(t.prevChar, 0x33)
    }

    func testReset_Clears() {
        let t = SmartPunctDigitTracker()
        t.noteKeyPassthrough(vk: 0x33, modifiers: 0)
        t.reset()
        XCTAssertEqual(t.prevChar, 0)
    }

    func testRouterCommitText_UpdatesTracker() {
        let r = BridgeResponseRouter(); let mock = BridgeResponseRouterTests.MockClient()
        r.digitTracker.noteKeyPassthrough(vk: 0x33, modifiers: 0)
        r.applyCommitText(.init(flags: 0, text: "好", newComposition: ""), client: mock)
        XCTAssertEqual(r.digitTracker.prevChar, 0)
    }

    func testRouterUpdateComposition_ClearsTracker() {
        let r = BridgeResponseRouter(); let mock = BridgeResponseRouterTests.MockClient()
        r.digitTracker.noteKeyPassthrough(vk: 0x33, modifiers: 0)
        r.applyUpdateComposition(.init(caretPos: 2, text: "wo"), client: mock)
        XCTAssertEqual(r.digitTracker.prevChar, 0)
    }

    func testRouterMarkedTextCaretNotAtEnd_ClearsTracker() {
        let r = BridgeResponseRouter(); let mock = BridgeResponseRouterTests.MockClient()
        r.digitTracker.noteKeyPassthrough(vk: 0x33, modifiers: 0)
        r.applyUpdateComposition(.init(caretPos: 1, text: "10"), client: mock)
        XCTAssertEqual(r.digitTracker.prevChar, 0)
    }

    func testRouterCommitText_DigitTail_Recorded() {
        let r = BridgeResponseRouter(); let mock = BridgeResponseRouterTests.MockClient()
        r.applyCommitText(.init(flags: 0, text: "第7", newComposition: ""), client: mock)
        XCTAssertEqual(r.digitTracker.prevChar, 0x37)
    }
}
