import XCTest
@testable import WindInputKit

final class BridgeResponseRouterTests: XCTestCase {

    final class MockClient: TextInputClient {
        struct InsertCall: Equatable { let text: String; let replacementRange: NSRange }
        struct SetMarkedCall: Equatable { let text: String; let selectionRange: NSRange; let replacementRange: NSRange }
        private(set) var insertCalls: [InsertCall] = []
        private(set) var setMarkedCalls: [SetMarkedCall] = []

        func insertText(_ text: String, replacementRange: NSRange) {
            insertCalls.append(InsertCall(text: text, replacementRange: replacementRange))
        }
        func setMarkedText(_ text: String, selectionRange: NSRange, replacementRange: NSRange) {
            setMarkedCalls.append(SetMarkedCall(text: text, selectionRange: selectionRange, replacementRange: replacementRange))
        }
    }

    private static let notFound = NSRange(location: NSNotFound, length: 0)

    private func updateCompFrame(_ text: String, caret: UInt32? = nil) -> Frame {
        var d = Data(count: 4)
        d.writeUInt32LE(caret ?? UInt32(text.utf16.count), at: 0)
        d.append(contentsOf: text.utf8)
        return Frame(cmd: DownstreamCmd.updateComposition, isAsync: false, payload: d)
    }

    private func commitFrame(_ text: String, newComp: String = "", flags: UInt32 = 0) -> Frame {
        var c = Data(count: 12)
        c.writeUInt32LE(flags, at: 0)
        c.writeUInt32LE(UInt32(text.utf8.count), at: 4)
        c.writeUInt32LE(UInt32(newComp.utf8.count), at: 8)
        c.append(contentsOf: text.utf8)
        c.append(contentsOf: newComp.utf8)
        return Frame(cmd: DownstreamCmd.commitText, isAsync: false, payload: c)
    }

    func testApply_PassThrough_ReturnsFalse() {
        let r = BridgeResponseRouter(); let mock = MockClient()
        XCTAssertFalse(r.apply(Frame(cmd: DownstreamCmd.passThrough, isAsync: false, payload: Data()), to: mock))
        XCTAssertTrue(mock.insertCalls.isEmpty)
        XCTAssertTrue(mock.setMarkedCalls.isEmpty)
    }

    func testApply_Consumed_ReturnsTrue() {
        let r = BridgeResponseRouter(); let mock = MockClient()
        XCTAssertTrue(r.apply(Frame(cmd: DownstreamCmd.consumed, isAsync: false, payload: Data()), to: mock))
        XCTAssertTrue(mock.insertCalls.isEmpty)
    }

    func testApply_Ack_ReturnsTrue() {
        let r = BridgeResponseRouter(); let mock = MockClient()
        XCTAssertTrue(r.apply(Frame(cmd: DownstreamCmd.ack, isAsync: false, payload: Data()), to: mock))
    }

    func testApply_UnknownCmd_DefaultsToConsumed() {
        let r = BridgeResponseRouter(); let mock = MockClient()
        XCTAssertTrue(r.apply(Frame(cmd: 0xABCD, isAsync: false, payload: Data()), to: mock))
        XCTAssertTrue(mock.insertCalls.isEmpty)
    }

    func testApply_CommitText_CallsInsertText() {
        let r = BridgeResponseRouter(); let mock = MockClient()
        XCTAssertTrue(r.apply(commitFrame("你好"), to: mock))
        XCTAssertEqual(mock.insertCalls, [.init(text: "你好", replacementRange: Self.notFound)])
        XCTAssertTrue(r.composition.isEmpty)
    }

    func testApply_CommitText_HostShortcutWithoutNewComp_CommitsAndPassesThrough() {
        let r = BridgeResponseRouter(); let mock = MockClient()
        XCTAssertFalse(r.apply(commitFrame("你好"), to: mock, hostShortcut: true))
        XCTAssertEqual(mock.insertCalls.map { $0.text }, ["你好"])
        XCTAssertTrue(r.composition.isEmpty)
    }

    func testApply_StatusUpdate_ClearsStaleCompositionAndConsumes() {
        let r = BridgeResponseRouter(); let mock = MockClient()
        _ = r.apply(updateCompFrame("ni"), to: mock)
        XCTAssertFalse(r.composition.isEmpty)
        let frame = Frame(cmd: DownstreamCmd.statusUpdate, isAsync: false, payload: Data(count: 12))
        XCTAssertTrue(r.apply(frame, to: mock, hostShortcut: true))
        XCTAssertTrue(r.composition.isEmpty)
        XCTAssertEqual(mock.setMarkedCalls.last?.text, "")
    }

    func testApply_CommitText_WithNewComposition_AlsoSetsMarked() {
        let r = BridgeResponseRouter(); let mock = MockClient()
        XCTAssertTrue(r.apply(commitFrame("你好", newComp: "hao"), to: mock))
        XCTAssertEqual(mock.insertCalls.map { $0.text }, ["你好"])
        XCTAssertEqual(mock.setMarkedCalls.map { $0.text }, ["hao"])
        XCTAssertEqual(r.composition.text, "hao")
    }

    func testApply_UpdateComposition_CallsSetMarkedWithCaret() {
        let r = BridgeResponseRouter(); let mock = MockClient()
        XCTAssertTrue(r.apply(updateCompFrame("ni'hao", caret: 2), to: mock))
        XCTAssertEqual(mock.setMarkedCalls.count, 1)
        XCTAssertEqual(mock.setMarkedCalls[0].text, "ni'hao")
        XCTAssertEqual(mock.setMarkedCalls[0].selectionRange.location, 2)
        XCTAssertEqual(r.composition.text, "ni'hao")
    }

    func testApply_UpdateComposition_CJK_CaretMapping() {
        let r = BridgeResponseRouter(); let mock = MockClient()
        _ = r.apply(updateCompFrame("你好", caret: 1), to: mock)
        XCTAssertEqual(mock.setMarkedCalls[0].selectionRange.location, 1)
    }

    func testApply_UpdateComposition_SelectionLengthIsAlwaysZero() {
        let r = BridgeResponseRouter(); let mock = MockClient()
        for (caret, text) in [(UInt32(0), "s"), (2, "sf"), (3, "sfg"), (2, "你好")] {
            _ = r.apply(updateCompFrame(text, caret: caret), to: mock)
        }
        for call in mock.setMarkedCalls {
            XCTAssertEqual(call.selectionRange.length, 0)
        }
    }

    func testApply_ClearComposition_SetsEmptyAndResetsState() {
        let r = BridgeResponseRouter(); let mock = MockClient()
        r.applyUpdateComposition(.init(caretPos: 0, text: "abc"), client: mock)
        XCTAssertTrue(r.apply(Frame(cmd: DownstreamCmd.clearComposition, isAsync: false, payload: Data()), to: mock))
        XCTAssertTrue(r.composition.isEmpty)
        XCTAssertEqual(mock.setMarkedCalls.last?.text, "")
    }

    func testApply_ClearComposition_HostShortcut_ReturnsFalseButStillClears() {
        let r = BridgeResponseRouter(); let mock = MockClient()
        r.applyUpdateComposition(.init(caretPos: 0, text: "ni"), client: mock)
        let frame = Frame(cmd: DownstreamCmd.clearComposition, isAsync: false, payload: Data())
        XCTAssertFalse(r.apply(frame, to: mock, hostShortcut: true))
        XCTAssertTrue(r.composition.isEmpty)
        XCTAssertEqual(mock.setMarkedCalls.last?.text, "")
    }

    func testApply_ClearComposition_NotShortcut_StillConsumes() {
        let r = BridgeResponseRouter(); let mock = MockClient()
        r.applyUpdateComposition(.init(caretPos: 0, text: "ni"), client: mock)
        XCTAssertTrue(r.apply(Frame(cmd: DownstreamCmd.clearComposition, isAsync: false, payload: Data()), to: mock, hostShortcut: false))
    }

    func testApply_Consumed_HostShortcut_StillConsumes() {
        let r = BridgeResponseRouter(); let mock = MockClient()
        XCTAssertTrue(r.apply(Frame(cmd: DownstreamCmd.consumed, isAsync: false, payload: Data()), to: mock, hostShortcut: true))
    }

    func testApply_FullLifecycle() {
        let r = BridgeResponseRouter(); let mock = MockClient()
        _ = r.apply(updateCompFrame("n"), to: mock)
        _ = r.apply(updateCompFrame("ni"), to: mock)
        _ = r.apply(commitFrame("你"), to: mock)
        XCTAssertEqual(mock.setMarkedCalls.map { $0.text }, ["n", "ni"])
        XCTAssertEqual(mock.insertCalls.map { $0.text }, ["你"])
        XCTAssertTrue(r.composition.isEmpty)
    }
}
