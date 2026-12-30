// Modified 2026-12-14 for tiger-mixed-ime: add tests for valid NSRange(NSNotFound, 0),
// hostShortcut commit-#1 pass-through, and statusUpdate handling.
import XCTest
@testable import WindInputKit

/// BridgeResponseRouter 单测: 用 MockClient 实现 TextInputClient 协议,
/// 记录调用历史, 验证 router 对各种 bridge 响应帧的正确路由.
final class BridgeResponseRouterTests: XCTestCase {

    // MARK: - Mock TextInputClient

    final class MockClient: TextInputClient {
        struct InsertCall: Equatable {
            let text: String
            let replacementRange: NSRange
        }
        struct SetMarkedCall: Equatable {
            let text: String
            let selectionRange: NSRange
            let replacementRange: NSRange
        }
        private(set) var insertCalls: [InsertCall] = []
        private(set) var setMarkedCalls: [SetMarkedCall] = []

        func insertText(_ text: String, replacementRange: NSRange) {
            insertCalls.append(InsertCall(text: text, replacementRange: replacementRange))
        }
        func setMarkedText(_ text: String,
                           selectionRange: NSRange,
                           replacementRange: NSRange) {
            setMarkedCalls.append(SetMarkedCall(text: text,
                                                selectionRange: selectionRange,
                                                replacementRange: replacementRange))
        }
    }

    private static let notFound = NSRange(location: NSNotFound, length: 0)

    private func updateCompFrame(_ text: String) -> Frame {
        var d = Data(count: 4)
        d.writeUInt32LE(UInt32(text.utf16.count), at: 0)
        d.append(contentsOf: text.utf8)
        return Frame(cmd: DownstreamCmd.updateComposition, isAsync: false, payload: d)
    }

    private func commitFrame(_ text: String, flags: UInt32 = 0) -> Frame {
        var c = Data(count: 12)
        c.writeUInt32LE(flags, at: 0)
        c.writeUInt32LE(UInt32(text.utf8.count), at: 4)
        c.writeUInt32LE(0, at: 8)
        c.append(contentsOf: text.utf8)
        return Frame(cmd: DownstreamCmd.commitText, isAsync: false, payload: c)
    }

    // MARK: - 控制流

    func testApply_PassThrough_ReturnsFalse() {
        let r = BridgeResponseRouter()
        let mock = MockClient()
        let frame = Frame(cmd: DownstreamCmd.passThrough, isAsync: false, payload: Data())
        XCTAssertFalse(r.apply(frame, to: mock))
        XCTAssertTrue(mock.insertCalls.isEmpty)
        XCTAssertTrue(mock.setMarkedCalls.isEmpty)
    }

    func testApply_Consumed_ReturnsTrue() {
        let r = BridgeResponseRouter()
        let mock = MockClient()
        let frame = Frame(cmd: DownstreamCmd.consumed, isAsync: false, payload: Data())
        XCTAssertTrue(r.apply(frame, to: mock))
        XCTAssertTrue(mock.insertCalls.isEmpty)
    }

    func testApply_Ack_ReturnsTrue() {
        let r = BridgeResponseRouter()
        let mock = MockClient()
        let frame = Frame(cmd: DownstreamCmd.ack, isAsync: false, payload: Data())
        XCTAssertTrue(r.apply(frame, to: mock))
    }

    func testApply_UnknownCmd_DefaultsToConsumed() {
        let r = BridgeResponseRouter()
        let mock = MockClient()
        let frame = Frame(cmd: 0xABCD, isAsync: false, payload: Data())
        XCTAssertTrue(r.apply(frame, to: mock))
        XCTAssertTrue(mock.insertCalls.isEmpty)
    }

    // MARK: - CommitText

    func testApply_CommitText_CallsInsertText() {
        let r = BridgeResponseRouter()
        let mock = MockClient()
        let frame = commitFrame("你好")

        XCTAssertTrue(r.apply(frame, to: mock))
        XCTAssertEqual(mock.insertCalls.count, 1)
        XCTAssertEqual(mock.insertCalls[0].text, "你好")
        XCTAssertEqual(mock.insertCalls[0].replacementRange, Self.notFound)
        XCTAssertTrue(r.composition.isEmpty)
    }

    func testApply_CommitText_HostShortcutWithoutNewComp_CommitsAndPassesThrough() {
        let r = BridgeResponseRouter()
        let mock = MockClient()
        let frame = commitFrame("你好")

        XCTAssertFalse(r.apply(frame, to: mock, hostShortcut: true),
                       "宿主快捷键触发提交 #1 后应返回 false 让宿主继续执行快捷键")
        XCTAssertEqual(mock.insertCalls.map { $0.text }, ["你好"])
        XCTAssertTrue(r.composition.isEmpty)
    }

    func testApply_StatusUpdate_ClearsStaleCompositionAndConsumes() {
        let r = BridgeResponseRouter()
        let mock = MockClient()
        _ = r.apply(updateCompFrame("ni"), to: mock)
        XCTAssertFalse(r.composition.isEmpty)

        var statusPayload = Data(count: 12)
        statusPayload.writeUInt32LE(0, at: 0) // switched to English (!chineseMode)
        let frame = Frame(cmd: DownstreamCmd.statusUpdate, isAsync: false, payload: statusPayload)

        XCTAssertTrue(r.apply(frame, to: mock, hostShortcut: true))
        XCTAssertTrue(r.composition.isEmpty)
        XCTAssertEqual(mock.setMarkedCalls.last?.text, "")
    }

    func testApply_CommitText_WithNewComposition_AlsoSetsMarked() {
        let r = BridgeResponseRouter()
        let mock = MockClient()
        let text = "你好"
        let comp = "hao"
        var payload = Data(count: 12)
        payload.writeUInt32LE(0, at: 0)
        payload.writeUInt32LE(UInt32(text.utf8.count), at: 4)
        payload.writeUInt32LE(UInt32(comp.utf8.count), at: 8)
        payload.append(contentsOf: text.utf8)
        payload.append(contentsOf: comp.utf8)
        let frame = Frame(cmd: DownstreamCmd.commitText, isAsync: false, payload: payload)

        XCTAssertTrue(r.apply(frame, to: mock))
        XCTAssertEqual(mock.insertCalls.count, 1)
        XCTAssertEqual(mock.insertCalls[0].text, "你好")
        XCTAssertEqual(mock.setMarkedCalls.count, 1)
        XCTAssertEqual(mock.setMarkedCalls[0].text, "hao")
        XCTAssertEqual(r.composition.text, "hao")
    }

    // MARK: - UpdateComposition

    func testApply_UpdateComposition_CallsSetMarkedWithCaret() {
        let r = BridgeResponseRouter()
        let mock = MockClient()
        let text = "ni'hao"
        var payload = Data(count: 4)
        payload.writeUInt32LE(2, at: 0)
        payload.append(contentsOf: text.utf8)
        let frame = Frame(cmd: DownstreamCmd.updateComposition, isAsync: false, payload: payload)

        XCTAssertTrue(r.apply(frame, to: mock))
        XCTAssertEqual(mock.setMarkedCalls.count, 1)
        XCTAssertEqual(mock.setMarkedCalls[0].text, text)
        XCTAssertEqual(mock.setMarkedCalls[0].selectionRange.location, 2)
        XCTAssertEqual(r.composition.text, text)
    }

    func testApply_UpdateComposition_CJK_CaretMapping() {
        let r = BridgeResponseRouter()
        let mock = MockClient()
        let text = "你好"
        var payload = Data(count: 4)
        payload.writeUInt32LE(1, at: 0)
        payload.append(contentsOf: text.utf8)
        let frame = Frame(cmd: DownstreamCmd.updateComposition, isAsync: false, payload: payload)

        _ = r.apply(frame, to: mock)
        XCTAssertEqual(mock.setMarkedCalls[0].selectionRange.location, 1)
    }

    func testApply_UpdateComposition_SelectionLengthIsAlwaysZero() {
        let r = BridgeResponseRouter()
        let mock = MockClient()
        for (caret, text) in [(0, "s"), (2, "sf"), (3, "sfg"), (2, "你好")] {
            var payload = Data(count: 4)
            payload.writeUInt32LE(UInt32(caret), at: 0)
            payload.append(contentsOf: text.utf8)
            _ = r.apply(Frame(cmd: DownstreamCmd.updateComposition, isAsync: false,
                              payload: payload), to: mock)
        }
        for call in mock.setMarkedCalls {
            XCTAssertEqual(call.selectionRange.length, 0,
                           "marked=\(call.text): length 非 0 会被宿主当成选中分句")
        }
    }

    // MARK: - ClearComposition

    func testApply_ClearComposition_SetsEmptyAndResetsState() {
        let r = BridgeResponseRouter()
        let mock = MockClient()
        r.applyUpdateComposition(.init(caretPos: 0, text: "abc"), client: mock)
        XCTAssertFalse(r.composition.isEmpty)

        let frame = Frame(cmd: DownstreamCmd.clearComposition, isAsync: false, payload: Data())
        XCTAssertTrue(r.apply(frame, to: mock))
        XCTAssertTrue(r.composition.isEmpty)
        XCTAssertEqual(mock.setMarkedCalls.last?.text, "")
    }

    func testApply_ClearComposition_HostShortcut_ReturnsFalseButStillClears() {
        let r = BridgeResponseRouter()
        let mock = MockClient()
        r.applyUpdateComposition(.init(caretPos: 0, text: "ni"), client: mock)
        XCTAssertFalse(r.composition.isEmpty)

        let frame = Frame(cmd: DownstreamCmd.clearComposition, isAsync: false, payload: Data())
        XCTAssertFalse(r.apply(frame, to: mock, hostShortcut: true), "快捷键组合不得吃键")
        XCTAssertTrue(r.composition.isEmpty, "组合仍须清干净")
        XCTAssertEqual(mock.setMarkedCalls.last?.text, "")
    }

    func testApply_ClearComposition_NotShortcut_StillConsumes() {
        let r = BridgeResponseRouter()
        let mock = MockClient()
        r.applyUpdateComposition(.init(caretPos: 0, text: "ni"), client: mock)
        let frame = Frame(cmd: DownstreamCmd.clearComposition, isAsync: false, payload: Data())
        XCTAssertTrue(r.apply(frame, to: mock, hostShortcut: false))
    }

    func testApply_Consumed_HostShortcut_StillConsumes() {
        let r = BridgeResponseRouter()
        let mock = MockClient()
        let frame = Frame(cmd: DownstreamCmd.consumed, isAsync: false, payload: Data())
        XCTAssertTrue(r.apply(frame, to: mock, hostShortcut: true))
    }

    // MARK: - 状态完整生命周期 (update → update → commit)

    func testApply_FullLifecycle() {
        let r = BridgeResponseRouter()
        let mock = MockClient()

        _ = r.apply(updateCompFrame("n"), to: mock)
        _ = r.apply(updateCompFrame("ni"), to: mock)
        _ = r.apply(commitFrame("你"), to: mock)

        XCTAssertEqual(mock.setMarkedCalls.count, 2)
        XCTAssertEqual(mock.setMarkedCalls.map { $0.text }, ["n", "ni"])
        XCTAssertEqual(mock.insertCalls.count, 1)
        XCTAssertEqual(mock.insertCalls[0].text, "你")
        XCTAssertTrue(r.composition.isEmpty)
    }
}
