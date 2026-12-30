import XCTest
@testable import WindInputKit

final class SwitchInGateTests: XCTestCase {
    func testNoSwitchNoActivation() {
        var g = SwitchInGate()
        XCTAssertFalse(g.consume())
    }

    func testSwitchInIsConsumedOnce() {
        var g = SwitchInGate()
        g.selected(isSelf: true)
        XCTAssertTrue(g.consume())
        XCTAssertFalse(g.consume())
    }

    func testSwitchAwayCancelsPending() {
        var g = SwitchInGate()
        g.selected(isSelf: true); g.selected(isSelf: false)
        XCTAssertFalse(g.consume())
    }

    func testSwitchInAgainAfterConsume() {
        var g = SwitchInGate()
        g.selected(isSelf: true); XCTAssertTrue(g.consume())
        g.selected(isSelf: false); g.selected(isSelf: true)
        XCTAssertTrue(g.consume())
    }

    func testRepeatedNotificationForSameSelectionFiresOnce() {
        var g = SwitchInGate()
        g.selected(isSelf: false); g.selected(isSelf: true)
        XCTAssertTrue(g.consume())
        g.selected(isSelf: true)
        XCTAssertFalse(g.consume())
    }
}
