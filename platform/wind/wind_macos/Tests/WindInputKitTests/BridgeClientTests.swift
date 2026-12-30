import XCTest
import Foundation
@testable import WindInputKit
#if canImport(Darwin)
import Darwin
#endif

enum UnixTestSocket {
    static func makeListener(prefix: String, backlog: Int32 = 8) -> (path: String, fd: Int32) {
        let path = "\(NSTemporaryDirectory())\(prefix)\(UUID().uuidString.prefix(8)).sock"
        _ = unlink(path)
        let fd = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        XCTAssertGreaterThanOrEqual(fd, 0)
        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        let pathBytes = path.utf8CString
        withUnsafeMutablePointer(to: &addr.sun_path) { rawPtr in
            rawPtr.withMemoryRebound(to: CChar.self, capacity: pathBytes.count) { dst in
                _ = pathBytes.withUnsafeBufferPointer { src in memcpy(dst, src.baseAddress, src.count) }
            }
        }
        let len = socklen_t(MemoryLayout<sockaddr_un>.size)
        let bound = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.bind(fd, $0, len) }
        }
        XCTAssertEqual(bound, 0, "bind: \(String(cString: strerror(errno)))")
        XCTAssertEqual(Darwin.listen(fd, backlog), 0)
        return (path, fd)
    }
}

final class BridgeClientTests: XCTestCase {
    private var socketPath = ""
    private var listenFd: Int32 = -1

    override func setUpWithError() throws {
        BridgeClient.resetStall()
        (socketPath, listenFd) = UnixTestSocket.makeListener(prefix: "wind_test_bridge_", backlog: 8)
    }

    override func tearDown() {
        BridgeClient.resetStall()
        if listenFd >= 0 { Darwin.close(listenFd) }
        _ = unlink(socketPath)
    }

    private func ping() -> Data { BinaryCodec.encodeEmptyFrame(cmd: UpstreamCmd.focusGained) }

    func testReadTimesOutAndClosesConnection() throws {
        let c = try BridgeClient(socketPath: socketPath, ioTimeoutMs: 200)
        try c.send(ping())
        let start = Date()
        XCTAssertThrowsError(try c.readFrame()) { XCTAssertEqual($0 as? IPCError, .timeout) }
        XCTAssertLessThan(Date().timeIntervalSince(start), 1.5)
        XCTAssertFalse(c.isConnected)
    }

    func testCooldownFailsFastOnOtherConnections() throws {
        let first = try BridgeClient(socketPath: socketPath, ioTimeoutMs: 200)
        try first.send(ping())
        XCTAssertThrowsError(try first.readFrame())

        let second = try BridgeClient(socketPath: socketPath, ioTimeoutMs: 200)
        let start = Date()
        XCTAssertThrowsError(try second.send(ping())) { XCTAssertEqual($0 as? IPCError, .timeout) }
        XCTAssertLessThan(Date().timeIntervalSince(start), 0.1)
        XCTAssertTrue(second.isConnected)
    }

    func testCooldownDoesNotAffectPushConnections() throws {
        let req = try BridgeClient(socketPath: socketPath, ioTimeoutMs: 200)
        try req.send(ping())
        XCTAssertThrowsError(try req.readFrame())

        let push = try BridgeClient(socketPath: socketPath)
        XCTAssertNoThrow(try push.send(ping()))
    }
}
