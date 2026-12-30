import XCTest
import Foundation
@testable import WindInputKit
#if canImport(Darwin)
import Darwin
#endif

final class PushClientTests: XCTestCase {

    private final class FakePushServer {
        private(set) var socketPath = ""
        private var listenFd: Int32 = -1
        private var clientFd: Int32 = -1
        private let acceptedSem = DispatchSemaphore(value: 0)

        deinit { stop() }

        func start() {
            (socketPath, listenFd) = UnixTestSocket.makeListener(prefix: "wind_test_push_", backlog: 1)
            DispatchQueue.global().async { [self] in
                var caddr = sockaddr_un()
                var clen = socklen_t(MemoryLayout<sockaddr_un>.size)
                let fd = withUnsafeMutablePointer(to: &caddr) {
                    $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.accept(listenFd, $0, &clen) }
                }
                if fd >= 0 { clientFd = fd }
                acceptedSem.signal()
            }
        }

        func waitAccepted(timeout: TimeInterval = 2) -> Bool {
            acceptedSem.wait(timeout: .now() + timeout) == .success
        }

        func send(_ data: Data) {
            guard clientFd >= 0 else { return }
            data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                var sent = 0
                let base = raw.baseAddress!
                while sent < data.count {
                    let n = Darwin.write(clientFd, base.advanced(by: sent), data.count - sent)
                    if n <= 0 { break }
                    sent += n
                }
            }
        }

        func stop() {
            if clientFd >= 0 { Darwin.close(clientFd); clientFd = -1 }
            if listenFd >= 0 { Darwin.close(listenFd); listenFd = -1 }
            if !socketPath.isEmpty { _ = unlink(socketPath) }
        }
    }

    func testPushClient_ReceivesStatePushFrame() throws {
        let server = FakePushServer(); server.start(); defer { server.stop() }
        let client = PushClient(socketPath: server.socketPath); defer { client.stop() }

        let received = NSMutableArray(); let recvLock = NSLock()
        let frameExp = expectation(description: "got frame")
        client.onFrame = { frame in
            recvLock.lock(); received.add(frame); recvLock.unlock()
            frameExp.fulfill()
        }

        try client.start()
        XCTAssertTrue(server.waitAccepted())

        let label = "英".data(using: .utf8)!
        var frame = BinaryCodec.encodeHeader(cmd: DownstreamCmd.statePush, payloadLen: UInt32(12 + label.count))
        var statusHdr = Data(count: 12); statusHdr.writeUInt32LE(0x0001, at: 0)
        frame.append(statusHdr); frame.append(label)
        server.send(frame)

        wait(for: [frameExp], timeout: 2.0)
        recvLock.lock(); defer { recvLock.unlock() }
        XCTAssertEqual(received.count, 1)
        let f = try XCTUnwrap(received[0] as? Frame)
        XCTAssertEqual(f.cmd, DownstreamCmd.statePush)
        XCTAssertEqual(String(data: f.payload.suffix(label.count), encoding: .utf8), "英")
    }

    func testPushClient_StopIsIdempotent() throws {
        let server = FakePushServer(); server.start(); defer { server.stop() }
        let client = PushClient(socketPath: server.socketPath)
        try client.start()
        XCTAssertTrue(server.waitAccepted())
        XCTAssertTrue(client.isRunning)
        client.stop(); XCTAssertFalse(client.isRunning)
        client.stop(); XCTAssertFalse(client.isRunning)
    }

    func testPushClient_MultipleFrames() throws {
        let server = FakePushServer(); server.start(); defer { server.stop() }
        let client = PushClient(socketPath: server.socketPath); defer { client.stop() }

        let counter = NSCountedSet(); let lock = NSLock()
        let exp = expectation(description: "got 3 frames")
        exp.expectedFulfillmentCount = 3
        client.onFrame = { frame in
            lock.lock(); counter.add(frame.cmd); lock.unlock()
            exp.fulfill()
        }

        try client.start()
        XCTAssertTrue(server.waitAccepted())
        let ready = BinaryCodec.encodeHeader(cmd: DownstreamCmd.serviceReady, payloadLen: 0)
        for _ in 0..<3 { server.send(ready) }

        wait(for: [exp], timeout: 2.0)
        lock.lock(); XCTAssertEqual(counter.count(for: DownstreamCmd.serviceReady), 3); lock.unlock()
    }
}
