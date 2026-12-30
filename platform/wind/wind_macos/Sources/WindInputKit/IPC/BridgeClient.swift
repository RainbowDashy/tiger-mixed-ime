import Foundation
import Darwin

/// Blocking Unix Domain Socket client for `bridge.sock` (with timeout + stall cooldown) and `bridge_push.sock`.
public final class BridgeClient {

    private var fd: Int32 = -1
    public let socketPath: String
    private let ioTimeoutMs: Int

    private static let stallLock = NSLock()
    private static var stalledUntil = Date.distantPast

    static func resetStall() {
        stallLock.lock(); stalledUntil = .distantPast; stallLock.unlock()
    }

    private static var isStalled: Bool {
        stallLock.lock(); defer { stallLock.unlock() }
        return Date() < stalledUntil
    }

    private func timedOut() -> IPCError {
        Self.stallLock.lock()
        Self.stalledUntil = Date().addingTimeInterval(BridgeEndpoints.requestStallCooldown)
        Self.stallLock.unlock()
        close()
        return .timeout
    }

    public init(socketPath: String, ioTimeoutMs: Int = 0) throws {
        self.socketPath = socketPath
        self.ioTimeoutMs = ioTimeoutMs
        try connect()
    }

    deinit { close() }

    private func connect() throws {
        let s = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        guard s >= 0 else {
            throw IPCError.connectFailed("socket(): \(String(cString: strerror(errno)))")
        }
        // Avoid SIGPIPE killing the IME process when the service restarts.
        var noSigPipe: Int32 = 1
        _ = Darwin.setsockopt(s, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, socklen_t(MemoryLayout<Int32>.size))

        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        let pathBytes = socketPath.utf8CString
        guard pathBytes.count <= MemoryLayout.size(ofValue: addr.sun_path) else {
            Darwin.close(s)
            throw IPCError.connectFailed("socket path too long: \(socketPath)")
        }
        withUnsafeMutablePointer(to: &addr.sun_path) { rawPtr in
            rawPtr.withMemoryRebound(to: CChar.self, capacity: pathBytes.count) { dst in
                _ = pathBytes.withUnsafeBufferPointer { src in memcpy(dst, src.baseAddress, src.count) }
            }
        }

        let len = socklen_t(MemoryLayout<sockaddr_un>.size)
        let rc = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.connect(s, $0, len) }
        }
        guard rc == 0 else {
            let msg = "connect(\(socketPath)): \(String(cString: strerror(errno)))"
            Darwin.close(s)
            throw IPCError.connectFailed(msg)
        }

        if ioTimeoutMs > 0 {
            var tv = timeval(tv_sec: ioTimeoutMs / 1000, tv_usec: Int32((ioTimeoutMs % 1000) * 1000))
            let tvLen = socklen_t(MemoryLayout<timeval>.size)
            _ = Darwin.setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, tvLen)
            _ = Darwin.setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, tvLen)
        }
        self.fd = s
    }

    public func close() {
        if fd >= 0 { Darwin.close(fd); fd = -1 }
    }

    public var isConnected: Bool { fd >= 0 }

    public func send(_ data: Data) throws {
        guard fd >= 0 else { throw IPCError.writeFailed("socket closed") }
        if ioTimeoutMs > 0 && Self.isStalled { throw IPCError.timeout }
        var sent = 0
        let total = data.count
        try data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Void in
            let base = raw.baseAddress!
            while sent < total {
                let n = Darwin.write(fd, base.advanced(by: sent), total - sent)
                if n < 0 {
                    if errno == EINTR { continue }
                    if errno == EAGAIN { throw timedOut() }
                    throw IPCError.writeFailed(String(cString: strerror(errno)))
                }
                if n == 0 { throw IPCError.writeFailed("write returned 0") }
                sent += n
            }
        }
    }

    public func readFrame() throws -> Frame {
        let header = try readExact(WireProtocol.headerSize)
        let (cmd, length, isAsync) = try BinaryCodec.decodeHeader(header)
        let payload = length > 0 ? try readExact(Int(length)) : Data()
        return Frame(cmd: cmd, isAsync: isAsync, payload: payload)
    }

    private func readExact(_ n: Int) throws -> Data {
        guard fd >= 0 else { throw IPCError.readFailed("socket closed") }
        var buf = Data(count: n)
        var got = 0
        try buf.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) -> Void in
            let base = raw.baseAddress!
            while got < n {
                let r = Darwin.read(fd, base.advanced(by: got), n - got)
                if r < 0 {
                    if errno == EINTR { continue }
                    if errno == EAGAIN { throw timedOut() }
                    throw IPCError.readFailed(String(cString: strerror(errno)))
                }
                if r == 0 { throw IPCError.eof }
                got += r
            }
        }
        return buf
    }
}
