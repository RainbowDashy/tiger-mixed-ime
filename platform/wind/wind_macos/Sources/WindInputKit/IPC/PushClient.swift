import Foundation

/// Background UDS subscriber for `bridge_push.sock` with per-frame autorelease draining.
public final class PushClient {
    public typealias FrameHandler = (Frame) -> Void
    public typealias ErrorHandler = (IPCError) -> Void

    private let socketPath: String
    private let queue: DispatchQueue
    private var client: BridgeClient?
    private let stateLock = NSLock()
    private var _stopRequested = false

    public private(set) var isRunning = false
    public var onFrame: FrameHandler?
    public var onError: ErrorHandler?

    public init(socketPath: String = BridgeEndpoints.pushSocket, queue: DispatchQueue? = nil) {
        self.socketPath = socketPath
        self.queue = queue ?? DispatchQueue(label: "WindInputKit.PushClient", qos: .userInitiated)
    }

    deinit { stop() }

    public func start() throws {
        stateLock.lock()
        defer { stateLock.unlock() }
        guard !isRunning else { return }
        client = try BridgeClient(socketPath: socketPath)
        _stopRequested = false
        isRunning = true
        queue.async { [weak self] in self?.readLoop() }
    }

    public func stop() {
        stateLock.lock()
        let already = !isRunning
        _stopRequested = true
        let c = client
        client = nil
        isRunning = false
        stateLock.unlock()
        if !already { c?.close() }
    }

    private var stopRequested: Bool {
        stateLock.lock(); defer { stateLock.unlock() }
        return _stopRequested
    }

    private func readLoop() {
        while !stopRequested {
            if !autoreleasepool(invoking: { readOnce() }) { return }
        }
    }

    private func readOnce() -> Bool {
        stateLock.lock()
        let c = client
        stateLock.unlock()
        guard let c = c, c.isConnected else { return false }
        do {
            onFrame?(try c.readFrame())
            return true
        } catch let e as IPCError {
            if !stopRequested { onError?(e) }
            return false
        } catch {
            if !stopRequested { onError?(.readFailed(String(describing: error))) }
            return false
        }
    }
}
