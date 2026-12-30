import Darwin
import Foundation
import _Builtin_stdatomic

public struct SharedFrame {
    public let sequence: UInt32
    public let flags: UInt32
    public let screenX: Int32
    public let screenY: Int32
    public let width: Int
    public let height: Int
    public let stride: Int
    public let bgra: Data

    public var isVisible: Bool         { (flags & 0x1) != 0 }
    public var hasContent: Bool        { (flags & 0x2) != 0 }
    public var hasSoftwareShadow: Bool { (flags & 0x4) != 0 }
}

public enum SharedMemoryError: Error {
    case shmOpenFailed(errno: Int32)
    case ownerMismatch(expected: uid_t, got: uid_t)
    case mmapFailed(errno: Int32)
    case magicMismatch(got: UInt32)
    case sizeTooSmall
}

/// POSIX SHM reader with owner-UID verification and lock-free acquire-fenced seqlock snapshots.
public final class SharedMemoryReader {
    public static let expectedMagic: UInt32 = 0x57494E44 // "WIND"
    public static let headerSize = 64

    private let name: String
    private let size: Int
    private var fd: Int32 = -1
    private var ptr: UnsafeMutableRawPointer?
    private var lastSeq: UInt32 = 0
    private let lock = NSLock()

    public init(name: String, size: Int) throws {
        self.name = name
        self.size = size
        // `shm_open` is variadic in C and unavailable in Swift import; resolve via dlsym.
        typealias ShmOpenFn = @convention(c) (UnsafePointer<CChar>, Int32, mode_t) -> Int32
        guard let sym = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "shm_open") else {
            throw SharedMemoryError.shmOpenFailed(errno: ENOSYS)
        }
        let shmOpen = unsafeBitCast(sym, to: ShmOpenFn.self)
        let fd = name.withCString { shmOpen($0, O_RDONLY, 0) }
        if fd < 0 { throw SharedMemoryError.shmOpenFailed(errno: errno) }

        var st = stat()
        if fstat(fd, &st) != 0 {
            let err = errno; Darwin.close(fd)
            throw SharedMemoryError.shmOpenFailed(errno: err)
        }
        let uid = getuid()
        if st.st_uid != uid {
            Darwin.close(fd)
            throw SharedMemoryError.ownerMismatch(expected: uid, got: st.st_uid)
        }
        if size < Self.headerSize || st.st_size < off_t(Self.headerSize) {
            Darwin.close(fd)
            throw SharedMemoryError.sizeTooSmall
        }
        let mapped = mmap(nil, size, PROT_READ, MAP_SHARED, fd, 0)
        if mapped == nil || mapped == MAP_FAILED {
            let err = errno; Darwin.close(fd)
            throw SharedMemoryError.mmapFailed(errno: err)
        }
        self.fd = fd
        self.ptr = mapped
    }

    deinit { closeReader() }

    public func closeReader() {
        lock.lock(); defer { lock.unlock() }
        if let p = ptr { munmap(p, size); ptr = nil }
        if fd >= 0 { Darwin.close(fd); fd = -1 }
    }

    @inline(never)
    private static func loadSequence(_ base: UnsafeRawPointer) -> UInt32 {
        base.load(fromByteOffset: 8, as: UInt32.self).littleEndian
    }

    public func snapshot() -> SharedFrame? {
        lock.lock(); defer { lock.unlock() }
        guard let p = ptr else { return nil }
        let raw = UnsafeRawPointer(p)

        for attempt in 0..<3 {
            if attempt > 0 { Darwin.sched_yield() }
            let seq1 = Self.loadSequence(raw)
            atomic_thread_fence(memory_order_acquire)
            if seq1 == 0 { continue }

            let hdr = UnsafeRawBufferPointer(start: raw, count: Self.headerSize)
            guard hdr.load(fromByteOffset: 0, as: UInt32.self).littleEndian == Self.expectedMagic else { return nil }
            let flags = hdr.load(fromByteOffset: 12, as: UInt32.self).littleEndian
            let x = Int32(bitPattern: hdr.load(fromByteOffset: 16, as: UInt32.self).littleEndian)
            let y = Int32(bitPattern: hdr.load(fromByteOffset: 20, as: UInt32.self).littleEndian)
            let width = hdr.load(fromByteOffset: 24, as: UInt32.self).littleEndian
            let height = hdr.load(fromByteOffset: 28, as: UInt32.self).littleEndian
            let stride = hdr.load(fromByteOffset: 32, as: UInt32.self).littleEndian
            let byteCount = Int(hdr.load(fromByteOffset: 36, as: UInt32.self).littleEndian)

            let pixOffset = Self.headerSize
            let bgra: Data
            if byteCount > 0 {
                if byteCount > size - pixOffset {
                    atomic_thread_fence(memory_order_acquire)
                    if Self.loadSequence(raw) != seq1 { continue }
                    return nil
                }
                bgra = Data(bytes: p.advanced(by: pixOffset), count: byteCount)
            } else {
                bgra = Data()
            }

            atomic_thread_fence(memory_order_acquire)
            if Self.loadSequence(raw) == seq1 {
                return SharedFrame(
                    sequence: seq1, flags: flags, screenX: x, screenY: y,
                    width: byteCount > 0 ? Int(width) : 0,
                    height: byteCount > 0 ? Int(height) : 0,
                    stride: byteCount > 0 ? Int(stride) : 0,
                    bgra: bgra)
            }
        }
        return nil
    }

    public func snapshotIfNew() -> SharedFrame? {
        guard let f = snapshot() else { return nil }
        lock.lock(); defer { lock.unlock() }
        guard f.sequence != lastSeq else { return nil }
        lastSeq = f.sequence
        return f
    }
}
