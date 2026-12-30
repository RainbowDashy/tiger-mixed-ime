import Darwin
import Foundation

/// Wire protocol constants and payload models synchronized with `wind-ipc/src/protocol.rs`.
public enum WireProtocol {
    public static let version: UInt16 = 0x1001
    public static let asyncFlag: UInt16 = 0x8000
    public static let headerSize = 8
    public static let maxPayloadSize: UInt32 = 1024 * 1024
}

public enum UpstreamCmd {
    public static let keyEvent: UInt16         = 0x0101
    public static let commitRequest: UInt16    = 0x0104
    public static let focusGained: UInt16      = 0x0201
    public static let focusLost: UInt16        = 0x0202
    public static let imeActivated: UInt16     = 0x0203
    public static let imeDeactivated: UInt16   = 0x0204
    public static let modeNotify: UInt16       = 0x0205
    public static let toggleMode: UInt16       = 0x0207
    public static let showContextMenu: UInt16  = 0x020A
    public static let systemModeSwitch: UInt16 = 0x020B
    public static let candidateSelect: UInt16  = 0x020D
    public static let candidateHover: UInt16   = 0x020E
    public static let menuAction: UInt16       = 0x0210
    public static let candidateScroll: UInt16  = 0x0211
    public static let menuPointer: UInt16      = 0x021B
    public static let caretUpdate: UInt16      = 0x0301
    public static let selectionChanged: UInt16 = 0x0302
    public static let caretPending: UInt16     = 0x0303
    public static let ext: UInt16              = 0x0E01
    public static let batchEvents: UInt16      = 0x0F01
}

public enum DownstreamCmd {
    public static let ack: UInt16               = 0x0001
    public static let passThrough: UInt16       = 0x0002
    public static let commitText: UInt16        = 0x0101
    public static let updateComposition: UInt16 = 0x0102
    public static let clearComposition: UInt16  = 0x0103
    public static let statusUpdate: UInt16      = 0x0202
    public static let statePush: UInt16         = 0x0206
    public static let serviceReady: UInt16      = 0x0207
    public static let consumed: UInt16          = 0x0401
    public static let hostRenderFrame: UInt16   = 0x0502
    public static let candidateRects: UInt16    = 0x0503
    public static let modeStatus: UInt16        = 0x0504
    public static let menuShow: UInt16          = 0x0506
    public static let overlayFrame: UInt16      = 0x0513
    public static let ext: UInt16               = 0x0E01
}

public enum ExtKind {
    public static let settingsOpen        = "settings.open"
    public static let menuOpen            = "menu.open"
    public static let menuDismiss         = "menu.dismiss"
    public static let hostSurroundingLeft = "host.surrounding_left"
}

public struct MenuItemData {
    public let id: Int32
    public let label: String
    public let separator: Bool
    public let checked: Bool
    public let disabled: Bool
    public let children: [MenuItemData]

    public init(id: Int32, label: String, separator: Bool, checked: Bool,
                disabled: Bool, children: [MenuItemData]) {
        self.id = id; self.label = label; self.separator = separator
        self.checked = checked; self.disabled = disabled; self.children = children
    }
}

public struct ModeStatusPayload {
    public let chineseMode: Bool
    public let fullWidth: Bool
    public let chinesePunct: Bool
    public let capsLock: Bool
    public let visible: Bool
    public let effectiveMode: UInt32
    public let modeLabel: String

    public init(chineseMode: Bool, fullWidth: Bool, chinesePunct: Bool, capsLock: Bool,
                visible: Bool, effectiveMode: UInt32, modeLabel: String) {
        self.chineseMode = chineseMode; self.fullWidth = fullWidth
        self.chinesePunct = chinesePunct; self.capsLock = capsLock
        self.visible = visible; self.effectiveMode = effectiveMode; self.modeLabel = modeLabel
    }
}

public struct CandidateHitRect: Equatable {
    public let index: Int32
    public let x: Int32
    public let y: Int32
    public let w: Int32
    public let h: Int32

    public init(index: Int32, x: Int32, y: Int32, w: Int32, h: Int32) {
        self.index = index; self.x = x; self.y = y; self.w = w; self.h = h
    }

    public func contains(px: CGFloat, py: CGFloat) -> Bool {
        px >= CGFloat(x) && px < CGFloat(x + w) && py >= CGFloat(y) && py < CGFloat(y + h)
    }
}

public struct HostRenderFramePayload: Equatable {
    public let seq: UInt32
    public let x: Int32
    public let y: Int32
    public let width: UInt32
    public let height: UInt32
    public let flags: UInt32
    public let scale: UInt32
    public let contentX: Int32
    public let contentY: Int32
    public let above: CGPoint?
    public let placeBox: CGRect?

    public init(seq: UInt32, x: Int32, y: Int32, width: UInt32, height: UInt32,
                flags: UInt32, scale: UInt32 = 1, contentX: Int32 = 0, contentY: Int32 = 0,
                above: CGPoint? = nil, placeBox: CGRect? = nil) {
        self.seq = seq; self.x = x; self.y = y; self.width = width; self.height = height
        self.flags = flags; self.scale = max(1, scale)
        self.contentX = contentX; self.contentY = contentY
        self.above = above; self.placeBox = placeBox
    }

    public var isVisible: Bool         { flags & 0x1 != 0 }
    public var hasSoftwareShadow: Bool { flags & 0x4 != 0 }
    public var isAbsolutePos: Bool     { flags & 0x8 != 0 }
}

public enum KeyEventType: UInt8 {
    case down = 0
    case up   = 1
}

public struct KeyEventPayload: Equatable {
    public var keyCode: UInt32
    public var scanCode: UInt32
    public var modifiers: UInt32
    public var eventType: KeyEventType
    public var toggles: UInt8
    public var eventSeq: UInt16
    public var prevChar: UInt16
    public var seqChar: UInt16

    public init(keyCode: UInt32, scanCode: UInt32 = 0, modifiers: UInt32 = 0,
                eventType: KeyEventType = .down, toggles: UInt8 = 0,
                eventSeq: UInt16 = 0, prevChar: UInt16 = 0, seqChar: UInt16 = 0) {
        self.keyCode = keyCode; self.scanCode = scanCode; self.modifiers = modifiers
        self.eventType = eventType; self.toggles = toggles
        self.eventSeq = eventSeq; self.prevChar = prevChar; self.seqChar = seqChar
    }
}

public struct Frame: Equatable {
    public let cmd: UInt16
    public let isAsync: Bool
    public let payload: Data

    public init(cmd: UInt16, isAsync: Bool, payload: Data) {
        self.cmd = cmd; self.isAsync = isAsync; self.payload = payload
    }
}

public enum IPCError: Error, Equatable {
    case eof
    case versionMismatch(UInt16)
    case payloadTooLarge(UInt32)
    case payloadTooShort(expected: Int, got: Int)
    case connectFailed(String)
    case writeFailed(String)
    case readFailed(String)
    case timeout
}

public enum BridgeEndpoints {
    public static let requestIOTimeoutMs = 2000
    public static let requestStallCooldown: TimeInterval = 5

    public static var isDevVariant: Bool {
        if Bundle.main.bundleIdentifier?.hasSuffix("Dev") == true { return true }
        if let raw = ProcessInfo.processInfo.environment["TIGER_WIND_DEV"] {
            switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
            case "1", "true", "dev": return true
            default: break
            }
        }
        return false
    }

    public static var variantSuffix: String { isDevVariant ? "Dev" : "" }
    public static var pipeSuffix: String    { isDevVariant ? "_dev" : "" }

    public static var runtimeDir: String {
        if let env = ProcessInfo.processInfo.environment["TIGER_WIND_RUNTIME_DIR"], !env.isEmpty { return env }
        if let home = ProcessInfo.processInfo.environment["HOME"], !home.isEmpty {
            return "\(home)/Library/Application Support/TigerMixedIME\(variantSuffix)"
        }
        return "/tmp/tiger_wind\(pipeSuffix)-\(getuid())"
    }

    /// UID-scoped POSIX SHM base name (`/TigerIME{variant}.{uid}`), aligned with `endpoint.rs::shm_name`.
    public static var shmName: String       { "/TigerIME\(variantSuffix).\(getuid())" }
    public static var requestSocket: String { "\(runtimeDir)/bridge.sock" }
    public static var pushSocket: String    { "\(runtimeDir)/bridge_push.sock" }
}
