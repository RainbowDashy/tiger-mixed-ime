// Modified 2026-12-14 for tiger-mixed-ime: isolate runtimeDir to TigerMixedIME,
// support TIGER_WIND_DEV / TIGER_WIND_RUNTIME_DIR, UID-scoped /tmp fallback,
// and UID-scoped POSIX SHM name (/TigerIME{variant}.{uid}).
import Darwin
import Foundation

// 跨语言协议同步: 与 wind_input/crates/wind-ipc/src/protocol.rs (权威) 及
// wind_tsf/include/BinaryProtocol.h 互为镜像, 改任何 cmd id / 帧布局时三处同步.

public enum WireProtocol {
    public static let version: UInt16 = 0x1001
    public static let asyncFlag: UInt16 = 0x8000
    public static let headerSize = 8
    public static let maxPayloadSize: UInt32 = 1024 * 1024
}

// MARK: - 上行 cmd (客户端 → 服务端)

public enum UpstreamCmd {
    public static let keyEvent: UInt16        = 0x0101
    public static let commitRequest: UInt16   = 0x0104
    public static let focusGained: UInt16     = 0x0201
    public static let focusLost: UInt16       = 0x0202
    public static let imeActivated: UInt16    = 0x0203
    public static let imeDeactivated: UInt16  = 0x0204
    public static let modeNotify: UInt16      = 0x0205
    public static let toggleMode: UInt16      = 0x0207
    public static let showContextMenu: UInt16 = 0x020A
    public static let systemModeSwitch: UInt16 = 0x020B
    public static let candidateSelect: UInt16  = 0x020D   // NSPanel 鼠标点击命中候选 (payload: pageLocalIndex u32)
    public static let candidateHover: UInt16   = 0x020E   // NSPanel 鼠标悬停候选 (payload: pageLocalIndex i32, -1=无)
    /// NSPanel 候选框滚轮 (payload: delta i32, WHEEL_DELTA=120 的倍数, 正=上滚)。
    /// 服务端把它解释成「上下键调整高亮项」(到页边界翻到相邻页)，两平台同一实现。
    public static let candidateScroll: UInt16  = 0x0211
    /// 自绘菜单打开期间的原始指针事件 (payload 16 字节: event u32 + button u32 + x i32 + y i32,
    /// wire 点坐标)。event: 1 移动 / 2 按下；button: 1 左 / 2 中 / 3 右，移动时 0。
    public static let menuPointer: UInt16      = 0x021B
    public static let menuAction: UInt16       = 0x0210   // 统一菜单项被选中 (payload: id i32)
    /// 扩展信封 (上行)。低频消息的统一入口，见 Rust protocol.rs 的 CMD_EXT。
    /// 布局: kindLen u32 + kind(UTF-8) + bodyLen u32 + body(任意字节, 通常 JSON)。
    public static let ext: UInt16              = 0x0E01
    public static let caretUpdate: UInt16     = 0x0301
    public static let selectionChanged: UInt16 = 0x0302
    public static let caretPending: UInt16    = 0x0303
    public static let batchEvents: UInt16     = 0x0F01
}

// MARK: - 下行 cmd (服务端 → 客户端)

public enum DownstreamCmd {
    public static let ack: UInt16              = 0x0001
    public static let passThrough: UInt16      = 0x0002
    public static let commitText: UInt16       = 0x0101
    public static let updateComposition: UInt16 = 0x0102
    public static let clearComposition: UInt16 = 0x0103
    public static let consumed: UInt16         = 0x0401
    public static let statusUpdate: UInt16     = 0x0202
    public static let statePush: UInt16        = 0x0206
    public static let serviceReady: UInt16     = 0x0207
    public static let hostRenderFrame: UInt16  = 0x0502   // SHM 新帧就绪通知 (darwin)
    public static let candidateRects: UInt16   = 0x0503   // 当前帧候选命中矩形 (panel-local)
    /// 光栅浮层帧 (Toast / 自绘菜单)：像素在各层自己的 SHM 段，本帧带落位规则。布局见 `OverlayFrame`。
    public static let overlayFrame: UInt16     = 0x0513
    public static let modeStatus: UInt16       = 0x0504   // 输入模式状态 (中英/全半角/标点/方案), 供菜单栏指示器
    public static let menuShow: UInt16         = 0x0506   // 统一菜单树 (CmdShowContextMenu 请求的响应)
    /// 扩展信封 (下行)。与上行同码位、按方向区分，见 Rust protocol.rs 的 CMD_EXT。
    public static let ext: UInt16              = 0x0E01
}

/// 扩展信封的 kind 常量。须与 Rust `wind_ipc::protocol::ext_kind` 逐字一致,
/// 拼写不一致只会表现为消息静默丢失。
public enum ExtKind {
    /// 下行：请求打开设置/数据目录。body = `{"args":[...]}`。
    public static let settingsOpen = "settings.open"
    /// 上行：请求打开自绘菜单。body = `{"target":<页内下标>|-1 主菜单,"x":..,"y":..,"work":[左,上,右,下]}`，
    /// 坐标为 wire 点。
    public static let menuOpen = "menu.open"
    /// 上行：`.app` 自己把菜单收掉了（空闲超时 / 服务重启 / 断线…），服务端据此复位。
    /// body = `{"reason":"…"}`，只进日志。
    public static let menuDismiss = "menu.dismiss"
    /// 上行：聚焦时上报宿主文本框光标前最多 48 个 UTF-16 单元的左侧上下文 (裸 UTF-8 body)。
    public static let hostSurroundingLeft = "host.surrounding_left"
}

/// 统一菜单项 (CmdMenuShow 0x0506 解码结果, 树形)。供构建原生 NSMenu。
public struct MenuItemData {
    public let id: Int32
    public let label: String
    public let separator: Bool
    public let checked: Bool
    public let disabled: Bool
    public let children: [MenuItemData]

    public init(id: Int32, label: String, separator: Bool, checked: Bool,
                disabled: Bool, children: [MenuItemData]) {
        self.id = id
        self.label = label
        self.separator = separator
        self.checked = checked
        self.disabled = disabled
        self.children = children
    }
}

/// 输入模式状态 (CmdModeStatus 0x0504 解码结果)。供菜单栏指示器显示。
public struct ModeStatusPayload {
    public let chineseMode: Bool
    public let fullWidth: Bool
    public let chinesePunct: Bool
    public let capsLock: Bool
    public let visible: Bool        // false = 隐藏指示器 (IME 失活/失焦)
    public let effectiveMode: UInt32 // 0=中文 1=英文小写 2=英文大写
    public let modeLabel: String    // 方案标签 ("拼"/"五"/"双"/"混")

    public init(chineseMode: Bool, fullWidth: Bool, chinesePunct: Bool, capsLock: Bool,
                visible: Bool, effectiveMode: UInt32, modeLabel: String) {
        self.chineseMode = chineseMode
        self.fullWidth = fullWidth
        self.chinesePunct = chinesePunct
        self.capsLock = capsLock
        self.visible = visible
        self.effectiveMode = effectiveMode
        self.modeLabel = modeLabel
    }
}

// CandidateHitRect — 单个候选在候选框 bitmap 内的命中矩形 (panel-local 像素).
// 与 Rust wind-ipc 的命中矩形布局镜像。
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
        return px >= CGFloat(x) && px < CGFloat(x + w) &&
            py >= CGFloat(y) && py < CGFloat(y + h)
    }
}

// HostRenderFramePayload — CmdHostRenderFrame (0x0502) payload，24 / 28 / 36 / 60 字节逐版追加。
// 布局对照 Rust wind-ipc `encode_host_render_frame`。
public struct HostRenderFramePayload: Equatable {
    public let seq: UInt32
    public let x: Int32           // logical 点 (top-left)
    public let y: Int32
    public let width: UInt32      // device 像素 (= logical × scale)
    public let height: UInt32
    public let flags: UInt32
    public let scale: UInt32      // HiDPI 渲染倍率; logical 尺寸 = 像素/scale (1=非 Retina, 2=Retina)
    /// 窗口左上 → 内容左上的偏移 (logical 点)。36 字节版起有，短帧为 0。
    public let contentX: Int32
    public let contentY: Int32
    /// 跟随光标时翻到光标上方的窗口左上 (wire logical 点)；60 字节版起有，短帧为 nil。
    public let above: CGPoint?
    /// 判翻转与夹边用的框：相对窗口左上的 wire 矩形 (logical 点, y 向下)；60 字节版起有。
    public let placeBox: CGRect?

    public init(seq: UInt32, x: Int32, y: Int32, width: UInt32, height: UInt32,
                flags: UInt32, scale: UInt32 = 1, contentX: Int32 = 0, contentY: Int32 = 0,
                above: CGPoint? = nil, placeBox: CGRect? = nil) {
        self.seq = seq; self.x = x; self.y = y
        self.width = width; self.height = height; self.flags = flags
        self.scale = max(1, scale)
        self.contentX = contentX; self.contentY = contentY
        self.above = above; self.placeBox = placeBox
    }

    /// 帧可见 (SharedRenderHeader::FLAG_VISIBLE)。
    public var isVisible: Bool { flags & 0x1 != 0 }
    /// 位图内已画软件高斯阴影 → 关掉系统窗口阴影, 否则画布边缘出黑边。
    public var hasSoftwareShadow: Bool { flags & 0x4 != 0 }
    /// `(x, y)` 是用户固定位置的绝对屏幕坐标, 不是按光标推算的落点
    /// (SharedRenderHeader::FLAG_ABSOLUTE_POS)。置位时 panel 只做屏幕边界钳制,
    /// 不套用「下方放不下就翻到光标上方」, 否则靠近底边的固定点会被弹到顶上。
    public var isAbsolutePos: Bool { flags & 0x8 != 0 }
}

// MARK: - KeyEvent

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
    public var prevChar: UInt16  // 0 = unavailable
    public var seqChar: UInt16   // 保留以维持 20 字节线格式 (恒 0)

    public init(keyCode: UInt32,
                scanCode: UInt32 = 0,
                modifiers: UInt32 = 0,
                eventType: KeyEventType = .down,
                toggles: UInt8 = 0,
                eventSeq: UInt16 = 0,
                prevChar: UInt16 = 0,
                seqChar: UInt16 = 0) {
        self.keyCode = keyCode
        self.scanCode = scanCode
        self.modifiers = modifiers
        self.eventType = eventType
        self.toggles = toggles
        self.eventSeq = eventSeq
        self.prevChar = prevChar
        self.seqChar = seqChar
    }
}

// MARK: - 解码后的帧

public struct Frame: Equatable {
    public let cmd: UInt16
    public let isAsync: Bool
    public let payload: Data

    public init(cmd: UInt16, isAsync: Bool, payload: Data) {
        self.cmd = cmd
        self.isAsync = isAsync
        self.payload = payload
    }
}

// MARK: - 错误

public enum IPCError: Error, Equatable {
    case eof
    case versionMismatch(UInt16)
    case payloadTooLarge(UInt32)
    case payloadTooShort(expected: Int, got: Int)
    case connectFailed(String)
    case writeFailed(String)
    case readFailed(String)
    /// 收发超时 (服务卡住/不回包; 此时连接已被关闭), 或处于超时后的冷却期。重试无益。
    case timeout
}

// MARK: - 默认运行时路径

public enum BridgeEndpoints {
    /// request 连接 I/O 超时 (毫秒): 服务卡死/与 app 版本不配套时, 主线程上的同步 readFrame
    /// 否则会无限阻塞 → 切到本输入法整机卡死。正常 UDS roundtrip <1ms; 超时后调用方丢弃连接重建。
    /// 凡在主线程做同步 roundtrip 的连接都要带上; push 连接不设 (见 BridgeClient.ioTimeoutMs)。
    public static let requestIOTimeoutMs = 2000
    /// 超时后的冷却期 (秒): 期内带超时的连接直接抛 .timeout, 不再逐个等满超时。
    public static let requestStallCooldown: TimeInterval = 5

    /// 是否为 dev 变体：bundleID 以 "Dev" 结尾，或环境变量 `TIGER_WIND_DEV` 为 1/true/dev。
    public static var isDevVariant: Bool {
        if Bundle.main.bundleIdentifier?.hasSuffix("Dev") == true {
            return true
        }
        if let raw = ProcessInfo.processInfo.environment["TIGER_WIND_DEV"] {
            switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
            case "1", "true", "dev":
                return true
            default:
                break
            }
        }
        return false
    }

    /// 变体后缀: dev 变体用 "Dev", 与 Rust `wind_bridge::endpoint` 对齐, 让 dev/release
    /// 两套 .app + 服务各用独立运行时目录与 SHM 段共存, 可同时注册为两个输入法。
    public static var variantSuffix: String {
        isDevVariant ? "Dev" : ""
    }

    /// 管道风格变体后缀 (`""` / `"_dev"`), 供 `/tmp` 兜底目录与 `endpoint.rs` 对齐。
    public static var pipeSuffix: String {
        isDevVariant ? "_dev" : ""
    }

    public static var runtimeDir: String {
        if let env = ProcessInfo.processInfo.environment["TIGER_WIND_RUNTIME_DIR"], !env.isEmpty {
            return env
        }
        if let home = ProcessInfo.processInfo.environment["HOME"], !home.isEmpty {
            return "\(home)/Library/Application Support/TigerMixedIME\(variantSuffix)"
        }
        return "/tmp/tiger_wind\(pipeSuffix)-\(getuid())"
    }

    /// UID 隔离的 POSIX SHM 基名 (`/TigerIME{variant}.{uid}`), 与 `endpoint.rs::shm_name` 对齐。
    /// 连同浮层后缀 (`_DEC`/`_TIP`/`_MN0`) 长度恒 <= 30 字节 (< macOS PSHMNAMLEN 31)。
    public static var shmName: String {
        "/TigerIME\(variantSuffix).\(getuid())"
    }

    public static var requestSocket: String { "\(runtimeDir)/bridge.sock" }
    public static var pushSocket: String    { "\(runtimeDir)/bridge_push.sock" }
}
