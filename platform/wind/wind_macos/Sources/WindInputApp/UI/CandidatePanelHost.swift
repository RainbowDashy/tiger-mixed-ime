// Modified 2026-12-14 for tiger-mixed-ime: use UID-scoped BridgeEndpoints.shmName,
// validate frame dimensions against payload, and rebrand logs to TigerMixedIME.
import Cocoa
import os
import WindInputKit

// CandidatePanelHost — IMKit `.app` 内的候选框承载层 (含鼠标点选).
//
// 职责:
//   1. 启动时 try open SHM, 启 PushClient 订阅 bridge_push.sock
//   2. 收 CmdHostRenderFrame → snapshot SHM → CGImage → 贴 NSPanel
//   3. 收 CmdCandidateRects → 存命中矩形, 喂 panel 供鼠标 hit-test
//   4. NSPanel 鼠标点选 → 发 CmdCandidateSelect 回服务端 (经独立 request 连接)
//   4b. 收 CmdOverlayFrame → 交 OverlayHost (Toast / 自绘菜单, 服务端光栅化后经 SHM 贴图)
//   5. 收 push 通道的 commit/composition (鼠标选词结果走 push) → 路由到当前
//      active InputController, 由其 insertText/setMarkedText 上屏

/// active InputController 实现此协议, 让 panel host 把 push 通道的 commit/composition
/// 应用到当前焦点文本框 (鼠标选词的 commit 不是 KeyEvent 同步响应, 走 push)。
public protocol PushResponder: AnyObject {
    func applyPushResponse(_ frame: Frame)
}

public final class CandidatePanelHost {
    public static let shared = CandidatePanelHost()

    private let panel: CandidatePanel
    /// Toast / 自绘菜单的承载层。仅主线程使用。
    private let overlays = OverlayHost()
    private var reader: SharedMemoryReader?
    private var push: PushClient?
    private var sendClient: BridgeClient?       // 发 CmdCandidateSelect 用 (request 连接)
    private var latestRects: [CandidateHitRect] = []
    private var currentScale: CGFloat = 1
    private var reconnecting = false            // push 重连排程中, 防重复
    private let lock = NSLock()

    private static let renderLog = Logger(subsystem: "dev.tigerime.inputmethod.TigerMixedIME", category: "render")

    /// 当前焦点 InputController, push 通道 commit 路由目标。weak 避免保活已销毁的 controller。
    public weak var activeResponder: PushResponder?

    private init() {
        if Thread.isMainThread {
            panel = CandidatePanel()
        } else {
            var p: CandidatePanel?
            DispatchQueue.main.sync { p = CandidatePanel() }
            panel = p!
        }
        panel.onSelect = { [weak self] index in self?.handlePanelClick(index) }
        panel.onHover = { [weak self] index in
            guard let self = self, !self.overlays.isMenuOpen else { return }
            self.sendFrame(BinaryCodec.encodeCandidateHoverFrame(index: index))
        }
        panel.onContextMenu = { [weak self] target in self?.openMenu(target: target) }
        wireOverlays()
        panel.onScroll = { [weak self] delta in
            self?.sendFrame(BinaryCodec.encodeCandidateScrollFrame(delta: delta))
        }
        // 菜单栏状态菜单复用候选框空白处右键的同一统一菜单树与回发路径, 保证两处一致。
        ModeStatusController.shared.unifiedMenuProvider = { [weak self] in self?.requestUnifiedMenu() }
        ModeStatusController.shared.onUnifiedAction = { [weak self] id in self?.sendMenuAction(id) }
    }

    // MARK: - 统一菜单复用接口 (供系统输入菜单 InputController.menu 调用)

    public func unifiedMenuItems() -> [MenuItemData]? {
        return requestUnifiedMenu(simplified: true)
    }

    // MARK: - 浮层 (Toast / 自绘菜单)

    private func wireOverlays() {
        overlays.sendExt = { [weak self] kind, obj in
            guard let body = try? JSONSerialization.data(withJSONObject: obj) else { return }
            self?.sendFrame(BinaryCodec.encodeExtFrame(kind: kind, body: body))
        }
        overlays.sendMenuPointer = { [weak self] event, button, x, y in
            self?.sendAsync(BinaryCodec.encodeMenuPointerFrame(event: event, button: button, x: x, y: y))
        }
    }

    /// 候选窗右键: 请求服务端在鼠标处打开自绘菜单 (候选下标 ≥ 0 → 候选菜单, -1 → 主菜单)。
    private func openMenu(target: Int) {
        let m = NSEvent.mouseLocation
        let wy = WireGeometry.flipY(m.y, screenHeight: PanelGeometry.referenceHeight)
        overlays.requestMenu(target: target, at: (m.x, wy))
    }

    /// 发一帧、不等 ack (带异步标志)。菜单指针移动每秒上百次, 同步往返会拖慢主线程。
    private func sendAsync(_ frame: Data) {
        lock.lock()
        if sendClient == nil {
            sendClient = try? BridgeClient(socketPath: BridgeEndpoints.requestSocket,
                                            ioTimeoutMs: BridgeEndpoints.requestIOTimeoutMs)
        }
        let c = sendClient
        lock.unlock()
        guard let c = c else { return }
        do {
            try c.send(frame)
        } catch {
            lock.lock(); sendClient?.close(); sendClient = nil; lock.unlock()
        }
    }

    /// 回发统一菜单项点击 (CmdMenuAction)。三处菜单共用同一发送路径。
    public func sendMenuAction(_ id: Int) {
        sendFrame(BinaryCodec.encodeMenuActionFrame(id: Int32(id)))
    }

    public func start() {
        attemptPushConnect()
    }

    private func attemptPushConnect() {
        lock.lock()
        if push != nil { lock.unlock(); return }
        openSHMIfNeeded()
        let pc = PushClient(socketPath: BridgeEndpoints.pushSocket)
        pc.onFrame = { [weak self] frame in self?.handlePushFrame(frame) }
        pc.onError = { [weak self] err in
            guard let self = self else { return }
            self.lock.lock()
            if self.push === pc { self.push = nil }
            self.lock.unlock()
            NSLog("CandidatePanelHost: push error: \(err) — 安排重连")
            DispatchQueue.main.async {
                self.overlays.dismissMenu(reason: "push_disconnected")
                self.overlays.hideAll()
            }
            self.scheduleReconnect()
        }
        var connected = false
        do {
            try pc.start()
            push = pc
            connected = true
        } catch {
            push = nil
        }
        lock.unlock()

        if connected {
            NSLog("CandidatePanelHost: push subscribed \(BridgeEndpoints.pushSocket)")
        } else {
            NSLog("CandidatePanelHost: push start failed (服务未就绪?) — 安排重连")
            scheduleReconnect()
        }
    }

    private func scheduleReconnect() {
        lock.lock()
        if reconnecting || push != nil { lock.unlock(); return }
        reconnecting = true
        reader?.closeReader(); reader = nil
        lock.unlock()

        DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + 1.0) { [weak self] in
            guard let self = self else { return }
            self.lock.lock()
            self.reconnecting = false
            let alreadyUp = self.push != nil
            self.lock.unlock()
            if alreadyUp { return }
            self.attemptPushConnect()
        }
    }

    public func stop() {
        lock.lock(); defer { lock.unlock() }
        push?.stop(); push = nil
        sendClient?.close(); sendClient = nil
        reader?.closeReader(); reader = nil
        DispatchQueue.main.async { [weak self] in
            self?.panel.hidePanel()
            self?.overlays.dismissMenu(reason: "stop")
            self?.overlays.hideAll()
        }
    }

    private func openSHMIfNeeded() {
        if reader != nil { return }
        let shmName = BridgeEndpoints.shmName
        do {
            reader = try SharedMemoryReader(name: shmName, size: 4 * 1024 * 1024)
            NSLog("CandidatePanelHost: SHM opened \(shmName)")
        } catch {
            NSLog("CandidatePanelHost: SHM open deferred (\(error))")
        }
    }

    // MARK: - 鼠标点选 → 发 CmdCandidateSelect

    /// 面板点击: index>=0 选词; index==-1 翻上页; index==-2 翻下页 (合成 pgup/pgdn 键)。
    private func handlePanelClick(_ index: Int) {
        if index >= 0 {
            sendFrame(BinaryCodec.encodeCandidateSelectFrame(index: index))
        } else if index == -1 {
            sendFrame(pagerKeyFrame(vk: 0x21)) // VK_PRIOR (Page Up)
        } else if index == -2 {
            sendFrame(pagerKeyFrame(vk: 0x22)) // VK_NEXT (Page Down)
        }
    }

    private func requestResponseIdempotent(_ frame: Data) -> Frame? {
        for attempt in 0..<2 {
            lock.lock()
            if sendClient == nil {
                sendClient = try? BridgeClient(socketPath: BridgeEndpoints.requestSocket,
                                                ioTimeoutMs: BridgeEndpoints.requestIOTimeoutMs)
            }
            let c = sendClient
            lock.unlock()
            guard let c = c else { return nil }
            do {
                try c.send(frame)
                return try c.readFrame()
            } catch {
                NSLog("CandidatePanelHost: requestResponse attempt \(attempt) failed: \(error)")
                lock.lock(); sendClient?.close(); sendClient = nil; lock.unlock()
                if error as? IPCError == .timeout { return nil }
            }
        }
        return nil
    }

    private func requestUnifiedMenu(simplified: Bool = false) -> [MenuItemData]? {
        guard let resp = requestResponseIdempotent(BinaryCodec.encodeShowContextMenuFrame(simplified: simplified)),
              resp.cmd == DownstreamCmd.menuShow else { return nil }
        return try? BinaryCodec.decodeUnifiedMenuPayload(resp.payload)
    }

    private func pagerKeyFrame(vk: UInt32) -> Data {
        BinaryCodec.encodeKeyEventFrame(KeyEventPayload(
            keyCode: vk, scanCode: 0, modifiers: 0, eventType: .down, eventSeq: 0, prevChar: 0))
    }

    private func sendFrame(_ frame: Data) {
        lock.lock()
        if sendClient == nil {
            sendClient = try? BridgeClient(socketPath: BridgeEndpoints.requestSocket,
                                            ioTimeoutMs: BridgeEndpoints.requestIOTimeoutMs)
        }
        let c = sendClient
        lock.unlock()
        guard let c = c else { return }
        do {
            try c.send(frame)
            _ = try c.readFrame()
        } catch {
            NSLog("CandidatePanelHost: sendFrame failed: \(error)")
            lock.lock(); sendClient?.close(); sendClient = nil; lock.unlock()
        }
    }

    // MARK: - Push 路由

    private func handlePushFrame(_ frame: Frame) {
        switch frame.cmd {
        case DownstreamCmd.serviceReady:
            lock.lock(); reader?.closeReader(); reader = nil; lock.unlock()
            DispatchQueue.main.async { [weak self] in
                guard let self = self else { return }
                self.lock.lock(); self.sendClient?.close(); self.sendClient = nil; self.lock.unlock()
                self.overlays.serviceRestarted()
            }
        case DownstreamCmd.overlayFrame:
            if let f = OverlayFrame.decode(frame.payload) {
                DispatchQueue.main.async { [weak self] in self?.overlays.apply(f) }
            }
        case DownstreamCmd.hostRenderFrame:
            guard let p = try? BinaryCodec.decodeHostRenderFramePayload(frame.payload) else { return }
            applyHostRenderFrame(p)
        case DownstreamCmd.candidateRects:
            if let rects = try? BinaryCodec.decodeCandidateRectsPayload(frame.payload) {
                lock.lock(); latestRects = rects; let s = currentScale; lock.unlock()
                let logical = Self.scaleRects(rects, by: s)
                DispatchQueue.main.async { [weak self] in self?.panel.updateRects(logical) }
            }
        case DownstreamCmd.modeStatus:
            if let st = try? BinaryCodec.decodeModeStatusPayload(frame.payload) {
                ModeStatusController.shared.apply(st)
            }
        case DownstreamCmd.ext:
            guard let (kind, body) = BinaryCodec.decodeExt(frame.payload) else { break }
            switch kind {
            case ExtKind.settingsOpen:
                let args = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any]
                let argv = (args?["args"] as? [String]) ?? []
                ModeStatusController.shared.openSettings(arguments: argv)
            default:
                NSLog("TigerMixedIME[ext] 未处理的 kind=\(kind)")
            }
        case DownstreamCmd.commitText, DownstreamCmd.updateComposition, DownstreamCmd.clearComposition:
            let responder = activeResponder
            DispatchQueue.main.async { responder?.applyPushResponse(frame) }
        default:
            break
        }
    }

    private func applyHostRenderFrame(_ p: HostRenderFramePayload) {
        let visible = (p.flags & 0x1) != 0
        Self.renderLog.debug("renderFrame seq=\(p.seq, privacy: .public) vis=\(visible, privacy: .public) \(p.width, privacy: .public)x\(p.height, privacy: .public) x=\(p.x, privacy: .public) y=\(p.y, privacy: .public) scale=\(p.scale, privacy: .public) flags=0x\(String(p.flags, radix: 16), privacy: .public)")
        if !visible || p.width == 0 || p.height == 0 {
            Self.renderLog.debug("renderFrame hiding (invisible or zero-size)")
            DispatchQueue.main.async { [weak self] in
                self?.panel.hidePanel()
            }
            return
        }
        let scale = max(1, CGFloat(p.scale))
        if reader == nil { lock.lock(); openSHMIfNeeded(); lock.unlock() }
        guard let r = reader else {
            Self.renderLog.error("renderFrame FAIL: reader is nil after openSHMIfNeeded")
            return
        }
        guard let frame = r.snapshot() else {
            Self.renderLog.error("renderFrame FAIL: snapshot() returned nil")
            return
        }
        Self.renderLog.debug("renderFrame SHM frame \(frame.width, privacy: .public)x\(frame.height, privacy: .public) flags=0x\(String(frame.flags, radix: 16), privacy: .public) seq=\(frame.sequence, privacy: .public) dataSize=\(frame.bgra.count, privacy: .public)")
        guard frame.width == Int(p.width), frame.height == Int(p.height) else {
            Self.renderLog.debug("renderFrame skip dimension mismatch: shm=\(frame.width, privacy: .public)x\(frame.height, privacy: .public) payload=\(p.width, privacy: .public)x\(p.height, privacy: .public)")
            return
        }
        guard let img = Self.makeNSImage(from: frame, scale: scale) else {
            Self.renderLog.error("renderFrame FAIL: makeNSImage returned nil (frame \(frame.width, privacy: .public)x\(frame.height, privacy: .public) bgra=\(frame.bgra.count, privacy: .public))")
            return
        }
        let pt = NSPoint(x: CGFloat(p.x), y: CGFloat(p.y))
        let useSoftwareShadow = frame.hasSoftwareShadow
        let absolute = p.isAbsolutePos
        lock.lock()
        currentScale = scale
        let rects = Self.scaleRects(latestRects, by: scale)
        lock.unlock()
        DispatchQueue.main.async { [weak self] in
            self?.panel.hasShadow = !useSoftwareShadow
            self?.panel.show(image: img, atScreenPoint: pt, rects: rects,
                             absolute: absolute, above: p.above, placeBox: p.placeBox)
        }
    }

    static func scaleRects(_ rects: [CandidateHitRect], by scale: CGFloat) -> [CandidateHitRect] {
        if scale == 1 { return rects }
        let s = Int32(scale)
        return rects.map { CandidateHitRect(index: $0.index, x: $0.x / s, y: $0.y / s, w: $0.w / s, h: $0.h / s) }
    }

    static func makeNSImage(from f: SharedFrame, scale: CGFloat) -> NSImage? {
        guard f.stride >= f.width * 4, f.bgra.count >= f.stride * f.height else { return nil }
        guard let provider = CGDataProvider(data: f.bgra as CFData) else { return nil }
        let bitmapInfo: CGBitmapInfo = [
            CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedFirst.rawValue),
            CGBitmapInfo.byteOrder32Little,
        ]
        let cs = CGColorSpaceCreateDeviceRGB()
        guard let cg = CGImage(
            width: f.width, height: f.height,
            bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: f.stride,
            space: cs, bitmapInfo: bitmapInfo,
            provider: provider, decode: nil,
            shouldInterpolate: false, intent: .defaultIntent
        ) else { return nil }
        let logical = NSSize(width: CGFloat(f.width) / scale, height: CGFloat(f.height) / scale)
        let rep = NSBitmapImageRep(cgImage: cg)
        rep.size = logical
        let img = NSImage(size: logical)
        img.addRepresentation(rep)
        return img
    }
}
