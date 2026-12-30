import Cocoa
import os
import WindInputKit

public protocol PushResponder: AnyObject {
    func applyPushResponse(_ frame: Frame)
}

/// Hosts the SHM-backed candidate panel, raster overlays (Toast/menu), and push subscription.
public final class CandidatePanelHost {
    public static let shared = CandidatePanelHost()

    private let panel: CandidatePanel
    private let overlays = OverlayHost()
    private var reader: SharedMemoryReader?
    private var push: PushClient?
    private var sendClient: BridgeClient?
    private var latestRects: [CandidateHitRect] = []
    private var currentScale: CGFloat = 1
    private var reconnecting = false
    private let lock = NSLock()

    private static let renderLog = Logger(subsystem: "dev.tigerime.inputmethod.TigerMixedIME", category: "render")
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
        panel.onScroll = { [weak self] delta in self?.sendFrame(BinaryCodec.encodeCandidateScrollFrame(delta: delta)) }
        overlays.sendExt = { [weak self] kind, obj in
            guard let body = try? JSONSerialization.data(withJSONObject: obj) else { return }
            self?.sendFrame(BinaryCodec.encodeExtFrame(kind: kind, body: body))
        }
        overlays.sendMenuPointer = { [weak self] event, button, x, y in
            self?.sendAsync(BinaryCodec.encodeMenuPointerFrame(event: event, button: button, x: x, y: y))
        }
        ModeStatusController.shared.unifiedMenuProvider = { [weak self] in self?.requestUnifiedMenu() }
        ModeStatusController.shared.onUnifiedAction = { [weak self] id in self?.sendMenuAction(id) }
    }

    public func unifiedMenuItems() -> [MenuItemData]? { requestUnifiedMenu(simplified: true) }

    public func sendMenuAction(_ id: Int) {
        sendFrame(BinaryCodec.encodeMenuActionFrame(id: Int32(id)))
    }

    public func start() { attemptPushConnect() }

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

    private func openMenu(target: Int) {
        let m = NSEvent.mouseLocation
        let wy = WireGeometry.flipY(m.y, screenHeight: PanelGeometry.referenceHeight)
        overlays.requestMenu(target: target, at: (m.x, wy))
    }

    private func acquireSendClient() -> BridgeClient? {
        lock.lock(); defer { lock.unlock() }
        if sendClient == nil {
            sendClient = try? BridgeClient(socketPath: BridgeEndpoints.requestSocket,
                                           ioTimeoutMs: BridgeEndpoints.requestIOTimeoutMs)
        }
        return sendClient
    }

    private func dropSendClient() {
        lock.lock(); sendClient?.close(); sendClient = nil; lock.unlock()
    }

    private func sendAsync(_ frame: Data) {
        guard let c = acquireSendClient() else { return }
        do { try c.send(frame) } catch { dropSendClient() }
    }

    private func sendFrame(_ frame: Data) {
        guard let c = acquireSendClient() else { return }
        do {
            try c.send(frame)
            _ = try c.readFrame()
        } catch {
            NSLog("CandidatePanelHost: sendFrame failed: \(error)")
            dropSendClient()
        }
    }

    private func requestResponseIdempotent(_ frame: Data) -> Frame? {
        for attempt in 0..<2 {
            guard let c = acquireSendClient() else { return nil }
            do {
                try c.send(frame)
                return try c.readFrame()
            } catch {
                NSLog("CandidatePanelHost: requestResponse attempt \(attempt) failed: \(error)")
                dropSendClient()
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
            NSLog("CandidatePanelHost: push error: \(err) — scheduling reconnect")
            DispatchQueue.main.async {
                self.overlays.dismissMenu(reason: "push_disconnected")
                self.overlays.hideAll()
            }
            self.scheduleReconnect()
        }
        var connected = false
        do { try pc.start(); push = pc; connected = true } catch { push = nil }
        lock.unlock()

        if connected {
            NSLog("CandidatePanelHost: push subscribed \(BridgeEndpoints.pushSocket)")
        } else {
            NSLog("CandidatePanelHost: push start failed — scheduling reconnect")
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
            if !alreadyUp { self.attemptPushConnect() }
        }
    }

    private func openSHMIfNeeded() {
        guard reader == nil else { return }
        let shmName = BridgeEndpoints.shmName
        do {
            reader = try SharedMemoryReader(name: shmName, size: 4 * 1024 * 1024)
            NSLog("CandidatePanelHost: SHM opened \(shmName)")
        } catch {
            NSLog("CandidatePanelHost: SHM open deferred (\(error))")
        }
    }

    private func handlePanelClick(_ index: Int) {
        if index >= 0 {
            sendFrame(BinaryCodec.encodeCandidateSelectFrame(index: index))
        } else if index == -1 || index == -2 {
            let vk: UInt32 = (index == -1) ? 0x21 : 0x22 // VK_PRIOR / VK_NEXT
            sendFrame(BinaryCodec.encodeKeyEventFrame(KeyEventPayload(
                keyCode: vk, scanCode: 0, modifiers: 0, eventType: .down, eventSeq: 0, prevChar: 0)))
        }
    }

    private func handlePushFrame(_ frame: Frame) {
        switch frame.cmd {
        case DownstreamCmd.serviceReady:
            lock.lock(); reader?.closeReader(); reader = nil; lock.unlock()
            DispatchQueue.main.async { [weak self] in
                guard let self = self else { return }
                self.dropSendClient()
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
            if kind == ExtKind.settingsOpen {
                let args = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any]
                ModeStatusController.shared.openSettings(arguments: (args?["args"] as? [String]) ?? [])
            } else {
                NSLog("TigerMixedIME[ext] unhandled kind=\(kind)")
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
        Self.renderLog.debug("renderFrame seq=\(p.seq, privacy: .public) vis=\(visible, privacy: .public) \(p.width, privacy: .public)x\(p.height, privacy: .public)")
        if !visible || p.width == 0 || p.height == 0 {
            DispatchQueue.main.async { [weak self] in self?.panel.hidePanel() }
            return
        }
        let scale = max(1, CGFloat(p.scale))
        if reader == nil { lock.lock(); openSHMIfNeeded(); lock.unlock() }
        guard let r = reader, let frame = r.snapshot() else {
            Self.renderLog.error("renderFrame FAIL: SHM reader or snapshot unavailable")
            return
        }
        guard frame.width == Int(p.width), frame.height == Int(p.height) else { return }
        guard let img = Self.makeNSImage(from: frame, scale: scale) else {
            Self.renderLog.error("renderFrame FAIL: makeNSImage returned nil")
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
        guard f.stride >= f.width * 4, f.bgra.count >= f.stride * f.height,
              let provider = CGDataProvider(data: f.bgra as CFData) else { return nil }
        let bitmapInfo: CGBitmapInfo = [
            CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedFirst.rawValue),
            CGBitmapInfo.byteOrder32Little,
        ]
        guard let cg = CGImage(
            width: f.width, height: f.height, bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: f.stride, space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: bitmapInfo,
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
        ) else { return nil }
        let logical = NSSize(width: CGFloat(f.width) / scale, height: CGFloat(f.height) / scale)
        let rep = NSBitmapImageRep(cgImage: cg)
        rep.size = logical
        let img = NSImage(size: logical)
        img.addRepresentation(rep)
        return img
    }
}
