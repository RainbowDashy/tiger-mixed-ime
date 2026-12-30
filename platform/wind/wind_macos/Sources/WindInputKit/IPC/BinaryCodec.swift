import Foundation

/// Little-endian wire codec mirroring `wind-ipc/src/codec.rs`.
public enum BinaryCodec {

    // MARK: - Header & framing helpers

    public static func encodeHeader(cmd: UInt16, payloadLen: UInt32, async: Bool = false) -> Data {
        var buf = Data(count: WireProtocol.headerSize)
        var ver = WireProtocol.version
        if async { ver |= WireProtocol.asyncFlag }
        buf.writeUInt16LE(ver, at: 0)
        buf.writeUInt16LE(cmd, at: 2)
        buf.writeUInt32LE(payloadLen, at: 4)
        return buf
    }

    public static func decodeHeader(_ buf: Data) throws -> (cmd: UInt16, length: UInt32, isAsync: Bool) {
        guard buf.count >= WireProtocol.headerSize else {
            throw IPCError.payloadTooShort(expected: WireProtocol.headerSize, got: buf.count)
        }
        let ver = buf.readUInt16LE(at: 0)
        let cmd = buf.readUInt16LE(at: 2)
        let length = buf.readUInt32LE(at: 4)
        let isAsync = (ver & WireProtocol.asyncFlag) != 0
        guard ((ver & ~WireProtocol.asyncFlag) >> 12) == (WireProtocol.version >> 12) else {
            throw IPCError.versionMismatch(ver)
        }
        guard length <= WireProtocol.maxPayloadSize else {
            throw IPCError.payloadTooLarge(length)
        }
        return (cmd, length, isAsync)
    }

    private static func makeFrame(cmd: UInt16, payload: Data, async: Bool = false) -> Data {
        var out = encodeHeader(cmd: cmd, payloadLen: UInt32(payload.count), async: async)
        out.append(payload)
        return out
    }

    private static func encodeU32Frame(cmd: UInt16, value: UInt32) -> Data {
        var payload = Data(count: 4)
        payload.writeUInt32LE(value, at: 0)
        return makeFrame(cmd: cmd, payload: payload)
    }

    // MARK: - Upstream encoders

    public static func encodeCaretUpdateFrame(x: Int32, y: Int32, height: Int32,
                                              compositionStartX: Int32? = nil,
                                              compositionStartY: Int32? = nil) -> Data {
        let withExt = (compositionStartX != nil && compositionStartY != nil)
        var payload = Data(count: withExt ? 20 : 12)
        payload.writeUInt32LE(UInt32(bitPattern: x), at: 0)
        payload.writeUInt32LE(UInt32(bitPattern: y), at: 4)
        payload.writeUInt32LE(UInt32(bitPattern: height), at: 8)
        if let sx = compositionStartX, let sy = compositionStartY {
            payload.writeUInt32LE(UInt32(bitPattern: sx), at: 12)
            payload.writeUInt32LE(UInt32(bitPattern: sy), at: 16)
        }
        return makeFrame(cmd: UpstreamCmd.caretUpdate, payload: payload)
    }

    public static func encodeKeyEventFrame(_ p: KeyEventPayload) -> Data {
        var payload = Data(count: 20)
        payload.writeUInt32LE(p.keyCode, at: 0)
        payload.writeUInt32LE(p.scanCode, at: 4)
        payload.writeUInt32LE(p.modifiers, at: 8)
        payload[12] = p.eventType.rawValue
        payload[13] = p.toggles
        payload.writeUInt16LE(p.eventSeq, at: 14)
        payload.writeUInt16LE(p.prevChar, at: 16)
        payload.writeUInt16LE(p.seqChar, at: 18)
        return makeFrame(cmd: UpstreamCmd.keyEvent, payload: payload)
    }

    public static func decodeKeyEventPayload(_ buf: Data) throws -> KeyEventPayload {
        guard buf.count >= 16 else {
            throw IPCError.payloadTooShort(expected: 16, got: buf.count)
        }
        return KeyEventPayload(
            keyCode: buf.readUInt32LE(at: 0),
            scanCode: buf.readUInt32LE(at: 4),
            modifiers: buf.readUInt32LE(at: 8),
            eventType: KeyEventType(rawValue: buf[buf.startIndex + 12]) ?? .down,
            toggles: buf[buf.startIndex + 13],
            eventSeq: buf.readUInt16LE(at: 14),
            prevChar: buf.count >= 18 ? buf.readUInt16LE(at: 16) : 0,
            seqChar: buf.count >= 20 ? buf.readUInt16LE(at: 18) : 0
        )
    }

    public static func encodeEmptyFrame(cmd: UInt16, async: Bool = false) -> Data {
        encodeHeader(cmd: cmd, payloadLen: 0, async: async)
    }

    public static func encodeTokenFrame(cmd: UInt16, clientToken: UInt64, async: Bool = false) -> Data {
        var payload = Data(count: 8)
        payload.writeUInt64LE(clientToken, at: 0)
        return makeFrame(cmd: cmd, payload: payload, async: async)
    }

    public static func encodeShowContextMenuFrame(simplified: Bool) -> Data {
        guard simplified else { return encodeEmptyFrame(cmd: UpstreamCmd.showContextMenu) }
        return makeFrame(cmd: UpstreamCmd.showContextMenu, payload: Data([1]))
    }

    /// 39B fixed FocusGained header (matching Rust minimum length) + darwin `bundleID` length-prefixed suffix.
    public static func encodeFocusGainedFrame(
        clientToken: UInt64, inputScopeMask: UInt64, bundleID: String
    ) -> Data {
        let bundleBytes = Array(bundleID.utf8)
        var payload = Data(count: 43)
        payload.writeUInt64LE(clientToken, at: 20)
        payload.writeUInt64LE(inputScopeMask, at: 28)
        payload.writeUInt32LE(UInt32(bundleBytes.count), at: 39)
        payload.append(contentsOf: bundleBytes)
        return makeFrame(cmd: UpstreamCmd.focusGained, payload: payload)
    }

    public static func encodeCandidateSelectFrame(index: Int) -> Data {
        encodeU32Frame(cmd: UpstreamCmd.candidateSelect, value: UInt32(max(0, index)))
    }

    public static func encodeCandidateScrollFrame(delta: Int32) -> Data {
        encodeU32Frame(cmd: UpstreamCmd.candidateScroll, value: UInt32(bitPattern: delta))
    }

    public static func encodeCandidateHoverFrame(index: Int) -> Data {
        encodeU32Frame(cmd: UpstreamCmd.candidateHover, value: UInt32(bitPattern: Int32(index)))
    }

    public static func encodeMenuActionFrame(id: Int32) -> Data {
        encodeU32Frame(cmd: UpstreamCmd.menuAction, value: UInt32(bitPattern: id))
    }

    public static func encodeMenuPointerFrame(event: UInt32, button: UInt32, x: Int32, y: Int32) -> Data {
        var payload = Data(count: 16)
        payload.writeUInt32LE(event, at: 0)
        payload.writeUInt32LE(button, at: 4)
        payload.writeUInt32LE(UInt32(bitPattern: x), at: 8)
        payload.writeUInt32LE(UInt32(bitPattern: y), at: 12)
        return makeFrame(cmd: UpstreamCmd.menuPointer, payload: payload, async: true)
    }

    public static func encodeExtFrame(kind: String, body: Data) -> Data {
        let kindBytes = Array(kind.utf8)
        var payload = Data(count: 4)
        payload.writeUInt32LE(UInt32(kindBytes.count), at: 0)
        payload.append(contentsOf: kindBytes)
        var lenField = Data(count: 4)
        lenField.writeUInt32LE(UInt32(body.count), at: 0)
        payload.append(lenField)
        payload.append(body)
        return makeFrame(cmd: UpstreamCmd.ext, payload: payload)
    }

    // MARK: - Downstream decoders

    public static let commitFlagModeChanged: UInt32       = 0x0001
    public static let commitFlagHasNewComposition: UInt32 = 0x0002
    public static let commitFlagChineseMode: UInt32       = 0x0004

    public struct CommitTextPayload: Equatable {
        public let flags: UInt32
        public let text: String
        public let newComposition: String
        public var modeChanged: Bool       { (flags & BinaryCodec.commitFlagModeChanged) != 0 }
        public var hasNewComposition: Bool { (flags & BinaryCodec.commitFlagHasNewComposition) != 0 }
        public var chineseMode: Bool       { (flags & BinaryCodec.commitFlagChineseMode) != 0 }
    }

    public static func decodeCommitTextPayload(_ buf: Data) throws -> CommitTextPayload {
        guard buf.count >= 12 else {
            throw IPCError.payloadTooShort(expected: 12, got: buf.count)
        }
        let flags = buf.readUInt32LE(at: 0)
        let textLen = Int(buf.readUInt32LE(at: 4))
        let compLen = Int(buf.readUInt32LE(at: 8))
        guard buf.count >= 12 + textLen + compLen else {
            throw IPCError.payloadTooShort(expected: 12 + textLen + compLen, got: buf.count)
        }
        let textStart = buf.startIndex + 12
        let compStart = textStart + textLen
        let text = String(data: buf.subdata(in: textStart..<compStart), encoding: .utf8) ?? ""
        let comp = String(data: buf.subdata(in: compStart..<(compStart + compLen)), encoding: .utf8) ?? ""
        return CommitTextPayload(flags: flags, text: text, newComposition: comp)
    }

    public struct UpdateCompositionPayload: Equatable {
        public let caretPos: UInt32
        public let text: String
    }

    public static func decodeUpdateCompositionPayload(_ buf: Data) throws -> UpdateCompositionPayload {
        guard buf.count >= 4 else {
            throw IPCError.payloadTooShort(expected: 4, got: buf.count)
        }
        let caret = buf.readUInt32LE(at: 0)
        let text = String(data: buf.subdata(in: (buf.startIndex + 4)..<buf.endIndex), encoding: .utf8) ?? ""
        return UpdateCompositionPayload(caretPos: caret, text: text)
    }

    public struct StatePushPayload: Equatable {
        public let flags: UInt32
        public let iconLabel: String
        public var chineseMode: Bool    { (flags & 0x0001) != 0 }
        public var fullWidth: Bool      { (flags & 0x0002) != 0 }
        public var chinesePunct: Bool   { (flags & 0x0004) != 0 }
        public var toolbarVisible: Bool { (flags & 0x0008) != 0 }
        public var capsLock: Bool       { (flags & 0x0020) != 0 }
    }

    public static func decodeStatePushPayload(_ buf: Data) throws -> StatePushPayload {
        guard buf.count >= 12 else {
            throw IPCError.payloadTooShort(expected: 12, got: buf.count)
        }
        let flags = buf.readUInt32LE(at: 0)
        let label = String(data: buf.subdata(in: (buf.startIndex + 12)..<buf.endIndex), encoding: .utf8) ?? ""
        return StatePushPayload(flags: flags, iconLabel: label)
    }

    public static func decodeHostRenderFramePayload(_ buf: Data) throws -> HostRenderFramePayload {
        guard buf.count >= 24 else {
            throw IPCError.payloadTooShort(expected: 24, got: buf.count)
        }
        let i32 = { (o: Int) in Int32(bitPattern: buf.readUInt32LE(at: o)) }
        let scale = buf.count >= 28 ? buf.readUInt32LE(at: 24) : 1
        let content = buf.count >= 36 ? (i32(28), i32(32)) : (Int32(0), Int32(0))
        var above: CGPoint?
        var box: CGRect?
        if buf.count >= 60 {
            above = CGPoint(x: CGFloat(i32(36)), y: CGFloat(i32(40)))
            box = CGRect(x: CGFloat(i32(44)), y: CGFloat(i32(48)),
                         width: CGFloat(i32(52)), height: CGFloat(i32(56)))
        }
        return HostRenderFramePayload(
            seq: buf.readUInt32LE(at: 0), x: i32(4), y: i32(8),
            width: buf.readUInt32LE(at: 12), height: buf.readUInt32LE(at: 16),
            flags: buf.readUInt32LE(at: 20), scale: scale,
            contentX: content.0, contentY: content.1, above: above, placeBox: box
        )
    }

    public static func decodeUnifiedMenuPayload(_ buf: Data) throws -> [MenuItemData] {
        var off = 0
        return try decodeMenuItems(buf, &off)
    }

    private static func decodeMenuItems(_ buf: Data, _ off: inout Int) throws -> [MenuItemData] {
        guard buf.count >= off + 4 else {
            throw IPCError.payloadTooShort(expected: off + 4, got: buf.count)
        }
        let n = Int(buf.readUInt32LE(at: off)); off += 4
        var out: [MenuItemData] = []
        out.reserveCapacity(n)
        for _ in 0..<n { out.append(try decodeMenuItem(buf, &off)) }
        return out
    }

    private static func decodeMenuItem(_ buf: Data, _ off: inout Int) throws -> MenuItemData {
        guard buf.count >= off + 9 else {
            throw IPCError.payloadTooShort(expected: off + 9, got: buf.count)
        }
        let id = Int32(bitPattern: buf.readUInt32LE(at: off)); off += 4
        let flags = buf[buf.startIndex + off]; off += 1
        let labelLen = Int(buf.readUInt32LE(at: off)); off += 4
        guard buf.count >= off + labelLen else {
            throw IPCError.payloadTooShort(expected: off + labelLen, got: buf.count)
        }
        let label = labelLen > 0
            ? (String(data: buf.subdata(in: (buf.startIndex + off)..<(buf.startIndex + off + labelLen)), encoding: .utf8) ?? "")
            : ""
        off += labelLen
        let children = try decodeMenuItems(buf, &off)
        return MenuItemData(
            id: id, label: label,
            separator: flags & 0x01 != 0, checked: flags & 0x02 != 0, disabled: flags & 0x04 != 0,
            children: children)
    }

    public static func decodeExt(_ buf: Data) -> (kind: String, body: Data)? {
        guard buf.count >= 4 else { return nil }
        let kindLen = Int(buf.readUInt32LE(at: 0))
        guard buf.count >= 4 + kindLen + 4 else { return nil }
        let base = buf.startIndex
        guard let kind = String(data: buf.subdata(in: (base + 4)..<(base + 4 + kindLen)), encoding: .utf8) else {
            return nil
        }
        let off = 4 + kindLen
        let bodyLen = Int(buf.readUInt32LE(at: off))
        guard buf.count >= off + 4 + bodyLen else { return nil }
        return (kind, buf.subdata(in: (base + off + 4)..<(base + off + 4 + bodyLen)))
    }

    public static func decodeModeStatusPayload(_ buf: Data) throws -> ModeStatusPayload {
        guard buf.count >= 12 else {
            throw IPCError.payloadTooShort(expected: 12, got: buf.count)
        }
        let flags = buf.readUInt32LE(at: 0)
        let effectiveMode = buf.readUInt32LE(at: 4)
        let labelLen = Int(buf.readUInt32LE(at: 8))
        guard buf.count >= 12 + labelLen else {
            throw IPCError.payloadTooShort(expected: 12 + labelLen, got: buf.count)
        }
        let start = buf.startIndex + 12
        let label = labelLen > 0
            ? (String(data: buf.subdata(in: start..<(start + labelLen)), encoding: .utf8) ?? "")
            : ""
        return ModeStatusPayload(
            chineseMode: (flags & 0x0001) != 0,
            fullWidth: (flags & 0x0002) != 0,
            chinesePunct: (flags & 0x0004) != 0,
            capsLock: (flags & 0x0020) != 0,
            visible: (flags & 0x0008) != 0,
            effectiveMode: effectiveMode,
            modeLabel: label)
    }

    public static func decodeCandidateRectsPayload(_ buf: Data) throws -> [CandidateHitRect] {
        guard buf.count >= 4 else {
            throw IPCError.payloadTooShort(expected: 4, got: buf.count)
        }
        let n = Int(buf.readUInt32LE(at: 0))
        guard buf.count >= 4 + n * 20 else {
            throw IPCError.payloadTooShort(expected: 4 + n * 20, got: buf.count)
        }
        var out: [CandidateHitRect] = []
        out.reserveCapacity(n)
        var off = 4
        for _ in 0..<n {
            out.append(CandidateHitRect(
                index: Int32(bitPattern: buf.readUInt32LE(at: off)),
                x: Int32(bitPattern: buf.readUInt32LE(at: off + 4)),
                y: Int32(bitPattern: buf.readUInt32LE(at: off + 8)),
                w: Int32(bitPattern: buf.readUInt32LE(at: off + 12)),
                h: Int32(bitPattern: buf.readUInt32LE(at: off + 16))))
            off += 20
        }
        return out
    }
}

// MARK: - Data little-endian helpers

extension Data {
    @inline(__always)
    func readUInt16LE(at offset: Int) -> UInt16 {
        let i = startIndex + offset
        return UInt16(self[i]) | (UInt16(self[i + 1]) << 8)
    }

    @inline(__always)
    func readUInt32LE(at offset: Int) -> UInt32 {
        let i = startIndex + offset
        return UInt32(self[i]) | (UInt32(self[i + 1]) << 8)
            | (UInt32(self[i + 2]) << 16) | (UInt32(self[i + 3]) << 24)
    }

    @inline(__always)
    func readUInt64LE(at offset: Int) -> UInt64 {
        let i = startIndex + offset
        var v: UInt64 = 0
        for k in 0..<8 { v |= UInt64(self[i + k]) << (8 * k) }
        return v
    }

    @inline(__always)
    mutating func writeUInt16LE(_ v: UInt16, at offset: Int) {
        let i = startIndex + offset
        self[i] = UInt8(v & 0xFF)
        self[i + 1] = UInt8((v >> 8) & 0xFF)
    }

    @inline(__always)
    mutating func writeUInt32LE(_ v: UInt32, at offset: Int) {
        let i = startIndex + offset
        self[i] = UInt8(v & 0xFF)
        self[i + 1] = UInt8((v >> 8) & 0xFF)
        self[i + 2] = UInt8((v >> 16) & 0xFF)
        self[i + 3] = UInt8((v >> 24) & 0xFF)
    }

    @inline(__always)
    mutating func writeUInt64LE(_ v: UInt64, at offset: Int) {
        writeUInt32LE(UInt32(truncatingIfNeeded: v), at: offset)
        writeUInt32LE(UInt32(truncatingIfNeeded: v >> 32), at: offset + 4)
    }
}
