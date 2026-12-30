// Modified 2026-12-14 for tiger-mixed-ime: use valid NSRange(NSNotFound, 0),
// pass host shortcuts through after commit-#1, and handle statusUpdate (0x0202).
import Foundation

// BridgeResponseRouter — 把服务端返回的 Frame 路由到 TextInputClient 调用。
// 从 InputController 抽出，单测可以不依赖构造极重的 IMKInputController/IMKServer 来驱动。
public final class BridgeResponseRouter {

    /// 当前 IME 端 composition 状态, applyXxx 内部维护.
    public private(set) var composition = CompositionState()

    /// 数字后智能标点的 prevChar 记账（macOS 无主路径，全靠它），见 [`SmartPunctDigitTracker`]。
    /// 上屏侧的喂食统一收口在 `insertCommitted`，按键侧由 `InputController.passThroughToHost` 喂。
    public let digitTracker = SmartPunctDigitTracker()

    private static let notFoundRange = NSRange(location: NSNotFound, length: 0)

    public init() {}

    /// 真写进文档的唯一出口：`insertText` + 记账。
    private func insertCommitted(_ text: String,
                                 replacementRange: NSRange,
                                 client: TextInputClient?) {
        guard let client = client else { return }
        client.insertText(text, replacementRange: replacementRange)
        digitTracker.noteCommittedText(text)
    }

    public func reset() {
        composition.clear()
        digitTracker.reset()
    }

    /// 路由一个 bridge 响应帧到 client。返回值同 IMKInputController.handle：true 表示按键已被
    /// IME 消费，false 表示 PassThrough。
    ///
    /// `hostShortcut`：触发本帧的按键是宿主快捷键组合（⌘/⌃/⌥ + 键）。此时 ClearComposition 只表示
    /// 清组合，键仍须交给宿主执行复制/粘贴。
    public func apply(_ frame: Frame, to client: TextInputClient?, hostShortcut: Bool = false) -> Bool {
        switch frame.cmd {
        case DownstreamCmd.passThrough:
            return false

        case DownstreamCmd.consumed, DownstreamCmd.ack:
            return true

        case DownstreamCmd.statusUpdate:
            // 模式切换 / 状态更新 (0x0202): 若本端仍有残留组合 (例如服务端切换中英时已清空会话),
            // 同步收口本端状态, 避免宿主残留孤立 marked text。
            if !composition.text.isEmpty {
                applyClearComposition(client: client)
            }
            return true

        case DownstreamCmd.commitText:
            if let p = try? BinaryCodec.decodeCommitTextPayload(frame.payload) {
                applyCommitText(p, client: client)
                // 宿主快捷键 (⌘Return / ⌘C / ⌘A / ⌘S 等) 触发服务端先提交 #1 候选时:
                // 文本已插入且无后续组合, 返回 false 让宿主继续执行该快捷键。
                return !(hostShortcut && p.newComposition.isEmpty)
            }
            return !hostShortcut

        case DownstreamCmd.updateComposition:
            if let p = try? BinaryCodec.decodeUpdateCompositionPayload(frame.payload) {
                applyUpdateComposition(p, client: client)
            }
            return true

        case DownstreamCmd.clearComposition:
            applyClearComposition(client: client)
            // 快捷键组合触发的清组合: 组合已清, 但按键交还宿主 (见方法头 hostShortcut)。
            return !hostShortcut

        default:
            return true   // 未知 cmd: 默认消费, 避免重复出字符
        }
    }

    // MARK: - 具体动作

    public func applyCommitText(_ p: BinaryCodec.CommitTextPayload, client: TextInputClient?) {
        insertCommitted(p.text, replacementRange: Self.notFoundRange, client: client)

        if !p.newComposition.isEmpty {
            // 内联 preedit: commit 后立即开始新一轮 marked text
            composition.text = p.newComposition
            composition.caretUTF16 = p.newComposition.utf16.count
            applyMarkedText(text: p.newComposition,
                            caretUTF16InText: composition.caretUTF16,
                            client: client)
        } else {
            composition.clear()
        }
    }

    public func applyUpdateComposition(_ p: BinaryCodec.UpdateCompositionPayload,
                                       client: TextInputClient?) {
        let caret = Int(p.caretPos)
        composition.text = p.text
        composition.caretUTF16 = caret
        applyMarkedText(text: p.text, caretUTF16InText: caret, client: client)
    }

    public func applyClearComposition(client: TextInputClient?) {
        client?.setMarkedText("",
                              selectionRange: NSRange(location: 0, length: 0),
                              replacementRange: Self.notFoundRange)
        composition.clear()
    }

    // MARK: - Helpers

    /// 摆一段 marked text, 光标落在 `caretUTF16InText`。
    ///
    /// `length` 恒为 0，不要改成整串选中：IMKit 里 selectionRange 表达的是活动分句，宿主见
    /// `length > 0` 会把整段当选中分句、光标画在段首。配套的另一半在 IMKClientAdapter.setMarkedText
    /// （必须传带分句属性的 NSAttributedString）。
    private func applyMarkedText(text: String, caretUTF16InText: Int, client: TextInputClient?) {
        guard let client = client else { return }
        let caret = CompositionState(text: text, caretUTF16: caretUTF16InText).caretInUTF16()
        let selRange = NSRange(location: caret, length: 0)
        client.setMarkedText(text, selectionRange: selRange, replacementRange: Self.notFoundRange)
        if caretUTF16InText >= text.utf16.count {
            digitTracker.noteCommittedText(text)
        } else {
            digitTracker.reset()
        }
    }
}
