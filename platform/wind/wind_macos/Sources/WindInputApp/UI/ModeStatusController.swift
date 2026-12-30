import Cocoa
import WindInputKit

/// Menu-bar mode status item (`NSStatusItem`) sharing the server's unified menu tree.
public final class ModeStatusController: NSObject, NSMenuDelegate {
    public static let shared = ModeStatusController()

    public var unifiedMenuProvider: (() -> [MenuItemData]?)?
    public var onUnifiedAction: ((Int) -> Void)?

    private var statusItem: NSStatusItem?
    private var latest: ModeStatusPayload?
    private let menuBuilder = UnifiedMenuBuilder()

    private override init() { super.init() }

    public func apply(_ p: ModeStatusPayload) {
        if Thread.isMainThread {
            applyMain(p)
        } else {
            DispatchQueue.main.async { [weak self] in self?.applyMain(p) }
        }
    }

    private func applyMain(_ p: ModeStatusPayload) {
        latest = p
        guard p.visible else {
            statusItem?.isVisible = false
            return
        }
        let item = ensureItem()
        item.isVisible = true
        item.button?.title = title(for: p)
    }

    private func ensureItem() -> NSStatusItem {
        if let it = statusItem { return it }
        let it = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        it.button?.font = NSFont.systemFont(ofSize: 14)
        let menu = NSMenu()
        menu.delegate = self
        it.menu = menu
        statusItem = it
        return it
    }

    private func title(for p: ModeStatusPayload) -> String {
        if p.modeLabel == "A" { return "A" }
        let mode = p.chineseMode ? (p.modeLabel.isEmpty ? "中" : p.modeLabel) : "英"
        return mode + (p.chinesePunct ? "。" : ".")
    }

    public func menuNeedsUpdate(_ menu: NSMenu) {
        menu.removeAllItems()
        let appName = (Bundle.main.infoDictionary?["CFBundleDisplayName"] as? String)
            ?? (Bundle.main.infoDictionary?["CFBundleName"] as? String) ?? "虎码整句输入法"
        let header = NSMenuItem(title: appName, action: nil, keyEquivalent: "")
        header.isEnabled = false
        menu.addItem(header)
        menu.addItem(.separator())

        if let items = unifiedMenuProvider?(), !items.isEmpty {
            menuBuilder.populate(menu, with: items, dispatch: .inProcess { [weak self] id in self?.onUnifiedAction?(id) })
        } else {
            appendFallbackState(menu)
        }
    }

    private func appendFallbackState(_ menu: NSMenu) {
        let p = latest ?? ModeStatusPayload(
            chineseMode: true, fullWidth: false, chinesePunct: true,
            capsLock: false, visible: true, effectiveMode: 0, modeLabel: "")
        addState(menu, "中文模式", on: p.chineseMode)
        addState(menu, "英文模式", on: !p.chineseMode)
        menu.addItem(.separator())
        let settings = NSMenuItem(title: "打开数据目录…", action: #selector(openSettingsMenuAction), keyEquivalent: ",")
        settings.target = self
        menu.addItem(settings)
    }

    private func addState(_ menu: NSMenu, _ title: String, on: Bool) {
        let item = NSMenuItem(title: title, action: nil, keyEquivalent: "")
        item.state = on ? .on : .off
        item.isEnabled = false
        menu.addItem(item)
    }

    @objc private func openSettingsMenuAction() { openSettings(arguments: []) }

    public func openSettings(arguments: [String]) {
        if !Thread.isMainThread {
            DispatchQueue.main.async { [weak self] in self?.openSettings(arguments: arguments) }
            return
        }
        let dir: String
        if let env = ProcessInfo.processInfo.environment["TIGER_USER_DIR"], !env.isEmpty {
            dir = env
        } else {
            dir = "\(BridgeEndpoints.runtimeDir)/user"
        }
        try? FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        NSWorkspace.shared.open(URL(fileURLWithPath: dir, isDirectory: true))
    }
}
