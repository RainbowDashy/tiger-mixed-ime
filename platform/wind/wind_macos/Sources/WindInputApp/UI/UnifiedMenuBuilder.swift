import Cocoa
import WindInputKit

/// Builds native `NSMenu` trees from server-provided `[MenuItemData]`.
final class UnifiedMenuBuilder: NSObject {
    enum Dispatch {
        case inProcess((Int) -> Void)
        case imkCommand(action: Selector)
    }

    private var onAction: ((Int) -> Void)?

    func build(_ items: [MenuItemData], dispatch: Dispatch) -> NSMenu {
        let menu = NSMenu()
        populate(menu, with: items, dispatch: dispatch)
        return menu
    }

    func populate(_ menu: NSMenu, with items: [MenuItemData], dispatch: Dispatch) {
        if case let .inProcess(cb) = dispatch { onAction = cb }
        menu.autoenablesItems = false
        for it in items { menu.addItem(makeItem(it, dispatch: dispatch)) }
    }

    private func makeItem(_ it: MenuItemData, dispatch: Dispatch) -> NSMenuItem {
        if it.separator { return .separator() }
        let item = NSMenuItem(title: it.label, action: nil, keyEquivalent: "")
        item.state = it.checked ? .on : .off
        item.tag = Int(it.id)
        if !it.children.isEmpty {
            let sub = NSMenu()
            sub.autoenablesItems = false
            for c in it.children { sub.addItem(makeItem(c, dispatch: dispatch)) }
            item.submenu = sub
            item.isEnabled = true
        } else {
            item.isEnabled = !it.disabled
            switch dispatch {
            case .inProcess:
                item.target = self
                item.action = #selector(menuAction(_:))
            case let .imkCommand(action):
                item.target = nil
                item.action = action
            }
        }
        return item
    }

    @objc private func menuAction(_ sender: NSMenuItem) { onAction?(sender.tag) }
}
