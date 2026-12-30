import Carbon
import Cocoa
import os
import WindInputKit

let switchInLog = Logger(subsystem: "dev.tigerime.inputmethod.TigerMixedIME", category: "switch-in")

/// Tracks system keyboard input source changes on the main queue via `SwitchInGate`.
final class InputSourceMonitor {
    static let shared = InputSourceMonitor()

    private var gate = SwitchInGate()
    private var observer: NSObjectProtocol?
    private let selfBundleID = Bundle.main.bundleIdentifier ?? "dev.tigerime.inputmethod.TigerMixedIME"

    private init() {}

    func start() {
        guard observer == nil else { return }
        observer = DistributedNotificationCenter.default().addObserver(
            forName: Notification.Name(rawValue: kTISNotifySelectedKeyboardInputSourceChanged as String),
            object: nil, queue: .main
        ) { [weak self] _ in self?.selectedSourceChanged() }
        switchInLog.info("monitor started bundleID=\(self.selfBundleID, privacy: .public)")
    }

    func consumeSwitchIn() -> Bool { gate.consume() }

    private func selectedSourceChanged() {
        let id = Self.currentSourceID()
        let isSelf = (id == selfBundleID) || id.hasPrefix("\(selfBundleID).")
        switchInLog.info("selected=\(id, privacy: .public) isSelf=\(isSelf, privacy: .public)")
        gate.selected(isSelf: isSelf)
        if isSelf { InputController.inputSourceSwitchedIn() }
    }

    private static func currentSourceID() -> String {
        guard let src = TISCopyCurrentKeyboardInputSource()?.takeRetainedValue(),
              let p = TISGetInputSourceProperty(src, kTISPropertyInputSourceID) else { return "" }
        return Unmanaged<CFString>.fromOpaque(p).takeUnretainedValue() as String
    }
}
