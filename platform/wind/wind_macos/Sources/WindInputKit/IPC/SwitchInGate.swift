import Foundation

/// One-shot gate ensuring `IME_ACTIVATED` is only sent on genuine input-source switches.
public struct SwitchInGate {
    public private(set) var pending = false
    private var selectedIsSelf: Bool?

    public init() {}

    public mutating func selected(isSelf: Bool) {
        if isSelf {
            if selectedIsSelf != true { pending = true }
        } else {
            pending = false
        }
        selectedIsSelf = isSelf
    }

    public mutating func consume() -> Bool {
        defer { pending = false }
        return pending
    }
}
