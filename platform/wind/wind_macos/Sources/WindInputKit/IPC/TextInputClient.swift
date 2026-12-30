import Foundation

/// Minimal IMKTextInput abstraction decoupled from Objective-C IMKit for unit testing.
public protocol TextInputClient: AnyObject {
    func insertText(_ text: String, replacementRange: NSRange)
    func setMarkedText(_ text: String, selectionRange: NSRange, replacementRange: NSRange)
}
