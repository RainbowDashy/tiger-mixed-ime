import AppKit

/// Ensures `markedClauseSegment` and `underlineStyle` are present so IMKit preserves our `selectionRange`.
public enum MarkedTextAttributes {
    public static func ensureClauseSegment(
        _ base: [NSAttributedString.Key: Any]? = nil
    ) -> [NSAttributedString.Key: Any] {
        var attrs = base ?? [:]
        if attrs[.markedClauseSegment] == nil { attrs[.markedClauseSegment] = 0 }
        if attrs[.underlineStyle] == nil { attrs[.underlineStyle] = NSUnderlineStyle.single.rawValue }
        return attrs
    }

    public static func declaresClauseSegment(_ attrs: [NSAttributedString.Key: Any]) -> Bool {
        attrs[.markedClauseSegment] != nil
    }
}
