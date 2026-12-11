import AppKit

@MainActor
private final class CandidateRowView: NSView {
    private let index: Int
    private let isSelected: Bool
    private let onClick: (Int) -> Void
    private var isHovered = false { didSet { refreshBackground() } }
    private var isPressed = false { didSet { refreshBackground() } }

    init(index: Int, candidate: CandidateView, isSelected: Bool, onClick: @escaping (Int) -> Void) {
        self.index = index
        self.isSelected = isSelected
        self.onClick = onClick
        super.init(frame: .zero)
        translatesAutoresizingMaskIntoConstraints = false
        wantsLayer = true
        layer?.cornerRadius = 6
        refreshBackground()

        let indexLabel = NSTextField(labelWithString: "\(index)")
        indexLabel.font = .monospacedDigitSystemFont(ofSize: 12, weight: isSelected ? .bold : .medium)
        indexLabel.textColor = isSelected ? .controlAccentColor : .secondaryLabelColor
        indexLabel.setContentHuggingPriority(.required, for: .horizontal)
        indexLabel.setContentCompressionResistancePriority(.required, for: .horizontal)

        let textLabel = NSTextField(labelWithString: candidate.text)
        textLabel.font = .systemFont(ofSize: 15, weight: isSelected ? .semibold : .regular)
        textLabel.textColor = .labelColor
        textLabel.lineBreakMode = .byTruncatingTail
        textLabel.maximumNumberOfLines = 1
        textLabel.usesSingleLineMode = true
        textLabel.setContentHuggingPriority(.defaultLow, for: .horizontal)
        // Stay above NSLayoutConstraint.Priority.fittingSizeCompression (500) so fittingSize
        // measures the full candidate text instead of collapsing it when commentLabel is absent,
        // while staying below .defaultHigh (750) so long sentences still truncate cleanly at 540pt.
        textLabel.setContentCompressionResistancePriority(NSLayoutConstraint.Priority(550), for: .horizontal)

        let rowStack = NSStackView(views: [indexLabel, textLabel])
        rowStack.alignment = .firstBaseline
        rowStack.spacing = 6
        rowStack.translatesAutoresizingMaskIntoConstraints = false

        if let raw = candidate.comment {
            let clean = raw.replacingOccurrences(of: "⚡", with: "").trimmingCharacters(in: .whitespaces)
            if !clean.isEmpty {
                let commentLabel = NSTextField(labelWithString: clean)
                commentLabel.font = .systemFont(ofSize: 11, weight: .regular)
                commentLabel.textColor = .secondaryLabelColor
                commentLabel.lineBreakMode = .byTruncatingTail
                commentLabel.maximumNumberOfLines = 1
                commentLabel.usesSingleLineMode = true
                commentLabel.setContentHuggingPriority(.defaultHigh, for: .horizontal)
                commentLabel.setContentCompressionResistancePriority(NSLayoutConstraint.Priority(650), for: .horizontal)
                rowStack.addArrangedSubview(commentLabel)
            }
        }

        addSubview(rowStack)
        NSLayoutConstraint.activate([
            rowStack.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 8),
            rowStack.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -8),
            rowStack.topAnchor.constraint(equalTo: topAnchor, constant: 4),
            rowStack.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -4),
        ])
        addTrackingArea(NSTrackingArea(
            rect: .zero,
            options: [.mouseEnteredAndExited, .activeAlways, .inVisibleRect],
            owner: self,
            userInfo: nil
        ))
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError() }

    private func refreshBackground() {
        let alpha: CGFloat = isPressed ? 0.26 : (isSelected ? 0.18 : (isHovered ? 0.09 : 0))
        layer?.backgroundColor = alpha > 0
            ? NSColor.controlAccentColor.withAlphaComponent(alpha).cgColor
            : NSColor.clear.cgColor
    }

    override func mouseEntered(with event: NSEvent) { isHovered = true }
    override func mouseExited(with event: NSEvent) { isHovered = false; isPressed = false }
    override func mouseDown(with event: NSEvent) { isPressed = true }
    override func mouseUp(with event: NSEvent) {
        let wasPressed = isPressed; isPressed = false
        if wasPressed, bounds.contains(convert(event.locationInWindow, from: nil)) { onClick(index) }
    }
}

@MainActor
final class CandidatePanel: NSPanel {
    static let shared = CandidatePanel()

    var onSelectCandidate: ((Int) -> Void)?
    private let visualEffectView = NSVisualEffectView()
    private let rootStack = NSStackView()
    private let candidatesStack = NSStackView()
    private let pageLabel = NSTextField(labelWithString: "")

    init() {
        super.init(
            contentRect: NSRect(x: 0, y: 0, width: 260, height: 120),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        level = .popUpMenu
        isFloatingPanel = true
        hidesOnDeactivate = false
        hasShadow = true
        isOpaque = false
        backgroundColor = .clear
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle]

        visualEffectView.material = .popover
        visualEffectView.state = .active
        visualEffectView.blendingMode = .behindWindow
        visualEffectView.wantsLayer = true
        visualEffectView.layer?.cornerRadius = 10
        visualEffectView.layer?.masksToBounds = true
        visualEffectView.layer?.borderWidth = 0.5
        visualEffectView.layer?.borderColor = NSColor.separatorColor.cgColor
        contentView = visualEffectView

        candidatesStack.orientation = .vertical
        candidatesStack.alignment = .leading
        candidatesStack.spacing = 2
        candidatesStack.translatesAutoresizingMaskIntoConstraints = false

        pageLabel.font = .monospacedDigitSystemFont(ofSize: 10, weight: .medium)
        pageLabel.textColor = .tertiaryLabelColor
        pageLabel.alignment = .right
        pageLabel.isHidden = true

        rootStack.orientation = .vertical
        rootStack.alignment = .leading
        rootStack.spacing = 4
        rootStack.edgeInsets = NSEdgeInsets(top: 8, left: 10, bottom: 8, right: 10)
        rootStack.translatesAutoresizingMaskIntoConstraints = false
        rootStack.addArrangedSubview(candidatesStack)
        rootStack.addArrangedSubview(pageLabel)

        visualEffectView.addSubview(rootStack)
        NSLayoutConstraint.activate([
            rootStack.leadingAnchor.constraint(equalTo: visualEffectView.leadingAnchor),
            rootStack.trailingAnchor.constraint(equalTo: visualEffectView.trailingAnchor),
            rootStack.topAnchor.constraint(equalTo: visualEffectView.topAnchor),
            rootStack.bottomAnchor.constraint(equalTo: visualEffectView.bottomAnchor),
            candidatesStack.widthAnchor.constraint(equalTo: rootStack.widthAnchor, constant: -20),
            pageLabel.widthAnchor.constraint(equalTo: candidatesStack.widthAnchor),
        ])
    }

    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
    func hide() { orderOut(nil) }

    func update(snapshot: SessionSnapshot, cursorRect: NSRect) {
        let visible = Array(snapshot.candidates.prefix(9))
        guard !visible.isEmpty else { hide(); return }

        candidatesStack.arrangedSubviews.forEach {
            candidatesStack.removeArrangedSubview($0)
            $0.removeFromSuperview()
        }
        for (offset, candidate) in visible.enumerated() {
            let row = CandidateRowView(index: offset + 1, candidate: candidate, isSelected: offset == 0) { [weak self] in
                self?.onSelectCandidate?($0)
            }
            candidatesStack.addArrangedSubview(row)
            row.widthAnchor.constraint(equalTo: candidatesStack.widthAnchor).isActive = true
        }

        pageLabel.isHidden = snapshot.totalPages <= 1
        if snapshot.totalPages > 1 { pageLabel.stringValue = "\(snapshot.pageIndex + 1)/\(snapshot.totalPages)" }

        rootStack.layoutSubtreeIfNeeded()
        let fit = rootStack.fittingSize
        let size = NSSize(width: min(max(ceil(fit.width), 180), 540), height: max(ceil(fit.height), 36))
        setFrame(NSRect(origin: computeOrigin(panelSize: size, cursorRect: cursorRect), size: size), display: true)
        visualEffectView.layoutSubtreeIfNeeded()
        orderFrontRegardless()
    }

    private func computeOrigin(panelSize: NSSize, cursorRect: NSRect) -> NSPoint {
        let m: CGFloat = 6
        let screen = NSScreen.screens.first { $0.frame.contains(cursorRect.origin) } ?? NSScreen.main ?? NSScreen.screens.first
        guard let b = screen?.visibleFrame else {
            return NSPoint(x: cursorRect.minX, y: cursorRect.minY - panelSize.height - m)
        }
        var y = cursorRect.minY - panelSize.height - m
        if y < b.minY + m { y = cursorRect.maxY + m }
        y = min(max(y, b.minY + m), b.maxY - panelSize.height - m)
        let x = min(max(cursorRect.minX, b.minX + m), b.maxX - panelSize.width - m)
        return NSPoint(x: x, y: y)
    }
}
