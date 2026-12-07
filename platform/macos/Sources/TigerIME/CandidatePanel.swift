import AppKit

/// Clickable row view for a single candidate `#1..#8`.
@MainActor
private final class CandidateRowView: NSView {
    private let index: Int
    private let onClick: (Int) -> Void

    init(
        index: Int,
        candidate: CandidateView,
        isHighlighted: Bool,
        onClick: @escaping (Int) -> Void
    ) {
        self.index = index
        self.onClick = onClick
        super.init(frame: .zero)

        wantsLayer = true
        layer?.cornerRadius = 6
        if isHighlighted {
            layer?.backgroundColor = NSColor.controlAccentColor.withAlphaComponent(0.18).cgColor
        } else {
            layer?.backgroundColor = NSColor.clear.cgColor
        }

        let rowStack = NSStackView()
        rowStack.orientation = .horizontal
        rowStack.alignment = .firstBaseline
        rowStack.spacing = 6
        rowStack.translatesAutoresizingMaskIntoConstraints = false

        let indexLabel = NSTextField(labelWithString: "\(index)")
        indexLabel.font = NSFont.monospacedDigitSystemFont(ofSize: 12, weight: isHighlighted ? .bold : .medium)
        indexLabel.textColor = isHighlighted ? .controlAccentColor : .secondaryLabelColor
        indexLabel.setContentHuggingPriority(.required, for: .horizontal)

        let textLabel = NSTextField(labelWithString: candidate.text)
        textLabel.font = NSFont.systemFont(ofSize: 15, weight: isHighlighted ? .semibold : .regular)
        textLabel.textColor = .labelColor
        textLabel.lineBreakMode = .byTruncatingTail
        textLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

        rowStack.addArrangedSubview(indexLabel)
        rowStack.addArrangedSubview(textLabel)

        if let comment = candidate.comment, !comment.isEmpty {
            let commentLabel = NSTextField(labelWithString: comment)
            commentLabel.font = NSFont.systemFont(ofSize: 11, weight: .regular)
            commentLabel.textColor = .secondaryLabelColor
            commentLabel.lineBreakMode = .byTruncatingTail
            commentLabel.setContentHuggingPriority(.defaultHigh, for: .horizontal)
            rowStack.addArrangedSubview(commentLabel)
        }

        addSubview(rowStack)
        NSLayoutConstraint.activate([
            rowStack.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 8),
            rowStack.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -8),
            rowStack.topAnchor.constraint(equalTo: topAnchor, constant: 4),
            rowStack.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -4),
        ])
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override func mouseUp(with event: NSEvent) {
        super.mouseUp(with: event)
        onClick(index)
    }
}

/// Non-activating floating candidate panel styled with macOS popover vibrancy.
@MainActor
final class CandidatePanel: NSPanel {
    var onSelectCandidate: ((Int) -> Void)?

    private let visualEffectView = NSVisualEffectView()
    private let rootStack = NSStackView()
    private let candidatesStack = NSStackView()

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
        ignoresMouseEvents = false
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle]

        setupViews()
    }

    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }

    private func setupViews() {
        visualEffectView.material = .popover
        visualEffectView.state = .active
        visualEffectView.blendingMode = .behindWindow
        visualEffectView.wantsLayer = true
        visualEffectView.layer?.cornerRadius = 10
        visualEffectView.layer?.masksToBounds = true
        visualEffectView.layer?.borderWidth = 0.5
        visualEffectView.layer?.borderColor = NSColor.separatorColor.cgColor

        contentView = visualEffectView

        rootStack.orientation = .vertical
        rootStack.alignment = .leading
        rootStack.spacing = 6
        rootStack.edgeInsets = NSEdgeInsets(top: 8, left: 10, bottom: 8, right: 10)
        rootStack.translatesAutoresizingMaskIntoConstraints = false

        candidatesStack.orientation = .vertical
        candidatesStack.alignment = .leading
        candidatesStack.spacing = 2

        rootStack.addArrangedSubview(candidatesStack)

        visualEffectView.addSubview(rootStack)
        NSLayoutConstraint.activate([
            rootStack.leadingAnchor.constraint(equalTo: visualEffectView.leadingAnchor),
            rootStack.trailingAnchor.constraint(equalTo: visualEffectView.trailingAnchor),
            rootStack.topAnchor.constraint(equalTo: visualEffectView.topAnchor),
            rootStack.bottomAnchor.constraint(equalTo: visualEffectView.bottomAnchor),
        ])
    }

    func update(snapshot: SessionSnapshot, cursorRect: NSRect) {
        let visibleCandidates = Array(snapshot.candidates.prefix(8))

        guard !visibleCandidates.isEmpty else {
            hide()
            return
        }

        rebuildCandidateList(candidates: visibleCandidates)

        rootStack.layoutSubtreeIfNeeded()
        let fittingSize = rootStack.fittingSize
        let panelWidth = min(max(fittingSize.width, 180), 540)
        let panelHeight = max(fittingSize.height, 36)
        let panelSize = NSSize(width: panelWidth, height: panelHeight)

        let origin = computeOrigin(panelSize: panelSize, cursorRect: cursorRect)
        setFrame(NSRect(origin: origin, size: panelSize), display: true)
        orderFrontRegardless()
    }

    func hide() {
        orderOut(nil)
    }

    // MARK: - Candidate List Rendering

    private func rebuildCandidateList(candidates: [CandidateView]) {
        for view in candidatesStack.arrangedSubviews {
            candidatesStack.removeArrangedSubview(view)
            view.removeFromSuperview()
        }

        for (offset, candidate) in candidates.enumerated() {
            let oneBasedIndex = offset + 1
            let row = CandidateRowView(
                index: oneBasedIndex,
                candidate: candidate,
                isHighlighted: offset == 0
            ) { [weak self] selectedIndex in
                self?.onSelectCandidate?(selectedIndex)
            }
            candidatesStack.addArrangedSubview(row)
            row.widthAnchor.constraint(equalTo: candidatesStack.widthAnchor).isActive = true
        }
    }

    // MARK: - Screen-Bounds Positioning

    private func computeOrigin(panelSize: NSSize, cursorRect: NSRect) -> NSPoint {
        let margin: CGFloat = 6
        let targetScreen = NSScreen.screens.first { screen in
            screen.frame.contains(cursorRect.origin)
        } ?? NSScreen.main ?? NSScreen.screens.first

        guard let visibleFrame = targetScreen?.visibleFrame else {
            return NSPoint(x: cursorRect.minX, y: cursorRect.minY - panelSize.height - margin)
        }

        // Default: directly below the cursor line.
        var x = cursorRect.minX
        var y = cursorRect.minY - panelSize.height - margin

        // Flip above the cursor line if overflowing the bottom of the screen.
        if y < visibleFrame.minY + margin {
            y = cursorRect.maxY + margin
        }

        // Clamp vertically within visible screen bounds.
        if y + panelSize.height > visibleFrame.maxY - margin {
            y = visibleFrame.maxY - panelSize.height - margin
        }
        if y < visibleFrame.minY + margin {
            y = visibleFrame.minY + margin
        }

        // Clamp horizontally within visible screen bounds.
        if x + panelSize.width > visibleFrame.maxX - margin {
            x = visibleFrame.maxX - panelSize.width - margin
        }
        if x < visibleFrame.minX + margin {
            x = visibleFrame.minX + margin
        }

        return NSPoint(x: x, y: y)
    }
}
