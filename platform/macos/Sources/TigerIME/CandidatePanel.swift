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

/// Non-activating floating candidate & inline-preedit panel styled with macOS popover vibrancy.
@MainActor
final class CandidatePanel: NSPanel {
    var onSelectCandidate: ((Int) -> Void)?

    private let visualEffectView = NSVisualEffectView()
    private let rootStack = NSStackView()
    private let preeditContainer = NSStackView()
    private let dividerView = NSBox()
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

        preeditContainer.orientation = .horizontal
        preeditContainer.alignment = .centerY
        preeditContainer.spacing = 4

        dividerView.boxType = .separator
        dividerView.translatesAutoresizingMaskIntoConstraints = false

        candidatesStack.orientation = .vertical
        candidatesStack.alignment = .leading
        candidatesStack.spacing = 2

        rootStack.addArrangedSubview(preeditContainer)
        rootStack.addArrangedSubview(dividerView)
        rootStack.addArrangedSubview(candidatesStack)

        visualEffectView.addSubview(rootStack)
        NSLayoutConstraint.activate([
            rootStack.leadingAnchor.constraint(equalTo: visualEffectView.leadingAnchor),
            rootStack.trailingAnchor.constraint(equalTo: visualEffectView.trailingAnchor),
            rootStack.topAnchor.constraint(equalTo: visualEffectView.topAnchor),
            rootStack.bottomAnchor.constraint(equalTo: visualEffectView.bottomAnchor),
            dividerView.widthAnchor.constraint(equalTo: rootStack.widthAnchor, constant: -20),
        ])
    }

    func update(snapshot: SessionSnapshot, cursorRect: NSRect) {
        let hasPreedit = !snapshot.preeditSegments.isEmpty || !snapshot.rawDisplay.isEmpty
        let visibleCandidates = Array(snapshot.candidates.prefix(8))

        guard hasPreedit || !visibleCandidates.isEmpty else {
            hide()
            return
        }

        rebuildPreeditBar(segments: snapshot.preeditSegments, rawFallback: snapshot.rawDisplay)
        rebuildCandidateList(candidates: visibleCandidates)
        dividerView.isHidden = visibleCandidates.isEmpty

        rootStack.layoutSubtreeIfNeeded()
        let fittingSize = rootStack.fittingSize
        let panelWidth = min(max(fittingSize.width, 200), 540)
        let panelHeight = max(fittingSize.height, 44)
        let panelSize = NSSize(width: panelWidth, height: panelHeight)

        let origin = computeOrigin(panelSize: panelSize, cursorRect: cursorRect)
        setFrame(NSRect(origin: origin, size: panelSize), display: true)
        orderFrontRegardless()
    }

    func hide() {
        orderOut(nil)
    }

    // MARK: - Preedit Rendering

    private func rebuildPreeditBar(segments: [PreeditSegment], rawFallback: String) {
        for view in preeditContainer.arrangedSubviews {
            preeditContainer.removeArrangedSubview(view)
            view.removeFromSuperview()
        }

        if segments.isEmpty {
            let label = NSTextField(labelWithString: rawFallback)
            label.font = NSFont.monospacedSystemFont(ofSize: 13, weight: .regular)
            label.textColor = .secondaryLabelColor
            preeditContainer.addArrangedSubview(label)
            return
        }

        for segment in segments {
            let segView = makeSegmentView(segment)
            preeditContainer.addArrangedSubview(segView)
        }
    }

    private func makeSegmentView(_ segment: PreeditSegment) -> NSView {
        let container = NSStackView()
        container.orientation = .horizontal
        container.alignment = .centerY
        container.spacing = 3

        let label = NSTextField(labelWithString: segment.display)
        label.font = fontForStyle(segment.style, frozen: segment.frozen)
        label.textColor = textColorForStyle(segment.style, frozen: segment.frozen)

        if let bg = backgroundColorForStyle(segment.style, frozen: segment.frozen) {
            let pill = NSView()
            pill.wantsLayer = true
            pill.layer?.cornerRadius = 4
            pill.layer?.backgroundColor = bg.cgColor
            label.translatesAutoresizingMaskIntoConstraints = false
            pill.addSubview(label)
            NSLayoutConstraint.activate([
                label.leadingAnchor.constraint(equalTo: pill.leadingAnchor, constant: 4),
                label.trailingAnchor.constraint(equalTo: pill.trailingAnchor, constant: -4),
                label.topAnchor.constraint(equalTo: pill.topAnchor, constant: 1),
                label.bottomAnchor.constraint(equalTo: pill.bottomAnchor, constant: -1),
            ])
            container.addArrangedSubview(pill)
        } else {
            container.addArrangedSubview(label)
        }

        if let badgeText = segment.badge, !badgeText.isEmpty {
            container.addArrangedSubview(makeBadgeView(badgeText, style: segment.style))
        }

        return container
    }

    private func makeBadgeView(_ text: String, style: String) -> NSView {
        let badge = NSTextField(labelWithString: text)
        badge.font = NSFont.systemFont(ofSize: 9, weight: .semibold)
        badge.textColor = badgeTextColor(for: style)
        badge.translatesAutoresizingMaskIntoConstraints = false

        let pill = NSView()
        pill.wantsLayer = true
        pill.layer?.cornerRadius = 3
        pill.layer?.backgroundColor = badgeBackgroundColor(for: style).cgColor
        pill.addSubview(badge)
        NSLayoutConstraint.activate([
            badge.leadingAnchor.constraint(equalTo: pill.leadingAnchor, constant: 3),
            badge.trailingAnchor.constraint(equalTo: pill.trailingAnchor, constant: -3),
            badge.topAnchor.constraint(equalTo: pill.topAnchor, constant: 1),
            badge.bottomAnchor.constraint(equalTo: pill.bottomAnchor, constant: -1),
        ])
        return pill
    }

    private func fontForStyle(_ style: String, frozen: Bool) -> NSFont {
        switch style {
        case "frozen_zh":
            return NSFont.systemFont(ofSize: 14, weight: .regular)
        case "active_zh":
            return NSFont.systemFont(ofSize: 14, weight: .semibold)
        case "en_auto", "en_cap", "en_verbatim":
            return NSFont.monospacedSystemFont(ofSize: 13, weight: .medium)
        case "py_lookup":
            return NSFont.systemFont(ofSize: 14, weight: .medium)
        default:
            return NSFont.systemFont(ofSize: 13, weight: frozen ? .regular : .medium)
        }
    }

    private func textColorForStyle(_ style: String, frozen: Bool) -> NSColor {
        switch style {
        case "frozen_zh":
            return .secondaryLabelColor
        case "active_zh":
            return .labelColor
        case "en_auto":
            return .systemBlue
        case "en_cap":
            return .systemIndigo
        case "en_verbatim":
            return .systemTeal
        case "py_lookup":
            return .systemPurple
        case "quick_sym":
            return .systemOrange
        default:
            return frozen ? .secondaryLabelColor : .tertiaryLabelColor
        }
    }

    private func backgroundColorForStyle(_ style: String, frozen: Bool) -> NSColor? {
        switch style {
        case "frozen_zh":
            return NSColor.secondaryLabelColor.withAlphaComponent(0.08)
        case "en_verbatim":
            return NSColor.systemTeal.withAlphaComponent(0.14)
        case "en_cap":
            return NSColor.systemIndigo.withAlphaComponent(0.12)
        case "py_lookup":
            return NSColor.systemPurple.withAlphaComponent(0.12)
        default:
            return frozen ? NSColor.secondaryLabelColor.withAlphaComponent(0.06) : nil
        }
    }

    private func badgeTextColor(for style: String) -> NSColor {
        switch style {
        case "en_verbatim", "en_cap", "en_auto":
            return .systemTeal
        case "py_lookup":
            return .systemPurple
        default:
            return .controlAccentColor
        }
    }

    private func badgeBackgroundColor(for style: String) -> NSColor {
        switch style {
        case "en_verbatim", "en_cap", "en_auto":
            return NSColor.systemTeal.withAlphaComponent(0.16)
        case "py_lookup":
            return NSColor.systemPurple.withAlphaComponent(0.16)
        default:
            return NSColor.controlAccentColor.withAlphaComponent(0.16)
        }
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
