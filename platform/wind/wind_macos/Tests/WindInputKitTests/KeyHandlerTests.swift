import Carbon.HIToolbox
import XCTest
@testable import WindInputKit

final class KeyHandlerTests: XCTestCase {

    private func makeKeyEvent(_ type: NSEvent.EventType = .keyDown,
                              mods: NSEvent.ModifierFlags = [],
                              chars: String = "",
                              raw: String? = nil,
                              code: UInt16) throws -> NSEvent {
        try XCTUnwrap(NSEvent.keyEvent(
            with: type, location: .zero, modifierFlags: mods, timestamp: 0, windowNumber: 0,
            context: nil, characters: chars, charactersIgnoringModifiers: raw ?? chars,
            isARepeat: false, keyCode: code))
    }

    func testKeypadDigitsMapToNumpadVK() {
        let pairs: [(UInt16, UInt32)] = [
            (0x52, 0x60), (0x53, 0x61), (0x54, 0x62), (0x55, 0x63), (0x56, 0x64),
            (0x57, 0x65), (0x58, 0x66), (0x59, 0x67), (0x5B, 0x68), (0x5C, 0x69),
        ]
        for (mac, vk) in pairs { XCTAssertEqual(KeyHandler.toWindowsVK(mac), vk) }
    }

    func testF20IsNotAKeypadKey() { XCTAssertEqual(KeyHandler.toWindowsVK(0x5A), 0) }

    func testOnlyF1AmongFunctionKeysIsMapped() {
        XCTAssertEqual(KeyHandler.toWindowsVK(0x7A), 0x70)
        XCTAssertEqual(KeyHandler.toWindowsVK(0x78), 0)
        XCTAssertEqual(KeyHandler.toWindowsVK(0x60), 0)
    }

    func testKeypadOperatorsMapToNumpadOperators() {
        let pairs: [(UInt16, UInt32)] = [
            (0x43, 0x6A), (0x45, 0x6B), (0x4E, 0x6D), (0x41, 0x6E), (0x4B, 0x6F), (0x4C, 0x0D),
        ]
        for (mac, vk) in pairs { XCTAssertEqual(KeyHandler.toWindowsVK(mac), vk) }
    }

    func testKeypadKeysWithoutWindowsCounterpartStayUnmapped() {
        XCTAssertEqual(KeyHandler.toWindowsVK(0x47), 0)
        XCTAssertEqual(KeyHandler.toWindowsVK(0x51), 0)
    }

    func testTopRowDigitsUnchanged() {
        XCTAssertEqual(KeyHandler.toWindowsVK(0x1D), 0x30)
        XCTAssertEqual(KeyHandler.toWindowsVK(0x12), 0x31)
        XCTAssertEqual(KeyHandler.toWindowsVK(0x19), 0x39)
    }

    func testIsHostShortcut_ModifierKeys() {
        XCTAssertTrue(KeyHandler.isHostShortcut(.command))
        XCTAssertTrue(KeyHandler.isHostShortcut(.control))
        XCTAssertTrue(KeyHandler.isHostShortcut(.option))
        XCTAssertTrue(KeyHandler.isHostShortcut([.command, .shift]))
    }

    func testIsHostShortcut_ShiftIsNotAShortcut() {
        XCTAssertFalse(KeyHandler.isHostShortcut(.shift))
        XCTAssertFalse(KeyHandler.isHostShortcut(.capsLock))
        XCTAssertFalse(KeyHandler.isHostShortcut([]))
    }

    func testToModifiers_CommandMapsToWinBit() {
        XCTAssertEqual(KeyHandler.toModifiers(.command), 0x0008)
        XCTAssertEqual(KeyHandler.toModifiers([.command, .shift]), 0x0009)
    }

    func testResolveLayoutVK_DvorakColemakAndJIS() {
        let cases: [(UInt16, NSEvent.ModifierFlags, String?, UInt32, UInt32)] = [
            (0x01, [], ";", 0xBA, 0),
            (0x01, .shift, ":", 0xBA, 0x0001),
            (0x0E, [], "f", 0x46, 0),
            (0x13, .shift, "\"", 0xDE, 0x0001),
            (0x5E, [], "_", 0xBD, 0x0001),
            (0x55, [], "3", 0x63, 0),
            (0x08, .command, "j", 0x43, 0x0008),
        ]
        for (code, mods, raw, expVK, expMods) in cases {
            let res = KeyHandler.resolveLayoutVK(keyCode: code, modifierFlags: mods, charactersIgnoringModifiers: raw)
            XCTAssertEqual(res.vk, expVK)
            XCTAssertEqual(res.modifiers, expMods)
        }
    }

    func testResolveLayoutVK_PreservesShiftWhenIMKStripsCharactersIgnoringModifiers() {
        let cases: [(UInt16, NSEvent.ModifierFlags, String?, String?, UInt32, UInt32)] = [
            (0x2C, .shift, "?", "/", 0xBF, 0x0001),
            (0x2C, .shift, nil, nil, 0xBF, 0x0001),
            (0x2C, .shift, "？", "/", 0xBF, 0x0001),
            (0x2C, [], "/", "/", 0xBF, 0),
            (0x29, .shift, ":", ";", 0xBA, 0x0001),
            (0x12, .shift, "!", "1", 0x31, 0x0001),
            (0x12, .shift, "1", "&", 0x31, 0),
            (0x12, .shift, nil, "1", 0x31, 0),
            (0x1A, .shift, "/", "7", 0xBF, 0),
            (0x1A, .shift, "'", "7", 0xDE, 0),
        ]
        for (code, mods, chars, raw, expVK, expMods) in cases {
            let res = KeyHandler.resolveLayoutVK(
                keyCode: code, modifierFlags: mods, characters: chars, charactersIgnoringModifiers: raw)
            XCTAssertEqual(res.vk, expVK)
            XCTAssertEqual(res.modifiers, expMods)
        }
    }

    func testLayoutCharacters_GuardsAndRecoveryBranches() throws {
        XCTAssertNil(KeyHandler.layoutCharacters(for: try makeKeyEvent(.flagsChanged, mods: .shift, code: 0x38)))
        XCTAssertNil(KeyHandler.layoutCharacters(for: try makeKeyEvent(mods: .command, chars: "c", code: 0x08)))
        XCTAssertNil(KeyHandler.layoutCharacters(for: try makeKeyEvent(chars: "3", code: 0x55)))

        let probeEv = try makeKeyEvent(mods: .shift, code: 0x2C)
        let unshifted = probeEv.characters(byApplyingModifiers: []) ?? "/"
        if let expectedShifted = probeEv.characters(byApplyingModifiers: [.shift]),
           !expectedShifted.isEmpty, expectedShifted != unshifted {
            let strippedEv = try makeKeyEvent(mods: .shift, chars: unshifted, code: 0x2C)
            XCTAssertEqual(KeyHandler.layoutCharacters(for: strippedEv), expectedShifted)
            XCTAssertEqual(KeyHandler.layoutCharacters(for: probeEv), expectedShifted)
        }
    }

    func testTranslateKeyCodeWithoutDeadKeys_NonUSDeadKeys() {
        func uchrData(for layoutID: String) -> Data? {
            guard let list = TISCreateInputSourceList(nil, true)?.takeRetainedValue() as? [TISInputSource] else { return nil }
            for src in list {
                guard let idPtr = TISGetInputSourceProperty(src, kTISPropertyInputSourceID),
                      let dataPtr = TISGetInputSourceProperty(src, kTISPropertyUnicodeKeyLayoutData) else { continue }
                if (Unmanaged<CFString>.fromOpaque(idPtr).takeUnretainedValue() as String) == layoutID {
                    return Unmanaged<CFData>.fromOpaque(dataPtr).takeUnretainedValue() as Data
                }
            }
            return nil
        }

        XCTAssertNil(KeyHandler.translateKeyCodeWithoutDeadKeys(0x2C, modifierFlags: [], layoutData: Data()))
        XCTAssertNil(KeyHandler.translateKeyCodeWithoutDeadKeys(0x2C, modifierFlags: [], layoutData: Data([0, 1, 2, 3])))

        if let esData = uchrData(for: "com.apple.keylayout.Spanish") {
            let unshifted = KeyHandler.translateKeyCodeWithoutDeadKeys(0x1E, modifierFlags: [], layoutData: esData)
            XCTAssertEqual(unshifted, "`")
            let resU = KeyHandler.resolveLayoutVK(keyCode: 0x1E, modifierFlags: [], characters: unshifted, charactersIgnoringModifiers: nil)
            XCTAssertEqual(resU.vk, 0xC0); XCTAssertEqual(resU.modifiers, 0)

            let shifted = KeyHandler.translateKeyCodeWithoutDeadKeys(0x1E, modifierFlags: .shift, layoutData: esData)
            XCTAssertEqual(shifted, "¨")
            let resS = KeyHandler.resolveLayoutVK(keyCode: 0x1E, modifierFlags: .shift, characters: shifted, charactersIgnoringModifiers: nil)
            XCTAssertEqual(resS.vk, 0xDD); XCTAssertEqual(resS.modifiers, 0x0001)
        }

        if let usIntlData = uchrData(for: "com.apple.keylayout.USInternational-PC") {
            XCTAssertEqual(KeyHandler.translateKeyCodeWithoutDeadKeys(0x27, modifierFlags: [], layoutData: usIntlData), "'")
            XCTAssertEqual(KeyHandler.translateKeyCodeWithoutDeadKeys(0x27, modifierFlags: .shift, layoutData: usIntlData), "\"")
        }
    }

    func testEncodeKeyEvent_ShiftSlashWithUnshiftedCharsIgnoringModifiers() throws {
        let ev = try makeKeyEvent(mods: .shift, chars: "?", raw: "/", code: 0x2C)
        let frame = try XCTUnwrap(KeyHandler.encodeKeyEvent(ev, seq: 7))
        let payload = try BinaryCodec.decodeKeyEventPayload(frame.subdata(in: 8..<frame.count))
        XCTAssertEqual(payload.keyCode, 0xBF)
        XCTAssertEqual(payload.modifiers, 0x0001)
    }

    func testEncodeKeyEvent_SlotFocusShiftNavAndBracketsPreserveModifiers() throws {
        // Shift+Tab (macOS delivers backtab \u{19} with keyCode 0x30)
        let shiftTab = try makeKeyEvent(mods: .shift, chars: "\u{19}", raw: "\u{19}", code: 0x30)
        let shiftTabPayload = try BinaryCodec.decodeKeyEventPayload(
            try XCTUnwrap(KeyHandler.encodeKeyEvent(shiftTab, seq: 8)).subdata(in: 8..<24))
        XCTAssertEqual(shiftTabPayload.keyCode, 0x09)
        XCTAssertEqual(shiftTabPayload.modifiers, 0x0001)

        // Shift+Left and Shift+Right (macOS arrow keys also carry .numericPad + .function)
        let arrowMods: NSEvent.ModifierFlags = [.shift, .numericPad, .function]
        let shiftLeft = try makeKeyEvent(mods: arrowMods, chars: "\u{F702}", raw: "\u{F702}", code: 0x7B)
        let shiftLeftPayload = try BinaryCodec.decodeKeyEventPayload(
            try XCTUnwrap(KeyHandler.encodeKeyEvent(shiftLeft, seq: 9)).subdata(in: 8..<24))
        XCTAssertEqual(shiftLeftPayload.keyCode, 0x25)
        XCTAssertEqual(shiftLeftPayload.modifiers, 0x0001)

        let shiftRight = try makeKeyEvent(mods: arrowMods, chars: "\u{F703}", raw: "\u{F703}", code: 0x7C)
        let shiftRightPayload = try BinaryCodec.decodeKeyEventPayload(
            try XCTUnwrap(KeyHandler.encodeKeyEvent(shiftRight, seq: 10)).subdata(in: 8..<24))
        XCTAssertEqual(shiftRightPayload.keyCode, 0x27)
        XCTAssertEqual(shiftRightPayload.modifiers, 0x0001)

        // `[` and `]` boundary nudge keys
        let lbr = try makeKeyEvent(mods: [], chars: "[", raw: "[", code: 0x21)
        let lbrPayload = try BinaryCodec.decodeKeyEventPayload(
            try XCTUnwrap(KeyHandler.encodeKeyEvent(lbr, seq: 11)).subdata(in: 8..<24))
        XCTAssertEqual(lbrPayload.keyCode, 0xDB)
        XCTAssertEqual(lbrPayload.modifiers, 0)

        let rbr = try makeKeyEvent(mods: [], chars: "]", raw: "]", code: 0x1E)
        let rbrPayload = try BinaryCodec.decodeKeyEventPayload(
            try XCTUnwrap(KeyHandler.encodeKeyEvent(rbr, seq: 12)).subdata(in: 8..<24))
        XCTAssertEqual(rbrPayload.keyCode, 0xDD)
        XCTAssertEqual(rbrPayload.modifiers, 0)
    }
}
