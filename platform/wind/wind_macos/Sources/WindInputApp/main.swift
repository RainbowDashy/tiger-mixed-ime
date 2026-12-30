import Cocoa
import Carbon
import Darwin
import InputMethodKit
import WindInputKit

// MARK: - TIS registration subcommands

let args = CommandLine.arguments
if args.count > 1 {
    let bundleURL = Bundle.main.bundleURL as CFURL
    let selfBundleID = Bundle.main.bundleIdentifier ?? "dev.tigerime.inputmethod.TigerMixedIME"
    let selfModeID = "\(selfBundleID).mode"

    func allInputSources() -> [TISInputSource] {
        (TISCreateInputSourceList(nil, true)?.takeRetainedValue() as? [TISInputSource]) ?? []
    }

    func sourceID(_ src: TISInputSource) -> String? {
        guard let p = TISGetInputSourceProperty(src, kTISPropertyInputSourceID) else { return nil }
        return Unmanaged<CFString>.fromOpaque(p).takeUnretainedValue() as String
    }

    func enabledModeIDs() -> Set<String> {
        var found = Set<String>()
        for src in allInputSources() {
            guard let id = sourceID(src), id == selfBundleID || id.hasPrefix("\(selfBundleID).") else { continue }
            let ep = TISGetInputSourceProperty(src, kTISPropertyInputSourceIsEnabled)
            if ep.map({ CFBooleanGetValue(Unmanaged<CFBoolean>.fromOpaque($0).takeUnretainedValue()) }) ?? false {
                found.insert(id)
            }
        }
        return found
    }

    func findInputSource(id targetID: String) -> TISInputSource? {
        allInputSources().first { sourceID($0) == targetID }
    }

    switch args[1] {
    case "--register-input-source", "--install":
        let already = enabledModeIDs()
        let st = TISRegisterInputSource(bundleURL)
        print("TISRegisterInputSource bundleURL=\(bundleURL) OSStatus=\(st) wasEnabled=\(!already.isEmpty)")
        exit(already.isEmpty && st != noErr ? 2 : 0)

    case "--enable-input-source", "--select-input-source":
        let isEnable = (args[1] == "--enable-input-source")
        let modeID = args.count > 2 ? args[2] : selfModeID
        guard let src = findInputSource(id: modeID) else {
            print("Mode \(modeID) not found in TIS")
            exit(3)
        }
        let st = isEnable ? TISEnableInputSource(src) : TISSelectInputSource(src)
        print("\(isEnable ? "TISEnableInputSource" : "TISSelectInputSource") \(modeID) OSStatus=\(st)")
        exit(st == noErr ? 0 : 2)

    case "--help", "-h":
        print("""
        TigerMixedIME.app subcommands:
          (no args)                   Run IME server (default launch by imklaunchagent)
          --register-input-source     Register this .app bundle with TIS
          --enable-input-source [id]  Enable TIS input source mode (default \(selfModeID))
          --select-input-source [id]  Select TIS input source mode
        """)
        exit(0)

    default:
        break
    }
}

// MARK: - IME launch path

// Single-instance flock prevents duplicate candidate windows and push clients in the same session.
let lockDir = BridgeEndpoints.runtimeDir
try? FileManager.default.createDirectory(atPath: lockDir, withIntermediateDirectories: true)
let lockPath = "\(lockDir)/ime.lock"
let lockFd = open(lockPath, O_CREAT | O_RDWR, 0o600)
if lockFd >= 0 && flock(lockFd, LOCK_EX | LOCK_NB) != 0 {
    NSLog("TigerMixedIME already running (lock busy at \(lockPath)); exiting duplicate instance")
    close(lockFd)
    exit(0)
}

guard let bundleID = Bundle.main.bundleIdentifier else {
    fatalError("TigerMixedIME: Info.plist missing CFBundleIdentifier")
}
let connectionName = (Bundle.main.infoDictionary?["InputMethodConnectionName"] as? String)
    ?? "TigerMixedIME_Connection"
NSLog("TigerMixedIME boot bundleID=\(bundleID) connection=\(connectionName)")

// Retain IMKServer in top-level let for process lifetime; create NSApplication before any NSPanel.
let imkServer = IMKServer(name: connectionName, bundleIdentifier: bundleID)
NSLog("TigerMixedIME IMKServer ready name=\(connectionName) instance=\(String(describing: imkServer))")

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
CandidatePanelHost.shared.start()
InputSourceMonitor.shared.start()
app.run()
