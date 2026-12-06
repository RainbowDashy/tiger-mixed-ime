import AppKit
import Foundation
import InputMethodKit

@MainActor
private func resolveDataDirectory() -> String {
    let fm = FileManager.default

    // 1. App bundle Resources/data
    if let resourcePath = Bundle.main.resourcePath {
        let bundled = (resourcePath as NSString).appendingPathComponent("data")
        if fm.fileExists(atPath: bundled) {
            return bundled
        }
    }

    // 2. Explicit environment variable override
    if let envDir = ProcessInfo.processInfo.environment["TIGER_DATA_DIR"],
       !envDir.isEmpty,
       fm.fileExists(atPath: envDir)
    {
        return envDir
    }

    // 3. Repo fallback relative to current directory or executable
    let cwdData = (fm.currentDirectoryPath as NSString).appendingPathComponent("data")
    if fm.fileExists(atPath: cwdData) {
        return cwdData
    }

    let execDir = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent()
    let candidates = [
        execDir.appendingPathComponent("data").path,
        execDir.deletingLastPathComponent().appendingPathComponent("Resources/data").path,
        execDir.deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("data").path,
    ]
    for path in candidates where fm.fileExists(atPath: path) {
        return path
    }

    return cwdData
}

@MainActor
private func bootTigerIME() {
    let dataDir = resolveDataDirectory()
    do {
        let engine = try TigerEngineBridge(dataDir: dataDir)
        TigerEngineRuntime.shared.engine = engine
        if let stats = try? engine.getStats() {
            fputs(
                "[tiger-mixed-ime] Loaded engine from \(dataDir) (chars=\(stats.tigerCharCount), en=\(stats.enWordCount), phrases=\(stats.zhPhraseCount))\n",
                stderr
            )
        }
    } catch {
        fputs("[tiger-mixed-ime] Engine init error: \(error.localizedDescription)\n", stderr)
    }

    let connectionName = (Bundle.main.infoDictionary?["InputMethodConnectionName"] as? String)
        ?? "tiger-mixed-ime_Connection"
    let bundleId = Bundle.main.bundleIdentifier
        ?? "io.github.tiger-mixed-ime.inputmethod"

    // Keep IMKServer alive for the lifetime of the input method process.
    let server = IMKServer(name: connectionName, bundleIdentifier: bundleId)
    withExtendedLifetime(server) {
        NSApplication.shared.run()
    }
}

MainActor.assumeIsolated {
    bootTigerIME()
}
