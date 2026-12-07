// swift-tools-version: 6.0
import Foundation
import PackageDescription

let packageDir = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
let repoRoot = packageDir.deletingLastPathComponent().deletingLastPathComponent()
let rustReleaseDir = repoRoot.appendingPathComponent("target/release").path

let package = Package(
    name: "tiger-mixed-ime",
    platforms: [
        .macOS(.v14),
    ],
    products: [
        .executable(
            name: "tiger-mixed-ime",
            targets: ["TigerIME"]
        ),
    ],
    targets: [
        .target(
            name: "CTigerFFI",
            path: "Sources/CTigerFFI",
            publicHeadersPath: "include"
        ),
        .executableTarget(
            name: "TigerIME",
            dependencies: ["CTigerFFI"],
            path: "Sources/TigerIME",
            swiftSettings: [
                .swiftLanguageMode(.v5),
            ],
            linkerSettings: [
                .unsafeFlags(["\(rustReleaseDir)/libtiger_ffi.a"]),
                .linkedLibrary("sqlite3"),
                .linkedFramework("Cocoa"),
                .linkedFramework("InputMethodKit"),
                .linkedFramework("Carbon"),
            ]
        ),
    ]
)
