// swift-tools-version: 6.0
import PackageDescription

let packageFile = #filePath
let packageDir = packageFile.split(separator: "/", omittingEmptySubsequences: false).dropLast()
let repoRoot = "/" + packageDir.dropLast(2).joined(separator: "/")
let rustReleaseDir = "\(repoRoot)/target/release"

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
