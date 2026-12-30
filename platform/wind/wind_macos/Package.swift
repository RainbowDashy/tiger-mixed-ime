// swift-tools-version:5.9
//
// WindInput macOS — SwiftPM 工程 (PR-A M1 + M2).
//
// 目标:
//   - WindInputKit   : 二进制协议 codec + UDS BridgeClient (Pure Swift, 跨 target 共享)
//   - WindInputApp   : IMKit 输入法主体, swift build 出来的二进制由 scripts/build_macos.sh
//                       打成 .app bundle (含 Info.plist + Resources), 系统通过 .app 加载
//
// 注: SwiftPM 自身不支持直接产出 .app bundle, build script 负责后处理.
import PackageDescription

let package = Package(
    name: "WindInput",
    platforms: [.macOS(.v13)],
    products: [
        .library(name: "WindInputKit", targets: ["WindInputKit"]),
        .executable(name: "wind-input-app", targets: ["WindInputApp"]),
    ],
    targets: [
        .target(
            name: "WindInputKit",
            path: "Sources/WindInputKit"
        ),
        .executableTarget(
            name: "WindInputApp",
            dependencies: ["WindInputKit"],
            path: "Sources/WindInputApp",
            // Info.plist / entitlements 不参与 swift build, 由 build_macos.sh
            // 在拼 .app bundle 时复制. exclude 避免 SwiftPM 把它们当成源文件.
            exclude: [
                "Resources/Info.plist",
                "Resources/WindInput.entitlements",
                "Resources/zh-Hans.lproj",
                "Resources/en.lproj",
                "Resources/menu_icon.pdf",
                "Resources/AppIcon.icns",
            ],
            linkerSettings: [
                .linkedFramework("InputMethodKit"),
                .linkedFramework("Cocoa"),
            ]
        ),
        .testTarget(
            name: "WindInputKitTests",
            dependencies: ["WindInputKit"],
            path: "Tests/WindInputKitTests"
        ),
    ]
)
