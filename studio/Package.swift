// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "Qwen4MetalStudio",
    platforms: [
        .macOS(.v15)
    ],
    products: [
        .executable(
            name: "Qwen4MetalStudio",
            targets: ["Qwen4MetalStudio"]
        )
    ],
    targets: [
        .executableTarget(
            name: "Qwen4MetalStudio",
            swiftSettings: [
                .swiftLanguageMode(.v6)
            ]
        ),
        .testTarget(
            name: "Qwen4MetalStudioTests",
            dependencies: ["Qwen4MetalStudio"],
            swiftSettings: [
                .swiftLanguageMode(.v6)
            ]
        )
    ]
)
