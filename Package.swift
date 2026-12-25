// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "BuilderHelmMetal",
    // The engines need macOS 26. The package still builds for macOS 15, so an app that
    // supports both can depend on it and check `MetalSupport` at run time.
    platforms: [.macOS(.v15)],
    products: [
        .library(name: "BuilderHelmMetal", targets: ["BuilderHelmMetal"]),
        .executable(name: "bhmetal", targets: ["bhmetal"]),
    ],
    targets: [
        // GPU layer shared by every engine. It knows nothing about any particular model.
        // Kernels ship as source: Metal's tensor operations can't be precompiled for macOS 15.
        .target(name: "MetalRuntime", resources: [.copy("Kernels")]),
        .target(name: "BuilderHelmMetal", dependencies: ["MetalRuntime"]),
        .executableTarget(name: "bhmetal", dependencies: ["BuilderHelmMetal", "MetalRuntime"]),
        .testTarget(name: "MetalRuntimeTests", dependencies: ["MetalRuntime"], resources: [.copy("Fixtures")]),
        .testTarget(name: "BuilderHelmMetalTests", dependencies: ["BuilderHelmMetal", "MetalRuntime"]),
    ]
)
