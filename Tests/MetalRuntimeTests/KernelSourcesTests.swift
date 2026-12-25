import Foundation
import MetalRuntime
import Testing

/// These need no GPU, so they run on every CI machine.
@Suite("Kernel sources")
struct KernelSourcesTests {
    @Test("finds every kernel source", arguments: [
        "Attention", "Convolution", "Layers", "MatrixMultiply", "TokenChoice", "VectorMultiply", "Wake",
    ])
    func findsSources(file: String) {
        #expect(KernelSources.url(file: file) != nil)
    }

    @Test("looks in an app's Contents/Resources first, and never outside the app")
    func searchesInsideApps() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString)/Example.app")
        defer { try? FileManager.default.removeItem(at: url.deletingLastPathComponent()) }
        try FileManager.default.createDirectory(
            at: url.appendingPathComponent("Contents/Resources"), withIntermediateDirectories: true)
        let app = try #require(Bundle(url: url))

        let folders = KernelSources.searchFolders(main: app, code: app).map(\.standardizedFileURL.path)
        let root = app.bundleURL.standardizedFileURL.path
        #expect(folders.first == root + "/Contents/Resources")
        #expect(folders.allSatisfy { $0 == root || $0.hasPrefix(root + "/") })
    }

    // Swift versions differ in how they lay out the resource bundle.
    @Test("reads both bundle layouts", arguments: ["Kernels", "Contents/Resources/Kernels"])
    func readsLayouts(kernels: String) throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("kernels-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let sources = folder.appendingPathComponent("\(KernelSources.bundleName)/\(kernels)")
        try FileManager.default.createDirectory(at: sources, withIntermediateDirectories: true)
        try Data("kernel".utf8).write(to: sources.appendingPathComponent("Example.metal"))

        let empty = folder.appendingPathComponent("Empty")
        let url = try #require(KernelSources.url(file: "Example", in: [empty, folder]))
        #expect(try String(contentsOf: url, encoding: .utf8) == "kernel")
    }

    @Test("reports missing sources without ending the process")
    func missingSources() {
        #expect(KernelSources.url(file: "MatrixMultiply", in: []) == nil)
        #expect(KernelSources.url(file: "Nothing") == nil)
    }
}
