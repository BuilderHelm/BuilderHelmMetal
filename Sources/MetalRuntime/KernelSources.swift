import Foundation

/// Finds the package's kernel sources, which Swift Package Manager puts in a resource bundle.
///
/// This replaces `Bundle.module`. In a Mac app, the version of it that Xcode 26 generates looks in
/// the app's root folder and in the folder where the app was built, but not in
/// `Contents/Resources`, where resources belong. If it finds nothing, it ends the process.
package enum KernelSources {
    private final class Marker {}

    package static let bundleName = "BuilderHelmMetal_MetalRuntime.bundle"

    /// The folders that can hold the resource bundle, in the order to try them.
    package static var searchFolders: [URL] {
        searchFolders(main: .main, code: Bundle(for: Marker.self))
    }

    /// - Parameters:
    ///   - main: The app or tool that is running.
    ///   - code: The bundle this code is linked into.
    package static func searchFolders(main: Bundle, code: Bundle) -> [URL] {
        [
            // An app, including tools inside it.
            main.resourceURL,
            // A framework.
            code.resourceURL,
            // A command-line tool.
            main.bundleURL,
            // Tests, which have the resource bundle beside their own. An app must not look beside
            // itself: files there aren't covered by its signature.
            code.bundleURL.pathExtension == "xctest" ? code.bundleURL.deletingLastPathComponent() : nil,
        ].compactMap { $0 }
    }

    /// The location of `Kernels/<file>.metal`, or nil if no folder holds it.
    package static func url(file: String, in folders: [URL] = searchFolders) -> URL? {
        for folder in folders {
            // `Bundle` reads both layouts: with and without `Contents/Resources`.
            guard let bundle = Bundle(url: folder.appendingPathComponent(bundleName, isDirectory: true)),
                  let url = bundle.url(forResource: file, withExtension: "metal", subdirectory: "Kernels")
            else { continue }
            return url
        }
        return nil
    }
}
