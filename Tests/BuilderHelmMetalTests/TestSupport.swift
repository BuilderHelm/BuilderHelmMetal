import Foundation
import MetalRuntime

let sharedContext = try? MetalContext()

/// The model folders these tests need, created by the scripts in Tools/. Git ignores them.
enum LocalModels {
    static let folder = URL(filePath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        .appending(path: "Models")

    static let available = ["cohere-transcribe-2.0-nano", "cohere-transcribe-2.0"].filter { model in
        [converted(model, "float16"), reference(model)].allSatisfy {
            FileManager.default.fileExists(atPath: $0.appending(path: "manifest.json").path)
        }
    }

    static func converted(_ model: String, _ precision: String) -> URL {
        folder.appending(path: "converted/\(model)-\(precision)")
    }

    static func audio(_ model: String, _ clip: String) -> URL {
        folder.appending(path: "source/\(model)/tests/audio/\(clip).wav")
    }

    static func reference(_ model: String) -> URL { folder.appending(path: "reference/\(model)") }
}
