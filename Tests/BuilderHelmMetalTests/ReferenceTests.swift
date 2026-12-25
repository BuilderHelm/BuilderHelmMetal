import Foundation
import MetalRuntime
import Testing
@testable import BuilderHelmMetal

private let sharedContext = try? MetalContext()

/// The model folders these tests need, created by the scripts in Tools/. Git ignores them.
private enum LocalModels {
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

    static func reference(_ model: String) -> URL { folder.appending(path: "reference/\(model)") }
}

private struct Reference: Decodable, Sendable {
    struct Clip: Decodable, Sendable {
        let clip: String
        let language: String
        let promptTokens: [Int32]
        let tokens: [Int32]
        let text: String
        let detailed: Bool
    }
    let clips: [Clip]
}

/// Compares the engine with what Cohere's official implementation computes for the same audio.
@Suite(
    "Reference outputs", .serialized,
    .enabled(if: sharedContext != nil, "needs a GPU with Metal 4"),
    .enabled(if: !LocalModels.available.isEmpty, "needs models converted with Tools/"))
struct ReferenceTests {
    /// One frame of each clip carries values tens of thousands of times larger than the rest, and
    /// rounding moves them. The official implementation itself is off by up to 4.6% in float16.
    private static let encoderLimit = 4e-2

    @Test("every stage matches the official implementation", arguments: LocalModels.available)
    func stages(model: String) throws {
        let context = try #require(sharedContext)
        let reference = try TensorArchive<Reference>(
            folder: LocalModels.reference(model), device: context.device)
        let engine = try CohereEngine(modelFolder: LocalModels.converted(model, "float16"), context: context)

        for clip in reference.metadata.clips where clip.detailed {
            func check(_ name: String, _ actual: Tensor, limit: Double) throws {
                let expected = try reference.tensor("\(clip.clip)/\(name)")
                try #require(actual.shape == expected.shape)
                let error = relativeError(actual.values(), expected.values())
                #expect(error < limit, "\(clip.clip) \(name)")
                if ProcessInfo.processInfo.environment["SHOW_ERRORS"] != nil { print(model, clip.clip, name, error) }
            }

            let samples: [Float] = try reference.tensor("\(clip.clip)/audio").values()
            let features = try #require(try engine.makeFeatures(samples, addsDither: false))
            try check("features", features, limit: 1e-3)

            var frames = 0
            try context.run("subsampling") {
                frames = try engine.encoder.recordSubsampling(in: $0, features: features)
            }
            try check("subsampling", engine.encoder.state(frames: frames), limit: 2e-3)
            for layer in 0..<engine.encoder.layerCount {
                try context.run("layer") { try engine.encoder.recordLayer(layer, in: $0, frames: frames) }
                try check("encoder.layers.\(layer)", engine.encoder.state(frames: frames), limit: Self.encoderLimit)
            }
            var output: Tensor?
            try context.run("output") { output = try engine.encoder.recordOutput(in: $0, frames: frames) }
            try check("encoder.output", try #require(output), limit: Self.encoderLimit)

            // Give the decoder the official transcript at once, so one wrong token can't affect the next.
            let tokens: [Int32] = try reference.tensor("\(clip.clip)/tokens").values()
            #expect(tokens == clip.promptTokens + clip.tokens)
            let vocabularySize = engine.description.architecture.decoder.vocabularySize
            let logits = try context.makeTensor(shape: [tokens.count, vocabularySize], elementType: .float16)
            let input = try context.makeTensor(shape: [tokens.count], elementType: .int32, values: tokens)
            try context.run("decoder") {
                try engine.decoder.recordMemory(in: $0, encoderOutput: try #require(output))
                let hidden = try engine.decoder.record(in: $0, tokens: input, position: 0)
                try engine.decoder.recordLogits(in: $0, input: hidden, output: logits)
            }
            try check("logits", logits, limit: 1e-2)
        }
    }

    @Test("transcribes every published clip with the official tokens", arguments: LocalModels.available)
    func transcripts(model: String) throws {
        let context = try #require(sharedContext)
        let reference = try TensorArchive<Reference>(
            folder: LocalModels.reference(model), device: context.device)
        let engine = try CohereEngine(modelFolder: LocalModels.converted(model, "float16"), context: context)
        for clip in reference.metadata.clips {
            let audio = LocalModels.folder.appending(path: "source/\(model)/tests/audio/\(clip.clip).wav")
            let result = try engine.transcribe(
                try AudioFile.read(audio), language: clip.language, isVerbatim: true, addsDither: false)
            #expect(result.tokens == clip.tokens, "\(clip.clip): \(result.text)")
            #expect(result.text == clip.text, "\(clip.clip)")
        }
    }

    @Test("silence gives an empty transcript", arguments: LocalModels.available)
    func silence(model: String) throws {
        let engine = try CohereEngine(
            modelFolder: LocalModels.converted(model, "float16"), context: try #require(sharedContext))
        for seconds in [2, 10, 30] {
            let silence = [Float](repeating: 0, count: seconds * CohereEngine.sampleRate)
            #expect(try engine.transcribe(silence, language: "en", isVerbatim: true).text == "", "\(seconds) seconds")
        }
    }
}

/// The size of the difference relative to the size of the expected values.
private func relativeError(_ actual: [Float16], _ expected: [Float]) -> Double {
    var difference = 0.0, size = 0.0
    for (actual, expected) in zip(actual, expected) {
        difference += (Double(actual) - Double(expected)) * (Double(actual) - Double(expected))
        size += Double(expected) * Double(expected)
    }
    return (difference / size).squareRoot()
}
