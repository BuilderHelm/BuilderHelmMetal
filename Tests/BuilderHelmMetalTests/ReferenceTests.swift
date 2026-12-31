import Foundation
import MetalRuntime
import Testing
@testable import BuilderHelmMetal

private struct Reference: Decodable, Sendable {
    struct Transcript: Decodable, Sendable {
        let tokens: [Int32]
        /// Where the official model found two tokens equally likely, so that rounding decides.
        let ties: [Int]

        /// Whether the tokens are the same, or differ only from a tie on.
        func matches(_ actual: some Collection<Int32>) -> Bool {
            let difference = zip(tokens, actual).enumerated().first { $1.0 != $1.1 }?.offset
            guard let difference else { return tokens.count == actual.count }
            return ties.contains(difference)
        }
    }
    struct Clip: Decodable, Sendable {
        let clip: String
        let language: String
        let promptTokens: [Int32]
        let tokens: [Int32]
        let text: String
        let clean: Transcript
        /// Verbatim, with the language left to the model.
        let detected: Transcript
        let detailed: Bool
    }
    /// Several clips joined into one recording that is too long for the model.
    struct Recording: Decodable, Sendable {
        let name: String
        let clips: [String]
        let language: String?
        let partLengths: [Int]
        let parts: [Transcript]
        let text: String
    }
    let clips: [Clip]
    let recordings: [Recording]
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
                try engine.decoder.recordMemory(in: $0, encoderOutput: try #require(output), isVerbatim: true)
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
            let result = try engine.transcribe(
                try AudioFile.read(LocalModels.audio(model, clip.clip)), language: clip.language, isVerbatim: true, addsDither: false)
            #expect(result.tokens == clip.tokens, "\(clip.clip): \(result.text)")
            #expect(result.text == clip.text, "\(clip.clip)")
        }
    }

    @Test("clean mode and language detection give the official tokens", arguments: LocalModels.available)
    func modes(model: String) throws {
        let context = try #require(sharedContext)
        let reference = try TensorArchive<Reference>(
            folder: LocalModels.reference(model), device: context.device)
        let engine = try CohereEngine(modelFolder: LocalModels.converted(model, "float16"), context: context)
        for clip in reference.metadata.clips {
            let samples = try AudioFile.read(LocalModels.audio(model, clip.clip))
            let clean = try engine.transcribe(samples, language: clip.language, isVerbatim: false, addsDither: false)
            #expect(clip.clean.matches(clean.tokens), "\(clip.clip), clean: \(clean.text)")
            let detected = try engine.transcribe(samples, language: nil, isVerbatim: true, addsDither: false)
            #expect(clip.detected.matches(detected.tokens), "\(clip.clip), detected: \(detected.text)")
        }
    }

    @Test("long recordings are split and joined as in the official implementation", arguments: LocalModels.available)
    func recordings(model: String) throws {
        let context = try #require(sharedContext)
        let reference = try TensorArchive<Reference>(
            folder: LocalModels.reference(model), device: context.device)
        let engine = try CohereEngine(modelFolder: LocalModels.converted(model, "float16"), context: context)
        for recording in reference.metadata.recordings {
            let samples = try recording.clips.flatMap { try AudioFile.read(LocalModels.audio(model, $0)) }
            #expect(CohereLongAudio.split(samples).map(\.count) == recording.partLengths, "\(recording.name)")
            let result = try engine.transcribe(
                samples, language: recording.language, isVerbatim: true, addsDither: false)
            let end = engine.description.architecture.tokens.end
            let parts = result.tokens.split(separator: end).map { $0 + [end] }
            try #require(parts.count == recording.parts.count)
            for (index, part) in recording.parts.enumerated() {
                #expect(part.matches(parts[index]), "\(recording.name), part \(index)")
            }
            let texts = recording.parts.map { engine.tokenizer.text(for: $0.tokens) }
            #expect(CohereLongAudio.join(texts, language: recording.language) == recording.text, "\(recording.name)")
        }
    }

    @Test("a word that is said 44 times doesn't get the model stuck", arguments: LocalModels.available)
    func repetition(model: String) throws {
        let engine = try CohereEngine(
            modelFolder: LocalModels.converted(model, "float16"), context: try #require(sharedContext))
        let word = try AudioFile.read(LocalModels.audio(model, "es_419-1664__row_000265"))[34_919..<43_477]
        let samples = [[Float]](repeating: Array(word), count: 44).flatMap { $0 }
        // A stuck model writes about 500 tokens. Nobody says more than ten per second.
        let result = try engine.transcribe(samples, language: "es", isVerbatim: true)
        #expect((44...235).contains(result.tokens.count), "\(result.text)")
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
