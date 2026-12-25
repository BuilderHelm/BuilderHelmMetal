import Foundation
import MetalRuntime
import Testing
@testable import BuilderHelmMetal

/// The parts of the Cohere engine that run on the CPU.
@Suite("Cohere input and output")
struct CohereInputTests {
    @Test("each convolution halves the frames, rounding up", arguments: [(1, 1), (8, 1), (9, 2), (1002, 126), (3500, 438)])
    func encoderFrames(features: Int, frames: Int) {
        #expect(CohereEncoder.frames(forFeatureFrames: features) == frames)
    }

    @Test("features have one normalized row per 10 ms")
    func featureNormalization() {
        var random = SystemRandomNumberGenerator()
        let samples = (0..<16_079).map { _ in Float.random(in: -0.5...0.5, using: &random) }
        let features = CohereAudioFeatures(maximumSamples: 16_079).extract(samples)
        #expect(features.count == 100 * CohereAudioFeatures.melBins)
        for bin in [0, 60, 127] {
            let values = stride(from: bin, to: features.count, by: CohereAudioFeatures.melBins).map { features[$0] }
            let mean = values.reduce(0, +) / 100
            let variance = values.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / 99
            #expect(abs(mean) < 1e-3)
            #expect(abs(variance - 1) < 1e-2)
        }
    }

    @Test("silence and very short audio give finite features", arguments: [0, 1, 159, 160, 320, 16_000])
    func silence(count: Int) {
        let features = CohereAudioFeatures(maximumSamples: 16_079).extract([Float](repeating: 0, count: count))
        #expect(features.count == count / 160 * CohereAudioFeatures.melBins)
        #expect(!features.contains { !$0.isFinite })
    }

    private func makeTokenizer() throws -> CohereTokenizer {
        let file = FileManager.default.temporaryDirectory.appending(path: "\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: file) }
        let contents = """
            {"added_tokens": [
              {"id": 0, "content": "<|startofcontext|>", "special": true},
              {"id": 1, "content": "<|startoftranscript|>", "special": true},
              {"id": 2, "content": "<|pnc|>", "special": true},
              {"id": 3, "content": "<|verbatim|>", "special": true},
              {"id": 4, "content": "<|clean|>", "special": true},
              {"id": 5, "content": "<|en|>", "special": true},
              {"id": 6, "content": "<|unklang|>", "special": true}],
             "model": {"vocab": {"\u{2581}": 7, "\u{2581}Hello": 8, "\u{2581}caf": 9, "<0xC3>": 10, "<0xA9>": 11}}}
            """
        try Data(contents.utf8).write(to: file)
        return try CohereTokenizer(file: file, vocabularySize: 12, start: 7)
    }

    @Test("prompts name the style and language")
    func prompts() throws {
        let tokenizer = try makeTokenizer()
        #expect(try tokenizer.prompt(language: "en", isVerbatim: true) == [7, 0, 1, 2, 3, 5])
        #expect(try tokenizer.prompt(language: nil, isVerbatim: false) == [7, 0, 1, 2, 4, 6])
        #expect(throws: MetalRuntimeError.self) { try tokenizer.prompt(language: "xx", isVerbatim: true) }
    }

    @Test("text joins byte tokens and skips special and unknown ones")
    func decoding() throws {
        let tokenizer = try makeTokenizer()
        #expect(tokenizer.text(for: [7, 8, 9, 10, 11, 0, 99, -1]) == "Hello café")
        #expect(tokenizer.text(for: []) == "")
    }
}
