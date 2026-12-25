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

    private static let limit = CohereLongAudio.maximumSamples

    @Test("audio up to the limit stays in one part", arguments: [0, 1, 480_001, limit])
    func shortAudio(count: Int) {
        #expect(CohereLongAudio.split([Float](repeating: 0.5, count: count)) == [0..<count])
    }

    @Test("long audio is split at the quietest point of the last five seconds")
    func splitting() {
        var samples = [Float](repeating: 0.5, count: 95 * 16_000)
        // Quieter, but too early to be used.
        for index in 16_000..<32_000 { samples[index] = 0 }
        let quiet = [31 * 16_000 + 3200, (31 + 33) * 16_000 + 3200]
        for start in quiet { for index in start..<start + 1600 { samples[index] = 0.01 } }
        #expect(CohereLongAudio.split(samples) == [0..<quiet[0], quiet[0]..<quiet[1], quiet[1]..<samples.count])
    }

    @Test("no part is too long, and the last one isn't too short", arguments: [1, 1600, 31_999, 32_000, 40_000, 560_001])
    func partLengths(excess: Int) {
        var random = SystemRandomNumberGenerator()
        // Quietest at the very end, which must not tempt it into a tiny last part.
        let count = Self.limit + excess
        let samples = (0..<count).map { Float.random(in: -1...1, using: &random) * (1 - Float($0) / Float(count)) }
        let parts = CohereLongAudio.split(samples)
        #expect(parts.first?.lowerBound == 0 && parts.last?.upperBound == count)
        #expect(zip(parts, parts.dropFirst()).allSatisfy { $0.upperBound == $1.lowerBound })
        #expect(parts.allSatisfy { $0.count <= Self.limit && $0.count >= 32_000 })
    }

    @Test("a stuck clip is divided at a quiet place near its middle")
    func middle() {
        var samples = [Float](repeating: 0.5, count: 6 * 16_000)
        for index in 0..<16_000 { samples[index] = 0 }
        for index in 40_000..<41_600 { samples[index] = 0.01 }
        #expect(CohereLongAudio.middle(of: samples) == 40_000)
        #expect(CohereLongAudio.middle(of: [Float](repeating: 0, count: 63_999)) == nil)
    }

    private static let sentence = (100..<140).map(Int32.init)

    @Test("a repetition that is too fast to be spoken means that the model is stuck")
    func stuck() throws {
        // Ten seconds hold at most 100 tokens.
        let fast = try #require(
            CohereRepetition(transcript: Self.sentence + [Int32](repeating: 7, count: 100), samples: 160_000))
        #expect(fast.start == 40 && fast.period == 1)
        let phrase = try #require(
            CohereRepetition(transcript: (0..<50).flatMap { _ in [1, 2, 3, 2] as [Int32] }, samples: 160_000))
        #expect(phrase.start == 0 && phrase.period == 4)
        // The same tokens in an order that never repeats: the differences of the Thue-Morse sequence.
        let irregular = (0..<200).map { Int32($0.nonzeroBitCount % 2) }
        let differences = zip(irregular.dropFirst(), irregular).map { 8 + $0 - $1 }
        let repetition = try #require(CohereRepetition(transcript: Self.sentence + differences, samples: 160_000))
        #expect(repetition.start == 40 && repetition.period == 3)
    }

    @Test("ordinary text and repetitions that can be spoken are left alone")
    func notStuck() {
        #expect(CohereRepetition(transcript: Self.sentence + Self.sentence, samples: 16_000) == nil)
        #expect(CohereRepetition(transcript: Self.sentence + [Int32](repeating: 7, count: 99), samples: 160_000) == nil)
        #expect(CohereRepetition(transcript: [Int32](repeating: 7, count: 31), samples: 16_000) == nil)
        #expect(CohereRepetition(transcript: [Int32](repeating: 7, count: 200) + Self.sentence, samples: 160_000) == nil)
        #expect(CohereRepetition(transcript: [], samples: 0) == nil)
    }

    @Test("parts are joined as the language is written")
    func joining() {
        #expect(CohereLongAudio.join(["One.", "", "Two."], language: "en") == "One. Two.")
        #expect(CohereLongAudio.join(["One.", "Two."], language: nil) == "One. Two.")
        #expect(CohereLongAudio.join(["今日は。", "Swiftです。"], language: "ja") == "今日は。Swiftです。")
        #expect(CohereLongAudio.join(["今日は晴れです。", "明日はTokyoへ。"], language: nil) == "今日は晴れです。明日はTokyoへ。")
        #expect(CohereLongAudio.join(["안녕하세요.", "반갑습니다."], language: nil) == "안녕하세요. 반갑습니다.")
        #expect(CohereLongAudio.join(["", ""], language: nil) == "")
    }
}
