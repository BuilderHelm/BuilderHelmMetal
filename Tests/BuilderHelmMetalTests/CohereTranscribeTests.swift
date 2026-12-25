@testable import BuilderHelmMetal
import Foundation
import Testing

/// The public API, with whichever converted model is available.
@Suite(
    "Cohere Transcribe", .serialized,
    .enabled(if: sharedContext != nil, "needs a GPU with Metal 4"),
    .enabled(if: !LocalModels.available.isEmpty, "needs models converted with Tools/"))
struct CohereTranscribeTests {
    private let model = LocalModels.available.first ?? ""

    private func makeRecognizer() async throws -> CohereTranscribe {
        try await CohereTranscribe(modelFolder: LocalModels.converted(model, "float16"))
    }

    private func english() throws -> [Float] {
        try AudioFile.read(LocalModels.audio(model, "en_us-1671__row_000110"))
    }

    @Test("transcribes in both styles, before and after preparing")
    func transcribes() async throws {
        let recognizer = try await makeRecognizer(), samples = try english()
        let first = try await recognizer.transcribe(samples, language: .english)
        #expect(first.text.split(separator: " ").count > 10)
        #expect(first.processingTime > .zero)
        try await recognizer.prepare()
        #expect(try await recognizer.transcribe(samples, language: .english).text == first.text)
        #expect(try await !recognizer.transcribe(samples, style: .clean).text.isEmpty)
    }

    @Test("requests made at the same time don't disturb each other")
    func concurrentRequests() async throws {
        let recognizer = try await makeRecognizer(), samples = try english()
        let expected = try await recognizer.transcribe(samples).text
        let half = Array(samples[..<(samples.count / 2)])
        let expectedHalf = try await recognizer.transcribe(half).text
        try await withThrowingTaskGroup(of: (Bool, String).self) { group in
            for index in 0..<8 {
                group.addTask {
                    (index.isMultiple(of: 2), try await recognizer.transcribe(index.isMultiple(of: 2) ? samples : half).text)
                }
            }
            for try await (isWhole, text) in group { #expect(text == (isWhole ? expected : expectedHalf)) }
        }
    }

    @Test("cancelling stops a long transcription, and the next one is unaffected")
    func cancellation() async throws {
        let recognizer = try await makeRecognizer(), samples = try english()
        let expected = try await recognizer.transcribe(samples).text
        let recording = Array(repeatElement(samples, count: 200).joined())  // More than half an hour.
        let running = Task { try await recognizer.transcribe(recording) }
        let waiting = Task { try await recognizer.transcribe(recording) }
        try await Task.sleep(for: .milliseconds(200))
        running.cancel()
        waiting.cancel()
        let cancelled = ContinuousClock.now
        await #expect(throws: CancellationError.self) { try await running.value }
        await #expect(throws: CancellationError.self) { try await waiting.value }
        #expect(ContinuousClock.now - cancelled < .seconds(1))
        #expect(try await recognizer.transcribe(samples).text == expected)
    }

    @Test("audio without speech gives an empty transcript", arguments: [0, 100, 1600, 4800, 12_000, 16_000])
    func withoutSpeech(count: Int) async throws {
        let recognizer = try await makeRecognizer()
        var random = SystemRandomNumberGenerator()
        let noise = (0..<count).map { _ in Float.random(in: -0.001...0.001, using: &random) }
        #expect(try await recognizer.transcribe(noise).text == "")
    }

    /// The model alone invents words such as "Thank you." for about half of these.
    @Test("the quiet moment before someone speaks gives an empty transcript")
    func roomTone() async throws {
        let recognizer = try await makeRecognizer()
        let folder = LocalModels.audio(model, "clip").deletingLastPathComponent()
        let files = try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "wav" }
        #expect(!files.isEmpty)
        for file in files {
            let start = Array(try AudioFile.read(file).prefix(CohereTranscribe.sampleRate / 4))
            #expect(try await recognizer.transcribe(start).text == "", "\(file.lastPathComponent)")
        }
    }

    /// Japanese transcripts often start with a lone space, which must not count as an empty transcript.
    @Test("short pieces of speech are transcribed", arguments: [
        ("en_us-1671__row_000110", CohereTranscribe.Language.english), ("ja_jp-1744__row_000641", .japanese),
    ])
    func shortSpeech(clip: String, language: CohereTranscribe.Language) async throws {
        let recognizer = try await makeRecognizer()
        let samples = try AudioFile.read(LocalModels.audio(model, clip))
        for second in 2..<7 {  // Both clips have speech in all of these.
            let start = second * CohereTranscribe.sampleRate
            let piece = Array(samples[start..<start + CohereTranscribe.sampleRate * 3 / 4])
            #expect(try await !recognizer.transcribe(piece, language: language).text.isEmpty, "second \(second)")
        }
    }

    @Test("a transcription can stop at any token")
    func stopsBetweenTokens() throws {
        struct Stop: Error {}
        let engine = try CohereEngine(
            modelFolder: LocalModels.converted(model, "float16"), context: try #require(sharedContext))
        let samples = try english()
        let expected = try engine.transcribe(samples, language: "en", isVerbatim: true).tokens
        for limit in [1, 2, expected.count] {
            var checks = 0
            #expect(throws: Stop.self) {
                try engine.transcribe(samples, language: "en", isVerbatim: true) {
                    checks += 1
                    if checks > limit { throw Stop() }
                }
            }
            #expect(try engine.transcribe(samples, language: "en", isVerbatim: true).tokens == expected)
        }
    }

    @Test("rejects audio that isn't a number")
    func invalidAudio() async throws {
        let recognizer = try await makeRecognizer()
        for value in [Float.nan, .infinity] {
            var samples = try english()
            samples[5000] = value
            await #expect(throws: CohereTranscribeError.invalidAudio) { try await recognizer.transcribe(samples) }
        }
    }

    @Test("explains why a folder can't be used")
    func invalidFolder() async throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        do {
            _ = try await CohereTranscribe(modelFolder: folder)
            Issue.record("opened a folder that doesn't exist")
        } catch CohereTranscribeError.invalidModel(let message) {
            #expect(message.contains("manifest.json"))
        }
    }
}
