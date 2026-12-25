import Accelerate
import Dispatch
import Foundation
import MetalRuntime

/// Speech recognition in 14 languages with Cohere Transcribe 2, on the GPU.
///
/// ```swift
/// let recognizer = try await CohereTranscribe(modelFolder: folder)
/// try await recognizer.prepare()  // when recording starts
/// let transcript = try await recognizer.transcribe(samples, language: .english, style: .clean)
/// ```
///
/// Transcriptions run one at a time, in the order they were requested. Cancel the task that waits
/// for a transcription to stop it.
public final class CohereTranscribe: @unchecked Sendable {
    // Unchecked: `engine` and `readiness` are used only on `queue`.

    /// The languages the model was trained on, with their ISO 639-1 codes.
    public enum Language: String, CaseIterable, Sendable {
        case arabic = "ar"
        case chinese = "zh"
        case dutch = "nl"
        case english = "en"
        case french = "fr"
        case german = "de"
        case greek = "el"
        case italian = "it"
        case japanese = "ja"
        case korean = "ko"
        case polish = "pl"
        case portuguese = "pt"
        case spanish = "es"
        case vietnamese = "vi"
    }

    public enum Style: Sendable {
        /// Everything as spoken, with fillers such as "uh" and repeated words.
        case verbatim
        /// Without fillers and repetitions, as suits dictation.
        case clean
    }

    public struct Transcript: Equatable, Sendable {
        /// Empty if the audio holds no speech.
        public let text: String
        /// How long the transcription took, without the time it waited for earlier ones.
        public let processingTime: Duration
    }

    /// The sample rate `transcribe` expects.
    public static let sampleRate = CohereEngine.sampleRate

    /// How long the model stays ready after `prepare()`, in seconds.
    private static let readyTime = 300
    private static let warmUpSamples = [Float](repeating: 0, count: sampleRate)

    private let engine: CohereEngine
    private let queue: DispatchQueue
    /// Touches the weights every second, so that macOS keeps them mapped to the GPU.
    private var readiness: (any DispatchSourceTimer)?

    /// Opens a converted model. See Documentation/WeightFormat.md.
    ///
    /// This reads little of the model. The first transcription, or `prepare()`, loads the rest.
    public init(modelFolder: URL) async throws {
        queue = DispatchQueue(
            label: "BuilderHelmMetal.CohereTranscribe", qos: .userInitiated, autoreleaseFrequency: .workItem)
        engine = try await queue.run { _ in
            try Self.publicErrors { try CohereEngine(modelFolder: modelFolder, context: try MetalContext()) }
        }
    }

    deinit { readiness?.cancel() }

    /// Gets ready to transcribe soon. Call this when a recording starts.
    ///
    /// Without it, the first transcription after a pause takes longer: 45 ms on an M5 with
    /// Cohere Transcribe 2.0, or seconds if macOS has to read the model from disk. The model stays
    /// ready until the next transcription ends, or for five minutes.
    public func prepare() async throws {
        try await queue.run { [self] signal in
            try Self.publicErrors {
                _ = try engine.transcribe(
                    Self.warmUpSamples, language: nil, isVerbatim: true, checkCancellation: signal.check)
            }
            stayReady()
        }
    }

    /// Transcribes audio of any length.
    ///
    /// Audio of more than 35 seconds is split at quiet points. Audio of less than 0.2 seconds gives
    /// an empty transcript.
    ///
    /// - Parameters:
    ///   - samples: 16 kHz mono audio, between -1 and 1.
    ///   - language: The spoken language, or nil to let the model detect it. Pass the language if
    ///     you know it, above all for clips of less than four seconds.
    public func transcribe(
        _ samples: [Float], language: Language? = nil, style: Style = .verbatim
    ) async throws -> Transcript {
        try await queue.run { [self] signal in
            defer { stopStayingReady() }
            guard samples.isEmpty || vDSP.sumOfSquares(samples).isFinite else {
                throw CohereTranscribeError.invalidAudio
            }
            let started = ContinuousClock.now
            let result = try Self.publicErrors {
                try engine.transcribe(
                    samples, language: language?.rawValue, isVerbatim: style == .verbatim,
                    checkCancellation: signal.check)
            }
            return Transcript(text: result.text, processingTime: .now - started)
        }
    }

    private func stayReady() {
        stopStayingReady()
        let timer = DispatchSource.makeTimerSource(queue: queue)
        var remaining = Self.readyTime
        timer.setEventHandler { [weak self] in
            remaining -= 1
            guard let self, remaining > 0, (try? engine.wake()) != nil else { return timer.cancel() }
        }
        timer.schedule(deadline: .now() + 1, repeating: 1, leeway: .milliseconds(100))
        timer.resume()
        readiness = timer
    }

    private func stopStayingReady() {
        readiness?.cancel()
        readiness = nil
    }

    private static func publicErrors<Value>(_ work: () throws -> sending Value) throws -> sending Value {
        do {
            return try work()
        } catch let error as MetalRuntimeError {
            throw CohereTranscribeError(error)
        }
    }
}

/// Why a model couldn't be opened or used.
public enum CohereTranscribeError: Error, Equatable {
    /// This Mac can't run the engine. See `MetalSupport`.
    case unsupportedMac
    /// The model folder is incomplete, damaged or in an unknown format.
    case invalidModel(String)
    /// The audio contains values that aren't numbers.
    case invalidAudio
    case failed(String)
}

extension CohereTranscribeError: LocalizedError {
    public var errorDescription: String? {
        switch self {
        case .unsupportedMac: "The Metal engine needs a Mac with Metal 4 and macOS 26 or later."
        case .invalidModel(let message): "The model can't be used. \(message)"
        case .invalidAudio: "The audio contains values that aren't numbers."
        case .failed(let message): message
        }
    }

    fileprivate init(_ error: MetalRuntimeError) {
        let message = error.localizedDescription
        self = switch error {
        case .noDevice, .requiresMacOS26, .unsupportedGPU: .unsupportedMac
        case .invalidArchive, .checksumMismatch, .missingTensor: .invalidModel(message)
        default: .failed(message)
        }
    }
}
