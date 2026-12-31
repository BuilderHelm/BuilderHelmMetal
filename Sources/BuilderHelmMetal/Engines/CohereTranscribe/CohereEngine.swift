import Foundation
import MetalRuntime

/// Runs one Cohere Transcribe 2 model. Not safe to use from several threads at once.
package final class CohereEngine {
    /// The spoken languages the models support, as ISO 639-1 codes.
    package static let languages: Set<String> = [
        "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
    ]
    package static let sampleRate = CohereAudioFeatures.sampleRate
    /// Shorter audio can't hold a word.
    private static let minimumSamples = sampleRate / 5

    package struct Result: Sendable {
        package let text: String
        /// The tokens after the prompt, including the one that ends the transcript. Long audio has
        /// several transcripts, one after the other.
        package let tokens: [Int32]
        package let timing: Timing
    }

    /// Wall-clock time spent on each stage.
    package struct Timing: Sendable {
        package fileprivate(set) var features = Duration.zero
        package fileprivate(set) var encoder = Duration.zero
        package fileprivate(set) var decoder = Duration.zero
        package var total: Duration { features + encoder + decoder }
    }

    /// What to ask of the model for one recording.
    private struct Request {
        let prompt: [Int32]
        let isVerbatim: Bool
    }

    let context: MetalContext
    let encoder: CohereEncoder
    let decoder: CohereDecoder
    let audioFeatures = CohereAudioFeatures(maximumSamples: CohereLongAudio.maximumSamples)
    let tokenizer: CohereTokenizer
    let description: CohereModelDescription
    private let waker: GPUWaker
    private let scores: Tensor
    /// Room for the features of the longest clip.
    private let featureMemory: Tensor

    /// Decoder steps handed to the GPU before the first of them finishes. The GPU then never waits
    /// for the CPU, at the cost of a few unneeded steps after the transcript ends.
    private static let stepsInFlight = 2

    /// Opens a converted model. See Documentation/WeightFormat.md.
    package init(modelFolder: URL, context: MetalContext) throws {
        let archive = try TensorArchive<CohereModelDescription>(folder: modelFolder, device: context.device)
        let weights = CohereWeights(archive: archive)
        let operations = try CohereOperations(context: context, weightTypes: weights.matrixTypes)
        let decoderShape = archive.metadata.architecture.decoder
        self.context = context
        description = archive.metadata
        encoder = try CohereEncoder(context: context, operations: operations, weights: weights)
        decoder = try CohereDecoder(
            context: context, operations: operations, weights: weights,
            encoderFrames: CohereEncoder.frames(forFeatureFrames: CohereEncoder.maximumFeatureFrames))
        tokenizer = try CohereTokenizer(
            file: modelFolder.appending(path: archive.metadata.tokenizer.file),
            vocabularySize: decoderShape.vocabularySize, start: archive.metadata.architecture.tokens.start)
        waker = try GPUWaker(context: context, weights: weights.tensor("encoder.outputNorm"))
        featureMemory = try context.makeTensor(
            shape: [CohereEncoder.maximumFeatureFrames, CohereAudioFeatures.melBins], elementType: .float16)
        scores = try context.makeTensor(shape: [1, decoderShape.vocabularySize], elementType: .float16)
    }

    /// Transcribes 16 kHz mono audio of any length, with samples between -1 and 1.
    ///
    /// - Parameters:
    ///   - language: One of `languages`, or nil to let the model detect it.
    ///   - isVerbatim: Keeps fillers and repetitions. Otherwise the model leaves them out.
    ///   - checkCancellation: Called before each part of the audio and each token. An error it throws ends the
    ///     transcription. The engine can be used again right away.
    package func transcribe(
        _ samples: [Float], language: String?, isVerbatim: Bool, checkCancellation: () throws -> Void = {}
    ) throws -> Result {
        try transcribe(
            samples, language: language, isVerbatim: isVerbatim, addsDither: true, checkCancellation: checkCancellation)
    }

    func transcribe(
        _ samples: [Float], language: String?, isVerbatim: Bool, addsDither: Bool,
        checkCancellation: () throws -> Void = {}
    ) throws -> Result {
        let request = Request(
            prompt: try tokenizer.prompt(language: language, isVerbatim: isVerbatim), isVerbatim: isVerbatim)
        var texts: [String] = [], tokens: [Int32] = [], timing = Timing()
        for part in CohereLongAudio.split(samples) {
            try checkCancellation()
            let clip = part.count == samples.count ? samples : Array(samples[part])
            guard try containsSpeech(clip, request: request, timing: &timing) else { continue }
            let transcripts = try transcribeAvoidingRepetition(
                clip, request: request, addsDither: addsDither, timing: &timing, checkCancellation: checkCancellation)
            tokens += transcripts.joined()
            texts += transcripts.map(tokenizer.text)
        }
        return Result(text: CohereLongAudio.join(texts, language: language), tokens: tokens, timing: timing)
    }

    /// Whether a very short clip is worth transcribing.
    ///
    /// The model invents words for short clips without speech, such as an accidental press of a
    /// key. With silence added it rarely does, but then it misses more of the real words. So the
    /// clip with silence only shows whether there is speech.
    private func containsSpeech(_ samples: [Float], request: Request, timing: inout Timing) throws -> Bool {
        guard samples.count >= Self.minimumSamples else { return false }
        guard samples.count < Self.sampleRate else { return true }
        let padded = samples + [Float](repeating: 0, count: Self.sampleRate - samples.count)
        // An empty transcript can start with a lone space, so one token isn't enough.
        let tokens = try transcribeClip(padded, request: request, addsDither: true, maximumTokens: 2, timing: &timing)
        return !tokenizer.text(for: tokens).isEmpty
    }

    /// Transcribes a clip in one piece, or in smaller ones where the model gets stuck.
    ///
    /// It loses its place when a word is repeated many times, for example. With less audio at once
    /// it usually keeps it.
    ///
    /// - Returns: The tokens of each piece.
    private func transcribeAvoidingRepetition(
        _ samples: [Float], request: Request, addsDither: Bool, timing: inout Timing,
        checkCancellation: () throws -> Void
    ) throws -> [[Int32]] {
        let tokens = try transcribeClip(
            samples, request: request, addsDither: addsDither, timing: &timing, checkCancellation: checkCancellation)
        let end = description.architecture.tokens.end
        guard tokens.last != end, let repetition = CohereRepetition(transcript: tokens, samples: samples.count) else {
            return [tokens]
        }
        guard let middle = CohereLongAudio.middle(of: samples) else {
            return [tokens.prefix(repetition.start + repetition.period) + [end]]
        }
        return try [samples[..<middle], samples[middle...]].flatMap { half in
            try transcribeAvoidingRepetition(
                Array(half), request: request, addsDither: addsDither, timing: &timing,
                checkCancellation: checkCancellation)
        }
    }

    /// Runs the model on up to 35 seconds of audio. Stops early when the model is stuck.
    private func transcribeClip(
        _ samples: [Float], request: Request, addsDither: Bool, maximumTokens: Int = CohereDecoder.maximumTokens,
        timing: inout Timing, checkCancellation: () throws -> Void = {}
    ) throws -> [Int32] {
        let clock = ContinuousClock()
        let started = clock.now
        try waker.wake(context)
        guard let features = try makeFeatures(samples, addsDither: addsDither) else { return [] }
        let extracted = clock.now
        let encoding = try context.submit("encoder") { recorder in
            let output = try encoder.record(in: recorder, features: features)
            try decoder.recordMemory(in: recorder, encoderOutput: output, isVerbatim: request.isVerbatim)
        }
        var encoded = extracted
        let tokens = try generate(
            prompt: request.prompt, maximumTokens: maximumTokens,
            isStuck: { CohereRepetition(transcript: $0, samples: samples.count) != nil },
            checkCancellation: checkCancellation
        ) {
            try encoding.wait()
            encoded = clock.now
        }
        timing.features += extracted - started
        timing.encoder += encoded - extracted
        timing.decoder += clock.now - encoded
        return tokens
    }

    /// Makes the GPU ready for a transcription that is about to start. See `GPUWaker`.
    package func wake() throws {
        try waker.wake(context)
    }

    /// GPU time per kernel.
    package struct Profile: Sendable {
        /// Encoding the clip and preparing the decoder's memory.
        package let encoder: [KernelTime]
        /// The first decoder step, which runs the whole prompt.
        package let prompt: [KernelTime]
        /// A decoder step in the middle of a transcript.
        package let step: [KernelTime]
    }

    /// Measures each stage. The step runs after `position` tokens.
    package func profile(_ samples: [Float], position: Int) throws -> Profile? {
        guard let features = try makeFeatures(samples) else { return nil }
        let prompt = try tokenizer.prompt(language: "en", isVerbatim: true)
        let tokens = try context.makeTensor(shape: [prompt.count], elementType: .int32, values: prompt)
        let chosen = try context.makeTensor(shape: [1], elementType: .int32, values: [Int32(0)])
        func step(_ tokens: Tensor, position: Int) throws -> [KernelTime] {
            try context.profile { try recordStep(in: $0, tokens: tokens, position: position, output: chosen) }
        }
        return Profile(
            encoder: try context.profile { recorder in
                let output = try encoder.record(in: recorder, features: features)
                try decoder.recordMemory(in: recorder, encoderOutput: output, isVerbatim: true)
            },
            prompt: try step(tokens, position: 0),
            step: try step(tokens.view([1]), position: position))
    }

    /// Runs `tokens` and writes the most likely token after them to `output`.
    private func recordStep(in recorder: CommandRecorder, tokens: Tensor, position: Int, output: Tensor) throws {
        let state = try decoder.record(in: recorder, tokens: tokens, position: position)
        let (rows, width) = (state.shape[0], state.shape[1])
        try decoder.recordChoice(
            in: recorder, input: state.view([1, width], offset: (rows - 1) * width), scores: scores, output: output)
    }

    /// The features as a tensor, or nil if the audio is shorter than one frame. The next call reuses its memory.
    func makeFeatures(_ samples: [Float], addsDither: Bool = true) throws -> Tensor? {
        let features = audioFeatures.extract(samples, addsDither: addsDither)
        guard !features.isEmpty else { return nil }
        let tensor = try featureMemory.view(
            [features.count / CohereAudioFeatures.melBins, CohereAudioFeatures.melBins])
        try tensor.store(features)
        return tensor
    }

    /// Picks the most likely token until the model ends the transcript.
    ///
    /// Each step reads its input token from `sequence`, where the step before it wrote it, so steps
    /// can be queued before the CPU knows any of the tokens.
    ///
    /// - Parameters:
    ///   - isStuck: Whether to stop after these tokens.
    ///   - waitForEncoder: Called once the first steps are queued behind the encoder.
    private func generate(
        prompt: [Int32], maximumTokens: Int, isStuck: ([Int32]) -> Bool, checkCancellation: () throws -> Void,
        waitForEncoder: () throws -> Void
    ) throws -> [Int32] {
        // Allocated for each clip: steps left over from the previous clip may still be running.
        let sequence = try context.makeTensor(
            shape: [CohereDecoder.maximumTokens], elementType: .int32,
            values: prompt + [Int32](repeating: 0, count: CohereDecoder.maximumTokens - prompt.count))
        var steps: [PendingCommand] = []
        var submitted = 0

        /// Queues the step that writes token `prompt.count + submitted`.
        func submitStep() throws {
            let target = prompt.count + submitted
            guard submitted < maximumTokens, target < CohereDecoder.maximumTokens else { return }
            let rows = submitted == 0 ? prompt.count : 1
            steps.append(try context.submit("decoder") { recorder in
                try recordStep(
                    in: recorder, tokens: sequence.view([rows], offset: target - rows), position: target - rows,
                    output: sequence.view([1], offset: target))
            })
            submitted += 1
        }

        for _ in 0..<Self.stepsInFlight { try submitStep() }
        try waitForEncoder()
        var tokens: [Int32] = []
        while tokens.count < steps.count {
            try checkCancellation()
            try steps[tokens.count].wait()
            let token: [Int32] = try sequence.view([1], offset: prompt.count + tokens.count).values()
            tokens += token
            if token[0] == description.architecture.tokens.end || isStuck(tokens) { break }
            try submitStep()
        }
        return tokens
    }
}
