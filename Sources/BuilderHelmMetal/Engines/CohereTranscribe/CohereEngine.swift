import Foundation
import MetalRuntime

/// Runs one Cohere Transcribe 2 model. Not safe to use from several threads at once.
package final class CohereEngine {
    /// The spoken languages the models support, as ISO 639-1 codes.
    package static let languages: Set<String> = [
        "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
    ]
    package static let sampleRate = CohereAudioFeatures.sampleRate
    package static let maximumSamples = CohereEncoder.maximumFeatureFrames * CohereAudioFeatures.hopLength

    package struct Result: Sendable {
        package let text: String
        /// The tokens after the prompt, including the one that ends the transcript.
        package let tokens: [Int32]
        package let timing: Timing
    }

    /// Wall-clock time spent on each stage.
    package struct Timing: Sendable {
        package let features: Duration
        package let encoder: Duration
        package let decoder: Duration
        package var total: Duration { features + encoder + decoder }
    }

    let context: MetalContext
    let encoder: CohereEncoder
    let decoder: CohereDecoder
    let audioFeatures = CohereAudioFeatures(maximumSamples: maximumSamples)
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
        waker = try GPUWaker(context: context)
        featureMemory = try context.makeTensor(
            shape: [CohereEncoder.maximumFeatureFrames, CohereAudioFeatures.melBins], elementType: .float16)
        scores = try context.makeTensor(shape: [1, decoderShape.vocabularySize], elementType: .float16)
    }

    /// Transcribes up to 35 seconds of 16 kHz mono audio, with samples between -1 and 1.
    ///
    /// - Parameters:
    ///   - language: One of `languages`, or nil to let the model detect it.
    ///   - isVerbatim: Keeps fillers and repetitions. Otherwise the model leaves them out.
    package func transcribe(_ samples: [Float], language: String?, isVerbatim: Bool) throws -> Result {
        try transcribe(samples, language: language, isVerbatim: isVerbatim, addsDither: true)
    }

    func transcribe(_ samples: [Float], language: String?, isVerbatim: Bool, addsDither: Bool) throws -> Result {
        let clock = ContinuousClock()
        let started = clock.now
        guard samples.count <= Self.maximumSamples else {
            throw MetalRuntimeError.invalidShape("\(samples.count) samples, the limit is \(Self.maximumSamples)")
        }
        try waker.wake(context)
        let features = try makeFeatures(samples, addsDither: addsDither)
        let extracted = clock.now
        guard let features else {
            return Result(
                text: "", tokens: [], timing: Timing(features: extracted - started, encoder: .zero, decoder: .zero))
        }
        let prompt = try tokenizer.prompt(language: language, isVerbatim: isVerbatim)
        let encoding = try context.submit("encoder") { recorder in
            let output = try encoder.record(in: recorder, features: features)
            try decoder.recordMemory(in: recorder, encoderOutput: output)
        }
        var encoded = extracted
        let tokens = try generate(prompt: prompt) {
            try encoding.wait()
            encoded = clock.now
        }
        let text = tokenizer.text(for: tokens)
        return Result(
            text: text, tokens: tokens,
            timing: Timing(features: extracted - started, encoder: encoded - extracted, decoder: clock.now - encoded))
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
                try decoder.recordMemory(in: recorder, encoderOutput: output)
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
    /// - Parameter waitForEncoder: Called once the first steps are queued behind the encoder.
    private func generate(prompt: [Int32], waitForEncoder: () throws -> Void) throws -> [Int32] {
        // Allocated for each clip: steps left over from the previous clip may still be running.
        let sequence = try context.makeTensor(
            shape: [CohereDecoder.maximumTokens], elementType: .int32,
            values: prompt + [Int32](repeating: 0, count: CohereDecoder.maximumTokens - prompt.count))
        var steps: [PendingCommand] = []
        var submitted = 0

        /// Queues the step that writes token `prompt.count + submitted`.
        func submitStep() throws {
            let target = prompt.count + submitted
            guard target < CohereDecoder.maximumTokens else { return }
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
            try steps[tokens.count].wait()
            let token: [Int32] = try sequence.view([1], offset: prompt.count + tokens.count).values()
            tokens += token
            if token[0] == description.architecture.tokens.end { break }
            try submitStep()
        }
        return tokens
    }
}
