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
    private let logits: Tensor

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
        logits = try context.makeTensor(shape: [1, decoderShape.vocabularySize], elementType: .float16)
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
        let features = try makeFeatures(samples, addsDither: addsDither)
        let extracted = clock.now
        guard let features else {
            return Result(
                text: "", tokens: [], timing: Timing(features: extracted - started, encoder: .zero, decoder: .zero))
        }
        try context.run("encoder") { recorder in
            let output = try encoder.record(in: recorder, features: features)
            try decoder.recordMemory(in: recorder, encoderOutput: output)
        }
        let encoded = clock.now
        let tokens = try generate(prompt: tokenizer.prompt(language: language, isVerbatim: isVerbatim))
        let text = tokenizer.text(for: tokens)
        return Result(
            text: text, tokens: tokens,
            timing: Timing(features: extracted - started, encoder: encoded - extracted, decoder: clock.now - encoded))
    }

    /// The features as a tensor, or nil if the audio is shorter than one frame.
    func makeFeatures(_ samples: [Float], addsDither: Bool = true) throws -> Tensor? {
        let features = audioFeatures.extract(samples, addsDither: addsDither)
        guard !features.isEmpty else { return nil }
        return try context.makeTensor(
            shape: [features.count / CohereAudioFeatures.melBins, CohereAudioFeatures.melBins],
            elementType: .float16, values: features.map(Float16.init))
    }

    /// Picks the most likely token until the model ends the transcript.
    private func generate(prompt: [Int32]) throws -> [Int32] {
        var tokens: [Int32] = []
        var input = prompt
        var position = 0
        while position + input.count <= CohereDecoder.maximumTokens {
            let inputTensor = try context.makeTensor(shape: [input.count], elementType: .int32, values: input)
            try context.run("decoder") { recorder in
                let output = try decoder.record(in: recorder, tokens: inputTensor, position: position)
                let width = output.shape[1]
                let last = try output.view([1, width], offset: (input.count - 1) * width)
                try decoder.recordLogits(in: recorder, input: last, output: logits)
            }
            let token = mostLikelyToken()
            tokens.append(token)
            if token == description.architecture.tokens.end { break }
            position += input.count
            input = [token]
        }
        return tokens
    }

    private func mostLikelyToken() -> Int32 {
        let scores: [Float16] = logits.values()
        var best = 0
        for index in scores.indices where scores[index] > scores[best] { best = index }
        return Int32(best)
    }
}
