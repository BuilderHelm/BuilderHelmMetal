import Foundation
import MetalRuntime

/// What the converter records about a model in its manifest.
struct CohereModelDescription: Decodable, Sendable {
    struct Encoder: Decodable, Sendable {
        let layers: Int
        let width: Int
        let feedForwardWidth: Int
        let heads: Int
        let headWidth: Int
        let ropeTheta: Double
    }

    struct Decoder: Decodable, Sendable {
        let layers: Int
        let width: Int
        let feedForwardWidth: Int
        let heads: Int
        let keyValueHeads: Int
        let headWidth: Int
        let ropeTheta: Double
        let vocabularySize: Int
    }

    struct Tokens: Decodable, Sendable {
        let start: Int32
        let end: Int32
    }

    struct Architecture: Decodable, Sendable {
        let melBins: Int
        let subsamplingFactor: Int
        let subsamplingChannels: Int
        let normEpsilon: Float
        let encoder: Encoder
        let decoder: Decoder
        let tokens: Tokens
    }

    struct Tokenizer: Decodable, Sendable {
        let file: String
    }

    let model: String
    let precision: String
    let architecture: Architecture
    let tokenizer: Tokenizer
}

/// The GPU operations the encoder and decoder are built from.
struct CohereOperations: Sendable {
    let layers: LayerOperations
    let convolution: Convolution
    let attention: AttentionOperations
    let attentionScores: BatchedMultiply
    let attentionOutput: BatchedMultiply
    private let multiply: [ElementType: MatrixMultiply]

    init(context: MetalContext, weightTypes: Set<ElementType>) throws {
        layers = try LayerOperations(context: context)
        convolution = try Convolution(context: context)
        attention = try AttentionOperations(context: context)
        attentionScores = try BatchedMultiply(context: context, outputType: .float32)
        attentionOutput = try BatchedMultiply(context: context, outputType: .float16)
        multiply = try Dictionary(uniqueKeysWithValues: weightTypes.map {
            ($0, try MatrixMultiply(context: context, weightType: $0))
        })
    }

    /// `output = linear(input)`, or `output += factor * linear(input)`.
    func record(
        _ linear: Linear, in recorder: CommandRecorder, input: Tensor, output: Tensor, addingTo factor: Float? = nil
    ) throws {
        guard let multiply = multiply[linear.weight.elementType] else {
            throw MetalRuntimeError.invalidShape("no kernel for \(linear.weight.elementType) weights")
        }
        try multiply.record(
            in: recorder, input: input, weights: linear.weight, scales: linear.scale, bias: linear.bias,
            output: output, addingTo: factor)
    }
}

/// A weight matrix with its scales and, for most encoder layers, a bias.
struct Linear {
    let weight: Tensor
    let scale: Tensor
    let bias: Tensor?
}

/// Reads a model's tensors by name.
struct CohereWeights {
    let archive: TensorArchive<CohereModelDescription>

    func tensor(_ name: String) throws -> Tensor { try archive.tensor(name) }

    func linear(_ name: String, hasBias: Bool) throws -> Linear {
        Linear(
            weight: try tensor("\(name).weight"), scale: try tensor("\(name).scale"),
            bias: hasBias ? try tensor("\(name).bias") : nil)
    }

    /// The element types used by the weight matrices.
    var matrixTypes: Set<ElementType> {
        Set(archive.tensors.filter { $0.key.hasSuffix(".weight") }.map(\.value.elementType))
    }
}
