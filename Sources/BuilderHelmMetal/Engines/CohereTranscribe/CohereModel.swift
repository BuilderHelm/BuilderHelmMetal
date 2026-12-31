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
    let tokenChoice: TokenChoice
    private let multiply: [ElementType: MatrixMultiply]
    private let multiplyFew: [ElementType: VectorMultiply]

    init(context: MetalContext, weightTypes: Set<ElementType>) throws {
        layers = try LayerOperations(context: context)
        convolution = try Convolution(context: context)
        attention = try AttentionOperations(context: context)
        attentionScores = try BatchedMultiply(context: context, outputType: .float32)
        attentionOutput = try BatchedMultiply(context: context, outputType: .float16)
        // Only the decoder uses the smallest types, and it never has many rows.
        multiply = try Dictionary(uniqueKeysWithValues: weightTypes.subtracting([.int4, .int2]).map {
            ($0, try MatrixMultiply(context: context, weightType: $0))
        })
        multiplyFew = try Dictionary(uniqueKeysWithValues: weightTypes.map {
            ($0, try VectorMultiply(context: context, weightType: $0))
        })
        tokenChoice = try TokenChoice(context: context)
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

    /// The same for the few rows a decoder handles at a time, with the normalization before the product
    /// and the gate after it built in. `linear` must not have a bias.
    func recordFew(
        _ linear: Linear, in recorder: CommandRecorder, input: Tensor, norm: RootMeanSquareNorm? = nil,
        output: Tensor, gates: Bool = false, accumulates: Bool = false
    ) throws {
        guard let multiply = multiplyFew[linear.weight.elementType], linear.bias == nil else {
            throw MetalRuntimeError.invalidShape("no kernel for \(linear.weight.elementType) weights")
        }
        try multiply.record(
            in: recorder, input: input, norm: norm, weights: linear.weight, scales: linear.scale, output: output,
            gates: gates, accumulates: accumulates)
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

    /// Whether the model has an optional part.
    func hasTensors(in part: String) -> Bool {
        archive.tensors.keys.contains { $0.hasPrefix("\(part).") }
    }

    /// A matrix that only some precisions include.
    func optionalLinear(_ name: String) throws -> Linear? {
        archive.tensors["\(name).weight"] == nil ? nil : try linear(name, hasBias: false)
    }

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
