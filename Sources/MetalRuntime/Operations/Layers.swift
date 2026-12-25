import Metal

/// Normalization, activations and embedding lookup.
package struct LayerOperations: Sendable {
    private struct NormParameters: BitwiseCopyable {
        let width: UInt32
        let epsilon: Float
    }

    private let norm: any MTLComputePipelineState
    private let siluGate: any MTLComputePipelineState
    private let sigmoidGate: any MTLComputePipelineState
    private let silu: any MTLComputePipelineState
    private let embedFloat16: any MTLComputePipelineState
    private let embedInt8: any MTLComputePipelineState

    package init(context: MetalContext) throws {
        func pipeline(_ function: String) throws -> any MTLComputePipelineState {
            try context.kernels.pipeline(file: "Layers", function: function)
        }
        norm = try pipeline("rootMeanSquareNorm")
        siluGate = try pipeline("siluGate")
        sigmoidGate = try pipeline("sigmoidGate")
        silu = try pipeline("siluInPlace")
        embedFloat16 = try pipeline("embedFloat16")
        embedInt8 = try pipeline("embedInt8")
    }

    /// Divides each row by its root mean square and multiplies it by `weight`.
    package func recordNorm(
        in recorder: CommandRecorder, input: Tensor, weight: Tensor, epsilon: Float, output: Tensor
    ) throws {
        guard input.shape.count == 2, input.shape[1].isMultiple(of: simdgroupLanes) else {
            throw MetalRuntimeError.invalidShape("norm input \(input.shape)")
        }
        try input.require(.float16)
        try weight.require(.float32, shape: [input.shape[1]])
        try output.require(.float16, shape: input.shape)
        recorder.dispatch(
            norm, tensors: [input, weight, output],
            parameters: NormParameters(width: UInt32(input.shape[1]), epsilon: epsilon),
            threadgroups: MTLSize(width: input.shape[0], height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: simdgroupLanes, height: 1, depth: 1))
    }

    package enum Gate: Sendable {
        /// `silu(first) * second`, used in feed-forward layers.
        case silu
        /// `first * sigmoid(second)`, used in convolution modules.
        case sigmoid
    }

    /// Splits each input row in two halves and multiplies them, one through an activation.
    package func recordGate(_ gate: Gate, in recorder: CommandRecorder, input: Tensor, output: Tensor) throws {
        guard output.shape.count == 2, output.shape[1].isMultiple(of: 4) else {
            throw MetalRuntimeError.invalidShape("gate output \(output.shape)")
        }
        try input.require(.float16, shape: [output.shape[0], output.shape[1] * 2])
        try output.require(.float16)
        recorder.dispatchGrid(
            gate == .silu ? siluGate : sigmoidGate, tensors: [input, output],
            parameters: UInt32(output.shape[1]), rows: output.shape[0],
            columns: output.shape[1] / 4)
    }

    package func recordSiLU(in recorder: CommandRecorder, values: Tensor) throws {
        guard values.shape.count == 2, values.shape[1].isMultiple(of: 4) else {
            throw MetalRuntimeError.invalidShape("activation \(values.shape)")
        }
        try values.require(.float16)
        recorder.dispatchGrid(
            silu, tensors: [values], parameters: UInt32(values.shape[1]),
            rows: values.shape[0], columns: values.shape[1] / 4)
    }

    /// Looks up one row of `weights` for each token. Every token must be a valid row index.
    package func recordEmbedding(
        in recorder: CommandRecorder, tokens: Tensor, weights: Tensor, scales: Tensor, output: Tensor
    ) throws {
        guard weights.shape.count == 2, tokens.shape.count == 1,
              weights.elementType == .float16 || weights.elementType == .int8
        else { throw MetalRuntimeError.invalidShape("embedding \(weights.shape) \(weights.elementType)") }
        try tokens.require(.int32)
        try scales.require(.float32, shape: [weights.shape[0]])
        try output.require(.float16, shape: [tokens.shape[0], weights.shape[1]])
        recorder.dispatchGrid(
            weights.elementType == .int8 ? embedInt8 : embedFloat16, tensors: [tokens, weights, scales, output],
            parameters: UInt32(weights.shape[1]), rows: tokens.shape[0], columns: weights.shape[1])
    }
}

/// Threads in one simdgroup on every Apple GPU. Kernels that sum across a simdgroup rely on it.
let simdgroupLanes = 32

extension CommandRecorder {
    /// Runs one thread for each cell of a rows × columns grid.
    fileprivate func dispatchGrid<Parameters: BitwiseCopyable>(
        _ pipeline: any MTLComputePipelineState, tensors: [Tensor], parameters: Parameters, rows: Int, columns: Int
    ) {
        dispatch(
            pipeline, tensors: tensors, parameters: parameters,
            threads: MTLSize(width: columns, height: rows, depth: 1))
    }
}
