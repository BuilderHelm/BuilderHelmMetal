import Metal

/// Multiplies a few float16 rows by a weight matrix, fastest when there is only one row.
///
/// Weights are float16, int8 or int2 with one float32 scale per output feature, or int4 with one
/// float16 scale for every 32 weights.
package struct VectorMultiply: Sendable {
    private struct Parameters: BitwiseCopyable {
        let rows: UInt32
        let columns: UInt32
        let inner: UInt32
        let epsilon: Float
    }

    /// The parts of the kernel that a product needs, in the order of its function constants.
    private struct Options: Hashable {
        let normalizes, gates, accumulates, isSingleRow: Bool

        var values: [Bool] { [normalizes, gates, accumulates, isSingleRow] }

        static let all = [false, true].flatMap { normalizes in
            [false, true].flatMap { gates in
                [false, true].flatMap { accumulates in
                    [false, true].map {
                        Options(normalizes: normalizes, gates: gates, accumulates: accumulates, isSingleRow: $0)
                    }
                }
            }
        }
    }

    /// Weights that share a scale in int4 matrices. Keep in step with VectorMultiply.metal.
    package static let int4GroupSize = 32
    private static let rowsPerGroup = 4
    private static let maximumRows = 8

    private let pipelines: [Options: any MTLComputePipelineState]
    package let weightType: ElementType

    package init(context: MetalContext, weightType: ElementType) throws {
        let function = switch weightType {
        case .float16: "vectorMultiplyFloat16"
        case .int8: "vectorMultiplyInt8"
        case .int4: "vectorMultiplyInt4"
        case .int2: "vectorMultiplyInt2"
        case .float32, .int32:
            throw MetalRuntimeError.invalidShape("\(weightType) weights are not supported")
        }
        pipelines = try Dictionary(uniqueKeysWithValues: Options.all.map {
            ($0, try context.kernels.pipeline(file: "VectorMultiply", function: function, options: $0.values))
        })
        self.weightType = weightType
    }

    /// Shapes: `input` rows × inner, `weights` features × inner, `output` rows × columns.
    ///
    /// - Parameters:
    ///   - norm: Normalizes each input row before the product.
    ///   - gates: Passes the first half of the features through SiLU and multiplies them by the second
    ///     half, so that `output` has half as many columns as there are features.
    ///   - accumulates: Adds the result to the output, as in a residual connection.
    package func record(
        in recorder: CommandRecorder, input: Tensor, norm: RootMeanSquareNorm? = nil, weights: Tensor,
        scales: Tensor, output: Tensor, gates: Bool = false, accumulates: Bool = false
    ) throws {
        guard input.shape.count == 2, weights.shape.count == 2, input.shape[1] == weights.shape[1],
              input.shape[1].isMultiple(of: 32), !gates || weights.shape[0].isMultiple(of: 2)
        else { throw MetalRuntimeError.invalidShape("input \(input.shape), weights \(weights.shape)") }
        guard weightType != .int2 || weights.shape[0].isMultiple(of: Self.rowsPerGroup) else {
            throw MetalRuntimeError.invalidShape("int2 weights \(weights.shape)")
        }
        let rows = input.shape[0], features = weights.shape[0], inner = input.shape[1]
        let columns = gates ? features / 2 : features
        try input.require(.float16)
        try weights.require(weightType)
        try output.require(.float16, shape: [rows, columns])
        try norm?.weight.require(.float32, shape: [inner])
        if weightType == .int4 {
            try scales.require(.float16, shape: [features, inner / Self.int4GroupSize])
        } else {
            try scales.require(.float32, shape: [features])
        }
        let options = Options(
            normalizes: norm != nil, gates: gates, accumulates: accumulates, isSingleRow: rows == 1)
        recorder.dispatch(
            pipelines[options]!, tensors: [input, weights, scales, output, norm?.weight ?? input],
            parameters: Parameters(
                rows: UInt32(rows), columns: UInt32(columns), inner: UInt32(inner), epsilon: norm?.epsilon ?? 0),
            threadgroups: MTLSize(
                width: (features + Self.rowsPerGroup - 1) / Self.rowsPerGroup,
                height: (rows + Self.maximumRows - 1) / Self.maximumRows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: simdgroupLanes, height: 1, depth: 1))
    }
}
