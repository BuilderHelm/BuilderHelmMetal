import Metal

/// Multiplies many float16 rows by a weight matrix stored as float16 or int8.
///
/// `value[r, c] = scales[c] * sum over k of input[r, k] * weights[c, k] + bias[c]`
package struct MatrixMultiply: Sendable {
    private struct Parameters: BitwiseCopyable {
        let rows: UInt32
        let columns: UInt32
        let inner: UInt32
        let hasBias: UInt32
        let accumulates: UInt32
        let factor: Float
    }

    /// One pipeline for each tile height.
    private let pipelines: [Int: any MTLComputePipelineState]
    package let weightType: ElementType

    package init(context: MetalContext, weightType: ElementType) throws {
        let function = switch weightType {
        case .float16: "matrixMultiplyFloat16"
        case .int8: "matrixMultiplyInt8"
        case .float32, .int32, .int4, .int2:
            throw MetalRuntimeError.invalidShape("\(weightType) weights are not supported")
        }
        pipelines = try Dictionary(uniqueKeysWithValues: MultiplyTile.heights.map {
            ($0, try context.kernels.pipeline(file: "MatrixMultiply", function: "\(function)x\($0)"))
        })
        self.weightType = weightType
    }

    /// Shapes: `input` rows × inner, `weights` columns × inner, `scales` and `bias` columns,
    /// `output` rows × columns.
    ///
    /// With `addingTo`, the output becomes `output + factor * value`, as in a residual connection.
    package func record(
        in recorder: CommandRecorder, input: Tensor, weights: Tensor, scales: Tensor, bias: Tensor? = nil,
        output: Tensor, addingTo factor: Float? = nil
    ) throws {
        guard input.shape.count == 2, weights.shape.count == 2,
              input.shape[1] == weights.shape[1],
              scales.shape == [weights.shape[0]],
              bias == nil || bias?.shape == scales.shape,
              output.shape == [input.shape[0], weights.shape[0]]
        else {
            throw MetalRuntimeError.invalidShape(
                "input \(input.shape), weights \(weights.shape), scales \(scales.shape), output \(output.shape)")
        }
        try input.require(.float16)
        try weights.require(weightType)
        try scales.require(.float32)
        try bias?.require(.float32)
        try output.require(.float16)

        let rows = input.shape[0], columns = weights.shape[0], inner = input.shape[1]
        try recorder.concurrently {
            for pass in MultiplyTile.passes(rows: rows, columns: columns) {
                let count = pass.rows.count, first = pass.rows.lowerBound
                recorder.dispatch(
                    pipelines[pass.height]!,
                    tensors: [
                        try input.view([count, inner], offset: first * inner), weights, scales, bias ?? scales,
                        try output.view([count, columns], offset: first * columns),
                    ],
                    parameters: Parameters(
                        rows: UInt32(count), columns: UInt32(columns), inner: UInt32(inner),
                        hasBias: bias == nil ? 0 : 1, accumulates: factor == nil ? 0 : 1, factor: factor ?? 1),
                    threadgroups: MultiplyTile.count(rows: count, columns: columns, height: pass.height),
                    threadsPerThreadgroup: MultiplyTile.threads)
            }
        }
    }
}

/// Multiplies each matrix in one batch by the transpose of its partner in another.
///
/// `output[b, r, c] = factor * sum over k of left[b, r, k] * right[b, c, k]`
package struct BatchedMultiply: Sendable {
    private struct Parameters: BitwiseCopyable {
        let rows: UInt32
        let columns: UInt32
        let inner: UInt32
        let outputRowStride: UInt32
        let outputBatchStride: UInt32
        let factor: Float
    }

    /// How the output of each matrix in the batch is arranged.
    package enum Arrangement: Sendable {
        /// `output` is batch × rows × columns.
        case separate
        /// `output` is rows × (batch · columns), as heads are joined after attention.
        case sideBySide
    }

    private let pipeline: any MTLComputePipelineState
    private let outputType: ElementType

    package init(context: MetalContext, outputType: ElementType) throws {
        let function = switch outputType {
        case .float16: "batchedMultiplyFloat16"
        case .float32: "batchedMultiplyFloat32"
        case .int32, .int8, .int4, .int2:
            throw MetalRuntimeError.invalidShape("\(outputType) output is not supported")
        }
        pipeline = try context.kernels.pipeline(file: "MatrixMultiply", function: function)
        self.outputType = outputType
    }

    package func record(
        in recorder: CommandRecorder, left: Tensor, right: Tensor, output: Tensor,
        arrangement: Arrangement, factor: Float = 1
    ) throws {
        guard left.shape.count == 3, right.shape.count == 3,
              left.shape[0] == right.shape[0], left.shape[2] == right.shape[2]
        else { throw MetalRuntimeError.invalidShape("left \(left.shape), right \(right.shape)") }
        let batch = left.shape[0], rows = left.shape[1], columns = right.shape[1]
        try left.require(.float16)
        try right.require(.float16)
        try output.require(outputType)
        let rowStride: Int, batchStride: Int
        switch arrangement {
        case .separate:
            try output.require(shape: [batch, rows, columns])
            (rowStride, batchStride) = (columns, rows * columns)
        case .sideBySide:
            try output.require(shape: [rows, batch * columns])
            (rowStride, batchStride) = (batch * columns, columns)
        }

        var threadgroups = MultiplyTile.count(rows: rows, columns: columns, height: MultiplyTile.batchedHeight)
        threadgroups.depth = batch
        recorder.dispatch(
            pipeline, tensors: [left, right, output],
            parameters: Parameters(
                rows: UInt32(rows), columns: UInt32(columns), inner: UInt32(left.shape[2]),
                outputRowStride: UInt32(rowStride), outputBatchStride: UInt32(batchStride), factor: factor),
            threadgroups: threadgroups, threadsPerThreadgroup: MultiplyTile.threads)
    }
}

/// The part of the output one threadgroup computes. Keep in step with MatrixMultiply.metal.
private enum MultiplyTile {
    static let columns = 32
    static let heights = [32, 64, 96]
    static let batchedHeight = 32
    static let threads = MTLSize(width: simdgroupLanes * 2, height: 1, depth: 1)

    /// Splits `rows` into tiles of the best heights.
    ///
    /// On an M5 the time for a tile grows in steps of 32 rows, and tiles of 64 are the fastest for
    /// their size. An odd number of steps therefore ends in one tile of 96. If there are few columns,
    /// that leaves too few tiles to keep every GPU core busy, and tiles of 64 and 32 are faster.
    static func passes(rows: Int, columns: Int) -> [(height: Int, rows: Range<Int>)] {
        let steps = (rows + 31) / 32
        if steps.isMultiple(of: 2) { return [(64, 0..<rows)] }
        let last = steps == 1 || columns < 1024 ? 32 : 96
        let split = steps * 32 - last
        return (split > 0 ? [(64, 0..<split)] : []) + [(last, split..<rows)]
    }

    static func count(rows: Int, columns: Int, height: Int) -> MTLSize {
        MTLSize(
            width: (columns + Self.columns - 1) / Self.columns, height: (rows + height - 1) / height, depth: 1)
    }
}
