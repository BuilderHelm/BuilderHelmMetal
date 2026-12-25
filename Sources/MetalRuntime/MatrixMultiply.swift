import Metal

/// Multiplies float16 rows by a weight matrix stored as float16, int8 or int4.
///
/// `output[r, c] = scales[c] * sum over k of input[r, k] * weights[c, k]`
package struct MatrixMultiply: Sendable {
    private struct Parameters: BitwiseCopyable {
        let rows: UInt32
        let columns: UInt32
        let inner: UInt32
    }

    // Keep in step with MatrixMultiply.metal.
    private static let tileRows = 64
    private static let tileColumns = 32
    private static let simdgroups = 4

    private let pipeline: any MTLComputePipelineState
    package let weightType: ElementType

    package init(context: MetalContext, weightType: ElementType) throws {
        let function = switch weightType {
        case .float16: "matrixMultiplyFloat16"
        case .int8: "matrixMultiplyInt8"
        case .int4: "matrixMultiplyInt4"
        case .float32, .int32:
            throw MetalRuntimeError.invalidShape("\(weightType) weights are not supported")
        }
        pipeline = try context.kernels.pipeline(file: "MatrixMultiply", function: function)
        self.weightType = weightType
    }

    /// Shapes: `input` rows × inner, `weights` columns × inner, `scales` columns, `output` rows × columns.
    package func record(
        in recorder: CommandRecorder, input: Tensor, weights: Tensor, scales: Tensor, output: Tensor
    ) throws {
        guard input.shape.count == 2, weights.shape.count == 2,
              input.shape[1] == weights.shape[1],
              scales.shape == [weights.shape[0]],
              output.shape == [input.shape[0], weights.shape[0]]
        else {
            throw MetalRuntimeError.invalidShape(
                "input \(input.shape), weights \(weights.shape), scales \(scales.shape), output \(output.shape)")
        }
        guard input.elementType == .float16, weights.elementType == weightType,
              scales.elementType == .float32, output.elementType == .float16
        else { throw MetalRuntimeError.invalidShape("unexpected element type") }

        let rows = input.shape[0], columns = weights.shape[0], inner = input.shape[1]
        recorder.dispatch(
            pipeline, tensors: [input, weights, scales, output],
            parameters: Parameters(rows: UInt32(rows), columns: UInt32(columns), inner: UInt32(inner)),
            threadgroups: MTLSize(
                width: (columns + Self.tileColumns - 1) / Self.tileColumns,
                height: (rows + Self.tileRows - 1) / Self.tileRows, depth: 1),
            threadsPerThreadgroup: MTLSize(
                width: pipeline.threadExecutionWidth * Self.simdgroups, height: 1, depth: 1))
    }
}
