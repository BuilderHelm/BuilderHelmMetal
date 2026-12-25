import Foundation
import Metal

/// Divides a vector by its root mean square and multiplies it by learned weights.
package struct RootMeanSquareNorm {
    let weight: Tensor
    let epsilon: Float

    package init(weight: Tensor, epsilon: Float) {
        self.weight = weight
        self.epsilon = epsilon
    }
}

/// The steps of multi-head attention around its matrix products.
package struct AttentionOperations: Sendable {
    private struct SplitParameters: BitwiseCopyable {
        let heads: UInt32
        let headWidth: UInt32
        let inputOffset: UInt32
        let inputRowStride: UInt32
        let outputRowStride: UInt32
        let outputHeadStride: UInt32
        let outputElementStride: UInt32
        let firstPosition: UInt32
        let normalizes: UInt32
        let rotates: UInt32
        let epsilon: Float
    }

    private struct CachedParameters: BitwiseCopyable {
        let heads: UInt32
        let keyValueHeads: UInt32
        let headWidth: UInt32
        let keyCount: UInt32
        let isCausal: UInt32
        let firstPosition: UInt32
        let normalizes: UInt32
        let epsilon: Float
    }

    private static let cachedSimdgroups = 8

    private let split: any MTLComputePipelineState
    private let softmax: any MTLComputePipelineState
    private let cached: any MTLComputePipelineState
    private let appending: any MTLComputePipelineState

    package init(context: MetalContext) throws {
        split = try context.kernels.pipeline(file: "Attention", function: "splitHeads")
        softmax = try context.kernels.pipeline(file: "Attention", function: "softmax")
        cached = try context.kernels.pipeline(file: "Attention", function: "cachedAttention", options: [false])
        appending = try context.kernels.pipeline(file: "Attention", function: "cachedAttention", options: [true])
    }

    /// The order of the dimensions `recordSplit` writes.
    package enum HeadLayout: Sendable {
        case headsRowsElements
        /// Transposed for use on the right of a product that sums over rows.
        case headsElementsRows
        case rowsHeadsElements
    }

    /// Copies one projection out of each input row into separate heads.
    ///
    /// - Parameters:
    ///   - columnOffset: Where the projection starts in the row.
    ///   - norm: Normalizes each head by its root mean square.
    ///   - rotation: Angles from `makeRotation`. The first row uses the angles for `firstPosition`.
    package func recordSplit(
        in recorder: CommandRecorder, input: Tensor, columnOffset: Int = 0, norm: RootMeanSquareNorm? = nil,
        rotation: Tensor? = nil, firstPosition: Int = 0, layout: HeadLayout, output: Tensor
    ) throws {
        guard input.shape.count == 2, output.shape.count == 3 else {
            throw MetalRuntimeError.invalidShape("heads \(input.shape) to \(output.shape)")
        }
        let shape = output.shape
        let rows: Int, heads: Int, width: Int
        let strides: (row: Int, head: Int, element: Int)
        switch layout {
        case .headsRowsElements:
            (heads, rows, width) = (shape[0], shape[1], shape[2])
            strides = (width, rows * width, 1)
        case .headsElementsRows:
            (heads, width, rows) = (shape[0], shape[1], shape[2])
            strides = (1, rows * width, rows)
        case .rowsHeadsElements:
            (rows, heads, width) = (shape[0], shape[1], shape[2])
            strides = (heads * width, width, 1)
        }
        guard rows == input.shape[0], width.isMultiple(of: simdgroupLanes),
              columnOffset >= 0, columnOffset + heads * width <= input.shape[1], firstPosition >= 0
        else { throw MetalRuntimeError.invalidShape("heads \(input.shape) to \(output.shape)") }
        try input.require(.float16)
        try output.require(.float16)
        try norm?.weight.require(.float32, shape: [width])
        if let rotation {
            guard rotation.shape.count == 3, Array(rotation.shape[1...]) == [width / 2, 2],
                  firstPosition + rows <= rotation.shape[0]
            else { throw MetalRuntimeError.invalidShape("rotation \(rotation.shape) for \(rows) rows") }
            try rotation.require(.float32)
        }

        recorder.dispatch(
            split, tensors: [input, norm?.weight ?? input, rotation ?? input, output],
            parameters: SplitParameters(
                heads: UInt32(heads), headWidth: UInt32(width), inputOffset: UInt32(columnOffset),
                inputRowStride: UInt32(input.shape[1]), outputRowStride: UInt32(strides.row),
                outputHeadStride: UInt32(strides.head), outputElementStride: UInt32(strides.element),
                firstPosition: UInt32(firstPosition), normalizes: norm == nil ? 0 : 1,
                rotates: rotation == nil ? 0 : 1, epsilon: norm?.epsilon ?? 0),
            threadgroups: MTLSize(width: heads, height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: simdgroupLanes, height: 1, depth: 1))
    }

    /// Applies softmax over the last dimension.
    package func recordSoftmax(in recorder: CommandRecorder, input: Tensor, output: Tensor) throws {
        guard let width = input.shape.last else { throw MetalRuntimeError.invalidShape("softmax of a scalar") }
        try input.require(.float32)
        try output.require(.float16, shape: input.shape)
        recorder.dispatch(
            softmax, tensors: [input, output], parameters: UInt32(width),
            threadgroups: MTLSize(width: input.elementCount / width, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: simdgroupLanes, height: 1, depth: 1))
    }

    /// Attention for a few queries over stored keys and values.
    ///
    /// Shapes: `queries` rows × heads × width, `keys` and `values` count × key heads × width,
    /// `output` rows × (heads · width). With `causalFrom`, the first row is at that position and
    /// each row sees only the keys up to its own. `queryNorm` normalizes each head of the queries.
    package func recordCachedAttention(
        in recorder: CommandRecorder, queries: Tensor, queryNorm: RootMeanSquareNorm? = nil, keys: Tensor,
        values: Tensor, causalFrom: Int? = nil, output: Tensor
    ) throws {
        guard queries.shape.count == 3, keys.shape.count == 3, keys.shape == values.shape,
              queries.shape[2] == keys.shape[2], queries.shape[2].isMultiple(of: 4), queries.shape[2] <= 128,
              queries.shape[1].isMultiple(of: keys.shape[1]), causalFrom ?? 0 >= 0
        else {
            throw MetalRuntimeError.invalidShape(
                "queries \(queries.shape), keys \(keys.shape), values \(values.shape)")
        }
        let rows = queries.shape[0], heads = queries.shape[1], width = queries.shape[2]
        try queries.require(.float16)
        try keys.require(.float16)
        try values.require(.float16)
        try output.require(.float16, shape: [rows, heads * width])
        try queryNorm?.weight.require(.float32, shape: [width])
        dispatchCached(
            cached, in: recorder,
            tensors: [queries, keys, values, output, queryNorm?.weight ?? queries, queries, queries],
            parameters: CachedParameters(
                heads: UInt32(heads), keyValueHeads: UInt32(keys.shape[1]), headWidth: UInt32(width),
                keyCount: UInt32(keys.shape[0]), isCausal: causalFrom == nil ? 0 : 1,
                firstPosition: UInt32(causalFrom ?? 0), normalizes: queryNorm == nil ? 0 : 1,
                epsilon: queryNorm?.epsilon ?? 0),
            rows: rows)
    }

    /// Self-attention for one new token, which also adds the token's key and value to the stored ones.
    ///
    /// Does the work of `recordSplit` and `recordCachedAttention` in a single pass. Shapes: `projected`
    /// 1 × (heads + 2 · key heads) · width, holding the queries, keys and values. `keys` and `values`
    /// tokens × key heads × width, where the last token is the new one. `output` 1 × (heads · width).
    package func recordSelfAttention(
        in recorder: CommandRecorder, projected: Tensor, queryNorm: RootMeanSquareNorm, keyNorm: RootMeanSquareNorm,
        rotation: Tensor, keys: Tensor, values: Tensor, output: Tensor
    ) throws {
        guard keys.shape.count == 3, keys.shape == values.shape,
              keys.shape[2].isMultiple(of: 8), keys.shape[2] <= 128, queryNorm.epsilon == keyNorm.epsilon,
              output.shape.count == 2, output.shape[1].isMultiple(of: keys.shape[1] * keys.shape[2])
        else { throw MetalRuntimeError.invalidShape("keys \(keys.shape), output \(output.shape)") }
        let count = keys.shape[0], keyHeads = keys.shape[1], width = keys.shape[2]
        let heads = output.shape[1] / width
        try projected.require(.float16, shape: [1, (heads + keyHeads * 2) * width])
        try keys.require(.float16)
        try values.require(.float16)
        try output.require(.float16, shape: [1, heads * width])
        try queryNorm.weight.require(.float32, shape: [width])
        try keyNorm.weight.require(.float32, shape: [width])
        try rotation.require(.float32)
        guard rotation.shape.count == 3, Array(rotation.shape[1...]) == [width / 2, 2], count <= rotation.shape[0]
        else { throw MetalRuntimeError.invalidShape("rotation \(rotation.shape) for \(count) tokens") }
        dispatchCached(
            appending, in: recorder,
            tensors: [projected, keys, values, output, queryNorm.weight, keyNorm.weight, rotation],
            parameters: CachedParameters(
                heads: UInt32(heads), keyValueHeads: UInt32(keyHeads), headWidth: UInt32(width),
                keyCount: UInt32(count), isCausal: 1, firstPosition: UInt32(count - 1), normalizes: 1,
                epsilon: queryNorm.epsilon),
            rows: 1)
    }

    private func dispatchCached(
        _ pipeline: any MTLComputePipelineState, in recorder: CommandRecorder, tensors: [Tensor],
        parameters: CachedParameters, rows: Int
    ) {
        recorder.dispatch(
            pipeline, tensors: tensors, parameters: parameters,
            threadgroupMemory: [
                Self.cachedSimdgroups * simdgroupLanes * MemoryLayout<SIMD4<Float>>.stride,
                Self.cachedSimdgroups * MemoryLayout<SIMD2<Float>>.stride,
            ],
            threadgroups: MTLSize(width: Int(parameters.heads), height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.cachedSimdgroups * simdgroupLanes, height: 1, depth: 1))
    }
}

extension MetalContext {
    /// The cosine and sine of every rotary embedding angle: positions × (headWidth / 2) × 2.
    package func makeRotation(positions: Int, headWidth: Int, theta: Double) throws -> Tensor {
        let half = headWidth / 2
        var values: [Float] = []
        values.reserveCapacity(positions * headWidth)
        for position in 0..<positions {
            for index in 0..<half {
                let angle = Double(position) * pow(theta, -Double(index) / Double(half))
                values.append(Float(cos(angle)))
                values.append(Float(sin(angle)))
            }
        }
        return try makeTensor(shape: [positions, half, 2], elementType: .float32, values: values)
    }
}
