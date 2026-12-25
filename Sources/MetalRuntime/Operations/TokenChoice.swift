import Metal

/// Picks the most likely token from the scores of the whole vocabulary.
package struct TokenChoice: Sendable {
    private struct Parameters: BitwiseCopyable {
        let count: UInt32
        let width: UInt32
    }

    private static let threads = 512

    private let largest: any MTLComputePipelineState
    private let largestProduct: any MTLComputePipelineState

    package init(context: MetalContext) throws {
        largest = try context.kernels.pipeline(file: "TokenChoice", function: "indexOfLargest")
        largestProduct = try context.kernels.pipeline(file: "TokenChoice", function: "indexOfLargestProduct")
    }

    /// Writes the index of the largest score to `output`, which holds one int32. The first one wins
    /// if several are equal.
    package func record(in recorder: CommandRecorder, scores: Tensor, output: Tensor) throws {
        try scores.require(.float16)
        try output.require(.int32, shape: [1])
        record(
            largest, in: recorder, tensors: [scores, output],
            parameters: Parameters(count: UInt32(scores.elementCount), width: 0))
    }

    /// Does the same with scores that are only roughly right.
    ///
    /// Splits the vocabulary between 16 simdgroups, takes the 4 best candidates of each, and compares
    /// their exact scores, `input · inputWeight · weights[token] · scales[token]`. Reading a rough copy
    /// of the weights and then a few exact rows is faster than reading all of the exact ones.
    ///
    /// Shapes: `roughScores` count, `input` and `inputWeight` width, `weights` count × width (int8),
    /// `scales` count.
    package func record(
        in recorder: CommandRecorder, roughScores: Tensor, input: Tensor, inputWeight: Tensor, weights: Tensor,
        scales: Tensor, output: Tensor
    ) throws {
        let count = roughScores.elementCount, width = input.elementCount
        guard width.isMultiple(of: 4) else { throw MetalRuntimeError.invalidShape("input \(input.shape)") }
        try roughScores.require(.float16)
        try input.require(.float16)
        try inputWeight.require(.float32, shape: [width])
        try weights.require(.int8, shape: [count, width])
        try scales.require(.float32, shape: [count])
        try output.require(.int32, shape: [1])
        record(
            largestProduct, in: recorder, tensors: [roughScores, input, inputWeight, weights, scales, output],
            parameters: Parameters(count: UInt32(count), width: UInt32(width)))
    }

    private func record(
        _ pipeline: any MTLComputePipelineState, in recorder: CommandRecorder, tensors: [Tensor],
        parameters: Parameters
    ) {
        let threads = min(Self.threads, pipeline.maxTotalThreadsPerThreadgroup)
        recorder.dispatch(
            pipeline, tensors: tensors, parameters: parameters,
            threadgroupMemory: [threads / simdgroupLanes * MemoryLayout<SIMD2<Float>>.stride],
            threadgroups: MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    }
}
