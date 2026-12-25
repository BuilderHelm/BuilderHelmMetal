import Metal

/// Convolutions over activations whose channels are contiguous. Frames outside the input count as zero.
package struct Convolution: Sendable {
    private struct Parameters: BitwiseCopyable {
        let first: UInt32
        let second: UInt32
        let third: UInt32
    }

    private let singleChannel: any MTLComputePipelineState
    private let depthwise2D: any MTLComputePipelineState
    private let depthwise1D: any MTLComputePipelineState

    package init(context: MetalContext) throws {
        singleChannel = try context.kernels.pipeline(file: "Convolution", function: "convolveSingleChannel")
        depthwise2D = try context.kernels.pipeline(file: "Convolution", function: "convolveDepthwise2D")
        depthwise1D = try context.kernels.pipeline(file: "Convolution", function: "convolveDepthwise1D")
    }

    /// A 3 × 3 convolution with stride 2 from one channel to many, followed by SiLU.
    /// Shapes: `input` height × width, `kernel` 3 × 3 × channels, `output` ⌈height/2⌉ × ⌈width/2⌉ × channels.
    package func recordSingleChannel(
        in recorder: CommandRecorder, input: Tensor, kernel: Tensor, bias: Tensor, output: Tensor
    ) throws {
        guard input.shape.count == 2 else { throw MetalRuntimeError.invalidShape("convolution input \(input.shape)") }
        try record2D(singleChannel, recorder, input: input, kernel: kernel, bias: bias, output: output)
    }

    /// A 3 × 3 convolution with stride 2 on each channel separately.
    /// Shapes: `input` height × width × channels, the others as in `recordSingleChannel`.
    package func recordDepthwise2D(
        in recorder: CommandRecorder, input: Tensor, kernel: Tensor, bias: Tensor, output: Tensor
    ) throws {
        guard input.shape.count == 3, input.shape[2] == bias.shape[0] else {
            throw MetalRuntimeError.invalidShape("convolution input \(input.shape)")
        }
        try record2D(depthwise2D, recorder, input: input, kernel: kernel, bias: bias, output: output)
    }

    private func record2D(
        _ pipeline: any MTLComputePipelineState, _ recorder: CommandRecorder,
        input: Tensor, kernel: Tensor, bias: Tensor, output: Tensor
    ) throws {
        let height = input.shape[0], width = input.shape[1], channels = bias.shape[0]
        try input.require(.float16)
        try bias.require(.float32, shape: [channels])
        try kernel.require(.float32, shape: [3, 3, channels])
        try output.require(.float16, shape: [(height + 1) / 2, (width + 1) / 2, channels])
        recorder.dispatch(
            pipeline, tensors: [input, kernel, bias, output],
            parameters: Parameters(first: UInt32(height), second: UInt32(width), third: UInt32(channels)),
            threads: MTLSize(width: channels, height: output.shape[1], depth: output.shape[0]))
    }

    /// A centered convolution over frames on each channel separately, followed by SiLU.
    /// Shapes: `input` and `output` frames × channels, `kernel` size × channels.
    package func recordDepthwise1D(
        in recorder: CommandRecorder, input: Tensor, kernel: Tensor, bias: Tensor, output: Tensor
    ) throws {
        guard input.shape.count == 2, kernel.shape.count == 2, kernel.shape[1] == input.shape[1] else {
            throw MetalRuntimeError.invalidShape("convolution input \(input.shape), kernel \(kernel.shape)")
        }
        let frames = input.shape[0], channels = input.shape[1]
        try input.require(.float16)
        try kernel.require(.float32)
        try bias.require(.float32, shape: [channels])
        try output.require(.float16, shape: input.shape)
        recorder.dispatch(
            depthwise1D, tensors: [input, kernel, bias, output],
            parameters: Parameters(first: UInt32(frames), second: UInt32(channels), third: UInt32(kernel.shape[0])),
            threads: MTLSize(width: channels, height: frames, depth: 1))
    }
}
