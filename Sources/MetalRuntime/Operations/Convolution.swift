import Metal

/// Convolutions over activations whose channels are contiguous. Frames outside the input count as zero.
package struct Convolution: Sendable {
    private struct Parameters: BitwiseCopyable {
        let first: UInt32
        let second: UInt32
        let third: UInt32
    }

    /// Rows and columns that one threadgroup of `convolveInput` computes. Keep in step with Convolution.metal.
    private static let inputBlock = 8
    /// Channels that one threadgroup computes, in units of 4.
    private static let inputBlockChannels = 4

    private let input: any MTLComputePipelineState
    private let depthwise2D: any MTLComputePipelineState
    private let depthwise1D: any MTLComputePipelineState

    package init(context: MetalContext) throws {
        input = try context.kernels.pipeline(file: "Convolution", function: "convolveInput")
        depthwise2D = try context.kernels.pipeline(file: "Convolution", function: "convolveDepthwise2D")
        depthwise1D = try context.kernels.pipeline(file: "Convolution", function: "convolveDepthwise1D")
    }

    /// Two 3 × 3 convolutions with stride 2: from one channel to many, followed by SiLU, and then on
    /// each channel separately.
    ///
    /// Shapes: `input` height × width, both kernels 3 × 3 × channels, `output` ⌈height/4⌉ × ⌈width/4⌉ ×
    /// channels.
    package func recordInput(
        in recorder: CommandRecorder, input: Tensor, firstKernel: Tensor, firstBias: Tensor, kernel: Tensor,
        bias: Tensor, output: Tensor
    ) throws {
        guard input.shape.count == 2 else { throw MetalRuntimeError.invalidShape("convolution input \(input.shape)") }
        let height = input.shape[0], width = input.shape[1], channels = bias.shape[0]
        try require2D(input: input, kernel: firstKernel, bias: firstBias, channels: channels)
        try require2D(input: input, kernel: kernel, bias: bias, channels: channels)
        try output.require(.float16, shape: [(height + 3) / 4, (width + 3) / 4, channels])
        let block = Self.inputBlock
        recorder.dispatch(
            self.input, tensors: [input, firstKernel, firstBias, kernel, bias, output],
            parameters: Parameters(first: UInt32(height), second: UInt32(width), third: UInt32(channels)),
            threadgroupMemory: [
                (block * 2 + 1) * (block * 2 + 1) * Self.inputBlockChannels * MemoryLayout<SIMD4<Float>>.stride,
            ],
            threadgroups: MTLSize(
                width: (channels / 4 + Self.inputBlockChannels - 1) / Self.inputBlockChannels,
                height: (output.shape[1] + block - 1) / block,
                depth: (output.shape[0] + block - 1) / block),
            threadsPerThreadgroup: MTLSize(width: block * block, height: 1, depth: 1))
    }

    /// A 3 × 3 convolution with stride 2 on each channel separately.
    ///
    /// Shapes: `input` height × width × channels, `kernel` 3 × 3 × channels, `output` ⌈height/2⌉ ×
    /// ⌈width/2⌉ × channels.
    package func recordDepthwise2D(
        in recorder: CommandRecorder, input: Tensor, kernel: Tensor, bias: Tensor, output: Tensor
    ) throws {
        guard input.shape.count == 3 else { throw MetalRuntimeError.invalidShape("convolution input \(input.shape)") }
        let height = input.shape[0], width = input.shape[1], channels = input.shape[2]
        try require2D(input: input, kernel: kernel, bias: bias, channels: channels)
        try output.require(.float16, shape: [(height + 1) / 2, (width + 1) / 2, channels])
        recorder.dispatch(
            depthwise2D, tensors: [input, kernel, bias, output],
            parameters: Parameters(first: UInt32(height), second: UInt32(width), third: UInt32(channels)),
            threads: MTLSize(width: channels / 4, height: output.shape[1], depth: output.shape[0]))
    }

    private func require2D(input: Tensor, kernel: Tensor, bias: Tensor, channels: Int) throws {
        guard channels.isMultiple(of: 4) else { throw MetalRuntimeError.invalidShape("\(channels) channels") }
        try input.require(.float16)
        try bias.require(.float32, shape: [channels])
        try kernel.require(.float32, shape: [3, 3, channels])
    }

    /// A centered convolution over frames on each channel separately, followed by SiLU.
    /// Shapes: `input` and `output` frames × channels, `kernel` size × channels.
    package func recordDepthwise1D(
        in recorder: CommandRecorder, input: Tensor, kernel: Tensor, bias: Tensor, output: Tensor
    ) throws {
        guard input.shape.count == 2, kernel.shape.count == 2, kernel.shape[1] == input.shape[1],
              input.shape[1].isMultiple(of: 4)
        else {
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
            threads: MTLSize(width: channels / 4, height: frames, depth: 1))
    }
}
