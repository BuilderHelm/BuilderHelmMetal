import Foundation
import MetalRuntime

/// The Conformer encoder: audio features in, one vector per 80 ms out.
final class CohereEncoder {
    /// 35 seconds of audio, the most the model was trained on.
    static let maximumFeatureFrames = 3500

    private let operations: CohereOperations
    private let architecture: CohereModelDescription.Architecture
    private let subsampling: Subsampling
    private let layers: [Layer]
    private let outputNorm: Tensor
    private let rotation: Tensor
    private let workspace: Workspace

    var layerCount: Int { layers.count }

    init(context: MetalContext, operations: CohereOperations, weights: CohereWeights) throws {
        self.operations = operations
        architecture = weights.archive.metadata.architecture
        subsampling = try Subsampling(weights)
        layers = try (0..<architecture.encoder.layers).map { try Layer(weights, name: "encoder.layers.\($0)") }
        outputNorm = try weights.tensor("encoder.outputNorm")
        workspace = try Workspace(context: context, architecture: architecture)
        rotation = try context.makeRotation(
            positions: Self.frames(forFeatureFrames: Self.maximumFeatureFrames),
            headWidth: architecture.encoder.headWidth, theta: architecture.encoder.ropeTheta)
    }

    /// Each of the three convolutions halves the number of frames, rounding up.
    static func frames(forFeatureFrames count: Int) -> Int {
        (0..<3).reduce(count) { frames, _ in (frames + 1) / 2 }
    }

    /// Encodes one clip. `features` holds one row of mel bins per 10 ms.
    func record(in recorder: CommandRecorder, features: Tensor) throws -> Tensor {
        let frames = try recordSubsampling(in: recorder, features: features)
        for index in layers.indices {
            // The GPU runs the first layer while the CPU records the others.
            if index == 1 { try recorder.startEarly() }
            try recordLayer(index, in: recorder, frames: frames)
        }
        return try recordOutput(in: recorder, frames: frames)
    }

    // The stages are separate so that tests can compare each one with the reference.

    /// Runs the convolutions and returns the number of encoder frames. `state` then holds the result.
    func recordSubsampling(in recorder: CommandRecorder, features: Tensor) throws -> Int {
        guard features.shape.count == 2, features.shape[0] <= Self.maximumFeatureFrames else {
            throw MetalRuntimeError.invalidShape("features \(features.shape)")
        }
        let channels = architecture.subsamplingChannels
        var height = (features.shape[0] + 3) / 4, width = (features.shape[1] + 3) / 4
        var filtered = try workspace.filtered.view([height, width, channels])
        try operations.convolution.recordInput(
            in: recorder, input: features, firstKernel: subsampling.inputKernel, firstBias: subsampling.inputBias,
            kernel: subsampling.stages[0].kernel, bias: subsampling.stages[0].bias, output: filtered)
        var mixed = try recordPointwise(subsampling.stages[0], in: recorder, input: filtered)

        (height, width) = ((height + 1) / 2, (width + 1) / 2)
        filtered = try workspace.filtered.view([height, width, channels])
        try operations.convolution.recordDepthwise2D(
            in: recorder, input: mixed, kernel: subsampling.stages[1].kernel, bias: subsampling.stages[1].bias,
            output: filtered)
        mixed = try recordPointwise(subsampling.stages[1], in: recorder, input: filtered)
        try operations.record(
            subsampling.projection, in: recorder, input: try mixed.view([height, width * channels]),
            output: try state(frames: height))
        return height
    }

    /// Mixes the channels at every position and applies SiLU.
    private func recordPointwise(
        _ stage: Subsampling.Stage, in recorder: CommandRecorder, input: Tensor
    ) throws -> Tensor {
        let channels = input.shape[2], positions = input.shape[0] * input.shape[1]
        let mixed = try workspace.mixed.view([positions, channels])
        try operations.record(
            stage.pointwise, in: recorder, input: try input.view([positions, channels]), output: mixed)
        try operations.layers.recordSiLU(in: recorder, values: mixed)
        return try mixed.view(input.shape)
    }

    /// The activations that flow through the layers: frames × width.
    func state(frames: Int) throws -> Tensor {
        try workspace.state.view([frames, architecture.encoder.width])
    }

    func recordLayer(_ index: Int, in recorder: CommandRecorder, frames: Int) throws {
        let layer = layers[index]
        try recordFeedForward(layer.feedForward1, in: recorder, frames: frames)
        try recordAttention(layer.attention, in: recorder, frames: frames)
        try recordConvolution(layer.convolution, in: recorder, frames: frames)
        try recordFeedForward(layer.feedForward2, in: recorder, frames: frames)
    }

    func recordOutput(in recorder: CommandRecorder, frames: Int) throws -> Tensor {
        try recordNorm(outputNorm, in: recorder, frames: frames)
    }

    /// Normalizes the state into scratch memory, as every module does first.
    private func recordNorm(_ weight: Tensor, in recorder: CommandRecorder, frames: Int) throws -> Tensor {
        let normalized = try workspace.normalized.view([frames, architecture.encoder.width])
        try operations.layers.recordNorm(
            in: recorder, input: try state(frames: frames), weight: weight, epsilon: architecture.normEpsilon,
            output: normalized)
        return normalized
    }

    private func recordFeedForward(_ module: FeedForward, in recorder: CommandRecorder, frames: Int) throws {
        let width = architecture.encoder.feedForwardWidth
        let expanded = try workspace.expanded.view([frames, width * 2])
        let gated = try workspace.gated.view([frames, width])
        try operations.record(
            module.input, in: recorder, input: try recordNorm(module.norm, in: recorder, frames: frames),
            output: expanded)
        try operations.layers.recordGate(.silu, in: recorder, input: expanded, output: gated)
        // Conformer layers have two feed-forward modules that each contribute half.
        try operations.record(
            module.output, in: recorder, input: gated, output: try state(frames: frames), addingTo: 0.5)
    }

    private func recordAttention(_ module: Attention, in recorder: CommandRecorder, frames: Int) throws {
        let (heads, headWidth) = (architecture.encoder.heads, architecture.encoder.headWidth)
        let projectionWidth = heads * headWidth
        let projected = try workspace.expanded.view([frames, projectionWidth * 3])
        try operations.record(
            module.input, in: recorder, input: try recordNorm(module.norm, in: recorder, frames: frames),
            output: projected)

        let queries = try workspace.queries.view([heads, frames, headWidth])
        let keys = try workspace.keys.view([heads, frames, headWidth])
        let values = try workspace.values.view([heads, headWidth, frames])
        try recorder.concurrently {
            try operations.attention.recordSplit(
                in: recorder, input: projected, norm: .init(weight: module.queryNorm, epsilon: architecture.normEpsilon),
                rotation: rotation, layout: .headsRowsElements, output: queries)
            try operations.attention.recordSplit(
                in: recorder, input: projected, columnOffset: projectionWidth,
                norm: .init(weight: module.keyNorm, epsilon: architecture.normEpsilon),
                rotation: rotation, layout: .headsRowsElements, output: keys)
            try operations.attention.recordSplit(
                in: recorder, input: projected, columnOffset: projectionWidth * 2, layout: .headsElementsRows,
                output: values)
        }

        let scores = try workspace.scores.view([heads, frames, frames])
        let shares = try workspace.shares.view([heads, frames, frames])
        let attended = try workspace.gated.view([frames, projectionWidth])
        try operations.attentionScores.record(
            in: recorder, left: queries, right: keys, output: scores, arrangement: .separate,
            factor: 1 / Float(headWidth).squareRoot())
        try operations.attention.recordSoftmax(in: recorder, input: scores, output: shares)
        try operations.attentionOutput.record(
            in: recorder, left: shares, right: values, output: attended, arrangement: .sideBySide)
        try operations.record(
            module.output, in: recorder, input: attended, output: try state(frames: frames), addingTo: 1)
    }

    private func recordConvolution(_ module: ConvolutionModule, in recorder: CommandRecorder, frames: Int) throws {
        let width = architecture.encoder.width
        let expanded = try workspace.expanded.view([frames, width * 2])
        let gated = try workspace.gated.view([frames, width])
        let filtered = try workspace.expanded.view([frames, width])
        try operations.record(
            module.input, in: recorder, input: try recordNorm(module.norm, in: recorder, frames: frames),
            output: expanded)
        try operations.layers.recordGate(.sigmoid, in: recorder, input: expanded, output: gated)
        try operations.convolution.recordDepthwise1D(
            in: recorder, input: gated, kernel: module.kernel, bias: module.kernelBias, output: filtered)
        try operations.record(
            module.output, in: recorder, input: filtered, output: try state(frames: frames), addingTo: 1)
    }
}

// MARK: - Weights

extension CohereEncoder {
    private struct Subsampling {
        struct Stage {
            let kernel: Tensor
            let bias: Tensor
            let pointwise: Linear
        }

        let inputKernel: Tensor
        let inputBias: Tensor
        let stages: [Stage]
        let projection: Linear

        init(_ weights: CohereWeights) throws {
            let name = "encoder.subsampling"
            inputKernel = try weights.tensor("\(name).input.kernel")
            inputBias = try weights.tensor("\(name).input.bias")
            stages = try (1...2).map {
                Stage(
                    kernel: try weights.tensor("\(name).depthwise\($0).kernel"),
                    bias: try weights.tensor("\(name).depthwise\($0).bias"),
                    pointwise: try weights.linear("\(name).pointwise\($0)", hasBias: true))
            }
            projection = try weights.linear("\(name).projection", hasBias: true)
        }
    }

    private struct FeedForward {
        let norm: Tensor
        let input: Linear
        let output: Linear

        init(_ weights: CohereWeights, name: String) throws {
            norm = try weights.tensor("\(name).norm")
            input = try weights.linear("\(name).input", hasBias: true)
            output = try weights.linear("\(name).output", hasBias: true)
        }
    }

    private struct Attention {
        let norm: Tensor
        let input: Linear
        let queryNorm: Tensor
        let keyNorm: Tensor
        let output: Linear

        init(_ weights: CohereWeights, name: String) throws {
            norm = try weights.tensor("\(name).norm")
            input = try weights.linear("\(name).input", hasBias: false)
            queryNorm = try weights.tensor("\(name).queryNorm")
            keyNorm = try weights.tensor("\(name).keyNorm")
            output = try weights.linear("\(name).output", hasBias: true)
        }
    }

    private struct ConvolutionModule {
        let norm: Tensor
        let input: Linear
        let kernel: Tensor
        let kernelBias: Tensor
        let output: Linear

        init(_ weights: CohereWeights, name: String) throws {
            norm = try weights.tensor("\(name).norm")
            input = try weights.linear("\(name).input", hasBias: true)
            kernel = try weights.tensor("\(name).depthwise.kernel")
            kernelBias = try weights.tensor("\(name).depthwise.bias")
            output = try weights.linear("\(name).output", hasBias: true)
        }
    }

    private struct Layer {
        let feedForward1: FeedForward
        let attention: Attention
        let convolution: ConvolutionModule
        let feedForward2: FeedForward

        init(_ weights: CohereWeights, name: String) throws {
            feedForward1 = try FeedForward(weights, name: "\(name).feedForward1")
            attention = try Attention(weights, name: "\(name).attention")
            convolution = try ConvolutionModule(weights, name: "\(name).convolution")
            feedForward2 = try FeedForward(weights, name: "\(name).feedForward2")
        }
    }

    /// Memory for intermediate results, sized for the longest clip and reused by every layer.
    private struct Workspace {
        let filtered, mixed: Tensor
        let state, normalized, expanded, gated: Tensor
        let queries, keys, values, scores, shares: Tensor

        init(context: MetalContext, architecture: CohereModelDescription.Architecture) throws {
            func allocate(_ count: Int, _ type: ElementType = .float16) throws -> Tensor {
                try context.makeTensor(shape: [count], elementType: type)
            }
            let encoder = architecture.encoder
            let frames = CohereEncoder.frames(forFeatureFrames: CohereEncoder.maximumFeatureFrames)
            let positions = (CohereEncoder.maximumFeatureFrames + 3) / 4 * ((architecture.melBins + 3) / 4)
            filtered = try allocate(positions * architecture.subsamplingChannels)
            mixed = try allocate(positions * architecture.subsamplingChannels)
            let attentionWidth = encoder.heads * encoder.headWidth
            state = try allocate(frames * encoder.width)
            normalized = try allocate(frames * encoder.width)
            expanded = try allocate(frames * max(encoder.feedForwardWidth * 2, attentionWidth * 3, encoder.width * 2))
            gated = try allocate(frames * max(encoder.feedForwardWidth, attentionWidth, encoder.width))
            queries = try allocate(frames * attentionWidth)
            keys = try allocate(frames * attentionWidth)
            values = try allocate(frames * attentionWidth)
            scores = try allocate(encoder.heads * frames * frames, .float32)
            shares = try allocate(encoder.heads * frames * frames)
        }
    }
}
