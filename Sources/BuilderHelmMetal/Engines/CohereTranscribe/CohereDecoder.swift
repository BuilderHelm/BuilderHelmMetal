import Foundation
import MetalRuntime

/// The Transformer decoder: writes the transcript one token at a time.
final class CohereDecoder {
    /// The prompt and transcript together, the limit in Cohere's generation settings.
    static let maximumTokens = 512

    private let operations: CohereOperations
    private let architecture: CohereModelDescription.Architecture
    private let encoderProjection: Linear
    private let embedding: Linear
    /// A smaller, less exact copy of the embedding for finding likely tokens.
    private let shortlist: Linear?
    private let layers: [Layer]
    /// Layers trained for clean transcripts only. Cohere's own models use the same ones for both styles.
    private let cleanLayers: [Layer]?
    private let outputNorm: Tensor
    private let rotation: Tensor
    private let caches: [Cache]
    private let workspace: Workspace

    /// Encoder frames available to cross-attention, set by `recordMemory`.
    private var memoryFrames = 0
    /// The layers for the current clip, set by `recordMemory`.
    private var activeLayers: [Layer]

    init(context: MetalContext, operations: CohereOperations, weights: CohereWeights, encoderFrames: Int) throws {
        self.operations = operations
        architecture = weights.archive.metadata.architecture
        encoderProjection = try weights.linear("decoder.encoderProjection", hasBias: false)
        embedding = try weights.linear("decoder.embedding", hasBias: false)
        shortlist = try weights.optionalLinear("decoder.embedding.shortlist")
        let indices = 0..<architecture.decoder.layers
        layers = try indices.map { try Layer(weights, name: "decoder.layers.\($0)") }
        cleanLayers = weights.hasTensors(in: "decoder.cleanLayers")
            ? try indices.map { try Layer(weights, name: "decoder.cleanLayers.\($0)") } : nil
        activeLayers = layers
        outputNorm = try weights.tensor("decoder.outputNorm")
        rotation = try context.makeRotation(
            positions: Self.maximumTokens, headWidth: architecture.decoder.headWidth,
            theta: architecture.decoder.ropeTheta)
        let decoder = architecture.decoder
        caches = try layers.map { _ in
            try Cache(context: context, decoder: decoder, tokens: Self.maximumTokens, frames: encoderFrames)
        }
        workspace = try Workspace(
            context: context, decoder: decoder, rows: max(Self.maximumTokens, encoderFrames))
    }

    /// Starts a clip: computes the keys and values that every layer reads from the encoder's output.
    ///
    /// - Parameter isVerbatim: Chooses the layers for this and all following steps of the clip.
    func recordMemory(in recorder: CommandRecorder, encoderOutput: Tensor, isVerbatim: Bool) throws {
        activeLayers = isVerbatim ? layers : cleanLayers ?? layers
        let decoder = architecture.decoder
        let frames = encoderOutput.shape[0], attentionWidth = decoder.heads * decoder.headWidth
        let projected = try workspace.state.view([frames, decoder.width])
        try operations.record(encoderProjection, in: recorder, input: encoderOutput, output: projected)
        for (layer, cache) in zip(activeLayers, caches) {
            let pairs = try workspace.expanded.view([frames, attentionWidth * 2])
            try operations.record(layer.crossAttention.memory, in: recorder, input: projected, output: pairs)
            let shape = [frames, decoder.heads, decoder.headWidth]
            try operations.attention.recordSplit(
                in: recorder, input: pairs,
                norm: norm(layer.crossAttention.keyNorm),
                layout: .rowsHeadsElements, output: try cache.memoryKeys.view(shape))
            try operations.attention.recordSplit(
                in: recorder, input: pairs, columnOffset: attentionWidth, layout: .rowsHeadsElements,
                output: try cache.memoryValues.view(shape))
        }
        memoryFrames = frames
    }

    /// Runs `tokens`, the first of which is at `position`, and returns one vector for each.
    /// Positions before that must have been run already for the same clip.
    func record(in recorder: CommandRecorder, tokens: Tensor, position: Int) throws -> Tensor {
        let decoder = architecture.decoder
        let rows = tokens.elementCount
        guard position >= 0, position + rows <= Self.maximumTokens, memoryFrames > 0 else {
            throw MetalRuntimeError.invalidShape("\(rows) tokens at position \(position)")
        }
        let state = try workspace.state.view([rows, decoder.width])
        try operations.layers.recordEmbedding(
            in: recorder, tokens: tokens, weights: embedding.weight, scales: embedding.scale, output: state)
        for (layer, cache) in zip(activeLayers, caches) {
            try recordSelfAttention(layer.selfAttention, cache, in: recorder, state: state, position: position)
            try recordCrossAttention(layer.crossAttention, cache, in: recorder, state: state)
            try recordFeedForward(layer.feedForward, in: recorder, state: state)
        }
        return state
    }

    /// Scores every token of the vocabulary for each row of the decoder's output.
    func recordLogits(in recorder: CommandRecorder, input: Tensor, output: Tensor) throws {
        try operations.recordFew(embedding, in: recorder, input: input, norm: norm(outputNorm), output: output)
    }

    /// Picks the most likely token after one row of the decoder's output.
    ///
    /// - Parameter scores: Scratch memory for one float16 per token of the vocabulary.
    func recordChoice(in recorder: CommandRecorder, input: Tensor, scores: Tensor, output: Tensor) throws {
        guard let shortlist else {
            try recordLogits(in: recorder, input: input, output: scores)
            return try operations.tokenChoice.record(in: recorder, scores: scores, output: output)
        }
        try operations.recordFew(shortlist, in: recorder, input: input, norm: norm(outputNorm), output: scores)
        // The rest of the normalization is one factor for all scores, which doesn't change the order.
        try operations.tokenChoice.record(
            in: recorder, roughScores: scores, input: input, inputWeight: outputNorm, weights: embedding.weight,
            scales: embedding.scale, output: output)
    }

    private func norm(_ weight: Tensor) -> RootMeanSquareNorm {
        RootMeanSquareNorm(weight: weight, epsilon: architecture.normEpsilon)
    }

    private func recordSelfAttention(
        _ module: SelfAttention, _ cache: Cache, in recorder: CommandRecorder, state: Tensor, position: Int
    ) throws {
        let decoder = architecture.decoder, rows = state.shape[0]
        let queryWidth = decoder.heads * decoder.headWidth
        let keyWidth = decoder.keyValueHeads * decoder.headWidth
        let projected = try workspace.expanded.view([rows, queryWidth + keyWidth * 2])
        try operations.recordFew(
            module.input, in: recorder, input: state, norm: norm(module.norm), output: projected)

        let stored = [position + rows, decoder.keyValueHeads, decoder.headWidth]
        let keys = try cache.keys.view(stored), values = try cache.values.view(stored)
        let attended = try workspace.gated.view([rows, queryWidth])
        if rows == 1 {
            try operations.attention.recordSelfAttention(
                in: recorder, projected: projected, queryNorm: norm(module.queryNorm), keyNorm: norm(module.keyNorm),
                rotation: rotation, keys: keys, values: values, output: attended)
        } else {
            let queries = try workspace.queries.view([rows, decoder.heads, decoder.headWidth])
            let added = [rows, decoder.keyValueHeads, decoder.headWidth]
            try recorder.concurrently {
                try operations.attention.recordSplit(
                    in: recorder, input: projected, norm: norm(module.queryNorm),
                    rotation: rotation, firstPosition: position, layout: .rowsHeadsElements, output: queries)
                try operations.attention.recordSplit(
                    in: recorder, input: projected, columnOffset: queryWidth, norm: norm(module.keyNorm),
                    rotation: rotation, firstPosition: position, layout: .rowsHeadsElements,
                    output: try cache.keys.view(added, offset: position * keyWidth))
                try operations.attention.recordSplit(
                    in: recorder, input: projected, columnOffset: queryWidth + keyWidth, layout: .rowsHeadsElements,
                    output: try cache.values.view(added, offset: position * keyWidth))
            }
            try operations.attention.recordCachedAttention(
                in: recorder, queries: queries, keys: keys, values: values, causalFrom: position, output: attended)
        }
        try operations.recordFew(module.output, in: recorder, input: attended, output: state, accumulates: true)
    }

    private func recordCrossAttention(
        _ module: CrossAttention, _ cache: Cache, in recorder: CommandRecorder, state: Tensor
    ) throws {
        let decoder = architecture.decoder, rows = state.shape[0]
        let queries = try workspace.queries.view([rows, decoder.heads * decoder.headWidth])
        try operations.recordFew(
            module.query, in: recorder, input: state, norm: norm(module.norm), output: queries)

        let memory = [memoryFrames, decoder.heads, decoder.headWidth]
        let attended = try workspace.gated.view([rows, decoder.heads * decoder.headWidth])
        try operations.attention.recordCachedAttention(
            in: recorder, queries: try queries.view([rows, decoder.heads, decoder.headWidth]),
            queryNorm: norm(module.queryNorm), keys: try cache.memoryKeys.view(memory),
            values: try cache.memoryValues.view(memory), output: attended)
        try operations.recordFew(module.output, in: recorder, input: attended, output: state, accumulates: true)
    }

    private func recordFeedForward(_ module: FeedForward, in recorder: CommandRecorder, state: Tensor) throws {
        let rows = state.shape[0], width = architecture.decoder.feedForwardWidth
        let gated = try workspace.gated.view([rows, width])
        try operations.recordFew(
            module.input, in: recorder, input: state, norm: norm(module.norm), output: gated, gates: true)
        try operations.recordFew(module.output, in: recorder, input: gated, output: state, accumulates: true)
    }
}

// MARK: - Weights and memory

extension CohereDecoder {
    private struct SelfAttention {
        let norm, queryNorm, keyNorm: Tensor
        let input, output: Linear

        init(_ weights: CohereWeights, name: String) throws {
            norm = try weights.tensor("\(name).norm")
            queryNorm = try weights.tensor("\(name).queryNorm")
            keyNorm = try weights.tensor("\(name).keyNorm")
            input = try weights.linear("\(name).input", hasBias: false)
            output = try weights.linear("\(name).output", hasBias: false)
        }
    }

    private struct CrossAttention {
        let norm, queryNorm, keyNorm: Tensor
        let query, memory, output: Linear

        init(_ weights: CohereWeights, name: String) throws {
            norm = try weights.tensor("\(name).norm")
            queryNorm = try weights.tensor("\(name).queryNorm")
            keyNorm = try weights.tensor("\(name).keyNorm")
            query = try weights.linear("\(name).query", hasBias: false)
            memory = try weights.linear("\(name).memory", hasBias: false)
            output = try weights.linear("\(name).output", hasBias: false)
        }
    }

    private struct FeedForward {
        let norm: Tensor
        let input, output: Linear

        init(_ weights: CohereWeights, name: String) throws {
            norm = try weights.tensor("\(name).norm")
            input = try weights.linear("\(name).input", hasBias: false)
            output = try weights.linear("\(name).output", hasBias: false)
        }
    }

    private struct Layer {
        let selfAttention: SelfAttention
        let crossAttention: CrossAttention
        let feedForward: FeedForward

        init(_ weights: CohereWeights, name: String) throws {
            selfAttention = try SelfAttention(weights, name: "\(name).selfAttention")
            crossAttention = try CrossAttention(weights, name: "\(name).crossAttention")
            feedForward = try FeedForward(weights, name: "\(name).feedForward")
        }
    }

    /// One layer's keys and values for the tokens so far and for the encoder's output.
    private struct Cache {
        let keys, values, memoryKeys, memoryValues: Tensor

        init(
            context: MetalContext, decoder: CohereModelDescription.Decoder, tokens: Int, frames: Int
        ) throws {
            let own = [tokens, decoder.keyValueHeads, decoder.headWidth]
            let memory = [frames, decoder.heads, decoder.headWidth]
            keys = try context.makeTensor(shape: own, elementType: .float16)
            values = try context.makeTensor(shape: own, elementType: .float16)
            memoryKeys = try context.makeTensor(shape: memory, elementType: .float16)
            memoryValues = try context.makeTensor(shape: memory, elementType: .float16)
        }
    }

    private struct Workspace {
        let state, expanded, gated, queries: Tensor

        init(context: MetalContext, decoder: CohereModelDescription.Decoder, rows: Int) throws {
            func allocate(_ width: Int) throws -> Tensor {
                try context.makeTensor(shape: [rows * width], elementType: .float16)
            }
            let attentionWidth = decoder.heads * decoder.headWidth
            state = try allocate(decoder.width)
            expanded = try allocate(attentionWidth * 3)
            gated = try allocate(max(decoder.feedForwardWidth, attentionWidth))
            queries = try allocate(attentionWidth)
        }
    }
}
