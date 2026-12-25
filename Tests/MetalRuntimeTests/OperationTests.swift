import Foundation
import MetalRuntime
import Testing

/// Compares each operation with a direct calculation on the CPU.
@Suite("Operations", .enabled(if: sharedContext != nil, "needs a GPU with Metal 4"))
struct OperationTests {
    private let context: MetalContext
    private var random = SeededGenerator(seed: 11)

    init() throws { context = try #require(sharedContext) }

    private mutating func values(_ shape: [Int], in range: ClosedRange<Float16> = -2...2) -> [Float16] {
        (0..<shape.reduce(1, *)).map { _ in Float16.random(in: range, using: &random) }
    }

    private func tensor(_ shape: [Int], _ values: [Float16]) throws -> Tensor {
        try context.makeTensor(shape: shape, elementType: .float16, values: values)
    }

    private func floats(_ shape: [Int], _ values: [Float]) throws -> Tensor {
        try context.makeTensor(shape: shape, elementType: .float32, values: values)
    }

    private func expectClose(_ actual: Tensor, _ expected: [Double], tolerance: Double = 2e-3) {
        let actual: [Float16] = actual.values()
        #expect(actual.count == expected.count)
        let worst = zip(actual, expected).map { abs(Double($0) - $1) / max(1, abs($1)) }.max() ?? 0
        #expect(worst < tolerance)
    }

    private func silu(_ value: Double) -> Double { value / (1 + exp(-value)) }

    @Test("multiply adds a bias and accumulates")
    mutating func multiplyBiasAndAccumulation() throws {
        let (rows, columns, inner) = (70, 40, 32)
        let input = values([rows, inner]), weights = values([columns, inner]), start = values([rows, columns])
        let bias = (0..<columns).map { Float($0) / 10 }
        let output = try tensor([rows, columns], start)
        try context.run("multiply") {
            try MatrixMultiply(context: context, weightType: .float16).record(
                in: $0, input: tensor([rows, inner], input), weights: tensor([columns, inner], weights),
                scales: floats([columns], Array(repeating: 0.5, count: columns)), bias: floats([columns], bias),
                output: output, addingTo: 0.25)
        }
        let expected = (0..<rows * columns).map { index in
            let (row, column) = index.quotientAndRemainder(dividingBy: columns)
            let sum = (0..<inner).reduce(0.0) {
                $0 + Double(input[row * inner + $1]) * Double(weights[column * inner + $1])
            }
            return Double(start[index]) + 0.25 * (sum * 0.5 + Double(bias[column]))
        }
        expectClose(output, expected)
    }

    @Test("batched multiply places each matrix", arguments: [true, false])
    mutating func batchedMultiply(sideBySide: Bool) throws {
        let (batch, rows, columns, inner) = (3, 66, 33, 20)
        let left = values([batch, rows, inner]), right = values([batch, columns, inner])
        let output = try context.makeTensor(
            shape: sideBySide ? [rows, batch * columns] : [batch, rows, columns], elementType: .float16)
        try context.run("multiply") {
            try BatchedMultiply(context: context, outputType: .float16).record(
                in: $0, left: tensor([batch, rows, inner], left), right: tensor([batch, columns, inner], right),
                output: output, arrangement: sideBySide ? .sideBySide : .separate, factor: 0.5)
        }
        var expected = [Double](repeating: 0, count: batch * rows * columns)
        for b in 0..<batch {
            for r in 0..<rows {
                for c in 0..<columns {
                    let sum = (0..<inner).reduce(0.0) {
                        $0 + Double(left[(b * rows + r) * inner + $1]) * Double(right[(b * columns + c) * inner + $1])
                    }
                    let index = sideBySide ? r * batch * columns + b * columns + c : (b * rows + r) * columns + c
                    expected[index] = sum / 2
                }
            }
        }
        expectClose(output, expected)
    }

    @Test("norm divides by the root mean square")
    mutating func norm() throws {
        let (rows, width) = (5, 96)
        let input = values([rows, width]), weight = (0..<width).map { Float($0) / 50 }
        let output = try context.makeTensor(shape: [rows, width], elementType: .float16)
        try context.run("norm") {
            try LayerOperations(context: context).recordNorm(
                in: $0, input: tensor([rows, width], input), weight: floats([width], weight), epsilon: 1e-6,
                output: output)
        }
        let expected = (0..<rows * width).map { index in
            let row = index / width
            let square = (0..<width).reduce(0.0) { $0 + pow(Double(input[row * width + $1]), 2) } / Double(width)
            return Double(input[index]) / (square + 1e-6).squareRoot() * Double(weight[index % width])
        }
        expectClose(output, expected)
    }

    @Test("gates and activations")
    mutating func gates() throws {
        let (rows, width) = (3, 40)
        let input = values([rows, width * 2], in: -8...8)
        let silu = try context.makeTensor(shape: [rows, width], elementType: .float16)
        let sigmoid = try context.makeTensor(shape: [rows, width], elementType: .float16)
        let activated = try tensor([rows, width * 2], input)
        let layers = try LayerOperations(context: context)
        try context.run("gates") {
            try layers.recordGate(.silu, in: $0, input: tensor([rows, width * 2], input), output: silu)
            try layers.recordGate(.sigmoid, in: $0, input: tensor([rows, width * 2], input), output: sigmoid)
            try layers.recordSiLU(in: $0, values: activated)
        }
        let halves = (0..<rows * width).map { index in
            let start = index / width * width * 2 + index % width
            return (Double(input[start]), Double(input[start + width]))
        }
        expectClose(silu, halves.map { self.silu($0.0) * $0.1 })
        expectClose(sigmoid, halves.map { $0.0 / (1 + exp(-$0.1)) })
        expectClose(activated, input.map { self.silu(Double($0)) })
    }

    @Test("embedding looks up scaled rows")
    func embedding() throws {
        let weights = try context.makeTensor(shape: [3, 2], elementType: .int8, values: [Int8(1), 2, 3, 4, -5, 6])
        let tokens = try context.makeTensor(shape: [2], elementType: .int32, values: [Int32(2), 0])
        let output = try context.makeTensor(shape: [2, 2], elementType: .float16)
        try context.run("embedding") {
            try LayerOperations(context: context).recordEmbedding(
                in: $0, tokens: tokens, weights: weights, scales: floats([3], [0.5, 1, 2]), output: output)
        }
        #expect(output.values() == [Float16(-10), 12, 0.5, 1])
    }

    /// A 3 × 3 convolution with stride 2, where `input` gives the value at a row, column and channel.
    private func convolved(
        height: Int, width: Int, kernel: [Float], bias: [Float], input: (Int, Int, Int) -> Double
    ) -> [Double] {
        let channels = bias.count, outputWidth = (width + 1) / 2
        return (0..<(height + 1) / 2 * outputWidth * channels).map { index in
            let channel = index % channels, column = index / channels % outputWidth
            let row = index / channels / outputWidth
            var sum = Double(bias[channel])
            for y in 0..<3 {
                for x in 0..<3 {
                    let (r, c) = (row * 2 + y - 1, column * 2 + x - 1)
                    guard (0..<height).contains(r), (0..<width).contains(c) else { continue }
                    sum += input(r, c, channel) * Double(kernel[(y * 3 + x) * channels + channel])
                }
            }
            return sum
        }
    }

    @Test("depthwise convolution treats the outside as zero", arguments: [(5, 7), (6, 8), (1, 1)])
    mutating func convolutionDepthwise2D(height: Int, width: Int) throws {
        let channels = 4, input = values([height, width, channels])
        let kernel = values([3, 3, channels]).map(Float.init), bias: [Float] = [0.1, -0.2, 0.3, 0]
        let output = try context.makeTensor(
            shape: [(height + 1) / 2, (width + 1) / 2, channels], elementType: .float16)
        try context.run("convolution") {
            try Convolution(context: context).recordDepthwise2D(
                in: $0, input: tensor([height, width, channels], input), kernel: floats([3, 3, channels], kernel),
                bias: floats([channels], bias), output: output)
        }
        expectClose(output, convolved(height: height, width: width, kernel: kernel, bias: bias) {
            Double(input[($0 * width + $1) * channels + $2])
        })
    }

    /// Sizes around the 8 × 8 output positions and 16 channels that one threadgroup handles.
    @Test("input convolutions match two separate ones", arguments: [(1, 1), (5, 7), (31, 32), (33, 35), (70, 128)])
    mutating func inputConvolutions(height: Int, width: Int) throws {
        let channels = 20, input = values([height, width])
        let kernels = [values([3, 3, channels]).map(Float.init), values([3, 3, channels]).map(Float.init)]
        let biases = [values([channels]).map(Float.init), values([channels]).map(Float.init)]
        let output = try context.makeTensor(
            shape: [(height + 3) / 4, (width + 3) / 4, channels], elementType: .float16)
        try context.run("convolution") {
            try Convolution(context: context).recordInput(
                in: $0, input: tensor([height, width], input), firstKernel: floats([3, 3, channels], kernels[0]),
                firstBias: floats([channels], biases[0]), kernel: floats([3, 3, channels], kernels[1]),
                bias: floats([channels], biases[1]), output: output)
        }
        let first = convolved(height: height, width: width, kernel: kernels[0], bias: biases[0]) { row, column, _ in
            Double(input[row * width + column])
        }.map(silu)
        let (middleHeight, middleWidth) = ((height + 1) / 2, (width + 1) / 2)
        expectClose(output, convolved(
            height: middleHeight, width: middleWidth, kernel: kernels[1], bias: biases[1]
        ) { first[($0 * middleWidth + $1) * channels + $2] })
    }

    @Test("one-dimensional convolution is centered", arguments: [2, 20])
    mutating func convolution1D(frames: Int) throws {
        let (channels, size) = (8, 9)
        let input = values([frames, channels]), kernel = values([size, channels]).map(Float.init)
        let bias = (0..<channels).map { Float($0) / 4 }
        let output = try context.makeTensor(shape: [frames, channels], elementType: .float16)
        try context.run("convolution") {
            try Convolution(context: context).recordDepthwise1D(
                in: $0, input: tensor([frames, channels], input), kernel: floats([size, channels], kernel),
                bias: floats([channels], bias), output: output)
        }
        expectClose(output, (0..<frames * channels).map { index in
            let (frame, channel) = index.quotientAndRemainder(dividingBy: channels)
            return silu((0..<size).reduce(Double(bias[channel])) { sum, k in
                let source = frame + k - size / 2
                guard (0..<frames).contains(source) else { return sum }
                return sum + Double(input[source * channels + channel]) * Double(kernel[k * channels + channel])
            })
        })
    }

    @Test("splitting heads normalizes, rotates and arranges them")
    mutating func splitHeads() throws {
        let (rows, heads, width, offset, position) = (3, 2, 64, 5, 4)
        let input = values([rows, offset + heads * width]), weight = (0..<width).map { 1 + Float($0) / 64 }
        let source = try tensor([rows, offset + heads * width], input)
        let rowsFirst = try context.makeTensor(shape: [rows, heads, width], elementType: .float16)
        let headsFirst = try context.makeTensor(shape: [heads, rows, width], elementType: .float16)
        let transposed = try context.makeTensor(shape: [heads, width, rows], elementType: .float16)
        let attention = try AttentionOperations(context: context)
        let rotation = try context.makeRotation(positions: 10, headWidth: width, theta: 10_000)
        let norm = RootMeanSquareNorm(weight: try floats([width], weight), epsilon: 1e-6)
        try context.run("split") {
            try attention.recordSplit(
                in: $0, input: source, columnOffset: offset, norm: norm, rotation: rotation, firstPosition: position,
                layout: .rowsHeadsElements, output: rowsFirst)
            try attention.recordSplit(
                in: $0, input: source, columnOffset: offset, layout: .headsRowsElements, output: headsFirst)
            try attention.recordSplit(
                in: $0, input: source, columnOffset: offset, layout: .headsElementsRows, output: transposed)
        }

        func raw(_ row: Int, _ head: Int, _ i: Int) -> Double {
            Double(input[row * (offset + heads * width) + offset + head * width + i])
        }
        func normalized(_ row: Int, _ head: Int, _ i: Int) -> Double {
            let square = (0..<width).reduce(0.0) { $0 + pow(raw(row, head, $1), 2) } / Double(width)
            return raw(row, head, i) / (square + 1e-6).squareRoot() * Double(weight[i])
        }
        expectClose(rowsFirst, (0..<rows * heads * width).map { index in
            let (row, head, i) = (index / (heads * width), index / width % heads, index % width)
            let pair = i % (width / 2)
            let angle = Double(position + row) * pow(10_000, -Double(pair * 2) / Double(width))
            let (real, imaginary) = (normalized(row, head, pair), normalized(row, head, pair + width / 2))
            return i == pair
                ? real * cos(angle) - imaginary * sin(angle) : imaginary * cos(angle) + real * sin(angle)
        })
        expectClose(headsFirst, (0..<rows * heads * width).map {
            raw($0 / width % rows, $0 / (rows * width), $0 % width)
        })
        expectClose(transposed, (0..<rows * heads * width).map {
            raw($0 % rows, $0 / (rows * width), $0 / rows % width)
        })
    }

    @Test("softmax sums to one, even for large scores")
    func softmax() throws {
        let scores: [Float] = (0..<70).map { $0 == 33 ? 900 : Float($0) } + (0..<70).map { _ in -500 }
        let output = try context.makeTensor(shape: [2, 70], elementType: .float16)
        try context.run("softmax") {
            try AttentionOperations(context: context).recordSoftmax(
                in: $0, input: floats([2, 70], scores), output: output)
        }
        expectClose(output, (0..<140).map { $0 < 70 ? ($0 == 33 ? 1 : 0) : 1 / 70 }, tolerance: 1e-4)
    }

    @Test("cached attention shares key heads and hides later keys", arguments: [nil, 38], [true, false])
    mutating func cachedAttention(causalFrom: Int?, normalizes: Bool) throws {
        let (rows, heads, keyHeads, width, count) = (3, 4, 2, 64, 41)
        let queries = values([rows, heads, width]), keys = values([count, keyHeads, width])
        let stored = values([count, keyHeads, width]), weight = values([width]).map(Float.init)
        let norm = normalizes ? RootMeanSquareNorm(weight: try floats([width], weight), epsilon: 0.5) : nil
        let output = try context.makeTensor(shape: [rows, heads * width], elementType: .float16)
        try context.run("attention") {
            try AttentionOperations(context: context).recordCachedAttention(
                in: $0, queries: tensor([rows, heads, width], queries), queryNorm: norm,
                keys: tensor([count, keyHeads, width], keys),
                values: tensor([count, keyHeads, width], stored), causalFrom: causalFrom, output: output)
        }
        var expected: [Double] = []
        for row in 0..<rows {
            for head in 0..<heads {
                let visible = causalFrom.map { min(count, $0 + row + 1) } ?? count
                var query = (0..<width).map { Double(queries[(row * heads + head) * width + $0]) }
                if normalizes {
                    let factor = 1 / (query.reduce(0) { $0 + $1 * $1 } / Double(width) + 0.5).squareRoot()
                    query = zip(query, weight).map { $0 * Double($1) * factor }
                }
                func start(_ key: Int) -> Int { (key * keyHeads + head * keyHeads / heads) * width }
                let shares = (0..<visible).map { key in
                    exp((0..<width).reduce(0.0) {
                        $0 + query[$1] * Double(keys[start(key) + $1])
                    } / Double(width).squareRoot())
                }
                let sum = shares.reduce(0, +)
                expected += (0..<width).map { i in
                    (0..<visible).reduce(0.0) { $0 + shares[$1] * Double(stored[start($1) + i]) } / sum
                }
            }
        }
        expectClose(output, expected)
    }

    @Test("softmax in cached attention survives large scores in any order", arguments: [true, false])
    func cachedAttentionWithLargeScores(ascending: Bool) throws {
        // The scores are 0, 1000, 2000… times a factor, so only the largest key counts.
        let (count, width) = (100, 32)
        let order = ascending ? Array(0..<count) : (0..<count).reversed()
        let keys = order.flatMap { [Float16](repeating: Float16($0) * 4, count: width) }
        let stored = (0..<count).flatMap { [Float16](repeating: Float16($0), count: width) }
        let output = try context.makeTensor(shape: [1, width], elementType: .float16)
        try context.run("attention") {
            try AttentionOperations(context: context).recordCachedAttention(
                in: $0, queries: tensor([1, 1, width], [Float16](repeating: 40, count: width)),
                keys: tensor([count, 1, width], keys), values: tensor([count, 1, width], stored), output: output)
        }
        expectClose(output, [Double](repeating: ascending ? 99 : 0, count: width))
    }

    @Test("self-attention for one token matches the separate steps", arguments: [0, 1, 40])
    mutating func selfAttention(position: Int) throws {
        let (heads, keyHeads, width) = (4, 2, 64)
        let stored = [position + 1, keyHeads, width], epsilon: Float = 1e-6
        let projected = try tensor([1, (heads + keyHeads * 2) * width], values([1, (heads + keyHeads * 2) * width]))
        let queryNorm = RootMeanSquareNorm(
            weight: try floats([width], values([width]).map(Float.init)), epsilon: epsilon)
        let keyNorm = RootMeanSquareNorm(
            weight: try floats([width], values([width]).map(Float.init)), epsilon: epsilon)
        let rotation = try context.makeRotation(positions: 64, headWidth: width, theta: 10_000)
        let earlierKeys = values(stored), earlierValues = values(stored)
        let attention = try AttentionOperations(context: context)

        let keys = [try tensor(stored, earlierKeys), try tensor(stored, earlierKeys)]
        let storedValues = [try tensor(stored, earlierValues), try tensor(stored, earlierValues)]
        let outputs = try (0..<2).map { _ in
            try context.makeTensor(shape: [1, heads * width], elementType: .float16)
        }
        let queries = try context.makeTensor(shape: [1, heads, width], elementType: .float16)
        try context.run("attention") {
            try attention.recordSelfAttention(
                in: $0, projected: projected, queryNorm: queryNorm, keyNorm: keyNorm, rotation: rotation,
                keys: keys[0], values: storedValues[0], output: outputs[0])

            let added = [1, keyHeads, width], offset = position * keyHeads * width
            try attention.recordSplit(
                in: $0, input: projected, norm: queryNorm, rotation: rotation, firstPosition: position,
                layout: .rowsHeadsElements, output: queries)
            try attention.recordSplit(
                in: $0, input: projected, columnOffset: heads * width, norm: keyNorm, rotation: rotation,
                firstPosition: position, layout: .rowsHeadsElements, output: keys[1].view(added, offset: offset))
            try attention.recordSplit(
                in: $0, input: projected, columnOffset: (heads + keyHeads) * width, layout: .rowsHeadsElements,
                output: storedValues[1].view(added, offset: offset))
            try attention.recordCachedAttention(
                in: $0, queries: queries, keys: keys[1], values: storedValues[1], causalFrom: position,
                output: outputs[1])
        }
        func doubles(_ tensor: Tensor) -> [Double] { (tensor.values() as [Float16]).map(Double.init) }
        expectClose(outputs[0], doubles(outputs[1]))
        // The new key and value must be stored for the next token, and the others left alone.
        expectClose(keys[0], doubles(keys[1]))
        #expect(storedValues[0].values() == (storedValues[1].values() as [Float16]))
    }

    @Test("views stay inside their tensor")
    func views() throws {
        let tensor = try context.makeTensor(shape: [2, 4], elementType: .float16, values: (0..<8).map(Float16.init))
        #expect(try tensor.view([4], offset: 4).values() == [Float16(4), 5, 6, 7])
        #expect(try tensor.view([2], offset: 4).view([1], offset: 1).values() == [Float16(5)])
        for (shape, offset) in [([9], 0), ([4], 5), ([1], -1)] {
            #expect(throws: MetalRuntimeError.self) { try tensor.view(shape, offset: offset) }
        }
        // The rest of the buffer exists, but it belongs to the outer tensor.
        #expect(throws: MetalRuntimeError.self) { try tensor.view([2]).view([4]) }
    }
}
