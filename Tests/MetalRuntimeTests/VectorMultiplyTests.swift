import Foundation
import MetalRuntime
import Testing

/// Compares the decoder's products and token choice with a direct calculation on the CPU.
@Suite("Vector multiply", .enabled(if: sharedContext != nil, "needs a GPU with Metal 4"))
struct VectorMultiplyTests {
    private let context: MetalContext
    private var random = SeededGenerator(seed: 5)

    init() throws { context = try #require(sharedContext) }

    /// Weights in one of the stored formats, and the values they stand for.
    private struct Matrix {
        let weights, scales: Tensor
        let values: [Double]
    }

    private mutating func makeMatrix(_ type: ElementType, features: Int, inner: Int) throws -> Matrix {
        let count = features * inner, shape = [features, inner]
        func rowScales() -> [Float] { (0..<features).map { 0.01 + Float($0 % 7) / 500 } }
        func matrix<Value: BitwiseCopyable>(_ stored: [Value], _ numbers: [Double]) throws -> Matrix {
            let scales = rowScales()
            return Matrix(
                weights: try context.makeTensor(shape: shape, elementType: type, values: stored),
                scales: try context.makeTensor(shape: [features], elementType: .float32, values: scales),
                values: numbers.enumerated().map { $1 * Double(scales[$0 / inner]) })
        }
        switch type {
        case .float16:
            let values = (0..<count).map { _ in Float16.random(in: -9...9, using: &random) }
            return try matrix(values, values.map(Double.init))
        case .int8:
            let values = (0..<count).map { _ in Int8.random(in: -127...127, using: &random) }
            return try matrix(values, values.map(Double.init))
        case .int2:
            let codes = (0..<count).map { _ in UInt8.random(in: 0...3, using: &random) }
            let packed = stride(from: 0, to: count, by: 4).map { i in
                codes[i] | codes[i + 1] << 2 | codes[i + 2] << 4 | codes[i + 3] << 6
            }
            return try matrix(packed, codes.map { Double($0) * 2 - 3 })
        default:
            let values = (0..<count).map { _ in Int8.random(in: -8...7, using: &random) }
            let packed = stride(from: 0, to: count, by: 2).map { i in
                UInt8(bitPattern: values[i]) & 0x0F | UInt8(bitPattern: values[i + 1]) << 4
            }
            let group = VectorMultiply.int4GroupSize
            // Scales can be negative.
            let scales = (0..<count / group).map { _ in Float16.random(in: -0.1...0.1, using: &random) }
            return Matrix(
                weights: try context.makeTensor(shape: shape, elementType: .int4, values: packed),
                scales: try context.makeTensor(
                    shape: [features, inner / group], elementType: .float16, values: scales),
                values: values.enumerated().map { Double($1) * Double(scales[$0 / group]) })
        }
    }

    /// One row, a few that share a pass, and more than one pass holds.
    @Test("matches the CPU", arguments: [ElementType.float16, .int8, .int4, .int2], [1, 6, 11])
    mutating func matchesCPU(type: ElementType, rows: Int) throws {
        let (features, inner) = (72, 1056)
        let matrix = try makeMatrix(type, features: features, inner: inner)
        let input = (0..<rows * inner).map { _ in Float16.random(in: -1...1, using: &random) }
        let normWeight = (0..<inner).map { _ in Float.random(in: 0.5...2, using: &random) }
        let multiply = try VectorMultiply(context: context, weightType: type)

        for (normalizes, gates, accumulates) in [
            (false, false, false), (true, false, false), (false, true, false), (false, false, true),
            (true, true, true),
        ] {
            let columns = gates ? features / 2 : features
            let start = (0..<rows * columns).map { _ in Float16.random(in: -1...1, using: &random) }
            let output = try context.makeTensor(shape: [rows, columns], elementType: .float16, values: start)
            let norm = RootMeanSquareNorm(
                weight: try context.makeTensor(shape: [inner], elementType: .float32, values: normWeight),
                epsilon: 0.25)
            try context.run("multiply") {
                try multiply.record(
                    in: $0, input: context.makeTensor(shape: [rows, inner], elementType: .float16, values: input),
                    norm: normalizes ? norm : nil, weights: matrix.weights, scales: matrix.scales, output: output,
                    gates: gates, accumulates: accumulates)
            }

            var expected: [Double] = []
            for row in 0..<rows {
                var source = input[row * inner..<(row + 1) * inner].map(Double.init)
                if normalizes {
                    let factor = 1 / (source.reduce(0) { $0 + $1 * $1 } / Double(inner) + 0.25).squareRoot()
                    source = zip(source, normWeight).map { $0 * Double($1) * factor }
                }
                let products = (0..<features).map { feature in
                    (0..<inner).reduce(0.0) { $0 + source[$1] * matrix.values[feature * inner + $1] }
                }
                expected += (0..<columns).map { column in
                    let value = gates
                        ? products[column] / (1 + exp(-products[column])) * products[column + columns]
                        : products[column]
                    return accumulates ? Double(start[row * columns + column]) + value : value
                }
            }
            let actual: [Float16] = output.values()
            let worst = zip(actual, expected).map { abs(Double($0) - $1) / max(1, abs($1)) }.max() ?? 0
            #expect(worst < 3e-3, "normalizes \(normalizes), gates \(gates), accumulates \(accumulates)")
        }
    }

    @Test("rejects widths and rows the kernel can't handle")
    func rejectsShapes() throws {
        func record(_ type: ElementType, features: Int, inner: Int, gates: Bool) throws {
            let multiply = try VectorMultiply(context: context, weightType: type)
            try context.run("multiply") {
                try multiply.record(
                    in: $0, input: context.makeTensor(shape: [1, inner], elementType: .float16),
                    weights: context.makeTensor(shape: [features, inner], elementType: type),
                    scales: context.makeTensor(shape: [features], elementType: .float32),
                    output: context.makeTensor(shape: [1, gates ? features / 2 : features], elementType: .float16),
                    gates: gates)
            }
        }
        #expect(throws: Never.self) { try record(.int8, features: 6, inner: 64, gates: true) }
        #expect(throws: MetalRuntimeError.self) { try record(.int8, features: 6, inner: 48, gates: false) }
        #expect(throws: MetalRuntimeError.self) { try record(.int8, features: 5, inner: 64, gates: true) }
        #expect(throws: MetalRuntimeError.self) { try record(.int2, features: 6, inner: 64, gates: false) }
    }

    @Test("finds the first of the largest scores", arguments: [[0], [511], [512], [16_383], [700, 9000, 188], [40, 41]])
    func largestScore(positions: [Int]) throws {
        var scores = (0..<16_384).map { Float16($0 % 97) - 200 }
        for position in positions { scores[position] = -1 }
        let output = try context.makeTensor(shape: [1], elementType: .int32)
        try context.run("choice") {
            try TokenChoice(context: context).record(
                in: $0, scores: context.makeTensor(shape: [1, scores.count], elementType: .float16, values: scores),
                output: output)
        }
        #expect(output.values() == [Int32(positions.min()!)])
    }

    @Test("rough scores still lead to the exact choice")
    mutating func roughScores() throws {
        let (count, width) = (2048, 64)
        let choice = try TokenChoice(context: context)
        for _ in 0..<20 {
            let matrix = try makeMatrix(.int8, features: count, inner: width)
            let input = (0..<width).map { _ in Float16.random(in: -1...1, using: &random) }
            let weight = (0..<width).map { _ in Float.random(in: 0.5...2, using: &random) }
            let exact = (0..<count).map { row in
                (0..<width).reduce(0.0) {
                    $0 + Double(input[$1]) * Double(weight[$1]) * matrix.values[row * width + $1]
                }
            }
            // Enough noise to change which score is the largest, but not to drop it far down.
            let deviation = (exact.reduce(0) { $0 + $1 * $1 } / Double(count)).squareRoot()
            var rough = exact.map { Float16($0 + Double.random(in: -0.3...0.3, using: &random) * deviation) }
            let best = exact.indices.max { exact[$0] < exact[$1] }!
            // Three tokens of the same simdgroup look better than the right one.
            let highest = rough.max()!
            rough[best] = highest
            for neighbor in 1...3 {
                rough[best - best % 32 + (best + neighbor) % 32] = highest + Float16(neighbor)
            }
            let output = try context.makeTensor(shape: [1], elementType: .int32)
            try context.run("choice") {
                try choice.record(
                    in: $0, roughScores: context.makeTensor(shape: [count], elementType: .float16, values: rough),
                    input: context.makeTensor(shape: [width], elementType: .float16, values: input),
                    inputWeight: context.makeTensor(shape: [width], elementType: .float32, values: weight),
                    weights: matrix.weights, scales: matrix.scales, output: output)
            }
            #expect(output.values() == [Int32(best)])
        }
    }
}
