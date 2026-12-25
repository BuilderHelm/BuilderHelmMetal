import Accelerate
import MetalRuntime
import Testing

@Suite("Matrix multiply", .enabled(if: sharedContext != nil, "needs a GPU with Metal 4"))
struct MatrixMultiplyTests {
    struct Size: CustomTestStringConvertible {
        let rows, columns, inner: Int
        var testDescription: String { "\(rows)x\(columns), inner \(inner)" }
    }

    /// One row, whole tiles, partial tiles in each direction, and an encoder-sized layer.
    static let sizes = [
        Size(rows: 1, columns: 32, inner: 64), Size(rows: 64, columns: 32, inner: 16),
        Size(rows: 65, columns: 33, inner: 34), Size(rows: 3, columns: 5, inner: 2),
        Size(rows: 130, columns: 100, inner: 768), Size(rows: 125, columns: 2304, inner: 768),
    ]

    @Test("matches the CPU", arguments: [ElementType.float16, .int8, .int4], sizes)
    func matchesCPU(weightType: ElementType, size: Size) throws {
        let context = try #require(sharedContext)
        var random = SeededGenerator(seed: 7)
        let input = (0..<size.rows * size.inner).map { _ in Float16.random(in: -1...1, using: &random) }
        let scales = (0..<size.columns).map { _ in Float.random(in: 0.001...0.01, using: &random) }

        let count = size.columns * size.inner
        let weights: [Double]
        let weightTensor: Tensor
        let shape = [size.columns, size.inner]
        switch weightType {
        case .float16:
            let values = (0..<count).map { _ in Float16.random(in: -2...2, using: &random) }
            weights = values.map(Double.init)
            weightTensor = try context.makeTensor(shape: shape, elementType: .float16, values: values)
        case .int8:
            let values = (0..<count).map { _ in Int8.random(in: -127...127, using: &random) }
            weights = values.map(Double.init)
            weightTensor = try context.makeTensor(shape: shape, elementType: .int8, values: values)
        default:
            let values = (0..<count).map { _ in Int8.random(in: -8...7, using: &random) }
            weights = values.map(Double.init)
            let packed = stride(from: 0, to: count, by: 2).map { index in
                UInt8(bitPattern: values[index]) & 0x0F | UInt8(bitPattern: values[index + 1]) << 4
            }
            weightTensor = try context.makeTensor(shape: shape, elementType: .int4, values: packed)
        }

        let inputTensor = try context.makeTensor(shape: [size.rows, size.inner], elementType: .float16, values: input)
        let scaleTensor = try context.makeTensor(shape: [size.columns], elementType: .float32, values: scales)
        let output = try context.makeTensor(shape: [size.rows, size.columns], elementType: .float16)
        let multiply = try MatrixMultiply(context: context, weightType: weightType)
        try context.run("test") {
            try multiply.record(in: $0, input: inputTensor, weights: weightTensor, scales: scaleTensor, output: output)
        }

        // The rounding error of a sum is bounded by the sum of the magnitudes, not by the result.
        let actual: [Float16] = output.values()
        let expected = Self.multiply(input.map(Double.init), weights, size: size)
        let magnitudes = Self.multiply(input.map { abs(Double($0)) }, weights.map(abs), size: size)
        var worst = 0.0
        for index in actual.indices {
            let scale = Double(scales[index % size.columns])
            let error = abs(Double(actual[index]) - expected[index] * scale)
            worst = max(worst, error / (magnitudes[index] * scale + 1e-4))
        }
        #expect(worst < 1e-3, "largest error relative to the sum of magnitudes")
    }

    /// The same product in double precision on the CPU.
    private static func multiply(_ input: [Double], _ weights: [Double], size: Size) -> [Double] {
        var columnsFirst = [Double](repeating: 0, count: weights.count)
        vDSP_mtransD(weights, 1, &columnsFirst, 1, vDSP_Length(size.inner), vDSP_Length(size.columns))
        var output = [Double](repeating: 0, count: size.rows * size.columns)
        vDSP_mmulD(
            input, 1, columnsFirst, 1, &output, 1,
            vDSP_Length(size.rows), vDSP_Length(size.columns), vDSP_Length(size.inner))
        return output
    }

    @Test("rejects mismatched shapes and types")
    func rejectsMismatches() throws {
        let context = try #require(sharedContext)
        let multiply = try MatrixMultiply(context: context, weightType: .int8)
        let input = try context.makeTensor(shape: [4, 8], elementType: .float16)
        let weights = try context.makeTensor(shape: [6, 8], elementType: .int8)
        let scales = try context.makeTensor(shape: [6], elementType: .float32)
        let output = try context.makeTensor(shape: [4, 6], elementType: .float16)
        let wrongInner = try context.makeTensor(shape: [6, 10], elementType: .int8)
        let wrongType = try context.makeTensor(shape: [6, 8], elementType: .float16)

        for candidate in [wrongInner, wrongType] {
            #expect(throws: MetalRuntimeError.self) {
                try context.run("test") {
                    try multiply.record(in: $0, input: input, weights: candidate, scales: scales, output: output)
                }
            }
        }
        // A rejected command must leave the context usable.
        try context.run("test") {
            try multiply.record(in: $0, input: input, weights: weights, scales: scales, output: output)
        }
        #expect(throws: MetalRuntimeError.self) { try MatrixMultiply(context: context, weightType: .float32) }
    }
}
