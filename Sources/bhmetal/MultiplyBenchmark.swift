import Foundation
import MetalRuntime

/// Times the matrix multiplication kernels on the layer shapes speech encoders use.
enum MultiplyBenchmark {
    private static let repetitions = 30

    static func run() throws {
        let context = try MetalContext()
        print("\(context.device.name), median of \(repetitions) runs, GPU time\n")
        print("weights   rows  columns  inner        time     TFLOP/s")
        for (rows, columns, inner) in [(125, 2304, 768), (125, 3840, 1280), (437, 3840, 1280)] {
            for weightType in [ElementType.float16, .int8, .int4] {
                let time = try measure(context, weightType: weightType, rows: rows, columns: columns, inner: inner)
                let operations = 2 * Double(rows * columns * inner)
                print(
                    weightType.rawValue.padding(toLength: 8, withPad: " ", startingAt: 0),
                    String(format: "%5d  %7d  %5d  %7.3f ms  %10.2f",
                           rows, columns, inner, time * 1000, operations / time / 1e12))
            }
        }
    }

    private static func measure(
        _ context: MetalContext, weightType: ElementType, rows: Int, columns: Int, inner: Int
    ) throws -> Double {
        let multiply = try MatrixMultiply(context: context, weightType: weightType)
        let input = try context.makeTensor(shape: [rows, inner], elementType: .float16)
        let weights = try context.makeTensor(shape: [columns, inner], elementType: weightType)
        let scales = try context.makeTensor(shape: [columns], elementType: .float32)
        let output = try context.makeTensor(shape: [rows, columns], elementType: .float16)

        // One command buffer holds several multiplications, as an encoder layer does, so the
        // GPU's start-up cost doesn't dominate.
        let perCommand = 8
        let times = try (0..<repetitions + 5).map { _ in
            try context.run("multiply") { recorder in
                for _ in 0..<perCommand {
                    try multiply.record(in: recorder, input: input, weights: weights, scales: scales, output: output)
                }
            }.gpu.seconds / Double(perCommand)
        }
        return times.dropFirst(5).sorted()[repetitions / 2]
    }
}
