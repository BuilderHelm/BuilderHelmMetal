import MetalRuntime
import Testing

@Suite("Metal runtime", .enabled(if: sharedContext != nil, "needs a GPU with Metal 4"))
struct RuntimeTests {
    @Test("reports missing kernels by name")
    func missingKernels() throws {
        let kernels = try #require(sharedContext).kernels
        #expect(throws: MetalRuntimeError.missingKernelSource("Nothing")) {
            try kernels.pipeline(file: "Nothing", function: "anything")
        }
        #expect(throws: MetalRuntimeError.missingKernel(file: "MatrixMultiply", function: "nothing")) {
            try kernels.pipeline(file: "MatrixMultiply", function: "nothing")
        }
    }

    @Test("reuses compiled pipelines, including from several threads")
    func reusesPipelines() async throws {
        let kernels = try #require(sharedContext).kernels
        let identifiers = try await withThrowingTaskGroup(of: ObjectIdentifier.self) { group in
            for _ in 0..<16 {
                group.addTask {
                    ObjectIdentifier(try kernels.pipeline(file: "MatrixMultiply", function: "matrixMultiplyInt8x64"))
                }
            }
            return try await group.reduce(into: Set()) { $0.insert($1) }
        }
        #expect(identifiers.count == 1)
    }

    @Test("sizes each element type")
    func tensorSizes() throws {
        let context = try #require(sharedContext)
        let expected: [ElementType: Int] = [
            .float32: 128, .float16: 64, .int32: 128, .int8: 32, .int4: 16, .int2: 8,
        ]
        for type in ElementType.allCases {
            #expect(try context.makeTensor(shape: [4, 8], elementType: type).byteCount == expected[type])
        }
    }

    @Test("rejects shapes that can't be stored", arguments: [[], [0], [4, -1], [Int.max, 2]])
    func invalidShapes(shape: [Int]) throws {
        let context = try #require(sharedContext)
        #expect(throws: MetalRuntimeError.self) { try context.makeTensor(shape: shape, elementType: .float16) }
    }

    @Test("rejects rows of partial bytes and views outside their buffer")
    func invalidViews() throws {
        let context = try #require(sharedContext)
        #expect(throws: MetalRuntimeError.self) { try context.makeTensor(shape: [2, 3], elementType: .int4) }
        #expect(throws: MetalRuntimeError.self) { try context.makeTensor(shape: [2, 6], elementType: .int2) }

        let buffer = try context.makeTensor(shape: [16], elementType: .int8).buffer
        #expect(throws: Never.self) { try Tensor(buffer: buffer, byteOffset: 8, shape: [4], elementType: .float16) }
        for offset in [-2, 1, 10, 32] {
            #expect(throws: MetalRuntimeError.self) {
                try Tensor(buffer: buffer, byteOffset: offset, shape: [4], elementType: .float16)
            }
        }
    }

    @Test("round-trips values and rejects the wrong count")
    func tensorValues() throws {
        let context = try #require(sharedContext)
        let values: [Float16] = [1, -2, 0.5, 65504]
        let tensor = try context.makeTensor(shape: [2, 2], elementType: .float16, values: values)
        #expect(tensor.values() == values)
        #expect(throws: MetalRuntimeError.self) {
            try context.makeTensor(shape: [3], elementType: .float16, values: values)
        }
    }
}
