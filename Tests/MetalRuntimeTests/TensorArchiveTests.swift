import CryptoKit
import Foundation
import Metal
import MetalRuntime
import Testing

private let device = MTLCreateSystemDefaultDevice()

// These run on any Metal device, so they aren't skipped where Metal 4 is missing.
@Suite("Tensor archive", .enabled(if: device != nil, "needs a Metal device"))
struct TensorArchiveTests {
    private struct Metadata: Decodable, Sendable { let name: String }

    /// Written by Tools/archive.py, whose tests check that it still produces these exact bytes.
    @Test("reads an archive written by the Python tools")
    func pythonArchive() throws {
        let folder = try #require(Bundle.module.url(forResource: "Fixtures/archive", withExtension: nil))
        let archive = try TensorArchive<Metadata>(folder: folder, device: try #require(device))
        try archive.verifyChecksum()

        #expect(archive.metadata.name == "fixture")
        #expect(archive.tensors.count == 6)
        #expect(try archive.tensor("float32").values() == [Float(0.5), -1.25, 3])
        #expect(try archive.tensor("float16").values() == [Float16(1), -2, 0.5, 65504])
        #expect(try archive.tensor("int32").values() == [Int32(13764), -1])
        let int8 = try archive.tensor("int8")
        #expect(int8.shape == [2, 3])
        #expect(int8.values() == [Int8(-127), 0, 127, 1, 2, 3])
        // [[-8, 7], [1, -1]] with the first value of each pair in the low four bits.
        #expect(try archive.tensor("int4").values() == [UInt8(0x78), 0xF1])
        // [-3, -1, 1, 3] as the codes 0 to 3, the first one in the lowest bits.
        #expect(try archive.tensor("int2").values() == [UInt8(0b11_10_01_00)])
        #expect(throws: MetalRuntimeError.missingTensor("other")) { try archive.tensor("other") }
    }

    @Test("multiplies by weights straight from the mapped file",
          .enabled(if: sharedContext != nil, "needs a GPU with Metal 4"))
    func multipliesMappedWeights() throws {
        let context = try #require(sharedContext)
        let folder = try #require(Bundle.module.url(forResource: "Fixtures/archive", withExtension: nil))
        let weights = try TensorArchive<Metadata>(folder: folder, device: context.device).tensor("int8")
        let input = try context.makeTensor(shape: [1, 3], elementType: .float16, values: [Float16(2), 3, 4])
        let scales = try context.makeTensor(shape: [2], elementType: .float32, values: [Float(0.5), 4])
        let output = try context.makeTensor(shape: [1, 2], elementType: .float16)
        let multiply = try MatrixMultiply(context: context, weightType: .int8)
        try context.run("multiply") {
            try multiply.record(in: $0, input: input, weights: weights, scales: scales, output: output)
        }
        #expect(output.values() == [Float16(127), 80])
    }

    @Test("notices damaged data")
    func damagedData() throws {
        try withArchive { folder in
            var data = try Data(contentsOf: folder.appending(path: "tensors.bin"))
            data[5000] ^= 1
            try data.write(to: folder.appending(path: "tensors.bin"))
            let archive = try TensorArchive<Metadata>(folder: folder, device: try #require(device))
            #expect(throws: MetalRuntimeError.checksumMismatch(file: "tensors.bin")) { try archive.verifyChecksum() }
        }
    }

    @Test("rejects an incomplete data file")
    func incompleteData() throws {
        try withArchive { folder in
            let file = folder.appending(path: "tensors.bin")
            try Data(contentsOf: file).dropLast().write(to: file)
            #expect(throws: MetalRuntimeError.invalidArchive("tensors.bin is incomplete")) {
                try TensorArchive<Metadata>(folder: folder, device: try #require(device))
            }
        }
    }

    @Test("rejects manifests that can't be trusted", arguments: [
        ("\"version\": 1", "\"version\": 2"),
        ("builderhelm-tensor-archive", "something-else"),
        ("\"file\": \"tensors.bin\"", "\"file\": \"../tensors.bin\""),
        ("\"file\": \"tensors.bin\"", "\"file\": \"missing.bin\""),
        ("\"offset\": 256", "\"offset\": 16384"),
        ("\"offset\": 256", "\"offset\": -256"),
        ("\"offset\": 256", "\"offset\": 128"),
        ("\"shape\": [4]", "\"shape\": [8]"),
        ("\"shape\": [4]", "\"shape\": [4611686018427387904, 4]"),
        ("\"type\": \"float32\"", "\"type\": \"float64\""),
        ("\"name\": \"test\"", "\"other\": \"test\""),
    ])
    func invalidManifests(original: String, replacement: String) throws {
        try withArchive { folder in
            let file = folder.appending(path: "manifest.json")
            let manifest = try String(contentsOf: file, encoding: .utf8)
            #expect(manifest.contains(original))
            try Data(manifest.replacingOccurrences(of: original, with: replacement).utf8).write(to: file)
            #expect(throws: MetalRuntimeError.self) {
                try TensorArchive<Metadata>(folder: folder, device: try #require(device))
            }
        }
    }

    @Test("a tensor outlives its archive")
    func tensorOutlivesArchive() throws {
        try withArchive { folder in
            let tensor = try TensorArchive<Metadata>(folder: folder, device: try #require(device)).tensor("values")
            #expect(tensor.values() == [Float(1), 2, 3, 4])
        }
    }

    /// Runs `body` with a temporary folder holding a valid archive with one float32 tensor at byte 256.
    private func withArchive(_ body: (URL) throws -> Void) throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }

        var data = Data(count: 16384)
        [Float(1), 2, 3, 4].withUnsafeBytes { data.replaceSubrange(256..<272, with: $0) }
        let digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        let manifest = """
            {"format": "builderhelm-tensor-archive", "version": 1, "metadata": {"name": "test"},
             "data": {"file": "tensors.bin", "byteCount": 16384, "sha256": "\(digest)"},
             "tensors": {"values": {"type": "float32", "shape": [4], "offset": 256, "byteCount": 16}}}
            """
        try data.write(to: folder.appending(path: "tensors.bin"))
        try Data(manifest.utf8).write(to: folder.appending(path: "manifest.json"))
        try body(folder)
    }
}
