import Foundation
import Metal
import MetalRuntime

/// Opens a converted model, checks it against its checksum and summarizes it.
enum ArchiveInspection {
    private struct Model: Decodable {
        struct Source: Decodable {
            let repository: String
            let revision: String
        }
        let model: String
        let precision: String
        let source: Source
    }

    static func run(folder: URL) throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw MetalRuntimeError.noDevice }
        let clock = ContinuousClock()
        var archive: TensorArchive<Model>?
        let opening = try clock.measure { archive = try TensorArchive(folder: folder, device: device) }
        guard let archive else { return }
        let verifying = try clock.measure { try archive.verifyChecksum() }

        let model = archive.metadata
        print("Model      \(model.model), \(model.precision)")
        print("Source     \(model.source.repository) at \(model.source.revision.prefix(12))")
        print("Size       \((Double(archive.byteCount) / 1e9).formatted(.number.precision(.fractionLength(2)))) GB")
        for (type, tensors) in Dictionary(grouping: archive.tensors.values, by: \.elementType)
            .sorted(by: { $0.key.rawValue < $1.key.rawValue }) {
            let bytes = Double(tensors.reduce(0) { $0 + $1.byteCount }) / 1e6
            let name = type.rawValue.padding(toLength: 9, withPad: " ", startingAt: 0)
            print("  \(name)\(tensors.count) tensors, \(bytes.formatted(.number.precision(.fractionLength(1)))) MB")
        }
        print("Opened in  \(opening.formatted(.units(allowed: [.milliseconds], fractionalPart: .show(length: 1))))")
        print("Checksum   matches (\(verifying.formatted(.units(allowed: [.milliseconds]))))")
    }
}
