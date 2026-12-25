import CryptoKit
import Foundation
import Metal

/// Tensors stored in a folder as `manifest.json` and one data file, mapped into GPU memory.
///
/// The data isn't read when the archive opens: macOS loads each page when it is first used and can
/// drop it again under memory pressure. The format is described in Documentation/WeightFormat.md.
package struct TensorArchive<Metadata: Decodable & Sendable>: Sendable {
    package let metadata: Metadata
    package let tensors: [String: Tensor]
    package let byteCount: Int

    private let data: MappedFile
    private let sha256: String

    /// Opens an archive and checks that every tensor lies inside the data file.
    /// Call `verifyChecksum` as well after copying or downloading one.
    package init(folder: URL, device: any MTLDevice) throws {
        let manifest: Manifest
        do {
            let contents = try Data(contentsOf: folder.appending(path: "manifest.json"))
            let header = try JSONDecoder().decode(Header.self, from: contents)
            guard header.format == "builderhelm-tensor-archive" else {
                throw MetalRuntimeError.invalidArchive("unknown format \(header.format)")
            }
            guard header.version == 1 else {
                throw MetalRuntimeError.invalidArchive("version \(header.version) is not supported")
            }
            manifest = try JSONDecoder().decode(Manifest.self, from: contents)
        } catch let error as MetalRuntimeError {
            throw error
        } catch {
            throw MetalRuntimeError.invalidArchive("could not read manifest.json: \(error.localizedDescription)")
        }

        // The manifest names a file beside it, never a path that leads elsewhere.
        let file = manifest.data.file
        guard !file.isEmpty, !file.contains("/"), file != ".", file != ".." else {
            throw MetalRuntimeError.invalidArchive("\(file) is not a file name")
        }
        data = try MappedFile(url: folder.appending(path: file), byteCount: manifest.data.byteCount, device: device)
        byteCount = manifest.data.byteCount
        sha256 = manifest.data.sha256
        metadata = manifest.metadata

        let buffer = data.buffer
        tensors = try Dictionary(uniqueKeysWithValues: manifest.tensors.map { name, entry in
            guard entry.offset.isMultiple(of: 256) else {
                throw MetalRuntimeError.invalidArchive("\(name) is not aligned")
            }
            let tensor = try Tensor(
                buffer: buffer, byteOffset: entry.offset, shape: entry.shape, elementType: entry.type)
            guard tensor.byteCount == entry.byteCount else {
                throw MetalRuntimeError.invalidArchive("\(name) has the wrong size")
            }
            return (name, tensor)
        })
    }

    package func tensor(_ name: String) throws -> Tensor {
        guard let tensor = tensors[name] else { throw MetalRuntimeError.missingTensor(name) }
        return tensor
    }

    /// Reads the whole data file and compares it with the checksum in the manifest.
    package func verifyChecksum() throws {
        var hash = SHA256()
        let contents = UnsafeRawBufferPointer(start: data.buffer.contents(), count: byteCount)
        for start in stride(from: 0, to: byteCount, by: 1 << 24) {
            try Task.checkCancellation()
            hash.update(bufferPointer: UnsafeRawBufferPointer(rebasing: contents[start..<min(start + 1 << 24, byteCount)]))
        }
        let digest = hash.finalize().map { String(format: "%02x", $0) }.joined()
        guard digest == sha256 else { throw MetalRuntimeError.checksumMismatch(file: data.name) }
    }

    private struct Header: Decodable {
        let format: String
        let version: Int
    }

    private struct Manifest: Decodable {
        struct DataFile: Decodable {
            let file: String
            let byteCount: Int
            let sha256: String
        }
        struct Entry: Decodable {
            let type: ElementType
            let shape: [Int]
            let offset: Int
            let byteCount: Int
        }
        let metadata: Metadata
        let data: DataFile
        let tensors: [String: Entry]
    }
}

/// A read-only file that the GPU can use without copying it. The buffer owns the mapping.
private struct MappedFile: @unchecked Sendable {
    // Unchecked: the buffer is never written to.
    let name: String
    let buffer: any MTLBuffer

    init(url: URL, byteCount: Int, device: any MTLDevice) throws {
        name = url.lastPathComponent
        let descriptor = open(url.path(percentEncoded: false), O_RDONLY | O_CLOEXEC)
        guard descriptor >= 0 else {
            throw MetalRuntimeError.invalidArchive("could not open \(name): \(String(cString: strerror(errno)))")
        }
        defer { close(descriptor) }

        var status = stat()
        guard fstat(descriptor, &status) == 0, Int(status.st_size) == byteCount else {
            throw MetalRuntimeError.invalidArchive("\(name) is incomplete")
        }
        guard byteCount > 0, byteCount.isMultiple(of: Int(getpagesize())) else {
            throw MetalRuntimeError.invalidArchive("\(name) does not end on a page boundary")
        }
        guard byteCount <= device.maxBufferLength,
              let address = mmap(nil, byteCount, PROT_READ, MAP_PRIVATE, descriptor, 0), address != MAP_FAILED
        else { throw MetalRuntimeError.allocationFailed(byteCount: byteCount) }
        guard let buffer = device.makeBuffer(
            bytesNoCopy: address, length: byteCount, options: .storageModeShared,
            deallocator: { address, length in munmap(address, length) })
        else {
            munmap(address, byteCount)
            throw MetalRuntimeError.allocationFailed(byteCount: byteCount)
        }
        self.buffer = buffer
    }
}
