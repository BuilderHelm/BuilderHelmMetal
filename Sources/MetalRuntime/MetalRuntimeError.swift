import Foundation

/// Why the GPU layer could not do what it was asked.
package enum MetalRuntimeError: Error, Equatable {
    case noDevice
    case requiresMacOS26
    case unsupportedGPU(String)
    case missingKernelSource(String)
    case kernelCompilationFailed(file: String, message: String)
    case missingKernel(file: String, function: String)
    case allocationFailed(byteCount: Int)
    case invalidShape(String)
    case invalidArchive(String)
    case checksumMismatch(file: String)
    case missingTensor(String)
    case commandFailed(label: String, message: String)
}

extension MetalRuntimeError: LocalizedError {
    package var errorDescription: String? {
        switch self {
        case .noDevice:
            "No Metal device is available."
        case .requiresMacOS26:
            "Metal tensor operations require macOS 26 or later."
        case .unsupportedGPU(let name):
            "\(name) does not support Metal 4."
        case .missingKernelSource(let file):
            "The kernel source \(file).metal is missing from the package resources."
        case .kernelCompilationFailed(let file, let message):
            "Could not compile \(file).metal: \(message)"
        case .missingKernel(let file, let function):
            "\(file).metal does not contain a kernel named \(function)."
        case .allocationFailed(let byteCount):
            "Could not allocate \(byteCount) bytes of GPU memory."
        case .invalidShape(let message):
            "Invalid tensor shape: \(message)"
        case .invalidArchive(let message):
            "Invalid tensor archive: \(message)"
        case .checksumMismatch(let file):
            "\(file) is damaged: its checksum doesn't match the manifest."
        case .missingTensor(let name):
            "The archive has no tensor named \(name)."
        case .commandFailed(let label, let message):
            "GPU command \(label) failed: \(message)"
        }
    }
}
