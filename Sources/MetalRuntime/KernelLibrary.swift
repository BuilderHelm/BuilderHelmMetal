import Foundation
import Metal

/// Compiles the package's kernel sources on first use and keeps the resulting pipelines.
///
/// macOS caches compiled kernels between launches, so only the first use after an install or
/// an update pays the full compilation time.
package final class KernelLibrary: @unchecked Sendable {
    // Unchecked: `lock` guards every mutable property.
    private struct Key: Hashable {
        let file: String
        let function: String
        let options: [Bool]
    }

    private let device: any MTLDevice
    private let lock = NSLock()
    private var libraries: [String: any MTLLibrary] = [:]
    private var pipelines: [Key: any MTLComputePipelineState] = [:]

    init(device: any MTLDevice) {
        self.device = device
    }

    /// The pipeline for `function` in `Kernels/<file>.metal`.
    ///
    /// - Parameter options: Values for the kernel's function constants 0, 1, 2…, which switch parts
    ///   of it on or off when it is compiled.
    package func pipeline(
        file: String, function: String, options: [Bool] = []
    ) throws -> any MTLComputePipelineState {
        lock.lock()
        defer { lock.unlock() }
        let key = Key(file: file, function: function, options: options)
        if let pipeline = pipelines[key] { return pipeline }

        let library = try library(file: file)
        guard library.functionNames.contains(function) else {
            throw MetalRuntimeError.missingKernel(file: file, function: function)
        }
        let constants = MTLFunctionConstantValues()
        for (index, option) in options.enumerated() {
            withUnsafeBytes(of: option) { constants.setConstantValue($0.baseAddress!, type: .bool, index: index) }
        }
        let descriptor = MTLComputePipelineDescriptor()
        descriptor.label = function
        do {
            descriptor.computeFunction = try library.makeFunction(name: function, constantValues: constants)
            let pipeline = try device.makeComputePipelineState(descriptor: descriptor, options: [], reflection: nil)
            pipelines[key] = pipeline
            return pipeline
        } catch {
            throw MetalRuntimeError.kernelCompilationFailed(file: file, message: error.localizedDescription)
        }
    }

    private func library(file: String) throws -> any MTLLibrary {
        if let library = libraries[file] { return library }
        guard let url = Bundle.module.url(forResource: file, withExtension: "metal", subdirectory: "Kernels"),
              let source = try? String(contentsOf: url, encoding: .utf8)
        else { throw MetalRuntimeError.missingKernelSource(file) }
        guard #available(macOS 26, *) else { throw MetalRuntimeError.requiresMacOS26 }

        let options = MTLCompileOptions()
        options.languageVersion = .version4_0
        do {
            let library = try device.makeLibrary(source: source, options: options)
            libraries[file] = library
            return library
        } catch {
            throw MetalRuntimeError.kernelCompilationFailed(file: file, message: error.localizedDescription)
        }
    }
}
