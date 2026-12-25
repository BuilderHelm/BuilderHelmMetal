import Foundation
import Metal

/// The GPU, its command queue and the compiled kernels. An engine keeps one for its lifetime.
package final class MetalContext: @unchecked Sendable {
    // Unchecked: the stored Metal objects are thread-safe, and `KernelLibrary` locks its own state.
    package let device: any MTLDevice
    package let kernels: KernelLibrary
    let queue: any MTLCommandQueue

    package init() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw MetalRuntimeError.noDevice }
        guard #available(macOS 26, *) else { throw MetalRuntimeError.requiresMacOS26 }
        guard device.supportsFamily(.metal4) else { throw MetalRuntimeError.unsupportedGPU(device.name) }
        guard let queue = device.makeCommandQueue() else { throw MetalRuntimeError.noDevice }
        self.device = device
        self.queue = queue
        kernels = KernelLibrary(device: device)
    }
}
