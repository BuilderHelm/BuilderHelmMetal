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

/// Gets the GPU ready for work, so that the work itself doesn't have to wait.
///
/// An idle GPU takes milliseconds to get going. Within three seconds of a model's last use, macOS also
/// unmaps its weights from the GPU, and mapping two gigabytes again takes about 45 ms on an M5.
package struct GPUWaker: Sendable {
    private let pipeline: any MTLComputePipelineState
    private let scratch: Tensor
    private let weights: Tensor

    /// - Parameter weights: Any tensor in the model's file. Using a part of a buffer maps all of it.
    package init(context: MetalContext, weights: Tensor) throws {
        self.weights = weights
        // A memory copy or fill doesn't do, because it runs on another part of the GPU.
        pipeline = try context.kernels.pipeline(file: "Wake", function: "wake")
        scratch = try context.makeTensor(shape: [16_384], elementType: .int32)
    }

    /// Starts a trivial task and returns without waiting for it.
    package func wake(_ context: MetalContext) throws {
        try context.submit("wake") {
            $0.dispatch(
                pipeline, tensors: [scratch, weights], parameters: UInt32(0),
                threads: MTLSize(width: scratch.elementCount, height: 1, depth: 1))
        }
    }
}
