import Foundation
import Metal

/// Records compute work into one command buffer. Dispatches run in the order they are recorded.
package final class CommandRecorder {
    private let label: String
    private let commandBuffer: any MTLCommandBuffer
    private let encoder: any MTLComputeCommandEncoder

    fileprivate init(label: String, queue: any MTLCommandQueue) throws {
        guard let commandBuffer = queue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder()
        else { throw MetalRuntimeError.commandFailed(label: label, message: "could not create a command buffer") }
        commandBuffer.label = label
        self.label = label
        self.commandBuffer = commandBuffer
        self.encoder = encoder
    }

    /// Binds `tensors` to buffer indices 0, 1, 2…, then `parameters` to the index after them.
    package func dispatch<Parameters: BitwiseCopyable>(
        _ pipeline: any MTLComputePipelineState, tensors: [Tensor], parameters: Parameters,
        threadgroupMemory: Int? = nil, threadgroups: MTLSize, threadsPerThreadgroup: MTLSize
    ) {
        bind(pipeline, tensors: tensors, parameters: parameters)
        if let threadgroupMemory { encoder.setThreadgroupMemoryLength(threadgroupMemory, index: 0) }
        encoder.dispatchThreadgroups(threadgroups, threadsPerThreadgroup: threadsPerThreadgroup)
    }

    /// Runs one thread for each element of a grid. The bindings are the same.
    package func dispatch<Parameters: BitwiseCopyable>(
        _ pipeline: any MTLComputePipelineState, tensors: [Tensor], parameters: Parameters, threads: MTLSize
    ) {
        bind(pipeline, tensors: tensors, parameters: parameters)
        let width = pipeline.threadExecutionWidth
        encoder.dispatchThreads(
            threads, threadsPerThreadgroup: MTLSize(
                width: width, height: pipeline.maxTotalThreadsPerThreadgroup / width, depth: 1))
    }

    private func bind<Parameters: BitwiseCopyable>(
        _ pipeline: any MTLComputePipelineState, tensors: [Tensor], parameters: Parameters
    ) {
        encoder.setComputePipelineState(pipeline)
        for (index, tensor) in tensors.enumerated() {
            encoder.setBuffer(tensor.buffer, offset: tensor.byteOffset, index: index)
        }
        withUnsafeBytes(of: parameters) {
            encoder.setBytes($0.baseAddress!, length: $0.count, index: tensors.count)
        }
    }

    fileprivate func finish() throws -> CommandTiming {
        encoder.endEncoding()
        let submitted = ContinuousClock.now
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        let elapsed = ContinuousClock.now - submitted
        if let error = commandBuffer.error {
            throw MetalRuntimeError.commandFailed(label: label, message: error.localizedDescription)
        }
        return CommandTiming(
            label: label, gpu: .seconds(commandBuffer.gpuEndTime - commandBuffer.gpuStartTime), roundTrip: elapsed)
    }

    fileprivate func abandon() {
        encoder.endEncoding()
    }
}

/// How long one command buffer took.
package struct CommandTiming: Sendable {
    package let label: String
    /// Time the GPU spent running the commands.
    package let gpu: Duration
    /// Time from submission until the CPU saw the result, including scheduling.
    package let roundTrip: Duration
}

extension Duration {
    package var seconds: Double {
        Double(components.seconds) + Double(components.attoseconds) / 1e18
    }
}

extension MetalContext {
    /// Records commands, runs them and waits for the GPU to finish.
    @discardableResult
    package func run(_ label: String, _ record: (CommandRecorder) throws -> Void) throws -> CommandTiming {
        let recorder = try CommandRecorder(label: label, queue: queue)
        do {
            try record(recorder)
        } catch {
            recorder.abandon()
            throw error
        }
        return try recorder.finish()
    }
}
