import Foundation
import Metal

/// Records compute work for the GPU. Dispatches run in the order they are recorded.
package final class CommandRecorder {
    private let label: String
    private let queue: any MTLCommandQueue
    private var commandBuffer: any MTLCommandBuffer
    private var encoder: (any MTLComputeCommandEncoder)?
    /// Command buffers that are already running.
    private var started: [any MTLCommandBuffer] = []
    private var firstSubmission: ContinuousClock.Instant?
    private let profiler: Profiler?
    private var needsBarrier = false
    private var isConcurrent = false

    fileprivate init(label: String, queue: any MTLCommandQueue, profiler: Profiler? = nil) throws {
        self.label = label
        self.queue = queue
        self.profiler = profiler
        commandBuffer = try Self.makeCommandBuffer(label: label, queue: queue)
        if profiler == nil { encoder = try Self.makeEncoder(label: label, commandBuffer: commandBuffer) }
    }

    private static func makeCommandBuffer(label: String, queue: any MTLCommandQueue) throws -> any MTLCommandBuffer {
        guard let commandBuffer = queue.makeCommandBuffer() else {
            throw MetalRuntimeError.commandFailed(label: label, message: "could not create a command buffer")
        }
        commandBuffer.label = label
        return commandBuffer
    }

    private static func makeEncoder(
        label: String, commandBuffer: any MTLCommandBuffer
    ) throws -> any MTLComputeCommandEncoder {
        guard let encoder = commandBuffer.makeComputeCommandEncoder(dispatchType: .concurrent) else {
            throw MetalRuntimeError.commandFailed(label: label, message: "could not create an encoder")
        }
        return encoder
    }

    /// Lets the GPU start on what has been recorded so far, while the CPU records the rest.
    ///
    /// Worth it in long recordings: a few hundred dispatches take the CPU a good part of a millisecond.
    package func startEarly() throws {
        guard profiler == nil else { return }
        let next = try Self.makeCommandBuffer(label: label, queue: queue)
        let nextEncoder = try Self.makeEncoder(label: label, commandBuffer: next)
        encoder?.endEncoding()
        firstSubmission = firstSubmission ?? .now
        commandBuffer.commit()
        started.append(commandBuffer)
        // Metal makes a command buffer wait for earlier ones that write the memory it uses.
        (commandBuffer, encoder, needsBarrier) = (next, nextEncoder, false)
    }

    /// Records dispatches that don't depend on each other, so the GPU may run them at the same time.
    /// None of them may write to memory that another one uses. Later dispatches wait for all of them.
    package func concurrently(_ record: () throws -> Void) rethrows {
        encoder?.memoryBarrier(scope: .buffers)
        needsBarrier = false
        isConcurrent = true
        defer { (needsBarrier, isConcurrent) = (true, false) }
        try record()
    }

    /// Binds `tensors` to buffer indices 0, 1, 2…, then `parameters` to the index after them.
    package func dispatch<Parameters: BitwiseCopyable>(
        _ pipeline: any MTLComputePipelineState, tensors: [Tensor], parameters: Parameters,
        threadgroupMemory: [Int] = [], threadgroups: MTLSize, threadsPerThreadgroup: MTLSize
    ) {
        encode(pipeline, tensors: tensors, parameters: parameters) { encoder in
            for (index, length) in threadgroupMemory.enumerated() {
                encoder.setThreadgroupMemoryLength((length + 15) / 16 * 16, index: index)  // Metal needs multiples of 16.
            }
            encoder.dispatchThreadgroups(threadgroups, threadsPerThreadgroup: threadsPerThreadgroup)
        }
    }

    /// Runs one thread for each element of a grid. The bindings are the same.
    package func dispatch<Parameters: BitwiseCopyable>(
        _ pipeline: any MTLComputePipelineState, tensors: [Tensor], parameters: Parameters, threads: MTLSize
    ) {
        let width = pipeline.threadExecutionWidth
        let group = MTLSize(width: width, height: pipeline.maxTotalThreadsPerThreadgroup / width, depth: 1)
        encode(pipeline, tensors: tensors, parameters: parameters) {
            $0.dispatchThreads(threads, threadsPerThreadgroup: group)
        }
    }

    private func encode<Parameters: BitwiseCopyable>(
        _ pipeline: any MTLComputePipelineState, tensors: [Tensor], parameters: Parameters,
        dispatch: (any MTLComputeCommandEncoder) -> Void
    ) {
        // When profiling, each dispatch gets an encoder of its own, because the GPU records
        // timestamps only where an encoder starts and ends.
        guard let encoder = encoder ?? profiler?.makeEncoder(in: commandBuffer, name: pipeline.label ?? "unnamed")
        else { return }
        if needsBarrier { encoder.memoryBarrier(scope: .buffers) }
        needsBarrier = !isConcurrent
        encoder.setComputePipelineState(pipeline)
        for (index, tensor) in tensors.enumerated() {
            encoder.setBuffer(tensor.buffer, offset: tensor.byteOffset, index: index)
        }
        withUnsafeBytes(of: parameters) {
            encoder.setBytes($0.baseAddress!, length: $0.count, index: tensors.count)
        }
        dispatch(encoder)
        if profiler != nil { encoder.endEncoding() }
    }

    fileprivate func finish() throws -> CommandTiming {
        try submit().wait()
    }

    fileprivate func submit() -> PendingCommand {
        encoder?.endEncoding()
        let submitted = firstSubmission ?? .now
        commandBuffer.commit()
        return PendingCommand(label: label, commandBuffers: started + [commandBuffer], submitted: submitted)
    }

    fileprivate func abandon() {
        encoder?.endEncoding()
    }
}

/// Work that was handed to the GPU and may still be running.
package struct PendingCommand {
    fileprivate let label: String
    fileprivate let commandBuffers: [any MTLCommandBuffer]
    fileprivate let submitted: ContinuousClock.Instant

    /// Waits for the GPU to finish. Only then may the CPU touch the tensors it uses.
    @discardableResult
    package func wait() throws -> CommandTiming {
        let first = commandBuffers[0], last = commandBuffers[commandBuffers.count - 1]
        last.waitUntilCompleted()
        let elapsed = ContinuousClock.now - submitted
        if let error = commandBuffers.lazy.compactMap(\.error).first {
            throw MetalRuntimeError.commandFailed(label: label, message: error.localizedDescription)
        }
        return CommandTiming(
            label: label, gpu: .seconds(last.gpuEndTime - first.gpuStartTime), roundTrip: elapsed)
    }
}

/// How long the recorded commands took.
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
        try submit(label, record).wait()
    }

    /// Records commands and starts them without waiting. Commands run in the order they are submitted.
    @discardableResult
    package func submit(_ label: String, _ record: (CommandRecorder) throws -> Void) throws -> PendingCommand {
        let recorder = try CommandRecorder(label: label, queue: queue)
        do {
            try record(recorder)
        } catch {
            recorder.abandon()
            throw error
        }
        return recorder.submit()
    }

    /// Runs commands with a timestamp around each dispatch and adds up the GPU time of each kernel.
    ///
    /// The kernels run one at a time with gaps between them, so use this to compare kernels, not
    /// to measure the total.
    package func profile(_ record: (CommandRecorder) throws -> Void) throws -> [KernelTime] {
        let profiler = try Profiler(device: device)
        let recorder = try CommandRecorder(label: "profile", queue: queue, profiler: profiler)
        try record(recorder)
        _ = try recorder.finish()
        return try profiler.results()
    }
}

/// GPU time spent in one kernel during a profile.
package struct KernelTime: Sendable {
    package let kernel: String
    package let dispatches: Int
    package let time: Duration
}

/// Collects a start and end timestamp for each dispatch.
private final class Profiler {
    private static let maximumDispatches = 2048

    private let samples: any MTLCounterSampleBuffer
    private var names: [String] = []

    init(device: any MTLDevice) throws {
        let descriptor = MTLCounterSampleBufferDescriptor()
        descriptor.sampleCount = Self.maximumDispatches * 2
        descriptor.storageMode = .shared
        guard device.supportsCounterSampling(.atStageBoundary),
              let timestamps = device.counterSets?.first(where: { $0.name == MTLCommonCounterSet.timestamp.rawValue })
        else { throw MetalRuntimeError.commandFailed(label: "profile", message: "this GPU has no timestamps") }
        descriptor.counterSet = timestamps
        samples = try device.makeCounterSampleBuffer(descriptor: descriptor)
    }

    func makeEncoder(in commandBuffer: any MTLCommandBuffer, name: String) -> (any MTLComputeCommandEncoder)? {
        guard names.count < Self.maximumDispatches else { return commandBuffer.makeComputeCommandEncoder() }
        let descriptor = MTLComputePassDescriptor()
        let attachment = descriptor.sampleBufferAttachments[0]
        attachment?.sampleBuffer = samples
        attachment?.startOfEncoderSampleIndex = names.count * 2
        attachment?.endOfEncoderSampleIndex = names.count * 2 + 1
        names.append(name)
        return commandBuffer.makeComputeCommandEncoder(descriptor: descriptor)
    }

    /// Time per kernel, longest first.
    func results() throws -> [KernelTime] {
        guard let data = try samples.resolveCounterRange(0..<names.count * 2) else { return [] }
        let stamps = data.withUnsafeBytes { Array($0.bindMemory(to: MTLCounterResultTimestamp.self)) }
        var totals: [String: (count: Int, nanoseconds: UInt64)] = [:]
        for (index, name) in names.enumerated() {
            let (start, end) = (stamps[index * 2].timestamp, stamps[index * 2 + 1].timestamp)
            guard end >= start else { continue }
            totals[name, default: (0, 0)].count += 1
            totals[name, default: (0, 0)].nanoseconds += end - start
        }
        return totals
            .map { KernelTime(kernel: $0, dispatches: $1.count, time: .nanoseconds(Int64($1.nanoseconds))) }
            .sorted { $0.time > $1.time }
    }
}
