import Dispatch
import Synchronization

/// Tells work on another thread that the task waiting for it was cancelled.
final class CancellationSignal: Sendable {
    private let isCancelled = Atomic(false)

    func cancel() { isCancelled.store(true, ordering: .relaxed) }

    func check() throws {
        if isCancelled.load(ordering: .relaxed) { throw CancellationError() }
    }
}

extension DispatchQueue {
    /// Runs work that blocks its thread, such as waiting for the GPU, and passes cancellation on to it.
    /// If the task is cancelled before the work starts, it never does.
    func run<Value>(
        _ work: @escaping @Sendable (CancellationSignal) throws -> sending Value
    ) async throws -> sending Value {
        let signal = CancellationSignal()
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                async {
                    do {
                        try signal.check()
                        continuation.resume(returning: try work(signal))
                    } catch {
                        continuation.resume(throwing: error)
                    }
                }
            }
        } onCancel: {
            signal.cancel()
        }
    }
}
