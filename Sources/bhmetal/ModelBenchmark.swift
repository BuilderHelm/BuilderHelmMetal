import BuilderHelmMetal
import Foundation
import MetalRuntime

/// Times one clip repeatedly, then shows which kernels take the time.
enum ModelBenchmark {
    private static let repetitions = 20
    /// The GPU slows down when it has nothing to do, as between two dictations. In seconds.
    private static let pause = 5
    private static let pausedRepetitions = 5

    static func run(modelFolder: URL, audio: URL) throws {
        let context = try MetalContext()
        let engine = try CohereEngine(modelFolder: modelFolder, context: context)
        let samples = try AudioFile.read(audio)
        // The first runs compile kernels, read weights from disk and wake the GPU.
        for _ in 0..<3 { _ = try engine.transcribe(samples, language: nil, isVerbatim: true) }
        let results = try (0..<repetitions).map { _ in
            try engine.transcribe(samples, language: nil, isVerbatim: true)
        }

        func median(_ value: (CohereEngine.Result) -> Duration) -> Double {
            results.map { value($0).seconds * 1000 }.sorted()[repetitions / 2]
        }
        let seconds = Double(samples.count) / Double(CohereEngine.sampleRate)
        let total = median(\.timing.total), decoder = median(\.timing.decoder)
        print(String(format: "%.1f s of audio, median of %d runs on %@", seconds, repetitions, context.device.name))
        print(String(format: "  total     %7.2f ms   %.0f times faster than real time", total, seconds * 1000 / total))
        print(String(format: "  features  %7.2f ms", median(\.timing.features)))
        print(String(format: "  encoder   %7.2f ms", median(\.timing.encoder)))
        print(String(
            format: "  decoder   %7.2f ms   %d tokens, %.2f ms each", decoder, results[0].tokens.count,
            decoder / Double(max(1, results[0].tokens.count))))

        for staysReady in [false, true] {
            let paused = try (0..<pausedRepetitions).map { _ in
                for _ in 0..<pause {
                    if staysReady { try engine.wake() }
                    Thread.sleep(forTimeInterval: 1)
                }
                return try engine.transcribe(samples, language: nil, isVerbatim: true).timing.total.seconds * 1000
            }.sorted()
            print(String(
                format: "  after a pause of %d s%@  %.2f ms (%.2f to %.2f)", pause,
                staysReady ? ", kept ready" : "            ", paused[pausedRepetitions / 2],
                paused[0], paused[pausedRepetitions - 1]))
        }
        print(String(format: "  GPU memory  %.2f GB", Double(context.device.currentAllocatedSize) / 1e9))

        let profiles = try (0..<10).compactMap { _ in try engine.profile(samples, position: 30) }
        printKernels("Encoder", profiles.map(\.encoder))
        printKernels("Decoder, prompt", profiles.map(\.prompt))
        printKernels("Decoder, one token", profiles.map(\.step))
    }

    /// The fastest of several profiles, which other work on the Mac disturbs least.
    private static func printKernels(_ title: String, _ profiles: [[KernelTime]]) {
        func total(_ profile: [KernelTime]) -> Double { profile.reduce(0) { $0 + $1.time.seconds * 1000 } }
        guard let best = profiles.min(by: { total($0) < total($1) }) else { return }
        print(String(format: "\n%@: %.3f ms in kernels", title, total(best)))
        for kernel in best {
            let name = kernel.kernel.padding(toLength: 24, withPad: " ", startingAt: 0)
            print(String(format: "  %@ %8.3f ms  %4d dispatches", name, kernel.time.seconds * 1000, kernel.dispatches))
        }
    }
}
