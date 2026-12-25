import BuilderHelmMetal
import Foundation
import MetalRuntime

/// Dictates for a long time, to find memory leaks, slowdowns and results that change.
enum EnduranceBenchmark {
    private static let clipCount = 100
    /// One report for this many rounds over the clips.
    private static let reports = 10

    struct ChangedTranscript: LocalizedError {
        let clip, first, now: String
        var errorDescription: String? { "\(clip) gave another transcript than before.\nFirst: \(first)\nNow: \(now)" }
    }

    /// Transcribes clips of the manifest over and over. Some transcriptions are cancelled, and some
    /// follow a pause.
    static func run(modelFolder: URL, manifest: URL, minutes: Double) async throws {
        let recognizer = try await CohereTranscribe(modelFolder: modelFolder)
        let clips = try Transcription.readManifest(manifest).shuffled().prefix(clipCount).map { entry in
            (name: entry.id, samples: try AudioFile.read(entry.audioFile(in: manifest)),
             language: entry.language.flatMap(CohereTranscribe.Language.init))
        }
        try await recognizer.prepare()

        var transcripts: [String: String] = [:]
        let clock = ContinuousClock()
        let started = clock.now, interval = Duration.seconds(minutes * 60 / Double(reports))
        print("   time  transcribed  cancelled  speed   memory  thermal state")
        for report in 1...reports {
            var audio = 0.0, elapsed = 0.0, finished = 0, cancelled = 0
            while clock.now - started < interval * report || finished == 0 {
                let clip = clips.randomElement()!
                if Int.random(in: 0..<10) == 0 { try await Task.sleep(for: .milliseconds(Int.random(in: 0...1500))) }
                let task = Task {
                    try await recognizer.transcribe(clip.samples, language: clip.language)
                }
                if Int.random(in: 0..<10) == 0 {
                    try await Task.sleep(for: .milliseconds(Int.random(in: 0...50)))
                    task.cancel()
                }
                do {
                    let transcript = try await task.value
                    let first = transcripts[clip.name, default: transcript.text]
                    guard transcript.text == first else {
                        throw ChangedTranscript(clip: clip.name, first: first, now: transcript.text)
                    }
                    transcripts[clip.name] = first
                    audio += Double(clip.samples.count) / Double(CohereTranscribe.sampleRate)
                    elapsed += transcript.processingTime.seconds
                    finished += 1
                } catch is CancellationError {
                    cancelled += 1
                }
            }
            print(String(
                format: "%4.1f min  %11d  %9d  %4.0fx  %4.0f MB  %@", (clock.now - started).seconds / 60, finished,
                cancelled, audio / elapsed, footprint(), thermalState()))
        }
    }

    /// Memory that belongs to the process, in megabytes. The mapped weights aren't part of it.
    private static func footprint() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let status = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return status == KERN_SUCCESS ? Double(info.phys_footprint) / 1e6 : .nan
    }

    private static func thermalState() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }
}
