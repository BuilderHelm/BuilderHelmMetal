import BuilderHelmMetal
import Foundation
import MetalRuntime

/// Transcribes audio files with a converted model.
enum Transcription {
    struct Options {
        var modelFolder: URL
        var inputs: [URL] = []
        var language: String? = nil
        var isVerbatim = true

        /// Parses `<model folder> <file>… [--language <code>] [--clean]`, or returns nil.
        init?(_ arguments: [String]) {
            var paths: [String] = []
            var remaining = arguments[...]
            while let argument = remaining.popFirst() {
                switch argument {
                case "--clean": isVerbatim = false
                case "--language":
                    guard let code = remaining.popFirst(), CohereEngine.languages.contains(code) else { return nil }
                    language = code
                default:
                    guard !argument.hasPrefix("-") else { return nil }
                    paths.append(argument)
                }
            }
            guard paths.count >= 2 else { return nil }
            modelFolder = URL(filePath: paths[0])
            inputs = paths.dropFirst().map { URL(filePath: $0) }
        }
    }

    /// Prints the transcript of each file, and how long it took.
    static func run(_ options: Options) throws {
        let engine = try CohereEngine(modelFolder: options.modelFolder, context: try MetalContext())
        for file in options.inputs {
            let samples = try AudioFile.read(file)
            let result = try engine.transcribe(samples, language: options.language, isVerbatim: options.isVerbatim)
            print(result.text)
            let seconds = Double(samples.count) / Double(CohereEngine.sampleRate)
            let timing = result.timing
            FileHandle.standardError.write(Data(String(
                format: "%@: %.1f s of audio in %.0f ms (features %.0f, encoder %.0f, decoder %.0f)\n",
                file.lastPathComponent, seconds, timing.total.seconds * 1000, timing.features.seconds * 1000,
                timing.encoder.seconds * 1000, timing.decoder.seconds * 1000).utf8))
        }
    }

    struct ManifestEntry: Decodable {
        let id: String
        let audio: String
        let language: String?

        func audioFile(in manifest: URL) -> URL { URL(filePath: audio, relativeTo: manifest) }
    }

    /// The clips of a JSON Lines manifest. Each line has `id`, `audio` and, optionally, `language`.
    static func readManifest(_ file: URL) throws -> [ManifestEntry] {
        try String(contentsOf: file, encoding: .utf8).split(separator: "\n").map {
            try JSONDecoder().decode(ManifestEntry.self, from: Data($0.utf8))
        }
    }

    private struct Record: Encodable {
        let id: String
        let text: String
        let seconds: Double
        let featuresTime: Double
        let encoderTime: Double
        let decoderTime: Double
    }

    /// Transcribes every clip of a JSON Lines manifest and saves transcripts and times for scoring.
    static func evaluate(_ options: Options) throws {
        let manifest = options.inputs[0], output = options.inputs[1]
        let entries = try readManifest(manifest)
        let engine = try CohereEngine(modelFolder: options.modelFolder, context: try MetalContext())
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]

        var lines = Data()
        var audioSeconds = 0.0, elapsed = 0.0
        for (index, entry) in entries.enumerated() {
            let samples = try AudioFile.read(entry.audioFile(in: manifest))
            let language = entry.language ?? options.language
            // Compiling kernels and reading the weights from disk happens once, before timing starts.
            if index == 0 { _ = try engine.transcribe(samples, language: language, isVerbatim: options.isVerbatim) }
            let result = try engine.transcribe(samples, language: language, isVerbatim: options.isVerbatim)
            let record = Record(
                id: entry.id, text: result.text, seconds: Double(samples.count) / Double(CohereEngine.sampleRate),
                featuresTime: result.timing.features.seconds, encoderTime: result.timing.encoder.seconds,
                decoderTime: result.timing.decoder.seconds)
            audioSeconds += record.seconds
            elapsed += result.timing.total.seconds
            lines.append(try encoder.encode(record))
            lines.append(0x0A)
        }
        try lines.write(to: output)
        print(String(
            format: "%d clips, %.0f s of audio in %.1f s: %.1f times faster than real time",
            entries.count, audioSeconds, elapsed, audioSeconds / elapsed))
    }
}
