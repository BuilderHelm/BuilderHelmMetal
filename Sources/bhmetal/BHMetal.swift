import BuilderHelmMetal
import Foundation
import MetalRuntime

@main
struct BHMetal {
    static let usage = """
        usage: bhmetal <command>

          info                  Show whether this Mac can run the Metal engines
          inspect <folder>      Check a converted model and show what it contains
          transcribe <folder> <audio file>…
                                Transcribe audio files of any length and format
          evaluate <folder> <manifest.jsonl> <output.jsonl>
                                Transcribe every clip of a manifest, for scoring
          benchmark model <folder> <audio file>
                                Time each stage and kernel on one clip
          benchmark endurance <folder> <manifest.jsonl> <minutes>
                                Dictate for a long time and watch speed and memory
          benchmark multiply    Time the matrix multiplication kernels
          help                  Show this message

        transcribe and evaluate also accept:
          --language <code>     Spoken language, such as en. Detected when left out
          --clean               Leave out fillers and repetitions
        """

    static func main() async {
        do {
            let arguments = Array(CommandLine.arguments.dropFirst())
            if let command = arguments.first, ["transcribe", "evaluate"].contains(command),
               let options = Transcription.Options(Array(arguments.dropFirst())),
               command == "transcribe" || options.inputs.count == 2 {
                try command == "transcribe" ? Transcription.run(options) : Transcription.evaluate(options)
                return
            }
            switch arguments {
            case ["info"]: try info()
            case let arguments where arguments.count == 2 && arguments[0] == "inspect":
                try ArchiveInspection.run(folder: URL(filePath: arguments[1]))
            case ["benchmark", "multiply"]: try MultiplyBenchmark.run()
            case let arguments where arguments.count == 4 && arguments.starts(with: ["benchmark", "model"]):
                try ModelBenchmark.run(modelFolder: URL(filePath: arguments[2]), audio: URL(filePath: arguments[3]))
            case let arguments where arguments.count == 5 && arguments.starts(with: ["benchmark", "endurance"])
                && Double(arguments[4]) ?? 0 > 0:
                try await EnduranceBenchmark.run(
                    modelFolder: URL(filePath: arguments[2]), manifest: URL(filePath: arguments[3]),
                    minutes: Double(arguments[4])!)
            case ["help"], ["--help"], ["-h"]: print(usage)
            default:
                FileHandle.standardError.write(Data((usage + "\n").utf8))
                exit(2)
            }
        } catch {
            FileHandle.standardError.write(Data("error: \(error.localizedDescription)\n".utf8))
            exit(1)
        }
    }

    private static func info() throws {
        let version = ProcessInfo.processInfo.operatingSystemVersion
        print("macOS    \(version.majorVersion).\(version.minorVersion).\(version.patchVersion)")
        let context = try MetalContext()
        print("GPU      \(context.device.name)")
        print("Memory   \(context.device.recommendedMaxWorkingSetSize / 1_000_000_000) GB recommended for the GPU")
        print("Status   supported")
    }
}
