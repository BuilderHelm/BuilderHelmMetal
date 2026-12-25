import BuilderHelmMetal
import Foundation
import MetalRuntime

@main
struct BHMetal {
    static let usage = """
        usage: bhmetal <command>

          info                  Show whether this Mac can run the Metal engines
          benchmark multiply    Time the matrix multiplication kernels
          help                  Show this message
        """

    static func main() {
        do {
            switch Array(CommandLine.arguments.dropFirst()) {
            case ["info"]: try info()
            case ["benchmark", "multiply"]: try MultiplyBenchmark.run()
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
