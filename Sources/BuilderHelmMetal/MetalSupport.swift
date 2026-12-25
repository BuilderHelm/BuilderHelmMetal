import MetalRuntime

/// Whether this Mac can run the Metal engines.
public enum MetalSupport: Equatable, Sendable {
    case supported
    /// The engines need macOS 26 or later.
    case requiresMacOS26
    /// This Mac has no GPU with Metal 4.
    case unsupportedGPU

    /// Checks this Mac. The answer can't change while the app is running.
    public static let current: MetalSupport = {
        do {
            _ = try MetalContext()
            return .supported
        } catch MetalRuntimeError.requiresMacOS26 {
            return .requiresMacOS26
        } catch {
            return .unsupportedGPU
        }
    }()
}
