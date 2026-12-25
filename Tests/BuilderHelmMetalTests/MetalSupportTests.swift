import BuilderHelmMetal
import Testing

@Test("reports an older macOS as the reason before the GPU")
func metalSupport() {
    if #available(macOS 26, *) {
        #expect(MetalSupport.current != .requiresMacOS26)
    } else {
        #expect(MetalSupport.current == .requiresMacOS26)
    }
}
