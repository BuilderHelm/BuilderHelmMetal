import Accelerate
import Foundation

/// Turns 16 kHz audio into the normalized log-mel features the models were trained on.
///
/// Matches Cohere's published feature extractor. Like the original, it adds dither, a noise far too
/// quiet to hear. Without it, digital silence would give features unlike anything in the training
/// data, and the model invents text. The noise here is always the same, so results are repeatable.
final class CohereAudioFeatures: @unchecked Sendable {
    // Unchecked: every stored value is constant, and vDSP setups can be shared between threads.
    static let sampleRate = 16_000
    static let melBins = 128
    static let hopLength = 160

    private static let fftLength = 512
    private static let fftLog2: vDSP_Length = 9
    private static let windowLength = 400
    private static let frequencies = fftLength / 2 + 1
    private static let preemphasis: Float = 0.97
    private static let logGuard: Float = 0x1p-24
    private static let normEpsilon = 1e-5
    private static let ditherLevel: Float = 1e-5
    /// The frames are split between this many threads.
    private static let parts = 4

    /// A Hann window centered in the FFT frame.
    private let window: [Float]
    /// Frequencies × mel bins.
    private let filters: [Float]
    private let setup: FFTSetup
    private let dither: [Float]

    /// - Parameter maximumSamples: The longest clip that will be extracted.
    init(maximumSamples: Int) {
        let padding = (Self.fftLength - Self.windowLength) / 2
        window = (0..<Self.fftLength).map { index in
            guard (padding..<padding + Self.windowLength).contains(index) else { return 0 }
            return Float(0.5 - 0.5 * cos(2 * Double.pi * Double(index - padding) / Double(Self.windowLength - 1)))
        }
        filters = Self.makeFilters()
        guard let setup = vDSP_create_fftsetup(Self.fftLog2, FFTRadix(kFFTRadix2)) else {
            preconditionFailure("vDSP could not create a 512-point FFT")
        }
        self.setup = setup
        dither = Self.makeDither(count: maximumSamples)
    }

    deinit { vDSP_destroy_fftsetup(setup) }

    /// Returns one row of 128 values for each complete 10 ms of audio.
    ///
    /// - Parameter addsDither: Turned off only to compare with reference values, whose dither is random.
    func extract(_ samples: [Float], addsDither: Bool = true) -> [Float] {
        precondition(samples.count <= dither.count, "the clip is longer than maximumSamples")
        let frames = samples.count / Self.hopLength
        guard frames > 0 else { return [] }

        let padded = emphasize(addsDither ? vDSP.add(samples, dither[..<samples.count]) : samples)
        var mel = [Float](unsafeUninitializedCapacity: frames * Self.melBins) { mel, count in
            // Each part writes its own rows, so the parts can run at the same time.
            nonisolated(unsafe) let rows = mel.baseAddress!
            DispatchQueue.concurrentPerform(iterations: Self.parts) { part in
                let range = frames * part / Self.parts..<frames * (part + 1) / Self.parts
                guard !range.isEmpty else { return }
                let output = UnsafeMutableBufferPointer(
                    start: rows + range.lowerBound * Self.melBins, count: range.count * Self.melBins)
                extractLogMel(padded, frames: range, output: output)
            }
            count = frames * Self.melBins
        }
        normalize(&mel, frames: frames)
        return mel
    }

    private func extractLogMel(_ samples: [Float], frames: Range<Int>, output: UnsafeMutableBufferPointer<Float>) {
        let power = powerSpectrum(samples, frames: frames)
        vDSP_mmul(
            power, 1, filters, 1, output.baseAddress!, 1,
            vDSP_Length(frames.count), vDSP_Length(Self.melBins), vDSP_Length(Self.frequencies))
        var guardValue = Self.logGuard, count = Int32(output.count)
        vDSP_vsadd(output.baseAddress!, 1, &guardValue, output.baseAddress!, 1, vDSP_Length(output.count))
        vvlogf(output.baseAddress!, output.baseAddress!, &count)
    }

    /// Boosts high frequencies, and pads both ends so that frames are centered on their time.
    private func emphasize(_ samples: [Float]) -> [Float] {
        let padding = Self.fftLength / 2
        var padded = [Float](repeating: 0, count: samples.count + Self.fftLength)
        padded[padding] = samples[0]
        padded.withUnsafeMutableBufferPointer { padded in
            samples.withUnsafeBufferPointer { samples in
                var factor = -Self.preemphasis
                let first = samples.baseAddress!, output = padded.baseAddress! + padding + 1
                vDSP_vsma(first, 1, &factor, first + 1, 1, output, 1, vDSP_Length(samples.count - 1))
            }
        }
        return padded
    }

    /// Four times the power of each frequency, because vDSP returns twice the transform.
    private func powerSpectrum(_ samples: [Float], frames: Range<Int>) -> [Float] {
        let half = Self.fftLength / 2
        var power = [Float](repeating: 0, count: frames.count * Self.frequencies)
        var windowed = [Float](repeating: 0, count: Self.fftLength)
        var real = [Float](repeating: 0, count: half), imaginary = [Float](repeating: 0, count: half)
        samples.withUnsafeBufferPointer { samples in
            real.withUnsafeMutableBufferPointer { real in
                imaginary.withUnsafeMutableBufferPointer { imaginary in
                    var split = DSPSplitComplex(realp: real.baseAddress!, imagp: imaginary.baseAddress!)
                    for (index, frame) in frames.enumerated() {
                        vDSP_vmul(
                            samples.baseAddress! + frame * Self.hopLength, 1, window, 1, &windowed, 1,
                            vDSP_Length(Self.fftLength))
                        windowed.withUnsafeBytes {
                            vDSP_ctoz($0.bindMemory(to: DSPComplex.self).baseAddress!, 2, &split, 1, vDSP_Length(half))
                        }
                        vDSP_fft_zrip(setup, &split, 1, Self.fftLog2, FFTDirection(FFT_FORWARD))
                        // vDSP packs the last frequency into the first imaginary value.
                        let row = index * Self.frequencies
                        vDSP_zvmags(&split, 1, &power[row], 1, vDSP_Length(half))
                        power[row] = real[0] * real[0]
                        power[row + half] = imaginary[0] * imaginary[0]
                    }
                }
            }
        }
        return power
    }

    /// Gives each mel bin a mean of zero and a standard deviation of one over the clip.
    private func normalize(_ mel: inout [Float], frames: Int) {
        guard frames > 1 else {
            vDSP.clear(&mel)
            return
        }
        // One pass over the rows for each sum, in double precision, which float would lose.
        let bins = Self.melBins
        var means = [Double](repeating: 0, count: bins), squares = means
        mel.withUnsafeMutableBufferPointer { mel in
            for row in 0..<frames {
                for bin in 0..<bins { means[bin] += Double(mel[row * bins + bin]) }
            }
            for bin in 0..<bins { means[bin] /= Double(frames) }
            for row in 0..<frames {
                for bin in 0..<bins {
                    let difference = Double(mel[row * bins + bin]) - means[bin]
                    squares[bin] += difference * difference
                }
            }
            let factors = squares.map { 1 / (($0 / Double(frames - 1)).squareRoot() + Self.normEpsilon) }
            for row in 0..<frames {
                for bin in 0..<bins {
                    mel[row * bins + bin] = Float((Double(mel[row * bins + bin]) - means[bin]) * factors[bin])
                }
            }
        }
    }

    /// Normally distributed noise from a fixed seed.
    private static func makeDither(count: Int) -> [Float] {
        var state: UInt64 = 0
        func uniform() -> Float {
            // SplitMix64, reduced to a value above 0 and at most 1.
            state &+= 0x9E37_79B9_7F4A_7C15
            var value = state
            value = (value ^ (value >> 30)) &* 0xBF58_476D_1CE4_E5B9
            value = (value ^ (value >> 27)) &* 0x94D0_49BB_1331_11EB
            return Float(((value ^ (value >> 31)) >> 40) + 1) / Float(1 << 24)
        }
        return (0..<count).map { _ in
            ditherLevel * (-2 * log(uniform())).squareRoot() * cos(2 * Float.pi * uniform())
        }
    }

    /// Triangular filters evenly spaced on the Slaney mel scale, each with the same area.
    private static func makeFilters() -> [Float] {
        let linearLimit = 1000.0, linearLimitMel = 15.0, logStep = log(6.4) / 27
        func mel(_ hertz: Double) -> Double {
            hertz < linearLimit ? hertz * 3 / 200 : linearLimitMel + log(hertz / linearLimit) / logStep
        }
        func hertz(_ mel: Double) -> Double {
            mel < linearLimitMel ? mel * 200 / 3 : linearLimit * exp(logStep * (mel - linearLimitMel))
        }

        let nyquist = Double(sampleRate) / 2
        let edges = (0..<melBins + 2).map { hertz(mel(nyquist) * Double($0) / Double(melBins + 1)) }
        var filters = [Float](repeating: 0, count: frequencies * melBins)
        for bin in 0..<melBins {
            let (left, center, right) = (edges[bin], edges[bin + 1], edges[bin + 2])
            for index in 0..<frequencies {
                let frequency = nyquist * Double(index) / Double(frequencies - 1)
                let height = min((frequency - left) / (center - left), (right - frequency) / (right - center))
                filters[index * melBins + bin] = Float(max(0, height) * 2 / (right - left)) / 4  // See powerSpectrum.
            }
        }
        return filters
    }
}
