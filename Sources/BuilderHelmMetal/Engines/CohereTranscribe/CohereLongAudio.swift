import Accelerate
import Foundation

/// Splits audio that is longer than the model can take, and joins the transcripts of the parts.
///
/// Follows Cohere's official implementation: a part ends at the quietest 100 ms of its last five seconds.
enum CohereLongAudio {
    static let maximumSamples = CohereEncoder.maximumFeatureFrames * CohereAudioFeatures.hopLength
    private static let searchedSamples = 5 * CohereAudioFeatures.sampleRate
    private static let windowSamples = CohereAudioFeatures.sampleRate / 10
    /// The official implementation can leave a few milliseconds for the last part. The model does
    /// badly on those, so the last split comes earlier here.
    private static let minimumLastSamples = 2 * CohereAudioFeatures.sampleRate

    /// The parts of a recording, in order and without gaps.
    static func split(_ samples: [Float]) -> [Range<Int>] {
        var parts: [Range<Int>] = []
        var start = 0
        while samples.count - start > maximumSamples {
            let limit = start + maximumSamples
            let end = quietestWindow(
                in: samples, limit - searchedSamples..<min(limit, samples.count - minimumLastSamples))
            parts.append(start..<end)
            start = end
        }
        return parts + [start..<samples.count]
    }

    /// A quiet place near the middle, or nil if the halves would be too short.
    static func middle(of samples: [Float]) -> Int? {
        guard samples.count >= 2 * minimumLastSamples else { return nil }
        return quietestWindow(in: samples, samples.count / 3..<samples.count * 2 / 3)
    }

    /// Where the quietest window of a range starts.
    private static func quietestWindow(in samples: [Float], _ range: Range<Int>) -> Int {
        let starts = stride(from: range.lowerBound, to: range.upperBound - windowSamples, by: windowSamples)
        return starts.map { (start: $0, energy: vDSP.sumOfSquares(samples[$0..<$0 + windowSamples])) }
            .min { $0.energy < $1.energy }?.start ?? range.lowerBound
    }

    /// Joins transcripts with a space, or without one in languages that don't use them.
    static func join(_ transcripts: [String], language: String?) -> String {
        let parts = transcripts.filter { !$0.isEmpty }
        let isUnspaced = if let language { ["ja", "zh"].contains(language) } else { isMostlyChineseOrJapanese(parts) }
        return parts.joined(separator: isUnspaced ? "" : " ")
    }

    private static func isMostlyChineseOrJapanese(_ parts: [String]) -> Bool {
        let letters = parts.joined().unicodeScalars.filter(\.properties.isAlphabetic)
        let unspaced = letters.count { $0.properties.isIdeographic || (0x3040...0x30FF).contains($0.value) }
        return unspaced * 2 > letters.count
    }
}
