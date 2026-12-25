/// Notices when the model is stuck and writes the same few tokens over and over.
///
/// People repeat themselves too, and the model writes that down correctly. So a repetition only
/// counts as stuck once it has more tokens than anyone could have spoken during the clip.
struct CohereRepetition: Equatable {
    /// Where the repetition starts in the transcript, and the length of what is repeated.
    let start, period: Int

    /// The recent tokens that show which ones are repeated. Ordinary text has about 25 different
    /// ones among these.
    private static let recentTokens = 32
    private static let maximumDifferentTokens = 16
    /// The fastest clips of FLEURS in 14 languages have 10 tokens per second.
    private static let samplesPerToken = CohereAudioFeatures.sampleRate / 10

    init?(transcript: [Int32], samples: Int) {
        let minimum = max(Self.recentTokens, samples / Self.samplesPerToken)
        guard transcript.count >= minimum else { return nil }
        let repeated = Set(transcript.suffix(Self.recentTokens))
        guard repeated.count <= Self.maximumDifferentTokens else { return nil }
        start = transcript.lastIndex { !repeated.contains($0) }.map { $0 + 1 } ?? 0
        guard transcript.count - start >= minimum else { return nil }
        period = Self.period(of: transcript[start...])
    }

    private static func period(of repetition: ArraySlice<Int32>) -> Int {
        let exact = (1...recentTokens / 2).first { length in
            repetition.prefix(length).elementsEqual(repetition.dropFirst(length).prefix(length))
        }
        if let exact { return exact }
        // There is no fixed pattern. Count the tokens before the first one that comes again.
        var seen: Set<Int32> = []
        return repetition.prefix { seen.insert($0).inserted }.count
    }
}
