import AVFAudio

/// Reads audio files for the command-line tool and the tests.
package enum AudioFile {
    package struct UnsupportedFormat: LocalizedError {
        let file: String
        package var errorDescription: String? { "\(file) isn't audio that macOS can convert to 16 kHz mono." }
    }

    /// Reads any format macOS supports and converts it to 16 kHz mono, with samples between -1 and 1.
    package static func read(_ url: URL) throws -> [Float] {
        let error = UnsupportedFormat(file: url.lastPathComponent)
        let file = try AVAudioFile(forReading: url)
        guard file.length > 0 else { return [] }
        guard let input = AVAudioPCMBuffer(
            pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length))
        else { throw error }
        try file.read(into: input)

        let rate = Double(CohereEngine.sampleRate)
        if file.processingFormat.sampleRate == rate, file.processingFormat.channelCount == 1 {
            return try samples(of: input, or: error)
        }
        let frames = Double(input.frameLength) * rate / file.processingFormat.sampleRate
        guard let format = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1),
              let converter = AVAudioConverter(from: file.processingFormat, to: format),
              let output = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frames.rounded(.up)) + 1)
        else { throw error }
        converter.downmix = true
        nonisolated(unsafe) var remaining: AVAudioPCMBuffer? = input
        var failure: NSError?
        let status = converter.convert(to: output, error: &failure) { _, status in
            defer { remaining = nil }
            status.pointee = remaining == nil ? .endOfStream : .haveData
            return remaining
        }
        guard status != .error else { throw failure ?? error }
        return try samples(of: output, or: error)
    }

    private static func samples(of buffer: AVAudioPCMBuffer, or error: UnsupportedFormat) throws -> [Float] {
        guard let samples = buffer.floatChannelData?[0] else { throw error }
        return Array(UnsafeBufferPointer(start: samples, count: Int(buffer.frameLength)))
    }
}
