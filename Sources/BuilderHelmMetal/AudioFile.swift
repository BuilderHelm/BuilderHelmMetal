import AVFAudio

/// Reads audio files for the command-line tool and the tests.
package enum AudioFile {
    package struct UnsupportedFormat: LocalizedError {
        let file: String
        package var errorDescription: String? { "\(file) must be 16 kHz mono audio." }
    }

    /// The samples of a 16 kHz mono file, between -1 and 1.
    package static func read(_ url: URL) throws -> [Float] {
        let file = try AVAudioFile(forReading: url)
        let format = file.processingFormat
        guard format.sampleRate == Double(CohereEngine.sampleRate), format.channelCount == 1 else {
            throw UnsupportedFormat(file: url.lastPathComponent)
        }
        guard file.length > 0 else { return [] }
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(file.length)) else {
            throw UnsupportedFormat(file: url.lastPathComponent)
        }
        try file.read(into: buffer)
        guard let samples = buffer.floatChannelData?[0] else { throw UnsupportedFormat(file: url.lastPathComponent) }
        return Array(UnsafeBufferPointer(start: samples, count: Int(buffer.frameLength)))
    }
}
