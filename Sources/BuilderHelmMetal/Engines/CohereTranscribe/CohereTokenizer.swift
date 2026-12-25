import Foundation
import MetalRuntime

/// Builds the decoder's prompt and turns its tokens back into text.
struct CohereTokenizer: Sendable {
    private enum Piece: Sendable {
        case text(String)
        /// Part of a character that has no token of its own.
        case byte(UInt8)
        case special
    }

    private struct File: Decodable {
        struct AddedToken: Decodable {
            let id: Int
            let content: String
            let special: Bool
        }
        struct Model: Decodable { let vocab: [String: Int] }

        let addedTokens: [AddedToken]
        let model: Model

        enum CodingKeys: String, CodingKey {
            case addedTokens = "added_tokens"
            case model
        }
    }

    private let pieces: [Piece]
    private let specialTokens: [String: Int32]
    private let start: Int32

    init(file: URL, vocabularySize: Int, start: Int32) throws {
        let contents: File
        do {
            contents = try JSONDecoder().decode(File.self, from: Data(contentsOf: file))
        } catch {
            throw MetalRuntimeError.invalidArchive(
                "could not read \(file.lastPathComponent): \(error.localizedDescription)")
        }
        var pieces = [Piece](repeating: .special, count: vocabularySize)
        for (text, id) in contents.model.vocab where pieces.indices.contains(id) {
            if text.count == 6, text.hasPrefix("<0x"), text.hasSuffix(">"),
               let byte = UInt8(text.dropFirst(3).dropLast(), radix: 16) {
                pieces[id] = .byte(byte)
            } else {
                pieces[id] = .text(text.replacingOccurrences(of: "\u{2581}", with: " "))
            }
        }
        var specialTokens: [String: Int32] = [:]
        for token in contents.addedTokens where pieces.indices.contains(token.id) {
            if token.special { pieces[token.id] = .special }
            specialTokens[token.content] = Int32(token.id)
        }
        self.pieces = pieces
        self.specialTokens = specialTokens
        self.start = start
    }

    /// The tokens that ask for a transcript. Without a language, the model detects it.
    func prompt(language: String?, isVerbatim: Bool) throws -> [Int32] {
        let names = [
            "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", isVerbatim ? "<|verbatim|>" : "<|clean|>",
            "<|\(language ?? "unklang")|>",
        ]
        return try [start] + names.map { name in
            guard let token = specialTokens[name] else {
                throw MetalRuntimeError.invalidArchive("the tokenizer has no \(name) token")
            }
            return token
        }
    }

    func text(for tokens: some Sequence<Int32>) -> String {
        var bytes: [UInt8] = []
        for token in tokens where pieces.indices.contains(Int(token)) {
            switch pieces[Int(token)] {
            case .text(let text): bytes += Array(text.utf8)
            case .byte(let byte): bytes.append(byte)
            case .special: break
            }
        }
        return String(decoding: bytes, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
