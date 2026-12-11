import CTigerFFI
import Foundation

public enum TigerBridgeError: Error, LocalizedError, Sendable {
    case engineInitFailed(dataDir: String)
    case nullResponse(function: String)
    case encodingFailed(String)
    case decodingFailed(String)

    public var errorDescription: String? {
        switch self {
        case let .engineInitFailed(dataDir): "Failed to initialize TigerEngine from \(dataDir)"
        case let .nullResponse(fn): "FFI function \(fn) returned NULL"
        case let .encodingFailed(reason): "Failed to encode JSON: \(reason)"
        case let .decodingFailed(reason): "Failed to decode JSON: \(reason)"
        }
    }
}

public struct CandidateView: Decodable, Sendable, Equatable {
    public let text: String
    public let comment: String?
}

public enum InputMode: String, Decodable, Sendable {
    case idle
    case dualTrack = "dual_track"
    case capSpan = "cap_span"
    case verbatimSpan = "verbatim_span"
    case reverseLookup = "reverse_lookup"
    case quickSymbol = "quick_symbol"
}

public struct PreeditSegment: Decodable, Sendable, Equatable {
    public let display: String
    public let frozen: Bool
    public let style: String
}

public enum KeyAction: Encodable, Sendable, Equatable {
    case char(Character)
    case backspace
    case space
    case enter
    case escape
    case selectCandidate(index: Int)
    case pageNext
    case pagePrev

    private enum CodingKeys: String, CodingKey { case type, ch, index }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case let .char(ch):
            try c.encode("char", forKey: .type)
            try c.encode(String(ch), forKey: .ch)
        case .backspace: try c.encode("backspace", forKey: .type)
        case .space: try c.encode("space", forKey: .type)
        case .enter: try c.encode("enter", forKey: .type)
        case .escape: try c.encode("escape", forKey: .type)
        case let .selectCandidate(index):
            try c.encode("select_candidate", forKey: .type)
            try c.encode(index, forKey: .index)
        case .pageNext: try c.encode("page_next", forKey: .type)
        case .pagePrev: try c.encode("page_prev", forKey: .type)
        }
    }
}

public struct SessionSnapshot: Decodable, Sendable, Equatable {
    public let committed: String?
    public let rawDisplay: String
    public let mode: InputMode
    public let preeditSegments: [PreeditSegment]
    public let candidates: [CandidateView]
    public let pageIndex: Int
    public let totalPages: Int
    public let revision: UInt64
    public let neuralPending: Bool

    private enum CodingKeys: String, CodingKey {
        case committed, rawDisplay, mode, preeditSegments, candidates, pageIndex, totalPages, revision, neuralPending
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        committed = try c.decodeIfPresent(String.self, forKey: .committed)
        rawDisplay = try c.decode(String.self, forKey: .rawDisplay)
        mode = try c.decode(InputMode.self, forKey: .mode)
        preeditSegments = try c.decode([PreeditSegment].self, forKey: .preeditSegments)
        candidates = try c.decode([CandidateView].self, forKey: .candidates)
        pageIndex = try c.decodeIfPresent(Int.self, forKey: .pageIndex) ?? 0
        totalPages = try c.decodeIfPresent(Int.self, forKey: .totalPages) ?? 1
        revision = try c.decodeIfPresent(UInt64.self, forKey: .revision) ?? 0
        neuralPending = try c.decodeIfPresent(Bool.self, forKey: .neuralPending) ?? false
    }
}

public struct PollRefinedResponse: Decodable, Sendable, Equatable {
    public let ready: Bool
    public let snapshot: SessionSnapshot?
}

public struct EngineStats: Decodable, Sendable, Equatable {
    public let tigerCharCount: Int
    public let enWordCount: Int
    public let zhPhraseCount: Int
}

public final class TigerEngineBridge: @unchecked Sendable {
    private let handle: OpaquePointer
    private let encoder = JSONEncoder()
    private let decoder: JSONDecoder = {
        let d = JSONDecoder()
        d.keyDecodingStrategy = .convertFromSnakeCase
        return d
    }()

    public init(dataDir: String, userDir: String? = nil) throws {
        let rawHandle: OpaquePointer? = dataDir.withCString { cDataDir in
            if let userDir, !userDir.isEmpty {
                return userDir.withCString { tiger_engine_new_with_user_dir(cDataDir, $0) }
            }
            return tiger_engine_new_with_user_dir(cDataDir, nil)
        }
        guard let rawHandle else {
            throw TigerBridgeError.engineInitFailed(dataDir: dataDir)
        }
        self.handle = rawHandle
    }

    deinit { tiger_engine_free(handle) }

    public func createSession() -> UInt64 { tiger_session_create(handle) }

    @discardableResult
    public func destroySession(_ sessionId: UInt64) -> Bool {
        tiger_session_destroy(handle, sessionId)
    }

    public func processKey(
        sessionId: UInt64,
        action: KeyAction,
        secureInput: Bool = false
    ) throws -> SessionSnapshot {
        guard let jsonStr = String(data: try encoder.encode(action), encoding: .utf8) else {
            throw TigerBridgeError.encodingFailed("UTF-8 conversion failed")
        }
        let rawPtr = jsonStr.withCString { tiger_process_key_json(handle, sessionId, $0, secureInput) }
        return try decode(SessionSnapshot.self, ptr: rawPtr, fn: "tiger_process_key_json")
    }

    public func processKeyFast(
        sessionId: UInt64,
        action: KeyAction,
        secureInput: Bool = false
    ) throws -> SessionSnapshot {
        guard let jsonStr = String(data: try encoder.encode(action), encoding: .utf8) else {
            throw TigerBridgeError.encodingFailed("UTF-8 conversion failed")
        }
        let rawPtr = jsonStr.withCString { tiger_process_key_fast_json(handle, sessionId, $0, secureInput) }
        return try decode(SessionSnapshot.self, ptr: rawPtr, fn: "tiger_process_key_fast_json")
    }

    public func pollRefined(sessionId: UInt64, afterRevision: UInt64) throws -> PollRefinedResponse {
        let rawPtr = tiger_poll_refined_json(handle, sessionId, afterRevision)
        return try decode(PollRefinedResponse.self, ptr: rawPtr, fn: "tiger_poll_refined_json")
    }

    @discardableResult
    public func syncContext(sessionId: UInt64, surroundingLeft: String) -> Bool {
        surroundingLeft.withCString { tiger_sync_context(handle, sessionId, $0) }
    }

    public func getStats() throws -> EngineStats {
        try decode(EngineStats.self, ptr: tiger_get_stats_json(handle), fn: "tiger_get_stats_json")
    }

    private func decode<T: Decodable>(
        _ type: T.Type,
        ptr: UnsafeMutablePointer<CChar>?,
        fn: String
    ) throws -> T {
        guard let ptr else { throw TigerBridgeError.nullResponse(function: fn) }
        defer { tiger_string_free(ptr) }
        guard let data = String(cString: ptr).data(using: .utf8) else {
            throw TigerBridgeError.decodingFailed("Invalid UTF-8")
        }
        do {
            return try decoder.decode(type, from: data)
        } catch {
            throw TigerBridgeError.decodingFailed(error.localizedDescription)
        }
    }
}

@MainActor
final class TigerEngineRuntime {
    static let shared = TigerEngineRuntime()
    var engine: TigerEngineBridge?
    private init() {}
}
