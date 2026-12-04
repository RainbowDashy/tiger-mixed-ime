import CTigerFFI
import Foundation

// MARK: - Error

public enum TigerBridgeError: Error, LocalizedError, Sendable {
    case engineInitFailed(dataDir: String)
    case nullResponse(function: String)
    case encodingFailed(String)
    case decodingFailed(String)

    public var errorDescription: String? {
        switch self {
        case let .engineInitFailed(dataDir):
            return "Failed to initialize TigerEngine from data directory: \(dataDir)"
        case let .nullResponse(function):
            return "FFI function \(function) returned NULL"
        case let .encodingFailed(reason):
            return "Failed to encode JSON payload: \(reason)"
        case let .decodingFailed(reason):
            return "Failed to decode JSON response: \(reason)"
        }
    }
}

// MARK: - DTOs matching crates/tiger-types/src/lib.rs

public enum AppProfile: String, Codable, Sendable {
    case general
    case developer
}

public struct DecodeConfig: Codable, Sendable, Equatable {
    public var redundant3Penalty: Double
    public var redundant4Penalty: Double
    public var rare4ProtectionBonus: Double
    public var rankPenaltyBeta: Double
    public var csGate2Letter: Double
    public var csGate3Letter: Double
    public var csGate4Letter: Double
    public var csBonus5Plus: Double
    public var charReward: Double
    public var freezeHorizonKeys: Int
    public var beamWidth: Int
    public var enable1JianStem2: Bool
    public var panguSpacing: Bool
    public var englishTypoCorrect: Bool
    public var appProfile: AppProfile
    public var smartPunctuation: Bool
    public var enableUserLearning: Bool
    public var userLearningScale: Double
    public var quickSymbolAutoCommit: Bool
    public var freezeMinScoreGap: Double
    public var enablePostFilters: Bool
    public var traditionalOutput: Bool
    public var configVersion: UInt32

    private enum CodingKeys: String, CodingKey {
        case redundant3Penalty = "redundant3_penalty"
        case redundant4Penalty = "redundant4_penalty"
        case rare4ProtectionBonus = "rare4_protection_bonus"
        case rankPenaltyBeta = "rank_penalty_beta"
        case csGate2Letter = "cs_gate_2letter"
        case csGate3Letter = "cs_gate_3letter"
        case csGate4Letter = "cs_gate_4letter"
        case csBonus5Plus = "cs_bonus_5plus"
        case charReward = "char_reward"
        case freezeHorizonKeys = "freeze_horizon_keys"
        case beamWidth = "beam_width"
        case enable1JianStem2 = "enable_1jian_stem2"
        case panguSpacing = "pangu_spacing"
        case englishTypoCorrect = "english_typo_correct"
        case appProfile = "app_profile"
        case smartPunctuation = "smart_punctuation"
        case enableUserLearning = "enable_user_learning"
        case userLearningScale = "user_learning_scale"
        case quickSymbolAutoCommit = "quick_symbol_auto_commit"
        case freezeMinScoreGap = "freeze_min_score_gap"
        case enablePostFilters = "enable_post_filters"
        case traditionalOutput = "traditional_output"
        case configVersion = "config_version"
    }
}

public enum SpanKind: String, Codable, Sendable {
    case single1
    case primary2
    case stem2
    case primary3
    case primary4
    case redundant3
    case redundant4
    case engAuto = "eng_auto"
    case engTypo = "eng_typo"
    case engCap = "eng_cap"
    case engVerbatim = "eng_verbatim"
    case pinyinLookup = "pinyin_lookup"
    case quickSymbol = "quick_symbol"
    case customPhrase = "custom_phrase"
    case incompleteTail = "incomplete_tail"
}

public struct SpanDebug: Codable, Sendable, Equatable {
    public let rawCode: String
    public let surface: String
    public let kind: SpanKind
    public let dictRank: Int
    public let lockedRank: Int?
    public let isFrozen: Bool
    public let lmScore: Double
    public let tierDelta: Double
    public let rankPenalty: Double
    public let csDelta: Double
    public let userDelta: Double
    public let annotation: String?
    public let totalSpanScore: Double

    private enum CodingKeys: String, CodingKey {
        case rawCode = "raw_code"
        case surface
        case kind
        case dictRank = "dict_rank"
        case lockedRank = "locked_rank"
        case isFrozen = "is_frozen"
        case lmScore = "lm_score"
        case tierDelta = "tier_delta"
        case rankPenalty = "rank_penalty"
        case csDelta = "cs_delta"
        case userDelta = "user_delta"
        case annotation
        case totalSpanScore = "total_span_score"
    }
}

public struct CandidateView: Codable, Sendable, Equatable {
    public let text: String
    public let score: Double
    public let confidence: Double
    public let comment: String?
    public let spans: [SpanDebug]
    public let consumedKeys: Int

    private enum CodingKeys: String, CodingKey {
        case text
        case score
        case confidence
        case comment
        case spans
        case consumedKeys = "consumed_keys"
    }

    public init(
        text: String,
        score: Double,
        confidence: Double,
        comment: String?,
        spans: [SpanDebug],
        consumedKeys: Int = 0
    ) {
        self.text = text
        self.score = score
        self.confidence = confidence
        self.comment = comment
        self.spans = spans
        self.consumedKeys = consumedKeys
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.text = try container.decode(String.self, forKey: .text)
        self.score = try container.decode(Double.self, forKey: .score)
        self.confidence = try container.decode(Double.self, forKey: .confidence)
        self.comment = try container.decodeIfPresent(String.self, forKey: .comment)
        self.spans = try container.decode([SpanDebug].self, forKey: .spans)
        self.consumedKeys = try container.decodeIfPresent(Int.self, forKey: .consumedKeys) ?? 0
    }
}

public enum InputMode: String, Codable, Sendable {
    case idle
    case dualTrack = "dual_track"
    case capSpan = "cap_span"
    case verbatimSpan = "verbatim_span"
    case reverseLookup = "reverse_lookup"
    case quickSymbol = "quick_symbol"
}

public struct PreeditSegment: Codable, Sendable, Equatable {
    public let display: String
    public let raw: String
    public let frozen: Bool
    public let style: String
    public let badge: String?
}

public enum KeyAction: Codable, Sendable, Equatable {
    case char(Character)
    case backspace
    case space
    case enter
    case escape
    case selectCandidate(index: Int)
    case pageNext
    case pagePrev

    private enum CodingKeys: String, CodingKey {
        case type
        case ch
        case index
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case let .char(ch):
            try container.encode("char", forKey: .type)
            try container.encode(String(ch), forKey: .ch)
        case .backspace:
            try container.encode("backspace", forKey: .type)
        case .space:
            try container.encode("space", forKey: .type)
        case .enter:
            try container.encode("enter", forKey: .type)
        case .escape:
            try container.encode("escape", forKey: .type)
        case let .selectCandidate(index):
            try container.encode("select_candidate", forKey: .type)
            try container.encode(index, forKey: .index)
        case .pageNext:
            try container.encode("page_next", forKey: .type)
        case .pagePrev:
            try container.encode("page_prev", forKey: .type)
        }
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let type = try container.decode(String.self, forKey: .type)
        switch type {
        case "char":
            let str = try container.decode(String.self, forKey: .ch)
            guard let first = str.first else {
                throw DecodingError.dataCorruptedError(
                    forKey: .ch,
                    in: container,
                    debugDescription: "Empty character string in KeyAction.char"
                )
            }
            self = .char(first)
        case "backspace":
            self = .backspace
        case "space":
            self = .space
        case "enter":
            self = .enter
        case "escape":
            self = .escape
        case "select_candidate":
            let index = try container.decode(Int.self, forKey: .index)
            self = .selectCandidate(index: index)
        case "page_next":
            self = .pageNext
        case "page_prev":
            self = .pagePrev
        default:
            throw DecodingError.dataCorruptedError(
                forKey: .type,
                in: container,
                debugDescription: "Unknown KeyAction type: \(type)"
            )
        }
    }
}

public struct SessionSnapshot: Codable, Sendable, Equatable {
    public let committed: String?
    public let committedHistory: String
    public let rawDisplay: String
    public let activeKeyCount: Int
    public let mode: InputMode
    public let preeditSegments: [PreeditSegment]
    public let candidates: [CandidateView]
    public let decodeUs: UInt64
    public let lastEventNote: String
    public let config: DecodeConfig
    public let pageIndex: Int
    public let totalPages: Int

    private enum CodingKeys: String, CodingKey {
        case committed
        case committedHistory = "committed_history"
        case rawDisplay = "raw_display"
        case activeKeyCount = "active_key_count"
        case mode
        case preeditSegments = "preedit_segments"
        case candidates
        case decodeUs = "decode_us"
        case lastEventNote = "last_event_note"
        case config
        case pageIndex = "page_index"
        case totalPages = "total_pages"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.committed = try container.decodeIfPresent(String.self, forKey: .committed)
        self.committedHistory = try container.decode(String.self, forKey: .committedHistory)
        self.rawDisplay = try container.decode(String.self, forKey: .rawDisplay)
        self.activeKeyCount = try container.decode(Int.self, forKey: .activeKeyCount)
        self.mode = try container.decode(InputMode.self, forKey: .mode)
        self.preeditSegments = try container.decode([PreeditSegment].self, forKey: .preeditSegments)
        self.candidates = try container.decode([CandidateView].self, forKey: .candidates)
        self.decodeUs = try container.decode(UInt64.self, forKey: .decodeUs)
        self.lastEventNote = try container.decode(String.self, forKey: .lastEventNote)
        self.config = try container.decode(DecodeConfig.self, forKey: .config)
        self.pageIndex = try container.decodeIfPresent(Int.self, forKey: .pageIndex) ?? 0
        self.totalPages = try container.decodeIfPresent(Int.self, forKey: .totalPages) ?? 1
    }
}

public struct EngineStats: Codable, Sendable, Equatable {
    public let tigerCharCount: Int
    public let tigerCodeEntries: Int
    public let enWordCount: Int
    public let zhBigramCount: Int
    public let zhTrigramCount: Int
    public let zhPhraseCount: Int
    public let pinyinEntryCount: Int
    public let quickSymbolCount: Int
    public let hasFivegram: Bool

    private enum CodingKeys: String, CodingKey {
        case tigerCharCount = "tiger_char_count"
        case tigerCodeEntries = "tiger_code_entries"
        case enWordCount = "en_word_count"
        case zhBigramCount = "zh_bigram_count"
        case zhTrigramCount = "zh_trigram_count"
        case zhPhraseCount = "zh_phrase_count"
        case pinyinEntryCount = "pinyin_entry_count"
        case quickSymbolCount = "quick_symbol_count"
        case hasFivegram = "has_fivegram"
    }
}

public struct UserSyncHabit: Codable, Sendable, Equatable {
    public let rawCode: String
    public let contextPrev: String
    public let surface: String
    public let posHits: UInt32
    public let lockedHits: UInt32
    public let negHits: UInt32
    public let updatedAt: UInt64

    private enum CodingKeys: String, CodingKey {
        case rawCode = "raw_code"
        case contextPrev = "context_prev"
        case surface
        case posHits = "pos_hits"
        case lockedHits = "locked_hits"
        case negHits = "neg_hits"
        case updatedAt = "updated_at"
    }
}

public struct UserSyncBigram: Codable, Sendable, Equatable {
    public let leftChar: String
    public let rightChar: String
    public let hits: UInt32
    public let updatedAt: UInt64

    private enum CodingKeys: String, CodingKey {
        case leftChar = "left_char"
        case rightChar = "right_char"
        case hits
        case updatedAt = "updated_at"
    }
}

public struct UserSyncAppAffinity: Codable, Sendable, Equatable {
    public let appId: String
    public let surface: String
    public let hits: UInt32
    public let updatedAt: UInt64

    private enum CodingKeys: String, CodingKey {
        case appId = "app_id"
        case surface
        case hits
        case updatedAt = "updated_at"
    }
}

public struct UserSyncNegativeFeedback: Codable, Sendable, Equatable {
    public let rawCode: String
    public let rejectedSurface: String
    public let preferredSurface: String
    public let count: UInt32
    public let updatedAt: UInt64

    private enum CodingKeys: String, CodingKey {
        case rawCode = "raw_code"
        case rejectedSurface = "rejected_surface"
        case preferredSurface = "preferred_surface"
        case count
        case updatedAt = "updated_at"
    }
}

public struct UserSyncSnapshot: Codable, Sendable, Equatable {
    public let version: UInt32
    public let exportedAtSecs: UInt64
    public let clearedBeforeEpoch: UInt64
    public let habits: [UserSyncHabit]
    public let bigrams: [UserSyncBigram]
    public let appAffinity: [UserSyncAppAffinity]
    public let negativeFeedback: [UserSyncNegativeFeedback]

    private enum CodingKeys: String, CodingKey {
        case version
        case exportedAtSecs = "exported_at_secs"
        case clearedBeforeEpoch = "cleared_before_epoch"
        case habits
        case bigrams
        case appAffinity = "app_affinity"
        case negativeFeedback = "negative_feedback"
    }
}

public struct UserSyncImportReport: Codable, Sendable, Equatable {
    public let habitsMerged: Int
    public let bigramsMerged: Int
    public let appAffinityMerged: Int
    public let negativeFeedbackMerged: Int
    public let totalHabits: Int

    private enum CodingKeys: String, CodingKey {
        case habitsMerged = "habits_merged"
        case bigramsMerged = "bigrams_merged"
        case appAffinityMerged = "app_affinity_merged"
        case negativeFeedbackMerged = "negative_feedback_merged"
        case totalHabits = "total_habits"
    }
}

// MARK: - FFI Bridge

/// Thread-safe wrapper around the Rust `TigerEngineHandle` C FFI.
/// The underlying Rust handle synchronizes internal state with interior locking.
public final class TigerEngineBridge: @unchecked Sendable {
    private let handle: OpaquePointer
    private let encoder = JSONEncoder()
    private let decoder = JSONDecoder()

    public init(dataDir: String) throws {
        guard let rawHandle = dataDir.withCString({ tiger_engine_new($0) }) else {
            throw TigerBridgeError.engineInitFailed(dataDir: dataDir)
        }
        self.handle = rawHandle
    }

    deinit {
        tiger_engine_free(handle)
    }

    public func createSession(appId: String? = nil) -> UInt64 {
        if let appId {
            return appId.withCString { tiger_session_create(handle, $0) }
        }
        return tiger_session_create(handle, nil)
    }

    @discardableResult
    public func destroySession(_ sessionId: UInt64) -> Bool {
        tiger_session_destroy(handle, sessionId)
    }

    public func processKey(
        sessionId: UInt64,
        action: KeyAction,
        secureInput: Bool = false
    ) throws -> SessionSnapshot {
        let jsonStr = try encodeToString(action)
        let rawPtr = jsonStr.withCString { cJson in
            tiger_process_key_json(handle, sessionId, cJson, secureInput)
        }
        let responseJson = try takeOwnedCString(rawPtr, function: "tiger_process_key_json")
        return try decodeFromString(SessionSnapshot.self, json: responseJson)
    }

    @discardableResult
    public func syncContext(sessionId: UInt64, surroundingLeft: String) -> Bool {
        surroundingLeft.withCString { tiger_sync_context(handle, sessionId, $0) }
    }

    @discardableResult
    public func ingestLiveContext(_ text: String) -> Int {
        text.withCString { Int(tiger_ingest_live_context(handle, $0)) }
    }

    public func clearLiveContext() {
        tiger_clear_live_context(handle)
    }

    public func getConfig(sessionId: UInt64) throws -> DecodeConfig {
        let rawPtr = tiger_get_config_json(handle, sessionId)
        let responseJson = try takeOwnedCString(rawPtr, function: "tiger_get_config_json")
        return try decodeFromString(DecodeConfig.self, json: responseJson)
    }

    public func setConfig(sessionId: UInt64, config: DecodeConfig) throws -> SessionSnapshot {
        let jsonStr = try encodeToString(config)
        let rawPtr = jsonStr.withCString { cJson in
            tiger_set_config_json(handle, sessionId, cJson)
        }
        let responseJson = try takeOwnedCString(rawPtr, function: "tiger_set_config_json")
        return try decodeFromString(SessionSnapshot.self, json: responseJson)
    }

    public func exportSyncJson() throws -> String {
        let rawPtr = tiger_export_sync_json(handle)
        return try takeOwnedCString(rawPtr, function: "tiger_export_sync_json")
    }

    public func exportSyncSnapshot() throws -> UserSyncSnapshot {
        let json = try exportSyncJson()
        return try decodeFromString(UserSyncSnapshot.self, json: json)
    }

    public func importSyncJson(_ syncJson: String) throws -> UserSyncImportReport {
        let rawPtr = syncJson.withCString { cJson in
            tiger_import_sync_json(handle, cJson)
        }
        let responseJson = try takeOwnedCString(rawPtr, function: "tiger_import_sync_json")
        return try decodeFromString(UserSyncImportReport.self, json: responseJson)
    }

    public func getStats() throws -> EngineStats {
        let rawPtr = tiger_get_stats_json(handle)
        let responseJson = try takeOwnedCString(rawPtr, function: "tiger_get_stats_json")
        return try decodeFromString(EngineStats.self, json: responseJson)
    }

    // MARK: - Helpers

    private func takeOwnedCString(
        _ ptr: UnsafeMutablePointer<CChar>?,
        function: String
    ) throws -> String {
        guard let ptr else {
            throw TigerBridgeError.nullResponse(function: function)
        }
        defer { tiger_string_free(ptr) }
        return String(cString: ptr)
    }

    private func encodeToString<T: Encodable>(_ value: T) throws -> String {
        do {
            let data = try encoder.encode(value)
            guard let str = String(data: data, encoding: .utf8) else {
                throw TigerBridgeError.encodingFailed("UTF-8 conversion failed")
            }
            return str
        } catch let error as TigerBridgeError {
            throw error
        } catch {
            throw TigerBridgeError.encodingFailed(error.localizedDescription)
        }
    }

    private func decodeFromString<T: Decodable>(_ type: T.Type, json: String) throws -> T {
        guard let data = json.data(using: .utf8) else {
            throw TigerBridgeError.decodingFailed("Invalid UTF-8 JSON string")
        }
        do {
            return try decoder.decode(type, from: data)
        } catch {
            throw TigerBridgeError.decodingFailed(error.localizedDescription)
        }
    }
}

// MARK: - MainActor Runtime Registry

@MainActor
final class TigerEngineRuntime {
    static let shared = TigerEngineRuntime()
    var engine: TigerEngineBridge?
    private init() {}
}
