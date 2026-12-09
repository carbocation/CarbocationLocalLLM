import CarbocationAppleIntelligenceRuntime
import CarbocationLlamaRuntime
import CarbocationLocalLLM
import Foundation

public typealias LocalLLMAudioStreamChunk = LlamaAudioStreamChunk
public typealias LocalLLMAudioStreamOptions = LlamaAudioStreamOptions
public typealias LocalLLMAudioStreamEvent = LlamaAudioStreamEvent
public typealias LocalLLMAudioStreamResult = LlamaAudioStreamResult

public struct LocalLLMEngineConfiguration: Hashable, Sendable {
    public static let defaultMTPMaxDraftTokens = LlamaEngineConfiguration.defaultMTPMaxDraftTokens

    public var llamaGPULayerCount: Int32
    public var llamaUseMemoryMap: Bool
    public var llamaBatchSizeLimit: Int
    public var llamaMicroBatchSizeLimit: Int?
    public var llamaThreadCount: Int32?
    public var promptReserveTokens: Int
    public var heartbeatInterval: TimeInterval
    public var accelerationPolicy: LLMAccelerationPolicy
    public var mtpMaxDraftTokens: Int

    public init(
        llamaGPULayerCount: Int32 = LlamaEngineConfiguration.defaultGPULayerCount,
        llamaUseMemoryMap: Bool = true,
        llamaBatchSizeLimit: Int = LlamaEngineConfiguration.defaultBatchSizeLimit,
        llamaThreadCount: Int32? = nil,
        promptReserveTokens: Int = LLMGenerationBudget.outputTokenReserve,
        heartbeatInterval: TimeInterval = 2,
        accelerationPolicy: LLMAccelerationPolicy = .disabled,
        mtpMaxDraftTokens: Int = LocalLLMEngineConfiguration.defaultMTPMaxDraftTokens
    ) {
        self.llamaGPULayerCount = llamaGPULayerCount
        self.llamaUseMemoryMap = llamaUseMemoryMap
        self.llamaBatchSizeLimit = llamaBatchSizeLimit
        self.llamaMicroBatchSizeLimit = nil
        self.llamaThreadCount = llamaThreadCount
        self.promptReserveTokens = promptReserveTokens
        self.heartbeatInterval = heartbeatInterval
        self.accelerationPolicy = accelerationPolicy
        self.mtpMaxDraftTokens = mtpMaxDraftTokens
    }

    public init(
        llamaGPULayerCount: Int32 = LlamaEngineConfiguration.defaultGPULayerCount,
        llamaUseMemoryMap: Bool = true,
        llamaBatchSizeLimit: Int = LlamaEngineConfiguration.defaultBatchSizeLimit,
        llamaMicroBatchSizeLimit: Int?,
        llamaThreadCount: Int32? = nil,
        promptReserveTokens: Int = LLMGenerationBudget.outputTokenReserve,
        heartbeatInterval: TimeInterval = 2,
        accelerationPolicy: LLMAccelerationPolicy = .disabled,
        mtpMaxDraftTokens: Int = LocalLLMEngineConfiguration.defaultMTPMaxDraftTokens
    ) {
        self.llamaGPULayerCount = llamaGPULayerCount
        self.llamaUseMemoryMap = llamaUseMemoryMap
        self.llamaBatchSizeLimit = llamaBatchSizeLimit
        self.llamaMicroBatchSizeLimit = llamaMicroBatchSizeLimit
        self.llamaThreadCount = llamaThreadCount
        self.promptReserveTokens = promptReserveTokens
        self.heartbeatInterval = heartbeatInterval
        self.accelerationPolicy = accelerationPolicy
        self.mtpMaxDraftTokens = mtpMaxDraftTokens
    }

    func makeLlamaConfiguration() -> LlamaEngineConfiguration {
        LlamaEngineConfiguration(
            gpuLayerCount: llamaGPULayerCount,
            useMemoryMap: llamaUseMemoryMap,
            batchSizeLimit: llamaBatchSizeLimit,
            microBatchSizeLimit: llamaMicroBatchSizeLimit,
            threadCount: llamaThreadCount,
            promptReserveTokens: promptReserveTokens,
            heartbeatInterval: heartbeatInterval,
            accelerationPolicy: accelerationPolicy,
            mtpMaxDraftTokens: mtpMaxDraftTokens
        )
    }

    func makeAppleIntelligenceConfiguration() -> AppleIntelligenceEngineConfiguration {
        AppleIntelligenceEngineConfiguration(promptReserveTokens: promptReserveTokens)
    }
}

public struct LocalLLMLoadedModelInfo: Hashable, Sendable {
    public var selection: LLMModelSelection
    public var displayName: String
    public var contextSize: Int
    public var trainingContextSize: Int
    public var supportsGrammar: Bool
    public var usesExactTokenCounts: Bool
    public var supportsMTPAcceleration: Bool
    public var supportedInputModalities: Set<LLMInputModality>
    public var thinkingCapabilities: LLMThinkingCapabilities

    public init(
        selection: LLMModelSelection,
        displayName: String,
        contextSize: Int,
        trainingContextSize: Int,
        supportsGrammar: Bool,
        usesExactTokenCounts: Bool,
        supportsMTPAcceleration: Bool = false,
        supportedInputModalities: Set<LLMInputModality> = [.text],
        thinkingCapabilities: LLMThinkingCapabilities = .none
    ) {
        self.selection = selection
        self.displayName = displayName
        self.contextSize = contextSize
        self.trainingContextSize = trainingContextSize
        self.supportsGrammar = supportsGrammar
        self.usesExactTokenCounts = usesExactTokenCounts
        self.supportsMTPAcceleration = supportsMTPAcceleration
        self.supportedInputModalities = supportedInputModalities
        self.thinkingCapabilities = thinkingCapabilities
    }

    public var supportsVision: Bool {
        supportedInputModalities.contains(.image)
    }

    public var supportsAudio: Bool {
        supportedInputModalities.contains(.audio)
    }
}

public struct LocalLLMModelCapabilities: Hashable, Sendable {
    public var supportsGrammar: Bool
    public var usesExactTokenCounts: Bool
    public var contextSize: Int
    public var supportsMTPAcceleration: Bool
    public var supportedInputModalities: Set<LLMInputModality>
    public var thinkingCapabilities: LLMThinkingCapabilities

    public init(
        supportsGrammar: Bool,
        usesExactTokenCounts: Bool,
        contextSize: Int,
        supportsMTPAcceleration: Bool = false,
        supportedInputModalities: Set<LLMInputModality> = [.text],
        thinkingCapabilities: LLMThinkingCapabilities = .none
    ) {
        self.supportsGrammar = supportsGrammar
        self.usesExactTokenCounts = usesExactTokenCounts
        self.contextSize = contextSize
        self.supportsMTPAcceleration = supportsMTPAcceleration
        self.supportedInputModalities = supportedInputModalities
        self.thinkingCapabilities = thinkingCapabilities
    }

    public var supportsVision: Bool {
        supportedInputModalities.contains(.image)
    }

    public var supportsAudio: Bool {
        supportedInputModalities.contains(.audio)
    }
}

public struct LocalLLMLoadPlan: Hashable, Sendable {
    public var selection: LLMModelSelection
    public var displayName: String
    public var requestedContext: Int
    public var capabilities: LocalLLMModelCapabilities

    public init(
        selection: LLMModelSelection,
        displayName: String,
        requestedContext: Int,
        capabilities: LocalLLMModelCapabilities
    ) {
        self.selection = selection
        self.displayName = displayName
        self.requestedContext = requestedContext
        self.capabilities = capabilities
    }
}

public enum LocalLLMEngineError: Error, LocalizedError, Sendable {
    case invalidSelection(String)
    case installedModelNotFound(UUID)
    case noSelectionLoaded
    case unavailableSystemModel(LLMSystemModelID)
    case lifecycleOperationSuperseded
    case systemModelGenerationFailed(String)

    public var errorDescription: String? {
        switch self {
        case .invalidSelection(let value):
            return "Selected model identifier is not valid: \(value)"
        case .installedModelNotFound(let id):
            return "Installed model was not found: \(id.uuidString)"
        case .noSelectionLoaded:
            return "No model selection is loaded."
        case .unavailableSystemModel(let id):
            return "System model is unavailable: \(id.rawValue)"
        case .lifecycleOperationSuperseded:
            return "The model operation was superseded by a newer load or unload request."
        case .systemModelGenerationFailed(let detail):
            return "System model generation failed: \(detail)"
        }
    }
}

struct LocalLLMEngineLifecycleState: Sendable {
    struct Operation: Sendable {
        let epoch: UInt64
        let previousInfo: LocalLLMLoadedModelInfo?
        let previousRuntimeIdentity: LlamaRuntimeIdentity?
    }

    struct RoutingSnapshot: Sendable {
        let epoch: UInt64
        let info: LocalLLMLoadedModelInfo
        let runtimeIdentity: LlamaRuntimeIdentity?
    }

    private(set) var epoch: UInt64 = 0
    private(set) var loadedInfo: LocalLLMLoadedModelInfo?
    private(set) var runtimeIdentity: LlamaRuntimeIdentity?

    mutating func beginOperation() -> Operation {
        let next = epoch.addingReportingOverflow(1)
        precondition(!next.overflow, "Local LLM lifecycle epoch exhausted.")
        epoch = next.partialValue
        let operation = Operation(
            epoch: epoch,
            previousInfo: loadedInfo,
            previousRuntimeIdentity: runtimeIdentity
        )
        loadedInfo = nil
        runtimeIdentity = nil
        return operation
    }

    func isCurrent(_ operation: Operation) -> Bool {
        operation.epoch == epoch
    }

    @discardableResult
    mutating func publish(
        _ info: LocalLLMLoadedModelInfo?,
        runtimeIdentity: LlamaRuntimeIdentity? = nil,
        for operation: Operation
    ) -> Bool {
        guard isCurrent(operation) else { return false }
        loadedInfo = info
        self.runtimeIdentity = runtimeIdentity
        return true
    }

    mutating func replacePublishedInfo(_ info: LocalLLMLoadedModelInfo?) {
        loadedInfo = info
        if info == nil {
            runtimeIdentity = nil
        }
    }

    var routingSnapshot: RoutingSnapshot? {
        guard let loadedInfo else { return nil }
        return RoutingSnapshot(
            epoch: epoch,
            info: loadedInfo,
            runtimeIdentity: runtimeIdentity
        )
    }

    mutating func updatePublishedInfo(
        _ info: LocalLLMLoadedModelInfo,
        expectedEpoch: UInt64,
        expectedRuntimeIdentity: LlamaRuntimeIdentity
    ) -> Bool {
        guard epoch == expectedEpoch,
              runtimeIdentity == expectedRuntimeIdentity,
              loadedInfo != nil else {
            return false
        }
        loadedInfo = info
        return true
    }
}

public actor LocalLLMEngine: LLMEngine, LLMPhasedGenerationProvider, LLMMultimodalGenerationProvider, LLMToolPhasedGenerationProvider {
    public static let shared = LocalLLMEngine()

    private let llamaEngine: LlamaEngine
    private let appleIntelligenceEngine: AppleIntelligenceEngine
    private var lifecycle = LocalLLMEngineLifecycleState()

    private var loadedInfo: LocalLLMLoadedModelInfo? {
        get { lifecycle.loadedInfo }
        set { lifecycle.replacePublishedInfo(newValue) }
    }

    public init(configuration: LocalLLMEngineConfiguration = LocalLLMEngineConfiguration()) {
        self.llamaEngine = LlamaEngine(configuration: configuration.makeLlamaConfiguration())
        self.appleIntelligenceEngine = AppleIntelligenceEngine(configuration: configuration.makeAppleIntelligenceConfiguration())
    }

    public nonisolated static func availableSystemModels() -> [LLMSystemModelOption] {
        AppleIntelligenceEngine.systemModelOption().map { [$0] } ?? []
    }

    public nonisolated static func selection(from storageValue: String) throws -> LLMModelSelection {
        guard let selection = LLMModelSelection(storageValue: storageValue) else {
            throw LocalLLMEngineError.invalidSelection(storageValue)
        }
        return selection
    }

    public nonisolated static func probeTrainingContext(at url: URL) -> Int? {
        LlamaRuntimeModelProbe.probeTrainingContext(at: url)
    }

    public nonisolated static func probeTrainingContext(atPath path: String) -> Int? {
        LlamaRuntimeModelProbe.probeTrainingContext(atPath: path)
    }

    public nonisolated static func contextCalibrationRuntimeFingerprint(
        configuration: LocalLLMEngineConfiguration = LocalLLMEngineConfiguration()
    ) -> LlamaContextCalibrationRuntimeFingerprint {
        LlamaEngine.contextCalibrationRuntimeFingerprint(
            configuration: configuration.makeLlamaConfiguration()
        )
    }

    @MainActor
    public static func capabilities(
        for selection: LLMModelSelection,
        in library: ModelLibrary? = nil
    ) -> LocalLLMModelCapabilities {
        switch selection {
        case .installed(let id):
            let installedModel = library?.model(id: id)
            let contextSize = installedModel?.contextLength ?? 0
            let modelMetadata = if let library, let installedModel {
                GGUFMetadata.modelMetadata(at: installedModel.weightsURL(in: library.root))
            } else {
                GGUFMetadata.ModelMetadata()
            }
            let supportedInputModalities: Set<LLMInputModality> = if let library,
                                                                     let installedModel,
                                                                     let mmprojURL = installedModel.mmprojURL(in: library.root) {
                Set<LLMInputModality>([.text])
                    .union(LlamaEngine.projectorSupportedInputModalities(at: mmprojURL))
            } else {
                [.text]
            }
            return LocalLLMModelCapabilities(
                supportsGrammar: true,
                usesExactTokenCounts: true,
                contextSize: contextSize,
                supportsMTPAcceleration: modelMetadata.supportsMTPAcceleration,
                supportedInputModalities: supportedInputModalities,
                thinkingCapabilities: modelMetadata.thinkingCapabilities
            )
        case .system(.appleIntelligence):
            return LocalLLMModelCapabilities(
                supportsGrammar: false,
                usesExactTokenCounts: false,
                contextSize: AppleIntelligenceEngine.availability().contextSize,
                supportsMTPAcceleration: false,
                supportedInputModalities: [.text]
            )
        }
    }

    @MainActor
    public static func loadPlan(
        from storageValue: String,
        in library: ModelLibrary,
        defaults: UserDefaults = .standard,
        contextKeys: LlamaContextPreferenceKeys = .init(),
        refreshingLibrary: Bool = true,
        calibrationStore: LlamaContextCalibrationStore? = .shared,
        configuration: LocalLLMEngineConfiguration = LocalLLMEngineConfiguration()
    ) async -> LocalLLMLoadPlan? {
        if refreshingLibrary {
            await library.refresh()
        }

        guard let selection = LLMModelSelection(storageValue: storageValue) else {
            return nil
        }

        switch selection {
        case .installed(let id):
            guard let model = library.model(id: id) else {
                return nil
            }
            let capabilities = capabilities(for: selection, in: library)
            let runtimeFingerprint = contextCalibrationRuntimeFingerprint(configuration: configuration)
            let calibratedContext = calibrationStore?
                .record(for: model, runtime: runtimeFingerprint)?
                .maximumSupportedContext
            return LocalLLMLoadPlan(
                selection: selection,
                displayName: model.displayName,
                requestedContext: LlamaContextPolicy.resolvedRequestedContext(
                    for: model,
                    defaults: defaults,
                    keys: contextKeys,
                    maximumSupportedContext: calibratedContext
                ),
                capabilities: capabilities
            )
        case .system:
            guard let option = availableSystemModels().first(where: { $0.selection == selection }) else {
                return nil
            }
            let capabilities = capabilities(for: selection, in: library)
            return LocalLLMLoadPlan(
                selection: selection,
                displayName: option.displayName,
                requestedContext: capabilities.contextSize,
                capabilities: capabilities
            )
        }
    }

    @discardableResult
    public func load(
        selection: LLMModelSelection,
        from library: ModelLibrary,
        requestedContext: Int
    ) async throws -> LocalLLMLoadedModelInfo {
        let operation = lifecycle.beginOperation()

        switch selection {
        case .installed(let id):
            let (model, root) = await MainActor.run {
                (library.model(id: id), library.root)
            }
            guard lifecycle.isCurrent(operation) else {
                throw LocalLLMEngineError.lifecycleOperationSuperseded
            }
            guard let model else {
                guard await restoreAfterValidationFailure(for: operation) else {
                    throw LocalLLMEngineError.lifecycleOperationSuperseded
                }
                throw LocalLLMEngineError.installedModelNotFound(id)
            }
            let loaded: LlamaManagedRuntimeSnapshot
            do {
                loaded = try await llamaEngine.load(
                    model: model,
                    from: root,
                    requestedContext: requestedContext,
                    managedLifecycleEpoch: operation.epoch
                )
            } catch {
                await restorePreviousInfoIfRuntimeUnchanged(for: operation)
                guard lifecycle.isCurrent(operation) else {
                    throw LocalLLMEngineError.lifecycleOperationSuperseded
                }
                if error is LlamaManagedRuntimeError {
                    throw LocalLLMEngineError.lifecycleOperationSuperseded
                }
                throw error
            }
            let info = LocalLLMLoadedModelInfo(
                selection: selection,
                displayName: loaded.info.displayName ?? loaded.info.filename,
                contextSize: loaded.info.contextSize,
                trainingContextSize: loaded.info.trainingContextSize,
                supportsGrammar: true,
                usesExactTokenCounts: true,
                supportsMTPAcceleration: loaded.info.supportsMTPAcceleration,
                supportedInputModalities: loaded.info.supportedInputModalities,
                thinkingCapabilities: loaded.info.thinkingCapabilities
            )
            guard lifecycle.publish(
                info,
                runtimeIdentity: loaded.identity,
                for: operation
            ) else {
                throw LocalLLMEngineError.lifecycleOperationSuperseded
            }
            return info
        case .system(.appleIntelligence):
            let availability = AppleIntelligenceEngine.availability()
            guard availability.isAvailable else {
                guard await restoreAfterValidationFailure(for: operation) else {
                    throw LocalLLMEngineError.lifecycleOperationSuperseded
                }
                throw LocalLLMEngineError.unavailableSystemModel(.appleIntelligence)
            }
            let info = LocalLLMLoadedModelInfo(
                selection: selection,
                displayName: AppleIntelligenceEngine.displayName,
                contextSize: availability.contextSize,
                trainingContextSize: availability.contextSize,
                supportsGrammar: false,
                usesExactTokenCounts: false,
                supportsMTPAcceleration: false,
                supportedInputModalities: [.text]
            )
            let accepted = await llamaEngine.unload(
                managedLifecycleEpoch: operation.epoch
            )
            guard accepted,
                  lifecycle.publish(info, for: operation) else {
                throw LocalLLMEngineError.lifecycleOperationSuperseded
            }
            return info
        }
    }

    public static func calibrateContext(
        for model: InstalledModel,
        in library: ModelLibrary,
        store: LlamaContextCalibrationStore = .shared,
        configuration: LocalLLMEngineConfiguration = LocalLLMEngineConfiguration(),
        onProgress: @escaping @Sendable (LlamaContextCalibrationProgress) async -> Void = { _ in }
    ) async throws -> LlamaContextCalibrationRecord {
        let root = await MainActor.run { library.root }
        let engine = LlamaEngine(configuration: configuration.makeLlamaConfiguration())
        return try await engine.calibrateContext(
            model: model,
            from: root,
            store: store,
            onProgress: onProgress
        )
    }

    public func unload() async {
        let operation = lifecycle.beginOperation()
        let accepted = await llamaEngine.unload(
            managedLifecycleEpoch: operation.epoch
        )
        guard accepted else { return }
        _ = lifecycle.publish(nil, for: operation)
    }

    private func restorePreviousInfoIfRuntimeUnchanged(
        for operation: LocalLLMEngineLifecycleState.Operation
    ) async {
        guard lifecycle.isCurrent(operation),
              let previousInfo = operation.previousInfo else {
            return
        }

        switch previousInfo.selection {
        case .system:
            _ = lifecycle.publish(
                previousInfo,
                runtimeIdentity: operation.previousRuntimeIdentity,
                for: operation
            )
        case .installed:
            guard let previousRuntimeIdentity = operation.previousRuntimeIdentity,
                  let runtime = await llamaEngine.currentManagedRuntimeSnapshot(),
                  lifecycle.isCurrent(operation),
                  runtime.identity == previousRuntimeIdentity else {
                return
            }
            var restoredInfo = previousInfo
            restoredInfo.contextSize = runtime.info.contextSize
            restoredInfo.trainingContextSize = runtime.info.trainingContextSize
            restoredInfo.supportsMTPAcceleration = runtime.info.supportsMTPAcceleration
            restoredInfo.supportedInputModalities = runtime.info.supportedInputModalities
            restoredInfo.thinkingCapabilities = runtime.info.thinkingCapabilities
            _ = lifecycle.publish(
                restoredInfo,
                runtimeIdentity: runtime.identity,
                for: operation
            )
        }
    }

    private func restoreAfterValidationFailure(
        for operation: LocalLLMEngineLifecycleState.Operation
    ) async -> Bool {
        guard lifecycle.isCurrent(operation) else { return false }
        if let previousInfo = operation.previousInfo {
            let accepted = await llamaEngine.supersedeManagedLifecycleOperations(
                epoch: operation.epoch
            )
            guard accepted, lifecycle.isCurrent(operation) else { return false }
            return lifecycle.publish(
                previousInfo,
                runtimeIdentity: operation.previousRuntimeIdentity,
                for: operation
            )
        }

        // A prior operation may already be loading the lower runtime even though
        // it never published a selection. A tagged unload either runs after that
        // load or advances the child watermark so the stale load cannot run.
        let accepted = await llamaEngine.unload(
            managedLifecycleEpoch: operation.epoch
        )
        guard accepted, lifecycle.isCurrent(operation) else { return false }
        return lifecycle.publish(nil, for: operation)
    }

    public func currentSelection() -> LLMModelSelection? {
        loadedInfo?.selection
    }

    public func currentModelID() -> UUID? {
        guard case .installed(let id) = loadedInfo?.selection else { return nil }
        return id
    }

    public func currentContextSize() -> Int {
        loadedInfo?.contextSize ?? 0
    }

    public func currentLoadedModelInfo() -> LocalLLMLoadedModelInfo? {
        loadedInfo
    }

    static func reconciledInstalledModelInfo(
        currentInfo: LocalLLMLoadedModelInfo,
        expectedSelection: LLMModelSelection,
        runtimeModelID: UUID?,
        runtimeInputModalities: Set<LLMInputModality>
    ) -> LocalLLMLoadedModelInfo? {
        guard case .installed(let expectedModelID) = expectedSelection,
              currentInfo.selection == expectedSelection,
              runtimeModelID == expectedModelID else {
            return nil
        }
        var result = currentInfo
        result.supportedInputModalities = runtimeInputModalities
        return result
    }

    private func withInstalledLlamaRuntime<Result: Sendable>(
        _ route: LocalLLMEngineLifecycleState.RoutingSnapshot,
        operation: @Sendable () async throws -> Result
    ) async throws -> Result {
        guard case .installed = route.info.selection,
              let expectedIdentity = route.runtimeIdentity else {
            throw LocalLLMEngineError.lifecycleOperationSuperseded
        }
        do {
            return try await LlamaManagedRuntimeContext.$expectedIdentity.withValue(
                expectedIdentity
            ) {
                try await operation()
            }
        } catch is LlamaManagedRuntimeError {
            throw LocalLLMEngineError.lifecycleOperationSuperseded
        }
    }

    private func refreshInstalledInputModalities(
        for route: LocalLLMEngineLifecycleState.RoutingSnapshot
    ) async {
        let expectedSelection = route.info.selection
        guard case .installed = expectedSelection,
              let expectedIdentity = route.runtimeIdentity,
              let runtime = await llamaEngine.currentManagedRuntimeSnapshot(),
              runtime.identity == expectedIdentity,
              let reconciledInfo = Self.reconciledInstalledModelInfo(
                  currentInfo: route.info,
                  expectedSelection: expectedSelection,
                  runtimeModelID: runtime.info.modelID,
                  runtimeInputModalities: runtime.info.supportedInputModalities
              ) else {
            return
        }
        _ = lifecycle.updatePublishedInfo(
            reconciledInfo,
            expectedEpoch: route.epoch,
            expectedRuntimeIdentity: expectedIdentity
        )
    }

    public func preflight(
        system: String,
        prompt: String,
        options: GenerationOptions
    ) async throws -> LLMGenerationPreflight {
        guard let route = lifecycle.routingSnapshot else {
            throw LocalLLMEngineError.noSelectionLoaded
        }

        switch route.info.selection {
        case .installed:
            return try await withInstalledLlamaRuntime(route) { [llamaEngine] in
                try await llamaEngine.preflight(
                    system: system,
                    prompt: prompt,
                    options: options
                )
            }
        case .system(.appleIntelligence):
            do {
                return try await appleIntelligenceEngine.preflight(
                    system: system,
                    prompt: prompt,
                    options: options
                )
            } catch {
                throw LocalLLMEngineError.systemModelGenerationFailed(error.localizedDescription)
            }
        }
    }

    public func preflight(
        messages: [LLMChatMessage],
        options: GenerationOptions
    ) async throws -> LLMGenerationPreflight {
        guard let route = lifecycle.routingSnapshot else {
            throw LocalLLMEngineError.noSelectionLoaded
        }

        switch route.info.selection {
        case .installed:
            let shouldRefreshInputModalities = LLMChatMessage.containsMultimodalInput(in: messages)
            do {
                let result = try await withInstalledLlamaRuntime(route) { [llamaEngine] in
                    try await llamaEngine.preflight(messages: messages, options: options)
                }
                if shouldRefreshInputModalities {
                    await refreshInstalledInputModalities(for: route)
                }
                return result
            } catch {
                if shouldRefreshInputModalities {
                    await refreshInstalledInputModalities(for: route)
                }
                throw error
            }
        case .system(.appleIntelligence):
            do {
                return try await appleIntelligenceEngine.preflight(messages: messages, options: options)
            } catch let error as LLMEngineError {
                throw error
            } catch {
                throw LocalLLMEngineError.systemModelGenerationFailed(error.localizedDescription)
            }
        }
    }

    public func generate(
        system: String,
        prompt: String,
        options: GenerationOptions,
        onEvent: @Sendable (LLMStreamEvent) -> Void
    ) async throws -> String {
        try await generate(
            system: system,
            prompt: prompt,
            options: options,
            control: nil,
            onEvent: onEvent
        )
    }

    public func generate(
        system: String,
        prompt: String,
        options: GenerationOptions,
        control: LLMGenerationControl? = nil,
        onEvent: @Sendable (LLMStreamEvent) -> Void
    ) async throws -> String {
        guard let route = lifecycle.routingSnapshot else {
            throw LocalLLMEngineError.noSelectionLoaded
        }

        switch route.info.selection {
        case .installed:
            return try await withInstalledLlamaRuntime(route) { [llamaEngine] in
                try await llamaEngine.generate(
                    system: system,
                    prompt: prompt,
                    options: options,
                    control: control,
                    onEvent: onEvent
                )
            }
        case .system(.appleIntelligence):
            do {
                return try await appleIntelligenceEngine.generate(
                    system: system,
                    prompt: prompt,
                    options: options,
                    control: control,
                    onEvent: onEvent
                )
            } catch {
                throw LocalLLMEngineError.systemModelGenerationFailed(error.localizedDescription)
            }
        }
    }

    public func generate(
        messages: [LLMChatMessage],
        options: GenerationOptions,
        onEvent: @escaping @Sendable (LLMStreamEvent) -> Void
    ) async throws -> String {
        try await generate(
            messages: messages,
            options: options,
            control: nil,
            onEvent: onEvent
        )
    }

    public func generate(
        messages: [LLMChatMessage],
        options: GenerationOptions,
        control: LLMGenerationControl? = nil,
        onEvent: @escaping @Sendable (LLMStreamEvent) -> Void
    ) async throws -> String {
        try await generate(
            messages: messages,
            options: options,
            control: control,
            onPhaseAwareEvent: { event in
                if let streamEvent = event.streamEvent {
                    onEvent(streamEvent)
                }
            }
        )
    }

    public func generate(
        messages: [LLMChatMessage],
        options: GenerationOptions,
        onPhaseAwareEvent: @escaping @Sendable (LLMPhaseAwareStreamEvent) -> Void,
        _ phaseAwareOverload: Void = ()
    ) async throws -> String {
        try await generate(
            messages: messages,
            options: options,
            control: nil,
            onPhaseAwareEvent: onPhaseAwareEvent,
            phaseAwareOverload
        )
    }

    public func generate(
        messages: [LLMChatMessage],
        options: GenerationOptions,
        control: LLMGenerationControl? = nil,
        onPhaseAwareEvent: @escaping @Sendable (LLMPhaseAwareStreamEvent) -> Void,
        _ phaseAwareOverload: Void = ()
    ) async throws -> String {
        try await generate(
            messages: messages,
            options: options,
            control: control,
            onPhaseAwareEvent: onPhaseAwareEvent
        )
    }

    public func generate(
        messages: [LLMChatMessage],
        options: GenerationOptions,
        control: LLMGenerationControl?,
        onPhaseAwareEvent: @escaping @Sendable (LLMPhaseAwareStreamEvent) -> Void
    ) async throws -> String {
        guard let route = lifecycle.routingSnapshot else {
            throw LocalLLMEngineError.noSelectionLoaded
        }

        switch route.info.selection {
        case .installed:
            let shouldRefreshInputModalities = LLMChatMessage.containsMultimodalInput(in: messages)
            do {
                let result = try await withInstalledLlamaRuntime(route) { [llamaEngine] in
                    try await llamaEngine.generate(
                        messages: messages,
                        options: options,
                        control: control,
                        onPhaseAwareEvent: onPhaseAwareEvent
                    )
                }
                if shouldRefreshInputModalities {
                    await refreshInstalledInputModalities(for: route)
                }
                return result
            } catch {
                if shouldRefreshInputModalities {
                    await refreshInstalledInputModalities(for: route)
                }
                throw error
            }
        case .system(.appleIntelligence):
            do {
                return try await appleIntelligenceEngine.generate(
                    messages: messages,
                    options: options,
                    control: control,
                    onPhaseAwareEvent: onPhaseAwareEvent
                )
            } catch let error as LLMEngineError {
                throw error
            } catch {
                throw LocalLLMEngineError.systemModelGenerationFailed(error.localizedDescription)
            }
        }
    }

    public func generate(
        system: String,
        prompt: String,
        options: GenerationOptions,
        onPhaseAwareEvent: @Sendable (LLMPhaseAwareStreamEvent) -> Void,
        _ phaseAwareOverload: Void = ()
    ) async throws -> String {
        try await generate(
            system: system,
            prompt: prompt,
            options: options,
            control: nil,
            onPhaseAwareEvent: onPhaseAwareEvent,
            phaseAwareOverload
        )
    }

    public func generate(
        system: String,
        prompt: String,
        options: GenerationOptions,
        control: LLMGenerationControl? = nil,
        onPhaseAwareEvent: @Sendable (LLMPhaseAwareStreamEvent) -> Void,
        _ phaseAwareOverload: Void = ()
    ) async throws -> String {
        guard let route = lifecycle.routingSnapshot else {
            throw LocalLLMEngineError.noSelectionLoaded
        }

        switch route.info.selection {
        case .installed:
            return try await withInstalledLlamaRuntime(route) { [llamaEngine] in
                try await llamaEngine.generate(
                    system: system,
                    prompt: prompt,
                    options: options,
                    control: control,
                    onPhaseAwareEvent: onPhaseAwareEvent
                )
            }
        case .system(.appleIntelligence):
            do {
                return try await appleIntelligenceEngine.generate(
                    system: system,
                    prompt: prompt,
                    options: options,
                    control: control,
                    onPhaseAwareEvent: onPhaseAwareEvent
                )
            } catch {
                throw LocalLLMEngineError.systemModelGenerationFailed(error.localizedDescription)
            }
        }
    }

    public func generatePhased(
        system: String,
        prompt: String,
        options: GenerationOptions,
        control: LLMGenerationControl? = nil,
        onEvent: @escaping @Sendable (LLMGenerationStreamEvent) -> Void = { _ in }
    ) async throws -> LLMGenerationResult {
        guard let route = lifecycle.routingSnapshot else {
            throw LocalLLMEngineError.noSelectionLoaded
        }

        switch route.info.selection {
        case .installed:
            return try await withInstalledLlamaRuntime(route) { [llamaEngine] in
                try await llamaEngine.generatePhased(
                    system: system,
                    prompt: prompt,
                    options: options,
                    control: control,
                    onEvent: onEvent
                )
            }
        case .system(.appleIntelligence):
            do {
                return try await appleIntelligenceEngine.generatePhased(
                    system: system,
                    prompt: prompt,
                    options: options,
                    control: control,
                    onEvent: onEvent
                )
            } catch {
                throw LocalLLMEngineError.systemModelGenerationFailed(error.localizedDescription)
            }
        }
    }

    public func generatePhased(
        messages: [LLMChatMessage],
        options: GenerationOptions,
        control: LLMGenerationControl? = nil,
        onEvent: @escaping @Sendable (LLMGenerationStreamEvent) -> Void = { _ in }
    ) async throws -> LLMGenerationResult {
        guard let route = lifecycle.routingSnapshot else {
            throw LocalLLMEngineError.noSelectionLoaded
        }

        switch route.info.selection {
        case .installed:
            let shouldRefreshInputModalities = LLMChatMessage.containsMultimodalInput(in: messages)
            do {
                let result = try await withInstalledLlamaRuntime(route) { [llamaEngine] in
                    try await llamaEngine.generatePhased(
                        messages: messages,
                        options: options,
                        control: control,
                        onEvent: onEvent
                    )
                }
                if shouldRefreshInputModalities {
                    await refreshInstalledInputModalities(for: route)
                }
                return result
            } catch {
                if shouldRefreshInputModalities {
                    await refreshInstalledInputModalities(for: route)
                }
                throw error
            }
        case .system(.appleIntelligence):
            do {
                return try await appleIntelligenceEngine.generatePhased(
                    messages: messages,
                    options: options,
                    control: control,
                    onEvent: onEvent
                )
            } catch let error as LLMEngineError {
                throw error
            } catch {
                throw LocalLLMEngineError.systemModelGenerationFailed(error.localizedDescription)
            }
        }
    }

    public func generateWithTools(
        _ request: LLMToolGenerationRequest,
        onPhaseAwareEvent: @escaping @Sendable (LLMToolPhaseAwareStreamEvent) -> Void = { _ in }
    ) async throws -> LLMToolGenerationResult {
        try await generateWithTools(
            request,
            control: nil,
            onPhaseAwareEvent: onPhaseAwareEvent
        )
    }

    public func generateWithTools(
        _ request: LLMToolGenerationRequest,
        control: LLMGenerationControl? = nil,
        onPhaseAwareEvent: @escaping @Sendable (LLMToolPhaseAwareStreamEvent) -> Void = { _ in }
    ) async throws -> LLMToolGenerationResult {
        guard let route = lifecycle.routingSnapshot else {
            throw LocalLLMEngineError.noSelectionLoaded
        }

        switch route.info.selection {
        case .installed:
            let shouldRefreshInputModalities = request.messages.map {
                LLMChatMessage.containsMultimodalInput(in: $0)
            } ?? false
            do {
                let result = try await withInstalledLlamaRuntime(route) { [llamaEngine] in
                    try await llamaEngine.generateWithTools(
                        request,
                        control: control,
                        onPhaseAwareEvent: onPhaseAwareEvent
                    )
                }
                if shouldRefreshInputModalities {
                    await refreshInstalledInputModalities(for: route)
                }
                return result
            } catch {
                if shouldRefreshInputModalities {
                    await refreshInstalledInputModalities(for: route)
                }
                throw error
            }
        case .system(.appleIntelligence):
            do {
                return try await appleIntelligenceEngine.generateWithTools(
                    request,
                    control: control,
                    onPhaseAwareEvent: onPhaseAwareEvent
                )
            } catch {
                throw LocalLLMEngineError.systemModelGenerationFailed(error.localizedDescription)
            }
        }
    }

    public func generateWithToolsPhased(
        _ request: LLMToolGenerationRequest,
        control: LLMGenerationControl? = nil,
        onEvent: @escaping @Sendable (LLMToolPhasedStreamEvent) -> Void = { _ in }
    ) async throws -> LLMToolPhasedGenerationResult {
        guard let route = lifecycle.routingSnapshot else {
            throw LocalLLMEngineError.noSelectionLoaded
        }

        switch route.info.selection {
        case .installed:
            let shouldRefreshInputModalities = request.messages.map {
                LLMChatMessage.containsMultimodalInput(in: $0)
            } ?? false
            do {
                let result = try await withInstalledLlamaRuntime(route) { [llamaEngine] in
                    try await llamaEngine.generateWithToolsPhased(
                        request,
                        control: control,
                        onEvent: onEvent
                    )
                }
                if shouldRefreshInputModalities {
                    await refreshInstalledInputModalities(for: route)
                }
                return result
            } catch {
                if shouldRefreshInputModalities {
                    await refreshInstalledInputModalities(for: route)
                }
                throw error
            }
        case .system(.appleIntelligence):
            do {
                return try await appleIntelligenceEngine.generateWithToolsPhased(
                    request,
                    control: control,
                    onEvent: onEvent
                )
            } catch {
                throw LocalLLMEngineError.systemModelGenerationFailed(error.localizedDescription)
            }
        }
    }

    public func currentModelSupportsAudioStreaming() async throws -> Bool {
        guard let route = lifecycle.routingSnapshot else {
            throw LocalLLMEngineError.noSelectionLoaded
        }

        switch route.info.selection {
        case .installed:
            do {
                let supported = try await withInstalledLlamaRuntime(route) { [llamaEngine] in
                    try await llamaEngine.currentModelSupportsAudioStreaming()
                }
                await refreshInstalledInputModalities(for: route)
                return supported
            } catch {
                await refreshInstalledInputModalities(for: route)
                throw error
            }
        case .system(.appleIntelligence):
            return false
        }
    }

    public func currentAudioSampleRate() async throws -> Int? {
        guard let route = lifecycle.routingSnapshot else {
            throw LocalLLMEngineError.noSelectionLoaded
        }

        switch route.info.selection {
        case .installed:
            do {
                let rate = try await withInstalledLlamaRuntime(route) { [llamaEngine] in
                    try await llamaEngine.currentAudioSampleRate()
                }
                await refreshInstalledInputModalities(for: route)
                return rate
            } catch {
                await refreshInstalledInputModalities(for: route)
                throw error
            }
        case .system(.appleIntelligence):
            return nil
        }
    }

    public func streamAudio(
        chunks: AsyncThrowingStream<LocalLLMAudioStreamChunk, Error>,
        options: LocalLLMAudioStreamOptions = LocalLLMAudioStreamOptions(),
        onEvent: @escaping @Sendable (LocalLLMAudioStreamEvent) -> Void = { _ in }
    ) async throws -> LocalLLMAudioStreamResult {
        guard let route = lifecycle.routingSnapshot else {
            throw LocalLLMEngineError.noSelectionLoaded
        }

        switch route.info.selection {
        case .installed:
            do {
                let result = try await withInstalledLlamaRuntime(route) { [llamaEngine] in
                    try await llamaEngine.streamAudio(
                        chunks: chunks,
                        options: options,
                        onEvent: onEvent
                    )
                }
                await refreshInstalledInputModalities(for: route)
                return result
            } catch {
                await refreshInstalledInputModalities(for: route)
                throw error
            }
        case .system(.appleIntelligence):
            throw LLMEngineError.unsupportedInputModality(.audio)
        }
    }

    public func streamAudio(
        chunks: AsyncStream<LocalLLMAudioStreamChunk>,
        options: LocalLLMAudioStreamOptions = LocalLLMAudioStreamOptions(),
        onEvent: @escaping @Sendable (LocalLLMAudioStreamEvent) -> Void = { _ in }
    ) async throws -> LocalLLMAudioStreamResult {
        guard let route = lifecycle.routingSnapshot else {
            throw LocalLLMEngineError.noSelectionLoaded
        }

        switch route.info.selection {
        case .installed:
            do {
                let result = try await withInstalledLlamaRuntime(route) { [llamaEngine] in
                    try await llamaEngine.streamAudio(
                        chunks: chunks,
                        options: options,
                        onEvent: onEvent
                    )
                }
                await refreshInstalledInputModalities(for: route)
                return result
            } catch {
                await refreshInstalledInputModalities(for: route)
                throw error
            }
        case .system(.appleIntelligence):
            throw LLMEngineError.unsupportedInputModality(.audio)
        }
    }

    public func streamAudio(
        samples: [Float],
        sampleRate: Int = 16_000,
        chunkFrameCount: Int = 4_800,
        options: LocalLLMAudioStreamOptions = LocalLLMAudioStreamOptions(),
        onEvent: @escaping @Sendable (LocalLLMAudioStreamEvent) -> Void = { _ in }
    ) async throws -> LocalLLMAudioStreamResult {
        guard let route = lifecycle.routingSnapshot else {
            throw LocalLLMEngineError.noSelectionLoaded
        }

        switch route.info.selection {
        case .installed:
            do {
                let result = try await withInstalledLlamaRuntime(route) { [llamaEngine] in
                    try await llamaEngine.streamAudio(
                        samples: samples,
                        sampleRate: sampleRate,
                        chunkFrameCount: chunkFrameCount,
                        options: options,
                        onEvent: onEvent
                    )
                }
                await refreshInstalledInputModalities(for: route)
                return result
            } catch {
                await refreshInstalledInputModalities(for: route)
                throw error
            }
        case .system(.appleIntelligence):
            throw LLMEngineError.unsupportedInputModality(.audio)
        }
    }
}

public actor LocalLLMSession {
    private let system: String
    private var loadedInfo: LocalLLMLoadedModelInfo?
    private var llamaEngine: LlamaEngine?
    private var appleIntelligenceSession: AppleIntelligenceSession?

    public init(
        selection: LLMModelSelection,
        system: String = "",
        from library: ModelLibrary,
        requestedContext: Int,
        configuration: LocalLLMEngineConfiguration = LocalLLMEngineConfiguration()
    ) async throws {
        self.system = system

        switch selection {
        case .installed(let id):
            let model = await MainActor.run {
                library.model(id: id)
            }
            let root = await MainActor.run {
                library.root
            }
            guard let model else {
                throw LocalLLMEngineError.installedModelNotFound(id)
            }

            let engine = LlamaEngine(configuration: configuration.makeLlamaConfiguration())
            let loaded = try await engine.load(
                model: model,
                from: root,
                requestedContext: requestedContext
            )
            self.llamaEngine = engine
            self.loadedInfo = LocalLLMLoadedModelInfo(
                selection: selection,
                displayName: loaded.displayName ?? loaded.filename,
                contextSize: loaded.contextSize,
                trainingContextSize: loaded.trainingContextSize,
                supportsGrammar: true,
                usesExactTokenCounts: true,
                supportsMTPAcceleration: loaded.supportsMTPAcceleration,
                supportedInputModalities: loaded.supportedInputModalities,
                thinkingCapabilities: loaded.thinkingCapabilities
            )

        case .system(.appleIntelligence):
            let availability = AppleIntelligenceEngine.availability()
            guard availability.isAvailable else {
                throw LocalLLMEngineError.unavailableSystemModel(.appleIntelligence)
            }

            self.appleIntelligenceSession = AppleIntelligenceSession(
                system: system,
                configuration: configuration.makeAppleIntelligenceConfiguration()
            )
            self.loadedInfo = LocalLLMLoadedModelInfo(
                selection: selection,
                displayName: AppleIntelligenceEngine.displayName,
                contextSize: availability.contextSize,
                trainingContextSize: availability.contextSize,
                supportsGrammar: false,
                usesExactTokenCounts: false,
                supportedInputModalities: [.text]
            )
        }
    }

    public func currentLoadedModelInfo() -> LocalLLMLoadedModelInfo? {
        loadedInfo
    }

    public func currentSelection() -> LLMModelSelection? {
        loadedInfo?.selection
    }

    public func currentModelID() -> UUID? {
        guard case .installed(let id) = loadedInfo?.selection else { return nil }
        return id
    }

    public func currentContextSize() -> Int {
        loadedInfo?.contextSize ?? 0
    }

    public func preflight(
        prompt: String,
        options: GenerationOptions
    ) async throws -> LLMGenerationPreflight {
        guard let loadedInfo else {
            throw LocalLLMEngineError.noSelectionLoaded
        }

        switch loadedInfo.selection {
        case .installed:
            guard let llamaEngine else {
                throw LocalLLMEngineError.noSelectionLoaded
            }
            return try await llamaEngine.preflight(
                system: system,
                prompt: prompt,
                options: options
            )
        case .system(.appleIntelligence):
            guard let appleIntelligenceSession else {
                throw LocalLLMEngineError.noSelectionLoaded
            }
            do {
                return try await appleIntelligenceSession.preflight(
                    prompt: prompt,
                    options: options
                )
            } catch {
                throw LocalLLMEngineError.systemModelGenerationFailed(error.localizedDescription)
            }
        }
    }

    public func generate(
        prompt: String,
        options: GenerationOptions,
        onEvent: @Sendable (LLMStreamEvent) -> Void
    ) async throws -> String {
        try await generate(
            prompt: prompt,
            options: options,
            control: nil,
            onEvent: onEvent
        )
    }

    public func generate(
        prompt: String,
        options: GenerationOptions,
        control: LLMGenerationControl? = nil,
        onEvent: @Sendable (LLMStreamEvent) -> Void
    ) async throws -> String {
        guard let loadedInfo else {
            throw LocalLLMEngineError.noSelectionLoaded
        }

        switch loadedInfo.selection {
        case .installed:
            guard let llamaEngine else {
                throw LocalLLMEngineError.noSelectionLoaded
            }
            return try await llamaEngine.generate(
                system: system,
                prompt: prompt,
                options: options,
                control: control,
                onEvent: onEvent
            )
        case .system(.appleIntelligence):
            guard let appleIntelligenceSession else {
                throw LocalLLMEngineError.noSelectionLoaded
            }
            do {
                return try await appleIntelligenceSession.generate(
                    prompt: prompt,
                    options: options,
                    control: control,
                    onEvent: onEvent
                )
            } catch {
                throw LocalLLMEngineError.systemModelGenerationFailed(error.localizedDescription)
            }
        }
    }

    public func generate(
        prompt: String,
        options: GenerationOptions,
        onPhaseAwareEvent: @Sendable (LLMPhaseAwareStreamEvent) -> Void,
        _ phaseAwareOverload: Void = ()
    ) async throws -> String {
        try await generate(
            prompt: prompt,
            options: options,
            control: nil,
            onPhaseAwareEvent: onPhaseAwareEvent,
            phaseAwareOverload
        )
    }

    public func generate(
        prompt: String,
        options: GenerationOptions,
        control: LLMGenerationControl? = nil,
        onPhaseAwareEvent: @Sendable (LLMPhaseAwareStreamEvent) -> Void,
        _ phaseAwareOverload: Void = ()
    ) async throws -> String {
        guard let loadedInfo else {
            throw LocalLLMEngineError.noSelectionLoaded
        }

        switch loadedInfo.selection {
        case .installed:
            guard let llamaEngine else {
                throw LocalLLMEngineError.noSelectionLoaded
            }
            return try await llamaEngine.generate(
                system: system,
                prompt: prompt,
                options: options,
                control: control,
                onPhaseAwareEvent: onPhaseAwareEvent
            )
        case .system(.appleIntelligence):
            guard let appleIntelligenceSession else {
                throw LocalLLMEngineError.noSelectionLoaded
            }
            do {
                return try await appleIntelligenceSession.generate(
                    prompt: prompt,
                    options: options,
                    control: control,
                    onPhaseAwareEvent: onPhaseAwareEvent
                )
            } catch {
                throw LocalLLMEngineError.systemModelGenerationFailed(error.localizedDescription)
            }
        }
    }

    public func generatePhased(
        prompt: String,
        options: GenerationOptions,
        control: LLMGenerationControl? = nil,
        onEvent: @escaping @Sendable (LLMGenerationStreamEvent) -> Void = { _ in }
    ) async throws -> LLMGenerationResult {
        guard let loadedInfo else {
            throw LocalLLMEngineError.noSelectionLoaded
        }

        switch loadedInfo.selection {
        case .installed:
            guard let llamaEngine else {
                throw LocalLLMEngineError.noSelectionLoaded
            }
            return try await llamaEngine.generatePhased(
                system: system,
                prompt: prompt,
                options: options,
                control: control,
                onEvent: onEvent
            )
        case .system(.appleIntelligence):
            guard let appleIntelligenceSession else {
                throw LocalLLMEngineError.noSelectionLoaded
            }
            do {
                let finalText = try await appleIntelligenceSession.generate(
                    prompt: prompt,
                    options: options,
                    control: control,
                    onPhaseAwareEvent: { event in
                        onEvent(LLMGenerationStreamEvent(adapting: event))
                    }
                )
                return LLMGenerationResult(
                    finalText: finalText,
                    phaseSegments: finalText.isEmpty
                        ? []
                        : [LLMGenerationPhaseSegment(phase: .final, text: finalText)]
                )
            } catch {
                throw LocalLLMEngineError.systemModelGenerationFailed(error.localizedDescription)
            }
        }
    }

    public func unload() async {
        loadedInfo = nil
        await llamaEngine?.unload()
        llamaEngine = nil
        appleIntelligenceSession = nil
    }
}

public enum LocalLLMRuntimeSmoke {
    public static func defaultModelParameterSummary() -> String {
        LlamaRuntimeSmoke.defaultModelParameterSummary()
    }

    public static func defaultContextBatchSize() -> UInt32 {
        LlamaRuntimeSmoke.defaultContextBatchSize()
    }
}
