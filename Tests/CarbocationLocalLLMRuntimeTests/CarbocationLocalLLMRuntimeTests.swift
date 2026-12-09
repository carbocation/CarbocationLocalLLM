import CarbocationLocalLLM
@testable import CarbocationLocalLLMRuntime
import XCTest

final class CarbocationLocalLLMRuntimeTests: XCTestCase {
    func testLifecycleOnlyNewestOperationCanPublishLoadedInfo() {
        let originalID = UUID()
        let newestID = UUID()
        let original = Self.loadedInfo(selection: .installed(originalID), displayName: "Original")
        let newest = Self.loadedInfo(selection: .installed(newestID), displayName: "Newest")
        var lifecycle = LocalLLMEngineLifecycleState()
        lifecycle.replacePublishedInfo(original)

        let firstLoad = lifecycle.beginOperation()
        XCTAssertEqual(firstLoad.previousInfo, original)
        XCTAssertNil(lifecycle.loadedInfo, "A transition must not expose the previous selection as usable.")

        let secondLoad = lifecycle.beginOperation()
        XCTAssertTrue(lifecycle.publish(newest, for: secondLoad))
        XCTAssertFalse(lifecycle.publish(original, for: firstLoad))
        XCTAssertEqual(lifecycle.loadedInfo, newest)
    }

    func testLifecycleFailedReplacementCannotLeaveStaleLoadedInfo() {
        let original = Self.loadedInfo(selection: .installed(UUID()), displayName: "Original")
        var lifecycle = LocalLLMEngineLifecycleState()
        lifecycle.replacePublishedInfo(original)

        let replacement = lifecycle.beginOperation()
        XCTAssertEqual(replacement.previousInfo, original)
        XCTAssertNil(lifecycle.loadedInfo)

        XCTAssertTrue(lifecycle.publish(nil, for: replacement))
        XCTAssertNil(lifecycle.loadedInfo)
    }

    func testLifecycleCanRestorePreviousInfoWhenRuntimeIsKnownUnchanged() {
        let original = Self.loadedInfo(selection: .installed(UUID()), displayName: "Original")
        var lifecycle = LocalLLMEngineLifecycleState()
        lifecycle.replacePublishedInfo(original)

        let rejectedReplacement = lifecycle.beginOperation()

        XCTAssertTrue(lifecycle.publish(rejectedReplacement.previousInfo, for: rejectedReplacement))
        XCTAssertEqual(lifecycle.loadedInfo, original)
    }

    func testLifecycleUnloadInvalidatesAnOlderLoadCompletion() {
        let loaded = Self.loadedInfo(selection: .installed(UUID()), displayName: "Loaded late")
        var lifecycle = LocalLLMEngineLifecycleState()

        let load = lifecycle.beginOperation()
        let unload = lifecycle.beginOperation()

        XCTAssertTrue(lifecycle.publish(nil, for: unload))
        XCTAssertFalse(lifecycle.publish(loaded, for: load))
        XCTAssertNil(lifecycle.loadedInfo)
    }

    func testLocalLLMConfigurationDisablesMTPByDefault() {
        let configuration = LocalLLMEngineConfiguration()

        XCTAssertEqual(configuration.accelerationPolicy, .disabled)
        XCTAssertEqual(configuration.mtpMaxDraftTokens, 1)
        XCTAssertNil(configuration.llamaMicroBatchSizeLimit)
    }

    func testLocalLLMEngineAudioStreamingRequiresLoadedSelection() async throws {
        let engine = LocalLLMEngine()

        do {
            _ = try await engine.currentModelSupportsAudioStreaming()
            XCTFail("Expected noSelectionLoaded when querying audio streaming support without a model.")
        } catch let error as LocalLLMEngineError {
            guard case .noSelectionLoaded = error else {
                return XCTFail("Expected noSelectionLoaded, got \(error)")
            }
        }

        do {
            _ = try await engine.currentAudioSampleRate()
            XCTFail("Expected noSelectionLoaded when querying audio sample rate without a model.")
        } catch let error as LocalLLMEngineError {
            guard case .noSelectionLoaded = error else {
                return XCTFail("Expected noSelectionLoaded, got \(error)")
            }
        }

        do {
            _ = try await engine.streamAudio(samples: [Float](repeating: 0, count: 1_600), sampleRate: 16_000)
            XCTFail("Expected noSelectionLoaded when streaming audio without a model.")
        } catch let error as LocalLLMEngineError {
            guard case .noSelectionLoaded = error else {
                return XCTFail("Expected noSelectionLoaded, got \(error)")
            }
        }
    }

    private static func loadedInfo(
        selection: LLMModelSelection,
        displayName: String
    ) -> LocalLLMLoadedModelInfo {
        LocalLLMLoadedModelInfo(
            selection: selection,
            displayName: displayName,
            contextSize: 4_096,
            trainingContextSize: 32_768,
            supportsGrammar: true,
            usesExactTokenCounts: true
        )
    }

    func testInstalledModelInfoReconcilesLazyProjectorCapabilitiesForMatchingModel() {
        let modelID = UUID()
        let otherModelID = UUID()
        let declaredInfo = LocalLLMLoadedModelInfo(
            selection: .installed(modelID),
            displayName: "Fixture",
            contextSize: 4_096,
            trainingContextSize: 32_768,
            supportsGrammar: true,
            usesExactTokenCounts: true,
            supportedInputModalities: [.text, .image, .audio]
        )

        let downgraded = LocalLLMEngine.reconciledInstalledModelInfo(
            currentInfo: declaredInfo,
            expectedSelection: .installed(modelID),
            runtimeModelID: modelID,
            runtimeInputModalities: [.text]
        )
        XCTAssertEqual(downgraded?.supportedInputModalities, [.text])

        let narrowed = LocalLLMEngine.reconciledInstalledModelInfo(
            currentInfo: declaredInfo,
            expectedSelection: .installed(modelID),
            runtimeModelID: modelID,
            runtimeInputModalities: [.text, .image]
        )
        XCTAssertEqual(narrowed?.supportedInputModalities, [.text, .image])

        XCTAssertNil(LocalLLMEngine.reconciledInstalledModelInfo(
            currentInfo: declaredInfo,
            expectedSelection: .installed(modelID),
            runtimeModelID: otherModelID,
            runtimeInputModalities: [.text]
        ))
    }

    func testSelectionStorageRoundTripsInstalledAndSystemModels() throws {
        let id = UUID()
        XCTAssertEqual(LLMModelSelection(storageValue: id.uuidString), .installed(id))
        XCTAssertEqual(
            LLMModelSelection(storageValue: LLMSystemModelID.appleIntelligence.rawValue),
            .system(.appleIntelligence)
        )
        XCTAssertNil(LLMModelSelection(storageValue: "not-a-model"))
    }

    func testSelectionCodableUsesStorageValue() throws {
        let selection = LLMModelSelection.system(.appleIntelligence)
        let data = try JSONEncoder().encode(selection)

        XCTAssertEqual(String(data: data, encoding: .utf8), "\"system.apple-intelligence\"")
        XCTAssertEqual(try JSONDecoder().decode(LLMModelSelection.self, from: data), selection)
    }

    func testAvailableSystemModelsUseUnifiedSelectionIDs() {
        for option in LocalLLMEngine.availableSystemModels() {
            XCTAssertEqual(option.id, option.selection.storageValue)
            XCTAssertTrue(option.contextLength > 0)
        }
    }

    @MainActor
    func testCapabilitiesDescribeGrammarSupportByProvider() {
        let installedID = UUID()
        let installed = LocalLLMEngine.capabilities(for: .installed(installedID))
        XCTAssertTrue(installed.supportsGrammar)
        XCTAssertTrue(installed.usesExactTokenCounts)
        XCTAssertEqual(installed.supportedInputModalities, [.text])
        XCTAssertFalse(installed.supportsVision)
        XCTAssertFalse(installed.supportsAudio)

        let system = LocalLLMEngine.capabilities(for: .system(.appleIntelligence))
        XCTAssertFalse(system.supportsGrammar)
        XCTAssertFalse(system.usesExactTokenCounts)
        XCTAssertEqual(system.supportedInputModalities, [.text])
        XCTAssertFalse(system.supportsVision)
        XCTAssertFalse(system.supportsAudio)
    }

    @MainActor
    func testCapabilitiesKeepModelTextOnlyWhenMMProjIsNotRecognizedByMTMD() async throws {
        let root = try makeTemporaryDirectory()
        let library = ModelLibrary(root: root, searchConfiguration: .managedOnly, contextLengthProbe: { _ in nil })
        let model = InstalledModel(
            displayName: "Invalid Projector",
            filename: "Fixture-Q4_K_M.gguf",
            sizeBytes: 20,
            contextLength: 4_096,
            quantization: "Q4_K_M",
            source: .imported,
            artifacts: [
                InstalledModelArtifact(
                    role: .primaryModel,
                    relativePath: "Fixture-Q4_K_M.gguf",
                    sizeBytes: 9
                ),
                InstalledModelArtifact(
                    role: .mmproj,
                    relativePath: "Fixture-mmproj-Q8_0.gguf",
                    sizeBytes: 11
                )
            ]
        )
        let directory = model.directory(in: root)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data("fake gguf".utf8).write(to: model.weightsURL(in: root))
        try Data("fake mmproj".utf8).write(to: try XCTUnwrap(model.mmprojURL(in: root)))
        try LocalLLMJSON.makePrettyEncoder().encode(model).write(to: model.metadataURL(in: root))

        await library.refresh()

        let capabilities = LocalLLMEngine.capabilities(for: .installed(model.id), in: library)
        XCTAssertEqual(capabilities.supportedInputModalities, [.text])
        XCTAssertFalse(capabilities.supportsVision)
        XCTAssertFalse(capabilities.supportsAudio)
    }

    @MainActor
    func testLoadPlanRefreshesBeforeResolvingInstalledModel() async throws {
        let root = try makeTemporaryDirectory()
        let library = ModelLibrary(root: root, searchConfiguration: .managedOnly, contextLengthProbe: { _ in nil })
        let model = try installFixtureModel(
            displayName: "Planned Model",
            contextLength: 32_768,
            in: root
        )

        let stalePlan = await LocalLLMEngine.loadPlan(
            from: model.id.uuidString,
            in: library,
            refreshingLibrary: false
        )
        XCTAssertNil(stalePlan)

        let resolvedPlan = await LocalLLMEngine.loadPlan(from: model.id.uuidString, in: library)
        let plan = try XCTUnwrap(resolvedPlan)

        XCTAssertEqual(plan.selection, .installed(model.id))
        XCTAssertEqual(plan.displayName, "Planned Model")
        XCTAssertEqual(plan.requestedContext, LlamaContextPolicy.defaultAutoCap)
        XCTAssertEqual(plan.capabilities.contextSize, 32_768)
        XCTAssertTrue(plan.capabilities.supportsGrammar)
        XCTAssertTrue(plan.capabilities.usesExactTokenCounts)
    }

    @MainActor
    func testLoadPlanReturnsNilForInvalidAndDeletedSelections() async throws {
        let root = try makeTemporaryDirectory()
        let library = ModelLibrary(root: root, searchConfiguration: .managedOnly, contextLengthProbe: { _ in nil })
        let model = try installFixtureModel(displayName: "Deleted Model", contextLength: 8_192, in: root)

        let invalidPlan = await LocalLLMEngine.loadPlan(from: "not-a-model", in: library)
        XCTAssertNil(invalidPlan)

        let existingPlan = await LocalLLMEngine.loadPlan(from: model.id.uuidString, in: library)
        XCTAssertNotNil(existingPlan)

        try FileManager.default.removeItem(at: model.directory(in: root))

        let deletedPlan = await LocalLLMEngine.loadPlan(from: model.id.uuidString, in: library)
        XCTAssertNil(deletedPlan)
    }

    @MainActor
    func testLoadPlanHonorsAutoAndManualContextPolicy() async throws {
        let root = try makeTemporaryDirectory()
        let library = ModelLibrary(root: root, searchConfiguration: .managedOnly, contextLengthProbe: { _ in nil })
        let model = try installFixtureModel(
            displayName: "Context Model",
            contextLength: 65_536,
            in: root
        )
        let suiteName = "CarbocationLocalLLMRuntimeTests-\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let automaticPlan = await LocalLLMEngine.loadPlan(
            from: model.id.uuidString,
            in: library,
            defaults: defaults
        )
        let automatic = try XCTUnwrap(automaticPlan)
        XCTAssertEqual(automatic.requestedContext, LlamaContextPolicy.defaultAutoCap)

        defaults.set(LlamaContextMode.manual.rawValue, forKey: "llama.contextMode")
        defaults.set(32_768, forKey: "llama.numCtx")

        let manualPlan = await LocalLLMEngine.loadPlan(
            from: model.id.uuidString,
            in: library,
            defaults: defaults,
            refreshingLibrary: false
        )
        let manual = try XCTUnwrap(manualPlan)
        XCTAssertEqual(manual.requestedContext, 32_768)
    }

    @MainActor
    func testLoadPlanUsesCalibrationAsAutomaticUpperBound() async throws {
        let root = try makeTemporaryDirectory()
        let library = ModelLibrary(root: root, searchConfiguration: .managedOnly, contextLengthProbe: { _ in nil })
        let model = try installFixtureModel(
            displayName: "Calibrated Context Model",
            contextLength: 131_072,
            in: root
        )
        let suiteName = "CarbocationLocalLLMRuntimeCalibrationTests-\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }
        defaults.set("device-a", forKey: LlamaContextCalibrationStore.deviceIDDefaultsKey)
        let store = LlamaContextCalibrationStore(defaults: defaults)
        let runtime = LocalLLMEngine.contextCalibrationRuntimeFingerprint()
        store.save(LlamaContextCalibrationRecord(
            key: store.key(for: model, runtime: runtime),
            maximumSupportedContext: 65_536,
            probedTiers: [
                LlamaContextCalibrationProbe(context: 32_768, succeeded: true),
                LlamaContextCalibrationProbe(context: 65_536, succeeded: true),
                LlamaContextCalibrationProbe(context: 131_072, succeeded: false)
            ]
        ))

        let autoPlan = await LocalLLMEngine.loadPlan(
            from: model.id.uuidString,
            in: library,
            defaults: defaults,
            refreshingLibrary: true,
            calibrationStore: store
        )
        XCTAssertEqual(try XCTUnwrap(autoPlan).requestedContext, LlamaContextPolicy.defaultAutoCap)

        defaults.set(262_144, forKey: LlamaContextPreferenceKeys().autoContextLimit)
        let boundedAutoPlan = await LocalLLMEngine.loadPlan(
            from: model.id.uuidString,
            in: library,
            defaults: defaults,
            refreshingLibrary: false,
            calibrationStore: store
        )
        XCTAssertEqual(try XCTUnwrap(boundedAutoPlan).requestedContext, 65_536)

        defaults.set(LlamaContextMode.manual.rawValue, forKey: "llama.contextMode")
        defaults.set(32_768, forKey: "llama.numCtx")

        let manualPlan = await LocalLLMEngine.loadPlan(
            from: model.id.uuidString,
            in: library,
            defaults: defaults,
            refreshingLibrary: false,
            calibrationStore: store
        )
        XCTAssertEqual(try XCTUnwrap(manualPlan).requestedContext, 32_768)
    }

    @MainActor
    func testLoadPlanAutoMaximumTracksSelectedModelCalibration() async throws {
        let root = try makeTemporaryDirectory()
        let library = ModelLibrary(root: root, searchConfiguration: .managedOnly, contextLengthProbe: { _ in nil })
        let smallerModel = try installFixtureModel(
            displayName: "65K Calibrated Model",
            contextLength: 131_072,
            in: root
        )
        let largerModel = try installFixtureModel(
            displayName: "128K Calibrated Model",
            contextLength: 262_144,
            in: root
        )
        let suiteName = "CarbocationLocalLLMRuntimeCalibrationTests-\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }
        defaults.set("device-a", forKey: LlamaContextCalibrationStore.deviceIDDefaultsKey)
        let keys = LlamaContextPreferenceKeys()
        defaults.set(65_536, forKey: keys.autoContextLimit)
        defaults.set(true, forKey: keys.autoContextLimitUsesMaximum)

        let store = LlamaContextCalibrationStore(defaults: defaults)
        let runtime = LocalLLMEngine.contextCalibrationRuntimeFingerprint()
        store.save(LlamaContextCalibrationRecord(
            key: store.key(for: smallerModel, runtime: runtime),
            maximumSupportedContext: 65_536,
            probedTiers: [
                LlamaContextCalibrationProbe(context: 65_536, succeeded: true),
                LlamaContextCalibrationProbe(context: 131_072, succeeded: false)
            ]
        ))
        store.save(LlamaContextCalibrationRecord(
            key: store.key(for: largerModel, runtime: runtime),
            maximumSupportedContext: 131_072,
            probedTiers: [
                LlamaContextCalibrationProbe(context: 65_536, succeeded: true),
                LlamaContextCalibrationProbe(context: 131_072, succeeded: true),
                LlamaContextCalibrationProbe(context: 262_144, succeeded: false)
            ]
        ))

        let smallerPlan = await LocalLLMEngine.loadPlan(
            from: smallerModel.id.uuidString,
            in: library,
            defaults: defaults,
            refreshingLibrary: true,
            calibrationStore: store
        )
        XCTAssertEqual(try XCTUnwrap(smallerPlan).requestedContext, 65_536)

        let largerPlan = await LocalLLMEngine.loadPlan(
            from: largerModel.id.uuidString,
            in: library,
            defaults: defaults,
            refreshingLibrary: false,
            calibrationStore: store
        )
        XCTAssertEqual(try XCTUnwrap(largerPlan).requestedContext, 131_072)

        defaults.set(false, forKey: keys.autoContextLimitUsesMaximum)
        let fixedPlan = await LocalLLMEngine.loadPlan(
            from: largerModel.id.uuidString,
            in: library,
            defaults: defaults,
            refreshingLibrary: false,
            calibrationStore: store
        )
        XCTAssertEqual(try XCTUnwrap(fixedPlan).requestedContext, 65_536)
    }

    @MainActor
    func testLoadPlanDoesNotPromoteAutoModeToMaximumCalibratedContext() async throws {
        let root = try makeTemporaryDirectory()
        let library = ModelLibrary(root: root, searchConfiguration: .managedOnly, contextLengthProbe: { _ in nil })
        let model = try installFixtureModel(
            displayName: "Very Long Context Model",
            contextLength: 262_144,
            in: root
        )
        let suiteName = "CarbocationLocalLLMRuntimeCalibrationTests-\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }
        defaults.set("device-a", forKey: LlamaContextCalibrationStore.deviceIDDefaultsKey)
        let store = LlamaContextCalibrationStore(defaults: defaults)
        let runtime = LocalLLMEngine.contextCalibrationRuntimeFingerprint()
        store.save(LlamaContextCalibrationRecord(
            key: store.key(for: model, runtime: runtime),
            maximumSupportedContext: 262_144,
            probedTiers: [
                LlamaContextCalibrationProbe(context: 131_072, succeeded: true),
                LlamaContextCalibrationProbe(context: 262_144, succeeded: true)
            ]
        ))

        let balancedPlan = await LocalLLMEngine.loadPlan(
            from: model.id.uuidString,
            in: library,
            defaults: defaults,
            calibrationStore: store
        )
        XCTAssertEqual(try XCTUnwrap(balancedPlan).requestedContext, LlamaContextPolicy.defaultAutoCap)

        defaults.set(32_768, forKey: LlamaContextPreferenceKeys().autoContextLimit)
        let limitedPlan = await LocalLLMEngine.loadPlan(
            from: model.id.uuidString,
            in: library,
            defaults: defaults,
            refreshingLibrary: false,
            calibrationStore: store
        )
        XCTAssertEqual(try XCTUnwrap(limitedPlan).requestedContext, 32_768)
    }

    @MainActor
    func testLoadPlanHandlesSystemModelAvailability() async throws {
        let root = try makeTemporaryDirectory()
        let library = ModelLibrary(root: root, searchConfiguration: .managedOnly, contextLengthProbe: { _ in nil })
        let storageValue = LLMSystemModelID.appleIntelligence.rawValue

        guard let option = LocalLLMEngine.availableSystemModels().first(where: {
            $0.selection == .system(.appleIntelligence)
        }) else {
            let plan = await LocalLLMEngine.loadPlan(from: storageValue, in: library)
            XCTAssertNil(plan)
            return
        }

        let resolvedPlan = await LocalLLMEngine.loadPlan(from: storageValue, in: library)
        let plan = try XCTUnwrap(resolvedPlan)

        XCTAssertEqual(plan.selection, option.selection)
        XCTAssertEqual(plan.displayName, option.displayName)
        XCTAssertEqual(plan.requestedContext, plan.capabilities.contextSize)
        XCTAssertEqual(plan.capabilities.contextSize, option.contextLength)
        XCTAssertFalse(plan.capabilities.supportsGrammar)
        XCTAssertFalse(plan.capabilities.usesExactTokenCounts)
    }

    func testGenerateRequiresLoadedSelection() async {
        let engine = LocalLLMEngine()

        do {
            _ = try await engine.generate(
                system: "Return JSON.",
                prompt: #"Return {"ok": true, "message": "hello"}."#,
                options: GenerationOptions(maxOutputTokens: 16)
            ) { _ in }
            XCTFail("Expected generation to require a loaded selection.")
        } catch let error as LocalLLMEngineError {
            XCTAssertEqual(error.errorDescription, LocalLLMEngineError.noSelectionLoaded.errorDescription)
        } catch {
            XCTFail("Unexpected error: \(error)")
        }
    }

    func testPreflightRequiresLoadedSelection() async {
        let engine = LocalLLMEngine()

        do {
            _ = try await engine.preflight(
                system: "You are concise.",
                prompt: "Say hello.",
                options: GenerationOptions(maxOutputTokens: 16)
            )
            XCTFail("Expected preflight to require a loaded selection.")
        } catch let error as LocalLLMEngineError {
            XCTAssertEqual(error.errorDescription, LocalLLMEngineError.noSelectionLoaded.errorDescription)
        } catch {
            XCTFail("Unexpected error: \(error)")
        }
    }

    @MainActor
    func testLiveSystemModelPreflightUsesEstimatedTokenCountsWhenExplicitlyEnabled() async throws {
        try requireAppleIntelligenceLiveTests()

        guard let option = LocalLLMEngine.availableSystemModels().first(where: {
            $0.selection == .system(.appleIntelligence)
        }) else {
            throw XCTSkip("Apple Intelligence is not available through LocalLLMEngine.")
        }

        let root = try makeTemporaryDirectory()
        let library = ModelLibrary(root: root, searchConfiguration: .managedOnly, contextLengthProbe: { _ in nil })
        let engine = LocalLLMEngine()
        _ = try await engine.load(
            selection: option.selection,
            from: library,
            requestedContext: option.contextLength
        )

        let preflight = try await engine.preflight(
            system: "Return only JSON.",
            prompt: #"Return {"ok": true}."#,
            options: GenerationOptions(maxOutputTokens: 96, stopAtBalancedJSON: true)
        )

        XCTAssertEqual(preflight.loadedContextSize, option.contextLength)
        XCTAssertEqual(preflight.modelTrainingContextSize, option.contextLength)
        XCTAssertFalse(preflight.usesExactTokenCounts)
        XCTAssertEqual(preflight.requestedMaxOutputTokens, 96)
        XCTAssertEqual(preflight.templateMode, .unavailable)
        XCTAssertGreaterThan(preflight.promptTokens, 0)
        XCTAssertGreaterThanOrEqual(preflight.effectiveMaxOutputTokens, 0)
    }

    @MainActor
    func testLiveSystemModelGenerationWhenExplicitlyEnabled() async throws {
        try requireAppleIntelligenceLiveTests()

        guard let option = LocalLLMEngine.availableSystemModels().first(where: {
            $0.selection == .system(.appleIntelligence)
        }) else {
            throw XCTSkip("Apple Intelligence is not available through LocalLLMEngine.")
        }

        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("CarbocationLocalLLMRuntimeTests-\(UUID().uuidString)")
        let library = ModelLibrary(root: root, searchConfiguration: .managedOnly, contextLengthProbe: { _ in nil })
        let engine = LocalLLMEngine()
        let loaded = try await engine.load(
            selection: option.selection,
            from: library,
            requestedContext: option.contextLength
        )

        XCTAssertEqual(loaded.selection, .system(.appleIntelligence))
        XCTAssertFalse(loaded.supportsGrammar)

        let response = try await engine.generate(
            system: "Return only JSON matching the requested schema. Do not include prose.",
            prompt: #"Return {"ok": true, "message": "hello"}."#,
            options: GenerationOptions(maxOutputTokens: 96, stopAtBalancedJSON: true)
        ) { _ in }

        let payload = try JSONSalvage.decode(RuntimeLivePayload.self, from: response)
        XCTAssertNotNil(payload.ok)
        XCTAssertNotNil(payload.message)
    }
}

private func requireAppleIntelligenceLiveTests(
    environment: [String: String] = ProcessInfo.processInfo.environment
) throws {
    guard environment["CARBOCATION_RUN_LIVE_TESTS"] == "1",
          environment["CARBOCATION_RUN_APPLE_INTELLIGENCE_LIVE_TEST"] == "1" else {
        throw XCTSkip(
            "Apple Intelligence live tests are disabled. "
                + "Run Scripts/run-live-tests.sh apple-intelligence on an eligible system."
        )
    }
}

private struct RuntimeLivePayload: Decodable {
    var ok: Bool?
    var message: String?
}

private func makeTemporaryDirectory() throws -> URL {
    let url = FileManager.default.temporaryDirectory
        .appendingPathComponent("CarbocationLocalLLMRuntimeTests-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
}

private func installFixtureModel(
    id: UUID = UUID(),
    displayName: String,
    contextLength: Int,
    in root: URL
) throws -> InstalledModel {
    let filename = "Fixture-Q4_K_M.gguf"
    let payload = Data("fake gguf".utf8)
    let model = InstalledModel(
        id: id,
        displayName: displayName,
        filename: filename,
        sizeBytes: Int64(payload.count),
        contextLength: contextLength,
        quantization: "Q4_K_M",
        source: .imported
    )
    let directory = model.directory(in: root)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    try payload.write(to: model.weightsURL(in: root))
    try LocalLLMJSON.makePrettyEncoder().encode(model).write(to: model.metadataURL(in: root))
    return model
}
