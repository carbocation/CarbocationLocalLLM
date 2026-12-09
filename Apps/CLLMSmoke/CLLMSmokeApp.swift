import AVFoundation
import CarbocationLocalLLM
import CarbocationLocalLLMRuntime
import CarbocationLocalLLMRuntimeUI
import Foundation
import Observation
import SwiftUI
import UniformTypeIdentifiers

#if os(macOS)
import AppKit

@main
private enum CLLMSmokeApp {
    @MainActor private static var delegate: SmokeAppDelegate?

    @MainActor
    static func main() {
        let delegate = SmokeAppDelegate()
        Self.delegate = delegate
        let application = NSApplication.shared
        application.setActivationPolicy(.regular)
        application.delegate = delegate
        application.run()
    }
}

@MainActor
private final class SmokeAppDelegate: NSObject, NSApplicationDelegate {
    private var window: NSWindow?

    func applicationDidFinishLaunching(_ notification: Notification) {
        let hostingView = NSHostingView(rootView: SmokeRootView())

        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1_080, height: 680),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = CLLMSmokeMetadata.displayName
        window.contentView = hostingView
        window.center()
        window.makeKeyAndOrderFront(nil)
        self.window = window

        NSApplication.shared.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }
}
#else
@main
private struct CLLMSmokeApp: App {
    var body: some Scene {
        WindowGroup {
            SmokeRootView()
        }
    }
}
#endif

private enum CLLMSmokeMetadata {
#if os(macOS)
    static let displayName = "CLLMSmokeMac"
#else
    static let displayName = "CLLMSmokeIOS"
#endif
    static let appSupportFolderName = "CarbocationLocalLLM"
    static let selectedModelDefaultsKey = "CLLMSmoke.selectedModelID"
}

private enum CLLMSmokePane: String, CaseIterable, Identifiable {
    case smokeOutput = "Smoke Output"
    case liveAudio = "Live Audio"

    var id: String { rawValue }
}

@MainActor
private struct SmokeRootView: View {
    private let library: ModelLibrary
    @State private var selectedModelID: String
    @State private var selectedPane: CLLMSmokePane = .smokeOutput
    @State private var showImageImporter = false
    @State private var showAudioImporter = false
    @State private var smoke = SmokeState()
    @State private var audioStream = LiveAudioStreamState()

    init() {
        library = Self.makeLibrary()
        _selectedModelID = State(
            initialValue: UserDefaults.standard.string(forKey: CLLMSmokeMetadata.selectedModelDefaultsKey) ?? ""
        )
    }

    var body: some View {
        rootContent
            .onChange(of: selectedModelID) { _, newValue in
                UserDefaults.standard.set(newValue, forKey: CLLMSmokeMetadata.selectedModelDefaultsKey)
            }
            .fileImporter(
                isPresented: $showImageImporter,
                allowedContentTypes: [.png, .jpeg, .heic, .heif],
                allowsMultipleSelection: false
            ) { result in
                smoke.handleImageImport(result)
            }
            .fileImporter(
                isPresented: $showAudioImporter,
                allowedContentTypes: [.audio, .wav, .mp3, .mpeg4Audio, .aiff],
                allowsMultipleSelection: false
            ) { result in
                audioStream.handleAudioFileImport(
                    result,
                    selectedModelID: selectedModelID,
                    library: library
                )
            }
    }

    @ViewBuilder
    private var rootContent: some View {
#if os(macOS)
        HStack(spacing: 0) {
            modelPicker
                .frame(width: 620)
                .frame(minHeight: 680)

            Divider()

            VStack(alignment: .leading, spacing: 12) {
                Picker("Mode", selection: $selectedPane) {
                    ForEach(CLLMSmokePane.allCases) { pane in
                        Text(pane.rawValue).tag(pane)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()

                switch selectedPane {
                case .smokeOutput:
                    outputPane
                case .liveAudio:
                    liveAudioPane
                }
            }
            .padding(20)
            .frame(width: 480)
            .frame(minHeight: 680)
        }
        .frame(minWidth: 1_100, minHeight: 680)
#else
        TabView {
            NavigationStack {
                modelPicker
                    .navigationTitle("Models")
                    .navigationBarTitleDisplayMode(.inline)
            }
            .tabItem {
                Label("Models", systemImage: "cpu")
            }

            NavigationStack {
                ScrollView {
                    outputPane
                        .padding()
                }
                .navigationTitle("Smoke Output")
                .navigationBarTitleDisplayMode(.inline)
            }
            .tabItem {
                Label("Output", systemImage: "text.bubble")
            }

            NavigationStack {
                ScrollView {
                    liveAudioPane
                        .padding()
                }
                .navigationTitle("Live Audio")
                .navigationBarTitleDisplayMode(.inline)
            }
            .tabItem {
                Label("Audio", systemImage: "waveform")
            }
        }
#endif
    }

    private var modelPicker: some View {
        LocalLLMModelConfigurationView(
            library: library,
            selectedModelID: $selectedModelID,
            title: CLLMSmokeMetadata.displayName,
            confirmTitle: smoke.isRunning ? "Running" : "Run Smoke Test",
            confirmDisabled: smoke.isRunning || audioStream.isStreaming,
            onConfirmSelection: { selection in
                smoke.run(selection: selection, library: library)
            }
        )
    }

    private var liveAudioPane: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Realtime Audio Stream (mtmd_audio_stream)")
                    .font(.headline)
                Spacer()
                Button {
                    audioStream.clear()
                } label: {
                    Label("Clear", systemImage: "xmark.circle")
                }
                .disabled((audioStream.transcript.isEmpty && audioStream.eventLog.isEmpty) || audioStream.isStreaming)
            }

            Text("Streams live mic or file PCM through LocalLLMEngine.streamAudio (Voxtral Realtime, LFM3-Audio, Gemma 4 Audio, VibeVoice-ASR).")
                .font(.caption)
                .foregroundStyle(.secondary)

            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    Text("Step:")
                        .font(.caption.weight(.semibold))
                    Picker("Step ms", selection: $audioStream.stepMilliseconds) {
                        Text("160 ms").tag(160)
                        Text("320 ms").tag(320)
                        Text("640 ms").tag(640)
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .disabled(audioStream.isStreaming)
                }

                TextField(
                    "Optional opening prompt (e.g. LFM3-Audio ASR prompt)",
                    text: $audioStream.openingPrompt
                )
                .textFieldStyle(.roundedBorder)
                .font(.caption)
                .disabled(audioStream.isStreaming)

                HStack(spacing: 8) {
                    if audioStream.isStreaming {
                        Button {
                            audioStream.flushPause()
                        } label: {
                            Label("Flush Pause", systemImage: "pause.circle")
                        }
                        .disabled(!audioStream.isMicrophoneActive)

                        Button(role: .destructive) {
                            audioStream.stop()
                        } label: {
                            Label("Stop", systemImage: "stop.circle.fill")
                        }
                    } else {
                        Button {
                            audioStream.startMicrophoneStream(
                                selectedModelID: selectedModelID,
                                library: library
                            )
                        } label: {
                            Label("Start Mic", systemImage: "mic.fill")
                        }
                        .disabled(smoke.isRunning || selectedModelID.isEmpty)

                        Button {
                            showAudioImporter = true
                        } label: {
                            Label("Stream File", systemImage: "waveform.badge.plus")
                        }
                        .disabled(smoke.isRunning || selectedModelID.isEmpty)
                    }
                }

                if !audioStream.statusLine.isEmpty {
                    Text(audioStream.statusLine)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .padding(10)
            .background(.quaternary.opacity(0.25), in: .rect(cornerRadius: 6))

            VStack(alignment: .leading, spacing: 4) {
                Text("Live Transcript")
                    .font(.subheadline.weight(.semibold))
                ScrollView {
                    Text(audioStream.transcript.isEmpty ? "No transcript tokens received yet." : audioStream.transcript)
                        .font(.body)
                        .frame(maxWidth: .infinity, minHeight: 120, alignment: .topLeading)
                        .padding(8)
                        .textSelection(.enabled)
                }
                .background(.quaternary.opacity(0.35), in: .rect(cornerRadius: 6))
            }

            VStack(alignment: .leading, spacing: 4) {
                Text("Stream Events")
                    .font(.subheadline.weight(.semibold))
                ScrollView {
                    Text(audioStream.eventLog.isEmpty ? "Select a streaming-audio GGUF model with its mmproj and press Start Mic or Stream File." : audioStream.eventLog)
                        .font(.system(.caption, design: .monospaced))
                        .frame(maxWidth: .infinity, minHeight: 140, alignment: .topLeading)
                        .padding(8)
                        .textSelection(.enabled)
                }
                .background(.quaternary.opacity(0.35), in: .rect(cornerRadius: 6))
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }

    private var outputPane: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Smoke Output")
                    .font(.headline)
                Spacer()
                Button {
                    smoke.clear()
                } label: {
                    Label("Clear", systemImage: "xmark.circle")
                }
                .disabled(smoke.output.isEmpty || smoke.isRunning)
            }

            imageControls

            ScrollView {
                Text(smoke.output.isEmpty ? "Select a model and run the smoke test." : smoke.output)
                    .font(.system(.caption, design: .monospaced))
                    .frame(maxWidth: .infinity, minHeight: 240, alignment: .topLeading)
                    .textSelection(.enabled)
            }
            .background(.quaternary.opacity(0.35), in: .rect(cornerRadius: 6))
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }

    private var imageControls: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Vision Input")
                    .font(.subheadline.weight(.semibold))
                Spacer()
                Button {
                    showImageImporter = true
                } label: {
                    Label(smoke.selectedImage == nil ? "Attach Image" : "Replace Image", systemImage: "photo.badge.plus")
                }
                .disabled(smoke.isRunning)

                Button {
                    smoke.clearImage()
                } label: {
                    Label("Remove", systemImage: "xmark.circle")
                }
                .disabled(smoke.selectedImage == nil || smoke.isRunning)
            }

            if let selectedImage = smoke.selectedImage {
                HStack(spacing: 10) {
#if os(macOS)
                    if let image = NSImage(data: selectedImage.data) {
                        Image(nsImage: image)
                            .resizable()
                            .aspectRatio(contentMode: .fit)
                            .frame(width: 64, height: 64)
                            .background(.quaternary.opacity(0.35), in: .rect(cornerRadius: 4))
                    }
#endif
                    VStack(alignment: .leading, spacing: 2) {
                        Text(selectedImage.filename)
                            .lineLimit(1)
                            .truncationMode(.middle)
                        Text(selectedImage.detailText)
                            .foregroundStyle(.secondary)
                    }
                    .font(.caption)
                }
            } else {
                Text("No image attached")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(10)
        .background(.quaternary.opacity(0.25), in: .rect(cornerRadius: 6))
    }

    private static func makeLibrary() -> ModelLibrary {
        ModelLibrary(
            root: ModelStorage.modelsDirectory(appSupportFolderName: CLLMSmokeMetadata.appSupportFolderName),
            contextLengthProbe: { url in
                LocalLLMEngine.probeTrainingContext(at: url)
            }
        )
    }
}

@MainActor
@Observable
private final class SmokeState {
    private static let jsonObjectGrammar = #"""
    root ::= object
    object ::= "{" ws "\"ok\"" ws ":" ws boolean ws "," ws "\"message\"" ws ":" ws string ws "}" ws
    boolean ::= "true" | "false"
    string ::= "\"" chars "\""
    chars ::= ([^"\\] | "\\" (["\\/bfnrt] | "u" hex hex hex hex))*
    hex ::= [0-9a-fA-F]
    ws ::= [ \t\n\r]*
    """#

    var output = ""
    var isRunning = false
    var selectedImage: SmokeImageSelection?

    func clear() {
        output = ""
    }

    func clearImage() {
        selectedImage = nil
    }

    func handleImageImport(_ result: Result<[URL], Error>) {
        do {
            guard let url = try result.get().first else { return }
            selectedImage = try SmokeImageSelection(url: url)
            append("image: selected \(selectedImage?.filename ?? url.lastPathComponent)")
        } catch {
            append("image: failed: \(error.localizedDescription)")
        }
    }

    func run(selection: LLMModelSelection, library: ModelLibrary) {
        guard !isRunning else { return }
        isRunning = true
        output = ""
        let image = selectedImage

        Task { @MainActor in
            await runSmoke(selection: selection, library: library, image: image)
            isRunning = false
        }
    }

    private func runSmoke(
        selection: LLMModelSelection,
        library: ModelLibrary,
        image: SmokeImageSelection?
    ) async {
        do {
            let engine = LocalLLMEngine(configuration: LocalLLMEngineConfiguration(
                heartbeatInterval: 0.5
            ))
            let plan = await LocalLLMEngine.loadPlan(
                from: selection.storageValue,
                in: library,
                refreshingLibrary: false
            )
            let requestedContext = plan?.requestedContext ?? 4_096
            let loaded = try await engine.load(
                selection: selection,
                from: library,
                requestedContext: requestedContext
            )

            append("model: \(loaded.displayName)")
            append("provider: \(providerLabel(for: selection))")
            if case .installed(let id) = selection,
               let model = library.model(id: id) {
                append("path: \(model.weightsURL(in: library.root).path)")
            }
            append("requestedContext: \(requestedContext)")
            append("loadedContext: \(loaded.contextSize)")
            append("trainingContext: \(loaded.trainingContextSize)")
            append("supportsGrammar: \(loaded.supportsGrammar)")
            append("supportsMTPAcceleration: \(loaded.supportsMTPAcceleration)")
            append("supportsVision: \(loaded.supportsVision)")
            if let image {
                append("image: \(image.filename) \(image.detailText)")
            }

            let options = generationOptions(for: loaded)

            let response: String
            if let image {
                response = try await engine.generate(
                    messages: messages(for: loaded, image: image),
                    options: options,
                    onPhaseAwareEvent: { [weak self] event in
                        Task { @MainActor [weak self] in
                            self?.append(Self.format(event: event))
                        }
                    }
                )
            } else {
                response = try await engine.generate(
                    system: systemPrompt(for: loaded),
                    prompt: #"Return {"ok": true, "message": "hello"}."#,
                    options: options,
                    onPhaseAwareEvent: { [weak self] event in
                        Task { @MainActor [weak self] in
                            self?.append(Self.format(event: event))
                        }
                    },
                    ()
                )
            }

            let normalized = try Self.validatedNormalizedJSON(from: response)
            append("rawResponse:")
            append(response)
            append("normalizedResponse:")
            append(normalized)

            await engine.unload()
            append("smoke: ok")
        } catch {
            append("smoke: failed: \(error.localizedDescription)")
        }
    }

    private func append(_ line: String) {
        if output.isEmpty {
            output = line
        } else {
            output += "\n\(line)"
        }
    }

    private static func format(event: LLMPhaseAwareStreamEvent) -> String {
        switch event {
        case .requestSent(let phase):
            return "event: request-sent phase=\(phase.rawValue)"
        case .firstByteReceived(let seconds, let phase):
            return String(format: "event: first-byte phase=%@ %.3fs", phase.rawValue, seconds)
        case .phaseChanged(let from, let to):
            return "event: phase-changed from=\(from.rawValue) to=\(to.rawValue)"
        case .tokenChunk(let preview, let bytesSoFar, let phase):
            return "event: token-chunk phase=\(phase.rawValue) bytes=\(bytesSoFar) preview=\(preview)"
        case .finalAnswerDelta(let text, let bytesSoFar):
            return "event: final-answer-delta bytes=\(bytesSoFar) text=\(text)"
        case .finalAnswerSnapshot(let text, let bytesSoFar, let reason):
            return "event: final-answer-snapshot reason=\(reason.rawValue) bytes=\(bytesSoFar) text=\(text)"
        case .generationStats(let promptTokens, let generatedTokens, let stopReason, let templateMode, let phase):
            return "event: stats phase=\(phase.rawValue) promptTokens=\(promptTokens) generatedTokens=\(generatedTokens) stopReason=\(stopReason) templateMode=\(templateMode.rawValue)"
        case .accelerationStats(let stats):
            let rate = stats.acceptanceRate
                .map { String(format: "%.1f%%", $0 * 100) }
                ?? "n/a"
            return "event: acceleration accelerator=\(stats.accelerator) status=\(stats.status.rawValue) maxDraftTokens=\(stats.maxDraftTokens) draftCalls=\(stats.draftCalls) draftGenerated=\(stats.draftTokensGenerated) draftAccepted=\(stats.draftTokensAccepted) acceptance=\(rate)"
        case .diagnostic(let message):
            return "event: \(message)"
        case .done(let totalBytes, let duration, let phase):
            return String(format: "event: done phase=%@ bytes=%d duration=%.3fs", phase.rawValue, totalBytes, duration)
        }
    }

    private static func format(event: LLMStreamEvent) -> String {
        switch event {
        case .requestSent:
            return "event: request-sent"
        case .firstByteReceived(let seconds):
            return String(format: "event: first-byte %.3fs", seconds)
        case .tokenChunk(let preview, let bytesSoFar):
            return "event: token-chunk bytes=\(bytesSoFar) preview=\(preview)"
        case .generationStats(let promptTokens, let generatedTokens, let stopReason, let templateMode):
            return "event: stats promptTokens=\(promptTokens) generatedTokens=\(generatedTokens) stopReason=\(stopReason) templateMode=\(templateMode.rawValue)"
        case .done(let totalBytes, let duration):
            return String(format: "event: done bytes=%d duration=%.3fs", totalBytes, duration)
        }
    }

    private static func validatedNormalizedJSON(from response: String) throws -> String {
        let normalized = JSONSalvage.unwrapResponse(response)
        if isValidSmokePayload(normalized) {
            return normalized
        }

        let payload = try JSONSalvage.decode(SmokeJSONPayload.self, from: response)
        guard payload.ok != nil, payload.message != nil else {
            throw SmokeError.invalidJSON(normalized)
        }
        return try LocalLLMJSON.prettyPrintedString(from: payload)
    }

    private static func isValidSmokePayload(_ text: String) -> Bool {
        guard let data = text.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return false }
        return object["ok"] != nil && object["message"] != nil
    }

    private func generationOptions(for loaded: LocalLLMLoadedModelInfo) -> GenerationOptions {
        let requestOptions = GenerationOptions(
            maxOutputTokens: 96,
            stopAtBalancedJSON: true,
            grammar: loaded.supportsGrammar ? Self.jsonObjectGrammar : nil
        )
        return (loaded.supportsGrammar ? LLMSamplingDefaults.extractionSafe : .providerDefault)
            .applying(to: requestOptions)
    }

    private func systemPrompt(for loaded: LocalLLMLoadedModelInfo) -> String {
        if loaded.supportsGrammar {
            return "Return only JSON matching the requested schema."
        }
        return "Return only JSON matching the requested schema. Do not include prose."
    }

    private func messages(
        for loaded: LocalLLMLoadedModelInfo,
        image: SmokeImageSelection
    ) -> [LLMChatMessage] {
        [
            LLMChatMessage(role: .system, text: systemPrompt(for: loaded)),
            LLMChatMessage(role: .user, content: [
                .text(#"Inspect the attached image. Return {"ok": true, "message": "<short image description>"}."#),
                .image(image.input)
            ])
        ]
    }

    private func providerLabel(for selection: LLMModelSelection) -> String {
        switch selection {
        case .installed:
            return "GGUF"
        case .system(.appleIntelligence):
            return "Apple Intelligence"
        }
    }
}

private struct SmokeImageSelection: Hashable, Sendable {
    var filename: String
    var data: Data
    var mimeType: String?

    init(url: URL) throws {
        let didAccess = url.startAccessingSecurityScopedResource()
        defer {
            if didAccess {
                url.stopAccessingSecurityScopedResource()
            }
        }

        let data = try Data(contentsOf: url)
        self.filename = url.lastPathComponent
        self.data = data
        self.mimeType = Self.mimeType(for: url, data: data)
    }

    var input: LLMImageInput {
        .encoded(data: data, mimeType: mimeType)
    }

    var detailText: String {
        let byteCount = ByteCountFormatter.string(fromByteCount: Int64(data.count), countStyle: .file)
        if let mimeType {
            return "\(byteCount), \(mimeType)"
        }
        return byteCount
    }

    private static func mimeType(for url: URL, data: Data) -> String? {
        if let format = LLMImageInput.sniffEncodedFormat(data) {
            return format.mimeType
        }
        return UTType(filenameExtension: url.pathExtension)?.preferredMIMEType
    }
}

private struct SmokeJSONPayload: Codable {
    var ok: Bool?
    var message: String?
}

private enum SmokeError: LocalizedError {
    case invalidJSON(String)
    case noModelSelected
    case microphonePermissionDenied
    case audioInputUnavailable(String)

    var errorDescription: String? {
        switch self {
        case .invalidJSON(let response):
            return "Response was not valid JSON for the smoke schema: \(response)"
        case .noModelSelected:
            return "Select a GGUF model with a streaming-audio mmproj first."
        case .microphonePermissionDenied:
            return "Microphone permission was denied."
        case .audioInputUnavailable(let detail):
            return "Audio input unavailable: \(detail)"
        }
    }
}

@MainActor
@Observable
private final class LiveAudioStreamState {
    var transcript = ""
    var eventLog = ""
    var statusLine = ""
    var stepMilliseconds = 320
    var openingPrompt = ""
    var isStreaming = false
    var isMicrophoneActive = false

    private var streamTask: Task<Void, Never>?
    private var captureController: LiveMicrophoneCaptureController?

    func clear() {
        transcript = ""
        eventLog = ""
        statusLine = ""
    }

    func flushPause() {
        captureController?.requestPauseFlush()
        appendLog("action: requested non-final flush (pause)")
    }

    func stop() {
        if let captureController {
            statusLine = "Draining final audio…"
            captureController.stop()
            self.captureController = nil
            isMicrophoneActive = false
            appendLog("action: stopped microphone capture; draining final stream")
        } else {
            streamTask?.cancel()
            statusLine = "Cancelling stream…"
        }
    }

    func startMicrophoneStream(selectedModelID: String, library: ModelLibrary) {
        guard !isStreaming else { return }
        isStreaming = true
        transcript = ""
        eventLog = ""
        statusLine = "Checking microphone permission…"

        let prompt = openingPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let stepMs = stepMilliseconds
        streamTask = Task { @MainActor [weak self] in
            guard let self else { return }
            await self.runMicrophoneStream(
                selectedModelID: selectedModelID,
                library: library,
                prompt: prompt.isEmpty ? nil : prompt,
                stepMilliseconds: stepMs
            )
            self.isMicrophoneActive = false
            self.captureController = nil
            self.isStreaming = false
            self.streamTask = nil
        }
    }

    func handleAudioFileImport(
        _ result: Result<[URL], Error>,
        selectedModelID: String,
        library: ModelLibrary
    ) {
        guard !isStreaming else { return }
        do {
            guard let url = try result.get().first else { return }
            isStreaming = true
            transcript = ""
            eventLog = ""
            statusLine = "Loading \(url.lastPathComponent)…"

            let prompt = openingPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
            let stepMs = stepMilliseconds
            streamTask = Task { @MainActor [weak self] in
                guard let self else { return }
                await self.runFileStream(
                    url: url,
                    selectedModelID: selectedModelID,
                    library: library,
                    prompt: prompt.isEmpty ? nil : prompt,
                    stepMilliseconds: stepMs
                )
                self.isStreaming = false
                self.streamTask = nil
            }
        } catch {
            appendLog("file: failed: \(error.localizedDescription)")
        }
    }

    private func runMicrophoneStream(
        selectedModelID: String,
        library: ModelLibrary,
        prompt: String?,
        stepMilliseconds: Int
    ) async {
        do {
            let granted = await Self.requestMicrophonePermission()
            guard granted else {
                throw SmokeError.microphonePermissionDenied
            }

            let (engine, loaded, targetRate) = try await loadStreamingEngine(
                selectedModelID: selectedModelID,
                library: library
            )
            defer {
                Task { await engine.unload() }
            }

            let controller = LiveMicrophoneCaptureController()
            let chunks = try controller.start()
            self.captureController = controller
            self.isMicrophoneActive = true
            self.statusLine = "Live mic -> \(loaded.displayName) (\(targetRate) Hz)"
            appendLog("mic: started capture at \(controller.inputSampleRate) Hz -> target \(targetRate) Hz")

            let startedAt = Date()
            let result = try await engine.streamAudio(
                chunks: chunks,
                options: LocalLLMAudioStreamOptions(
                    stepMilliseconds: stepMilliseconds,
                    prompt: prompt,
                    generationOptions: GenerationOptions(temperature: 0)
                ),
                onEvent: { [weak self] event in
                    Task { @MainActor [weak self] in
                        self?.handle(event: event)
                    }
                }
            )

            let elapsed = Date().timeIntervalSince(startedAt)
            statusLine = String(
                format: "Done: %d tokens in %.2fs (%@)",
                result.generatedTokens,
                elapsed,
                result.stopReason
            )
        } catch is CancellationError {
            statusLine = "Cancelled"
            appendLog("stream: cancelled")
        } catch {
            captureController?.stop()
            captureController = nil
            isMicrophoneActive = false
            statusLine = "Failed"
            appendLog("stream: failed: \(error.localizedDescription)")
        }
    }

    private func runFileStream(
        url: URL,
        selectedModelID: String,
        library: ModelLibrary,
        prompt: String?,
        stepMilliseconds: Int
    ) async {
        let didAccess = url.startAccessingSecurityScopedResource()
        defer {
            if didAccess {
                url.stopAccessingSecurityScopedResource()
            }
        }

        do {
            let decoded = try Self.readMonoPCMFloat32(from: url)
            appendLog(String(
                format: "file: %@ (%d samples @ %d Hz, %.2fs)",
                url.lastPathComponent,
                decoded.samples.count,
                decoded.sampleRate,
                Double(decoded.samples.count) / Double(max(1, decoded.sampleRate))
            ))

            let (engine, loaded, targetRate) = try await loadStreamingEngine(
                selectedModelID: selectedModelID,
                library: library
            )
            defer {
                Task { await engine.unload() }
            }

            statusLine = "Streaming \(url.lastPathComponent) -> \(loaded.displayName) (\(targetRate) Hz)…"
            let startedAt = Date()
            let chunkFrames = max(1_600, (decoded.sampleRate * stepMilliseconds) / 1_000)
            let result = try await engine.streamAudio(
                samples: decoded.samples,
                sampleRate: decoded.sampleRate,
                chunkFrameCount: chunkFrames,
                options: LocalLLMAudioStreamOptions(
                    stepMilliseconds: stepMilliseconds,
                    prompt: prompt,
                    generationOptions: GenerationOptions(temperature: 0)
                ),
                onEvent: { [weak self] event in
                    Task { @MainActor [weak self] in
                        self?.handle(event: event)
                    }
                }
            )

            let elapsed = Date().timeIntervalSince(startedAt)
            statusLine = String(
                format: "Done: %d tokens in %.2fs (%@)",
                result.generatedTokens,
                elapsed,
                result.stopReason
            )
        } catch is CancellationError {
            statusLine = "Cancelled"
            appendLog("stream: cancelled")
        } catch {
            statusLine = "Failed"
            appendLog("stream: failed: \(error.localizedDescription)")
        }
    }

    private func loadStreamingEngine(
        selectedModelID: String,
        library: ModelLibrary
    ) async throws -> (LocalLLMEngine, LocalLLMLoadedModelInfo, Int) {
        guard let selection = LLMModelSelection(storageValue: selectedModelID) else {
            throw SmokeError.noModelSelected
        }
        statusLine = "Loading model…"
        let engine = LocalLLMEngine(configuration: LocalLLMEngineConfiguration(
            heartbeatInterval: 0.5
        ))
        let plan = await LocalLLMEngine.loadPlan(
            from: selection.storageValue,
            in: library,
            refreshingLibrary: false
        )
        let requestedContext = plan?.requestedContext ?? 4_096
        let loaded = try await engine.load(
            selection: selection,
            from: library,
            requestedContext: requestedContext
        )

        appendLog("model: \(loaded.displayName) (context=\(loaded.contextSize), supportsAudio=\(loaded.supportsAudio))")
        let supportsStreaming = try await engine.currentModelSupportsAudioStreaming()
        let sampleRate = try await engine.currentAudioSampleRate()
        appendLog("audioStream: supported=\(supportsStreaming) sampleRate=\(sampleRate.map(String.init) ?? "none")")
        guard supportsStreaming, let sampleRate else {
            await engine.unload()
            throw LLMEngineError.multimodalProjectorUnsupported(
                "Loaded model '\(loaded.displayName)' does not support mtmd_audio_stream. Attach a streaming-audio mmproj (e.g. Voxtral Realtime, LFM3-Audio, Gemma 4 Audio, VibeVoice-ASR)."
            )
        }
        return (engine, loaded, sampleRate)
    }

    private func handle(event: LocalLLMAudioStreamEvent) {
        switch event {
        case .started(let sampleRate):
            appendLog("event: started sampleRate=\(sampleRate) Hz")
        case .textDelta(let delta):
            transcript.append(delta)
        case .sequenceReset:
            appendLog("event: sequence-reset")
        case .flushCompleted(let rows):
            appendLog("event: flush-completed processedRows=\(rows)")
        case .completed(let text, let generatedTokens, let stopReason):
            if transcript.isEmpty && !text.isEmpty {
                transcript = text
            }
            appendLog("event: completed tokens=\(generatedTokens) stopReason=\(stopReason)")
        }
    }

    private func appendLog(_ line: String) {
        if eventLog.isEmpty {
            eventLog = line
        } else {
            eventLog += "\n\(line)"
        }
    }

    private static func requestMicrophonePermission() async -> Bool {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized:
            return true
        case .notDetermined:
            return await withCheckedContinuation { continuation in
                AVCaptureDevice.requestAccess(for: .audio) { granted in
                    continuation.resume(returning: granted)
                }
            }
        case .denied, .restricted:
            return false
        @unknown default:
            return false
        }
    }

    private static func readMonoPCMFloat32(from url: URL) throws -> (samples: [Float], sampleRate: Int) {
        let file = try AVAudioFile(forReading: url)
        let format = file.processingFormat
        let sampleRate = Int(format.sampleRate.rounded())
        guard sampleRate > 0 else {
            throw SmokeError.audioInputUnavailable("Invalid audio file sample rate.")
        }

        var mono: [Float] = []
        let chunkCapacity: AVAudioFrameCount = 16_384
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: chunkCapacity) else {
            throw SmokeError.audioInputUnavailable("Could not allocate AVAudioPCMBuffer.")
        }

        while true {
            buffer.frameLength = 0
            try file.read(into: buffer)
            let frames = Int(buffer.frameLength)
            if frames == 0 {
                break
            }
            mono.append(contentsOf: LiveMicrophoneCaptureController.extractMonoSamples(from: buffer))
        }
        return (mono, sampleRate)
    }
}

private final class LiveMicrophoneCaptureController: @unchecked Sendable {
    private let lock = NSLock()
    private let engine = AVAudioEngine()
    private var continuation: AsyncThrowingStream<LocalLLMAudioStreamChunk, Error>.Continuation?
    private(set) var inputSampleRate: Int = 48_000
    private var isStopped = false

    func start() throws -> AsyncThrowingStream<LocalLLMAudioStreamChunk, Error> {
#if os(iOS)
        let session = AVAudioSession.sharedInstance()
        // Bit 0x4 maps to allowBluetooth (iOS < 26) and allowBluetoothHFP (iOS 26+).
        let categoryOptions: AVAudioSession.CategoryOptions = [
            .defaultToSpeaker,
            AVAudioSession.CategoryOptions(rawValue: 0x4)
        ]
        try session.setCategory(.playAndRecord, mode: .measurement, options: categoryOptions)
        try session.setActive(true)
#endif
        let inputNode = engine.inputNode
        let format = inputNode.outputFormat(forBus: 0)
        let rate = Int(format.sampleRate.rounded())
        guard rate > 0, format.channelCount > 0 else {
            throw SmokeError.audioInputUnavailable("Microphone input reported \(rate) Hz / \(format.channelCount) channels.")
        }
        inputSampleRate = rate

        var capturedContinuation: AsyncThrowingStream<LocalLLMAudioStreamChunk, Error>.Continuation?
        let stream = AsyncThrowingStream<LocalLLMAudioStreamChunk, Error> { continuation in
            capturedContinuation = continuation
            continuation.onTermination = { [weak self] _ in
                self?.stop()
            }
        }
        guard let continuation = capturedContinuation else {
            throw SmokeError.audioInputUnavailable("Could not initialize audio chunk stream.")
        }
        lock.lock()
        self.continuation = continuation
        self.isStopped = false
        lock.unlock()

        inputNode.installTap(onBus: 0, bufferSize: 4_096, format: format) { [weak self] buffer, _ in
            guard let self else { return }
            let mono = Self.extractMonoSamples(from: buffer)
            guard !mono.isEmpty else { return }
            self.lock.lock()
            let activeContinuation = self.isStopped ? nil : self.continuation
            self.lock.unlock()
            activeContinuation?.yield(LocalLLMAudioStreamChunk(
                samples: mono,
                sampleRate: rate,
                flushAfterPush: false
            ))
        }

        engine.prepare()
        try engine.start()
        return stream
    }

    func requestPauseFlush() {
        lock.lock()
        let activeContinuation = isStopped ? nil : continuation
        let rate = inputSampleRate
        lock.unlock()
        activeContinuation?.yield(LocalLLMAudioStreamChunk(
            samples: [],
            sampleRate: rate,
            flushAfterPush: true
        ))
    }

    func stop() {
        lock.lock()
        if isStopped {
            lock.unlock()
            return
        }
        isStopped = true
        let activeContinuation = continuation
        continuation = nil
        lock.unlock()

        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
#if os(iOS)
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
#endif
        activeContinuation?.finish()
    }

    static func extractMonoSamples(from buffer: AVAudioPCMBuffer) -> [Float] {
        let frames = Int(buffer.frameLength)
        guard frames > 0 else { return [] }
        let channels = Int(buffer.format.channelCount)
        guard channels > 0 else { return [] }

        if let floatChannels = buffer.floatChannelData {
            if buffer.format.isInterleaved {
                let ptr = floatChannels[0]
                if channels == 1 {
                    return (0..<frames).map { index in
                        let v = ptr[index]
                        return v.isFinite ? v : 0
                    }
                }
                let scale = 1.0 / Float(channels)
                var mono = [Float](repeating: 0, count: frames)
                for frame in 0..<frames {
                    var sum: Float = 0
                    let base = frame * channels
                    for ch in 0..<channels {
                        let v = ptr[base + ch]
                        if v.isFinite { sum += v }
                    }
                    mono[frame] = sum * scale
                }
                return mono
            } else {
                if channels == 1 {
                    let ptr = floatChannels[0]
                    return (0..<frames).map { index in
                        let v = ptr[index]
                        return v.isFinite ? v : 0
                    }
                }
                let scale = 1.0 / Float(channels)
                var mono = [Float](repeating: 0, count: frames)
                for frame in 0..<frames {
                    var sum: Float = 0
                    for ch in 0..<channels {
                        let v = floatChannels[ch][frame]
                        if v.isFinite { sum += v }
                    }
                    mono[frame] = sum * scale
                }
                return mono
            }
        }
        return []
    }
}
