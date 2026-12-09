import CarbocationLocalLLM
import CarbocationLlamaMTMDBridge
import Foundation
import llama

/// Stateful streaming mono Float32 PCM resampler backed by llama.cpp's `mtmd_helper_resampler`.
///
/// Use one instance per audio stream to preserve anti-aliasing filter state across chunk
/// boundaries when converting microphone or capture audio (for example 48 kHz) to a
/// multimodal projector's required sample rate (typically 16 kHz or 24 kHz).
public final class LlamaAudioResampler: @unchecked Sendable {
    public let inputSampleRate: Int
    public let outputSampleRate: Int

    private let lock = NSLock()
    private let handle: UnsafeMutableRawPointer?

    public init(inputSampleRate: Int, outputSampleRate: Int) throws {
        guard inputSampleRate > 0, inputSampleRate <= Int(Int32.max) else {
            throw LLMEngineError.invalidAudioData(
                "Audio resampler input sample rate must be positive and fit in Int32 (got \(inputSampleRate))."
            )
        }
        guard outputSampleRate > 0, outputSampleRate <= Int(Int32.max) else {
            throw LLMEngineError.invalidAudioData(
                "Audio resampler output sample rate must be positive and fit in Int32 (got \(outputSampleRate))."
            )
        }

        self.inputSampleRate = inputSampleRate
        self.outputSampleRate = outputSampleRate

        if inputSampleRate == outputSampleRate {
            self.handle = nil
        } else {
            guard let initialized = carbocation_mtmd_helper_resampler_init_bridge(
                Int32(inputSampleRate),
                Int32(outputSampleRate)
            ) else {
                throw LLMEngineError.audioTokenizationFailed(
                    "mtmd_helper_resampler_init failed for \(inputSampleRate) Hz -> \(outputSampleRate) Hz."
                )
            }
            self.handle = initialized
        }
    }

    deinit {
        if let handle {
            carbocation_mtmd_helper_resampler_free_bridge(handle)
        }
    }

    /// Resamples a mono Float32 PCM chunk, preserving filter state across calls.
    public func process(_ samples: [Float]) throws -> [Float] {
        guard !samples.isEmpty else { return [] }
        for sample in samples where !sample.isFinite {
            throw LLMEngineError.invalidAudioData(
                "Audio resampler received a non-finite PCM sample."
            )
        }
        guard let handle else {
            return samples
        }

        lock.lock()
        defer { lock.unlock() }

        var outputPointer: UnsafePointer<Float>?
        let outputCount = samples.withUnsafeBufferPointer { buffer -> Int64 in
            guard let baseAddress = buffer.baseAddress else { return 0 }
            return carbocation_mtmd_helper_resampler_process_bridge(
                handle,
                baseAddress,
                buffer.count,
                &outputPointer
            )
        }

        guard outputCount >= 0 else {
            throw LLMEngineError.audioTokenizationFailed(
                "mtmd_helper_resampler_process failed with status \(outputCount)."
            )
        }
        guard outputCount > 0, let outputPointer else {
            return []
        }

        let buffer = UnsafeBufferPointer(start: outputPointer, count: Int(outputCount))
        return Array(buffer)
    }
}

/// A chunk of mono Float32 PCM audio fed to `LlamaEngine.streamAudio`.
public struct LlamaAudioStreamChunk: Hashable, Sendable {
    public var samples: [Float]
    public var sampleRate: Int
    /// When `true`, requests a non-final flush (`mtmd_audio_stream_flush(..., end: false)`)
    /// after pushing this chunk so pending speech up to a pause is decoded immediately.
    public var flushAfterPush: Bool

    public init(
        samples: [Float],
        sampleRate: Int = 16_000,
        flushAfterPush: Bool = false
    ) {
        self.samples = samples
        self.sampleRate = sampleRate
        self.flushAfterPush = flushAfterPush
    }
}

/// Configuration for realtime streaming audio inference via llama.cpp's `mtmd_audio_stream`.
public struct LlamaAudioStreamOptions: Hashable, Sendable {
    /// Target audio step duration in milliseconds passed to `mtmd_audio_stream_init`
    /// (default `320`, matching llama.cpp's `mtmd_audio_stream_params_default()`).
    public var stepMilliseconds: Int
    /// Optional opening prompt text tokenized and provided to `mtmd_audio_stream_init`
    /// (for example, an ASR chat-template prompt for models such as LFM3-Audio).
    public var prompt: String?
    /// Sampling and output-limit options for text token decoding during streaming.
    public var generationOptions: GenerationOptions

    public init(
        stepMilliseconds: Int = 320,
        prompt: String? = nil,
        generationOptions: GenerationOptions = GenerationOptions(temperature: 0)
    ) {
        self.stepMilliseconds = stepMilliseconds
        self.prompt = prompt
        self.generationOptions = generationOptions
    }
}

/// Events emitted during `LlamaEngine.streamAudio`.
public enum LlamaAudioStreamEvent: Hashable, Sendable {
    case started(sampleRate: Int)
    case textDelta(String)
    case sequenceReset
    case flushCompleted(processedRows: Int64)
    case completed(text: String, generatedTokens: Int, stopReason: String)
}

/// Final summary returned when `LlamaEngine.streamAudio` completes.
public struct LlamaAudioStreamResult: Hashable, Sendable {
    public var text: String
    public var sampleRate: Int
    public var generatedTokens: Int
    public var stopReason: String
    public var processedRows: Int64

    public init(
        text: String,
        sampleRate: Int,
        generatedTokens: Int,
        stopReason: String,
        processedRows: Int64
    ) {
        self.text = text
        self.sampleRate = sampleRate
        self.generatedTokens = generatedTokens
        self.stopReason = stopReason
        self.processedRows = processedRows
    }
}

extension LlamaEngine {
    /// Reports whether the currently loaded model and multimodal projector support
    /// realtime streaming audio input (`mtmd_audio_stream`).
    public func currentModelSupportsAudioStreaming() throws -> Bool {
        try requireReadyRuntime()
        guard context != nil, model != nil, loadedInfo != nil else {
            throw LLMEngineError.noModelLoaded
        }

        switch multimodalProjectorState {
        case .missing, .failed:
            return false
        case .deferred(_, let declaredModalities):
            guard declaredModalities.contains(.audio) else {
                return false
            }
            let mtmdContext = try requireMultimodalProjector()
            return carbocation_mtmd_support_audio_stream_bridge(mtmdContext)
        case .ready(let mtmdContext, let supportedModalities):
            guard supportedModalities.contains(.audio) else {
                return false
            }
            return carbocation_mtmd_support_audio_stream_bridge(mtmdContext)
        }
    }

    /// Returns the expected input PCM sample rate (in Hz) of the loaded audio projector,
    /// or `nil` when the loaded model does not support audio input.
    public func currentAudioSampleRate() throws -> Int? {
        try requireReadyRuntime()
        guard context != nil, model != nil, loadedInfo != nil else {
            throw LLMEngineError.noModelLoaded
        }

        switch multimodalProjectorState {
        case .missing, .failed:
            return nil
        case .deferred(_, let declaredModalities):
            guard declaredModalities.contains(.audio) else {
                return nil
            }
            let mtmdContext = try requireMultimodalProjector()
            let rate = Int(carbocation_mtmd_get_audio_sample_rate_bridge(mtmdContext))
            return rate > 0 ? rate : nil
        case .ready(let mtmdContext, let supportedModalities):
            guard supportedModalities.contains(.audio) else {
                return nil
            }
            let rate = Int(carbocation_mtmd_get_audio_sample_rate_bridge(mtmdContext))
            return rate > 0 ? rate : nil
        }
    }

    /// Streams mono Float32 PCM audio chunks through llama.cpp's `mtmd_audio_stream`
    /// pipeline, automatically resampling incoming chunks to the projector's target rate.
    public func streamAudio(
        chunks: AsyncThrowingStream<LlamaAudioStreamChunk, Error>,
        options: LlamaAudioStreamOptions = LlamaAudioStreamOptions(),
        onEvent: @escaping @Sendable (LlamaAudioStreamEvent) -> Void = { _ in }
    ) async throws -> LlamaAudioStreamResult {
        try requireReadyRuntime()
        guard let model,
              let context,
              let vocabulary,
              let loadedInfo else {
            throw LLMEngineError.noModelLoaded
        }

        guard options.stepMilliseconds > 0, options.stepMilliseconds <= Int(Int32.max) else {
            throw LLMEngineError.invalidAudioData(
                "Audio stream stepMilliseconds must be positive and fit in Int32 (got \(options.stepMilliseconds))."
            )
        }
        try options.generationOptions.validateForLlamaBackend()

        try acquireGenerationLease()
        defer { endGenerationLease() }

        let mtmdContext = try requireMultimodalProjector()
        guard carbocation_mtmd_support_audio_stream_bridge(mtmdContext) else {
            throw LLMEngineError.multimodalProjectorUnsupported(
                "The loaded multimodal projector does not support realtime audio streaming (mtmd_audio_stream)."
            )
        }

        let targetSampleRate = Int(carbocation_mtmd_get_audio_sample_rate_bridge(mtmdContext))
        guard targetSampleRate > 0 else {
            throw LLMEngineError.multimodalProjectorUnsupported(
                "The loaded audio projector reported an invalid audio sample rate (\(targetSampleRate) Hz)."
            )
        }

        let inputEmbeddingWidth = llama_model_n_embd_inp(model)
        guard inputEmbeddingWidth > 0 else {
            throw LLMEngineError.decodeFailed
        }

        let promptTokens: [llama_token]
        if let prompt = options.prompt, !prompt.isEmpty {
            promptTokens = try tokenize(vocab: vocabulary, text: prompt, addSpecial: true)
        } else {
            promptTokens = []
        }

        let audioStream: UnsafeMutableRawPointer? = promptTokens.withUnsafeBufferPointer { buffer in
            carbocation_mtmd_audio_stream_init_bridge(
                mtmdContext,
                Int32(options.stepMilliseconds),
                buffer.isEmpty ? nil : buffer.baseAddress,
                buffer.count
            )
        }
        guard let audioStream else {
            throw LLMEngineError.audioTokenizationFailed(
                "mtmd_audio_stream_init returned null."
            )
        }
        defer {
            carbocation_mtmd_audio_stream_free_bridge(audioStream)
        }

        let samplerRuntime = try buildSampler(
            grammarMode: .none,
            options: options.generationOptions,
            vocab: vocabulary
        )
        let sampler = samplerRuntime.chain
        defer {
            llama_sampler_free(sampler)
        }

        // Audio streams manage their own KV sequence lifecycle; clear before and after so
        // ordinary text prompt caching never observes audio embedding positions.
        clearPromptRuntimeState(context: context, mtpContext: mtpContext)
        defer {
            clearPromptRuntimeState(context: context, mtpContext: mtpContext)
        }

        let batchSize = max(Int32(1), Int32(llama_n_batch(context)))
        let maxOutputTokens = options.generationOptions.maxOutputTokens
        let memory = llama_get_memory(context)

        var nPast: Int32 = 0
        var lastToken: llama_token = LLAMA_TOKEN_NULL
        var generatedTokens = 0
        var fullText = ""
        var emittedTextCount = 0
        var utf8Accumulator = IncrementalUTF8Accumulator()
        var pendingCommitRows: [Int64] = []
        var stopReason = "eos"
        var streamEnded = false
        var resampler: LlamaAudioResampler?

        onEvent(.started(sampleRate: targetSampleRate))

        func drainAvailableRows() throws {
            while !streamEnded {
                try Task.checkCancellation()

                let rowCount = carbocation_mtmd_audio_stream_step_bridge(audioStream, lastToken)
                let completedRows = carbocation_mtmd_audio_stream_get_n_rows_bridge(audioStream)
                while let commitRow = pendingCommitRows.first, commitRow <= completedRows {
                    pendingCommitRows.removeFirst()
                    onEvent(.flushCompleted(processedRows: completedRows))
                }

                if rowCount == 0 {
                    return
                }
                if rowCount == -1 {
                    stopReason = "eos"
                    streamEnded = true
                    return
                }
                if rowCount < 0 {
                    throw LLMEngineError.audioTokenizationFailed(
                        "mtmd_audio_stream_step failed with status \(rowCount)."
                    )
                }

                if carbocation_mtmd_audio_stream_is_seq_start_bridge(audioStream) {
                    llama_memory_seq_rm(memory, 0, -1, -1)
                    nPast = 0
                    llama_sampler_reset(sampler)
                    utf8Accumulator = IncrementalUTF8Accumulator()
                    onEvent(.sequenceReset)
                    if emittedTextCount > 0 {
                        fullText.append("\n")
                        onEvent(.textDelta("\n"))
                    }
                }

                if Int(nPast) + Int(rowCount) >= loadedInfo.contextSize {
                    stopReason = "context-limit"
                    streamEnded = true
                    return
                }

                guard let embeddings = carbocation_mtmd_audio_stream_get_output_embd_bridge(audioStream) else {
                    throw LLMEngineError.audioTokenizationFailed(
                        "mtmd_audio_stream_get_output_embd returned null."
                    )
                }

                let decodeStatus = carbocation_mtmd_audio_stream_decode_embd_bridge(
                    context,
                    embeddings,
                    rowCount,
                    inputEmbeddingWidth,
                    batchSize,
                    &nPast
                )
                guard decodeStatus == 0 else {
                    throw LLMEngineError.decodeFailed
                }

                let sampled = llama_sampler_sample(sampler, context, -1)
                llama_sampler_accept(sampler, sampled)
                lastToken = sampled
                generatedTokens += 1

                if llama_vocab_is_eog(vocabulary, sampled) {
                    stopReason = "eos"
                    streamEnded = true
                    return
                }

                let pieceData = tokenToPiece(vocab: vocabulary, token: sampled, special: false)
                if !pieceData.isEmpty {
                    let delta = utf8Accumulator.append(pieceData)
                    if !delta.isEmpty {
                        fullText.append(delta)
                        emittedTextCount += 1
                        onEvent(.textDelta(delta))
                    }
                }

                if let maxOutputTokens, maxOutputTokens > 0, generatedTokens >= maxOutputTokens {
                    stopReason = "max-tokens"
                    streamEnded = true
                    return
                }
            }
        }

        for try await chunk in chunks {
            try Task.checkCancellation()
            if streamEnded {
                break
            }

            guard chunk.sampleRate > 0 else {
                throw LLMEngineError.invalidAudioData(
                    "Audio stream chunk sample rate must be positive (got \(chunk.sampleRate) Hz)."
                )
            }

            if !chunk.samples.isEmpty {
                let pcm: [Float]
                if chunk.sampleRate == targetSampleRate {
                    for sample in chunk.samples where !sample.isFinite {
                        throw LLMEngineError.invalidAudioData(
                            "Audio stream chunk contained a non-finite PCM sample."
                        )
                    }
                    pcm = chunk.samples
                } else {
                    if resampler?.inputSampleRate != chunk.sampleRate {
                        resampler = try LlamaAudioResampler(
                            inputSampleRate: chunk.sampleRate,
                            outputSampleRate: targetSampleRate
                        )
                    }
                    pcm = try resampler!.process(chunk.samples)
                }

                if !pcm.isEmpty {
                    let pushStatus = pcm.withUnsafeBufferPointer { buffer -> Int32 in
                        guard let baseAddress = buffer.baseAddress else { return 0 }
                        return carbocation_mtmd_audio_stream_push_bridge(
                            audioStream,
                            baseAddress,
                            buffer.count
                        )
                    }
                    if pushStatus == 1 {
                        streamEnded = true
                        break
                    }
                    guard pushStatus == 0 else {
                        throw LLMEngineError.audioTokenizationFailed(
                            "mtmd_audio_stream_push failed with status \(pushStatus)."
                        )
                    }
                }
            }

            if chunk.flushAfterPush {
                let flushStatus = carbocation_mtmd_audio_stream_flush_bridge(audioStream, false)
                if flushStatus == 0 {
                    pendingCommitRows.append(
                        carbocation_mtmd_audio_stream_get_n_rows_flushed_bridge(audioStream)
                    )
                } else if flushStatus == 1 {
                    streamEnded = true
                }
            }

            try drainAvailableRows()
        }

        if !streamEnded {
            _ = carbocation_mtmd_audio_stream_flush_bridge(audioStream, true)
            try drainAvailableRows()
        }

        let processedRows = carbocation_mtmd_audio_stream_get_n_rows_bridge(audioStream)
        onEvent(.completed(text: fullText, generatedTokens: generatedTokens, stopReason: stopReason))
        return LlamaAudioStreamResult(
            text: fullText,
            sampleRate: targetSampleRate,
            generatedTokens: generatedTokens,
            stopReason: stopReason,
            processedRows: processedRows
        )
    }

    /// Streams mono Float32 PCM audio chunks from a non-throwing `AsyncStream` through
    /// llama.cpp's `mtmd_audio_stream` pipeline.
    public func streamAudio(
        chunks: AsyncStream<LlamaAudioStreamChunk>,
        options: LlamaAudioStreamOptions = LlamaAudioStreamOptions(),
        onEvent: @escaping @Sendable (LlamaAudioStreamEvent) -> Void = { _ in }
    ) async throws -> LlamaAudioStreamResult {
        let throwingStream = AsyncThrowingStream<LlamaAudioStreamChunk, Error> { continuation in
            let forwarder = Task {
                for await chunk in chunks {
                    continuation.yield(chunk)
                }
                continuation.finish()
            }
            continuation.onTermination = { _ in
                forwarder.cancel()
            }
        }
        return try await streamAudio(chunks: throwingStream, options: options, onEvent: onEvent)
    }

    /// Convenience wrapper that feeds a complete mono Float32 PCM buffer in fixed-size chunks
    /// through `streamAudio(chunks:options:onEvent:)`.
    public func streamAudio(
        samples: [Float],
        sampleRate: Int = 16_000,
        chunkFrameCount: Int = 4_800,
        options: LlamaAudioStreamOptions = LlamaAudioStreamOptions(),
        onEvent: @escaping @Sendable (LlamaAudioStreamEvent) -> Void = { _ in }
    ) async throws -> LlamaAudioStreamResult {
        let stride = max(1, chunkFrameCount)
        let stream = AsyncThrowingStream<LlamaAudioStreamChunk, Error> { continuation in
            var index = 0
            while index < samples.count {
                let end = min(index + stride, samples.count)
                continuation.yield(LlamaAudioStreamChunk(
                    samples: Array(samples[index..<end]),
                    sampleRate: sampleRate,
                    flushAfterPush: false
                ))
                index = end
            }
            continuation.finish()
        }
        return try await streamAudio(chunks: stream, options: options, onEvent: onEvent)
    }
}
