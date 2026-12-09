#include "CarbocationLlamaMTMDBridge.h"

#include "mtmd.h"
#include "mtmd-helper.h"

#include <string.h>

const char * carbocation_mtmd_default_marker_bridge(void) {
    return mtmd_default_marker();
}

struct carbocation_mtmd_caps_bridge carbocation_mtmd_get_cap_from_file_bridge(const char * mmproj_fname) {
    struct mtmd_caps caps = mtmd_get_cap_from_file(mmproj_fname);
    struct carbocation_mtmd_caps_bridge bridged = {
        .inp_vision = caps.inp_vision,
        .inp_audio = caps.inp_audio,
        .gen_audio = caps.gen_audio
    };
    return bridged;
}

void * carbocation_mtmd_init_from_file_bridge(
    const char * mmproj_fname,
    const struct llama_model * text_model,
    bool use_gpu,
    int32_t n_threads
) {
    struct mtmd_context_params params = mtmd_context_params_default();
    params.use_gpu = use_gpu;
    params.n_threads = n_threads;
    params.warmup = false;
    return mtmd_init_from_file(mmproj_fname, text_model, params);
}

void carbocation_mtmd_free_bridge(void * ctx) {
    mtmd_free((mtmd_context *) ctx);
}

bool carbocation_mtmd_support_vision_bridge(const void * ctx) {
    return mtmd_support_vision((const mtmd_context *) ctx);
}

bool carbocation_mtmd_support_audio_bridge(const void * ctx) {
    return mtmd_support_audio((const mtmd_context *) ctx);
}

bool carbocation_mtmd_support_audio_stream_bridge(const void * ctx) {
    return mtmd_support_audio_stream((const mtmd_context *) ctx);
}

int32_t carbocation_mtmd_get_audio_sample_rate_bridge(const void * ctx) {
    return mtmd_get_audio_sample_rate((const mtmd_context *) ctx);
}

void * carbocation_mtmd_bitmap_init_bridge(uint32_t width, uint32_t height, const unsigned char * data) {
    return mtmd_bitmap_init(width, height, data);
}

void * carbocation_mtmd_bitmap_init_from_audio_bridge(size_t n_samples, const float * data) {
    return mtmd_bitmap_init_from_audio(n_samples, data);
}

void * carbocation_mtmd_helper_bitmap_init_from_buf_bridge(void * ctx, const unsigned char * data, size_t n_bytes) {
    struct mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
    struct mtmd_helper_bitmap_wrapper wrapper = mtmd_helper_bitmap_init_from_buf(
        (const mtmd_context *) ctx,
        data,
        n_bytes,
        false,
        opt
    );
    if (wrapper.video_ctx != NULL) {
        mtmd_helper_video_free(wrapper.video_ctx);
        if (wrapper.bitmap != NULL) {
            mtmd_bitmap_free(wrapper.bitmap);
        }
        return NULL;
    }
    return wrapper.bitmap;
}

uint32_t carbocation_mtmd_bitmap_get_nx_bridge(const void * bitmap) {
    return mtmd_bitmap_get_nx((const mtmd_bitmap *) bitmap);
}

bool carbocation_mtmd_bitmap_is_audio_bridge(const void * bitmap) {
    return mtmd_bitmap_is_audio((const mtmd_bitmap *) bitmap);
}

void carbocation_mtmd_bitmap_free_bridge(void * bitmap) {
    mtmd_bitmap_free((mtmd_bitmap *) bitmap);
}

void * carbocation_mtmd_input_chunks_init_bridge(void) {
    return mtmd_input_chunks_init();
}

void carbocation_mtmd_input_chunks_free_bridge(void * chunks) {
    mtmd_input_chunks_free((mtmd_input_chunks *) chunks);
}

size_t carbocation_mtmd_helper_get_n_tokens_bridge(const void * chunks) {
    return mtmd_helper_get_n_tokens((const mtmd_input_chunks *) chunks);
}

int32_t carbocation_mtmd_helper_get_n_pos_bridge(const void * chunks) {
    return mtmd_helper_get_n_pos((const mtmd_input_chunks *) chunks);
}

int32_t carbocation_mtmd_tokenize_bridge(
    void * ctx,
    void * chunks,
    const char * text,
    void ** bitmaps,
    size_t n_bitmaps
) {
    struct mtmd_input_text input_text = {
        .text = text,
        .text_len = strlen(text),
        .add_special = false,
        .parse_special = true
    };
    return mtmd_tokenize(
        (mtmd_context *) ctx,
        (mtmd_input_chunks *) chunks,
        &input_text,
        (const mtmd_bitmap **) bitmaps,
        n_bitmaps
    );
}

int32_t carbocation_mtmd_helper_eval_chunks_bridge(
    void * ctx,
    struct llama_context * llama_ctx,
    const void * chunks,
    int32_t n_batch
) {
    llama_pos new_n_past = 0;
    return mtmd_helper_eval_chunks(
        (mtmd_context *) ctx,
        llama_ctx,
        (const mtmd_input_chunks *) chunks,
        0,
        0,
        n_batch,
        true,
        &new_n_past
    );
}

void * carbocation_mtmd_audio_stream_init_bridge(
    void * ctx,
    int32_t step_ms,
    const int32_t * prompt_tokens,
    size_t n_prompt
) {
    struct mtmd_audio_stream_params params = mtmd_audio_stream_params_default();
    if (step_ms > 0) {
        params.step_ms = step_ms;
    }
    params.prompt = (const llama_token *) prompt_tokens;
    params.n_prompt = n_prompt;
    return mtmd_audio_stream_init((mtmd_context *) ctx, params);
}

void carbocation_mtmd_audio_stream_free_bridge(void * stream) {
    mtmd_audio_stream_free((mtmd_audio_stream *) stream);
}

int32_t carbocation_mtmd_audio_stream_push_bridge(void * stream, const float * samples, size_t n_samples) {
    return mtmd_audio_stream_push((mtmd_audio_stream *) stream, samples, n_samples);
}

int32_t carbocation_mtmd_audio_stream_flush_bridge(void * stream, bool end) {
    return mtmd_audio_stream_flush((mtmd_audio_stream *) stream, end);
}

int32_t carbocation_mtmd_audio_stream_step_bridge(void * stream, int32_t last_token) {
    return mtmd_audio_stream_step((mtmd_audio_stream *) stream, (llama_token) last_token);
}

const float * carbocation_mtmd_audio_stream_get_output_embd_bridge(const void * stream) {
    return mtmd_audio_stream_get_output_embd((const mtmd_audio_stream *) stream);
}

bool carbocation_mtmd_audio_stream_is_seq_start_bridge(const void * stream) {
    return mtmd_audio_stream_is_seq_start((const mtmd_audio_stream *) stream);
}

int64_t carbocation_mtmd_audio_stream_get_n_rows_bridge(const void * stream) {
    return mtmd_audio_stream_get_n_rows((const mtmd_audio_stream *) stream);
}

int64_t carbocation_mtmd_audio_stream_get_n_rows_flushed_bridge(const void * stream) {
    return mtmd_audio_stream_get_n_rows_flushed((const mtmd_audio_stream *) stream);
}

int32_t carbocation_mtmd_audio_stream_decode_embd_bridge(
    struct llama_context * llama_ctx,
    const float * embd,
    int32_t n_rows,
    int32_t n_embd,
    int32_t n_batch,
    int32_t * n_past
) {
    if (llama_ctx == NULL || embd == NULL || n_rows <= 0 || n_embd <= 0 || n_past == NULL) {
        return -1;
    }
    struct llama_batch_ext * batch = llama_batch_ext_init(llama_ctx);
    if (batch == NULL) {
        return -2;
    }
    int32_t ctx_batch = (int32_t) llama_n_batch(llama_ctx);
    int32_t chunk_limit = n_batch > 0 ? n_batch : n_rows;
    if (ctx_batch > 0 && chunk_limit > ctx_batch) {
        chunk_limit = ctx_batch;
    }
    int32_t offset = 0;
    while (offset < n_rows) {
        int32_t take = n_rows - offset;
        if (take > chunk_limit) {
            take = chunk_limit;
        }
        llama_batch_ext_clear(batch);
        for (int32_t i = 0; i < take; i++) {
            struct llama_embd row_embd = {
                .data = embd + ((size_t) (offset + i) * (size_t) n_embd),
                .n_rows = 1,
                .n_embd = (size_t) n_embd,
            };
            int32_t idx = llama_batch_ext_add_embd(batch, 0, row_embd);
            if (idx < 0) {
                llama_batch_ext_free(batch);
                return -2;
            }
            llama_pos p = *n_past + i;
            llama_pos pos[4] = { p, p, p, 0 };
            if (!llama_batch_ext_set_pos(batch, idx, pos)) {
                llama_batch_ext_free(batch);
                return -2;
            }
            if (offset + i == n_rows - 1) {
                llama_batch_ext_set_output_logits(batch, idx, true);
            }
        }
        int32_t status = llama_process(llama_ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (status != 0) {
            llama_batch_ext_free(batch);
            return status;
        }
        *n_past += take;
        offset += take;
    }
    llama_batch_ext_free(batch);
    return 0;
}

void * carbocation_mtmd_helper_resampler_init_bridge(int32_t rate_in, int32_t rate_out) {
    return mtmd_helper_resampler_init(rate_in, rate_out);
}

void carbocation_mtmd_helper_resampler_free_bridge(void * resampler) {
    mtmd_helper_resampler_free((mtmd_helper_resampler *) resampler);
}

int64_t carbocation_mtmd_helper_resampler_process_bridge(
    void * resampler,
    const float * input,
    size_t n_in,
    const float ** output
) {
    return mtmd_helper_resampler_process((mtmd_helper_resampler *) resampler, input, n_in, output);
}
