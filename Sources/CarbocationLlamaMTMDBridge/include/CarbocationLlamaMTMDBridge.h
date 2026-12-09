#ifndef CARBOCATION_LLAMA_MTMD_BRIDGE_H
#define CARBOCATION_LLAMA_MTMD_BRIDGE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct llama_model;
struct llama_context;

struct carbocation_mtmd_caps_bridge {
    bool inp_vision;
    bool inp_audio;
    bool gen_audio;
};

const char * carbocation_mtmd_default_marker_bridge(void);
struct carbocation_mtmd_caps_bridge carbocation_mtmd_get_cap_from_file_bridge(const char * mmproj_fname);

void * carbocation_mtmd_init_from_file_bridge(
    const char * mmproj_fname,
    const struct llama_model * text_model,
    bool use_gpu,
    int32_t n_threads
);
void carbocation_mtmd_free_bridge(void * ctx);
bool carbocation_mtmd_support_vision_bridge(const void * ctx);
bool carbocation_mtmd_support_audio_bridge(const void * ctx);
bool carbocation_mtmd_support_audio_stream_bridge(const void * ctx);
int32_t carbocation_mtmd_get_audio_sample_rate_bridge(const void * ctx);

void * carbocation_mtmd_bitmap_init_bridge(uint32_t width, uint32_t height, const unsigned char * data);
void * carbocation_mtmd_bitmap_init_from_audio_bridge(size_t n_samples, const float * data);
void * carbocation_mtmd_helper_bitmap_init_from_buf_bridge(void * ctx, const unsigned char * data, size_t n_bytes);
uint32_t carbocation_mtmd_bitmap_get_nx_bridge(const void * bitmap);
bool carbocation_mtmd_bitmap_is_audio_bridge(const void * bitmap);
void carbocation_mtmd_bitmap_free_bridge(void * bitmap);

void * carbocation_mtmd_input_chunks_init_bridge(void);
void carbocation_mtmd_input_chunks_free_bridge(void * chunks);
size_t carbocation_mtmd_helper_get_n_tokens_bridge(const void * chunks);
int32_t carbocation_mtmd_helper_get_n_pos_bridge(const void * chunks);

int32_t carbocation_mtmd_tokenize_bridge(
    void * ctx,
    void * chunks,
    const char * text,
    void ** bitmaps,
    size_t n_bitmaps
);

int32_t carbocation_mtmd_helper_eval_chunks_bridge(
    void * ctx,
    struct llama_context * llama_ctx,
    const void * chunks,
    int32_t n_batch
);

void * carbocation_mtmd_audio_stream_init_bridge(
    void * ctx,
    int32_t step_ms,
    const int32_t * prompt_tokens,
    size_t n_prompt
);
void carbocation_mtmd_audio_stream_free_bridge(void * stream);
int32_t carbocation_mtmd_audio_stream_push_bridge(void * stream, const float * samples, size_t n_samples);
int32_t carbocation_mtmd_audio_stream_flush_bridge(void * stream, bool end);
int32_t carbocation_mtmd_audio_stream_step_bridge(void * stream, int32_t last_token);
const float * carbocation_mtmd_audio_stream_get_output_embd_bridge(const void * stream);
bool carbocation_mtmd_audio_stream_is_seq_start_bridge(const void * stream);
int64_t carbocation_mtmd_audio_stream_get_n_rows_bridge(const void * stream);
int64_t carbocation_mtmd_audio_stream_get_n_rows_flushed_bridge(const void * stream);
int32_t carbocation_mtmd_audio_stream_decode_embd_bridge(
    struct llama_context * llama_ctx,
    const float * embd,
    int32_t n_rows,
    int32_t n_embd,
    int32_t n_batch,
    int32_t * n_past
);

void * carbocation_mtmd_helper_resampler_init_bridge(int32_t rate_in, int32_t rate_out);
void carbocation_mtmd_helper_resampler_free_bridge(void * resampler);
int64_t carbocation_mtmd_helper_resampler_process_bridge(
    void * resampler,
    const float * input,
    size_t n_in,
    const float ** output
);

#ifdef __cplusplus
}
#endif

#endif
