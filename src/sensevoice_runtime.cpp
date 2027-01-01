#include "sense-voice.h"
#include "sense-voice-encoder.h"
#include "silero-vad.h"
#include <ggml-alloc.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <string>
#include <vector>

namespace {
bool init_vad_state(sense_voice_state * state) {
    constexpr size_t MEMORY = 2048;
    constexpr int DIM = 128;
    state->vad_ctx = ggml_init({MEMORY, nullptr, true});
    if (!state->vad_ctx) return false;
    state->vad_lstm_context = ggml_new_tensor_1d(state->vad_ctx, GGML_TYPE_F32, DIM);
    state->vad_lstm_hidden_state = ggml_new_tensor_1d(state->vad_ctx, GGML_TYPE_F32, DIM);
    auto backend = state->backends.front();
    state->vad_lstm_context_buffer = ggml_backend_alloc_buffer(
        backend, ggml_nbytes(state->vad_lstm_context) + ggml_backend_get_alignment(backend));
    state->vad_lstm_hidden_state_buffer = ggml_backend_alloc_buffer(
        backend, ggml_nbytes(state->vad_lstm_hidden_state) + ggml_backend_get_alignment(backend));
    if (!state->vad_lstm_context_buffer || !state->vad_lstm_hidden_state_buffer) return false;
    auto context_alloc = ggml_tallocr_new(state->vad_lstm_context_buffer);
    auto hidden_alloc = ggml_tallocr_new(state->vad_lstm_hidden_state_buffer);
    ggml_tallocr_alloc(&context_alloc, state->vad_lstm_context);
    ggml_tallocr_alloc(&hidden_alloc, state->vad_lstm_hidden_state);
    std::vector<float> zeros(DIM, 0.0f);
    ggml_backend_tensor_set(state->vad_lstm_context, zeros.data(), 0, zeros.size() * sizeof(float));
    ggml_backend_tensor_set(state->vad_lstm_hidden_state, zeros.data(), 0, zeros.size() * sizeof(float));
    return true;
}

void free_context(sense_voice_context * context) {
    if (!context) return;
    ggml_free(context->model.ctx);
    ggml_backend_buffer_free(context->model.buffer);
    ggml_backend_buffer_free(context->vad_model.buffer);
    sense_voice_free_state(context->state);
    if (context->model.model) {
        delete context->model.model->encoder;
        delete context->model.model;
    }
    delete context->vad_model.model;
    delete context;
}
}

extern "C" void * omnirice_sensevoice_load(const char * model_path, int threads) {
    ggml_backend_load_all_from_path(OMNIRICE_SENSEVOICE_BACKEND_DIR);
    auto params = sense_voice_context_default_params();
    params.use_gpu = true;
    auto * context = sense_voice_small_init_from_file_with_params(model_path, params);
    if (context && !init_vad_state(context->state)) {
        free_context(context);
        return nullptr;
    }
    (void) threads;
    return context;
}

extern "C" char * omnirice_sensevoice_run(void * handle, const int16_t * pcm, size_t n_samples,
                                            const char * language, int threads) {
    auto * context = static_cast<sense_voice_context *>(handle);
    if (!context || !pcm || !n_samples) return nullptr;
    if (sense_voice_lang_id(language) < 0) return nullptr;
    context->language_id = sense_voice_lang_id(language);
    auto params = sense_voice_full_default_params(SENSE_VOICE_SAMPLING_GREEDY);
    params.n_threads = threads;
    params.language = language;
    params.greedy.best_of = 1;
    params.beam_search.beam_size = 1;
    params.print_progress = false;
    params.print_timestamps = false;
    params.no_timestamps = true;
    context->language_id = sense_voice_lang_id(language);
    std::string result;
    auto * state = context->state;
    constexpr float zeros[128]{};
    ggml_backend_tensor_set(state->vad_lstm_context, zeros, 0, sizeof(zeros));
    ggml_backend_tensor_set(state->vad_lstm_hidden_state, zeros, 0, sizeof(zeros));
    std::vector<float> chunk(640, 0.0f);
    std::vector<std::pair<size_t, size_t>> segments;
    bool triggered = false;
    float max_probability = 0.0f;
    size_t start = 0, last_voice = 0;
    for (size_t i = 0; i < n_samples; i += 512) {
        std::fill(chunk.begin(), chunk.end(), 0.0f);
        const size_t pad = i + 512 <= n_samples ? 0 : i + 512 - n_samples;
        for (int j = static_cast<int>(i) - 64; j < static_cast<int>(i) + 512; ++j) {
            const int dest = j - static_cast<int>(i) + 64;
            if (dest < 0 || dest >= 576) continue;
            if (j > 0 && j < static_cast<int>(i) + 576 - static_cast<int>(pad) && j < static_cast<int>(n_samples))
                chunk[dest] = static_cast<float>(pcm[j]) / 32768.0f;
        }
        for (int j = 576; j < 640; ++j) chunk[j] = chunk[2 * 576 - j - 2];
        float probability = 0.0f;
        if (!silero_vad_encode_internal(*context, *state, chunk, threads, probability)) return nullptr;
        if (probability > max_probability) max_probability = probability;
        if (probability >= 0.5f) {
            if (!triggered) { triggered = true; start = i > 400 ? i - 400 : 0; }
            last_voice = std::min(n_samples, i + 512);
        } else if (triggered && probability < 0.35f && i > last_voice + 1600) {
            const size_t end = std::min(n_samples, last_voice + 400);
            if (end > start && end - start >= 4000) segments.emplace_back(start, end);
            triggered = false;
        }
    }
    if (triggered) {
        const size_t end = std::min(n_samples, last_voice + 400);
        if (end > start && end - start >= 4000) segments.emplace_back(start, end);
    }
    std::fprintf(stderr, "[omnirice-asr] samples=%zu max_vad=%.3f segments=%zu\n",
                 n_samples, max_probability, segments.size());
    if (segments.empty() && n_samples >= 4000) {
        // VAD found no speech: fall back to transcribing the whole clip
        // instead of silently returning empty text.
        std::fprintf(stderr, "[omnirice-asr] VAD found no segment, transcribing whole clip\n");
        segments.emplace_back(0, n_samples);
    }
    auto decode = [&](size_t begin, size_t end) {
        std::vector<double> audio(end - begin);
        for (size_t i = begin; i < end; ++i) audio[i - begin] = static_cast<double>(pcm[i]) / 32768.0;
        state->result_all.clear(); state->segmentIDs.clear(); state->ids.clear();
        state->duration = static_cast<float>(audio.size()) / 16000.0f;
        if (sense_voice_full_parallel(context, params, audio, static_cast<int>(audio.size()), 1) != 0) return false;
        std::string text;
        std::string language_token;
        for (size_t i = 0; i < state->ids.size(); ++i) {
            const int id = state->ids[i];
            if (!id || (i > 0 && state->ids[i - 1] == id)) continue;
            const auto found = context->vocab.id_to_token.find(id);
            if (found == context->vocab.id_to_token.end()) continue;
            const auto & token = found->second;
            if (i >= 4) text += token;
            else if (token == "<|en|>" || token == "<|ja|>" || token == "<|zh|>" ||
                     token == "<|yue|>" || token == "<|ko|>") language_token = token;
        }
        if (!text.empty()) result += language_token + text + " ";
        return true;
    };
    for (const auto & [begin, end] : segments) {
        if (!decode(begin, end)) return nullptr;
    }
    const bool already_decoded_whole_clip = segments.size() == 1 &&
        segments.front().first == 0 && segments.front().second == n_samples;
    if (result.empty() && n_samples >= 4000 && !already_decoded_whole_clip) {
        if (!decode(0, n_samples)) return nullptr;
    }
    auto * output = static_cast<char *>(std::malloc(result.size() + 1));
    if (!output) return nullptr;
    std::memcpy(output, result.c_str(), result.size() + 1);
    return output;
}

extern "C" void omnirice_sensevoice_result_free(char * result) { std::free(result); }
extern "C" void omnirice_sensevoice_free(void * handle) { free_context(static_cast<sense_voice_context *>(handle)); }
