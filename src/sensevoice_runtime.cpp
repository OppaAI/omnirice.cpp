#include "sense-voice.h"
#include "sense-voice-encoder.h"
#include "silero-vad.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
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
    auto params = sense_voice_context_default_params();
    params.use_gpu = false;
    auto * context = sense_voice_small_init_from_file_with_params(model_path, params);
    if (context) context->state->feature.n_threads = threads;
    return context;
}

extern "C" char * omnirice_sensevoice_run(void * handle, const int16_t * pcm, size_t n_samples,
                                            const char * language, int threads) {
    auto * context = static_cast<sense_voice_context *>(handle);
    if (!context || !pcm || !n_samples) return nullptr;
    std::vector<double> audio(n_samples);
    for (size_t i = 0; i < n_samples; ++i) audio[i] = static_cast<double>(pcm[i]) / 32768.0;
    auto params = sense_voice_full_default_params(SENSE_VOICE_SAMPLING_GREEDY);
    params.n_threads = threads;
    params.language = language;
    params.print_progress = false;
    params.print_timestamps = false;
    params.no_timestamps = true;
    context->state->result_all.clear();
    context->state->segmentIDs.clear();
    if (sense_voice_full_parallel(context, params, audio, static_cast<int>(audio.size()), 1) != 0) return nullptr;
    std::string result;
    for (const auto & segment : context->state->result_all) {
        for (size_t i = 4; i < segment.tokens.size(); ++i) {
            const int id = segment.tokens[i];
            if (!id || (i > 0 && segment.tokens[i - 1] == id)) continue;
            const auto found = context->vocab.id_to_token.find(id);
            if (found != context->vocab.id_to_token.end()) result += found->second;
        }
    }
    auto * output = static_cast<char *>(std::malloc(result.size() + 1));
    if (!output) return nullptr;
    std::memcpy(output, result.c_str(), result.size() + 1);
    return output;
}

extern "C" void omnirice_sensevoice_result_free(char * result) { std::free(result); }
extern "C" void omnirice_sensevoice_free(void * handle) { free_context(static_cast<sense_voice_context *>(handle)); }
