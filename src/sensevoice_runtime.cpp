#include "sense-voice.h"
#include "sense-voice-encoder.h"
#include "sense-voice-decoder.h"
#include "silero-vad.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <cstdio>
#include <string>
#include <vector>

namespace {
constexpr int MAX_NODES = 8192;
constexpr int FEATURES_DIM = 560;

bool schedule(sense_voice_sched & target, sense_voice_state & state,
              const std::function<ggml_cgraph *()> & build) {
    auto & backends = state.backends;
    target.sched = ggml_backend_sched_new(backends.data(), nullptr, backends.size(), MAX_NODES, false, true);
    if (!target.sched) return false;
    target.meta.resize(ggml_tensor_overhead() * MAX_NODES + ggml_graph_overhead());
    if (!ggml_backend_sched_alloc_graph(target.sched, build())) return false;
    ggml_backend_sched_reset(target.sched);
    return true;
}

bool init_state_without_vad(sense_voice_context * context) {
    auto * state = new sense_voice_state;
    context->state = state;
    auto * cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu) return false;
    auto backend = ggml_backend_dev_init(cpu, nullptr);
    if (!backend) return false;
    state->backends.push_back(backend);
    auto & cache = state->kv_pad;
    const int n_ctx = GGML_PAD(context->model.hparams.n_audio_ctx, 256);
    const int64_t n = context->model.hparams.n_encoder_hidden_state * n_ctx;
    cache.head = 0; cache.size = n_ctx; cache.cells.resize(n_ctx);
    cache.ctx = ggml_init({2 * ggml_tensor_overhead(), nullptr, true});
    if (!cache.ctx) return false;
    cache.k = ggml_new_tensor_1d(cache.ctx, context->itype, n);
    cache.v = ggml_new_tensor_1d(cache.ctx, context->itype, n);
    cache.buffer = ggml_backend_alloc_ctx_tensors(cache.ctx, backend);
    if (!cache.buffer) return false;
    ggml_backend_buffer_clear(cache.buffer, 0);

    state->feature.n_len = 20;
    state->feature.ctx = ggml_init({ggml_tensor_overhead(), nullptr, true});
    if (!state->feature.ctx) return false;
    state->feature.tensor = ggml_new_tensor_2d(state->feature.ctx, GGML_TYPE_F32, FEATURES_DIM, state->feature.n_len);
    if (!schedule(state->sched_encode, *state, [&] { return sense_voice_build_graph_encoder(*context, *state); })) return false;
    if (!schedule(state->sched_decode, *state, [&] { return sense_voice_build_graph_ctc_decoder(*context, *state); })) return false;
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
    auto * context = sense_voice_init_with_params_no_state(model_path, params);
    if (context && !init_state_without_vad(context)) {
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
    std::vector<double> audio(n_samples);
    for (size_t i = 0; i < n_samples; ++i) audio[i] = static_cast<double>(pcm[i]) / 32768.0;
    auto params = sense_voice_full_default_params(SENSE_VOICE_SAMPLING_GREEDY);
    params.n_threads = threads;
    params.language = language;
    params.greedy.best_of = 1;
    params.beam_search.beam_size = 1;
    params.print_progress = false;
    params.print_timestamps = false;
    params.no_timestamps = true;
    context->language_id = sense_voice_lang_id(language);
    context->state->result_all.clear();
    context->state->segmentIDs.clear();
    context->state->ids.clear();
    context->state->duration = static_cast<float>(n_samples) / 16000.0f;
    std::fprintf(stderr, "omnirice: SenseVoice inference started (%zu samples)\n", n_samples);
    if (sense_voice_full_parallel(context, params, audio, static_cast<int>(audio.size()), 1) != 0) return nullptr;
    std::fprintf(stderr, "omnirice: SenseVoice inference completed\n");
    std::string result;
    for (size_t i = 4; i < context->state->ids.size(); ++i) {
        const int id = context->state->ids[i];
        if (!id || (i > 0 && context->state->ids[i - 1] == id)) continue;
        const auto found = context->vocab.id_to_token.find(id);
        if (found != context->vocab.id_to_token.end()) result += found->second;
    }
    auto * output = static_cast<char *>(std::malloc(result.size() + 1));
    if (!output) return nullptr;
    std::memcpy(output, result.c_str(), result.size() + 1);
    return output;
}

extern "C" void omnirice_sensevoice_result_free(char * result) { std::free(result); }
extern "C" void omnirice_sensevoice_free(void * handle) { free_context(static_cast<sense_voice_context *>(handle)); }
