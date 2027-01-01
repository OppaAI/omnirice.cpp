// A persistent local worker for AIVA. Only the parent speaks HTTP or runs PyTorch.
// The first stdin line is trusted startup configuration. Subsequent lines are chat turns.
#include "llama-cpp.h"
#include "gguf.h"
#include "llama-ext.h"
#include "ggml-backend.h"
#include "mtmd-helper.h"
#include "chat.h"
#include "base64.hpp"
#include "irodori_bundle.h"
#include "sensevoice_bundle.h"
#ifdef OMNIRICE_HAVE_SPEECH
#include "speech.h"
#endif
#ifdef OMNIRICE_HAVE_SENSEVOICE
#include <link.h>
#endif
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <sstream>
#include <vector>
#include <cstring>
#include <dlfcn.h>
#include <sys/mman.h>
#include <sys/sendfile.h>
#include <unistd.h>

namespace {
using Json = common_json;
using File = std::unique_ptr<FILE, int (*)(FILE *)>;

void require(bool ok, const std::string & message) {
    if (!ok) throw std::runtime_error(message);
}

void logger(ggml_log_level level, const char * message, void *) {
    if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR)
        std::fputs(message, stderr);
}

// libmtmd accepts filenames. Give it an anonymous seekable file for the duration
// of initialization, then release the extra copy of the projector immediately.
struct Projector {
    int fd = -1;
    ~Projector() { if (fd >= 0) close(fd); }

    std::string path(const Json & config) {
        const auto external = config.value("mmproj", "");
        if (!external.empty()) return external;
        File bundle(std::fopen(config.at("bundle").get<std::string>().c_str(), "rb"), std::fclose);
        off_t offset = config.at("mmproj_offset").get<int64_t>();
        int64_t left = config.at("mmproj_length").get<int64_t>();
        require(bundle && offset > 0 && left > 0, "Invalid embedded projector");
        fd = memfd_create("aiva-mmproj.gguf", MFD_CLOEXEC);
        require(fd >= 0, "Cannot allocate the in-memory projector. Try --mmproj FILE.");
        while (left > 0) {
            const auto n = sendfile(fd, fileno(bundle.get()), &offset, left);
            if (n < 0 && errno == EINTR) continue;
            require(n > 0, "Cannot read the embedded projector. Try --mmproj FILE.");
            left -= n;
        }
        return "/proc/self/fd/" + std::to_string(fd);
    }
};

int anonymous_asset(const std::string & bundle, const char * name, const char * label) {
    File input(std::fopen(bundle.c_str(), "rb"), std::fclose);
    require(bool(input), "Cannot open OmniRice bundle");
    ggml_context * raw = nullptr;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(
        gguf_init_from_file(bundle.c_str(), {true, &raw}), gguf_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors(raw, ggml_free);
    require(bool(gguf) && bool(tensors), "Cannot read OmniRice bundle assets");
    const auto id = gguf_find_tensor(gguf.get(), name);
    require(id >= 0 && gguf_get_tensor_type(gguf.get(), id) == GGML_TYPE_I8,
            std::string("Missing bundled asset: ") + name);
    const size_t size = gguf_get_tensor_size(gguf.get(), id);
    const auto offset = gguf_get_data_offset(gguf.get()) + gguf_get_tensor_offset(gguf.get(), id);
    const int fd = memfd_create(label, MFD_CLOEXEC);
    require(fd >= 0 && ftruncate(fd, size) == 0, "Cannot allocate bundled asset file");
    size_t done = 0;
    std::vector<char> buffer(1 << 20);
    while (done < size) {
        const auto count = std::min(buffer.size(), size - done);
        require(pread(fileno(input.get()), buffer.data(), count, offset + done) == static_cast<ssize_t>(count),
                std::string("Cannot read bundled asset: ") + name);
        require(pwrite(fd, buffer.data(), count, done) == static_cast<ssize_t>(count),
                std::string("Cannot write bundled asset: ") + name);
        done += count;
    }
    return fd;
}

std::string base64_encode(const std::string & data) {
    static constexpr char table[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((data.size() + 2) / 3 * 4);
    for (size_t i = 0; i < data.size(); i += 3) {
        const uint32_t a = static_cast<unsigned char>(data[i]);
        const uint32_t b = i + 1 < data.size() ? static_cast<unsigned char>(data[i + 1]) : 0;
        const uint32_t c = i + 2 < data.size() ? static_cast<unsigned char>(data[i + 2]) : 0;
        const uint32_t value = (a << 16) | (b << 8) | c;
        out.push_back(table[(value >> 18) & 63]); out.push_back(table[(value >> 12) & 63]);
        out.push_back(i + 1 < data.size() ? table[(value >> 6) & 63] : '=');
        out.push_back(i + 2 < data.size() ? table[value & 63] : '=');
    }
    return out;
}

void append_u32(std::string & data, uint32_t value) {
    for (int i = 0; i < 4; ++i) data.push_back(static_cast<char>((value >> (8 * i)) & 255));
}

#ifdef OMNIRICE_HAVE_SPEECH
struct SpeechRuntime {
    speech_model * model = nullptr;
    int model_fd = -1;
    int voice_fd = -1;
    std::string device;
    std::string device_description;
    explicit SpeechRuntime(const std::string & bundle, int threads, const std::string & voice_ref) {
        model_fd = omnirice_irodori_file(bundle);
        voice_fd = anonymous_asset(bundle, "assets.aiva.wav", "omnirice-voice");
        speech_load_params * params = nullptr;
        auto status = speech_load_params_new(&params);
        require(status == SPEECH_OK, "Cannot create speech load parameters");
        std::string speech_device;
        for (size_t i = 0; i < speech_device_count(); ++i) {
            speech_device_kind kind = SPEECH_DEVICE_CPU;
            if (speech_device_get_kind(i, &kind) == SPEECH_OK && kind == SPEECH_DEVICE_GPU) {
                speech_device = speech_device_name(i);
                device_description = speech_device_description(i);
            }
        }
        require(!speech_device.empty(), "speech.cpp cannot see a GPU for Irodori");
        device = speech_device;
        this->device_description = device_description;
        status = speech_load_params_set_device(params, speech_device.c_str());
        require(status == SPEECH_OK, std::string("Cannot select Irodori GPU ") + speech_device);
        speech_load_params_set_threads(params, threads);
        const std::string path = "/proc/self/fd/" + std::to_string(model_fd);
        std::fprintf(stderr, "omnirice: loading bundled Irodori runtime\n");
        status = speech_model_load(path.c_str(), params, &model);
        speech_load_params_free(params);
        require(status == SPEECH_OK && model, std::string("Cannot load bundled Irodori model: ") + speech_last_error());
        const std::string voice = "/proc/self/fd/" + std::to_string(voice_fd);
        std::fprintf(stderr, "omnirice: loading bundled Irodori reference voice\n");
        status = speech_voice_add(model, "bundled", voice.c_str());
        require(status == SPEECH_OK, std::string("Cannot load bundled Irodori voice: ") + speech_last_error());
        if (!voice_ref.empty()) {
            std::fprintf(stderr, "omnirice: loading custom Irodori reference WAV: %s\n", voice_ref.c_str());
            status = speech_voice_add(model, "custom", voice_ref.c_str());
            require(status == SPEECH_OK,
                    std::string("Cannot load custom Irodori reference WAV: ") + speech_last_error());
        }
    }
    ~SpeechRuntime() {
        if (model) speech_model_free(model);
        if (voice_fd >= 0) close(voice_fd);
        if (model_fd >= 0) close(model_fd);
    }
    static Json encode_wav(const std::string & pcm) {
        std::string wav = "RIFF";
        append_u32(wav, static_cast<uint32_t>(36 + pcm.size()));
        wav += "WAVEfmt "; append_u32(wav, 16); wav += std::string("\1\0\1\0", 4);
        append_u32(wav, 48000); append_u32(wav, 96000); wav += std::string("\2\0\x10\0", 4);
        wav += "data"; append_u32(wav, static_cast<uint32_t>(pcm.size())); wav += pcm;
        return Json::object({{"audio", base64_encode(wav)}, {"sample_rate", 48000}});
    }

    static void send_audio(const std::string & pcm) {
        auto chunk = encode_wav(pcm);
        chunk["event"] = "audio";
        std::cout << chunk.dump_safe() << std::endl;
    }

    Json synthesize(const std::string & text, const std::string & voice, bool stream) {
        speech_request * request = nullptr;
        require(speech_request_new(model, &request) == SPEECH_OK, "Cannot create Irodori request");
        struct Samples { std::string pcm; bool stream; } samples{{}, stream};
        auto callback = [](const float * input, size_t count, void * user) -> int {
            auto & state = *static_cast<Samples *>(user);
            try {
                for (size_t i = 0; i < count; ++i) {
                    const auto sample = static_cast<int16_t>(std::lrint(std::clamp(input[i], -1.0f, 1.0f) * 32767.0f));
                    state.pcm.push_back(static_cast<char>(sample & 255));
                    state.pcm.push_back(static_cast<char>((sample >> 8) & 255));
                }
                if (state.stream && state.pcm.size() >= 48000) {
                    send_audio(state.pcm);
                    state.pcm.clear();
                }
                return 0;
            } catch (...) {
                return 1;
            }
        };
        auto status = speech_request_set_text(request, text.c_str());
        const std::string selected_voice = voice == "aiva" ? "bundled" : voice;
        if (status == SPEECH_OK) status = speech_request_set_string(request, SPEECH_OPT_VOICE, selected_voice.c_str());
        if (status == SPEECH_OK) status = speech_synthesize(request, callback, &samples);
        speech_request_free(request);
        require(status == SPEECH_OK, std::string("Irodori synthesis failed: ") + speech_last_error());
        if (!stream) return encode_wav(samples.pcm);
        if (!samples.pcm.empty()) send_audio(samples.pcm);
        return Json::object({{"event", "done"}});
    }
};
#endif

#ifdef OMNIRICE_HAVE_SENSEVOICE
struct SenseVoiceRuntime {
    int model_fd = -1;
    void * library = nullptr;
    void * context = nullptr;
    int threads_ = 4;
    using Load = void * (*)(const char *, int);
    using Run = char * (*)(void *, const int16_t *, size_t, const char *, int);
    using FreeResult = void (*)(char *);
    using Free = void (*)(void *);
    Load load = nullptr; Run run = nullptr; FreeResult free_result = nullptr; Free free_context = nullptr;
    explicit SenseVoiceRuntime(const std::string & bundle, int threads) : threads_(threads) {
        model_fd = omnirice_sensevoice_file(bundle);
        // Share the process GGML registry with llama.cpp so SenseVoice uses
        // the already initialized CUDA backend instead of a second namespace.
        library = dlopen(OMNIRICE_SENSEVOICE_LIB, RTLD_NOW | RTLD_LOCAL);
        const char * error = library ? nullptr : dlerror();
        require(library != nullptr, std::string("Cannot isolate SenseVoice runtime: ") + (error ? error : "unknown error"));
        load = reinterpret_cast<Load>(dlsym(library, "omnirice_sensevoice_load"));
        run = reinterpret_cast<Run>(dlsym(library, "omnirice_sensevoice_run"));
        free_result = reinterpret_cast<FreeResult>(dlsym(library, "omnirice_sensevoice_result_free"));
        free_context = reinterpret_cast<Free>(dlsym(library, "omnirice_sensevoice_free"));
        require(load && run && free_result && free_context, "SenseVoice runtime API is incomplete");
        const std::string path = "/proc/self/fd/" + std::to_string(model_fd);
        context = load(path.c_str(), threads_);
        require(context != nullptr, "Cannot load bundled SenseVoice model");
    }
    ~SenseVoiceRuntime() {
        if (context && free_context) free_context(context);
        if (library) dlclose(library);
        if (model_fd >= 0) close(model_fd);
    }
    Json transcribe(const std::string & bytes, const std::string & language) {
        const auto * p = reinterpret_cast<const unsigned char *>(bytes.data());
        require(bytes.size() >= 44 && std::memcmp(bytes.data(), "RIFF", 4) == 0 && std::memcmp(bytes.data() + 8, "WAVE", 4) == 0,
                "ASR audio must be a PCM WAV file");
        size_t at = 12, data_at = 0, data_size = 0;
        uint32_t rate = 0; uint16_t format = 0, channels = 0, bits = 0;
        while (at + 8 <= bytes.size()) {
            const uint32_t length = uint32_t(p[at+4]) | (uint32_t(p[at+5])<<8) | (uint32_t(p[at+6])<<16) | (uint32_t(p[at+7])<<24);
            const size_t value = at + 8;
            require(value + length <= bytes.size(), "Truncated PCM WAV");
            if (!std::memcmp(p + at, "fmt ", 4) && length >= 16) {
                format = p[value] | (uint16_t(p[value+1]) << 8); channels = p[value+2] | (uint16_t(p[value+3]) << 8);
                rate = uint32_t(p[value+4]) | (uint32_t(p[value+5])<<8) | (uint32_t(p[value+6])<<16) | (uint32_t(p[value+7])<<24);
                bits = p[value+14] | (uint16_t(p[value+15]) << 8);
            } else if (!std::memcmp(p + at, "data", 4)) { data_at = value; data_size = length; }
            at = value + length + (length & 1);
        }
        require(format == 1 && channels == 1 && bits == 16 && rate == 16000 && data_at && data_size % 2 == 0,
                "ASR expects mono 16-bit PCM WAV at 16 kHz");
        std::vector<int16_t> audio(data_size / 2);
        for (size_t i = 0; i < audio.size(); ++i)
            audio[i] = static_cast<int16_t>(p[data_at + i*2] | (uint16_t(p[data_at + i*2+1]) << 8));
        char * raw = run(context, audio.data(), audio.size(), language.c_str(), threads_);
        require(raw != nullptr, "Bundled SenseVoice recognition failed");
        std::string output = "[0] "; output += raw; free_result(raw);
        return Json::object({{"raw", output}});
    }
};
#endif

struct Engine {
    File file{nullptr, std::fclose};
    ggml_backend_dev_t devices[2]{};
    llama_model_tensor_buft_override placements[2]{};
    llama_model_ptr model;
    llama_context_ptr ctx;
    mtmd::context_ptr media;
    common_chat_templates_ptr templates;
    Json status = Json::object();
#ifdef OMNIRICE_HAVE_SPEECH
    std::unique_ptr<SpeechRuntime> speech;
#endif
#ifdef OMNIRICE_HAVE_SENSEVOICE
    std::unique_ptr<SenseVoiceRuntime> sensevoice;
#endif

    explicit Engine(const Json & config) {
        auto mp = llama_model_default_params();
        const auto gpu = config.value("device", "");
        const int threads = config.at("threads").get<int>();
        const int size = config.at("ctx_size").get<int>();
        require(threads > 0 && size > 0, "Invalid thread count or context size");
        mp.n_gpu_layers = config.at("gpu_layers").get<int>();
        if (!gpu.empty()) {
            devices[0] = ggml_backend_dev_by_name(gpu.c_str());
            require(devices[0] && ggml_backend_dev_type(devices[0]) == GGML_BACKEND_DEVICE_TYPE_GPU,
                    "llama.cpp cannot see " + gpu + ". Check the CUDA build and visible devices.");
            mp.devices = devices;
            mp.split_mode = LLAMA_SPLIT_MODE_NONE;
            mp.main_gpu = 0; // index in the single-device list above
            mp.n_gpu_layers = -1;
            mp.no_host = true;
            mp.lazy_mode = LLAMA_LAZY_MODE_OFF;
            placements[0] = {".*", ggml_backend_dev_buffer_type(devices[0])};
            mp.tensor_buft_overrides = placements;
        } else if (mp.n_gpu_layers == 0) {
            mp.devices = devices; // empty list forces CPU
        }

        const auto path = config.at("model").get<std::string>();
        const int64_t offset = config.at("offset").get<int64_t>();
        if (offset == 0) {
            model.reset(llama_model_load_from_file(path.c_str(), mp));
        } else {
            file.reset(std::fopen(path.c_str(), "rb"));
            require(file && offset > 0 && offset % 32 == 0 && fseeko(file.get(), offset, SEEK_SET) == 0,
                    "Cannot open aligned embedded Gemma GGUF");
            model.reset(llama_model_load_from_file_ptr(file.get(), mp));
        }
        require(bool(model), "llama.cpp could not load the Gemma model");
        char arch[64]{};
        require(llama_model_meta_val_str(model.get(), "general.architecture", arch, sizeof(arch)) > 0 &&
                std::string(arch) == "gemma4", "Expected a Gemma 4 decoder");
        auto cp = llama_context_default_params();
        cp.n_ctx = size;
        cp.n_batch = cp.n_ubatch = std::min(size, 512);
        cp.n_threads = cp.n_threads_batch = threads;
        cp.offload_kqv = mp.n_gpu_layers != 0;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        ctx.reset(llama_init_from_model(model.get(), cp));
        require(bool(ctx), "llama.cpp could not allocate the context");
        Json buffers = Json::object();
        for (const auto & [buft, bytes] : llama_get_memory_breakdown(ctx.get())) {
            if (!bytes.model && !bytes.context) continue;
            const std::string name = ggml_backend_buft_name(buft);
            if (devices[0]) {
                require(!ggml_backend_buft_is_host(buft) && ggml_backend_buft_get_device(buft) == devices[0],
                        "Full GPU mode rejected Gemma weights or KV cache on " + name);
            }
            buffers[name] = Json::object({{"weights", bytes.model}, {"kv", bytes.context}});
        }
        require(!buffers.empty(), "llama.cpp did not report model placement");
        status["gemma_bytes"] = buffers;

        auto params = mtmd_context_params_default();
        params.device = devices[0];
        if (mp.n_gpu_layers && !params.device) {
            params.device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
            if (!params.device) params.device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
        }
        params.use_gpu = params.device != nullptr;
        params.n_threads = threads;
        params.warmup = false;
        Projector projector;
        media.reset(mtmd_init_from_file(projector.path(config).c_str(), model.get(), params));
        require(media && mtmd_support_vision(media.get()) && !mtmd_support_audio(media.get()),
                "Expected a vision-only Gemma 4 projector");
        status["mmproj"] = params.device ? ggml_backend_dev_name(params.device) : "CPU";
        status["gemma_audio"] = false;
        templates = common_chat_templates_init(model.get(), "");
#ifdef OMNIRICE_HAVE_SPEECH
        speech = std::make_unique<SpeechRuntime>(path, threads, config.value("voice_ref", ""));
        status["irodori"] = "ok";
        status["irodori_device"] = speech->device;
        status["irodori_device_description"] = speech->device_description;
        status["irodori_custom_voice"] = !config.value("voice_ref", "").empty();
#else
        status["irodori"] = "not-built";
#endif
#ifdef OMNIRICE_HAVE_SENSEVOICE
        sensevoice = std::make_unique<SenseVoiceRuntime>(path, threads);
        status["sensevoice"] = "ok";
        status["sensevoice_device"] = "CUDA0";
        status["sensevoice_vad"] = "ok";
#else
        status["sensevoice"] = "not-built";
#endif
        status["status"] = "ok";
    }

    Json chat(const Json & body) {
        const int limit = body.at("max_tokens").get<int>();
        const float temp = body.at("temperature").get<float>();
        const float top_p = body.value("top_p", 0.95f);
        const auto seed = body.value("seed", LLAMA_DEFAULT_SEED);
        const auto * vocab = llama_model_get_vocab(model.get());
        require(limit > 0 && temp >= 0 && std::isfinite(temp) && top_p > 0 && top_p <= 1,
                "Invalid max_tokens, temperature or top_p");
        common_chat_templates_inputs input;
        input.enable_thinking = false;
        if (body.contains("tools")) input.tools = common_chat_tools_parse_oaicompat(body.at("tools"));
        if (body.contains("tool_choice"))
            input.tool_choice = common_chat_tool_choice_parse_oaicompat(body.at("tool_choice"), input.tools);
        std::vector<mtmd::bitmap_ptr> bitmaps;
        const std::string marker = mtmd_default_marker();
        for (const auto & item : body.at("messages")) {
            common_chat_msg message;
            message.role = item.at("role").get<std::string>();
            require(message.role == "user" || message.role == "system" || message.role == "assistant" || message.role == "tool",
                    "Unsupported message role");
            if (item.contains("tool_calls")) {
                auto parsed = common_chat_msgs_parse_oaicompat(Json::array({item}));
                message.tool_calls = std::move(parsed.at(0).tool_calls);
            }
            message.tool_call_id = item.value("tool_call_id", "");
            message.tool_name = item.value("name", "");
            const auto & content = item.at("content");
            if (content.is_null()) {
                require(!message.tool_calls.empty(), "Null content requires a tool call");
            } else if (content.is_string()) {
                message.content = content.get<std::string>();
            } else {
                require(content.is_array() && !content.empty(), "Expected text or a non-empty content array");
                for (const auto & piece : content) {
                    auto type = piece.at("type").get<std::string>();
                    if (type == "text") {
                        message.content_parts.push_back({"text", piece.at("text").get<std::string>(), ""});
                        continue;
                    }
                    require(type == "image_url", "Expected text or image_url");
                    auto url = piece.at("image_url").at("url").get<std::string>();
                    auto pos = url.find(";base64,");
                    require(url.rfind("data:image/", 0) == 0 && pos != std::string::npos,
                            "Use a base64 image data URL");
                    const std::string raw = base64::decode(url.substr(pos + 8));
                    require(!raw.empty(), "Empty media input");
                    auto decoded = mtmd_helper_bitmap_init_from_buf(media.get(),
                        reinterpret_cast<const unsigned char *>(raw.data()), raw.size(), false,
                        mtmd_helper_init_opt_default());
                    mtmd_helper::video_ptr video(decoded.video_ctx);
                    bitmaps.emplace_back(decoded.bitmap);
                    require(bitmaps.back() && !video && !mtmd_bitmap_is_audio(bitmaps.back().get()),
                            "Could not decode the image");
                    message.content_parts.push_back({"media_marker", marker, ""});
                }
            }
            input.messages.push_back(std::move(message));
        }
        require(!input.messages.empty(), "No messages");
        common_chat_session session(templates.get(), vocab, input);
        auto & prompt = session.prompt().parts;
        // Parse control tokens only in text supplied by the template.
        std::vector<mtmd_input_text> texts(prompt.size());
        std::vector<mtmd_input_part> parts;
        size_t index = 0;
        for (size_t i = 0; i < prompt.size(); ++i) {
            const auto & p = prompt[i];
            if (p.is_media()) {
                for (size_t pos = 0; pos < p.text.size(); pos += marker.size()) {
                    require(index < bitmaps.size() && p.text.compare(pos, marker.size(), marker) == 0,
                            "Invalid media marker in rendered chat template");
                    parts.push_back({nullptr, bitmaps[index++].get()});
                }
            } else if (!p.text.empty()) {
                texts[i] = {p.text.data(), p.text.size(), false, !p.is_input()};
                parts.push_back({&texts[i], nullptr});
            }
        }
        require(index == bitmaps.size(), "Chat template dropped media input");
        std::vector<const mtmd_input_part *> ptrs;
        for (const auto & part : parts) ptrs.push_back(&part);
        mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
        require(mtmd_tokenize_from_parts(media.get(), chunks.get(), ptrs.data(), ptrs.size(), true) == 0,
                "Unable to tokenize multimodal chat");
        const auto n_prompt = mtmd_helper_get_n_tokens(chunks.get());
        require(n_prompt > 0 && n_prompt + limit <= llama_n_ctx(ctx.get()),
                "Prompt plus max_tokens exceeds --ctx-size");

        llama_memory_clear(llama_get_memory(ctx.get()), false);
        llama_pos position = 0;
        require(mtmd_helper_eval_chunks(media.get(), ctx.get(), chunks.get(), 0, 0, llama_n_batch(ctx.get()),
                                        true, &position) == 0, "Gemma prefill failed");
        llama_sampler_ptr sampler(llama_sampler_chain_init(llama_sampler_chain_default_params()));
        if (temp == 0) {
            llama_sampler_chain_add(sampler.get(), llama_sampler_init_greedy());
        } else {
            llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_p(top_p, 1));
            llama_sampler_chain_add(sampler.get(), llama_sampler_init_temp(temp));
            llama_sampler_chain_add(sampler.get(), llama_sampler_init_dist(seed));
        }
        llama_batch_ext_ptr batch(llama_batch_ext_init(ctx.get()));
        require(bool(batch), "Cannot allocate a generation batch");
        common_chat_input answer;
        int count = 0;
        while (count < limit) {
            const auto token = llama_sampler_sample(sampler.get(), ctx.get(), -1);
            if (llama_vocab_is_eog(vocab, token)) break;
            answer.append(common_token_to_piece(vocab, token, true), token);
            if (++count == limit) break;
            llama_batch_ext_clear(batch.get());
            auto i = llama_batch_ext_add_token(batch.get(), 0, token);
            require(i >= 0 && llama_batch_ext_set_pos(batch.get(), i, &position), "Invalid generation position");
            llama_batch_ext_set_output_logits(batch.get(), i, true);
            require(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "Gemma decode failed");
            ++position;
        }
        const auto & result = session.finish(answer);
        return Json::object({{"text", result.content}, {"tool_calls", result.to_json_oaicompat().value("tool_calls", Json::array())}, {"prompt_tokens", n_prompt},
                             {"completion_tokens", count}, {"finish_reason", count == limit ? "length" : "stop"}});
    }
};

void send_line(const Json & value) {
    std::cout << value.dump_safe() << std::endl;
}
} // namespace

int main(int argc, char ** argv) {
    std::string bundle, prompt, device, voice_ref;
    bool worker = false, inspect = false;
    int threads = 4, ctx_size = 8192, gpu_layers = 0, max_tokens = 160;
    auto usage = [] { std::cerr << "Usage: omnirice -m BUNDLE -p PROMPT [--device CUDA0] [--voice-ref WAV] [-ngl N] [-c N] [-n N] [-t N]\n       omnirice --worker -m BUNDLE [--device CUDA0] [--voice-ref WAV] [-ngl N] [-c N] [-t N]\n       omnirice --inspect -m BUNDLE\n"; };
    try {
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") { usage(); return 0; }
            if (arg == "--worker") { worker = true; continue; }
            if (arg == "--inspect") { inspect = true; continue; }
            require(i + 1 < argc, "Missing value for " + arg);
            std::string value = argv[++i];
            if (arg == "-m" || arg == "--model") bundle = value;
            else if (arg == "-p" || arg == "--prompt") prompt = value;
            else if (arg == "--device") device = value;
            else if (arg == "--voice-ref") voice_ref = value;
            else if (arg == "-ngl") gpu_layers = std::stoi(value);
            else if (arg == "-c") ctx_size = std::stoi(value);
            else if (arg == "-n") max_tokens = std::stoi(value);
            else if (arg == "-t") threads = std::stoi(value);
            else throw std::runtime_error("Unknown option: " + arg);
        }
        require(!bundle.empty() && (worker || inspect || !prompt.empty()), "A bundle and prompt are required; see --help");
        gguf_init_params gp{true, nullptr};
        std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_from_file(bundle.c_str(), gp), gguf_free);
        require(bool(gguf), "Unable to open GGUF bundle");
        auto key = gguf_find_key(gguf.get(), "general.architecture");
        require(key >= 0, "Missing bundle architecture");
        const std::string architecture = gguf_get_val_str(gguf.get(), key);
        require(architecture == "omnirice" || architecture == "gemma4-irodori", "Expected an OmniRice bundle");
        if (inspect) {
            int sensevoice = 0, irodori = 0;
            for (int64_t i = 0; i < gguf_get_n_tensors(gguf.get()); ++i) {
                const std::string name = gguf_get_tensor_name(gguf.get(), i);
                if (name.rfind("sensevoice.", 0) == 0) ++sensevoice;
                if (name.rfind("irodori.", 0) == 0) ++irodori;
            }
            Json assets = Json::object();
            for (const char * name : {"gemma.gguf", "mmproj.gguf", "listener.json", "voice.json", "voice-tokenizer.json", "aiva.wav", "soul.md"})
                assets[name] = gguf_find_tensor(gguf.get(), (std::string("assets.") + name).c_str()) >= 0;
            send_line(Json::object({{"architecture", architecture}, {"sensevoice_tensors", sensevoice},
                                    {"irodori_tensors", irodori}, {"assets", assets}}));
            return 0;
        }
        auto region = [&](const char * name) {
            auto id = gguf_find_tensor(gguf.get(), name);
            require(id >= 0 && gguf_get_tensor_type(gguf.get(), id) == GGML_TYPE_I8, std::string("Missing byte asset: ") + name);
            return std::pair<size_t, size_t>{gguf_get_data_offset(gguf.get()) + gguf_get_tensor_offset(gguf.get(), id), gguf_get_tensor_size(gguf.get(), id)};
        };
        const auto decoder = region("assets.gemma.gguf");
        const auto projector = region("assets.mmproj.gguf");
        llama_log_set(logger, nullptr);
        mtmd_helper_log_set(logger, nullptr);
        ggml_backend_load_all_from_path(OMNIRICE_LLAMA_LIBRARY_DIR);
        llama_backend_init();
        {
            Engine engine(Json::object({{"model", bundle}, {"bundle", bundle}, {"offset", decoder.first},
                {"mmproj_offset", projector.first}, {"mmproj_length", projector.second},
                {"threads", threads}, {"ctx_size", ctx_size}, {"gpu_layers", gpu_layers},
                {"device", device}, {"voice_ref", voice_ref}}));
            if (worker) {
                std::string line;
                while (std::getline(std::cin, line)) {
                    try {
                        const auto request = Json::parse(line);
                        if (request.value("op", "") == "health") {
                            send_line(engine.status);
                            continue;
                        }
                        if (request.value("op", "") == "tts") {
#ifdef OMNIRICE_HAVE_SPEECH
                            send_line(engine.speech->synthesize(request.at("text").get<std::string>(), request.value("voice", "bundled"), request.value("stream", false)));
#else
                            throw std::runtime_error("OmniRice was built without speech.cpp support");
#endif
                            continue;
                        }
                        if (request.value("op", "") == "asr") {
#ifdef OMNIRICE_HAVE_SENSEVOICE
                            const auto wav = base64::decode(request.at("audio").get<std::string>());
                            send_line(engine.sensevoice->transcribe(wav, request.value("language", "auto")));
#else
                            throw std::runtime_error("OmniRice was built without SenseVoice support");
#endif
                            continue;
                        }
                        auto reply = engine.chat(request);
                        send_line(Json::object({{"choices", Json::array({Json::object({
                            {"message", Json::object({{"role", "assistant"},
                                {"content", reply.at("text")},
                                {"tool_calls", reply.at("tool_calls")}})}})})}}));
                    } catch (const std::exception & e) {
                        send_line(Json::object({{"error", e.what()}}));
                    }
                }
            } else {
                auto reply = engine.chat(Json::object({{"messages", Json::array({Json::object({{"role", "user"}, {"content", prompt}})})},
                    {"max_tokens", max_tokens}, {"temperature", 0.3}, {"top_p", 0.95}}));
                std::cout << reply.at("text").get<std::string>() << std::endl;
            }
        }
        llama_backend_free();
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "omnirice: " << e.what() << std::endl;
        return 1;
    }
}
