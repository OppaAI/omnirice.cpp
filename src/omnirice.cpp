// A persistent local worker for AIVA. Only the parent speaks HTTP or runs PyTorch.
// The first stdin line is trusted startup configuration. Subsequent lines are chat turns.
#include "llama-cpp.h"
#include "gguf.h"
#include "llama-ext.h"
#include "mtmd-helper.h"
#include "chat.h"
#include "base64.hpp"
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

struct Engine {
    File file{nullptr, std::fclose};
    ggml_backend_dev_t devices[2]{};
    llama_model_tensor_buft_override placements[2]{};
    llama_model_ptr model;
    llama_context_ptr ctx;
    mtmd::context_ptr media;
    common_chat_templates_ptr templates;
    Json status = Json::object();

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
    std::string bundle, prompt, device;
    bool worker = false, inspect = false;
    int threads = 4, ctx_size = 8192, gpu_layers = 0, max_tokens = 160;
    auto usage = [] { std::cerr << "Usage: omnirice -m BUNDLE -p PROMPT [--device CUDA0] [-ngl N] [-c N] [-n N] [-t N]\n       omnirice --worker -m BUNDLE [--device CUDA0] [-ngl N] [-c N] [-t N]\n       omnirice --inspect -m BUNDLE\n"; };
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
        require(key >= 0 && std::string(gguf_get_val_str(gguf.get(), key)) == "gemma4-irodori", "Expected an OmniRice gemma4-irodori bundle");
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
            send_line(Json::object({{"architecture", "gemma4-irodori"}, {"sensevoice_tensors", sensevoice},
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
        llama_backend_init();
        {
            Engine engine(Json::object({{"model", bundle}, {"bundle", bundle}, {"offset", decoder.first},
                {"mmproj_offset", projector.first}, {"mmproj_length", projector.second},
                {"threads", threads}, {"ctx_size", ctx_size}, {"gpu_layers", gpu_layers}, {"device", device}}));
            if (worker) {
                std::string line;
                while (std::getline(std::cin, line)) {
                    try {
                        const auto request = Json::parse(line);
                        if (request.value("op", "") == "health") {
                            send_line(Json::object({{"status", "ok"}}));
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
