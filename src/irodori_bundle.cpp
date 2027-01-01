#include "irodori_bundle.h"

#include "ggml.h"
#include "gguf.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/mman.h>
#include <sys/sendfile.h>
#include <unistd.h>

namespace {
using json = nlohmann::json;
using Gguf = std::unique_ptr<gguf_context, decltype(&gguf_free)>;
using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using File = std::unique_ptr<FILE, decltype(&std::fclose)>;

void check(bool condition, const std::string & message) {
    if (!condition) throw std::runtime_error(message);
}

std::string asset(FILE * file, const gguf_context * source, const char * name) {
    const auto id = gguf_find_tensor(source, name);
    check(id >= 0 && gguf_get_tensor_type(source, id) == GGML_TYPE_I8, std::string("Missing asset ") + name);
    const size_t size = gguf_get_tensor_size(source, id);
    check(size <= 64 * 1024 * 1024, std::string("Asset too large: ") + name);
    std::string value(size, '\0');
    const auto offset = gguf_get_data_offset(source) + gguf_get_tensor_offset(source, id);
    check(fseeko(file, offset, SEEK_SET) == 0 && std::fread(value.data(), 1, size, file) == size,
          std::string("Cannot read asset ") + name);
    return value;
}

void set_metadata(gguf_context * target, const json & config) {
    gguf_set_val_str(target, "general.architecture", "irodori-tts");
    gguf_set_val_str(target, "general.name", "OmniRice Irodori");
    gguf_set_val_str(target, "general.organization", "Aratako");
    gguf_set_val_str(target, "general.basename", "Irodori-TTS");
    gguf_set_val_str(target, "general.size_label", "1.3B");
    gguf_set_val_str(target, "general.version", "v5");
    gguf_set_val_str(target, "general.license", "MIT");
    gguf_set_val_str(target, "general.source.url", "https://huggingface.co/Aratako/Irodori-TTS-v5-Small/tree/c3d7e80b0a139367c55c366b1b66106fed10ba06");
    gguf_set_val_str(target, "general.source.repo_url", "https://huggingface.co/Aratako/Irodori-TTS-v5-Small");
    gguf_set_val_u32(target, "general.file_type", 0);
    gguf_set_val_u32(target, "general.quantization_version", 2);
    const char * languages[] = {"ja"};
    gguf_set_arr_str(target, "general.languages", languages, 1);
    gguf_set_val_str(target, "speech.requires", "0.15.0");
    gguf_set_val_str(target, "speech.task", "synthesis");
    gguf_set_val_str(target, "speech.language_use", "checked");
    for (auto it = config.begin(); it != config.end(); ++it) {
        const std::string key = it.key().rfind("speech.", 0) == 0 ? it.key() : "irodori-tts." + it.key();
        const auto & value = it.value();
        if (value.is_boolean()) gguf_set_val_bool(target, key.c_str(), value.get<bool>());
        else if (value.is_number_integer()) gguf_set_val_u32(target, key.c_str(), value.get<uint32_t>());
        else if (value.is_number_float()) gguf_set_val_f32(target, key.c_str(), value.get<float>());
        else if (value.is_string()) gguf_set_val_str(target, key.c_str(), value.get<std::string>().c_str());
        else if (value.is_array()) {
            const auto values = value.get<std::vector<int32_t>>();
            gguf_set_arr_data(target, key.c_str(), GGUF_TYPE_INT32, values.data(), values.size());
        } else throw std::runtime_error("Unsupported Irodori metadata: " + key);
    }
    gguf_set_val_bool(target, "irodori-tts.prefix_condition", false);
}

void set_tokenizer(gguf_context * target, const json & tokenizer) {
    const auto & model = tokenizer.at("model");
    check(model.at("type") == "Unigram", "Unsupported Irodori tokenizer");
    std::vector<std::string> tokens;
    std::vector<double> scores;
    for (const auto & item : model.at("vocab")) {
        tokens.push_back(item.at(0).get<std::string>());
        scores.push_back(item.at(1).get<double>());
    }
    auto added = tokenizer.at("added_tokens").get<std::vector<json>>();
    std::sort(added.begin(), added.end(), [](const json & a, const json & b) { return a.at("id").get<int>() < b.at("id").get<int>(); });
    for (const auto & item : added) {
        const auto id = item.at("id").get<size_t>();
        const auto content = item.at("content").get<std::string>();
        check(id <= tokens.size(), "Invalid Irodori tokenizer ids");
        if (id == tokens.size()) tokens.push_back(content);
        else check(tokens[id] == content, "Inconsistent Irodori tokenizer token");
    }
    std::vector<const char *> pointers;
    for (const auto & token : tokens) pointers.push_back(token.c_str());
    gguf_set_arr_str(target, "irodori-tts.tokenizer.tokens", pointers.data(), pointers.size());
    gguf_set_arr_data(target, "irodori-tts.tokenizer.scores", GGUF_TYPE_FLOAT64, scores.data(), scores.size());
}
}

int omnirice_irodori_file(const std::string & bundle) {
    ggml_context * raw = nullptr;
    Gguf source(gguf_init_from_file(bundle.c_str(), {true, &raw}), gguf_free);
    Context source_tensors(raw, ggml_free);
    check(bool(source) && bool(source_tensors), "Cannot read OmniRice bundle");
    File input(std::fopen(bundle.c_str(), "rb"), std::fclose);
    check(bool(input), "Cannot open OmniRice bundle");
    const auto config = json::parse(asset(input.get(), source.get(), "assets.voice.json"));
    const auto tokenizer = json::parse(asset(input.get(), source.get(), "assets.voice-tokenizer.json"));
    Gguf target(gguf_init_empty(), gguf_free);
    check(bool(target), "Cannot create Irodori model metadata");
    set_metadata(target.get(), config);
    set_tokenizer(target.get(), tokenizer);
    Context tensors(ggml_init({ggml_tensor_overhead() * static_cast<size_t>(gguf_get_n_tensors(source.get())), nullptr, true}), ggml_free);
    check(bool(tensors), "Cannot allocate Irodori tensor metadata");
    std::vector<int64_t> indices;
    for (int64_t i = 0; i < gguf_get_n_tensors(source.get()); ++i) {
        const std::string name = gguf_get_tensor_name(source.get(), i);
        const std::string prefix = "irodori.";
        if (name.rfind(prefix, 0) != 0) continue;
        const auto component_end = name.find('.', prefix.size());
        check(component_end != std::string::npos, "Invalid Irodori tensor name");
        auto * original = ggml_get_tensor(source_tensors.get(), name.c_str());
        check(original != nullptr, "Missing Irodori tensor metadata");
        const auto output_name = name.substr(component_end + 1);
        const bool transpose = output_name.rfind("codec.", 0) == 0 &&
                               output_name.size() >= 7 && output_name.compare(output_name.size() - 7, 7, ".weight") == 0 &&
                               (ggml_n_dims(original) == 3 || output_name == "codec.dec.conv_out.weight");
        const bool up = output_name.find(".up.weight") != std::string::npos;
        check(original->type == GGML_TYPE_F32 || original->type == GGML_TYPE_BF16,
              "Unsupported Irodori tensor type for " + name);
        const auto output_type = original->type == GGML_TYPE_BF16 ? GGML_TYPE_F32 : original->type;
        auto * copy = transpose
            ? ggml_new_tensor_3d(tensors.get(), output_type, up ? original->ne[2] : original->ne[1], up ? original->ne[1] : original->ne[2], original->ne[0])
            : ggml_new_tensor(tensors.get(), output_type, GGML_MAX_DIMS, original->ne);
        check(gguf_find_tensor(target.get(), output_name.c_str()) < 0, "Duplicate Irodori tensor " + output_name);
        ggml_set_name(copy, output_name.c_str());
        gguf_add_tensor(target.get(), copy);
        indices.push_back(i);
    }
    check(!indices.empty(), "No Irodori tensors in bundle");
    const int fd = memfd_create("omnirice-irodori", MFD_CLOEXEC);
    check(fd >= 0, "Cannot create anonymous Irodori model");
    try {
        File output(fdopen(dup(fd), "wb"), std::fclose);
        check(bool(output) && gguf_write_to_file_ptr(target.get(), output.get(), true), "Cannot write Irodori metadata");
        check(std::fflush(output.get()) == 0, "Cannot flush Irodori metadata");
        for (size_t j = 0; j < indices.size(); ++j) {
            const int64_t i = indices[j];
            const auto wanted = gguf_get_meta_size(target.get()) + gguf_get_tensor_offset(target.get(), j);
            check(fseeko(output.get(), wanted, SEEK_SET) == 0 && std::fflush(output.get()) == 0, "Cannot seek Irodori output");
            off_t offset = gguf_get_data_offset(source.get()) + gguf_get_tensor_offset(source.get(), i);
            size_t left = gguf_get_tensor_size(source.get(), i);
            const std::string source_name = gguf_get_tensor_name(source.get(), i);
            const auto * original = ggml_get_tensor(source_tensors.get(), source_name.c_str());
            const auto component_end = source_name.find('.', std::string("irodori.").size());
            const auto output_name = source_name.substr(component_end + 1);
            const bool transpose = output_name.rfind("codec.", 0) == 0 &&
                                   output_name.size() >= 7 && output_name.compare(output_name.size() - 7, 7, ".weight") == 0 &&
                                   (ggml_n_dims(original) == 3 || output_name == "codec.dec.conv_out.weight");
            if (transpose) {
                const size_t count = ggml_nelements(original);
                std::vector<float> source_data(count);
                std::vector<float> output_data(source_data.size());
                if (original->type == GGML_TYPE_BF16) {
                    std::vector<ggml_bf16_t> raw(count);
                    check(pread(fileno(input.get()), raw.data(), left, offset) == static_cast<ssize_t>(left), "Cannot read codec tensor");
                    ggml_bf16_to_fp32_row(raw.data(), source_data.data(), count);
                } else {
                    check(pread(fileno(input.get()), source_data.data(), left, offset) == static_cast<ssize_t>(left), "Cannot read codec tensor");
                }
                const size_t kernel = original->ne[0], input_channels = original->ne[1], output_channels = original->ne[2];
                const bool up = output_name.find(".up.weight") != std::string::npos;
                for (size_t k = 0; k < kernel; ++k)
                    for (size_t o = 0; o < output_channels; ++o)
                        for (size_t c = 0; c < input_channels; ++c)
                            output_data[up ? (k * input_channels + c) * output_channels + o
                                           : (k * output_channels + o) * input_channels + c] = source_data[(o * input_channels + c) * kernel + k];
                const size_t bytes = output_data.size() * sizeof(float);
                check(std::fwrite(output_data.data(), 1, bytes, output.get()) == bytes && std::fflush(output.get()) == 0, "Cannot write codec tensor");
                continue;
            }
            if (original->type == GGML_TYPE_BF16) {
                constexpr size_t chunk_elements = 1024 * 1024;
                std::vector<ggml_bf16_t> raw(chunk_elements);
                std::vector<float> converted(chunk_elements);
                while (left) {
                    const size_t bytes = std::min(left, chunk_elements * sizeof(ggml_bf16_t));
                    check(bytes % sizeof(ggml_bf16_t) == 0, "Invalid BF16 tensor size");
                    check(pread(fileno(input.get()), raw.data(), bytes, offset) == static_cast<ssize_t>(bytes), "Cannot read Irodori tensor");
                    const size_t count = bytes / sizeof(ggml_bf16_t);
                    ggml_bf16_to_fp32_row(raw.data(), converted.data(), count);
                    check(std::fwrite(converted.data(), sizeof(float), count, output.get()) == count, "Cannot write Irodori tensor");
                    offset += bytes;
                    left -= bytes;
                }
                check(std::fflush(output.get()) == 0, "Cannot flush Irodori tensor");
                continue;
            }
            while (left) {
                const auto written = sendfile(fileno(output.get()), fileno(input.get()), &offset, left);
                if (written < 0 && errno == EINTR) continue;
                check(written > 0, "Cannot copy Irodori tensor");
                left -= static_cast<size_t>(written);
            }
        }
        return fd;
    } catch (...) {
        close(fd);
        throw;
    }
}
