#include "sensevoice_bundle.h"

#include "ggml.h"
#include "gguf.h"
#include "nlohmann/json.hpp"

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
    check(id >= 0 && gguf_get_tensor_type(source, id) == GGML_TYPE_I8,
          std::string("Missing byte asset ") + name);
    const size_t size = gguf_get_tensor_size(source, id);
    check(size <= 64 * 1024 * 1024, std::string("Asset too large: ") + name);
    std::string value(size, '\0');
    const auto offset = gguf_get_data_offset(source) + gguf_get_tensor_offset(source, id);
    check(fseeko(file, offset, SEEK_SET) == 0 && std::fread(value.data(), 1, size, file) == size,
          std::string("Cannot read asset ") + name);
    return value;
}

void copy_array(gguf_context * out, const char * key, const json & values) {
    check(values.is_array(), std::string("Invalid SenseVoice metadata: ") + key);
    std::vector<const char *> strings;
    for (const auto & value : values) {
        check(value.is_string(), std::string("Invalid SenseVoice token: ") + key);
        strings.push_back(value.get_ref<const std::string &>().c_str());
    }
    gguf_set_arr_str(out, key, strings.data(), strings.size());
}

void set_metadata(gguf_context * out, const json & config) {
    gguf_set_val_str(out, "general.architecture", config.at("general.architecture").get<std::string>().c_str());
    gguf_set_val_u32(out, "general.file_type", 0);
    for (const char * key : {"encoder.output_size", "encoder.attention_heads", "encoder.linear_units",
                             "encoder.num_blocks", "encoder.tp_blocks"})
        gguf_set_val_i32(out, key, config.at(key).get<int32_t>());
    copy_array(out, "tokenizer.ggml.tokens", config.at("tokenizer.ggml.tokens"));
    gguf_set_val_i32(out, "tokenizer.vocab_size", static_cast<int32_t>(config.at("tokenizer.ggml.tokens").size()));
}
}

int omnirice_sensevoice_file(const std::string & bundle) {
    ggml_context * raw = nullptr;
    Gguf source(gguf_init_from_file(bundle.c_str(), {true, &raw}), gguf_free);
    Context source_tensors(raw, ggml_free);
    check(bool(source) && bool(source_tensors), "Cannot read OmniRice bundle");
    File input(std::fopen(bundle.c_str(), "rb"), std::fclose);
    check(bool(input), "Cannot open OmniRice bundle");
    const auto config = json::parse(asset(input.get(), source.get(), "assets.listener.json"));
    Gguf target(gguf_init_empty(), gguf_free);
    check(bool(target), "Cannot create SenseVoice model metadata");
    set_metadata(target.get(), config);
    Context tensors(ggml_init({ggml_tensor_overhead() * static_cast<size_t>(gguf_get_n_tensors(source.get())), nullptr, true}), ggml_free);
    check(bool(tensors), "Cannot allocate SenseVoice tensor metadata");
    std::vector<int64_t> indices;
    for (int64_t i = 0; i < gguf_get_n_tensors(source.get()); ++i) {
        const std::string name = gguf_get_tensor_name(source.get(), i);
        if (name.rfind("sensevoice.", 0) != 0) continue;
        const auto * original = ggml_get_tensor(source_tensors.get(), name.c_str());
        check(original != nullptr, "Missing SenseVoice tensor metadata: " + name);
        const auto output_name = name.substr(std::string("sensevoice.").size());
        auto * copy = ggml_dup_tensor(tensors.get(), original);
        ggml_set_name(copy, output_name.c_str());
        gguf_add_tensor(target.get(), copy);
        indices.push_back(i);
    }
    check(!indices.empty(), "No SenseVoice tensors in bundle");
    const int fd = memfd_create("omnirice-sensevoice", MFD_CLOEXEC);
    check(fd >= 0, "Cannot create anonymous SenseVoice model");
    try {
        File output(fdopen(dup(fd), "wb"), std::fclose);
        check(bool(output) && gguf_write_to_file_ptr(target.get(), output.get(), true), "Cannot write SenseVoice metadata");
        check(std::fflush(output.get()) == 0, "Cannot flush SenseVoice metadata");
        for (size_t j = 0; j < indices.size(); ++j) {
            const int64_t i = indices[j];
            check(fseeko(output.get(), gguf_get_meta_size(target.get()) + gguf_get_tensor_offset(target.get(), j), SEEK_SET) == 0 &&
                  std::fflush(output.get()) == 0, "Cannot seek SenseVoice output");
            off_t offset = gguf_get_data_offset(source.get()) + gguf_get_tensor_offset(source.get(), i);
            size_t left = gguf_get_tensor_size(source.get(), i);
            while (left) {
                const auto written = sendfile(fileno(output.get()), fileno(input.get()), &offset, left);
                if (written < 0 && errno == EINTR) continue;
                check(written > 0, "Cannot copy SenseVoice tensor");
                left -= static_cast<size_t>(written);
            }
        }
        return fd;
    } catch (...) {
        close(fd);
        throw;
    }
}
