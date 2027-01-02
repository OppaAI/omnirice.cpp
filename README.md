# OmniRice.cpp

[![OmniRice demo video](https://img.youtube.com/vi/JI9FKbH8m30/maxresdefault.jpg)](https://www.youtube.com/watch?v=JI9FKbH8m30)

▶ **Demo video (11 min):** [OmniRice 0.1 — Ears, Brain and Mouth in One GGUF File](https://www.youtube.com/watch?v=JI9FKbH8m30)  
Japanese + English voice conversation, live tool call, running locally through [Omni-Demo](https://github.com/OppaAI/Omni-Demo) on this runtime. Model: [OppaAI/OmniRice-0.1-E4B-GGUF](https://huggingface.co/OppaAI/OmniRice-0.1-E4B-GGUF).

A small native C++ runtime for the OmniRice E4B GGUF bundle. It loads the
Gemma 4 decoder, vision projector, SenseVoice recognizer, and Irodori-TTS
model and bundled voice from the bundle and provides
single-prompt and persistent JSON Lines inference modes. The persistent worker
accepts chat messages, optional images, and tool schemas; it returns a
chat-completion-shaped JSON response for a parent application to handle. Its
worker protocol also provides in-process speech recognition and synthesis.

The runtime is written in C++17 and has no Python runtime dependency. It links
against shared libraries from a matching llama.cpp build. The worker is used by
the local [Omni-Demo](https://github.com/OppaAI/Omni-Demo) project for assistant inference.

## Requirements

- Linux, a C++17 compiler, and CMake 3.18 or later.
- A llama.cpp checkout and shared-library build compatible with commit
  `43f93ee8f1614e5d9b8af3ffa3be8af5c21d8100`.
- The speech.cpp v4 shared library and SenseVoice.cpp source checkout for the
  worker's optional speech operations.
- An OmniRice `omnirice` or legacy `gemma4-irodori` GGUF bundle. Model weights are distributed
  separately from this source repository.

Use the same llama.cpp revision for headers and shared libraries. The build
uses llama.cpp's internal `common` and `mtmd` APIs, which may change between
revisions.

## Build

```sh
cmake -S . -B build \
  -DLLAMA_CPP_DIR=/path/to/llama.cpp \
  -DLLAMA_BUILD_DIR=/path/to/llama.cpp/build \
  -DSPEECH_CPP_DIR=/path/to/speech-runtime \
  -DSPEECH_CPP_LIBRARY=/path/to/libspeech.so.4 \
  -DSENSEVOICE_CPP_DIR=/path/to/SenseVoice.cpp \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build -j
```

By default, CMake looks for shared libraries in
`$LLAMA_BUILD_DIR/bin`. Set `LLAMA_LIBRARY_DIR` to use a different directory.
The executable records this directory as its runtime search path. When moving
the executable, provide compatible shared libraries and configure
`LD_LIBRARY_PATH`. CUDA inference requires a CUDA-enabled llama.cpp build and
compatible drivers. Set `CMAKE_CUDA_ARCHITECTURES=86` for RTX 3060 cards. The embedded projector currently uses Linux
`memfd_create`.

## Command-line inference

```sh
./build/omnirice -m /path/to/omnirice.gguf -p 'Hello!' -ngl 0
./build/omnirice -m /path/to/omnirice.gguf -p 'Hello!' --device CUDA0
```

The command-line interface accepts text prompts. `-n` sets the output token
limit, `-c` sets the context size, and `-t` sets the thread count. `-ngl N`
controls layer offload when no explicit device is selected. `--device CUDA0`
places the decoder, KV cache, and projector on the named GPU, so they must fit
in its memory.

## Persistent worker

Start one worker process for a bundle and send one JSON object per line on
standard input. The model loads once and remains resident until the input
stream closes. Each request uses the chat fields `messages`, `max_tokens`,
`temperature`, and `top_p`; it may also include OpenAI-compatible `tools` and
`tool_choice`. User image content is accepted as a base64 `image_url` data URL.
The worker returns one JSON line containing a `choices[0].message` object.
Tool calls are returned to the parent; the worker does not execute tools.

```sh
./build/omnirice --worker -m /path/to/omnirice.gguf -ngl 0 -c 8192 -t 4
# Optionally register a reference WAV as the `custom` voice:
./build/omnirice --worker -m /path/to/omnirice.gguf --device CUDA0 \
  --voice-ref /path/to/reference.wav
```

The parent application owns conversation policy, tool execution, and any HTTP
interface. When built with speech.cpp and SenseVoice.cpp, the worker accepts
`{"op":"asr","audio":"<base64 mono PCM WAV at 16 kHz>","language":"auto"}`
and returns raw SenseVoice output in `raw`. Synthesis accepts
`{"op":"tts","text":"...","voice":"bundled"}` and returns base64 WAV
audio in `audio`. Both operations use weights embedded in the same GGUF.
Pass `--voice-ref WAV` at startup to add a WAV reference as the `custom`
Irodori voice. Select it with `{"op":"tts","text":"...","voice":"custom"}`.
The model runtime names the embedded reference `bundled`; demo persona names
stay in the application layer.

BF16 Irodori weights are converted to F32 in an anonymous in-memory file when
loading the native speech backend. This keeps the bundle smaller on disk but
does not reduce the backend's F32 weight memory requirements.

## Model variants

OmniRice 0.1 E4B bundles are available as IQ4_XS, Q4_K_M, and Q6_K GGUF
exports (only the Gemma brain quantization differs; Irodori weights are BF16). Use the model card for the exact files, quantization details, and
download instructions:
[OppaAI/OmniRice-0.1-E4B-GGUF](https://huggingface.co/OppaAI/OmniRice-0.1-E4B-GGUF).

## Credits and licensing

- **OppaAI** — OmniRice model packaging, this runtime, and integration work.
- **Google DeepMind** — Gemma 4 base model and model architecture.
- **ggml-org** — llama.cpp inference runtime and multimodal support.
- **lovemefan and FunAudioLLM/Alibaba** — SenseVoice.cpp and the SenseVoice
  model used for speech recognition.
- **Aratako** — Irodori-TTS and the Semantic-DACVAE codec used for speech
  synthesis.
- **nyosegawa** — speech.cpp, the native Irodori runtime.

The C++ source in this repository is licensed under the Apache License 2.0;
see [LICENSE](LICENSE). Gemma 4 is also released under Apache 2.0. Model
weights remain separate artifacts; see the model card for the source model,
conversion details, and applicable notices.

## Citation

If you use OmniRice.cpp, please cite it:

```bibtex
@misc{oppaai2026omniricecpp,
  title  = {OmniRice.cpp: Native Runtime for OmniRice Speech-to-Speech GGUF},
  author = {OppaAI},
  year   = {2026},
  url    = {https://github.com/OppaAI/omnirice.cpp}
}
```
