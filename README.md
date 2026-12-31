# OmniRice.cpp

An experimental native C++ runtime for OmniRice bundles. The current command
loads the embedded Gemma decoder and vision projector from a
`gemma4-irodori` GGUF and runs a single **text** prompt. It does not depend on
`llm-playground` or Python at runtime. It still needs compatible llama.cpp
shared libraries. Image input, a server, tool calls, speech recognition and
Irodori speech synthesis are not exposed by this initial CLI.

## Build

Build llama.cpp with its common and mtmd shared libraries first. This code was
compiled against llama.cpp commit `43f93ee8f1614e5d9b8af3ffa3be8af5c21d8100`.
Use the same version for the headers and libraries; the common API is internal
and can change between revisions. The build must provide `libllama-common`,
`libmtmd`, `libllama`, `libggml` and `libggml-base` in its `bin` directory.

```sh
cmake -S . -B build \
  -DLLAMA_CPP_DIR=/path/to/llama.cpp \
  -DLLAMA_BUILD_DIR=/path/to/llama.cpp/build
cmake --build build -j
```

The executable records the selected library directory as a build-time runtime
search path. If moving it to another machine, provide compatible shared
libraries and set `LD_LIBRARY_PATH` accordingly. CUDA requires a CUDA-enabled
llama.cpp build and compatible drivers. The embedded projector currently uses
Linux `memfd_create`.

## Run

```sh
./build/omnirice -m /path/to/omnirice.gguf -p 'Hello!' -ngl 0
./build/omnirice -m /path/to/omnirice.gguf -p 'Hello!' --device CUDA0
```

`--device CUDA0` requires all decoder weights, KV cache and the projector to
fit on that GPU. `-ngl N` controls layer offload when no device is specified;
`-c`, `-n` and `-t` set context size, output token limit and thread count.
The model file is separate and is not included in this repository.

This is an early text inference implementation. It has been compiled and tested
with the OmniRice 0.1 E4B I1 Q4_K_M bundle on CPU. GPU inference has not yet
been verified.
