cmake_minimum_required(VERSION 3.18)
project(OmniRice LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(LLAMA_CPP_DIR "" CACHE PATH "Path to compatible llama.cpp source")
set(LLAMA_BUILD_DIR "${LLAMA_CPP_DIR}/build" CACHE PATH "Path to llama.cpp build")
set(LLAMA_LIBRARY_DIR "${LLAMA_BUILD_DIR}/bin" CACHE PATH "Path to llama.cpp shared libraries")
set(SPEECH_CPP_DIR "" CACHE PATH "Path to speech.cpp with the v4 C API")
set(SPEECH_CPP_LIBRARY "" CACHE FILEPATH "Path to libspeech.so")
set(SENSEVOICE_CPP_DIR "" CACHE PATH "Path to SenseVoice.cpp source")
if(NOT EXISTS "${LLAMA_CPP_DIR}/common/chat.h")
  message(FATAL_ERROR "Set LLAMA_CPP_DIR to the compatible llama.cpp source checkout")
endif()
add_executable(omnirice src/omnirice.cpp src/irodori_bundle.cpp src/sensevoice_bundle.cpp)
target_include_directories(omnirice PRIVATE "${LLAMA_CPP_DIR}/include" "${LLAMA_CPP_DIR}/ggml/include" "${LLAMA_CPP_DIR}/tools/mtmd" "${LLAMA_CPP_DIR}/common" "${LLAMA_CPP_DIR}/src" "${LLAMA_CPP_DIR}/vendor")
target_link_directories(omnirice PRIVATE "${LLAMA_LIBRARY_DIR}")
target_link_libraries(omnirice PRIVATE "${LLAMA_LIBRARY_DIR}/libllama-common.so"
  "${LLAMA_LIBRARY_DIR}/libmtmd.so" "${LLAMA_LIBRARY_DIR}/libllama.so"
  "${LLAMA_LIBRARY_DIR}/libggml.so" "${LLAMA_LIBRARY_DIR}/libggml-base.so")
target_compile_definitions(omnirice PRIVATE OMNIRICE_LLAMA_LIBRARY_DIR="${LLAMA_LIBRARY_DIR}")
if(SPEECH_CPP_DIR AND SPEECH_CPP_LIBRARY)
  target_include_directories(omnirice PRIVATE "${SPEECH_CPP_DIR}")
  target_link_libraries(omnirice PRIVATE "${SPEECH_CPP_LIBRARY}")
  set_property(TARGET omnirice APPEND PROPERTY BUILD_RPATH "${SPEECH_CPP_DIR}")
  target_compile_definitions(omnirice PRIVATE OMNIRICE_HAVE_SPEECH=1)
endif()
if(SENSEVOICE_CPP_DIR)
  set(SENSEVOICE_C_SRC_DIR "${SENSEVOICE_CPP_DIR}/sense-voice/csrc")
  add_library(sense-voice-core STATIC
    "${SENSEVOICE_C_SRC_DIR}/common.cc"
    "${SENSEVOICE_C_SRC_DIR}/sense-voice-frontend.cc"
    "${SENSEVOICE_C_SRC_DIR}/fftsg.cc"
    "${SENSEVOICE_C_SRC_DIR}/sense-voice-encoder.cc"
    "${SENSEVOICE_C_SRC_DIR}/sense-voice-decoder.cc"
    "${SENSEVOICE_C_SRC_DIR}/sense-voice.cc"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/silero_vad.cpp")
  target_include_directories(sense-voice-core PUBLIC
    "${SENSEVOICE_C_SRC_DIR}" "${LLAMA_CPP_DIR}/ggml/include")
  target_link_libraries(sense-voice-core PRIVATE
    "${LLAMA_LIBRARY_DIR}/libggml.so" "${LLAMA_LIBRARY_DIR}/libggml-base.so")
  set_target_properties(sense-voice-core PROPERTIES POSITION_INDEPENDENT_CODE ON)
  add_library(omnirice-sensevoice SHARED src/sensevoice_runtime.cpp)
  target_include_directories(omnirice-sensevoice PRIVATE "${SENSEVOICE_C_SRC_DIR}")
  target_link_libraries(omnirice-sensevoice PRIVATE sense-voice-core
    "${LLAMA_LIBRARY_DIR}/libggml.so" "${LLAMA_LIBRARY_DIR}/libggml-base.so")
  target_compile_definitions(omnirice-sensevoice PRIVATE OMNIRICE_SENSEVOICE_BACKEND_DIR="${LLAMA_LIBRARY_DIR}")
  set_target_properties(omnirice-sensevoice PROPERTIES BUILD_RPATH "${LLAMA_LIBRARY_DIR}")
  target_compile_definitions(omnirice PRIVATE OMNIRICE_SENSEVOICE_LIB="$<TARGET_FILE:omnirice-sensevoice>")
  target_compile_definitions(omnirice PRIVATE OMNIRICE_HAVE_SENSEVOICE=1)
  add_dependencies(omnirice omnirice-sensevoice)
endif()
set_target_properties(omnirice PROPERTIES BUILD_RPATH "${LLAMA_LIBRARY_DIR}")
