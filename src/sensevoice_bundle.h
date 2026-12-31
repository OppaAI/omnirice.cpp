#pragma once

#include <string>

// Construct an anonymous SenseVoice GGUF from the model embedded in a bundle.
// The returned descriptor owns the model file and must stay open while in use.
int omnirice_sensevoice_file(const std::string & bundle);
