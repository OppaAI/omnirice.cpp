#pragma once

#include <string>

// Construct an anonymous speech.cpp model from the Irodori tensors in a bundle.
// The returned descriptor owns the model file and must stay open while in use.
int omnirice_irodori_file(const std::string & bundle);
