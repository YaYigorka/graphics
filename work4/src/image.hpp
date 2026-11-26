#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace cg {

struct ImageData {
    uint32_t width;
    uint32_t height;
    std::vector<unsigned char> pixels;
};

ImageData loadImage(const std::string& path);

}
