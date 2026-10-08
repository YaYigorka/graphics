#pragma once

#include "math.hpp"

#include <cstdint>
#include <vector>

namespace cg {

struct Vertex { Vec3 position; };

std::vector<Vertex> createVertices();
std::vector<uint32_t> createIndices(const std::vector<Vertex>& vertices);
std::vector<uint32_t> createEdgeIndices(const std::vector<Vertex>& vertices);

}
