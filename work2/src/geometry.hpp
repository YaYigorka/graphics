#pragma once
#include "math.hpp"
#include <cstdint>
#include <vector>
namespace cg {
struct Vertex { Vec3 position; Vec3 normal; Vec3 color; };
struct Mesh { std::vector<Vertex> vertices; std::vector<uint32_t> indices; };
Mesh createDodecahedron();
}
