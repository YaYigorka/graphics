#pragma once
#include "math.hpp"
#include <cstdint>
#include <vector>
namespace cg {
struct Vec2 { float x, y; };
struct Vertex { Vec3 position; Vec3 normal; Vec2 uv; };
struct Mesh { std::vector<Vertex> vertices; std::vector<uint32_t> indices; };
Mesh createDodecahedron();
Mesh createFloor();
}
