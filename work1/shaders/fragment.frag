#version 450

layout(location = 0) out vec4 outColor;

const vec3 faceColors[12] = vec3[](
    vec3(0.90, 0.30, 0.30),
    vec3(0.95, 0.60, 0.25),
    vec3(0.95, 0.82, 0.35),
    vec3(0.55, 0.78, 0.35),
    vec3(0.25, 0.72, 0.55),
    vec3(0.25, 0.75, 0.80),
    vec3(0.30, 0.55, 0.90),
    vec3(0.45, 0.40, 0.85),
    vec3(0.68, 0.40, 0.85),
    vec3(0.85, 0.40, 0.68),
    vec3(0.85, 0.65, 0.55),
    vec3(0.55, 0.65, 0.85)
);

void main() {
    int faceIndex = gl_PrimitiveID / 3;
    outColor = vec4(faceColors[faceIndex], 1.0);
}
