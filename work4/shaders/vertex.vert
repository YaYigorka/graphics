#version 450
layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;
layout(location = 0) out vec3 worldPosition;
layout(location = 1) out vec3 worldNormal;
layout(location = 2) out vec2 uv;
layout(location = 3) out vec4 lightPosition;
layout(std140, set = 0, binding = 0) uniform Scene {
    mat4 viewProjection;
    mat4 lightViewProjection;
    vec4 cameraPosition;
    vec4 lightDirection;
    vec4 lightColor;
    vec4 ambientColor;
    vec4 shadowSettings;
} scene;
layout(std140, set = 0, binding = 1) uniform Model {
    mat4 transform;
    vec4 specularColor;
} model;
void main() {
    vec4 position = model.transform * vec4(inPosition, 1.0);
    worldPosition = position.xyz;
    worldNormal = mat3(model.transform) * inNormal;
    uv = inUV;
    lightPosition = scene.lightViewProjection * position;
    gl_Position = scene.viewProjection * position;
}
