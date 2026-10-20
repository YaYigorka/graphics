#version 450
layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec3 inColor;
layout(location = 0) out vec3 worldPosition;
layout(location = 1) out vec3 worldNormal;
layout(location = 2) flat out vec3 faceColor;
layout(std140, set = 0, binding = 0) uniform Scene {
    mat4 viewProjection;
    vec4 cameraPosition;
    vec4 lightDirection;
    vec4 lightColor;
    vec4 ambientColor;
    vec4 albedo;
    vec4 specularColor;
} scene;
void main() {
    // The model transform is identity: mesh coordinates are world coordinates.
    worldPosition = inPosition;
    worldNormal = inNormal;
    faceColor = inColor;
    gl_Position = scene.viewProjection * vec4(inPosition, 1.0);
}
