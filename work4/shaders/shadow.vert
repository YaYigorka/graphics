#version 450
layout(location = 0) in vec3 inPosition;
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
    gl_Position = scene.lightViewProjection * model.transform * vec4(inPosition, 1.0);
}
