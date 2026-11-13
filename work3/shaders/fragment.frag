#version 450
layout(location = 0) in vec3 worldPosition;
layout(location = 1) in vec3 worldNormal;
layout(location = 2) in vec2 uv;
layout(location = 0) out vec4 outColor;
layout(std140, set = 0, binding = 0) uniform Scene {
    mat4 viewProjection;
    vec4 cameraPosition;
    vec4 lightDirection;
    vec4 lightColor;
    vec4 ambientColor;
} scene;
layout(std140, set = 0, binding = 1) uniform Model {
    mat4 transform;
    vec4 specularColor;
} model;
layout(set = 0, binding = 2) uniform sampler2D albedoTexture;
vec3 safeNormalize(vec3 v) {
    return v * inversesqrt(max(dot(v, v), 1e-12));
}
void main() {
    vec3 n = safeNormalize(worldNormal);
    vec3 l = safeNormalize(-scene.lightDirection.xyz);
    vec3 v = safeNormalize(scene.cameraPosition.xyz - worldPosition);
    vec3 h = safeNormalize(l + v);
    float diffuse = max(dot(n, l), 0.0);
    float specular = 0.0;
    if (diffuse > 0.0)
        specular = pow(max(dot(n, h), 0.0), model.specularColor.w);
    vec3 surfaceAlbedo = texture(albedoTexture, uv).rgb;
    vec3 ambient = scene.ambientColor.rgb * scene.ambientColor.w * surfaceAlbedo;
    vec3 direct = scene.lightColor.rgb * scene.lightColor.w *
                  (surfaceAlbedo * diffuse + model.specularColor.rgb * specular);
    outColor = vec4(ambient + direct, 1.0);
}
