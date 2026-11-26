#version 450
layout(location = 0) in vec3 worldPosition;
layout(location = 1) in vec3 worldNormal;
layout(location = 2) in vec2 uv;
layout(location = 3) in vec4 lightPosition;
layout(location = 0) out vec4 outColor;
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
layout(set = 0, binding = 2) uniform sampler2D albedoTexture;
layout(set = 0, binding = 3) uniform sampler2DShadow shadowMap;
vec3 safeNormalize(vec3 v) {
    return v * inversesqrt(max(dot(v, v), 1e-12));
}
float shadowVisibility() {
    if (scene.shadowSettings.x < 0.5) return 1.0;
    vec3 projected = lightPosition.xyz / lightPosition.w;
    vec2 shadowUV = projected.xy * 0.5 + 0.5;
    if (projected.z < 0.0 || projected.z > 1.0 ||
        any(lessThan(shadowUV, vec2(0.0))) || any(greaterThan(shadowUV, vec2(1.0))))
        return 1.0;
    return texture(shadowMap, vec3(shadowUV, projected.z));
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
    outColor = vec4(ambient + shadowVisibility() * direct, 1.0);
}
