#version 450

layout(location = 0) in vec3 fragPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec3 fragColor;
layout(location = 3) in vec2 fragUV;
layout(location = 4) in vec4 fragLightSpacePosition;
layout(location = 0) out vec4 outColor;

struct PointLight {
    vec4 position;
    vec4 color;
    float intensity;
    float _pad0;
    float _pad1;
    float _pad2;
};

struct SpotLight {
    vec4 position;
    vec4 direction;
    vec4 color;
    float innerCutoff;
    float outerCutoff;
    float intensity;
    float _pad;
};

layout(set = 0, binding = 0) uniform SceneUBO {
    mat4 viewProj;
    mat4 lightSpaceMatrix;
    vec4 cameraPos;
    vec4 ambientColor;
    vec4 dirLightDir;
    vec4 dirLightColor;
    int pointCount;
    int spotCount;
    vec2 _pad;
} scene;

layout(set = 0, binding = 1) readonly buffer PointLights { PointLight lights[]; } pointLights;
layout(set = 0, binding = 2) readonly buffer SpotLights { SpotLight lights[]; } spotLights;

layout(set = 1, binding = 0) uniform ModelUBO {
    mat4 model;
    vec4 albedo;
    vec4 specularColor;
    float shininess;
    float _pad0;
    float _pad1;
    float _pad2;
} ubo;

layout(set = 1, binding = 1) uniform sampler2D planetTexture;
layout(set = 2, binding = 0) uniform sampler2DShadow shadowMap;

float calculateShadow(vec4 lightSpacePosition, vec3 N, vec3 L) {
    vec3 projected = lightSpacePosition.xyz / max(lightSpacePosition.w, 0.0001);
    vec2 uv = projected.xy * 0.5 + 0.5;
    float depth = projected.z;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || depth < 0.0 || depth > 1.0) {
        return 1.0;
    }
    float bias = max(0.0008 * (1.0 - dot(N, L)), 0.00015);
    return texture(shadowMap, vec3(uv, depth - bias));
}

vec3 BlinnPhong(vec3 N, vec3 V, vec3 L, vec3 lightCol, float att, vec3 albedo) {
    vec3 H = normalize(V + L);
    float diff = max(dot(N, L), 0.0);
    float spec = pow(max(dot(N, H), 0.0), ubo.shininess);
    vec3 diffuse = diff * lightCol * albedo;
    vec3 specular = spec * lightCol * ubo.specularColor.rgb;
    return (diffuse + specular) * att;
}

void main() {
    vec3 textureColor = (ubo.albedo.a > 0.5) ? texture(planetTexture, fragUV).rgb : vec3(1.0);
    vec3 albedo = textureColor * ubo.albedo.rgb;
    vec3 N = normalize(fragNormal);
    vec3 V = normalize(scene.cameraPos.xyz - fragPos);

    vec3 result = scene.ambientColor.rgb * albedo;
    vec3 L = normalize(-scene.dirLightDir.xyz);
    float shadow = calculateShadow(fragLightSpacePosition, N, L);
    vec3 H = normalize(V + L);
    float diff = max(dot(N, L), 0.0);
    float spec = pow(max(dot(N, H), 0.0), ubo.shininess);
    result += (diff * albedo + spec * ubo.specularColor.rgb) * scene.dirLightColor.rgb * shadow;

    for (int i = 0; i < scene.pointCount; ++i) {
        vec3 Lvec = pointLights.lights[i].position.xyz - fragPos;
        float dist = length(Lvec);
        float safeDist = max(dist, 0.001);
        float att = pointLights.lights[i].intensity / (safeDist * safeDist + 0.001);
        result += BlinnPhong(N, V, Lvec / safeDist, pointLights.lights[i].color.rgb, att, albedo);
    }

    for (int i = 0; i < scene.spotCount; ++i) {
        vec3 Lvec = spotLights.lights[i].position.xyz - fragPos;
        float dist = length(Lvec);
        float safeDist = max(dist, 0.001);
        float att = spotLights.lights[i].intensity / (safeDist * safeDist + 0.001);
        vec3 spotL = Lvec / safeDist;
        float theta = dot(spotL, normalize(-spotLights.lights[i].direction.xyz));
        float cone = smoothstep(spotLights.lights[i].outerCutoff, spotLights.lights[i].innerCutoff, theta);
        if (cone > 0.0) {
            result += BlinnPhong(N, V, spotL, spotLights.lights[i].color.rgb, att * cone, albedo);
        }
    }
    outColor = vec4(result * fragColor, 1.0);
}
