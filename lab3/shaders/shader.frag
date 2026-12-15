
#version 450

layout(location = 0) in vec3 fragPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec3 fragColor;
layout(location = 3) in vec2 fragUV;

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
    vec4 cameraPos;
    vec4 ambientColor;
    vec4 dirLightDir;
    vec4 dirLightColor;
    int pointCount;
    int spotCount;
    vec2 _pad;
} scene;

layout(set = 0, binding = 1) readonly buffer PointLights {
    PointLight lights[];
} pointLights;

layout(set = 0, binding = 2) readonly buffer SpotLights {
    SpotLight lights[];
} spotLights;

layout(set = 1, binding = 0) uniform ModelUBO {
    mat4 model;
    vec4 albedo;
    vec4 specularColor;
    float shininess;
    vec3 _pad;
} ubo;

// Текстура конкретной планеты
layout(set = 1, binding = 1) uniform sampler2D planetTexture;

vec3 BlinnPhong(
    vec3 N,
    vec3 V,
    vec3 L,
    vec3 lightCol,
    float att,
    vec3 albedo
) {
    vec3 H = normalize(V + L);

    float diff = max(dot(N, L), 0.0);
    float spec = pow(max(dot(N, H), 0.0), ubo.shininess);

    vec3 diffuse = diff * lightCol * albedo;
    vec3 specular = spec * lightCol * ubo.specularColor.rgb;

    return (diffuse + specular) * att;
}

void main() {
    vec3 textureColor = texture(planetTexture, fragUV).rgb;

    // Цвет поверхности берётся из текстуры.
    // Albedo материала остаётся множителем.
    vec3 albedo = textureColor * ubo.albedo.rgb;

    vec3 N = normalize(fragNormal);
    vec3 V = normalize(scene.cameraPos.xyz - fragPos);

    vec3 result = scene.ambientColor.rgb * albedo;

    // Направленный источник света
    vec3 L = normalize(-scene.dirLightDir.xyz);
    vec3 H = normalize(V + L);

    float diff = max(dot(N, L), 0.0);
    float spec = pow(max(dot(N, H), 0.0), ubo.shininess);

    result += (
        diff * albedo +
        spec * ubo.specularColor.rgb
    ) * scene.dirLightColor.rgb;

    // Точечные источники света
    for (int i = 0; i < scene.pointCount; ++i) {
        vec3 Lvec = pointLights.lights[i].position.xyz - fragPos;

        float dist = length(Lvec);
        float safeDist = max(dist, 0.001);

        float att =
            pointLights.lights[i].intensity /
            (safeDist * safeDist + 0.001);

        result += BlinnPhong(
            N,
            V,
            Lvec / safeDist,
            pointLights.lights[i].color.rgb,
            att,
            albedo
        );
    }

    // Прожекторы
    for (int i = 0; i < scene.spotCount; ++i) {
        vec3 Lvec = spotLights.lights[i].position.xyz - fragPos;

        float dist = length(Lvec);
        float safeDist = max(dist, 0.001);

        float att =
            spotLights.lights[i].intensity /
            (safeDist * safeDist + 0.001);

        vec3 L = Lvec / safeDist;

        float theta = dot(
            L,
            normalize(-spotLights.lights[i].direction.xyz)
        );

        float inner = spotLights.lights[i].innerCutoff;
        float outer = spotLights.lights[i].outerCutoff;

        float coneFactor = smoothstep(outer, inner, theta);

        if (coneFactor > 0.0) {
            result += BlinnPhong(
                N,
                V,
                L,
                spotLights.lights[i].color.rgb,
                att * coneFactor,
                albedo
            );
        }
    }

    outColor = vec4(result * fragColor, 1.0);
}
