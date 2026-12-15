#version 450

layout(location = 0) in vec3 inPosition;

layout(set = 0, binding = 0) uniform ModelUBO {
    mat4 model;
    vec4 albedo;
    vec4 specularColor;
    float shininess;
    float _pad0;
    float _pad1;
    float _pad2;
} ubo;

layout(push_constant) uniform ShadowPass {
    mat4 lightViewProjection;
} shadowPass;

void main() {
    gl_Position = shadowPass.lightViewProjection * ubo.model * vec4(inPosition, 1.0);
}
