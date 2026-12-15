#define _CRT_SECURE_NO_WARNINGS
#define STB_IMAGE_IMPLEMENTATION

#include "application.hpp"

#include <stb_image.h>

#include <algorithm>
#include <array>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include "imgui.h"

namespace {

constexpr uint32_t MAX_POINT_LIGHTS = 100;
constexpr uint32_t MAX_SPOT_LIGHTS = 100;
constexpr uint32_t MAX_OBJECTS = 5;
constexpr uint32_t PLANET_COUNT = 3;
constexpr const char* TEXTURE_FILE = "earth.jpg";

struct Camera {
    glm::vec3 position = glm::vec3(0.0f, 1.0f, 5.0f);
    glm::vec3 target = glm::vec3(0.0f);
    glm::vec3 up = glm::vec3(0.0f, 1.0f, 0.0f);
    float fov = 45.0f;
    float yaw = -90.0f;
    float pitch = -18.0f;
};

struct ObjectState {
    glm::vec3 position = glm::vec3(0.0f);
    glm::vec3 rotation = glm::vec3(0.0f);
    glm::vec3 scale = glm::vec3(1.0f);
    Material material;
    bool animate = false;
    float animSpeed = 1.0f;
    float orbitRadius = 2.5f;
    float orbitHeight = 0.0f;
    float orbitAngle = 0.0f;
};

struct Texture {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
};

struct AppState {
    std::vector<Vertex> sphereVerts;
    std::vector<uint32_t> sphereIndices;
    VkBuffer sphereVB = VK_NULL_HANDLE;
    VmaAllocation sphereVBA = VK_NULL_HANDLE;
    VkBuffer sphereIB = VK_NULL_HANDLE;
    VmaAllocation sphereIBA = VK_NULL_HANDLE;

    std::vector<Vertex> cubeVerts;
    std::vector<uint32_t> cubeIndices;
    VkBuffer cubeVB = VK_NULL_HANDLE;
    VmaAllocation cubeVBA = VK_NULL_HANDLE;
    VkBuffer cubeIB = VK_NULL_HANDLE;
    VmaAllocation cubeIBA = VK_NULL_HANDLE;

    std::vector<Vertex> planeVerts;
    std::vector<uint32_t> planeIndices;
    VkBuffer planeVB = VK_NULL_HANDLE;
    VmaAllocation planeVBA = VK_NULL_HANDLE;
    VkBuffer planeIB = VK_NULL_HANDLE;
    VmaAllocation planeIBA = VK_NULL_HANDLE;

    Texture texture;
    VkImage shadowImage = VK_NULL_HANDLE;
    VmaAllocation shadowAllocation = VK_NULL_HANDLE;
    VkImageView shadowView = VK_NULL_HANDLE;
    VkSampler shadowSampler = VK_NULL_HANDLE;
    VkImageLayout shadowLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkFormat shadowFormat = VK_FORMAT_D32_SFLOAT;
    static constexpr uint32_t shadowResolution = 2048;

    float shadowArea = 7.0f;
    float depthBias = 1.25f;

    Camera camera;
    SceneUBO sceneData;
    std::vector<PointLight> pointLights;
    std::vector<SpotLight> spotLights;
    std::vector<ObjectState> objects;

    VkBuffer sceneUboBuf = VK_NULL_HANDLE;
    VmaAllocation sceneUboAlloc = VK_NULL_HANDLE;
    void* sceneUboMapped = nullptr;

    VkBuffer pointSsboBuf = VK_NULL_HANDLE;
    VmaAllocation pointSsboAlloc = VK_NULL_HANDLE;
    void* pointSsboMapped = nullptr;

    VkBuffer spotSsboBuf = VK_NULL_HANDLE;
    VmaAllocation spotSsboAlloc = VK_NULL_HANDLE;
    void* spotSsboMapped = nullptr;

    // Один динамический UBO для всех моделей. Каждый объект занимает stride байт.
    VkBuffer modelUboBuf = VK_NULL_HANDLE;
    VmaAllocation modelUboAlloc = VK_NULL_HANDLE;
    void* modelUboMapped = nullptr;
    VkDeviceSize modelUboStride = 0;
    VkDeviceSize modelUboTotalSize = 0;

    VkCommandPool uploadCommandPool = VK_NULL_HANDLE;

    VkDescriptorSetLayout sceneSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout modelSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout shadowSetLayout = VK_NULL_HANDLE;
    VkDescriptorPool descPool = VK_NULL_HANDLE;
    VkDescriptorSet sceneDescSet = VK_NULL_HANDLE;
    VkDescriptorSet modelDescSet = VK_NULL_HANDLE;
    VkDescriptorSet shadowDescSet = VK_NULL_HANDLE;

    VkPipelineLayout mainPipelineLayout = VK_NULL_HANDLE;
    VkPipeline mainPipeline = VK_NULL_HANDLE;
    VkPipelineLayout lightPipelineLayout = VK_NULL_HANDLE;
    VkPipeline lightPipeline = VK_NULL_HANDLE;
    VkPipelineLayout shadowPipelineLayout = VK_NULL_HANDLE;
    VkPipeline shadowPipeline = VK_NULL_HANDLE;

    bool showLights = true;
    double lastTime = 0.0;
};

AppState state;

VkDevice device() {
    return graphics::internal::context.device;
}

VmaAllocator allocator() {
    return graphics::internal::context.allocator;
}

void checkVk(VkResult result, const char* operation) {
    if (result != VK_SUCCESS) {
        throw std::runtime_error(
            std::string(operation) + " failed (VkResult=" +
            std::to_string(static_cast<int>(result)) + ")"
        );
    }
}

void checkVma(VkResult result, const char* operation) {
    if (result != VK_SUCCESS) {
        throw std::runtime_error(
            std::string(operation) + " failed (VkResult=" +
            std::to_string(static_cast<int>(result)) + ")"
        );
    }
}

VkDeviceSize alignUp(VkDeviceSize value, VkDeviceSize alignment) {
    if (alignment <= 1) {
        return value;
    }

    const VkDeviceSize remainder = value % alignment;
    return remainder == 0 ? value : value + (alignment - remainder);
}

void createBuffer(
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VmaMemoryUsage memoryUsage,
    VkBuffer& buffer,
    VmaAllocation& allocationHandle,
    void** mapped = nullptr
) {
    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.usage = usage;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.usage = memoryUsage;

    if (mapped != nullptr) {
        allocationInfo.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT;
    }

    VmaAllocationInfo resultInfo{};
    checkVma(
        vmaCreateBuffer(
            allocator(),
            &bufferInfo,
            &allocationInfo,
            &buffer,
            &allocationHandle,
            &resultInfo
        ),
        "vmaCreateBuffer"
    );

    if (mapped != nullptr) {
        *mapped = resultInfo.pMappedData;
        if (*mapped == nullptr) {
            throw std::runtime_error("VMA returned a null mapped pointer");
        }
    }
}

void flushAllocation(
    VmaAllocation allocationHandle,
    VkDeviceSize offset,
    VkDeviceSize size
) {
    if (allocationHandle != VK_NULL_HANDLE && size > 0) {
        checkVma(
            vmaFlushAllocation(allocator(), allocationHandle, offset, size),
            "vmaFlushAllocation"
        );
    }
}

VkCommandBuffer beginOneTimeCommands() {
    VkCommandBufferAllocateInfo allocateInfo{};
    allocateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocateInfo.commandPool = state.uploadCommandPool;
    allocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocateInfo.commandBufferCount = 1;

    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
    checkVk(
        vkAllocateCommandBuffers(device(), &allocateInfo, &commandBuffer),
        "vkAllocateCommandBuffers(upload)"
    );

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

    const VkResult beginResult = vkBeginCommandBuffer(commandBuffer, &beginInfo);
    if (beginResult != VK_SUCCESS) {
        vkFreeCommandBuffers(device(), state.uploadCommandPool, 1, &commandBuffer);
        checkVk(beginResult, "vkBeginCommandBuffer(upload)");
    }

    return commandBuffer;
}

void endOneTimeCommands(VkCommandBuffer commandBuffer) {
    checkVk(vkEndCommandBuffer(commandBuffer), "vkEndCommandBuffer(upload)");

    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &commandBuffer;

    checkVk(
        vkQueueSubmit(graphics::internal::context.graphics_queue, 1, &submitInfo, VK_NULL_HANDLE),
        "vkQueueSubmit(upload)"
    );
    checkVk(
        vkQueueWaitIdle(graphics::internal::context.graphics_queue),
        "vkQueueWaitIdle(upload)"
    );

    vkFreeCommandBuffers(device(), state.uploadCommandPool, 1, &commandBuffer);
}

void copyToStagingBuffer(
    const void* source,
    VkDeviceSize size,
    VkBuffer& stagingBuffer,
    VmaAllocation& stagingAllocation
) {
    createBuffer(
        size,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_CPU_TO_GPU,
        stagingBuffer,
        stagingAllocation
    );

    void* mapped = nullptr;
    checkVma(vmaMapMemory(allocator(), stagingAllocation, &mapped), "vmaMapMemory(staging)");
    std::memcpy(mapped, source, static_cast<size_t>(size));
    flushAllocation(stagingAllocation, 0, size);
    vmaUnmapMemory(allocator(), stagingAllocation);
}

void generateSphere(
    std::vector<Vertex>& vertices,
    std::vector<uint32_t>& indices,
    int stacks,
    int slices
) {
    vertices.clear();
    indices.clear();

    constexpr float PI = 3.14159265359f;

    for (int y = 0; y <= stacks; ++y) {
        for (int x = 0; x <= slices; ++x) {
            const float xSegment = static_cast<float>(x) / static_cast<float>(slices);
            const float ySegment = static_cast<float>(y) / static_cast<float>(stacks);

            const float xPosition =
                std::cos(xSegment * 2.0f * PI) * std::sin(ySegment * PI);
            const float yPosition = std::cos(ySegment * PI);
            const float zPosition =
                std::sin(xSegment * 2.0f * PI) * std::sin(ySegment * PI);

            Vertex vertex{};
            vertex.pos = glm::vec3(xPosition, yPosition, zPosition);
            vertex.normal = glm::vec3(xPosition, yPosition, zPosition);
            vertex.color = glm::vec3(1.0f);
            vertex.uv = glm::vec2(xSegment, ySegment);
            vertices.push_back(vertex);
        }
    }

    for (int y = 0; y < stacks; ++y) {
        for (int x = 0; x < slices; ++x) {
            const uint32_t first = static_cast<uint32_t>(y * (slices + 1) + x);
            const uint32_t second = first + static_cast<uint32_t>(slices + 1);

            indices.push_back(first);
            indices.push_back(second);
            indices.push_back(first + 1);

            indices.push_back(second);
            indices.push_back(second + 1);
            indices.push_back(first + 1);
        }
    }
}

void generateCube(
    std::vector<Vertex>& vertices,
    std::vector<uint32_t>& indices
) {
    vertices.clear();
    indices.clear();

    constexpr float s = 0.5f;

    const glm::vec3 positions[] = {
        {-s, -s, -s}, {s, -s, -s}, {s, s, -s}, {-s, s, -s},
        {-s, -s, s},  {s, -s, s},  {s, s, s},  {-s, s, s}
    };

    const glm::vec3 normals[] = {
        {0, 0, -1}, {0, 0, 1}, {0, 1, 0},
        {0, -1, 0}, {-1, 0, 0}, {1, 0, 0}
    };

    const uint32_t faceVertices[6][4] = {
        {0, 3, 2, 1}, {4, 5, 6, 7}, {3, 7, 6, 2},
        {0, 1, 5, 4}, {0, 4, 7, 3}, {1, 2, 6, 5}
    };

    for (int face = 0; face < 6; ++face) {
        const uint32_t base = static_cast<uint32_t>(vertices.size());

        for (int corner = 0; corner < 4; ++corner) {
            Vertex vertex{};
            vertex.pos = positions[faceVertices[face][corner]];
            vertex.normal = normals[face];
            vertex.color = glm::vec3(1.0f);
            vertices.push_back(vertex);
        }

        indices.insert(indices.end(), {
            base, base + 2, base + 1,
            base, base + 3, base + 2
        });
    }
}

void generatePlane(std::vector<Vertex>& vertices, std::vector<uint32_t>& indices) {
    vertices.clear();
    indices.clear();
    // Unit square in XZ plane, counter-clockwise when viewed from above.
    const glm::vec3 positions[] = {
        {-0.5f, 0.0f, -0.5f}, {-0.5f, 0.0f, 0.5f},
        { 0.5f, 0.0f,  0.5f}, { 0.5f, 0.0f,-0.5f}
    };
    const glm::vec2 uvs[] = {{0,0},{0,1},{1,1},{1,0}};
    for (int i = 0; i < 4; ++i) {
        Vertex v{};
        v.pos = positions[i];
        v.normal = glm::vec3(0, 1, 0);
        v.color = glm::vec3(1.0f);
        v.uv = uvs[i];
        vertices.push_back(v);
    }
    // Store both windings so the floor remains visible with either projection/culling convention.
    // The depth test discards the duplicate fragments at identical depth.
    indices = {0, 1, 2, 0, 2, 3, 0, 2, 1, 0, 3, 2};
}

void uploadGeometry(
    const std::vector<Vertex>& vertices,
    const std::vector<uint32_t>& indices,
    VkBuffer& vertexBuffer,
    VmaAllocation& vertexAllocation,
    VkBuffer& indexBuffer,
    VmaAllocation& indexAllocation
) {
    const VkDeviceSize vertexSize = sizeof(Vertex) * vertices.size();
    const VkDeviceSize indexSize = sizeof(uint32_t) * indices.size();

    VkBuffer vertexStaging = VK_NULL_HANDLE;
    VmaAllocation vertexStagingAllocation = VK_NULL_HANDLE;
    VkBuffer indexStaging = VK_NULL_HANDLE;
    VmaAllocation indexStagingAllocation = VK_NULL_HANDLE;

    try {
        copyToStagingBuffer(
            vertices.data(), vertexSize,
            vertexStaging, vertexStagingAllocation
        );
        copyToStagingBuffer(
            indices.data(), indexSize,
            indexStaging, indexStagingAllocation
        );

        createBuffer(
            vertexSize,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            VMA_MEMORY_USAGE_GPU_ONLY,
            vertexBuffer,
            vertexAllocation
        );
        createBuffer(
            indexSize,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            VMA_MEMORY_USAGE_GPU_ONLY,
            indexBuffer,
            indexAllocation
        );

        VkCommandBuffer commandBuffer = beginOneTimeCommands();

        VkBufferCopy vertexCopy{};
        vertexCopy.size = vertexSize;
        vkCmdCopyBuffer(commandBuffer, vertexStaging, vertexBuffer, 1, &vertexCopy);

        VkBufferCopy indexCopy{};
        indexCopy.size = indexSize;
        vkCmdCopyBuffer(commandBuffer, indexStaging, indexBuffer, 1, &indexCopy);

        // Make transfer writes visible to the vertex-input stage before drawing.
        VkBufferMemoryBarrier bufferBarriers[2]{};
        bufferBarriers[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        bufferBarriers[0].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        bufferBarriers[0].dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT;
        bufferBarriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bufferBarriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bufferBarriers[0].buffer = vertexBuffer;
        bufferBarriers[0].offset = 0;
        bufferBarriers[0].size = vertexSize;

        bufferBarriers[1].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        bufferBarriers[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        bufferBarriers[1].dstAccessMask = VK_ACCESS_INDEX_READ_BIT;
        bufferBarriers[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bufferBarriers[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bufferBarriers[1].buffer = indexBuffer;
        bufferBarriers[1].offset = 0;
        bufferBarriers[1].size = indexSize;

        vkCmdPipelineBarrier(
            commandBuffer,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
            0,
            0, nullptr,
            2, bufferBarriers,
            0, nullptr
        );

        endOneTimeCommands(commandBuffer);
    }
    catch (...) {
        if (vertexStaging != VK_NULL_HANDLE) {
            vmaDestroyBuffer(allocator(), vertexStaging, vertexStagingAllocation);
        }
        if (indexStaging != VK_NULL_HANDLE) {
            vmaDestroyBuffer(allocator(), indexStaging, indexStagingAllocation);
        }
        throw;
    }

    if (vertexStaging != VK_NULL_HANDLE) {
        vmaDestroyBuffer(allocator(), vertexStaging, vertexStagingAllocation);
    }
    if (indexStaging != VK_NULL_HANDLE) {
        vmaDestroyBuffer(allocator(), indexStaging, indexStagingAllocation);
    }
}

std::string findTexturePath(const std::string& filename) {
    const std::vector<std::string> candidates = {
        "textures/" + filename,
        "../textures/" + filename,
        "../../textures/" + filename,
        filename
    };

    for (const std::string& candidate : candidates) {
        std::ifstream file(candidate, std::ios::binary);
        if (file.good()) {
            return candidate;
        }
    }

    return {};
}

void createTexture(
    const std::string& filename,
    const std::array<unsigned char, 4>& fallbackColor,
    Texture& texture
) {
    int width = 0;
    int height = 0;
    int channels = 0;
    stbi_uc* loadedPixels = nullptr;
    std::vector<stbi_uc> fallbackPixels;
    const stbi_uc* pixels = nullptr;

    const std::string path = findTexturePath(filename);
    if (!path.empty()) {
        loadedPixels = stbi_load(path.c_str(), &width, &height, &channels, STBI_rgb_alpha);
    }

    if (loadedPixels != nullptr && width > 0 && height > 0) {
        pixels = loadedPixels;
        std::cout << "[Texture] Loaded: " << path
                  << " (" << width << "x" << height << ")\n";
    }
    else {
        width = 1;
        height = 1;
        fallbackPixels.assign(fallbackColor.begin(), fallbackColor.end());
        pixels = fallbackPixels.data();

        std::cerr << "[Texture] WARNING: '" << filename
                  << "' was not found or could not be decoded. "
                  << "A 1x1 fallback texture will be used.\n";
    }

    const VkDeviceSize imageSize =
        static_cast<VkDeviceSize>(width) *
        static_cast<VkDeviceSize>(height) * 4;

    VkBuffer stagingBuffer = VK_NULL_HANDLE;
    VmaAllocation stagingAllocation = VK_NULL_HANDLE;

    try {
        copyToStagingBuffer(pixels, imageSize, stagingBuffer, stagingAllocation);

        VkImageCreateInfo imageInfo{};
        imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        imageInfo.imageType = VK_IMAGE_TYPE_2D;
        imageInfo.format = VK_FORMAT_R8G8B8A8_SRGB;
        imageInfo.extent = {
            static_cast<uint32_t>(width),
            static_cast<uint32_t>(height),
            1
        };
        imageInfo.mipLevels = 1;
        imageInfo.arrayLayers = 1;
        imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
        imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
        imageInfo.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        VmaAllocationCreateInfo allocationInfo{};
        allocationInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;

        checkVma(
            vmaCreateImage(
                allocator(),
                &imageInfo,
                &allocationInfo,
                &texture.image,
                &texture.allocation,
                nullptr
            ),
            "vmaCreateImage(texture)"
        );

        VkCommandBuffer commandBuffer = beginOneTimeCommands();

        VkImageMemoryBarrier toTransfer{};
        toTransfer.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        toTransfer.srcAccessMask = 0;
        toTransfer.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        toTransfer.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        toTransfer.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        toTransfer.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toTransfer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toTransfer.image = texture.image;
        toTransfer.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        toTransfer.subresourceRange.baseMipLevel = 0;
        toTransfer.subresourceRange.levelCount = 1;
        toTransfer.subresourceRange.baseArrayLayer = 0;
        toTransfer.subresourceRange.layerCount = 1;

        vkCmdPipelineBarrier(
            commandBuffer,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            0,
            0, nullptr,
            0, nullptr,
            1, &toTransfer
        );

        VkBufferImageCopy copyRegion{};
        copyRegion.bufferOffset = 0;
        copyRegion.bufferRowLength = 0;
        copyRegion.bufferImageHeight = 0;
        copyRegion.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        copyRegion.imageSubresource.mipLevel = 0;
        copyRegion.imageSubresource.baseArrayLayer = 0;
        copyRegion.imageSubresource.layerCount = 1;
        copyRegion.imageOffset = {0, 0, 0};
        copyRegion.imageExtent = {
            static_cast<uint32_t>(width),
            static_cast<uint32_t>(height),
            1
        };

        vkCmdCopyBufferToImage(
            commandBuffer,
            stagingBuffer,
            texture.image,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1,
            &copyRegion
        );

        VkImageMemoryBarrier toShaderRead{};
        toShaderRead.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        toShaderRead.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        toShaderRead.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        toShaderRead.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        toShaderRead.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        toShaderRead.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toShaderRead.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toShaderRead.image = texture.image;
        toShaderRead.subresourceRange = toTransfer.subresourceRange;

        vkCmdPipelineBarrier(
            commandBuffer,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            0,
            0, nullptr,
            0, nullptr,
            1, &toShaderRead
        );

        endOneTimeCommands(commandBuffer);

        VkImageViewCreateInfo viewInfo{};
        viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        viewInfo.image = texture.image;
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = VK_FORMAT_R8G8B8A8_SRGB;
        viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        viewInfo.subresourceRange.baseMipLevel = 0;
        viewInfo.subresourceRange.levelCount = 1;
        viewInfo.subresourceRange.baseArrayLayer = 0;
        viewInfo.subresourceRange.layerCount = 1;

        checkVk(
            vkCreateImageView(device(), &viewInfo, nullptr, &texture.view),
            "vkCreateImageView(texture)"
        );

        VkSamplerCreateInfo samplerInfo{};
        samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        samplerInfo.magFilter = VK_FILTER_LINEAR;
        samplerInfo.minFilter = VK_FILTER_LINEAR;
        samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samplerInfo.mipLodBias = 0.0f;
        samplerInfo.anisotropyEnable = VK_FALSE;
        samplerInfo.maxAnisotropy = 1.0f;
        samplerInfo.compareEnable = VK_FALSE;
        samplerInfo.minLod = 0.0f;
        samplerInfo.maxLod = 0.0f;
        samplerInfo.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;
        samplerInfo.unnormalizedCoordinates = VK_FALSE;

        checkVk(
            vkCreateSampler(device(), &samplerInfo, nullptr, &texture.sampler),
            "vkCreateSampler(texture)"
        );
    }
    catch (...) {
        if (stagingBuffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(allocator(), stagingBuffer, stagingAllocation);
        }
        if (loadedPixels != nullptr) {
            stbi_image_free(loadedPixels);
        }
        throw;
    }

    if (stagingBuffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(allocator(), stagingBuffer, stagingAllocation);
    }
    if (loadedPixels != nullptr) {
        stbi_image_free(loadedPixels);
    }
}

void createShadowResources() {
    const VkFormat candidates[] = {
        VK_FORMAT_D32_SFLOAT,
        VK_FORMAT_D24_UNORM_S8_UINT,
        VK_FORMAT_D16_UNORM
    };
    const VkFormatFeatureFlags needed =
        VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    bool formatFound = false;
    for (VkFormat candidate : candidates) {
        VkFormatProperties properties{};
        vkGetPhysicalDeviceFormatProperties(
            graphics::internal::context.physical_device, candidate, &properties
        );
        if ((properties.optimalTilingFeatures & needed) == needed) {
            state.shadowFormat = candidate;
            formatFound = true;
            break;
        }
    }
    if (!formatFound) {
        throw std::runtime_error("No supported sampled depth format for the shadow map");
    }

    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = state.shadowFormat;
    imageInfo.extent = {state.shadowResolution, state.shadowResolution, 1};
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    state.shadowLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    checkVma(
        vmaCreateImage(allocator(), &imageInfo, &allocationInfo,
                       &state.shadowImage, &state.shadowAllocation, nullptr),
        "vmaCreateImage(shadow map)"
    );

    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = state.shadowImage;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = state.shadowFormat;
    viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    viewInfo.subresourceRange.baseMipLevel = 0;
    viewInfo.subresourceRange.levelCount = 1;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount = 1;
    checkVk(vkCreateImageView(device(), &viewInfo, nullptr, &state.shadowView),
            "vkCreateImageView(shadow map)");

    VkSamplerCreateInfo samplerInfo{};
    samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samplerInfo.magFilter = VK_FILTER_NEAREST;
    samplerInfo.minFilter = VK_FILTER_NEAREST;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.compareEnable = VK_TRUE;
    samplerInfo.compareOp = VK_COMPARE_OP_LESS;
    samplerInfo.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    samplerInfo.minLod = 0.0f;
    samplerInfo.maxLod = 0.0f;
    checkVk(vkCreateSampler(device(), &samplerInfo, nullptr, &state.shadowSampler),
            "vkCreateSampler(shadow comparison)");
}

VkShaderModule createShaderModule(const std::string& filename) {
    const std::vector<std::string> candidates = {
        filename,
        "shaders/" + filename,
        "../shaders/" + filename,
        "../../shaders/" + filename
    };

    std::ifstream file;
    std::string loadedPath;

    for (const std::string& candidate : candidates) {
        file.open(candidate, std::ios::binary | std::ios::ate);
        if (file.is_open()) {
            loadedPath = candidate;
            break;
        }
        file.clear();
    }

    if (!file.is_open()) {
        std::string message = "Shader file not found: " + filename + "\nTried paths:\n";
        for (const std::string& candidate : candidates) {
            message += " - " + candidate + "\n";
        }
        throw std::runtime_error(message);
    }

    const std::streamsize fileSize = file.tellg();
    if (fileSize <= 0 || fileSize % 4 != 0) {
        throw std::runtime_error("Invalid SPIR-V file size: " + loadedPath);
    }

    file.seekg(0, std::ios::beg);
    std::vector<uint32_t> code(static_cast<size_t>(fileSize) / sizeof(uint32_t));
    if (!file.read(reinterpret_cast<char*>(code.data()), fileSize)) {
        throw std::runtime_error("Failed to read shader file: " + loadedPath);
    }
    file.close();

    VkShaderModuleCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    createInfo.codeSize = static_cast<size_t>(fileSize);
    createInfo.pCode = code.data();

    VkShaderModule shaderModule = VK_NULL_HANDLE;
    checkVk(
        vkCreateShaderModule(device(), &createInfo, nullptr, &shaderModule),
        "vkCreateShaderModule"
    );

    std::cout << "[Shader] OK: " << loadedPath << "\n";
    return shaderModule;
}

VkPipeline createPipeline(
    const std::string& vertexShaderPath,
    const std::string& fragmentShaderPath,
    VkPipelineLayout pipelineLayout,
    bool useNormals
) {
    VkShaderModule vertexModule = createShaderModule(vertexShaderPath);
    VkShaderModule fragmentModule = VK_NULL_HANDLE;

    try {
        fragmentModule = createShaderModule(fragmentShaderPath);

        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vertexModule;
        stages[0].pName = "main";

        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fragmentModule;
        stages[1].pName = "main";

        VkVertexInputBindingDescription binding{};
        binding.binding = 0;
        binding.stride = sizeof(Vertex);
        binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

        std::vector<VkVertexInputAttributeDescription> attributes = {
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, static_cast<uint32_t>(offsetof(Vertex, pos))},
            {1, 0, VK_FORMAT_R32G32B32_SFLOAT, static_cast<uint32_t>(offsetof(Vertex, color))}
        };

        if (useNormals) {
            attributes.push_back({
                2, 0, VK_FORMAT_R32G32B32_SFLOAT,
                static_cast<uint32_t>(offsetof(Vertex, normal))
            });
            attributes.push_back({
                3, 0, VK_FORMAT_R32G32_SFLOAT,
                static_cast<uint32_t>(offsetof(Vertex, uv))
            });
        }

        VkPipelineVertexInputStateCreateInfo vertexInput{};
        vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vertexInput.vertexBindingDescriptionCount = 1;
        vertexInput.pVertexBindingDescriptions = &binding;
        vertexInput.vertexAttributeDescriptionCount = static_cast<uint32_t>(attributes.size());
        vertexInput.pVertexAttributeDescriptions = attributes.data();

        VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
        inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        const VkExtent2D extent = graphics::internal::context.swapchain_extent;
        VkViewport viewport{};
        viewport.x = 0.0f;
        viewport.y = 0.0f;
        viewport.width = static_cast<float>(extent.width);
        viewport.height = static_cast<float>(extent.height);
        viewport.minDepth = 0.0f;
        viewport.maxDepth = 1.0f;

        VkRect2D scissor{};
        scissor.offset = {0, 0};
        scissor.extent = extent;

        VkPipelineViewportStateCreateInfo viewportState{};
        viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        viewportState.viewportCount = 1;
        viewportState.pViewports = &viewport;
        viewportState.scissorCount = 1;
        viewportState.pScissors = &scissor;

        VkPipelineRasterizationStateCreateInfo rasterization{};
        rasterization.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rasterization.polygonMode = VK_POLYGON_MODE_FILL;
        rasterization.cullMode = VK_CULL_MODE_BACK_BIT;
        rasterization.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rasterization.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo multisampling{};
        multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo depthStencil{};
        depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        depthStencil.depthTestEnable = VK_TRUE;
        depthStencil.depthWriteEnable = VK_TRUE;
        depthStencil.depthCompareOp = VK_COMPARE_OP_LESS;
        depthStencil.depthBoundsTestEnable = VK_FALSE;
        depthStencil.stencilTestEnable = VK_FALSE;

        VkPipelineColorBlendAttachmentState colorBlendAttachment{};
        colorBlendAttachment.colorWriteMask =
            VK_COLOR_COMPONENT_R_BIT |
            VK_COLOR_COMPONENT_G_BIT |
            VK_COLOR_COMPONENT_B_BIT |
            VK_COLOR_COMPONENT_A_BIT;

        VkPipelineColorBlendStateCreateInfo colorBlend{};
        colorBlend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        colorBlend.logicOpEnable = VK_FALSE;
        colorBlend.attachmentCount = 1;
        colorBlend.pAttachments = &colorBlendAttachment;

        VkGraphicsPipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        pipelineInfo.stageCount = 2;
        pipelineInfo.pStages = stages;
        pipelineInfo.pVertexInputState = &vertexInput;
        pipelineInfo.pInputAssemblyState = &inputAssembly;
        pipelineInfo.pViewportState = &viewportState;
        pipelineInfo.pRasterizationState = &rasterization;
        pipelineInfo.pMultisampleState = &multisampling;
        pipelineInfo.pDepthStencilState = &depthStencil;
        pipelineInfo.pColorBlendState = &colorBlend;
        pipelineInfo.layout = pipelineLayout;
        pipelineInfo.renderPass = graphics::internal::context.render_pass;
        pipelineInfo.subpass = 0;

        VkPipeline pipeline = VK_NULL_HANDLE;
        checkVk(
            vkCreateGraphicsPipelines(
                device(), VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline
            ),
            "vkCreateGraphicsPipelines"
        );

        vkDestroyShaderModule(device(), fragmentModule, nullptr);
        vkDestroyShaderModule(device(), vertexModule, nullptr);
        return pipeline;
    }
    catch (...) {
        if (fragmentModule != VK_NULL_HANDLE) {
            vkDestroyShaderModule(device(), fragmentModule, nullptr);
        }
        if (vertexModule != VK_NULL_HANDLE) {
            vkDestroyShaderModule(device(), vertexModule, nullptr);
        }
        throw;
    }
}

VkPipeline createShadowPipeline() {
    VkShaderModule vertexModule = createShaderModule("shadow.vert.spv");
    try {
        VkPipelineShaderStageCreateInfo stage{};
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.stage = VK_SHADER_STAGE_VERTEX_BIT;
        stage.module = vertexModule;
        stage.pName = "main";

        VkVertexInputBindingDescription binding{};
        binding.binding = 0;
        binding.stride = sizeof(Vertex);
        binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
        VkVertexInputAttributeDescription attribute{};
        attribute.location = 0;
        attribute.binding = 0;
        attribute.format = VK_FORMAT_R32G32B32_SFLOAT;
        attribute.offset = static_cast<uint32_t>(offsetof(Vertex, pos));
        VkPipelineVertexInputStateCreateInfo vertexInput{};
        vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vertexInput.vertexBindingDescriptionCount = 1;
        vertexInput.pVertexBindingDescriptions = &binding;
        vertexInput.vertexAttributeDescriptionCount = 1;
        vertexInput.pVertexAttributeDescriptions = &attribute;

        VkPipelineInputAssemblyStateCreateInfo assembly{};
        assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkViewport viewport{};
        viewport.width = static_cast<float>(state.shadowResolution);
        viewport.height = static_cast<float>(state.shadowResolution);
        viewport.minDepth = 0.0f;
        viewport.maxDepth = 1.0f;
        VkRect2D scissor{};
        scissor.extent = {state.shadowResolution, state.shadowResolution};
        VkPipelineViewportStateCreateInfo viewportState{};
        viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        viewportState.viewportCount = 1;
        viewportState.pViewports = &viewport;
        viewportState.scissorCount = 1;
        viewportState.pScissors = &scissor;

        VkPipelineRasterizationStateCreateInfo raster{};
        raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        raster.depthClampEnable = VK_FALSE;
        raster.rasterizerDiscardEnable = VK_FALSE;
        raster.polygonMode = VK_POLYGON_MODE_FILL;
        raster.cullMode = VK_CULL_MODE_NONE;
        raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        raster.depthBiasEnable = VK_TRUE;
        raster.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo depth{};
        depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        depth.depthTestEnable = VK_TRUE;
        depth.depthWriteEnable = VK_TRUE;
        depth.depthCompareOp = VK_COMPARE_OP_LESS;

        const VkDynamicState dynamicStates[] = {VK_DYNAMIC_STATE_DEPTH_BIAS};
        VkPipelineDynamicStateCreateInfo dynamic{};
        dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dynamic.dynamicStateCount = 1;
        dynamic.pDynamicStates = dynamicStates;

        VkPipelineRenderingCreateInfo rendering{};
        rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        rendering.depthAttachmentFormat = state.shadowFormat;

        VkGraphicsPipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        pipelineInfo.pNext = &rendering;
        pipelineInfo.stageCount = 1;
        pipelineInfo.pStages = &stage;
        pipelineInfo.pVertexInputState = &vertexInput;
        pipelineInfo.pInputAssemblyState = &assembly;
        pipelineInfo.pViewportState = &viewportState;
        pipelineInfo.pRasterizationState = &raster;
        pipelineInfo.pMultisampleState = &ms;
        pipelineInfo.pDepthStencilState = &depth;
        pipelineInfo.pDynamicState = &dynamic;
        pipelineInfo.layout = state.shadowPipelineLayout;
        pipelineInfo.renderPass = VK_NULL_HANDLE;

        VkPipeline pipeline = VK_NULL_HANDLE;
        checkVk(vkCreateGraphicsPipelines(device(), VK_NULL_HANDLE, 1,
                                          &pipelineInfo, nullptr, &pipeline),
                "vkCreateGraphicsPipelines(shadow dynamic rendering)");
        vkDestroyShaderModule(device(), vertexModule, nullptr);
        return pipeline;
    } catch (...) {
        vkDestroyShaderModule(device(), vertexModule, nullptr);
        throw;
    }
}

void createDescriptorLayoutsAndSets() {
    VkDevice dev = device();

    VkDescriptorSetLayoutBinding sceneBindings[3]{};
    sceneBindings[0].binding = 0;
    sceneBindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    sceneBindings[0].descriptorCount = 1;
    sceneBindings[0].stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS;

    sceneBindings[1].binding = 1;
    sceneBindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    sceneBindings[1].descriptorCount = 1;
    sceneBindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    sceneBindings[2].binding = 2;
    sceneBindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    sceneBindings[2].descriptorCount = 1;
    sceneBindings[2].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo sceneLayoutInfo{};
    sceneLayoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sceneLayoutInfo.bindingCount = 3;
    sceneLayoutInfo.pBindings = sceneBindings;

    checkVk(
        vkCreateDescriptorSetLayout(dev, &sceneLayoutInfo, nullptr, &state.sceneSetLayout),
        "vkCreateDescriptorSetLayout(scene)"
    );

    VkDescriptorSetLayoutBinding modelBindings[2]{};
    modelBindings[0].binding = 0;
    modelBindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    modelBindings[0].descriptorCount = 1;
    modelBindings[0].stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS;

    modelBindings[1].binding = 1;
    modelBindings[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    modelBindings[1].descriptorCount = 1;
    modelBindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo modelLayoutInfo{};
    modelLayoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    modelLayoutInfo.bindingCount = 2;
    modelLayoutInfo.pBindings = modelBindings;

    checkVk(
        vkCreateDescriptorSetLayout(dev, &modelLayoutInfo, nullptr, &state.modelSetLayout),
        "vkCreateDescriptorSetLayout(model)"
    );

    VkDescriptorSetLayoutBinding shadowBinding{};
    shadowBinding.binding = 0;
    shadowBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    shadowBinding.descriptorCount = 1;
    shadowBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutCreateInfo shadowLayoutInfo{};
    shadowLayoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    shadowLayoutInfo.bindingCount = 1;
    shadowLayoutInfo.pBindings = &shadowBinding;
    checkVk(vkCreateDescriptorSetLayout(dev, &shadowLayoutInfo, nullptr, &state.shadowSetLayout),
            "vkCreateDescriptorSetLayout(shadow)");

    const VkDescriptorPoolSize poolSizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2}
    };

    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = 3;
    poolInfo.poolSizeCount = static_cast<uint32_t>(std::size(poolSizes));
    poolInfo.pPoolSizes = poolSizes;

    checkVk(
        vkCreateDescriptorPool(dev, &poolInfo, nullptr, &state.descPool),
        "vkCreateDescriptorPool"
    );

    VkDescriptorSetAllocateInfo sceneAllocateInfo{};
    sceneAllocateInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    sceneAllocateInfo.descriptorPool = state.descPool;
    sceneAllocateInfo.descriptorSetCount = 1;
    sceneAllocateInfo.pSetLayouts = &state.sceneSetLayout;

    checkVk(
        vkAllocateDescriptorSets(dev, &sceneAllocateInfo, &state.sceneDescSet),
        "vkAllocateDescriptorSets(scene)"
    );

    const VkDescriptorBufferInfo sceneBufferInfos[3] = {
        {state.sceneUboBuf, 0, sizeof(SceneUBO)},
        {state.pointSsboBuf, 0, sizeof(PointLight) * MAX_POINT_LIGHTS},
        {state.spotSsboBuf, 0, sizeof(SpotLight) * MAX_SPOT_LIGHTS}
    };

    VkWriteDescriptorSet sceneWrites[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        sceneWrites[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        sceneWrites[i].dstSet = state.sceneDescSet;
        sceneWrites[i].dstBinding = i;
        sceneWrites[i].descriptorCount = 1;
        sceneWrites[i].descriptorType = i == 0
            ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
            : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        sceneWrites[i].pBufferInfo = &sceneBufferInfos[i];
    }

    vkUpdateDescriptorSets(dev, 3, sceneWrites, 0, nullptr);

    VkDescriptorSetAllocateInfo modelAllocateInfo{};
    modelAllocateInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    modelAllocateInfo.descriptorPool = state.descPool;
    modelAllocateInfo.descriptorSetCount = 1;
    modelAllocateInfo.pSetLayouts = &state.modelSetLayout;

    checkVk(
        vkAllocateDescriptorSets(dev, &modelAllocateInfo, &state.modelDescSet),
        "vkAllocateDescriptorSets(model)"
    );

    VkDescriptorBufferInfo modelBufferInfo{};
    modelBufferInfo.buffer = state.modelUboBuf;
    modelBufferInfo.offset = 0;
    modelBufferInfo.range = sizeof(ModelUBO);

    VkDescriptorImageInfo imageInfo{};
    imageInfo.sampler = state.texture.sampler;
    imageInfo.imageView = state.texture.view;
    imageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkWriteDescriptorSet modelWrites[2]{};
    modelWrites[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    modelWrites[0].dstSet = state.modelDescSet;
    modelWrites[0].dstBinding = 0;
    modelWrites[0].descriptorCount = 1;
    modelWrites[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    modelWrites[0].pBufferInfo = &modelBufferInfo;

    modelWrites[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    modelWrites[1].dstSet = state.modelDescSet;
    modelWrites[1].dstBinding = 1;
    modelWrites[1].descriptorCount = 1;
    modelWrites[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    modelWrites[1].pImageInfo = &imageInfo;

    vkUpdateDescriptorSets(dev, 2, modelWrites, 0, nullptr);

    VkDescriptorSetAllocateInfo shadowAllocateInfo{};
    shadowAllocateInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    shadowAllocateInfo.descriptorPool = state.descPool;
    shadowAllocateInfo.descriptorSetCount = 1;
    shadowAllocateInfo.pSetLayouts = &state.shadowSetLayout;
    checkVk(vkAllocateDescriptorSets(dev, &shadowAllocateInfo, &state.shadowDescSet),
            "vkAllocateDescriptorSets(shadow)");

    VkDescriptorImageInfo shadowImageInfo{};
    shadowImageInfo.sampler = state.shadowSampler;
    shadowImageInfo.imageView = state.shadowView;
    shadowImageInfo.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    VkWriteDescriptorSet shadowWrite{};
    shadowWrite.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    shadowWrite.dstSet = state.shadowDescSet;
    shadowWrite.dstBinding = 0;
    shadowWrite.descriptorCount = 1;
    shadowWrite.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    shadowWrite.pImageInfo = &shadowImageInfo;
    vkUpdateDescriptorSets(dev, 1, &shadowWrite, 0, nullptr);
}

void createPipelineLayouts() {
    VkDescriptorSetLayout mainLayouts[] = {
        state.sceneSetLayout, state.modelSetLayout, state.shadowSetLayout
    };
    VkPipelineLayoutCreateInfo mainInfo{};
    mainInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    mainInfo.setLayoutCount = 3;
    mainInfo.pSetLayouts = mainLayouts;
    checkVk(vkCreatePipelineLayout(device(), &mainInfo, nullptr, &state.mainPipelineLayout),
            "vkCreatePipelineLayout(main)");

    VkDescriptorSetLayout lightLayouts[] = {state.sceneSetLayout, state.modelSetLayout};
    VkPipelineLayoutCreateInfo lightInfo{};
    lightInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    lightInfo.setLayoutCount = 2;
    lightInfo.pSetLayouts = lightLayouts;
    checkVk(vkCreatePipelineLayout(device(), &lightInfo, nullptr, &state.lightPipelineLayout),
            "vkCreatePipelineLayout(light)");

    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    pushRange.offset = 0;
    pushRange.size = sizeof(glm::mat4);
    VkPipelineLayoutCreateInfo shadowInfo{};
    shadowInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    shadowInfo.setLayoutCount = 1;
    shadowInfo.pSetLayouts = &state.modelSetLayout;
    shadowInfo.pushConstantRangeCount = 1;
    shadowInfo.pPushConstantRanges = &pushRange;
    checkVk(vkCreatePipelineLayout(device(), &shadowInfo, nullptr, &state.shadowPipelineLayout),
            "vkCreatePipelineLayout(shadow)");
}

void createPersistentBuffers() {
    createBuffer(
        sizeof(SceneUBO),
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        VMA_MEMORY_USAGE_CPU_TO_GPU,
        state.sceneUboBuf,
        state.sceneUboAlloc,
        &state.sceneUboMapped
    );

    createBuffer(
        sizeof(PointLight) * MAX_POINT_LIGHTS,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VMA_MEMORY_USAGE_CPU_TO_GPU,
        state.pointSsboBuf,
        state.pointSsboAlloc,
        &state.pointSsboMapped
    );

    createBuffer(
        sizeof(SpotLight) * MAX_SPOT_LIGHTS,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VMA_MEMORY_USAGE_CPU_TO_GPU,
        state.spotSsboBuf,
        state.spotSsboAlloc,
        &state.spotSsboMapped
    );

    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(graphics::internal::context.physical_device, &properties);
    state.modelUboStride = alignUp(
        sizeof(ModelUBO),
        properties.limits.minUniformBufferOffsetAlignment
    );
    state.modelUboTotalSize = state.modelUboStride * MAX_OBJECTS;

    if (state.modelUboTotalSize > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("Dynamic UBO is too large for Vulkan dynamic offsets");
    }

    createBuffer(
        state.modelUboTotalSize,
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        VMA_MEMORY_USAGE_CPU_TO_GPU,
        state.modelUboBuf,
        state.modelUboAlloc,
        &state.modelUboMapped
    );
}

void createUploadCommandPool() {
    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT |
                     VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = graphics::internal::context.graphics_queue_index;

    checkVk(
        vkCreateCommandPool(device(), &poolInfo, nullptr, &state.uploadCommandPool),
        "vkCreateCommandPool(upload)"
    );
}

} // namespace

namespace application {

bool initialize() {
    try {
        std::cout << "[Init] Creating upload command pool...\n";
        createUploadCommandPool();

        std::cout << "[Init] Loading the shared texture...\n";
        createTexture(TEXTURE_FILE, {35, 100, 180, 255}, state.texture);

        std::cout << "[Init] Generating sphere geometry...\n";
        generateSphere(state.sphereVerts, state.sphereIndices, 48, 64);
        uploadGeometry(
            state.sphereVerts,
            state.sphereIndices,
            state.sphereVB,
            state.sphereVBA,
            state.sphereIB,
            state.sphereIBA
        );

        generateCube(state.cubeVerts, state.cubeIndices);
        uploadGeometry(state.cubeVerts, state.cubeIndices,
                       state.cubeVB, state.cubeVBA, state.cubeIB, state.cubeIBA);

        generatePlane(state.planeVerts, state.planeIndices);
        uploadGeometry(state.planeVerts, state.planeIndices,
                       state.planeVB, state.planeVBA, state.planeIB, state.planeIBA);

        createShadowResources();

        state.objects.resize(PLANET_COUNT);
        state.objects[0].position = glm::vec3(-2.0f, 0.0f, 0.0f);
        state.objects[1].position = glm::vec3(0.0f, 0.0f, 0.0f);
        state.objects[2].position = glm::vec3(2.0f, 0.0f, 0.0f);

        // Текстура сама задает цвет поверхности, поэтому albedo оставляем белым.
        for (ObjectState& object : state.objects) {
            object.material.albedo = glm::vec4(1.0f);
            object.material.specularColor = glm::vec4(0.25f, 0.25f, 0.25f, 1.0f);
            object.material.shininess = 32.0f;
        }

        PointLight pointLight{};
        pointLight.position = glm::vec4(0.0f, 1.5f, 0.0f, 1.0f);
        pointLight.color = glm::vec4(1.0f, 0.3f, 0.2f, 1.0f);
        pointLight.intensity = 4.0f;
        state.pointLights.push_back(pointLight);

        SpotLight spotLight{};
        spotLight.position = glm::vec4(0.0f, 3.0f, 0.0f, 1.0f);
        spotLight.direction = glm::vec4(0.0f, -1.0f, 0.0f, 0.0f);
        spotLight.color = glm::vec4(1.0f);
        spotLight.innerCutoff = 0.9f;
        spotLight.outerCutoff = 0.7f;
        spotLight.intensity = 2.0f;
        state.spotLights.push_back(spotLight);

        createPersistentBuffers();
        createDescriptorLayoutsAndSets();
        createPipelineLayouts();

        std::cout << "[Init] Creating main pipeline...\n";
        state.mainPipeline = createPipeline(
            "shader.vert.spv", "shader.frag.spv", state.mainPipelineLayout, true
        );

        std::cout << "[Init] Creating shadow pipeline (Vulkan Dynamic Rendering)...\n";
        state.shadowPipeline = createShadowPipeline();

        std::cout << "[Init] Creating light pipeline...\n";
        state.lightPipeline = createPipeline(
            "light.vert.spv",
            "light.frag.spv",
            state.lightPipelineLayout,
            false
        );

        std::cout << "[Init] Success! Shadow mapping and floor are ready.\n";
        return true;
    }
    catch (const std::exception& exception) {
        std::cerr << "[Init] ERROR: " << exception.what() << "\n";
        shutdown();
        return false;
    }
}

void shutdown() {
    VkDevice dev = device();
    VmaAllocator alloc = allocator();

    if (dev == VK_NULL_HANDLE) {
        return;
    }

    vkDeviceWaitIdle(dev);

    if (state.mainPipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(dev, state.mainPipeline, nullptr);
        state.mainPipeline = VK_NULL_HANDLE;
    }
    if (state.lightPipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(dev, state.lightPipeline, nullptr);
        state.lightPipeline = VK_NULL_HANDLE;
    }
    if (state.shadowPipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(dev, state.shadowPipeline, nullptr);
        state.shadowPipeline = VK_NULL_HANDLE;
    }
    if (state.shadowPipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(dev, state.shadowPipelineLayout, nullptr);
        state.shadowPipelineLayout = VK_NULL_HANDLE;
    }
    if (state.mainPipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(dev, state.mainPipelineLayout, nullptr);
        state.mainPipelineLayout = VK_NULL_HANDLE;
    }
    if (state.lightPipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(dev, state.lightPipelineLayout, nullptr);
        state.lightPipelineLayout = VK_NULL_HANDLE;
    }
    if (state.descPool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(dev, state.descPool, nullptr);
        state.descPool = VK_NULL_HANDLE;
    }
    if (state.sceneSetLayout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(dev, state.sceneSetLayout, nullptr);
        state.sceneSetLayout = VK_NULL_HANDLE;
    }
    if (state.modelSetLayout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(dev, state.modelSetLayout, nullptr);
        state.modelSetLayout = VK_NULL_HANDLE;
    }
    if (state.shadowSetLayout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(dev, state.shadowSetLayout, nullptr);
        state.shadowSetLayout = VK_NULL_HANDLE;
    }

    if (state.sceneUboBuf != VK_NULL_HANDLE) {
        vmaDestroyBuffer(alloc, state.sceneUboBuf, state.sceneUboAlloc);
        state.sceneUboBuf = VK_NULL_HANDLE;
    }
    if (state.pointSsboBuf != VK_NULL_HANDLE) {
        vmaDestroyBuffer(alloc, state.pointSsboBuf, state.pointSsboAlloc);
        state.pointSsboBuf = VK_NULL_HANDLE;
    }
    if (state.spotSsboBuf != VK_NULL_HANDLE) {
        vmaDestroyBuffer(alloc, state.spotSsboBuf, state.spotSsboAlloc);
        state.spotSsboBuf = VK_NULL_HANDLE;
    }
    if (state.modelUboBuf != VK_NULL_HANDLE) {
        vmaDestroyBuffer(alloc, state.modelUboBuf, state.modelUboAlloc);
        state.modelUboBuf = VK_NULL_HANDLE;
    }

    if (state.sphereVB != VK_NULL_HANDLE) {
        vmaDestroyBuffer(alloc, state.sphereVB, state.sphereVBA);
        state.sphereVB = VK_NULL_HANDLE;
    }
    if (state.sphereIB != VK_NULL_HANDLE) {
        vmaDestroyBuffer(alloc, state.sphereIB, state.sphereIBA);
        state.sphereIB = VK_NULL_HANDLE;
    }
    if (state.cubeVB != VK_NULL_HANDLE) {
        vmaDestroyBuffer(alloc, state.cubeVB, state.cubeVBA);
        state.cubeVB = VK_NULL_HANDLE;
    }
    if (state.cubeIB != VK_NULL_HANDLE) {
        vmaDestroyBuffer(alloc, state.cubeIB, state.cubeIBA);
        state.cubeIB = VK_NULL_HANDLE;
    }

    if (state.planeVB != VK_NULL_HANDLE) {
        vmaDestroyBuffer(alloc, state.planeVB, state.planeVBA);
        state.planeVB = VK_NULL_HANDLE;
    }
    if (state.planeIB != VK_NULL_HANDLE) {
        vmaDestroyBuffer(alloc, state.planeIB, state.planeIBA);
        state.planeIB = VK_NULL_HANDLE;
    }

    if (state.shadowSampler != VK_NULL_HANDLE) {
        vkDestroySampler(dev, state.shadowSampler, nullptr);
        state.shadowSampler = VK_NULL_HANDLE;
    }
    if (state.shadowView != VK_NULL_HANDLE) {
        vkDestroyImageView(dev, state.shadowView, nullptr);
        state.shadowView = VK_NULL_HANDLE;
    }
    if (state.shadowImage != VK_NULL_HANDLE) {
        vmaDestroyImage(alloc, state.shadowImage, state.shadowAllocation);
        state.shadowImage = VK_NULL_HANDLE;
        state.shadowAllocation = VK_NULL_HANDLE;
    }

    if (state.texture.sampler != VK_NULL_HANDLE) {
        vkDestroySampler(dev, state.texture.sampler, nullptr);
        state.texture.sampler = VK_NULL_HANDLE;
    }
    if (state.texture.view != VK_NULL_HANDLE) {
        vkDestroyImageView(dev, state.texture.view, nullptr);
        state.texture.view = VK_NULL_HANDLE;
    }
    if (state.texture.image != VK_NULL_HANDLE) {
        vmaDestroyImage(alloc, state.texture.image, state.texture.allocation);
        state.texture.image = VK_NULL_HANDLE;
        state.texture.allocation = VK_NULL_HANDLE;
    }

    if (state.uploadCommandPool != VK_NULL_HANDLE) {
        vkDestroyCommandPool(dev, state.uploadCommandPool, nullptr);
        state.uploadCommandPool = VK_NULL_HANDLE;
    }
}

void update(double time) {
    const float deltaTime = static_cast<float>(time - state.lastTime);
    state.lastTime = time;

    for (uint32_t i = 0; i < PLANET_COUNT; ++i) {
        ObjectState& object = state.objects[i];
        if (object.animate) {
            object.orbitAngle += deltaTime * object.animSpeed;
            object.position.x = object.orbitRadius * std::cos(object.orbitAngle);
            object.position.z = object.orbitRadius * std::sin(object.orbitAngle);
            object.position.y = object.orbitHeight;
            object.rotation.y = glm::degrees(object.orbitAngle);
        }
    }

    ImGui::Begin("Lab 4 - Shadow Mapping");
    ImGui::SliderFloat("Orthographic projection area", &state.shadowArea, 3.0f, 18.0f, "%.1f");
    ImGui::SliderFloat("Depth bias", &state.depthBias, 0.0f, 5.0f, "%.2f");

    if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat("Yaw", &state.camera.yaw, -180.0f, 180.0f);
        ImGui::SliderFloat("Pitch", &state.camera.pitch, -89.0f, 89.0f);
        ImGui::SliderFloat("FOV", &state.camera.fov, 10.0f, 120.0f);

        glm::vec3 direction;
        direction.x = std::cos(glm::radians(state.camera.yaw)) *
                      std::cos(glm::radians(state.camera.pitch));
        direction.y = std::sin(glm::radians(state.camera.pitch));
        direction.z = std::sin(glm::radians(state.camera.yaw)) *
                      std::cos(glm::radians(state.camera.pitch));
        state.camera.position = state.camera.target - glm::normalize(direction) * 6.0f;
    }

    if (ImGui::CollapsingHeader("Directional Light")) {
        ImGui::DragFloat3(
            "Direction",
            glm::value_ptr(state.sceneData.dirLight.direction),
            0.1f
        );
        ImGui::ColorEdit4(
            "Color",
            glm::value_ptr(state.sceneData.dirLight.color)
        );
    }

    ImGui::ColorEdit4("Ambient light", glm::value_ptr(state.sceneData.ambientColor));

    if (ImGui::CollapsingHeader("Point Lights")) {
        if (state.pointLights.size() < MAX_POINT_LIGHTS) {
            if (ImGui::Button("Add Point Light")) {
                state.pointLights.push_back(PointLight{});
            }
        }
        else {
            ImGui::TextDisabled("Maximum: %u point lights", MAX_POINT_LIGHTS);
        }

        for (int i = 0; i < static_cast<int>(state.pointLights.size()); ++i) {
            ImGui::PushID(i);
            if (ImGui::Button("X")) {
                state.pointLights.erase(state.pointLights.begin() + i);
                ImGui::PopID();
                break;
            }
            ImGui::SameLine();
            ImGui::Text("Point light %d", i + 1);
            ImGui::DragFloat3("Position", glm::value_ptr(state.pointLights[i].position), 0.05f);
            ImGui::ColorEdit3("Color", glm::value_ptr(state.pointLights[i].color));
            ImGui::DragFloat(
                "Intensity", &state.pointLights[i].intensity,
                0.05f, 0.0f, 100.0f, "%.2f"
            );
            ImGui::PopID();
        }
    }

    if (ImGui::CollapsingHeader("Spot Lights")) {
        if (state.spotLights.size() < MAX_SPOT_LIGHTS) {
            if (ImGui::Button("Add Spot Light")) {
                state.spotLights.push_back(SpotLight{});
            }
        }
        else {
            ImGui::TextDisabled("Maximum: %u spot lights", MAX_SPOT_LIGHTS);
        }

        for (int i = 0; i < static_cast<int>(state.spotLights.size()); ++i) {
            ImGui::PushID(i + 1000);
            if (ImGui::Button("X")) {
                state.spotLights.erase(state.spotLights.begin() + i);
                ImGui::PopID();
                break;
            }
            ImGui::SameLine();
            ImGui::Text("Spotlight %d", i + 1);
            ImGui::DragFloat3("Position", glm::value_ptr(state.spotLights[i].position), 0.05f);
            ImGui::DragFloat3(
                "Direction", glm::value_ptr(state.spotLights[i].direction),
                0.02f, -1.0f, 1.0f
            );
            ImGui::ColorEdit3("Color", glm::value_ptr(state.spotLights[i].color));
            ImGui::DragFloat(
                "Intensity", &state.spotLights[i].intensity,
                0.05f, 0.0f, 100.0f, "%.2f"
            );

            float innerAngle = glm::degrees(std::acos(glm::clamp(
                state.spotLights[i].innerCutoff, -1.0f, 1.0f
            )));
            float outerAngle = glm::degrees(std::acos(glm::clamp(
                state.spotLights[i].outerCutoff, -1.0f, 1.0f
            )));

            ImGui::SliderFloat("Inner cone angle", &innerAngle, 1.0f, 85.0f, "%.1f deg");
            ImGui::SliderFloat("Outer cone angle", &outerAngle, 1.0f, 89.0f, "%.1f deg");

            if (outerAngle <= innerAngle) {
                outerAngle = std::min(innerAngle + 0.5f, 89.0f);
            }
            state.spotLights[i].innerCutoff = std::cos(glm::radians(innerAngle));
            state.spotLights[i].outerCutoff = std::cos(glm::radians(outerAngle));
            ImGui::PopID();
        }
    }

    if (ImGui::CollapsingHeader("Planet transforms", ImGuiTreeNodeFlags_DefaultOpen)) {
        for (uint32_t i = 0; i < PLANET_COUNT; ++i) {
            ImGui::PushID(static_cast<int>(3000 + i));
            ImGui::Text("Sphere %u", i + 1);
            ImGui::DragFloat3("Position", glm::value_ptr(state.objects[i].position), 0.05f);
            ImGui::DragFloat3("Rotation", glm::value_ptr(state.objects[i].rotation), 1.0f);
            ImGui::DragFloat3(
                "Scale", glm::value_ptr(state.objects[i].scale),
                0.05f, 0.05f, 10.0f
            );
            ImGui::Checkbox("Animate orbit", &state.objects[i].animate);

            if (state.objects[i].animate) {
                ImGui::SliderFloat("Speed", &state.objects[i].animSpeed, 0.1f, 5.0f);
                ImGui::SliderFloat("Orbit radius", &state.objects[i].orbitRadius, 0.5f, 5.0f);
                ImGui::SliderFloat("Orbit height", &state.objects[i].orbitHeight, -3.0f, 3.0f);
            }
            ImGui::PopID();
        }
    }

    if (ImGui::CollapsingHeader("Material")) {
        ImGui::TextDisabled("The same image texture is applied to all three spheres.");
        for (uint32_t i = 0; i < PLANET_COUNT; ++i) {
            ImGui::PushID(static_cast<int>(2000 + i));
            ImGui::Text("Sphere %u", i + 1);
            ImGui::ColorEdit4("Albedo tint", glm::value_ptr(state.objects[i].material.albedo));
            ImGui::ColorEdit4("Specular", glm::value_ptr(state.objects[i].material.specularColor));
            ImGui::SliderFloat("Shininess", &state.objects[i].material.shininess, 1.0f, 256.0f);
            ImGui::PopID();
        }
    }

    ImGui::Checkbox("Show light source", &state.showLights);
    ImGui::End();

    const VkExtent2D extent = graphics::internal::context.swapchain_extent;
    const float aspect = extent.height == 0
        ? 1.0f
        : static_cast<float>(extent.width) / static_cast<float>(extent.height);

    const glm::mat4 view = glm::lookAt(
        state.camera.position,
        state.camera.target,
        state.camera.up
    );

    glm::mat4 projection = glm::perspective(
        glm::radians(state.camera.fov), aspect, 0.1f, 100.0f
    );
    projection[1][1] *= -1.0f;

    state.sceneData.viewProj = projection * view;
    state.sceneData.cameraPos = glm::vec4(state.camera.position, 1.0f);

    glm::vec3 lightDirection = glm::vec3(state.sceneData.dirLight.direction);
    if (glm::length(lightDirection) < 0.001f) {
        lightDirection = glm::vec3(-0.5f, -1.0f, -0.5f);
    }
    lightDirection = glm::normalize(lightDirection);
    const glm::vec3 lightTarget(0.0f, -0.5f, 0.0f);
    const glm::vec3 lightPosition = lightTarget - lightDirection * 18.0f;
    const glm::vec3 lightUp = std::abs(glm::dot(lightDirection, glm::vec3(0, 1, 0))) > 0.98f
        ? glm::vec3(0, 0, 1) : glm::vec3(0, 1, 0);
    const glm::mat4 lightView = glm::lookAt(lightPosition, lightTarget, lightUp);
    glm::mat4 lightProjection = glm::orthoRH_ZO(
        -state.shadowArea, state.shadowArea, -state.shadowArea, state.shadowArea, 0.1f, 45.0f
    );
    lightProjection[1][1] *= -1.0f;
    state.sceneData.lightSpaceMatrix = lightProjection * lightView;

    state.sceneData.pointCount = static_cast<int>(std::min(
        state.pointLights.size(), static_cast<size_t>(MAX_POINT_LIGHTS)
    ));
    state.sceneData.spotCount = static_cast<int>(std::min(
        state.spotLights.size(), static_cast<size_t>(MAX_SPOT_LIGHTS)
    ));

    std::memcpy(state.sceneUboMapped, &state.sceneData, sizeof(SceneUBO));
    flushAllocation(state.sceneUboAlloc, 0, sizeof(SceneUBO));

    if (state.sceneData.pointCount > 0) {
        const VkDeviceSize bytes =
            static_cast<VkDeviceSize>(state.sceneData.pointCount) * sizeof(PointLight);
        std::memcpy(state.pointSsboMapped, state.pointLights.data(), static_cast<size_t>(bytes));
        flushAllocation(state.pointSsboAlloc, 0, bytes);
    }

    if (state.sceneData.spotCount > 0) {
        const VkDeviceSize bytes =
            static_cast<VkDeviceSize>(state.sceneData.spotCount) * sizeof(SpotLight);
        std::memcpy(state.spotSsboMapped, state.spotLights.data(), static_cast<size_t>(bytes));
        flushAllocation(state.spotSsboAlloc, 0, bytes);
    }

    for (uint32_t i = 0; i < MAX_OBJECTS; ++i) {
        ModelUBO model{};

        if (i < PLANET_COUNT) {
            const ObjectState& object = state.objects[i];
            model.model = glm::translate(glm::mat4(1.0f), object.position);
            model.model = glm::rotate(
                model.model, glm::radians(object.rotation.x), glm::vec3(1, 0, 0)
            );
            model.model = glm::rotate(
                model.model, glm::radians(object.rotation.y), glm::vec3(0, 1, 0)
            );
            model.model = glm::rotate(
                model.model, glm::radians(object.rotation.z), glm::vec3(0, 0, 1)
            );
            model.model = glm::scale(model.model, object.scale);
            model.material = object.material;
        }
        else if (i == 3 && !state.pointLights.empty()) {
            model.model = glm::translate(
                glm::mat4(1.0f), glm::vec3(state.pointLights[0].position)
            );
            model.model = glm::scale(model.model, glm::vec3(0.12f));
            model.material.albedo = state.pointLights[0].color;
            model.material.specularColor = glm::vec4(0.0f);
            model.material.shininess = 1.0f;
        }
        else if (i == 4) {
            model.model = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, -1.08f, 0.0f));
            model.model = glm::scale(model.model, glm::vec3(14.0f, 1.0f, 14.0f));
            // alpha=0 tells the fragment shader to use a flat floor color, not the planet map.
            model.material.albedo = glm::vec4(0.28f, 0.31f, 0.36f, 0.0f);
            model.material.specularColor = glm::vec4(0.08f, 0.08f, 0.08f, 1.0f);
            model.material.shininess = 8.0f;
        }
        else {
            model.model = glm::scale(glm::mat4(1.0f), glm::vec3(0.001f));
        }

        const VkDeviceSize offset = state.modelUboStride * i;
        auto* destination = static_cast<unsigned char*>(state.modelUboMapped) + offset;
        std::memcpy(destination, &model, sizeof(ModelUBO));
    }
    flushAllocation(state.modelUboAlloc, 0, state.modelUboTotalSize);
}

void render(const graphics::internal::FrameData& frameData) {
    VkCommandBuffer commandBuffer = frameData.command_buffer;
    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    checkVk(vkBeginCommandBuffer(commandBuffer, &beginInfo), "vkBeginCommandBuffer(frame)");

    // Pass 1: render depth from the directional light using Vulkan 1.3 Dynamic Rendering.
    VkImageMemoryBarrier toDepth{};
    toDepth.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toDepth.srcAccessMask = (state.shadowLayout == VK_IMAGE_LAYOUT_UNDEFINED) ? 0 : VK_ACCESS_SHADER_READ_BIT;
    toDepth.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    toDepth.oldLayout = state.shadowLayout;
    toDepth.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    toDepth.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toDepth.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toDepth.image = state.shadowImage;
    toDepth.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    toDepth.subresourceRange.levelCount = 1;
    toDepth.subresourceRange.layerCount = 1;
    vkCmdPipelineBarrier(commandBuffer,
        state.shadowLayout == VK_IMAGE_LAYOUT_UNDEFINED ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
        0, 0, nullptr, 0, nullptr, 1, &toDepth);

    VkRenderingAttachmentInfo depthAttachment{};
    depthAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    depthAttachment.imageView = state.shadowView;
    depthAttachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    depthAttachment.clearValue.depthStencil = {1.0f, 0};

    VkRenderingInfo renderingInfo{};
    renderingInfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    renderingInfo.renderArea.extent = {state.shadowResolution, state.shadowResolution};
    renderingInfo.layerCount = 1;
    renderingInfo.pDepthAttachment = &depthAttachment;
    vkCmdBeginRendering(commandBuffer, &renderingInfo);

    vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, state.shadowPipeline);
    vkCmdSetDepthBias(commandBuffer, state.depthBias, 0.0f, state.depthBias);
    const VkDeviceSize vertexOffset = 0;
    vkCmdBindVertexBuffers(commandBuffer, 0, 1, &state.sphereVB, &vertexOffset);
    vkCmdBindIndexBuffer(commandBuffer, state.sphereIB, 0, VK_INDEX_TYPE_UINT32);

    for (uint32_t i = 0; i < PLANET_COUNT; ++i) {
        const uint32_t dynamicOffset = static_cast<uint32_t>(state.modelUboStride * i);
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
            state.shadowPipelineLayout, 0, 1, &state.modelDescSet, 1, &dynamicOffset);
        vkCmdPushConstants(commandBuffer, state.shadowPipelineLayout, VK_SHADER_STAGE_VERTEX_BIT,
            0, sizeof(glm::mat4), &state.sceneData.lightSpaceMatrix);
        vkCmdDrawIndexed(commandBuffer, static_cast<uint32_t>(state.sphereIndices.size()), 1, 0, 0, 0);
    }

    // The floor is included in the depth pass so it can also occlude other geometry.
    vkCmdBindVertexBuffers(commandBuffer, 0, 1, &state.planeVB, &vertexOffset);
    vkCmdBindIndexBuffer(commandBuffer, state.planeIB, 0, VK_INDEX_TYPE_UINT32);
    const uint32_t floorOffset = static_cast<uint32_t>(state.modelUboStride * 4);
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
        state.shadowPipelineLayout, 0, 1, &state.modelDescSet, 1, &floorOffset);
    vkCmdPushConstants(commandBuffer, state.shadowPipelineLayout, VK_SHADER_STAGE_VERTEX_BIT,
        0, sizeof(glm::mat4), &state.sceneData.lightSpaceMatrix);
    vkCmdDrawIndexed(commandBuffer, static_cast<uint32_t>(state.planeIndices.size()), 1, 0, 0, 0);

    vkCmdEndRendering(commandBuffer);

    VkImageMemoryBarrier toSample{};
    toSample.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toSample.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    toSample.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    toSample.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    toSample.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    toSample.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toSample.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toSample.image = state.shadowImage;
    toSample.subresourceRange = toDepth.subresourceRange;
    vkCmdPipelineBarrier(commandBuffer,
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &toSample);
    state.shadowLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

    // Pass 2: regular scene render pass, now sampling the completed shadow map.
    VkClearValue clearValues[2]{};
    clearValues[0].color = {{0.035f, 0.045f, 0.065f, 1.0f}};
    clearValues[1].depthStencil = {1.0f, 0};
    VkRenderPassBeginInfo renderPassInfo{};
    renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    renderPassInfo.renderPass = graphics::internal::context.render_pass;
    renderPassInfo.framebuffer = frameData.framebuffer;
    renderPassInfo.renderArea.extent = graphics::internal::context.swapchain_extent;
    renderPassInfo.clearValueCount = 2;
    renderPassInfo.pClearValues = clearValues;
    vkCmdBeginRenderPass(commandBuffer, &renderPassInfo, VK_SUBPASS_CONTENTS_INLINE);

    vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, state.mainPipeline);
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
        state.mainPipelineLayout, 0, 1, &state.sceneDescSet, 0, nullptr);
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
        state.mainPipelineLayout, 2, 1, &state.shadowDescSet, 0, nullptr);

    vkCmdBindVertexBuffers(commandBuffer, 0, 1, &state.sphereVB, &vertexOffset);
    vkCmdBindIndexBuffer(commandBuffer, state.sphereIB, 0, VK_INDEX_TYPE_UINT32);
    for (uint32_t i = 0; i < PLANET_COUNT; ++i) {
        const uint32_t dynamicOffset = static_cast<uint32_t>(state.modelUboStride * i);
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
            state.mainPipelineLayout, 1, 1, &state.modelDescSet, 1, &dynamicOffset);
        vkCmdDrawIndexed(commandBuffer, static_cast<uint32_t>(state.sphereIndices.size()), 1, 0, 0, 0);
    }

    // Flat floor receives the projected shadows.
    vkCmdBindVertexBuffers(commandBuffer, 0, 1, &state.planeVB, &vertexOffset);
    vkCmdBindIndexBuffer(commandBuffer, state.planeIB, 0, VK_INDEX_TYPE_UINT32);
    const uint32_t floorDynamicOffset = static_cast<uint32_t>(state.modelUboStride * 4);
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
        state.mainPipelineLayout, 1, 1, &state.modelDescSet, 1, &floorDynamicOffset);
    vkCmdDrawIndexed(commandBuffer, static_cast<uint32_t>(state.planeIndices.size()), 1, 0, 0, 0);

    if (state.showLights && !state.pointLights.empty()) {
        vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, state.lightPipeline);
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
            state.lightPipelineLayout, 0, 1, &state.sceneDescSet, 0, nullptr);
        vkCmdBindVertexBuffers(commandBuffer, 0, 1, &state.cubeVB, &vertexOffset);
        vkCmdBindIndexBuffer(commandBuffer, state.cubeIB, 0, VK_INDEX_TYPE_UINT32);
        const uint32_t lightDynamicOffset = static_cast<uint32_t>(state.modelUboStride * 3);
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
            state.lightPipelineLayout, 1, 1, &state.modelDescSet, 1, &lightDynamicOffset);
        vkCmdDrawIndexed(commandBuffer, static_cast<uint32_t>(state.cubeIndices.size()), 1, 0, 0, 0);
    }

    vkCmdEndRenderPass(commandBuffer);
    checkVk(vkEndCommandBuffer(commandBuffer), "vkEndCommandBuffer(frame)");
}

} // namespace application
