#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_vulkan.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "geometry.hpp"
#include "image.hpp"
#include "math.hpp"

namespace {

using namespace cg;

constexpr uint32_t WIDTH = 1000;
constexpr uint32_t HEIGHT = 700;
constexpr int MAX_FRAMES_IN_FLIGHT = 1;
constexpr uint32_t MODEL_COUNT = 3;
constexpr uint32_t SHADOW_SIZE = 2048;
constexpr float PI = 3.14159265358979323846f;

std::vector<char> readFile(const std::string& filename) {
    std::ifstream file(filename, std::ios::ate | std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open file: " + filename);
    size_t size = static_cast<size_t>(file.tellg());
    std::vector<char> buffer(size);
    file.seekg(0);
    file.read(buffer.data(), static_cast<std::streamsize>(size));
    return buffer;
}

struct QueueFamilies {
    uint32_t graphics = UINT32_MAX, present = UINT32_MAX;
};

struct SwapSupport {
    VkSurfaceCapabilitiesKHR capabilities{};
    std::vector<VkSurfaceFormatKHR> formats;
    std::vector<VkPresentModeKHR> modes;
};

// std140 layout shared with both shaders.
struct alignas(16) SceneUniform {
    Mat4 viewProjection;
    Mat4 lightViewProjection;
    alignas(16) std::array<float, 4> cameraPosition;
    alignas(16) std::array<float, 4> lightDirection;
    alignas(16) std::array<float, 4> lightColor;
    alignas(16) std::array<float, 4> ambientColor;
    alignas(16) std::array<float, 4> shadowSettings;
};
struct alignas(16) ModelUniform {
    Mat4 model;
    alignas(16) std::array<float, 4> specularColor;
};
static_assert(offsetof(SceneUniform, cameraPosition) == 128);
static_assert(sizeof(SceneUniform) == 208);
static_assert(offsetof(ModelUniform, specularColor) == 64);
static_assert(sizeof(ModelUniform) == 80);

struct MeshRange {
    uint32_t indexCount;
    uint32_t firstIndex;
    int32_t vertexOffset;
};

class Application {
public:
    void run() {
        try {
            initWindow();
            initVulkan();
            initImGui();
            mainLoop();
        } catch (...) {
            cleanup();
            throw;
        }
        cleanup();
    }

private:
    GLFWwindow* window = nullptr;
    VkInstance instance = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue graphicsQueue = VK_NULL_HANDLE;
    VkQueue presentQueue = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkFormat swapFormat{};
    VkExtent2D swapExtent{};
    std::vector<VkImage> swapImages;
    std::vector<VkImageView> swapViews;
    std::vector<VkFramebuffer> framebuffers;
    VkRenderPass renderPass = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;

    VkCommandPool commandPool = VK_NULL_HANDLE;
    std::vector<VkCommandBuffer> commandBuffers;
    VkBuffer vertexBuffer = VK_NULL_HANDLE;
    VkDeviceMemory vertexMemory = VK_NULL_HANDLE;
    VkBuffer indexBuffer = VK_NULL_HANDLE;
    VkDeviceMemory indexMemory = VK_NULL_HANDLE;
    std::array<MeshRange, MODEL_COUNT> meshRanges{};
    VkImage depthImage = VK_NULL_HANDLE;
    VkDeviceMemory depthMemory = VK_NULL_HANDLE;
    VkImageView depthView = VK_NULL_HANDLE;
    VkDescriptorPool imguiPool = VK_NULL_HANDLE;
    std::array<VkSemaphore, MAX_FRAMES_IN_FLIGHT> imageAvailable{};
    std::vector<VkSemaphore> renderFinished;
    std::array<VkFence, MAX_FRAMES_IN_FLIGHT> inFlight{};
    size_t currentFrame = 0;
    bool framebufferResized = false;
    VkDescriptorSetLayout sceneLayout = VK_NULL_HANDLE;
    VkDescriptorPool scenePool = VK_NULL_HANDLE;
    VkDescriptorSet sceneSet = VK_NULL_HANDLE;
    VkBuffer uniformBuffer = VK_NULL_HANDLE;
    VkDeviceMemory uniformMemory = VK_NULL_HANDLE;
    VkImage shadowImage = VK_NULL_HANDLE;
    VkDeviceMemory shadowMemory = VK_NULL_HANDLE;
    VkImageView shadowView = VK_NULL_HANDLE;
    VkSampler shadowSampler = VK_NULL_HANDLE;
    VkPipeline shadowPipeline = VK_NULL_HANDLE;
    bool shadowMapReady = false;
    bool shadowsEnabled = true;
    float shadowExtent = 7.0f;
    float depthBias = 1.25f;
    float slopeBias = 1.75f;
    VkBuffer modelBuffer = VK_NULL_HANDLE;
    VkDeviceMemory modelMemory = VK_NULL_HANDLE;
    VkDeviceSize modelStride = 0;
    VkImage textureImage = VK_NULL_HANDLE;
    VkDeviceMemory textureMemory = VK_NULL_HANDLE;
    VkImageView textureView = VK_NULL_HANDLE;
    VkSampler textureSampler = VK_NULL_HANDLE;
    bool imguiGlfwReady = false;
    bool imguiVulkanReady = false;
    Vec3 cameraPosition{0.0f, 3.0f, 9.5f};
    float cameraAngles[3] = {0.0f, -18.0f, 0.0f};
    float fov = 45.0f, nearPlane = 0.1f, farPlane = 100.0f;
    float lightAngles[2] = {-35.0f, -40.0f};
    float lightColor[3] = {1.0f, 0.95f, 0.85f};
    float lightIntensity = 1.0f;
    float ambientColor[3] = {1.0f, 1.0f, 1.0f};
    float ambientIntensity = 0.12f;
    float specularColor[3] = {0.8f, 0.8f, 0.8f};
    float shininess = 32.0f;

    void check(VkResult result, const char* message) {
        if (result != VK_SUCCESS) throw std::runtime_error(message);
    }

    void initWindow() {
        if (!glfwInit()) throw std::runtime_error("GLFW initialization failed");
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);
        window = glfwCreateWindow(WIDTH, HEIGHT, "Lab 4 - Shadow Mapping", nullptr, nullptr);
        if (!window) throw std::runtime_error("Window creation failed");
        glfwSetWindowUserPointer(window, this);
        glfwSetFramebufferSizeCallback(window, [](GLFWwindow* w, int, int) {
            static_cast<Application*>(glfwGetWindowUserPointer(w))->framebufferResized = true;
        });
    }

    void initVulkan() {
        createInstance();
        check(glfwCreateWindowSurface(instance, window, nullptr, &surface), "Surface creation failed");
        pickPhysicalDevice();
        createLogicalDevice();
        createSwapchain();
        createImageViews();
        createRenderPass();
        createDepthResources();
        createFramebuffers();
        createCommandPool();
        createGeometryBuffers();
        createTexture();
        createShadowResources();
        createSceneResources();
        createGraphicsPipeline();
        createShadowPipeline();
        createCommandBuffers();
        createSyncObjects();
        createPresentSemaphores();
    }

    void createInstance() {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "Shadow Mapping";
        app.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
        app.pEngineName = "Simple Vulkan Renderer";
        app.engineVersion = VK_MAKE_VERSION(1, 0, 0);
        app.apiVersion = VK_API_VERSION_1_3;

        uint32_t count = 0;
        const char** extensions = glfwGetRequiredInstanceExtensions(&count);
        VkInstanceCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        info.pApplicationInfo = &app;
        std::vector<const char*> instanceExtensions(extensions, extensions + count);
#ifdef __APPLE__
        instanceExtensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
        instanceExtensions.push_back(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
        info.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
#endif
        info.enabledExtensionCount = static_cast<uint32_t>(instanceExtensions.size());
        info.ppEnabledExtensionNames = instanceExtensions.data();
        check(vkCreateInstance(&info, nullptr, &instance), "Vulkan instance creation failed");
    }

    QueueFamilies findQueueFamilies(VkPhysicalDevice candidate) {
        QueueFamilies result;
        uint32_t count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &count, families.data());

        for (uint32_t i = 0; i < count; ++i) {
            if (families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) result.graphics = i;
            VkBool32 supported = VK_FALSE;
            vkGetPhysicalDeviceSurfaceSupportKHR(candidate, i, surface, &supported);
            if (supported) result.present = i;
        }
        return result;
    }

    SwapSupport querySwapSupport(VkPhysicalDevice candidate) {
        SwapSupport support;
        vkGetPhysicalDeviceSurfaceCapabilitiesKHR(candidate, surface, &support.capabilities);

        uint32_t count = 0;
        vkGetPhysicalDeviceSurfaceFormatsKHR(candidate, surface, &count, nullptr);
        support.formats.resize(count);
        if (count)
            vkGetPhysicalDeviceSurfaceFormatsKHR(candidate, surface, &count, support.formats.data());

        vkGetPhysicalDeviceSurfacePresentModesKHR(candidate, surface, &count, nullptr);
        support.modes.resize(count);
        if (count)
            vkGetPhysicalDeviceSurfacePresentModesKHR(candidate, surface, &count, support.modes.data());

        return support;
    }

    bool suitable(VkPhysicalDevice candidate) {
        QueueFamilies q = findQueueFamilies(candidate);
        SwapSupport s = querySwapSupport(candidate);

        uint32_t count = 0;
        vkEnumerateDeviceExtensionProperties(candidate, nullptr, &count, nullptr);
        std::vector<VkExtensionProperties> extensions(count);
        vkEnumerateDeviceExtensionProperties(candidate, nullptr, &count, extensions.data());

        bool hasSwapchain = false;
        for (const auto& e : extensions) {
            if (std::strcmp(e.extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0)
                hasSwapchain = true;
        }

        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(candidate, &properties);
        if (properties.apiVersion < VK_API_VERSION_1_3) return false;
        VkPhysicalDeviceDynamicRenderingFeatures dynamic{};
        dynamic.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES;
        VkPhysicalDeviceFeatures2 features{};
        features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        features.pNext = &dynamic;
        vkGetPhysicalDeviceFeatures2(candidate, &features);
        VkFormatProperties format{};
        vkGetPhysicalDeviceFormatProperties(candidate, VK_FORMAT_D32_SFLOAT, &format);
        const VkFormatFeatureFlags required = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                             VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        return q.graphics != UINT32_MAX && q.present != UINT32_MAX && hasSwapchain &&
               !s.formats.empty() && !s.modes.empty() && dynamic.dynamicRendering &&
               (format.optimalTilingFeatures & required) == required;
    }

    void pickPhysicalDevice() {
        uint32_t count = 0;
        vkEnumeratePhysicalDevices(instance, &count, nullptr);
        if (!count) throw std::runtime_error("No Vulkan-compatible GPU found");

        std::vector<VkPhysicalDevice> devices(count);
        vkEnumeratePhysicalDevices(instance, &count, devices.data());

        for (auto candidate : devices) {
            if (suitable(candidate)) {
                physicalDevice = candidate;
                break;
            }
        }

        if (physicalDevice == VK_NULL_HANDLE)
            throw std::runtime_error("A Vulkan 1.3 GPU with dynamic rendering and sampled D32 depth is required");
    }

    void createLogicalDevice() {
        QueueFamilies q = findQueueFamilies(physicalDevice);
        std::set<uint32_t> unique = {q.graphics, q.present};
        float priority = 1.0f;
        std::vector<VkDeviceQueueCreateInfo> queues;

        for (uint32_t family : unique) {
            VkDeviceQueueCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            info.queueFamilyIndex = family;
            info.queueCount = 1;
            info.pQueuePriorities = &priority;
            queues.push_back(info);
        }

        std::vector<const char*> extensions{VK_KHR_SWAPCHAIN_EXTENSION_NAME};
#ifdef __APPLE__
        extensions.push_back("VK_KHR_portability_subset");
#endif
        VkPhysicalDeviceFeatures features{};
        VkPhysicalDeviceDynamicRenderingFeatures dynamic{};
        dynamic.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES;
        dynamic.dynamicRendering = VK_TRUE;
        VkDeviceCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        info.pNext = &dynamic;
        info.queueCreateInfoCount = static_cast<uint32_t>(queues.size());
        info.pQueueCreateInfos = queues.data();
        info.pEnabledFeatures = &features;
        info.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
        info.ppEnabledExtensionNames = extensions.data();

        check(vkCreateDevice(physicalDevice, &info, nullptr, &device),
              "Logical device creation failed");

        vkGetDeviceQueue(device, q.graphics, 0, &graphicsQueue);
        vkGetDeviceQueue(device, q.present, 0, &presentQueue);
    }

    VkSurfaceFormatKHR chooseSurfaceFormat(const std::vector<VkSurfaceFormatKHR>& formats) {
        for (const auto& f : formats) {
            if (f.format == VK_FORMAT_B8G8R8A8_SRGB &&
                f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)
                return f;
        }
        return formats[0];
    }

    VkPresentModeKHR choosePresentMode(const std::vector<VkPresentModeKHR>& modes) {
        for (auto mode : modes) {
            if (mode == VK_PRESENT_MODE_MAILBOX_KHR) return mode;
        }
        return VK_PRESENT_MODE_FIFO_KHR;
    }

    VkExtent2D chooseExtent(const VkSurfaceCapabilitiesKHR& capabilities) {
        if (capabilities.currentExtent.width != UINT32_MAX)
            return capabilities.currentExtent;

        int width, height;
        glfwGetFramebufferSize(window, &width, &height);
        VkExtent2D extent{static_cast<uint32_t>(width), static_cast<uint32_t>(height)};
        extent.width = std::max(capabilities.minImageExtent.width,
            std::min(capabilities.maxImageExtent.width, extent.width));
        extent.height = std::max(capabilities.minImageExtent.height,
            std::min(capabilities.maxImageExtent.height, extent.height));

        return extent;
    }

    void createSwapchain() {
        SwapSupport support = querySwapSupport(physicalDevice);
        VkSurfaceFormatKHR format = chooseSurfaceFormat(support.formats);
        VkPresentModeKHR mode = choosePresentMode(support.modes);
        swapExtent = chooseExtent(support.capabilities);

        uint32_t imageCount = support.capabilities.minImageCount + 1;
        if (support.capabilities.maxImageCount &&
            imageCount > support.capabilities.maxImageCount)
            imageCount = support.capabilities.maxImageCount;

        QueueFamilies q = findQueueFamilies(physicalDevice);
        uint32_t families[] = {q.graphics, q.present};

        VkSwapchainCreateInfoKHR info{};
        info.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
        info.surface = surface;
        info.minImageCount = imageCount;
        info.imageFormat = format.format;
        info.imageColorSpace = format.colorSpace;
        info.imageExtent = swapExtent;
        info.imageArrayLayers = 1;
        info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;

        if (q.graphics != q.present) {
            info.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
            info.queueFamilyIndexCount = 2;
            info.pQueueFamilyIndices = families;
        } else {
            info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        }

        info.preTransform = support.capabilities.currentTransform;
        info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        info.presentMode = mode;
        info.clipped = VK_TRUE;

        check(vkCreateSwapchainKHR(device, &info, nullptr, &swapchain),
              "Swapchain creation failed");

        swapFormat = format.format;
        vkGetSwapchainImagesKHR(device, swapchain, &imageCount, nullptr);
        swapImages.resize(imageCount);
        vkGetSwapchainImagesKHR(device, swapchain, &imageCount, swapImages.data());
    }

    void createImageViews() {
        swapViews.resize(swapImages.size());

        for (size_t i = 0; i < swapImages.size(); ++i) {
            VkImageViewCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            info.image = swapImages[i];
            info.viewType = VK_IMAGE_VIEW_TYPE_2D;
            info.format = swapFormat;
            info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            info.subresourceRange.baseMipLevel = 0;
            info.subresourceRange.levelCount = 1;
            info.subresourceRange.baseArrayLayer = 0;
            info.subresourceRange.layerCount = 1;

            check(vkCreateImageView(device, &info, nullptr, &swapViews[i]),
                  "Image view creation failed");
        }
    }

    void createRenderPass() {
        VkAttachmentDescription color{};
        color.format = swapFormat;
        color.samples = VK_SAMPLE_COUNT_1_BIT;
        color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        color.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        color.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        color.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        color.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

        VkAttachmentDescription depth{};
        depth.format = VK_FORMAT_D32_SFLOAT;
        depth.samples = VK_SAMPLE_COUNT_1_BIT;
        depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depth.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        depth.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        depth.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        depth.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        depth.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

        VkAttachmentReference colorRef{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference depthRef{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};

        VkSubpassDescription subpass{};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = 1;
        subpass.pColorAttachments = &colorRef;
        subpass.pDepthStencilAttachment = &depthRef;

        VkSubpassDependency dependency{};
        dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
        dependency.dstSubpass = 0;
        dependency.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                  VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        dependency.dstStageMask = dependency.srcStageMask;
        dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                   VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

        std::array<VkAttachmentDescription, 2> attachments = {color, depth};
        VkRenderPassCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        info.attachmentCount = static_cast<uint32_t>(attachments.size());
        info.pAttachments = attachments.data();
        info.subpassCount = 1;
        info.pSubpasses = &subpass;
        info.dependencyCount = 1;
        info.pDependencies = &dependency;

        check(vkCreateRenderPass(device, &info, nullptr, &renderPass),
              "Render pass creation failed");
    }

    uint32_t findMemoryType(uint32_t filter, VkMemoryPropertyFlags properties) {
        VkPhysicalDeviceMemoryProperties memory{};
        vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memory);

        for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
            if ((filter & (1u << i)) &&
                (memory.memoryTypes[i].propertyFlags & properties) == properties)
                return i;
        }

        throw std::runtime_error("Suitable Vulkan memory type not found");
    }

    void createImage(uint32_t width, uint32_t height, VkFormat format,
                     VkImageUsageFlags usage, VkImage& image, VkDeviceMemory& memory) {
        VkImageCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        info.imageType = VK_IMAGE_TYPE_2D;
        info.extent = {width, height, 1};
        info.mipLevels = 1;
        info.arrayLayers = 1;
        info.format = format;
        info.tiling = VK_IMAGE_TILING_OPTIMAL;
        info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        info.usage = usage;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        check(vkCreateImage(device, &info, nullptr, &image), "Image creation failed");

        VkMemoryRequirements requirements{};
        vkGetImageMemoryRequirements(device, image, &requirements);

        VkMemoryAllocateInfo allocation{};
        allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocation.allocationSize = requirements.size;
        allocation.memoryTypeIndex = findMemoryType(
            requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        check(vkAllocateMemory(device, &allocation, nullptr, &memory),
              "Image memory allocation failed");
        check(vkBindImageMemory(device, image, memory, 0), "Image memory binding failed");
    }

    void createDepthResources() {
        createImage(swapExtent.width, swapExtent.height, VK_FORMAT_D32_SFLOAT,
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, depthImage, depthMemory);

        VkImageViewCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        info.image = depthImage;
        info.viewType = VK_IMAGE_VIEW_TYPE_2D;
        info.format = VK_FORMAT_D32_SFLOAT;
        info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        info.subresourceRange.levelCount = 1;
        info.subresourceRange.layerCount = 1;

        check(vkCreateImageView(device, &info, nullptr, &depthView),
              "Depth image view creation failed");
    }

    void createFramebuffers() {
        framebuffers.resize(swapViews.size());

        for (size_t i = 0; i < swapViews.size(); ++i) {
            VkImageView attachments[] = {swapViews[i], depthView};
            VkFramebufferCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            info.renderPass = renderPass;
            info.attachmentCount = 2;
            info.pAttachments = attachments;
            info.width = swapExtent.width;
            info.height = swapExtent.height;
            info.layers = 1;

            check(vkCreateFramebuffer(device, &info, nullptr, &framebuffers[i]),
                  "Framebuffer creation failed");
        }
    }

    VkShaderModule createShaderModule(const std::vector<char>& code) {
        VkShaderModuleCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        info.codeSize = code.size();
        info.pCode = reinterpret_cast<const uint32_t*>(code.data());

        VkShaderModule module;
        check(vkCreateShaderModule(device, &info, nullptr, &module),
              "Shader module creation failed");

        return module;
    }

    void createGraphicsPipeline() {
        auto vertCode = readFile(std::string(SHADER_DIR) + "/vertex.vert.spv");
        auto fragCode = readFile(std::string(SHADER_DIR) + "/fragment.frag.spv");

        VkShaderModule vert = createShaderModule(vertCode);
        VkShaderModule frag = createShaderModule(fragCode);

        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vert;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = frag;
        stages[1].pName = "main";

        VkVertexInputBindingDescription binding{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription attributes[] = {
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, position)},
            {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, normal)},
            {2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, uv)}
        };

        VkPipelineVertexInputStateCreateInfo vertexInput{};
        vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vertexInput.vertexBindingDescriptionCount = 1;
        vertexInput.pVertexBindingDescriptions = &binding;
        vertexInput.vertexAttributeDescriptionCount = 3;
        vertexInput.pVertexAttributeDescriptions = attributes;

        VkPipelineInputAssemblyStateCreateInfo assembly{};
        assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineViewportStateCreateInfo viewport{};
        viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        viewport.viewportCount = 1;
        viewport.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo raster{};
        raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        raster.polygonMode = VK_POLYGON_MODE_FILL;
        raster.lineWidth = 1.0f;
        raster.cullMode = VK_CULL_MODE_NONE;
        raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;

        VkPipelineMultisampleStateCreateInfo multisample{};
        multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo depth{};
        depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        depth.depthTestEnable = VK_TRUE;
        depth.depthWriteEnable = VK_TRUE;
        depth.depthCompareOp = VK_COMPARE_OP_LESS;

        VkPipelineColorBlendAttachmentState blendAttachment{};
        blendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
                                         VK_COLOR_COMPONENT_G_BIT |
                                         VK_COLOR_COMPONENT_B_BIT |
                                         VK_COLOR_COMPONENT_A_BIT;

        VkPipelineColorBlendStateCreateInfo blend{};
        blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        blend.attachmentCount = 1;
        blend.pAttachments = &blendAttachment;

        VkDynamicState dynamicStates[] = {
            VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR
        };
        VkPipelineDynamicStateCreateInfo dynamic{};
        dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dynamic.dynamicStateCount = 2;
        dynamic.pDynamicStates = dynamicStates;

        VkPipelineLayoutCreateInfo layout{};
        layout.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        layout.setLayoutCount = 1;
        layout.pSetLayouts = &sceneLayout;

        check(vkCreatePipelineLayout(device, &layout, nullptr, &pipelineLayout),
              "Pipeline layout creation failed");

        VkGraphicsPipelineCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        info.stageCount = 2;
        info.pStages = stages;
        info.pVertexInputState = &vertexInput;
        info.pInputAssemblyState = &assembly;
        info.pViewportState = &viewport;
        info.pRasterizationState = &raster;
        info.pMultisampleState = &multisample;
        info.pDepthStencilState = &depth;
        info.pColorBlendState = &blend;
        info.pDynamicState = &dynamic;
        info.layout = pipelineLayout;
        info.renderPass = renderPass;
        info.subpass = 0;

        check(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline),
              "Graphics pipeline creation failed");

        vkDestroyShaderModule(device, frag, nullptr);
        vkDestroyShaderModule(device, vert, nullptr);
    }

    void createShadowResources() {
        createImage(SHADOW_SIZE, SHADOW_SIZE, VK_FORMAT_D32_SFLOAT,
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                    shadowImage, shadowMemory);
        VkImageViewCreateInfo view{};
        view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        view.image = shadowImage;
        view.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view.format = VK_FORMAT_D32_SFLOAT;
        view.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        view.subresourceRange.levelCount = 1;
        view.subresourceRange.layerCount = 1;
        check(vkCreateImageView(device, &view, nullptr, &shadowView), "Shadow view creation failed");
        VkSamplerCreateInfo sampler{};
        sampler.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sampler.magFilter = VK_FILTER_NEAREST;
        sampler.minFilter = VK_FILTER_NEAREST;
        sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sampler.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        sampler.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        sampler.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
        sampler.compareEnable = VK_TRUE;
        sampler.compareOp = VK_COMPARE_OP_LESS;
        sampler.maxLod = 0.0f;
        check(vkCreateSampler(device, &sampler, nullptr, &shadowSampler), "Shadow sampler creation failed");
    }

    void createShadowPipeline() {
        VkShaderModule vert = createShaderModule(readFile(std::string(SHADER_DIR) + "/shadow.vert.spv"));
        VkPipelineShaderStageCreateInfo stage{};
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.stage = VK_SHADER_STAGE_VERTEX_BIT;
        stage.module = vert;
        stage.pName = "main";
        VkVertexInputBindingDescription binding{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription attribute{0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, position)};
        VkPipelineVertexInputStateCreateInfo vertex{};
        vertex.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vertex.vertexBindingDescriptionCount = 1;
        vertex.pVertexBindingDescriptions = &binding;
        vertex.vertexAttributeDescriptionCount = 1;
        vertex.pVertexAttributeDescriptions = &attribute;
        VkPipelineInputAssemblyStateCreateInfo assembly{};
        assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo viewport{};
        viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        viewport.viewportCount = 1;
        viewport.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo raster{};
        raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        raster.polygonMode = VK_POLYGON_MODE_FILL;
        raster.cullMode = VK_CULL_MODE_NONE;
        raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        raster.lineWidth = 1.0f;
        raster.depthBiasEnable = VK_TRUE;
        VkPipelineMultisampleStateCreateInfo multisample{};
        multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo depth{};
        depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        depth.depthTestEnable = VK_TRUE;
        depth.depthWriteEnable = VK_TRUE;
        depth.depthCompareOp = VK_COMPARE_OP_LESS;
        VkDynamicState states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS};
        VkPipelineDynamicStateCreateInfo dynamic{};
        dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dynamic.dynamicStateCount = 3;
        dynamic.pDynamicStates = states;
        VkPipelineRenderingCreateInfo rendering{};
        rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        rendering.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;
        VkGraphicsPipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        pipelineInfo.pNext = &rendering;
        pipelineInfo.stageCount = 1;
        pipelineInfo.pStages = &stage;
        pipelineInfo.pVertexInputState = &vertex;
        pipelineInfo.pInputAssemblyState = &assembly;
        pipelineInfo.pViewportState = &viewport;
        pipelineInfo.pRasterizationState = &raster;
        pipelineInfo.pMultisampleState = &multisample;
        pipelineInfo.pDepthStencilState = &depth;
        pipelineInfo.pDynamicState = &dynamic;
        pipelineInfo.layout = pipelineLayout;
        pipelineInfo.renderPass = VK_NULL_HANDLE;
        VkResult result = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &shadowPipeline);
        vkDestroyShaderModule(device, vert, nullptr);
        check(result, "Dynamic rendering shadow pipeline creation failed");
    }

    void drawModels(VkCommandBuffer cmd) {
        VkDeviceSize offset = 0;
        vkCmdBindVertexBuffers(cmd, 0, 1, &vertexBuffer, &offset);
        vkCmdBindIndexBuffer(cmd, indexBuffer, 0, VK_INDEX_TYPE_UINT32);
        for (uint32_t i = 0; i < MODEL_COUNT; ++i) {
            uint32_t dynamicOffset = static_cast<uint32_t>(i * modelStride);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout,
                                    0, 1, &sceneSet, 1, &dynamicOffset);
            const auto& mesh = meshRanges[i];
            vkCmdDrawIndexed(cmd, mesh.indexCount, 1, mesh.firstIndex, mesh.vertexOffset, 0);
        }
    }

    void recordShadowPass(VkCommandBuffer cmd) {
        VkImageMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.oldLayout = shadowMapReady ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        barrier.srcAccessMask = shadowMapReady ? VK_ACCESS_SHADER_READ_BIT : 0;
        barrier.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = shadowImage;
        barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        barrier.subresourceRange.levelCount = 1;
        barrier.subresourceRange.layerCount = 1;
        const VkPipelineStageFlags depthStages = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                                VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        vkCmdPipelineBarrier(cmd, shadowMapReady ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             depthStages, 0, 0, nullptr, 0, nullptr, 1, &barrier);
        VkRenderingAttachmentInfo attachment{};
        attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        attachment.imageView = shadowView;
        attachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        attachment.clearValue.depthStencil = {1.0f, 0};
        VkRenderingInfo rendering{};
        rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        rendering.renderArea.extent = {SHADOW_SIZE, SHADOW_SIZE};
        rendering.layerCount = 1;
        rendering.pDepthAttachment = &attachment;
        vkCmdBeginRendering(cmd, &rendering);
        VkViewport viewport{0.0f, 0.0f, static_cast<float>(SHADOW_SIZE), static_cast<float>(SHADOW_SIZE), 0.0f, 1.0f};
        VkRect2D scissor{{0, 0}, {SHADOW_SIZE, SHADOW_SIZE}};
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        vkCmdSetScissor(cmd, 0, 1, &scissor);
        vkCmdSetDepthBias(cmd, depthBias, 0.0f, slopeBias);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipeline);
        drawModels(cmd);
        vkCmdEndRendering(cmd);
        barrier.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        barrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, depthStages, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &barrier);
        shadowMapReady = true;
    }

    void createCommandPool() {
        QueueFamilies q = findQueueFamilies(physicalDevice);
        VkCommandPoolCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        info.queueFamilyIndex = q.graphics;
        info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;

        check(vkCreateCommandPool(device, &info, nullptr, &commandPool),
              "Command pool creation failed");
    }

    void createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                      VkBuffer& buffer, VkDeviceMemory& memory,
                      VkMemoryPropertyFlags properties = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) {
        VkBufferCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        info.size = size;
        info.usage = usage;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        check(vkCreateBuffer(device, &info, nullptr, &buffer), "Buffer creation failed");

        VkMemoryRequirements requirements{};
        vkGetBufferMemoryRequirements(device, buffer, &requirements);

        VkMemoryAllocateInfo allocation{};
        allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocation.allocationSize = requirements.size;
        allocation.memoryTypeIndex = findMemoryType(
            requirements.memoryTypeBits, properties);

        check(vkAllocateMemory(device, &allocation, nullptr, &memory),
              "Buffer memory allocation failed");
        check(vkBindBufferMemory(device, buffer, memory, 0), "Buffer memory binding failed");
    }

    VkCommandBuffer beginTransfer() {
        VkCommandBufferAllocateInfo allocation{};
        allocation.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocation.commandPool = commandPool;
        allocation.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocation.commandBufferCount = 1;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        check(vkAllocateCommandBuffers(device, &allocation, &cmd), "Transfer allocation failed");
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(cmd, &begin), "Transfer begin failed");
        return cmd;
    }

    void finishTransfer(VkCommandBuffer cmd) {
        check(vkEndCommandBuffer(cmd), "Transfer recording failed");
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        check(vkQueueSubmit(graphicsQueue, 1, &submit, VK_NULL_HANDLE), "Transfer submission failed");
        check(vkQueueWaitIdle(graphicsQueue), "Transfer wait failed");
        vkFreeCommandBuffers(device, commandPool, 1, &cmd);
    }

    void uploadBuffer(const void* source, VkDeviceSize size, VkBufferUsageFlags usage,
                      VkBuffer& buffer, VkDeviceMemory& memory) {
        VkBuffer staging = VK_NULL_HANDLE;
        VkDeviceMemory stagingMemory = VK_NULL_HANDLE;
        try {
            createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, staging, stagingMemory);
            void* mapped = nullptr;
            check(vkMapMemory(device, stagingMemory, 0, size, 0, &mapped), "Staging mapping failed");
            std::memcpy(mapped, source, static_cast<size_t>(size));
            vkUnmapMemory(device, stagingMemory);
            createBuffer(size, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, buffer, memory,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            VkCommandBuffer cmd = beginTransfer();
            VkBufferCopy region{0, 0, size};
            vkCmdCopyBuffer(cmd, staging, buffer, 1, &region);
            VkBufferMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.buffer = buffer;
            barrier.size = size;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0,
                                 0, nullptr, 1, &barrier, 0, nullptr);
            finishTransfer(cmd);
        } catch (...) {
            if (staging) vkDestroyBuffer(device, staging, nullptr);
            if (stagingMemory) vkFreeMemory(device, stagingMemory, nullptr);
            throw;
        }
        vkDestroyBuffer(device, staging, nullptr);
        vkFreeMemory(device, stagingMemory, nullptr);
    }

    void createGeometryBuffers() {
        auto mesh = createDodecahedron();
        auto floor = createFloor();
        if (mesh.vertices.size() != 60 || mesh.indices.size() != 108)
            throw std::runtime_error("Dodecahedron geometry generation failed");
        meshRanges[0] = {static_cast<uint32_t>(mesh.indices.size()), 0, 0};
        meshRanges[1] = meshRanges[0];
        meshRanges[2] = {static_cast<uint32_t>(floor.indices.size()),
                         static_cast<uint32_t>(mesh.indices.size()),
                         static_cast<int32_t>(mesh.vertices.size())};
        mesh.vertices.insert(mesh.vertices.end(), floor.vertices.begin(), floor.vertices.end());
        mesh.indices.insert(mesh.indices.end(), floor.indices.begin(), floor.indices.end());
        uploadBuffer(mesh.vertices.data(), sizeof(Vertex) * mesh.vertices.size(),
                     VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertexBuffer, vertexMemory);
        uploadBuffer(mesh.indices.data(), sizeof(uint32_t) * mesh.indices.size(),
                     VK_BUFFER_USAGE_INDEX_BUFFER_BIT, indexBuffer, indexMemory);
    }

    void createTexture() {
        const ImageData image = loadImage(TEXTURE_PATH);
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(physicalDevice, &properties);
        if (image.width > properties.limits.maxImageDimension2D ||
            image.height > properties.limits.maxImageDimension2D)
            throw std::runtime_error("Texture exceeds GPU image dimension limit");
        VkDeviceSize size = image.pixels.size();
        VkBuffer staging = VK_NULL_HANDLE;
        VkDeviceMemory stagingMemory = VK_NULL_HANDLE;
        try {
            createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, staging, stagingMemory);
            void* mapped = nullptr;
            check(vkMapMemory(device, stagingMemory, 0, size, 0, &mapped), "Texture mapping failed");
            std::memcpy(mapped, image.pixels.data(), image.pixels.size());
            vkUnmapMemory(device, stagingMemory);
            createImage(image.width, image.height, VK_FORMAT_R8G8B8A8_SRGB,
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                        textureImage, textureMemory);
            VkCommandBuffer cmd = beginTransfer();
            VkImageMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image = textureImage;
            barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            barrier.subresourceRange.levelCount = 1;
            barrier.subresourceRange.layerCount = 1;
            barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &barrier);
            VkBufferImageCopy copy{};
            copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            copy.imageSubresource.layerCount = 1;
            copy.imageExtent = {image.width, image.height, 1};
            vkCmdCopyBufferToImage(cmd, staging, textureImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   1, &copy);
            barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &barrier);
            finishTransfer(cmd);
        } catch (...) {
            if (staging) vkDestroyBuffer(device, staging, nullptr);
            if (stagingMemory) vkFreeMemory(device, stagingMemory, nullptr);
            throw;
        }
        vkDestroyBuffer(device, staging, nullptr);
        vkFreeMemory(device, stagingMemory, nullptr);
        VkImageViewCreateInfo view{};
        view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        view.image = textureImage;
        view.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view.format = VK_FORMAT_R8G8B8A8_SRGB;
        view.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        view.subresourceRange.levelCount = 1;
        view.subresourceRange.layerCount = 1;
        check(vkCreateImageView(device, &view, nullptr, &textureView), "Texture view creation failed");
        VkSamplerCreateInfo sampler{};
        sampler.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sampler.magFilter = VK_FILTER_LINEAR;
        sampler.minFilter = VK_FILTER_LINEAR;
        sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sampler.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sampler.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sampler.maxLod = 0.0f;
        check(vkCreateSampler(device, &sampler, nullptr, &textureSampler), "Sampler creation failed");
    }

    void createSceneResources() {
        VkDescriptorSetLayoutBinding bindings[] = {
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
             VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1,
             VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, &shadowSampler}
        };
        VkDescriptorSetLayoutCreateInfo layout{};
        layout.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        layout.bindingCount = 4;
        layout.pBindings = bindings;
        check(vkCreateDescriptorSetLayout(device, &layout, nullptr, &sceneLayout),
              "Scene layout creation failed");
        createBuffer(sizeof(SceneUniform), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                     uniformBuffer, uniformMemory);
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(physicalDevice, &properties);
        const VkDeviceSize alignment = properties.limits.minUniformBufferOffsetAlignment;
        modelStride = ((sizeof(ModelUniform) + alignment - 1) / alignment) * alignment;
        if (modelStride * MODEL_COUNT > UINT32_MAX)
            throw std::runtime_error("Dynamic uniform offsets exceed uint32 range");
        createBuffer(modelStride * MODEL_COUNT, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                     modelBuffer, modelMemory);
        VkDescriptorPoolSize sizes[] = {
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2}
        };
        VkDescriptorPoolCreateInfo pool{};
        pool.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        pool.maxSets = 1;
        pool.poolSizeCount = 3;
        pool.pPoolSizes = sizes;
        check(vkCreateDescriptorPool(device, &pool, nullptr, &scenePool),
              "Scene pool creation failed");
        VkDescriptorSetAllocateInfo allocation{};
        allocation.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocation.descriptorPool = scenePool;
        allocation.descriptorSetCount = 1;
        allocation.pSetLayouts = &sceneLayout;
        check(vkAllocateDescriptorSets(device, &allocation, &sceneSet),
              "Scene set allocation failed");
        VkDescriptorBufferInfo sceneInfo{uniformBuffer, 0, sizeof(SceneUniform)};
        VkDescriptorBufferInfo modelInfo{modelBuffer, 0, sizeof(ModelUniform)};
        VkDescriptorImageInfo imageInfo{textureSampler, textureView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo shadowInfo{VK_NULL_HANDLE, shadowView, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet writes[4]{};
        for (uint32_t i = 0; i < 4; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = sceneSet;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = bindings[i].descriptorType;
        }
        writes[0].pBufferInfo = &sceneInfo;
        writes[1].pBufferInfo = &modelInfo;
        writes[2].pImageInfo = &imageInfo;
        writes[3].pImageInfo = &shadowInfo;
        vkUpdateDescriptorSets(device, 4, writes, 0, nullptr);
    }

    float sceneLeft() const {
        return ImGui::GetIO().DisplaySize.x >= 640.0f ? 340.0f * ImGui::GetIO().DisplayFramebufferScale.x : 0.0f;
    }

    void updateScene() {
        const float radians = PI / 180.0f;
        const float yaw = cameraAngles[0] * radians;
        const float pitch = cameraAngles[1] * radians;
        const float roll = cameraAngles[2] * radians;
        Vec3 forward{std::sin(yaw) * std::cos(pitch), std::sin(pitch),
                     -std::cos(yaw) * std::cos(pitch)};
        Vec3 right{std::cos(yaw), 0.0f, std::sin(yaw)};
        Vec3 up = cross(right, forward);
        up = up * std::cos(roll) + right * std::sin(roll);
        Mat4 view = lookAt(cameraPosition, cameraPosition + forward, up);
        float aspect = (swapExtent.width - sceneLeft()) / swapExtent.height;
        Mat4 projection = perspective(fov * radians, aspect, nearPlane, farPlane);
        float azimuth = lightAngles[0] * radians;
        float elevation = lightAngles[1] * radians;
        SceneUniform scene{};
        scene.viewProjection = multiply(projection, view);
        scene.cameraPosition = {cameraPosition.x, cameraPosition.y, cameraPosition.z, 0.0f};
        // Direction in which light rays travel, opposite to the shader's L vector.
        scene.lightDirection = {std::sin(azimuth) * std::cos(elevation),
                                std::sin(elevation), -std::cos(azimuth) * std::cos(elevation), 0.0f};
        Vec3 direction{scene.lightDirection[0], scene.lightDirection[1], scene.lightDirection[2]};
        Vec3 center{0.0f, -0.5f, 0.0f};
        Vec3 lightUp = std::abs(direction.y) > 0.98f ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 1.0f, 0.0f};
        Mat4 lightView = lookAt(center - direction * 15.0f, center, lightUp);
        Mat4 lightProjection = orthographic(-shadowExtent, shadowExtent, -shadowExtent, shadowExtent, 0.1f, 40.0f);
        scene.lightViewProjection = multiply(lightProjection, lightView);
        scene.shadowSettings = {shadowsEnabled ? 1.0f : 0.0f, 0.0f, 0.0f, 0.0f};
        scene.lightColor = {lightColor[0], lightColor[1], lightColor[2], lightIntensity};
        scene.ambientColor = {ambientColor[0], ambientColor[1], ambientColor[2], ambientIntensity};
        void* data = nullptr;
        check(vkMapMemory(device, uniformMemory, 0, sizeof(scene), 0, &data),
              "Uniform memory mapping failed");
        std::memcpy(data, &scene, sizeof(scene));
        vkUnmapMemory(device, uniformMemory);
        check(vkMapMemory(device, modelMemory, 0, modelStride * MODEL_COUNT, 0, &data),
              "Model uniform mapping failed");
        for (uint32_t i = 0; i < MODEL_COUNT; ++i) {
            ModelUniform model{};
            model.model = identity();
            if (i < 2) {
                model.model = rotationY((i == 0 ? -20.0f : 25.0f) * radians);
                // Both objects have uniform scale, so normalized mat3(model) normals are sufficient.
                for (int column = 0; column < 3; ++column)
                    for (int row = 0; row < 3; ++row)
                        model.model.v[column * 4 + row] *= 0.75f;
                model.model.v[12] = i == 0 ? -1.6f : 1.6f;
            } else {
                // The bottom vertices of both dodecahedra touch the floor.
                model.model.v[13] = -0.75f * (1.0f + std::sqrt(5.0f)) / 2.0f;
            }
            model.specularColor = {specularColor[0], specularColor[1], specularColor[2], shininess};
            std::memcpy(static_cast<char*>(data) + i * modelStride, &model, sizeof(model));
        }
        vkUnmapMemory(device, modelMemory);
    }

    void drawControls() {
        ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(320, 620), ImGuiCond_FirstUseEver);
        ImGui::Begin("Shadow mapping");
        ImGui::Text("Variant 10 - two dodecahedra");
        ImGui::Text("Texture: grid.bmp");
        if (ImGui::CollapsingHeader("Shadows", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::Checkbox("Enable shadows", &shadowsEnabled);
            ImGui::SliderFloat("Coverage half-size", &shadowExtent, 2.0f, 20.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
            ImGui::SliderFloat("Depth bias", &depthBias, 0.0f, 8.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
            ImGui::SliderFloat("Slope bias", &slopeBias, 0.0f, 8.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        }
        if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::DragFloat3("Position", &cameraPosition.x, 0.05f, -50.0f, 50.0f,
                              "%.2f", ImGuiSliderFlags_AlwaysClamp);
            ImGui::SliderFloat("Yaw", &cameraAngles[0], -180.0f, 180.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
            ImGui::SliderFloat("Pitch", &cameraAngles[1], -89.0f, 89.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
            ImGui::SliderFloat("Roll", &cameraAngles[2], -180.0f, 180.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
            ImGui::SliderFloat("FOV", &fov, 15.0f, 100.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
            ImGui::DragFloat("Near", &nearPlane, 0.01f, 0.01f, 10.0f,
                             "%.2f", ImGuiSliderFlags_AlwaysClamp);
            ImGui::DragFloat("Far", &farPlane, 0.5f, 0.02f, 500.0f,
                             "%.2f", ImGuiSliderFlags_AlwaysClamp);
            nearPlane = std::clamp(nearPlane, 0.01f, 10.0f);
            farPlane = std::clamp(farPlane, nearPlane + 0.01f, 500.0f);
            if (ImGui::Button("Reset camera")) {
                cameraPosition = {0.0f, 3.0f, 9.5f};
                cameraAngles[0] = cameraAngles[2] = 0.0f;
                cameraAngles[1] = -18.0f;
                fov = 45.0f; nearPlane = 0.1f; farPlane = 100.0f;
            }
        }
        if (ImGui::CollapsingHeader("Directional light", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::SliderFloat("Azimuth", &lightAngles[0], -180.0f, 180.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
            ImGui::SliderFloat("Elevation", &lightAngles[1], -90.0f, 90.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
            ImGui::ColorEdit3("Light color", lightColor);
            ImGui::SliderFloat("Light intensity", &lightIntensity, 0.0f, 3.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        }
        if (ImGui::CollapsingHeader("Ambient light", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::ColorEdit3("Ambient color", ambientColor);
            ImGui::SliderFloat("Ambient intensity", &ambientIntensity, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        }
        if (ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::ColorEdit3("Specular color", specularColor);
            ImGui::SliderFloat("Shininess", &shininess, 1.0f, 256.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        }
        ImGui::End();
    }

    void createCommandBuffers() {
        commandBuffers.resize(framebuffers.size());

        VkCommandBufferAllocateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        info.commandPool = commandPool;
        info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        info.commandBufferCount = static_cast<uint32_t>(commandBuffers.size());

        check(vkAllocateCommandBuffers(device, &info, commandBuffers.data()),
              "Command buffer allocation failed");
    }

    void createSyncObjects() {
        VkSemaphoreCreateInfo semaphore{};
        semaphore.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        VkFenceCreateInfo fence{};
        fence.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fence.flags = VK_FENCE_CREATE_SIGNALED_BIT;

        for (int i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
            check(vkCreateSemaphore(device, &semaphore, nullptr, &imageAvailable[i]),
                  "Semaphore creation failed");
            check(vkCreateFence(device, &fence, nullptr, &inFlight[i]),
                  "Fence creation failed");
        }
    }

    void createPresentSemaphores() {
        renderFinished.resize(swapImages.size());
        VkSemaphoreCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        for (auto& semaphore : renderFinished)
            check(vkCreateSemaphore(device, &info, nullptr, &semaphore),
                  "Present semaphore creation failed");
    }

    void initImGui() {
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGui::StyleColorsDark();
        ImGui::GetIO().IniFilename = nullptr;
        if (!ImGui_ImplGlfw_InitForVulkan(window, true))
            throw std::runtime_error("ImGui GLFW initialization failed");
        imguiGlfwReady = true;

        std::array<VkDescriptorPoolSize, 11> sizes{{
            {VK_DESCRIPTOR_TYPE_SAMPLER, 1000},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1000},
            {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1000},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1000},
            {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1000},
            {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1000},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1000},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1000},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1000},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 1000},
            {VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1000}
        }};

        VkDescriptorPoolCreateInfo pool{};
        pool.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        pool.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        pool.maxSets = 1000 * static_cast<uint32_t>(sizes.size());
        pool.poolSizeCount = static_cast<uint32_t>(sizes.size());
        pool.pPoolSizes = sizes.data();

        check(vkCreateDescriptorPool(device, &pool, nullptr, &imguiPool),
              "ImGui descriptor pool creation failed");

        QueueFamilies q = findQueueFamilies(physicalDevice);
        ImGui_ImplVulkan_InitInfo init{};
        init.Instance = instance;
        init.PhysicalDevice = physicalDevice;
        init.Device = device;
        init.QueueFamily = q.graphics;
        init.Queue = graphicsQueue;
        init.PipelineCache = VK_NULL_HANDLE;
        init.DescriptorPool = imguiPool;
        init.Subpass = 0;
        init.MinImageCount = static_cast<uint32_t>(swapImages.size());
        init.ImageCount = static_cast<uint32_t>(swapImages.size());
        init.MSAASamples = VK_SAMPLE_COUNT_1_BIT;

        // Updated Dear ImGui Vulkan backend API.
        init.RenderPass = renderPass;
        if (!ImGui_ImplVulkan_Init(&init))
            throw std::runtime_error("ImGui Vulkan initialization failed");
        imguiVulkanReady = true;
    }

    void recreateSwapchain() {
        int width = 0, height = 0;
        glfwGetFramebufferSize(window, &width, &height);

        while (width == 0 || height == 0) {
            if (glfwWindowShouldClose(window)) return;
            glfwWaitEvents();
            glfwGetFramebufferSize(window, &width, &height);
        }

        vkDeviceWaitIdle(device);

        for (auto framebuffer : framebuffers)
            vkDestroyFramebuffer(device, framebuffer, nullptr);
        framebuffers.clear();

        if (depthView) vkDestroyImageView(device, depthView, nullptr);
        if (depthImage) vkDestroyImage(device, depthImage, nullptr);
        if (depthMemory) vkFreeMemory(device, depthMemory, nullptr);

        for (auto view : swapViews)
            vkDestroyImageView(device, view, nullptr);
        swapViews.clear();

        vkDestroySwapchainKHR(device, swapchain, nullptr);

        for (auto semaphore : renderFinished)
            vkDestroySemaphore(device, semaphore, nullptr);
        createSwapchain();
        createPresentSemaphores();
        createImageViews();
        createDepthResources();
        createFramebuffers();

        vkFreeCommandBuffers(device, commandPool,
            static_cast<uint32_t>(commandBuffers.size()), commandBuffers.data());
        createCommandBuffers();

        ImGui_ImplVulkan_SetMinImageCount(static_cast<uint32_t>(swapImages.size()));
        framebufferResized = false;
    }

    void drawFrame() {
        vkWaitForFences(device, 1, &inFlight[currentFrame], VK_TRUE, UINT64_MAX);

        uint32_t imageIndex;
        VkResult result = vkAcquireNextImageKHR(
            device, swapchain, UINT64_MAX,
            imageAvailable[currentFrame], VK_NULL_HANDLE, &imageIndex);

        if (result == VK_ERROR_OUT_OF_DATE_KHR) {
            recreateSwapchain();
            return;
        }

        if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR)
            throw std::runtime_error("Failed to acquire swapchain image");

        updateScene();
        vkResetFences(device, 1, &inFlight[currentFrame]);
        vkResetCommandBuffer(commandBuffers[imageIndex], 0);

        VkCommandBuffer cmd = commandBuffers[imageIndex];
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        check(vkBeginCommandBuffer(cmd, &begin), "Command buffer begin failed");

        recordShadowPass(cmd);

        VkClearValue clear[2]{};
        clear[0].color = {{0.055f, 0.065f, 0.09f, 1.0f}};
        clear[1].depthStencil = {1.0f, 0};

        VkRenderPassBeginInfo render{};
        render.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        render.renderPass = renderPass;
        render.framebuffer = framebuffers[imageIndex];
        render.renderArea.extent = swapExtent;
        render.clearValueCount = 2;
        render.pClearValues = clear;

        vkCmdBeginRenderPass(cmd, &render, VK_SUBPASS_CONTENTS_INLINE);

        VkViewport viewport{
            sceneLeft(), 0.0f,
            static_cast<float>(swapExtent.width) - sceneLeft(),
            static_cast<float>(swapExtent.height),
            0.0f, 1.0f
        };
        VkRect2D scissor{{0, 0}, swapExtent};

        vkCmdSetViewport(cmd, 0, 1, &viewport);
        vkCmdSetScissor(cmd, 0, 1, &scissor);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

        drawModels(cmd);

        ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
        vkCmdEndRenderPass(cmd);
        check(vkEndCommandBuffer(cmd), "Command buffer end failed");

        VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.waitSemaphoreCount = 1;
        submit.pWaitSemaphores = &imageAvailable[currentFrame];
        submit.pWaitDstStageMask = &waitStage;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        submit.signalSemaphoreCount = 1;
        submit.pSignalSemaphores = &renderFinished[imageIndex];

        check(vkQueueSubmit(graphicsQueue, 1, &submit, inFlight[currentFrame]),
              "Queue submission failed");

        VkPresentInfoKHR present{};
        present.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        present.waitSemaphoreCount = 1;
        present.pWaitSemaphores = &renderFinished[imageIndex];
        present.swapchainCount = 1;
        present.pSwapchains = &swapchain;
        present.pImageIndices = &imageIndex;

        result = vkQueuePresentKHR(presentQueue, &present);

        if (result == VK_ERROR_OUT_OF_DATE_KHR ||
            result == VK_SUBOPTIMAL_KHR || framebufferResized) {
            recreateSwapchain();
        } else if (result != VK_SUCCESS) {
            throw std::runtime_error("Presentation failed");
        }

        currentFrame = (currentFrame + 1) % MAX_FRAMES_IN_FLIGHT;
    }

    void mainLoop() {
        while (!glfwWindowShouldClose(window)) {
            glfwPollEvents();

            ImGui_ImplVulkan_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();

            drawControls();
            ImGui::Render();
            drawFrame();
        }

        vkDeviceWaitIdle(device);
    }

    void cleanup() {
        if (device != VK_NULL_HANDLE) vkDeviceWaitIdle(device);

        if (imguiVulkanReady) ImGui_ImplVulkan_Shutdown();
        if (imguiGlfwReady) ImGui_ImplGlfw_Shutdown();
        if (ImGui::GetCurrentContext()) ImGui::DestroyContext();

        if (imguiPool) vkDestroyDescriptorPool(device, imguiPool, nullptr);

        for (int i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
            if (imageAvailable[i])
                vkDestroySemaphore(device, imageAvailable[i], nullptr);
            if (inFlight[i])
                vkDestroyFence(device, inFlight[i], nullptr);
        }

        for (auto semaphore : renderFinished)
            vkDestroySemaphore(device, semaphore, nullptr);

        if (vertexBuffer) vkDestroyBuffer(device, vertexBuffer, nullptr);
        if (vertexMemory) vkFreeMemory(device, vertexMemory, nullptr);
        if (indexBuffer) vkDestroyBuffer(device, indexBuffer, nullptr);
        if (indexMemory) vkFreeMemory(device, indexMemory, nullptr);
        if (scenePool) vkDestroyDescriptorPool(device, scenePool, nullptr);
        if (shadowView) vkDestroyImageView(device, shadowView, nullptr);
        if (shadowImage) vkDestroyImage(device, shadowImage, nullptr);
        if (shadowMemory) vkFreeMemory(device, shadowMemory, nullptr);
        if (textureSampler) vkDestroySampler(device, textureSampler, nullptr);
        if (textureView) vkDestroyImageView(device, textureView, nullptr);
        if (textureImage) vkDestroyImage(device, textureImage, nullptr);
        if (textureMemory) vkFreeMemory(device, textureMemory, nullptr);
        if (modelBuffer) vkDestroyBuffer(device, modelBuffer, nullptr);
        if (modelMemory) vkFreeMemory(device, modelMemory, nullptr);
        if (uniformBuffer) vkDestroyBuffer(device, uniformBuffer, nullptr);
        if (uniformMemory) vkFreeMemory(device, uniformMemory, nullptr);

        if (commandPool) vkDestroyCommandPool(device, commandPool, nullptr);

        for (auto framebuffer : framebuffers)
            vkDestroyFramebuffer(device, framebuffer, nullptr);

        if (depthView) vkDestroyImageView(device, depthView, nullptr);
        if (depthImage) vkDestroyImage(device, depthImage, nullptr);
        if (depthMemory) vkFreeMemory(device, depthMemory, nullptr);

        for (auto view : swapViews)
            vkDestroyImageView(device, view, nullptr);

        if (shadowPipeline) vkDestroyPipeline(device, shadowPipeline, nullptr);
        if (pipeline) vkDestroyPipeline(device, pipeline, nullptr);
        if (pipelineLayout) vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
        if (sceneLayout) vkDestroyDescriptorSetLayout(device, sceneLayout, nullptr);
        if (shadowSampler) vkDestroySampler(device, shadowSampler, nullptr);
        if (renderPass) vkDestroyRenderPass(device, renderPass, nullptr);
        if (swapchain) vkDestroySwapchainKHR(device, swapchain, nullptr);

        if (device) vkDestroyDevice(device, nullptr);
        if (surface) vkDestroySurfaceKHR(instance, surface, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
        if (window) glfwDestroyWindow(window);

        glfwTerminate();
    }
};

} // namespace

int main() {
    Application app;

    try {
        app.run();
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << std::endl;
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}