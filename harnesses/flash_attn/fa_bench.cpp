#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace {

#define VK_CHECK(expr)                                                                 \
    do {                                                                               \
        VkResult _res = (expr);                                                        \
        if (_res != VK_SUCCESS) {                                                      \
            std::fprintf(stderr, "Vulkan error %d at %s:%d\n", int(_res), __FILE__,    \
                         __LINE__);                                                    \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

struct Config {
    std::string spv_path;
    uint32_t hsk = 64;
    uint32_t hsv = 64;
    uint32_t n = 1500;
    uint32_t kv = 1500;
    uint32_t nh = 20;

    // Default specialization constants match ggml-vulkan RDNA 2 stock encoder config.
    uint32_t wg = 128;
    uint32_t br = 8;
    uint32_t bc = 32;
    uint32_t d_split = 8;
    uint32_t row_split = 1;
    uint32_t sg = 64;
    uint32_t shmem_staging = 0;
    uint32_t flags = 0;
    uint32_t limit_shmem = 26 * 1024 / 16;

    uint32_t warmup = 5;
    uint32_t iters = 25;
    uint32_t seed = 42;
    bool verify = true;
    bool validate = false;
    bool require_validation = false;
    float max_abs_tol = 2e-3f;
    float max_rmse_tol = 5e-4f;
    std::string ref_cache_dir;
};

struct PushConstants {
    uint32_t N, KV;
    uint32_t ne1, ne2, ne3;
    uint32_t neq2, n_kv_cache, nek2, nek3, nev2, nev3, nem1, nem2, nem3;
    uint32_t nb01, nb02, nb03;
    uint32_t nb11, nb12, nb13;
    uint32_t nb21, nb22, nb23;
    float scale, max_bias, logit_softcap;
    uint32_t mask_n_head_log2;
    float m0, m1;
    uint32_t gqa_ratio, split_kv, k_num;
};
static_assert(sizeof(PushConstants) == 128, "PushConstants must match ggml-vulkan layout");

uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = int((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return uint16_t(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return uint16_t(sign | 0x7BFFu);
    return uint16_t(sign | (uint32_t(exp) << 10) | ((mant + 0x1000u) >> 13));
}

float f16_to_f32(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant != 0) {
            exp = 127 - 14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FFu;
            out = sign | (exp << 23) | (mant << 13);
        } else {
            out = sign;
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

uint32_t xorshift32(uint32_t &state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

float rand_uniform(uint32_t &state, float scale) {
    return (float(xorshift32(state) & 0xFFFFFFu) / float(0x800000u) - 1.0f) * scale;
}

std::vector<uint32_t> read_spv(const std::string &path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "Failed to open SPIR-V file: %s\n", path.c_str());
        std::exit(1);
    }
    std::streamsize size = f.tellg();
    if (size <= 0 || (size % 4) != 0) {
        std::fprintf(stderr, "Invalid SPIR-V size (%lld): %s\n", (long long)size, path.c_str());
        std::exit(1);
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint32_t> data(size_t(size) / 4);
    f.read(reinterpret_cast<char *>(data.data()), size);
    return data;
}

uint32_t find_memory_type(VkPhysicalDevice phys, uint32_t type_bits, VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & props) == props) {
            return i;
        }
    }
    std::fprintf(stderr, "Failed to find suitable Vulkan memory type\n");
    std::exit(1);
}

struct Buffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
};

Buffer create_buffer(VkDevice dev, VkPhysicalDevice phys, VkDeviceSize size,
                     VkBufferUsageFlags usage, VkMemoryPropertyFlags props) {
    Buffer b;
    b.size = size;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(dev, &bi, nullptr, &b.buf));

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, b.buf, &req);

    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = find_memory_type(phys, req.memoryTypeBits, props);
    VK_CHECK(vkAllocateMemory(dev, &ai, nullptr, &b.mem));
    VK_CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
    return b;
}

void destroy_buffer(VkDevice dev, Buffer &b) {
    if (b.buf) vkDestroyBuffer(dev, b.buf, nullptr);
    if (b.mem) vkFreeMemory(dev, b.mem, nullptr);
    b = {};
}

uint32_t g_validation_errors = 0;

VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT,
    const VkDebugUtilsMessengerCallbackDataEXT *data,
    void *) {
    if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        ++g_validation_errors;
        std::fprintf(stderr, "[VK_VALIDATION] %s\n", data->pMessage);
    }
    return VK_FALSE;
}

bool has_validation_layer() {
    uint32_t count = 0;
    vkEnumerateInstanceLayerProperties(&count, nullptr);
    std::vector<VkLayerProperties> layers(count);
    vkEnumerateInstanceLayerProperties(&count, layers.data());
    for (const auto &l : layers) {
        if (std::strcmp(l.layerName, "VK_LAYER_KHRONOS_validation") == 0) return true;
    }
    return false;
}

void compute_cpu_reference(const Config &cfg, const std::vector<float> &q,
                           const std::vector<uint16_t> &k_f16,
                           const std::vector<uint16_t> &v_f16,
                           std::vector<float> &out) {
    const uint32_t N = cfg.n, KV = cfg.kv, NH = cfg.nh, D = cfg.hsk, DV = cfg.hsv;
    const float scale = 1.0f / std::sqrt(float(D));

    std::vector<float> k_f32(k_f16.size());
    std::vector<float> v_f32(v_f16.size());
    for (size_t i = 0; i < k_f16.size(); ++i) k_f32[i] = f16_to_f32(k_f16[i]);
    for (size_t i = 0; i < v_f16.size(); ++i) v_f32[i] = f16_to_f32(v_f16[i]);

    out.assign(size_t(N) * NH * DV, 0.0f);

#pragma omp parallel for schedule(static)
    for (int64_t idx = 0; idx < int64_t(NH) * N; ++idx) {
        const uint32_t h = uint32_t(idx / N);
        const uint32_t r = uint32_t(idx % N);
        const float *q_row = &q[(size_t(h) * N + r) * D];
        const float *k_head = &k_f32[size_t(h) * KV * D];
        const float *v_head = &v_f32[size_t(h) * KV * DV];

        std::vector<float> scores(KV);
        float max_s = -std::numeric_limits<float>::infinity();
        for (uint32_t c = 0; c < KV; ++c) {
            const float *k_row = k_head + size_t(c) * D;
            float dot = 0.0f;
            for (uint32_t d = 0; d < D; ++d) dot += q_row[d] * k_row[d];
            float s = dot * scale;
            scores[c] = s;
            if (s > max_s) max_s = s;
        }

        double sum_p = 0.0;
        for (uint32_t c = 0; c < KV; ++c) {
            float p = std::exp(scores[c] - max_s);
            scores[c] = p;
            sum_p += double(p);
        }
        const float inv_sum = float(1.0 / sum_p);

        // ggml flash_attn output layout: dst(HSV, NH, N, 1) -> [r, h, d]
        float *o_row = &out[(size_t(r) * NH + h) * DV];
        std::vector<double> acc(DV, 0.0);
        for (uint32_t c = 0; c < KV; ++c) {
            const double p = double(scores[c]);
            const float *v_row = v_head + size_t(c) * DV;
            for (uint32_t d = 0; d < DV; ++d) acc[d] += p * double(v_row[d]);
        }
        for (uint32_t d = 0; d < DV; ++d) o_row[d] = float(acc[d]) * inv_sum;
    }
}

Config parse_args(int argc, char **argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_u32 = [&]() -> uint32_t {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return uint32_t(std::stoul(argv[++i]));
        };
        auto next_str = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--hsk") cfg.hsk = next_u32();
        else if (a == "--hsv") cfg.hsv = next_u32();
        else if (a == "--n") cfg.n = next_u32();
        else if (a == "--kv") cfg.kv = next_u32();
        else if (a == "--nh") cfg.nh = next_u32();
        else if (a == "--wg") cfg.wg = next_u32();
        else if (a == "--br") cfg.br = next_u32();
        else if (a == "--bc") cfg.bc = next_u32();
        else if (a == "--d-split") cfg.d_split = next_u32();
        else if (a == "--row-split") cfg.row_split = next_u32();
        else if (a == "--sg") cfg.sg = next_u32();
        else if (a == "--shmem-staging") cfg.shmem_staging = next_u32();
        else if (a == "--flags") cfg.flags = next_u32();
        else if (a == "--limit-shmem") cfg.limit_shmem = next_u32();
        else if (a == "--warmup") cfg.warmup = next_u32();
        else if (a == "--iters") cfg.iters = next_u32();
        else if (a == "--seed") cfg.seed = next_u32();
        else if (a == "--no-verify") cfg.verify = false;
        else if (a == "--validate") cfg.validate = true;
        else if (a == "--require-validation") { cfg.validate = true; cfg.require_validation = true; }
        else if (a == "--ref-cache-dir") cfg.ref_cache_dir = next_str();
        else if (a[0] != '-' && cfg.spv_path.empty()) cfg.spv_path = a;
        else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            std::exit(2);
        }
    }
    if (cfg.spv_path.empty()) {
        std::fprintf(stderr, "Usage: fa_bench <shader.spv> [--n 1500 --kv 1500 --nh 20 --hsk 64 --hsv 64 ...]\n");
        std::exit(2);
    }
    return cfg;
}

}  // namespace

int main(int argc, char **argv) {
    Config cfg = parse_args(argc, argv);
    auto spv = read_spv(cfg.spv_path);

    bool use_validation = cfg.validate && has_validation_layer();
    if (cfg.require_validation && !use_validation) {
        std::fprintf(stderr, "ERROR: VK_LAYER_KHRONOS_validation requested but not installed.\n");
        return 1;
    }

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "vk-evolve-fa-bench";
    app.apiVersion = VK_API_VERSION_1_3;

    std::vector<const char *> layers;
    std::vector<const char *> inst_exts;
    if (use_validation) {
        layers.push_back("VK_LAYER_KHRONOS_validation");
        inst_exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }

    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    ici.enabledLayerCount = uint32_t(layers.size());
    ici.ppEnabledLayerNames = layers.data();
    ici.enabledExtensionCount = uint32_t(inst_exts.size());
    ici.ppEnabledExtensionNames = inst_exts.data();

    VkInstance instance = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));

    VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
    if (use_validation) {
        auto create_fn = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"));
        if (create_fn) {
            VkDebugUtilsMessengerCreateInfoEXT dci{
                VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
            dci.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT |
                                  VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT;
            dci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                              VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT;
            dci.pfnUserCallback = debug_callback;
            VK_CHECK(create_fn(instance, &dci, nullptr, &messenger));
        }
    }

    uint32_t dev_count = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &dev_count, nullptr));
    if (dev_count == 0) {
        std::fprintf(stderr, "No Vulkan devices found\n");
        return 1;
    }
    std::vector<VkPhysicalDevice> devs(dev_count);
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &dev_count, devs.data()));
    VkPhysicalDevice phys = devs[0];

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(phys, &props);

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, qfs.data());
    uint32_t compute_qf = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            compute_qf = i;
            break;
        }
    }
    if (compute_qf == UINT32_MAX) {
        std::fprintf(stderr, "No compute queue family found\n");
        return 1;
    }

    float q_prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = compute_qf;
    qci.queueCount = 1;
    qci.pQueuePriorities = &q_prio;

    VkPhysicalDeviceVulkan13Features feat13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    feat13.subgroupSizeControl = VK_TRUE;

    VkPhysicalDeviceVulkan12Features feat12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    feat12.pNext = &feat13;
    feat12.shaderFloat16 = VK_TRUE;
    feat12.shaderInt8 = VK_TRUE;
    feat12.storageBuffer8BitAccess = VK_TRUE;
    feat12.shaderSubgroupExtendedTypes = VK_TRUE;

    VkPhysicalDeviceVulkan11Features feat11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    feat11.pNext = &feat12;
    feat11.storageBuffer16BitAccess = VK_TRUE;

    VkPhysicalDeviceFeatures2 feat2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    feat2.pNext = &feat11;

    std::vector<const char *> dev_exts;
    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> exts(ext_count);
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, exts.data());

#ifdef VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME
    VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE dot2_feat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MIXED_FLOAT_DOT_PRODUCT_FEATURES_VALVE};
    for (const auto &e : exts) {
        if (std::strcmp(e.extensionName,
                        VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME) == 0) {
            dev_exts.push_back(VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME);
            dot2_feat.shaderMixedFloatDotProductFloat16AccFloat32 = VK_TRUE;
            feat13.pNext = &dot2_feat;
            break;
        }
    }
#endif

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &feat2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = uint32_t(dev_exts.size());
    dci.ppEnabledExtensionNames = dev_exts.data();

    VkDevice device = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &device));

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, compute_qf, 0, &queue);

    // Prepare deterministic inputs.
    const size_t q_elems = size_t(cfg.nh) * cfg.n * cfg.hsk;
    const size_t k_elems = size_t(cfg.nh) * cfg.kv * cfg.hsk;
    const size_t v_elems = size_t(cfg.nh) * cfg.kv * cfg.hsv;
    const size_t o_elems = size_t(cfg.n) * cfg.nh * cfg.hsv;

    uint32_t rng = cfg.seed;
    std::vector<float> h_q(q_elems);
    std::vector<uint16_t> h_k(k_elems);
    std::vector<uint16_t> h_v(v_elems);
    for (auto &x : h_q) x = rand_uniform(rng, 0.5f);
    for (auto &x : h_k) x = f32_to_f16(rand_uniform(rng, 0.5f));
    for (auto &x : h_v) x = f32_to_f16(rand_uniform(rng, 0.5f));

    const VkDeviceSize q_bytes = q_elems * sizeof(float);
    const VkDeviceSize k_bytes = k_elems * sizeof(uint16_t);
    const VkDeviceSize v_bytes = v_elems * sizeof(uint16_t);
    const VkDeviceSize o_bytes = o_elems * sizeof(float);

    const VkMemoryPropertyFlags dev_mem = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const VkMemoryPropertyFlags host_mem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    Buffer d_q = create_buffer(device, phys, q_bytes,
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               dev_mem);
    Buffer d_k = create_buffer(device, phys, k_bytes,
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               dev_mem);
    Buffer d_v = create_buffer(device, phys, v_bytes,
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               dev_mem);
    Buffer d_o = create_buffer(device, phys, o_bytes,
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                               dev_mem);

    VkDeviceSize staging_bytes = std::max({q_bytes, k_bytes, v_bytes, o_bytes});
    Buffer staging = create_buffer(
        device, phys, staging_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_mem);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = compute_qf;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(device, &cpci, nullptr, &pool));

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(device, &cbai, &cmd));

    auto copy_to_device = [&](const void *src, Buffer &dst, VkDeviceSize bytes) {
        void *mapped = nullptr;
        VK_CHECK(vkMapMemory(device, staging.mem, 0, bytes, 0, &mapped));
        std::memcpy(mapped, src, bytes);
        vkUnmapMemory(device, staging.mem);

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        VkBufferCopy region{0, 0, bytes};
        vkCmdCopyBuffer(cmd, staging.buf, dst.buf, 1, &region);
        VK_CHECK(vkEndCommandBuffer(cmd));

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));
    };

    copy_to_device(h_q.data(), d_q, q_bytes);
    copy_to_device(h_k.data(), d_k, k_bytes);
    copy_to_device(h_v.data(), d_v, v_bytes);

    // Build descriptor set layout matching ggml-vulkan flash_attn (10 storage buffers).
    VkDescriptorSetLayoutBinding bindings[10]{};
    for (uint32_t i = 0; i < 10; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 10;
    dslci.pBindings = bindings;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(device, &dslci, nullptr, &dsl));

    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 10};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &pool_size;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(device, &dpci, nullptr, &dpool));

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(device, &dsai, &dset));

    Buffer *bound[10] = {&d_q, &d_k, &d_v, &d_q, &d_q, &d_o, &d_q, &d_q, &d_q, &d_q};
    VkDescriptorBufferInfo dbis[10]{};
    VkWriteDescriptorSet writes[10]{};
    for (uint32_t i = 0; i < 10; ++i) {
        dbis[i] = {bound[i]->buf, 0, bound[i]->size};
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = dset;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &dbis[i];
    }
    vkUpdateDescriptorSets(device, 10, writes, 0, nullptr);

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants)};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    VkPipelineLayout playout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(device, &plci, nullptr, &playout));

    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spv.size() * sizeof(uint32_t);
    smci.pCode = spv.data();
    VkShaderModule smod = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(device, &smci, nullptr, &smod));

    const uint32_t clamp = (cfg.kv % cfg.bc) != 0 ? 1u : 0u;
    uint32_t spec_vals[18] = {
        cfg.wg,            // 0  WorkGroupSize
        cfg.br,            // 1  Br
        cfg.bc,            // 2  Bc
        cfg.hsk,           // 3  HSK
        cfg.hsv,           // 4  HSV
        clamp,             // 5  Clamp
        cfg.d_split,       // 6  D_split
        cfg.row_split,     // 7  row_split
        cfg.sg,            // 8  SubGroupSize
        cfg.shmem_staging, // 9  SHMEM_STAGING
        cfg.flags,         // 10 Flags
        cfg.limit_shmem,   // 11 LIMIT_OCCUPANCY_SHMEM
        1u,                // 12 FaTypeK = GGML_TYPE_F16
        1u,                // 13 FaTypeV = GGML_TYPE_F16
        2u,                // 14 FaBlockBytesK
        2u,                // 15 FaBlockBytesV
        0u,                // 16 BiasBins
        1u,                // 17 GQA_TOK
    };
    VkSpecializationMapEntry spec_entries[18]{};
    for (uint32_t i = 0; i < 18; ++i) {
        spec_entries[i] = {i, i * uint32_t(sizeof(uint32_t)), sizeof(uint32_t)};
    }
    VkSpecializationInfo spec_info{18, spec_entries, sizeof(spec_vals), spec_vals};

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg_info{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    sg_info.requiredSubgroupSize = cfg.sg;

    VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stage.pNext = (cfg.sg > 0) ? &sg_info : nullptr;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = smod;
    stage.pName = "main";
    stage.pSpecializationInfo = &spec_info;

    VkComputePipelineCreateInfo cp_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cp_info.stage = stage;
    cp_info.layout = playout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cp_info, nullptr, &pipeline));

    PushConstants pc{};
    pc.N = cfg.n;
    pc.KV = cfg.kv;
    pc.ne1 = cfg.nh;
    pc.ne2 = cfg.n;
    pc.ne3 = 1;
    pc.neq2 = cfg.nh;
    pc.n_kv_cache = cfg.kv;
    pc.nek2 = cfg.nh;
    pc.nek3 = 1;
    pc.nev2 = cfg.nh;
    pc.nev3 = 1;
    pc.nb01 = cfg.hsk;
    pc.nb02 = cfg.hsk * cfg.n * uint32_t(sizeof(float));
    pc.nb03 = pc.nb02 * cfg.nh;
    pc.nb11 = cfg.hsk;
    pc.nb12 = cfg.hsk * cfg.kv * uint32_t(sizeof(uint16_t));
    pc.nb13 = pc.nb12 * cfg.nh;
    pc.nb21 = cfg.hsv;
    pc.nb22 = cfg.hsv * cfg.kv * uint32_t(sizeof(uint16_t));
    pc.nb23 = pc.nb22 * cfg.nh;
    pc.scale = 1.0f / std::sqrt(float(cfg.hsk));
    pc.mask_n_head_log2 = 1u << uint32_t(std::floor(std::log2(double(cfg.nh))));
    pc.m0 = 1.0f;
    pc.m1 = 1.0f;
    pc.gqa_ratio = 1;
    pc.split_kv = cfg.kv;
    pc.k_num = 1;

    const uint32_t wg_x = (cfg.n + cfg.br - 1) / cfg.br;
    const uint32_t wg_y = cfg.nh;
    const uint32_t wg_z = 1;

    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2;
    VkQueryPool qpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateQueryPool(device, &qpci, nullptr, &qpool));

    auto run_once = [&](double *elapsed_us) {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        vkCmdResetQueryPool(cmd, qpool, 0, 2);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset, 0,
                                nullptr);
        vkCmdPushConstants(cmd, playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
        vkCmdDispatch(cmd, wg_x, wg_y, wg_z);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
        VK_CHECK(vkEndCommandBuffer(cmd));

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));

        if (elapsed_us) {
            uint64_t ts[2] = {0, 0};
            VK_CHECK(vkGetQueryPoolResults(device, qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                           VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
            *elapsed_us = double(ts[1] - ts[0]) * double(props.limits.timestampPeriod) / 1000.0;
        }
    };

    // Correctness check first (never benchmark an incorrect shader).
    run_once(nullptr);
    bool pass = (g_validation_errors == 0);
    float max_abs_err = 0.0f;
    double rmse = 0.0;
    uint32_t non_finite = 0;

    if (cfg.verify) {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        VkBufferCopy region{0, 0, o_bytes};
        vkCmdCopyBuffer(cmd, d_o.buf, staging.buf, 1, &region);
        VK_CHECK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));

        std::vector<float> h_o(o_elems);
        void *mapped = nullptr;
        VK_CHECK(vkMapMemory(device, staging.mem, 0, o_bytes, 0, &mapped));
        std::memcpy(h_o.data(), mapped, o_bytes);
        vkUnmapMemory(device, staging.mem);

        std::string ref_path;
        if (!cfg.ref_cache_dir.empty()) {
            char name[128];
            std::snprintf(name, sizeof(name), "/ref_%u_%u_%u_%u_%u_s%u.f32",
                          cfg.hsk, cfg.hsv, cfg.nh, cfg.n, cfg.kv, cfg.seed);
            ref_path = cfg.ref_cache_dir + name;
        }
        std::vector<float> ref;
        bool loaded_cache = false;
        if (!ref_path.empty()) {
            std::ifstream rf(ref_path, std::ios::binary | std::ios::ate);
            if (rf && size_t(rf.tellg()) == o_bytes) {
                rf.seekg(0, std::ios::beg);
                ref.resize(o_elems);
                rf.read(reinterpret_cast<char *>(ref.data()), std::streamsize(o_bytes));
                loaded_cache = true;
            }
        }
        if (!loaded_cache) {
            compute_cpu_reference(cfg, h_q, h_k, h_v, ref);
            if (!ref_path.empty()) {
                std::ofstream wf(ref_path, std::ios::binary);
                if (wf) wf.write(reinterpret_cast<const char *>(ref.data()), std::streamsize(o_bytes));
            }
        }

        double sq_sum = 0.0;
        for (size_t i = 0; i < o_elems; ++i) {
            if (!std::isfinite(h_o[i])) {
                ++non_finite;
                continue;
            }
            float diff = std::fabs(h_o[i] - ref[i]);
            if (diff > max_abs_err) max_abs_err = diff;
            sq_sum += double(diff) * double(diff);
        }
        rmse = std::sqrt(sq_sum / double(o_elems));
        if (non_finite > 0 || max_abs_err > cfg.max_abs_tol || rmse > cfg.max_rmse_tol) {
            pass = false;
        }
    }

    // Benchmark only if correctness passed.
    double median_us = 0.0, min_us = 0.0, max_us = 0.0, tflops = 0.0;
    if (pass && cfg.iters > 0) {
        for (uint32_t i = 0; i < cfg.warmup; ++i) run_once(nullptr);
        std::vector<double> times(cfg.iters);
        for (uint32_t i = 0; i < cfg.iters; ++i) run_once(&times[i]);
        std::sort(times.begin(), times.end());
        median_us = times[times.size() / 2];
        min_us = times.front();
        max_us = times.back();
        const double flops = 2.0 * double(cfg.nh) * double(cfg.n) * double(cfg.kv) *
                             double(cfg.hsk + cfg.hsv);
        tflops = flops / (median_us * 1e6);
    }

    std::printf(
        "status=%s gpu=\"%s\" shape=%ux%ux%ux%u validation=%s val_errors=%u "
        "non_finite=%u max_abs_err=%.6g rmse=%.6g median_us=%.2f min_us=%.2f "
        "max_us=%.2f tflops=%.3f\n",
        pass ? "PASS" : "FAIL", props.deviceName, cfg.hsk, cfg.nh, cfg.n, cfg.kv,
        use_validation ? "on" : "unavailable", g_validation_errors, non_finite, max_abs_err,
        rmse, median_us, min_us, max_us, tflops);

    vkDestroyQueryPool(device, qpool, nullptr);
    vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyShaderModule(device, smod, nullptr);
    vkDestroyPipelineLayout(device, playout, nullptr);
    vkDestroyDescriptorPool(device, dpool, nullptr);
    vkDestroyDescriptorSetLayout(device, dsl, nullptr);
    vkDestroyCommandPool(device, pool, nullptr);
    destroy_buffer(device, staging);
    destroy_buffer(device, d_o);
    destroy_buffer(device, d_v);
    destroy_buffer(device, d_k);
    destroy_buffer(device, d_q);
    vkDestroyDevice(device, nullptr);
    if (messenger) {
        auto destroy_fn = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"));
        if (destroy_fn) destroy_fn(instance, messenger, nullptr);
    }
    vkDestroyInstance(instance, nullptr);

    return pass ? 0 : 1;
}
