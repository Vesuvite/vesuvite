// pbin <spv> <groups> <iters> <submits> <save|load> <file> [name]: control.c with the pipeline kept as VK_KHR_pipeline_binary data; prints the driver's global key
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#define OK(x) do { VkResult r_ = (x); if (r_) { fprintf(stderr, "%s = %d\n", #x, r_); exit(1); } } while (0)
static int cmp(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return x < y ? -1 : x > y; }
int main(int n, char **v) {
    if (n < 7) return 2;
    int load = !strcmp(v[5], "load");
    uint32_t groups = atoi(v[2]), iters = atoi(v[3]), submits = atoi(v[4]);
    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_4};
    const char *ie[] = {"VK_EXT_debug_utils"}, *de[] = {"VK_KHR_pipeline_binary"};
    VkInstance in; OK(vkCreateInstance(&(VkInstanceCreateInfo){VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app, .enabledExtensionCount = 1, .ppEnabledExtensionNames = ie}, 0, &in));
    VkPhysicalDevice all[8], pd = 0; uint32_t c = 8; vkEnumeratePhysicalDevices(in, &c, all); VkPhysicalDeviceProperties pr;
    for (uint32_t i = 0; i < c; i++) { vkGetPhysicalDeviceProperties(all[i], &pr); if (pr.vendorID == 0x10de) { pd = all[i]; break; } }
    if (!pd) { fprintf(stderr, "no NVIDIA GPU\n"); return 1; }
    float one = 1; VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1, .pQueuePriorities = &one};
    VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .vulkanMemoryModel = 1, .vulkanMemoryModelDeviceScope = 1};
    VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .pNext = &f12, .synchronization2 = 1};
    VkPhysicalDeviceVulkan14Features f14 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES, .pNext = &f13, .maintenance5 = 1};
    VkPhysicalDevicePipelineBinaryFeaturesKHR fb = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR, .pNext = &f14, .pipelineBinaries = 1};
    VkDevice d; OK(vkCreateDevice(pd, &(VkDeviceCreateInfo){VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &fb, .enabledExtensionCount = 1, .ppEnabledExtensionNames = de, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi}, 0, &d));
    #define F(x) PFN_##x x = (PFN_##x)vkGetDeviceProcAddr(d, #x)
    F(vkGetPipelineKeyKHR); F(vkCreatePipelineBinariesKHR); F(vkGetPipelineBinaryDataKHR); F(vkSetDebugUtilsObjectNameEXT);
    VkPipelineBinaryKeyKHR key = {VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR}; OK(vkGetPipelineKeyKHR(d, 0, &key)); printf("global key ");
    for (uint32_t i = 0; i < key.keySize; i++) printf("%02x", key.key[i]);
    printf(" uuid "); for (int i = 0; i < 16; i++) printf("%02x", pr.pipelineCacheUUID[i]); printf("\n");
    VkQueue q; vkGetDeviceQueue(d, 0, 0, &q);
    VkBuffer b; OK(vkCreateBuffer(d, &(VkBufferCreateInfo){VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = 1 << 20, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT}, 0, &b));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(d, b, &mr); VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp); uint32_t mt = 0;
    while (!(mr.memoryTypeBits >> mt & 1 && mp.memoryTypes[mt].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) mt++;
    VkDeviceMemory m; OK(vkAllocateMemory(d, &(VkMemoryAllocateInfo){VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = mt}, 0, &m)); OK(vkBindBufferMemory(d, b, m, 0));
    VkDescriptorSetLayoutBinding sb[2] = {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT}, {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT}};
    VkDescriptorSetLayout sl; OK(vkCreateDescriptorSetLayout(d, &(VkDescriptorSetLayoutCreateInfo){VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = sb}, 0, &sl));
    VkPushConstantRange pc = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 4}; VkPipelineLayout pl;
    OK(vkCreatePipelineLayout(d, &(VkPipelineLayoutCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &sl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pc}, 0, &pl));
    VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}}; VkDescriptorPool dp;
    OK(vkCreateDescriptorPool(d, &(VkDescriptorPoolCreateInfo){VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 2, .pPoolSizes = ps}, 0, &dp));
    VkDescriptorSet s; OK(vkAllocateDescriptorSets(d, &(VkDescriptorSetAllocateInfo){VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &sl}, &s));
    VkDescriptorBufferInfo bi[2] = {{b, 0, 1 << 20}, {b, 1 << 19, 16384}}; VkWriteDescriptorSet w[2];
    for (int i = 0; i < 2; i++) w[i] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = s, .dstBinding = i, .descriptorCount = 1, .descriptorType = sb[i].descriptorType, .pBufferInfo = &bi[i]};
    vkUpdateDescriptorSets(d, 2, w, 0, 0);
    static uint32_t code[1 << 18]; static unsigned char blob[1 << 24]; VkShaderModule sm = 0; VkPipelineBinaryKHR pb[8]; VkPipelineBinaryKeyKHR ks[8]; VkPipelineBinaryDataKHR ds[8]; uint32_t nb = 0; size_t at = 0;
    FILE *f = fopen(load ? v[6] : v[1], "rb"); if (!f) { perror("open"); return 1; }
    if (load) {
        if (fread(&nb, 4, 1, f) != 1 || nb > 8) return 1;
        for (uint32_t i = 0; i < nb; i++) { if (fread(&ks[i], sizeof ks[i], 1, f) != 1 || fread(&ds[i].dataSize, sizeof(size_t), 1, f) != 1 || fread(blob + at, 1, ds[i].dataSize, f) != ds[i].dataSize) return 1; ks[i].pNext = 0; ds[i].pData = blob + at; at += ds[i].dataSize; }
        VkPipelineBinaryKeysAndDataKHR kd = {nb, ks, ds}; VkPipelineBinaryHandlesInfoKHR h = {VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR, .pipelineBinaryCount = nb, .pPipelineBinaries = pb};
        OK(vkCreatePipelineBinariesKHR(d, &(VkPipelineBinaryCreateInfoKHR){VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR, .pKeysAndDataInfo = &kd}, 0, &h));
    } else { size_t len = fread(code, 1, sizeof code, f); OK(vkCreateShaderModule(d, &(VkShaderModuleCreateInfo){VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = len, .pCode = code}, 0, &sm)); }
    fclose(f);
    VkPipelineBinaryInfoKHR use = {VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR, .binaryCount = nb, .pPipelineBinaries = pb}; VkPipelineCreateFlags2CreateInfo keep = {VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO, .flags = VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR};
    VkPipeline p; OK(vkCreateComputePipelines(d, 0, 1, &(VkComputePipelineCreateInfo){VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .pNext = load ? (void *)&use : (void *)&keep, .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main"}, .layout = pl}, 0, &p));
    if (n > 7) OK(vkSetDebugUtilsObjectNameEXT(d, &(VkDebugUtilsObjectNameInfoEXT){VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT, .objectType = VK_OBJECT_TYPE_PIPELINE, .objectHandle = (uint64_t)p, .pObjectName = v[7]}));
    if (!load) {
        VkPipelineBinaryHandlesInfoKHR h = {VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR}; VkPipelineBinaryCreateInfoKHR ci = {VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR, .pipeline = p};
        OK(vkCreatePipelineBinariesKHR(d, &ci, 0, &h)); h.pPipelineBinaries = pb; OK(vkCreatePipelineBinariesKHR(d, &ci, 0, &h)); f = fopen(v[6], "wb"); fwrite(&h.pipelineBinaryCount, 4, 1, f);
        for (uint32_t i = 0; i < h.pipelineBinaryCount; i++) { size_t z = 0; VkPipelineBinaryDataInfoKHR di = {VK_STRUCTURE_TYPE_PIPELINE_BINARY_DATA_INFO_KHR, .pipelineBinary = pb[i]}; ks[i] = (VkPipelineBinaryKeyKHR){VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
            OK(vkGetPipelineBinaryDataKHR(d, &di, &ks[i], &z, 0)); OK(vkGetPipelineBinaryDataKHR(d, &di, &ks[i], &z, blob)); fwrite(&ks[i], sizeof ks[i], 1, f); fwrite(&z, sizeof z, 1, f); fwrite(blob, 1, z, f); }
        fclose(f);
    }
    VkCommandPool cp; OK(vkCreateCommandPool(d, &(VkCommandPoolCreateInfo){VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT}, 0, &cp));
    VkCommandBuffer cb; OK(vkAllocateCommandBuffers(d, &(VkCommandBufferAllocateInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp, .commandBufferCount = 1}, &cb));
    VkFence fe; OK(vkCreateFence(d, &(VkFenceCreateInfo){VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}, 0, &fe));
    VkQueryPool qp; OK(vkCreateQueryPool(d, &(VkQueryPoolCreateInfo){VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2}, 0, &qp));
    double *ms = malloc(submits * sizeof *ms);
    for (uint32_t i = 0; i < submits; i++) {
        OK(vkBeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
        vkCmdFillBuffer(cb, b, 0, 1 << 20, 7);
        VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, 0, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, 0, 0, 0);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &s, 0, 0); vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &iters);
        vkCmdResetQueryPool(cb, qp, 0, 2); vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qp, 0); vkCmdDispatch(cb, groups, 1, 1); vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qp, 1);
        OK(vkEndCommandBuffer(cb)); OK(vkQueueSubmit(q, 1, &(VkSubmitInfo){VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb}, fe)); OK(vkWaitForFences(d, 1, &fe, 1, 10000000000ull)); OK(vkResetFences(d, 1, &fe));
        uint64_t t[2]; OK(vkGetQueryPoolResults(d, qp, 0, 2, 16, t, 8, VK_QUERY_RESULT_64_BIT)); ms[i] = (t[1] - t[0]) * pr.limits.timestampPeriod / 1e6;
    }
    qsort(ms, submits, sizeof *ms, cmp); printf("%s groups=%u iters=%u median %.4f ms\n", v[1], groups, iters, ms[submits / 2]); return 0;
}
