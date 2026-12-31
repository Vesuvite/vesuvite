// cardrun <groups> <pushes> <rounds> <module.spv>...: runs compute modules on the NVIDIA card with one storage buffer (set 0, binding 0) and one push word that counts from 0 to pushes-1.
// Prints per module the best and median time of all its dispatches together and the first words of the buffer, zeroed before each module. Used for exhaustive proofs and for the cost of a pattern.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define OK(e) do { VkResult r_ = (e); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s:%d %s = %d\n", __FILE__, __LINE__, #e, r_); exit(3); } } while (0)
enum { WORDS = 1 << 18, SHOWN = 4096 };
static VkPhysicalDevice phys;
static VkDevice dev;

static uint32_t memory_type(uint32_t bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties p;
    vkGetPhysicalDeviceMemoryProperties(phys, &p);
    for (uint32_t i = 0; i < p.memoryTypeCount; i++)
        if ((bits >> i & 1) && (p.memoryTypes[i].propertyFlags & want) == want) return i;
    fprintf(stderr, "no memory type\n");
    exit(3);
}

static VkBuffer buffer(VkMemoryPropertyFlags want, VkBufferUsageFlags use, void **map) {
    VkBufferCreateInfo ci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = WORDS * 4, .usage = use};
    VkBuffer b;
    VkMemoryRequirements q;
    VkDeviceMemory m;
    OK(vkCreateBuffer(dev, &ci, 0, &b));
    vkGetBufferMemoryRequirements(dev, b, &q);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = q.size, .memoryTypeIndex = memory_type(q.memoryTypeBits, want)};
    OK(vkAllocateMemory(dev, &ai, 0, &m));
    OK(vkBindBufferMemory(dev, b, m, 0));
    if (map) OK(vkMapMemory(dev, m, 0, VK_WHOLE_SIZE, 0, map));
    return b;
}

static int order(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: cardrun <groups> <pushes> <rounds> <module.spv>...\n"); return 64; }
    uint32_t groups = strtoul(argv[1], 0, 0), pushes = strtoul(argv[2], 0, 0);
    int rounds = atoi(argv[3]), n = argc - 4;
    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
    VkInstanceCreateInfo ii = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VkInstance inst;
    OK(vkCreateInstance(&ii, 0, &inst));
    VkPhysicalDevice all[8];
    uint32_t count = 8;
    vkEnumeratePhysicalDevices(inst, &count, all);
    VkPhysicalDeviceProperties pr;
    for (uint32_t i = 0; i < count; i++) {
        vkGetPhysicalDeviceProperties(all[i], &pr);
        if (pr.vendorID == 0x10de) { phys = all[i]; break; }
    }
    if (!phys) { fprintf(stderr, "no NVIDIA card\n"); return 3; }
    fprintf(stderr, "%s, driver %u.%u.%u\n", pr.deviceName, pr.driverVersion >> 22, pr.driverVersion >> 14 & 255, pr.driverVersion >> 6 & 255);
    VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR mr = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR};
    VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .pNext = &mr};
    VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f13};
    VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12};
    VkPhysicalDeviceFeatures2 f = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f11};
    vkGetPhysicalDeviceFeatures2(phys, &f);
    f.features.robustBufferAccess = 0;
    float one = 1;
    VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = 0, .queueCount = 1, .pQueuePriorities = &one};
    const char *ext[] = {"VK_KHR_shader_maximal_reconvergence"};
    VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi, .enabledExtensionCount = 1, .ppEnabledExtensionNames = ext};
    OK(vkCreateDevice(phys, &di, 0, &dev));
    VkQueue queue;
    vkGetDeviceQueue(dev, 0, 0, &queue);
    uint32_t *seen;
    VkBuffer work = buffer(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0);
    VkBuffer back = buffer(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT, (void **)&seen);
    VkDescriptorSetLayoutBinding lb = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0};
    VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 1, .pBindings = &lb};
    VkDescriptorSetLayout sl;
    OK(vkCreateDescriptorSetLayout(dev, &li, 0, &sl));
    VkPushConstantRange pc = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 4};
    VkPipelineLayoutCreateInfo pi = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &sl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pc};
    VkPipelineLayout pl;
    OK(vkCreatePipelineLayout(dev, &pi, 0, &pl));
    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo pp = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps};
    VkDescriptorPool pool;
    OK(vkCreateDescriptorPool(dev, &pp, 0, &pool));
    VkDescriptorSetAllocateInfo sa = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &sl};
    VkDescriptorSet set;
    OK(vkAllocateDescriptorSets(dev, &sa, &set));
    VkDescriptorBufferInfo bi = {work, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet wr = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi};
    vkUpdateDescriptorSets(dev, 1, &wr, 0, 0);
    VkPipeline *pipe = calloc(n, sizeof *pipe);
    for (int i = 0; i < n; i++) {
        FILE *fp = fopen(argv[4 + i], "rb");
        if (!fp) { perror(argv[4 + i]); return 3; }
        static uint32_t code[1 << 22];
        size_t len = fread(code, 1, sizeof code, fp);
        fclose(fp);
        VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = len, .pCode = code};
        VkShaderModule mod;
        OK(vkCreateShaderModule(dev, &mi, 0, &mod));
        VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = mod, .pName = "main"}, .layout = pl};
        OK(vkCreateComputePipelines(dev, 0, 1, &ci, 0, &pipe[i]));
    }
    VkCommandPoolCreateInfo cp = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT};
    VkCommandPool cpool;
    OK(vkCreateCommandPool(dev, &cp, 0, &cpool));
    VkCommandBufferAllocateInfo ca = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cpool, .commandBufferCount = 1};
    VkCommandBuffer cmd;
    OK(vkAllocateCommandBuffers(dev, &ca, &cmd));
    VkQueryPoolCreateInfo qp = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2};
    VkQueryPool times;
    OK(vkCreateQueryPool(dev, &qp, 0, &times));
    VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    OK(vkCreateFence(dev, &fi, 0, &fence));
    double *ms = calloc((size_t)n * rounds, sizeof *ms);
    uint32_t *first = calloc((size_t)n * SHOWN, 4);
    VkMemoryBarrier2 mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    VkDependencyInfo dep = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    for (int r = 0; r < rounds; r++)
        for (int k = 0; k < n; k++) {
            int i = (k + r) % n;
            double sum = 0;
            for (uint32_t p = 0; p < pushes; p++) {
                VkCommandBufferBeginInfo b = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                OK(vkBeginCommandBuffer(cmd, &b));
                vkCmdResetQueryPool(cmd, times, 0, 2);
                if (p == 0) vkCmdFillBuffer(cmd, work, 0, VK_WHOLE_SIZE, 0);
                vkCmdPipelineBarrier2(cmd, &dep);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[i]);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set, 0, 0);
                vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &p);
                vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, times, 0);
                vkCmdDispatch(cmd, groups, 1, 1);
                vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, times, 1);
                vkCmdPipelineBarrier2(cmd, &dep);
                if (p + 1 == pushes) {
                    VkBufferCopy c = {0, 0, WORDS * 4};
                    vkCmdCopyBuffer(cmd, work, back, 1, &c);
                }
                OK(vkEndCommandBuffer(cmd));
                VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
                OK(vkQueueSubmit(queue, 1, &si, fence));
                OK(vkWaitForFences(dev, 1, &fence, 1, 20000000000ull));
                OK(vkResetFences(dev, 1, &fence));
                uint64_t t[2];
                OK(vkGetQueryPoolResults(dev, times, 0, 2, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
                sum += (double)(t[1] - t[0]) * pr.limits.timestampPeriod / 1e6;
            }
            ms[i * rounds + r] = sum;
            if (r == 0) memcpy(first + (size_t)i * SHOWN, seen, SHOWN * 4);
            else if (memcmp(first + (size_t)i * SHOWN, seen, 4)) fprintf(stderr, "%s: word 0 changes between rounds\n", argv[4 + i]);
        }
    for (int i = 0; i < n; i++) {
        qsort(ms + i * rounds, rounds, sizeof *ms, order);
        printf("%s\t%.5f\t%.5f", argv[4 + i], ms[i * rounds], ms[i * rounds + rounds / 2]);
        int last = SHOWN;
        while (last > 1 && !first[i * SHOWN + last - 1]) last--;
        for (int w = 0; w < last; w++) printf("\t%x", first[i * SHOWN + w]);
        printf("\n");
    }
    return 0;
}
