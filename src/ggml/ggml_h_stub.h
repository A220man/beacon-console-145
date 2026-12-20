#ifndef GGML_H_STUB_H
#define GGML_H_STUB_H

enum ggml_type {
    GGML_TYPE_F32 = 0,
    GGML_TYPE_F16 = 1,
    GGML_TYPE_I32 = 2,
    GGML_TYPE_I16 = 3,
    GGML_TYPE_I8 = 4,
    GGML_TYPE_NONE = 5
};

struct ggml_tensor {
    enum ggml_type type;
    float* data;
    int ne[4];
};

struct ggml_op {
    enum ggml_type* src_types;
    int src_count;
    enum ggml_type* dst_types;
    int dst_count;
    const char* name;
    int params;
    void (*forward)(struct ggml_tensor* dst, const struct ggml_tensor* src);
    void (*backward)(struct ggml_tensor* dst, const struct ggml_tensor* src);
};

// Minimal vulkan types for the stub
#define VK_CHECK(x) (void)(x)
#define VK_NULL_HANDLE 0
#define VkCommandBuffer int
#define VkDevice int
#define VkQueue int
#define VkBufferCreateInfo int
#define VkMemoryAllocateInfo int
#define VkMemoryRequirements int
#define VkBuffer int
#define VkDeviceMemory int
#define VkStructureType 0

#endif
