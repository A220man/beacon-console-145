#ifndef GGML_VULKAN_UTILS_H
#define GGML_VULKAN_UTILS_H

// Minimal stub for ggml_vulkan_utils
// The cast_forward function in ggml_vulkan_cast.cpp uses some declarations from this header

// Mock function declarations that cast_forward might need
inline int ggml_vulkan_get_command_pool() { return 0; }
inline void* ggml_vulkan_get_device() { return nullptr; }
inline void* ggml_vulkan_get_queue() { return nullptr; }
inline size_t ggml_type_size(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32: return 4;
        case GGML_TYPE_F16: return 2;
        case GGML_TYPE_I32: return 4;
        case GGML_TYPE_I16: return 2;
        case GGML_TYPE_I8: return 1;
        case GGML_TYPE_NONE: return 0;
        default: return 4;
    }
}

#endif /* GGML_VULKAN_UTILS_H */
