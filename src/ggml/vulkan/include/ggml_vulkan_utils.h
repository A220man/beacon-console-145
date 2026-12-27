#ifndef GGML_VULKAN_UTILS_H
#define GGML_VULKAN_UTILS_H

// Minimal stub for ggml_vulkan_utils
// The cast_forward function in ggml_vulkan_cast.cpp uses some declarations from this header

// Mock function declarations that cast_forward might need
inline int ggml_vulkan_get_command_pool() { return 0; }
inline void* ggml_vulkan_get_device() { return nullptr; }
inline void* ggml_vulkan_get_queue() { return nullptr; }

#endif /* GGML_VULKAN_UTILS_H */
