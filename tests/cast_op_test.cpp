// Minimal test for ggml_vulkan_cast op
#include <cstdio>
#include <cstring>
#include "../src/ggml/vulkan/include/ggml_vulkan_cast.h"

int main() {
    // Test that the op descriptor can be created
    struct ggml_op op = ggml_vulkan_cast();
    
    // Verify basic op fields
    printf("Op name: %s\n", op.name);
    printf("Op params: %d\n", op.params);
    printf("Op forward: %p\n", (void*)op.forward);
    printf("Op backward: %p\n", (void*)op.backward);
    
    // Verify src/dst type arrays
    printf("Src types count: %d\n", op.src_count);
    printf("Dst types count: %d\n", op.dst_count);
    
    // Verify the forward function is set (not nullptr)
    bool forward_set = op.forward != nullptr;
    printf("Op forward set: %s\n", forward_set ? "true" : "false");
    
    // Verify op name
    bool name_ok = op.name && strcmp(op.name, "cast") == 0;
    
    // Success if name is correct AND forward is set
    if (name_ok && forward_set) {
        printf("SUCCESS: cast op initialized correctly with forward function\n");
        return 0;
    } else {
        printf("FAIL: ");
        if (!name_ok) printf("op name mismatch or null\n");
        if (!forward_set) printf("forward function not set (nullptr)\n");
        return 1;
    }
}
