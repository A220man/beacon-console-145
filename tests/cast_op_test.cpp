// Minimal test for ggml_vulkan_cast op
#include "../src/ggml/vulkan/include/ggml_vulkan_cast.h"
#include <stdio.h>

int main() {
    // Test that the op descriptor can be created
    struct ggml_op op = ggml_vulkan_cast();
    
    // Verify basic op fields
    printf("Op name: %s
", op.name);
    printf("Op params: %d
", op.params);
    printf("Op forward: %p
", (void*)op.forward);
    printf("Op backward: %p
", (void*)op.backward);
    
    // Verify src/dst type arrays
    printf("Src types count: %d
", op.src_count);
    printf("Dst types count: %d
", op.dst_count);
    
    if (op.name && strcmp(op.name, "cast") == 0) {
        printf("SUCCESS: cast op initialized correctly
");
        return 0;
    } else {
        printf("FAIL: op name mismatch
");
        return 1;
    }
}
