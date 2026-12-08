# Product development plan

Each round completes one feature or repair. Future items are planned, not implemented claims.

## Current round

ops-implementation

## Roadmap

### ops-implementation — Implement missing ggml ops for Vulkan backend

Status: done

Acceptance:
- Op implements required ggml function without crashing
- Test suite passes for selected op

Implementation: `src/ggml/vulkan/include/ggml_vulkan_cast.h - op header/descriptor`, `src/ggml/vulkan/src/ggml_vulkan_cast.cpp - op implementation`

Tests: `tests/cast_op_test.cpp - minimal test for op initialization`

