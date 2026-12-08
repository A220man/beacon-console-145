/*
 * Copyright (c) 2024 Eric Mattson
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "ggml.h"

/* Cast tensor data from one type to another via Vulkan */
struct ggml_vulkan_cast_desc {
    enum ggml_type src_type;
    enum ggml_type dst_type;
};

/* Initialize a cast operation descriptor */
struct ggml_op ggml_vulkan_cast(void);

/* Register the cast op in the Vulkan backend */
void ggml_vulkan_cast_init(void);
