# Hardware & Vulkan Baseline (`pegasus`)

Captured: 2026-12-08

## System
- **CPU:** AMD Ryzen 7 5800X (8 cores / 16 threads, Zen 3)
- **RAM:** 32 GB DDR4
- **OS / Kernel:** Arch Linux (Omarchy), kernel `7.2.8-9-omarchy`

## GPU & Vulkan Stack
- **GPU:** AMD Radeon RX 6800 XT (`RADV NAVI21`, PCI `0x1002:0x73bf`, RDNA 2 / `gfx1030`)
- **Driver:** Mesa `26.2.5-arch1.1` (`DRIVER_ID_MESA_RADV`)
- **Vulkan API:** `1.4.354` (loader `1.4.363`)
- **Shader compiler:** `glslc` (`2026.4`, SDK `1.4.363.0`)

## Compute-Relevant Limits & Extensions
- `maxComputeSharedMemorySize`: `65536` bytes (64 KB LDS)
- `maxComputeWorkGroupInvocations`: `1024`
- `subgroupSize`: default `64`, `minSubgroupSize = 32`, `maxSubgroupSize = 64`, `subgroupSizeControl = true`
- **Supported:** `VK_KHR_16bit_storage`, `VK_KHR_8bit_storage`, `VK_KHR_shader_float16_int8`, `VK_KHR_shader_integer_dot_product`
- **Not supported:** `VK_KHR_cooperative_matrix` (confirmed — RDNA 2 has no hardware WMMA)

## Action Items Spotted
- `VK_LAYER_KHRONOS_validation` is not currently installed. Install Arch package `vulkan-validation-layers` before Phase 1 correctness-gate verification.
