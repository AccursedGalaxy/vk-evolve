use ash::vk;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::ffi::CStr;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceReport {
    pub index: usize,
    pub name: String,
    pub vendor: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: String,
    pub api_version: String,
    pub driver_name: String,
    pub driver_info: String,
    pub vram_mib: u64,
    pub host_visible_vram_mib: u64,
    pub uma: bool,
    pub rebar: bool,
    pub bar1_trap: bool,
    pub subgroup_size: u32,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub shared_memory_bytes: u32,
    pub fp16: bool,
    pub int_dot: bool,
    pub coopmat: bool,
    pub warnings: Vec<String>,
    pub tips: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct VulkanProbe {
    pub available: bool,
    pub error: Option<String>,
    pub devices: Vec<DeviceReport>,
}

fn cstr_to_string(buf: &[std::ffi::c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .trim()
        .to_string()
}

fn vendor_name(id: u32) -> &'static str {
    match id {
        0x1002 => "AMD",
        0x10DE => "NVIDIA",
        0x8086 => "Intel",
        0x106B => "Apple",
        0x5143 => "Qualcomm",
        0x13B5 => "ARM",
        0x10005 => "Mesa (Software)",
        _ => "Other",
    }
}

fn device_type_name(dt: vk::PhysicalDeviceType) -> &'static str {
    match dt {
        vk::PhysicalDeviceType::DISCRETE_GPU => "Discrete GPU",
        vk::PhysicalDeviceType::INTEGRATED_GPU => "Integrated GPU",
        vk::PhysicalDeviceType::VIRTUAL_GPU => "Virtual GPU",
        vk::PhysicalDeviceType::CPU => "CPU / Software",
        _ => "Other",
    }
}

pub fn probe_vulkan() -> VulkanProbe {
    let entry = match unsafe { ash::Entry::load() } {
        Ok(e) => e,
        Err(e) => {
            return VulkanProbe {
                available: false,
                error: Some(format!(
                    "Failed to load Vulkan loader (libvulkan / vulkan-1.dll): {e}"
                )),
                devices: Vec::new(),
            };
        }
    };

    let app_info = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
    let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);

    let instance = match unsafe { entry.create_instance(&create_info, None) } {
        Ok(i) => i,
        Err(_) => {
            // Fall back to Vulkan 1.1 instance if loader is older.
            let app_info_11 =
                vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 1, 0));
            let create_info_11 = vk::InstanceCreateInfo::default().application_info(&app_info_11);
            match unsafe { entry.create_instance(&create_info_11, None) } {
                Ok(i) => i,
                Err(e) => {
                    return VulkanProbe {
                        available: false,
                        error: Some(format!("vkCreateInstance failed: {e}")),
                        devices: Vec::new(),
                    };
                }
            }
        }
    };

    let phys_devices = match unsafe { instance.enumerate_physical_devices() } {
        Ok(d) => d,
        Err(e) => {
            unsafe { instance.destroy_instance(None) };
            return VulkanProbe {
                available: false,
                error: Some(format!("vkEnumeratePhysicalDevices failed: {e}")),
                devices: Vec::new(),
            };
        }
    };

    let mut devices = Vec::with_capacity(phys_devices.len());

    for (index, pdev) in phys_devices.into_iter().enumerate() {
        let base_props = unsafe { instance.get_physical_device_properties(pdev) };
        let api_major = vk::api_version_major(base_props.api_version);
        let api_minor = vk::api_version_minor(base_props.api_version);
        let api_patch = vk::api_version_patch(base_props.api_version);
        let api_version = format!("{api_major}.{api_minor}.{api_patch}");

        let exts: HashSet<String> = unsafe {
            instance
                .enumerate_device_extension_properties(pdev)
                .unwrap_or_default()
        }
        .into_iter()
        .map(|ext| cstr_to_string(&ext.extension_name))
        .collect();

        let has_driver_props = (api_major > 1 || (api_major == 1 && api_minor >= 2))
            || exts.contains("VK_KHR_driver_properties");
        let has_sg_ctrl = (api_major > 1 || (api_major == 1 && api_minor >= 3))
            || exts.contains("VK_EXT_subgroup_size_control");

        let mut driver_props = vk::PhysicalDeviceDriverProperties::default();
        let mut sg_props = vk::PhysicalDeviceSubgroupProperties::default();
        let mut sg_ctrl_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();

        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sg_props);
        if has_driver_props {
            props2 = props2.push_next(&mut driver_props);
        }
        if has_sg_ctrl {
            props2 = props2.push_next(&mut sg_ctrl_props);
        }

        if api_major > 1 || (api_major == 1 && api_minor >= 1) {
            unsafe { instance.get_physical_device_properties2(pdev, &mut props2) };
        }

        let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };
        let mut total_device_local: u64 = 0;
        let mut host_visible_device_local: u64 = 0;
        let mut host_visible_heap_indices = HashSet::new();

        for mt in mem_props
            .memory_types
            .iter()
            .take(mem_props.memory_type_count as usize)
        {
            if mt.property_flags.contains(
                vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE,
            ) {
                host_visible_heap_indices.insert(mt.heap_index as usize);
            }
        }

        for (i, heap) in mem_props
            .memory_heaps
            .iter()
            .enumerate()
            .take(mem_props.memory_heap_count as usize)
        {
            if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                total_device_local = total_device_local.saturating_add(heap.size);
                if host_visible_heap_indices.contains(&i) {
                    host_visible_device_local = host_visible_device_local.saturating_add(heap.size);
                }
            }
        }

        let vram_mib = total_device_local / (1024 * 1024);
        let host_visible_vram_mib = host_visible_device_local / (1024 * 1024);
        let uma = base_props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;
        let rebar = !uma && vram_mib > 0 && host_visible_vram_mib >= vram_mib / 2;
        let bar1_trap = !uma && vram_mib >= 2048 && host_visible_vram_mib > 0 && host_visible_vram_mib <= 512;

        let fp16 = exts.contains("VK_KHR_shader_float16_int8")
            || (api_major > 1 || (api_major == 1 && api_minor >= 2));
        let int_dot = exts.contains("VK_KHR_shader_integer_dot_product")
            || (api_major > 1 || (api_major == 1 && api_minor >= 3));
        let coopmat = exts.contains("VK_KHR_cooperative_matrix");

        let name = cstr_to_string(&base_props.device_name);
        let driver_name = if has_driver_props {
            cstr_to_string(&driver_props.driver_name)
        } else {
            String::from("unknown")
        };
        let driver_info = if has_driver_props {
            cstr_to_string(&driver_props.driver_info)
        } else {
            String::new()
        };

        let subgroup_size = if sg_props.subgroup_size > 0 {
            sg_props.subgroup_size
        } else {
            32
        };
        let min_subgroup_size = if has_sg_ctrl && sg_ctrl_props.min_subgroup_size > 0 {
            sg_ctrl_props.min_subgroup_size
        } else {
            subgroup_size
        };
        let max_subgroup_size = if has_sg_ctrl && sg_ctrl_props.max_subgroup_size > 0 {
            sg_ctrl_props.max_subgroup_size
        } else {
            subgroup_size
        };

        let mut warnings = Vec::new();
        let mut tips = Vec::new();

        if base_props.device_type == vk::PhysicalDeviceType::CPU
            || name.to_ascii_lowercase().contains("llvmpipe")
            || name.to_ascii_lowercase().contains("swiftshader")
        {
            warnings.push(
                "Software Vulkan renderer detected. Ensure your native AMD/Intel/NVIDIA Vulkan ICD is installed and selected (check VK_ICD_FILENAMES or GGML_VK_VISIBLE_DEVICES)."
                    .to_string(),
            );
        }

        if driver_name.to_ascii_lowercase().contains("dozen") {
            warnings.push(
                "Microsoft Dozen (D3D12-to-Vulkan) layer detected; compute performance can be severely degraded. Install native vendor Vulkan drivers."
                    .to_string(),
            );
        }

        if bar1_trap {
            warnings.push(format!(
                "Small host-visible VRAM window ({host_visible_vram_mib} MiB of {vram_mib} MiB); ReBAR appears disabled. This can cause severe ggml-vulkan slowdowns. Enable Above 4G Decoding / ReBAR in BIOS, or test GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1."
            ));
        }

        if base_props.vendor_id == 0x1002 && !coopmat && !uma {
            tips.push(
                "Non-CoopMat discrete AMD GPU (e.g., RDNA 2): prime candidate for Wave32 scalar Flash Attention and fused decoder optimizations."
                    .to_string(),
            );
        }

        if base_props.vendor_id == 0x1002
            && coopmat
            && !exts.contains("VK_KHR_shader_bfloat16")
            && driver_name.to_ascii_lowercase().contains("radv")
        {
            tips.push(
                "AMD RADV with cooperative matrix but without VK_KHR_shader_bfloat16 (default on RDNA 3 / GFX11): bf16 matmuls fall back to scalar FP32. On Mesa 26.1+, test RADV_EXPERIMENTAL=bfloat16 (deprecated alias RADV_PERFTEST=bfloat16 on 26.1-26.2) to opt in to bf16 cooperative matrix."
                    .to_string(),
            );
        }

        if uma {
            tips.push(
                "Integrated/unified memory GPU: token generation is memory-bandwidth bound; ensure dual-channel RAM + EXPO/XMP and sufficient BIOS UMA/VGM allocation."
                    .to_string(),
            );
        }

        devices.push(DeviceReport {
            index,
            name,
            vendor: vendor_name(base_props.vendor_id).to_string(),
            vendor_id: base_props.vendor_id,
            device_id: base_props.device_id,
            device_type: device_type_name(base_props.device_type).to_string(),
            api_version,
            driver_name,
            driver_info,
            vram_mib,
            host_visible_vram_mib,
            uma,
            rebar,
            bar1_trap,
            subgroup_size,
            min_subgroup_size,
            max_subgroup_size,
            shared_memory_bytes: base_props.limits.max_compute_shared_memory_size,
            fp16,
            int_dot,
            coopmat,
            warnings,
            tips,
        });
    }

    unsafe { instance.destroy_instance(None) };

    VulkanProbe {
        available: !devices.is_empty(),
        error: if devices.is_empty() {
            Some("Vulkan loaded, but no physical devices were found.".to_string())
        } else {
            None
        },
        devices,
    }
}
