#pragma once
// Self-contained HIP + AMD COMGR dynamic loader & gfx1151 kernel compiler.
// Links against the ROCm 7.18 runtime already present on Strix Halo
// (~/.local/opt/llama.cpp/rocm-gfx1151-b1397/) — zero sudo / zero apt SDK required.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace halo {

// ─── Minimal HIP ABI types ──────────────────────────────────────────────────
using hipError_t = int;
using hipStream_t = void*;
using hipEvent_t = void*;
using hipModule_t = void*;
using hipFunction_t = void*;
using hipGraph_t = void*;
using hipGraphExec_t = void*;

constexpr hipError_t hipSuccess = 0;
constexpr int hipMemcpyHostToDevice = 1;
constexpr int hipMemcpyDeviceToHost = 2;
constexpr int hipMemcpyDeviceToDevice = 3;
constexpr unsigned int hipHostRegisterMapped = 0x02;
constexpr unsigned int hipHostMallocMapped = 0x02;
constexpr unsigned int hipHostMallocCoherent = 0x40000000;
constexpr unsigned int hipMemAttachGlobal = 0x01;
constexpr int hipStreamCaptureModeGlobal = 0;

// Subset of hipDeviceAttribute_t values (stable ROCm ABI)
constexpr int hipDeviceAttributeMultiprocessorCount = 63;
constexpr int hipDeviceAttributeWarpSize = 87;
constexpr int hipDeviceAttributeClockRate = 5;
constexpr int hipDeviceAttributeMemoryClockRate = 56;
constexpr int hipDeviceAttributeMemoryBusWidth = 55;
constexpr int hipDeviceAttributeMaxSharedMemoryPerBlock = 47;
constexpr int hipDeviceAttributeMaxThreadsPerBlock = 51;
constexpr int hipDeviceAttributeIntegrated = 30;
constexpr int hipDeviceAttributeUnifiedAddressing = 85;
constexpr int hipDeviceAttributeManagedMemory = 38;

// ─── Minimal AMD COMGR 3.5 ABI types ────────────────────────────────────────
using amd_comgr_status_t = int;
struct amd_comgr_data_t { uint64_t handle; };
struct amd_comgr_data_set_t { uint64_t handle; };
struct amd_comgr_action_info_t { uint64_t handle; };

constexpr amd_comgr_status_t AMD_COMGR_STATUS_SUCCESS = 0;
constexpr int AMD_COMGR_LANGUAGE_HIP = 0x3;
constexpr int AMD_COMGR_DATA_KIND_SOURCE = 0x1;
constexpr int AMD_COMGR_DATA_KIND_INCLUDE = 0x2;
constexpr int AMD_COMGR_DATA_KIND_LOG = 0x5;
constexpr int AMD_COMGR_DATA_KIND_BC = 0x6;
constexpr int AMD_COMGR_DATA_KIND_RELOCATABLE = 0x7;
constexpr int AMD_COMGR_DATA_KIND_EXECUTABLE = 0x8;
constexpr int AMD_COMGR_ACTION_COMPILE_SOURCE_TO_BC = 0x2;
constexpr int AMD_COMGR_ACTION_COMPILE_SOURCE_WITH_DEVICE_LIBS_TO_BC = 0xC;
constexpr int AMD_COMGR_ACTION_CODEGEN_BC_TO_RELOCATABLE = 0x4;
constexpr int AMD_COMGR_ACTION_LINK_RELOCATABLE_TO_EXECUTABLE = 0x7;
constexpr int AMD_COMGR_ACTION_COMPILE_SOURCE_TO_EXECUTABLE = 0xE;

// ─── HIP & COMGR function tables ────────────────────────────────────────────
struct HipApi {
    void* lib_hip = nullptr;
    void* lib_comgr = nullptr;

    // HIP core
    hipError_t (*hipGetDeviceCount)(int*) = nullptr;
    hipError_t (*hipSetDevice)(int) = nullptr;
    hipError_t (*hipDeviceGetName)(char*, int, int) = nullptr;
    hipError_t (*hipDeviceGetAttribute)(int*, int, int) = nullptr;
    hipError_t (*hipMemGetInfo)(size_t*, size_t*) = nullptr;
    hipError_t (*hipGetErrorString)(hipError_t) = nullptr; // actually returns const char*
    const char* (*hipGetErrorStringStr)(hipError_t) = nullptr;

    hipError_t (*hipMalloc)(void**, size_t) = nullptr;
    hipError_t (*hipFree)(void*) = nullptr;
    hipError_t (*hipHostMalloc)(void**, size_t, unsigned int) = nullptr;
    hipError_t (*hipHostFree)(void*) = nullptr;
    hipError_t (*hipHostRegister)(void*, size_t, unsigned int) = nullptr;
    hipError_t (*hipHostUnregister)(void*) = nullptr;
    hipError_t (*hipHostGetDevicePointer)(void**, void*, unsigned int) = nullptr;
    hipError_t (*hipMallocManaged)(void**, size_t, unsigned int) = nullptr;

    hipError_t (*hipMemcpy)(void*, const void*, size_t, int) = nullptr;
    hipError_t (*hipMemcpyAsync)(void*, const void*, size_t, int, hipStream_t) = nullptr;
    hipError_t (*hipMemsetAsync)(void*, int, size_t, hipStream_t) = nullptr;

    hipError_t (*hipStreamCreate)(hipStream_t*) = nullptr;
    hipError_t (*hipStreamDestroy)(hipStream_t) = nullptr;
    hipError_t (*hipStreamSynchronize)(hipStream_t) = nullptr;
    hipError_t (*hipDeviceSynchronize)() = nullptr;

    hipError_t (*hipEventCreate)(hipEvent_t*) = nullptr;
    hipError_t (*hipEventDestroy)(hipEvent_t) = nullptr;
    hipError_t (*hipEventRecord)(hipEvent_t, hipStream_t) = nullptr;
    hipError_t (*hipEventSynchronize)(hipEvent_t) = nullptr;
    hipError_t (*hipEventElapsedTime)(float*, hipEvent_t, hipEvent_t) = nullptr;

    hipError_t (*hipModuleLoadData)(hipModule_t*, const void*) = nullptr;
    hipError_t (*hipModuleUnload)(hipModule_t) = nullptr;
    hipError_t (*hipModuleGetFunction)(hipFunction_t*, hipModule_t, const char*) = nullptr;
    hipError_t (*hipModuleLaunchKernel)(
        hipFunction_t, unsigned int, unsigned int, unsigned int,
        unsigned int, unsigned int, unsigned int,
        unsigned int, hipStream_t, void**, void**) = nullptr;

    hipError_t (*hipStreamBeginCapture)(hipStream_t, int) = nullptr;
    hipError_t (*hipStreamEndCapture)(hipStream_t, hipGraph_t*) = nullptr;
    hipError_t (*hipGraphInstantiate)(hipGraphExec_t*, hipGraph_t, void*, char*, size_t) = nullptr;
    hipError_t (*hipGraphLaunch)(hipGraphExec_t, hipStream_t) = nullptr;
    hipError_t (*hipGraphExecDestroy)(hipGraphExec_t) = nullptr;
    hipError_t (*hipGraphDestroy)(hipGraph_t) = nullptr;

    // COMGR core
    amd_comgr_status_t (*comgr_create_data_set)(amd_comgr_data_set_t*) = nullptr;
    amd_comgr_status_t (*comgr_destroy_data_set)(amd_comgr_data_set_t) = nullptr;
    amd_comgr_status_t (*comgr_create_data)(int, amd_comgr_data_t*) = nullptr;
    amd_comgr_status_t (*comgr_release_data)(amd_comgr_data_t) = nullptr;
    amd_comgr_status_t (*comgr_set_data)(amd_comgr_data_t, size_t, const char*) = nullptr;
    amd_comgr_status_t (*comgr_set_data_name)(amd_comgr_data_t, const char*) = nullptr;
    amd_comgr_status_t (*comgr_get_data)(amd_comgr_data_t, size_t*, char*) = nullptr;
    amd_comgr_status_t (*comgr_data_set_add)(amd_comgr_data_set_t, amd_comgr_data_t) = nullptr;
    amd_comgr_status_t (*comgr_action_data_count)(amd_comgr_data_set_t, int, size_t*) = nullptr;
    amd_comgr_status_t (*comgr_action_data_get_data)(amd_comgr_data_set_t, int, size_t, amd_comgr_data_t*) = nullptr;
    amd_comgr_status_t (*comgr_create_action_info)(amd_comgr_action_info_t*) = nullptr;
    amd_comgr_status_t (*comgr_destroy_action_info)(amd_comgr_action_info_t) = nullptr;
    amd_comgr_status_t (*comgr_action_info_set_isa_name)(amd_comgr_action_info_t, const char*) = nullptr;
    amd_comgr_status_t (*comgr_action_info_set_language)(amd_comgr_action_info_t, int) = nullptr;
    amd_comgr_status_t (*comgr_action_info_set_option_list)(amd_comgr_action_info_t, const char*[], size_t) = nullptr;
    amd_comgr_status_t (*comgr_action_info_set_logging)(amd_comgr_action_info_t, bool) = nullptr;
    amd_comgr_status_t (*comgr_action_info_set_device_lib_linking)(amd_comgr_action_info_t, bool) = nullptr;
    amd_comgr_status_t (*comgr_do_action)(int, amd_comgr_action_info_t, amd_comgr_data_set_t, amd_comgr_data_set_t) = nullptr;

    template <typename T>
    static void load_sym(void* lib, T& fn, const char* name) {
        fn = reinterpret_cast<T>(dlsym(lib, name));
        if (!fn) {
            throw std::runtime_error(std::string("Missing symbol: ") + name);
        }
    }

    void init(const std::string& rocm_dir = "") {
        std::vector<std::string> search_dirs;
        if (!rocm_dir.empty()) search_dirs.push_back(rocm_dir);
        if (const char* env = std::getenv("HALO_ROCM_DIR"); env && *env) search_dirs.push_back(env);
        if (const char* rp = std::getenv("ROCM_PATH"); rp && *rp) search_dirs.push_back(std::string(rp) + "/lib");
        search_dirs.push_back("/opt/rocm/lib");
        search_dirs.push_back("/usr/lib/x86_64-linux-gnu");
        search_dirs.push_back("/usr/lib64");

        auto open_lib = [&](const std::vector<const char*>& names) -> void* {
            for (const auto& dir : search_dirs) {
                for (const char* name : names) {
                    std::string full = dir + "/" + name;
                    if (void* h = dlopen(full.c_str(), RTLD_NOW | RTLD_GLOBAL)) return h;
                }
            }
            for (const char* name : names) {
                if (void* h = dlopen(name, RTLD_NOW | RTLD_GLOBAL)) return h;
            }
            throw std::runtime_error(
                std::string("dlopen failed for ") + names[0] +
                " (set HALO_ROCM_DIR=/path/to/rocm/lib or install ROCm runtime): " +
                (dlerror() ? dlerror() : "not found"));
        };

        lib_comgr = open_lib({"libamd_comgr.so", "libamd_comgr.so.3", "libamd_comgr.so.2"});
        lib_hip   = open_lib({"libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6"});

        load_sym(lib_hip, hipGetDeviceCount, "hipGetDeviceCount");
        load_sym(lib_hip, hipSetDevice, "hipSetDevice");
        load_sym(lib_hip, hipDeviceGetName, "hipDeviceGetName");
        load_sym(lib_hip, hipDeviceGetAttribute, "hipDeviceGetAttribute");
        load_sym(lib_hip, hipMemGetInfo, "hipMemGetInfo");
        load_sym(lib_hip, hipGetErrorStringStr, "hipGetErrorString");
        load_sym(lib_hip, hipMalloc, "hipMalloc");
        load_sym(lib_hip, hipFree, "hipFree");
        load_sym(lib_hip, hipHostMalloc, "hipHostMalloc");
        load_sym(lib_hip, hipHostFree, "hipHostFree");
        load_sym(lib_hip, hipHostRegister, "hipHostRegister");
        load_sym(lib_hip, hipHostUnregister, "hipHostUnregister");
        load_sym(lib_hip, hipHostGetDevicePointer, "hipHostGetDevicePointer");
        load_sym(lib_hip, hipMallocManaged, "hipMallocManaged");
        load_sym(lib_hip, hipMemcpy, "hipMemcpy");
        load_sym(lib_hip, hipMemcpyAsync, "hipMemcpyAsync");
        load_sym(lib_hip, hipMemsetAsync, "hipMemsetAsync");
        load_sym(lib_hip, hipStreamCreate, "hipStreamCreate");
        load_sym(lib_hip, hipStreamDestroy, "hipStreamDestroy");
        load_sym(lib_hip, hipStreamSynchronize, "hipStreamSynchronize");
        load_sym(lib_hip, hipDeviceSynchronize, "hipDeviceSynchronize");
        load_sym(lib_hip, hipEventCreate, "hipEventCreate");
        load_sym(lib_hip, hipEventDestroy, "hipEventDestroy");
        load_sym(lib_hip, hipEventRecord, "hipEventRecord");
        load_sym(lib_hip, hipEventSynchronize, "hipEventSynchronize");
        load_sym(lib_hip, hipEventElapsedTime, "hipEventElapsedTime");
        load_sym(lib_hip, hipModuleLoadData, "hipModuleLoadData");
        load_sym(lib_hip, hipModuleUnload, "hipModuleUnload");
        load_sym(lib_hip, hipModuleGetFunction, "hipModuleGetFunction");
        load_sym(lib_hip, hipModuleLaunchKernel, "hipModuleLaunchKernel");
        load_sym(lib_hip, hipStreamBeginCapture, "hipStreamBeginCapture");
        load_sym(lib_hip, hipStreamEndCapture, "hipStreamEndCapture");
        load_sym(lib_hip, hipGraphInstantiate, "hipGraphInstantiate");
        load_sym(lib_hip, hipGraphLaunch, "hipGraphLaunch");
        load_sym(lib_hip, hipGraphExecDestroy, "hipGraphExecDestroy");
        load_sym(lib_hip, hipGraphDestroy, "hipGraphDestroy");

        load_sym(lib_comgr, comgr_create_data_set, "amd_comgr_create_data_set");
        load_sym(lib_comgr, comgr_destroy_data_set, "amd_comgr_destroy_data_set");
        load_sym(lib_comgr, comgr_create_data, "amd_comgr_create_data");
        load_sym(lib_comgr, comgr_release_data, "amd_comgr_release_data");
        load_sym(lib_comgr, comgr_set_data, "amd_comgr_set_data");
        load_sym(lib_comgr, comgr_set_data_name, "amd_comgr_set_data_name");
        load_sym(lib_comgr, comgr_get_data, "amd_comgr_get_data");
        load_sym(lib_comgr, comgr_data_set_add, "amd_comgr_data_set_add");
        load_sym(lib_comgr, comgr_action_data_count, "amd_comgr_action_data_count");
        load_sym(lib_comgr, comgr_action_data_get_data, "amd_comgr_action_data_get_data");
        load_sym(lib_comgr, comgr_create_action_info, "amd_comgr_create_action_info");
        load_sym(lib_comgr, comgr_destroy_action_info, "amd_comgr_destroy_action_info");
        load_sym(lib_comgr, comgr_action_info_set_isa_name, "amd_comgr_action_info_set_isa_name");
        load_sym(lib_comgr, comgr_action_info_set_language, "amd_comgr_action_info_set_language");
        load_sym(lib_comgr, comgr_action_info_set_option_list, "amd_comgr_action_info_set_option_list");
        load_sym(lib_comgr, comgr_action_info_set_logging, "amd_comgr_action_info_set_logging");
        load_sym(lib_comgr, comgr_action_info_set_device_lib_linking, "amd_comgr_action_info_set_device_lib_linking");
        load_sym(lib_comgr, comgr_do_action, "amd_comgr_do_action");
    }

    void check_hip(hipError_t err, const char* what) const {
        if (err != hipSuccess) {
            throw std::runtime_error(std::string(what) + " failed: " +
                                     (hipGetErrorStringStr ? hipGetErrorStringStr(err) : std::to_string(err)));
        }
    }

    // Minimal HIP device preamble so .hip source needs zero external ROCm headers.
    static std::string hip_preamble() {
        return R"HIP(
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
typedef unsigned long size_t;

#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __forceinline__ __attribute__((always_inline)) inline

struct dim3_t { uint32_t x, y, z; };
struct uint4_t { uint32_t x, y, z, w; };
struct float4_t { float x, y, z, w; };

#define threadIdx_x __builtin_amdgcn_workitem_id_x()
#define threadIdx_y __builtin_amdgcn_workitem_id_y()
#define threadIdx_z __builtin_amdgcn_workitem_id_z()
#define blockIdx_x  __builtin_amdgcn_workgroup_id_x()
#define blockIdx_y  __builtin_amdgcn_workgroup_id_y()
#define blockIdx_z  __builtin_amdgcn_workgroup_id_z()

extern "C" __device__ uint64_t __ockl_get_local_size(uint32_t dim);
extern "C" __device__ uint64_t __ockl_get_num_groups(uint32_t dim);
#define blockDim_x ((uint32_t)__ockl_get_local_size(0))
#define blockDim_y ((uint32_t)__ockl_get_local_size(1))
#define blockDim_z ((uint32_t)__ockl_get_local_size(2))
#define gridDim_x  ((uint32_t)__ockl_get_num_groups(0))
#define gridDim_y  ((uint32_t)__ockl_get_num_groups(1))
#define gridDim_z  ((uint32_t)__ockl_get_num_groups(2))

#define __syncthreads() do { \
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); \
    __builtin_amdgcn_s_barrier(); \
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup"); \
} while (0)

// RDNA 3.5 wave32 shuffle down via ds_bpermute
__device__ __forceinline__ float shfl_down_f32(float val, int delta) {
    int lane = threadIdx_x & 31;
    int src = lane + delta;
    if (src >= 32) src = lane;
    int bits = __builtin_bit_cast(int, val);
    int res = __builtin_amdgcn_ds_bpermute(src << 2, bits);
    return __builtin_bit_cast(float, res);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += shfl_down_f32(v, 16);
    v += shfl_down_f32(v, 8);
    v += shfl_down_f32(v, 4);
    v += shfl_down_f32(v, 2);
    v += shfl_down_f32(v, 1);
    return v;
}

extern "C" __device__ float __ocml_exp_f32(float);
extern "C" __device__ float __ocml_exp2_f32(float);
extern "C" __device__ float __ocml_log_f32(float);
extern "C" __device__ float __ocml_sqrt_f32(float);
extern "C" __device__ float __ocml_rsqrt_f32(float);
extern "C" __device__ float __ocml_sin_f32(float);
extern "C" __device__ float __ocml_cos_f32(float);
extern "C" __device__ float __ocml_tanh_f32(float);
extern "C" __device__ float __ocml_pow_f32(float, float);

__device__ __forceinline__ float expf(float x) { return __ocml_exp_f32(x); }
__device__ __forceinline__ float logf(float x) { return __ocml_log_f32(x); }
__device__ __forceinline__ float sqrtf(float x) { return __ocml_sqrt_f32(x); }
__device__ __forceinline__ float rsqrtf(float x) { return __ocml_rsqrt_f32(x); }
__device__ __forceinline__ float sinf(float x) { return __ocml_sin_f32(x); }
__device__ __forceinline__ float cosf(float x) { return __ocml_cos_f32(x); }
__device__ __forceinline__ float tanhf(float x) { return __ocml_tanh_f32(x); }
__device__ __forceinline__ float f16_to_f32(uint16_t h) {
    _Float16 f = __builtin_bit_cast(_Float16, h);
    return (float)f;
}
__device__ __forceinline__ uint16_t f32_to_f16(float x) {
    _Float16 f = (_Float16)x;
    return __builtin_bit_cast(uint16_t, f);
}
__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    return __builtin_bit_cast(float, u);
}
)HIP";
    }

    // Compile HIP C++ kernel source directly to gfx1151 HSACO ELF bytes using COMGR.
    std::vector<uint8_t> compile_hip_to_hsaco(const std::string& kernel_src,
                                              const std::string& unit_name = "kernel.hip",
                                              const std::string& isa = "amdgcn-amd-amdhsa--gfx1151") const {
        std::string full_src = hip_preamble() + "\n#line 1 \"" + unit_name + "\"\n" + kernel_src;

        amd_comgr_data_set_t in_set{}, bc_set{}, reloc_set{}, exec_set{};
        amd_comgr_data_t src_data{};
        amd_comgr_action_info_t info{};

        auto dump_log = [&](amd_comgr_data_set_t ds) -> std::string {
            size_t cnt = 0;
            comgr_action_data_count(ds, AMD_COMGR_DATA_KIND_LOG, &cnt);
            std::string out;
            for (size_t i = 0; i < cnt; ++i) {
                amd_comgr_data_t ld{};
                if (comgr_action_data_get_data(ds, AMD_COMGR_DATA_KIND_LOG, i, &ld) == 0) {
                    size_t sz = 0;
                    comgr_get_data(ld, &sz, nullptr);
                    std::string s(sz, '\0');
                    comgr_get_data(ld, &sz, s.data());
                    out += s;
                    comgr_release_data(ld);
                }
            }
            return out;
        };

        auto cleanup = [&]() {
            if (info.handle) comgr_destroy_action_info(info);
            if (in_set.handle) comgr_destroy_data_set(in_set);
            if (bc_set.handle) comgr_destroy_data_set(bc_set);
            if (reloc_set.handle) comgr_destroy_data_set(reloc_set);
            if (exec_set.handle) comgr_destroy_data_set(exec_set);
        };

        if (comgr_create_data_set(&in_set) != 0 || comgr_create_data_set(&bc_set) != 0 ||
            comgr_create_data_set(&reloc_set) != 0 || comgr_create_data_set(&exec_set) != 0) {
            cleanup();
            throw std::runtime_error("comgr_create_data_set failed");
        }
        if (comgr_create_data(AMD_COMGR_DATA_KIND_SOURCE, &src_data) != 0) {
            cleanup();
            throw std::runtime_error("comgr_create_data failed");
        }

        comgr_set_data(src_data, full_src.size(), full_src.data());
        comgr_set_data_name(src_data, unit_name.c_str());
        comgr_data_set_add(in_set, src_data);
        comgr_release_data(src_data);

        comgr_create_action_info(&info);
        comgr_action_info_set_language(info, AMD_COMGR_LANGUAGE_HIP);
        comgr_action_info_set_isa_name(info, isa.c_str());
        comgr_action_info_set_logging(info, true);
        comgr_action_info_set_device_lib_linking(info, true);

        const char* bc_opts[] = { "-O3", "-ffast-math", "-fgpu-rdc" };
        comgr_action_info_set_option_list(info, bc_opts, sizeof(bc_opts) / sizeof(bc_opts[0]));

        // Step 1: HIP source -> LLVM bitcode (with embedded ocml/ockl)
        amd_comgr_status_t st = comgr_do_action(
            AMD_COMGR_ACTION_COMPILE_SOURCE_WITH_DEVICE_LIBS_TO_BC, info, in_set, bc_set);
        if (st != AMD_COMGR_STATUS_SUCCESS) {
            std::string log = dump_log(bc_set);
            cleanup();
            throw std::runtime_error("COMGR step 1 (source->bc) failed:\n" + log);
        }

        // Step 2: LLVM bitcode -> gfx1151 relocatable ELF (.o)
        const char* cg_opts[] = { "-O3" };
        comgr_action_info_set_option_list(info, cg_opts, 1);
        st = comgr_do_action(AMD_COMGR_ACTION_CODEGEN_BC_TO_RELOCATABLE, info, bc_set, reloc_set);
        if (st != AMD_COMGR_STATUS_SUCCESS) {
            std::string log = dump_log(reloc_set);
            cleanup();
            throw std::runtime_error("COMGR step 2 (bc->reloc) failed:\n" + log);
        }

        // Step 3: relocatable ELF -> HSACO executable
        comgr_action_info_set_option_list(info, nullptr, 0);
        st = comgr_do_action(AMD_COMGR_ACTION_LINK_RELOCATABLE_TO_EXECUTABLE, info, reloc_set, exec_set);
        if (st != AMD_COMGR_STATUS_SUCCESS) {
            std::string log = dump_log(exec_set);
            cleanup();
            throw std::runtime_error("COMGR step 3 (reloc->exec) failed:\n" + log);
        }

        size_t n_exec = 0;
        comgr_action_data_count(exec_set, AMD_COMGR_DATA_KIND_EXECUTABLE, &n_exec);
        if (n_exec == 0) {
            std::string log = dump_log(exec_set);
            cleanup();
            throw std::runtime_error("COMGR produced 0 executable objects:\n" + log);
        }
        amd_comgr_data_t exe{};
        comgr_action_data_get_data(exec_set, AMD_COMGR_DATA_KIND_EXECUTABLE, 0, &exe);
        size_t sz = 0;
        comgr_get_data(exe, &sz, nullptr);
        std::vector<uint8_t> hsaco(sz);
        comgr_get_data(exe, &sz, reinterpret_cast<char*>(hsaco.data()));
        comgr_release_data(exe);

        cleanup();
        return hsaco;
    }

    hipModule_t compile_and_load(const std::string& kernel_src,
                                 const std::string& unit_name = "kernel.hip") const {
        auto hsaco = compile_hip_to_hsaco(kernel_src, unit_name);
        hipModule_t mod = nullptr;
        check_hip(hipModuleLoadData(&mod, hsaco.data()), "hipModuleLoadData");
        return mod;
    }
};

} // namespace halo
