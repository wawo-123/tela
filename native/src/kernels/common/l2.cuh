#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

// Requires CUDA 13.4+ ptxas (13.1 left cache_hint operands uninitialized on some fills).
#ifndef TELA_L2_HINTS
#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
#define TELA_L2_HINTS 1
#else
#define TELA_L2_HINTS 0
#endif
#endif

namespace h3::l2 {

enum class Evict : uint8_t {
    none,
    first,
    normal,
    last,
};

template <Evict E>
inline constexpr bool k_hinted = (TELA_L2_HINTS != 0) && (E != Evict::none);

template <class Fn>
inline void dispatch_evict(bool evict_first, Fn&& fn) {
#if TELA_L2_HINTS
    if (evict_first) {
        fn(std::integral_constant<Evict, Evict::first>{});
        return;
    }
#else
    (void)evict_first;
#endif
    fn(std::integral_constant<Evict, Evict::none>{});
}

template <Evict E>
__device__ __forceinline__ uint64_t policy() {
    unsigned long long pol = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (k_hinted<E>) {
        if constexpr (E == Evict::first) {
            asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        } else if constexpr (E == Evict::last) {
            asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
        } else {
            asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
        }
    }
#endif
    return static_cast<uint64_t>(pol);
}

// Volatile asm keeps streaming weight loads ahead of pdl_wait_fenced.
template <Evict E>
__device__ __forceinline__ uint4 ld_stream(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 r;
    if constexpr (k_hinted<E>) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(ptr), "l"(pol));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(ptr));
    }
    return r;
#else
    (void)pol;
    return __ldg(static_cast<const uint4*>(ptr));
#endif
}

template <Evict E>
__device__ __forceinline__ uint4 ld_stream_256b(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 r;
    if constexpr (k_hinted<E>) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(ptr), "l"(pol));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(ptr));
    }
    return r;
#else
    (void)pol;
    return __ldg(static_cast<const uint4*>(ptr));
#endif
}

template <Evict E>
__device__ __forceinline__ uint16_t ld_u16_hinted(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned short v;
    if constexpr (k_hinted<E>) {
        asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(ptr), "l"(pol));
    } else {
        asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    }
    return static_cast<uint16_t>(v);
#else
    (void)pol;
    return __ldg(static_cast<const uint16_t*>(ptr));
#endif
}

template <Evict E>
__device__ __forceinline__ uint8_t ld_u8_hinted(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned short v;
    if constexpr (k_hinted<E>) {
        asm volatile("ld.global.nc.L2::cache_hint.u8 %0, [%1], %2;" : "=h"(v) : "l"(ptr), "l"(pol));
    } else {
        asm volatile("ld.global.nc.u8 %0, [%1];" : "=h"(v) : "l"(ptr));
    }
    return static_cast<uint8_t>(v);
#else
    (void)pol;
    return __ldg(static_cast<const uint8_t*>(ptr));
#endif
}

// Memory clobber preserves ordering after pdl_wait for KV lines written earlier in the step.
template <Evict E>
__device__ __forceinline__ uint4 ld_kv(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 r;
    if constexpr (k_hinted<E>) {
        asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(ptr), "l"(pol)
                     : "memory");
    } else {
        asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(ptr)
                     : "memory");
    }
    return r;
#else
    (void)pol;
    return *static_cast<const uint4*>(ptr);
#endif
}

template <Evict E>
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, uint64_t pol) {
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (k_hinted<E>) {
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                     :: "r"(dst), "l"(gmem), "l"(pol)
                     : "memory");
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(gmem) : "memory");
    }
#else
    (void)pol;
    *static_cast<uint4*>(smem) = *static_cast<const uint4*>(gmem);
#endif
}

template <Evict E>
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, int src_bytes,
                                           uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    if constexpr (k_hinted<E>) {
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
                     :: "r"(dst), "l"(gmem), "r"(src_bytes), "l"(pol)
                     : "memory");
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(dst), "l"(gmem), "r"(src_bytes)
                     : "memory");
    }
#else
    (void)pol;
    auto* d = static_cast<uint8_t*>(smem);
    const auto* s = static_cast<const uint8_t*>(gmem);
    for (int i = 0; i < 16; ++i) d[i] = (i < src_bytes) ? s[i] : 0u;
#endif
}

template <Evict E>
__device__ __forceinline__ void st16(void* ptr, uint4 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (k_hinted<E>) {
        asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1,%2,%3,%4}, %5;"
                     :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol)
                     : "memory");
    } else {
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                     :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                     : "memory");
    }
#else
    (void)pol;
    *static_cast<uint4*>(ptr) = v;
#endif
}


// ld.global.cs emits LDG.E.EF to avoid polluting L1/L2 with single-use state_in.
__device__ __forceinline__ float4 load_f32x4_cs(const float* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
#else
    return *reinterpret_cast<const float4*>(p);
#endif
}

__device__ __forceinline__ float2 load_f32x2_cs(const float* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float2 v;
    asm volatile("ld.global.cs.v2.f32 {%0, %1}, [%2];"
                 : "=f"(v.x), "=f"(v.y)
                 : "l"(p)
                 : "memory");
    return v;
#else
    return *reinterpret_cast<const float2*>(p);
#endif
}

__device__ __forceinline__ uint2 load_u32x2_cs(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p)
                 : "memory");
    return v;
#else
    return *reinterpret_cast<const uint2*>(p);
#endif
}

__device__ __forceinline__ uint32_t load_u32_cs(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return *reinterpret_cast<const uint32_t*>(p);
#endif
}

// st.global.cs emits GPU-scope STG.E.EF without st.global.wt STRONG.SYS stalls.
__device__ __forceinline__ void store_f32x4_cs(float* p, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
#else
    *reinterpret_cast<float4*>(p) = v;
#endif
}

__device__ __forceinline__ void store_f32x2_cs(float* p, float2 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};"
                 :: "l"(p), "f"(v.x), "f"(v.y)
                 : "memory");
#else
    *reinterpret_cast<float2*>(p) = v;
#endif
}

__device__ __forceinline__ void store_u32x2_cs(void* p, uint2 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};"
                 :: "l"(p), "r"(v.x), "r"(v.y)
                 : "memory");
#else
    *reinterpret_cast<uint2*>(p) = v;
#endif
}

__device__ __forceinline__ void store_u32_cs(void* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    *reinterpret_cast<uint32_t*>(p) = v;
#endif
}

template <Evict E>
__device__ __forceinline__ uint4 ld_cached(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 r;
    if constexpr (k_hinted<E>) {
        asm("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
            : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
            : "l"(ptr), "l"(pol));
    } else {
        asm("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
            : "l"(ptr));
    }
    return r;
#else
    (void)pol;
    return __ldg(static_cast<const uint4*>(ptr));
#endif
}

template <Evict E>
__device__ __forceinline__ uint4 ld_cached_rw(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 r;
    if constexpr (k_hinted<E>) {
        asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(ptr), "l"(pol)
                     : "memory");
    } else {
        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(ptr)
                     : "memory");
    }
    return r;
#else
    (void)pol;
    return *static_cast<const uint4*>(ptr);
#endif
}

template <Evict E>
__device__ __forceinline__ uint4 ld_rw(const void* ptr, uint64_t pol) {
    return ld_kv<E>(ptr, pol);
}

template <Evict E>
__device__ __forceinline__ void st8(void* ptr, uint2 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (k_hinted<E>) {
        asm volatile("st.global.L2::cache_hint.v2.b32 [%0], {%1,%2}, %3;"
                     :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol)
                     : "memory");
    } else {
        asm volatile("st.global.v2.b32 [%0], {%1,%2};"
                     :: "l"(ptr), "r"(v.x), "r"(v.y)
                     : "memory");
    }
#else
    (void)pol;
    *static_cast<uint2*>(ptr) = v;
#endif
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(gmem) : "memory");
#else
    const uint4 v = *static_cast<const uint4*>(gmem);
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
#endif
}

}  // namespace h3::l2
