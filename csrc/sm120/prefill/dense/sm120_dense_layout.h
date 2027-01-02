#pragma once

#include <ATen/ATen.h>
#include <cstdint>

namespace flash::detail {

// BF16 tensor maps can describe packed QKV views directly. Other loaders
// assume dense token/head rows. Even a contiguous slice can be misaligned.
inline void normalize_dense_input(at::Tensor& t, bool allow_strides) {
    if ((reinterpret_cast<uintptr_t>(t.data_ptr()) & 15) == 0) {
        if (t.is_contiguous()) return;
        if (allow_strides && t.stride(2) == 1 && t.stride(1) > 0 && t.stride(0) > 0 &&
            (t.stride(1) | t.stride(0)) % 8 == 0 &&
            t.size(0) * t.stride(0) + t.size(1) * t.stride(1) <= 0x7fffffffLL)
            return;
    }
    t = t.clone(at::MemoryFormat::Contiguous);
}

// Tensor maps and the tile planner index a dense array of token offsets.
// Keep a shared copy for self-attention so the direct dQ proof still applies.
inline void normalize_boundaries(at::Tensor& cq, at::Tensor& ck, const at::Tensor& q) {
    TORCH_CHECK(cq.dim() == 1 && ck.dim() == 1 && cq.numel() == ck.numel() &&
                cq.scalar_type() == at::kInt && ck.scalar_type() == at::kInt &&
                cq.device() == q.device() && ck.device() == q.device(),
                "SM120 needs matching 1D int32 sequence boundaries on Q's device");
    if (cq.is_contiguous() && ck.is_contiguous()) return;
    const bool shared = cq.data_ptr() == ck.data_ptr() && cq.stride(0) == ck.stride(0);
    cq = cq.contiguous();
    ck = shared ? cq : ck.contiguous();
}

// TMA addresses tokens with 32-bit coordinates and full-width byte strides.
// The fallback loaders still use 32-bit element offsets.
inline void check_dense_index_range(const at::Tensor& q, const at::Tensor& k, bool tma) {
    TORCH_CHECK(q.size(0) * q.size(1) <= 0x7fffff00LL && k.size(0) * k.size(1) <= 0x7fffff00LL &&
                q.size(1) <= 65535 && k.size(1) <= 65535,
                "SM120 token/head count exceeds the kernel index range");
    TORCH_CHECK(tma || (q.numel() <= 0x7fffffffLL && k.numel() <= 0x7fffffffLL),
                "SM120 tensors with more than INT_MAX elements require the TMA kernels");
}

} // namespace flash::detail
