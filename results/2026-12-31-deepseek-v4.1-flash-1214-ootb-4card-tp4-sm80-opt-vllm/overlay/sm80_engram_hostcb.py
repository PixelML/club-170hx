"""CUDA-Graph-safe C++ host callback + optional RAM hot-cache for disk-offloaded Engram."""
from __future__ import annotations

import os
from functools import cache
from pathlib import Path
import torch

_CPP_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <unistd.h>
#include <fcntl.h>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
#include <algorithm>

struct EngramHotCache {
    uint64_t mask = 0;          // n_slots - 1 (power of 2)
    int64_t row_b = 0;
    int64_t scale_b = 0;
    std::vector<int64_t> tags;  // -1 = empty
    std::vector<uint8_t> w_data;
    std::vector<uint8_t> s_data;
    std::mutex mu;

    EngramHotCache(uint64_t n_slots, int64_t rb, int64_t sb)
        : mask(n_slots - 1), row_b(rb), scale_b(sb),
          tags(n_slots, -1),
          w_data(n_slots * static_cast<size_t>(rb)),
          s_data(n_slots * static_cast<size_t>(sb)) {}
};

static inline void pread_full(int fd, void* dst, size_t n, off_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < n) {
        ssize_t r = ::pread(fd, p + done, n - done, off + static_cast<off_t>(done));
        if (r <= 0) {
            std::memset(p + done, 0, n - done);
            return;
        }
        done += static_cast<size_t>(r);
    }
}

struct GraphLookupTask {
    int w_fd;
    int s_fd;
    int64_t w_base;
    int64_t s_base;
    int64_t row_b;
    int64_t scale_b;
    int64_t vocab_start;
    int64_t vocab_end;
    int64_t num_tokens;
    int64_t valid_heads;
    int64_t local_heads;
    const int64_t* ids_pinned;   // [num_tokens, valid_heads] contiguous
    uint8_t* w_pinned;           // [num_tokens * local_heads, row_b]
    uint8_t* s_pinned;           // [num_tokens * local_heads, scale_b]
    int64_t* compact_pinned;     // [num_tokens, local_heads]
    EngramHotCache* cache;       // nullable (HOTCACHE=0 -> nullptr)
};

struct MissJob {
    int64_t slot_out;
    int64_t r;
    uint64_t cache_idx;
};

static void CUDART_CB engram_host_callback(void* user_data) {
    auto* t = static_cast<GraphLookupTask*>(user_data);
    const int64_t T = t->num_tokens;
    const int64_t VH = t->valid_heads;
    const int64_t LH = t->local_heads;
    const int64_t rb = t->row_b;
    const int64_t sb = t->scale_b;
    const int64_t vs = t->vocab_start;
    const int64_t ve = t->vocab_end;
    EngramHotCache* c = t->cache;

    std::vector<MissJob> misses;
    misses.reserve(static_cast<size_t>(T * VH));

    {
        std::unique_lock<std::mutex> lock;
        if (c != nullptr) lock = std::unique_lock<std::mutex>(c->mu);
        for (int64_t tok = 0; tok < T; ++tok) {
            for (int64_t h = 0; h < LH; ++h) {
                int64_t slot_out = tok * LH + h;
                if (h >= VH) {
                    t->compact_pinned[slot_out] = -1;
                    continue;
                }
                int64_t gid = t->ids_pinned[tok * VH + h];
                if (gid < vs || gid >= ve) {
                    t->compact_pinned[slot_out] = -1;
                    continue;
                }
                int64_t r = gid - vs;
                t->compact_pinned[slot_out] = slot_out;
                uint8_t* wd = t->w_pinned + slot_out * rb;
                uint8_t* sd = t->s_pinned + slot_out * sb;
                if (c != nullptr) {
                    uint64_t idx = (static_cast<uint64_t>(r) * 11400714819323198485ULL) & c->mask;
                    if (c->tags[idx] == r) {
                        std::memcpy(wd, c->w_data.data() + idx * static_cast<size_t>(rb), static_cast<size_t>(rb));
                        std::memcpy(sd, c->s_data.data() + idx * static_cast<size_t>(sb), static_cast<size_t>(sb));
                    } else {
                        misses.push_back(MissJob{slot_out, r, idx});
                    }
                } else {
                    misses.push_back(MissJob{slot_out, r, 0});
                }
            }
        }
    }

    const size_t n_miss = misses.size();
    if (n_miss == 0) return;

    if (n_miss == 1) {
        const auto& m = misses[0];
        pread_full(t->w_fd, t->w_pinned + m.slot_out * rb, static_cast<size_t>(rb), static_cast<off_t>(t->w_base + m.r * rb));
        pread_full(t->s_fd, t->s_pinned + m.slot_out * sb, static_cast<size_t>(sb), static_cast<off_t>(t->s_base + m.r * sb));
    } else {
        // Issue concurrent NVMe preads for all misses in parallel (critical for c=4/c=8 + DSpark k=5)
        const size_t n_thr = std::min<size_t>(n_miss, 16);
        std::vector<std::thread> pool;
        pool.reserve(n_thr);
        size_t step = (n_miss + n_thr - 1) / n_thr;
        for (size_t th = 0; th < n_thr; ++th) {
            size_t lo = th * step;
            size_t hi = std::min(lo + step, n_miss);
            if (lo >= hi) break;
            pool.emplace_back([&, lo, hi]() {
                for (size_t k = lo; k < hi; ++k) {
                    const auto& m = misses[k];
                    pread_full(t->w_fd, t->w_pinned + m.slot_out * rb, static_cast<size_t>(rb), static_cast<off_t>(t->w_base + m.r * rb));
                    pread_full(t->s_fd, t->s_pinned + m.slot_out * sb, static_cast<size_t>(sb), static_cast<off_t>(t->s_base + m.r * sb));
                }
            });
        }
        for (auto& th : pool) th.join();
    }

    if (c != nullptr) {
        std::lock_guard<std::mutex> lock(c->mu);
        for (const auto& m : misses) {
            std::memcpy(c->w_data.data() + m.cache_idx * static_cast<size_t>(rb), t->w_pinned + m.slot_out * rb, static_cast<size_t>(rb));
            std::memcpy(c->s_data.data() + m.cache_idx * static_cast<size_t>(sb), t->s_pinned + m.slot_out * sb, static_cast<size_t>(sb));
            c->tags[m.cache_idx] = m.r;
        }
    }
}

int64_t create_hotcache(int64_t n_slots, int64_t row_b, int64_t scale_b) {
    auto* c = new EngramHotCache(static_cast<uint64_t>(n_slots), row_b, scale_b);
    return reinterpret_cast<int64_t>(c);
}

void destroy_hotcache(int64_t handle) {
    if (handle != 0) {
        delete reinterpret_cast<EngramHotCache*>(handle);
    }
}

int64_t create_graph_task(
    int w_fd, int s_fd,
    int64_t w_base, int64_t s_base,
    int64_t row_b, int64_t scale_b,
    int64_t vocab_start, int64_t vocab_end,
    int64_t num_tokens, int64_t valid_heads, int64_t local_heads,
    torch::Tensor ids_pinned,
    torch::Tensor w_pinned,
    torch::Tensor s_pinned,
    torch::Tensor compact_pinned,
    int64_t cache_handle
) {
    ::posix_fadvise(w_fd, 0, 0, POSIX_FADV_RANDOM);
    ::posix_fadvise(s_fd, 0, 0, POSIX_FADV_RANDOM);
    auto* t = new GraphLookupTask{
        w_fd, s_fd, w_base, s_base, row_b, scale_b,
        vocab_start, vocab_end, num_tokens, valid_heads, local_heads,
        ids_pinned.data_ptr<int64_t>(),
        w_pinned.data_ptr<uint8_t>(),
        s_pinned.data_ptr<uint8_t>(),
        compact_pinned.data_ptr<int64_t>(),
        reinterpret_cast<EngramHotCache*>(cache_handle),
    };
    return reinterpret_cast<int64_t>(t);
}

void launch_graph_task(int64_t task_handle) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    cudaError_t err = cudaLaunchHostFunc(
        stream, engram_host_callback, reinterpret_cast<void*>(task_handle)
    );
    TORCH_CHECK(err == cudaSuccess, "cudaLaunchHostFunc failed: ", cudaGetErrorString(err));
}

void eager_lookup_unique(
    int w_fd, int s_fd,
    int64_t w_base, int64_t s_base,
    int64_t row_b, int64_t scale_b,
    torch::Tensor uniq_rows,
    torch::Tensor w_out,
    torch::Tensor s_out,
    int64_t cache_handle,
    int num_threads
) {
    const int64_t m = uniq_rows.size(0);
    if (m == 0) return;
    const int64_t* rows = uniq_rows.data_ptr<int64_t>();
    uint8_t* w_dst = w_out.data_ptr<uint8_t>();
    uint8_t* s_dst = s_out.data_ptr<uint8_t>();
    EngramHotCache* c = reinterpret_cast<EngramHotCache*>(cache_handle);

    std::vector<int64_t> miss_indices;
    if (c != nullptr) {
        std::lock_guard<std::mutex> lock(c->mu);
        miss_indices.reserve(static_cast<size_t>(m));
        for (int64_t i = 0; i < m; ++i) {
            int64_t r = rows[i];
            uint64_t idx = (static_cast<uint64_t>(r) * 11400714819323198485ULL) & c->mask;
            if (c->tags[idx] == r) {
                std::memcpy(w_dst + i * row_b, c->w_data.data() + idx * static_cast<size_t>(row_b), static_cast<size_t>(row_b));
                std::memcpy(s_dst + i * scale_b, c->s_data.data() + idx * static_cast<size_t>(scale_b), static_cast<size_t>(scale_b));
            } else {
                miss_indices.push_back(i);
            }
        }
    } else {
        miss_indices.resize(static_cast<size_t>(m));
        for (int64_t i = 0; i < m; ++i) miss_indices[static_cast<size_t>(i)] = i;
    }

    const int64_t n_miss = static_cast<int64_t>(miss_indices.size());
    if (n_miss > 0) {
        ::posix_fadvise(w_fd, 0, 0, POSIX_FADV_RANDOM);
        ::posix_fadvise(s_fd, 0, 0, POSIX_FADV_RANDOM);
        if (n_miss > 32) {
            std::sort(miss_indices.begin(), miss_indices.end(), [&](int64_t a, int64_t b) {
                return rows[a] < rows[b];
            });
        }
        int n_thr = std::min<int>(std::max(1, num_threads), static_cast<int>((n_miss + 7) / 8));
        if (n_thr <= 1 || n_miss <= 8) {
            for (int64_t k = 0; k < n_miss; ++k) {
                int64_t i = miss_indices[static_cast<size_t>(k)];
                int64_t r = rows[i];
                pread_full(w_fd, w_dst + i * row_b, static_cast<size_t>(row_b), static_cast<off_t>(w_base + r * row_b));
                pread_full(s_fd, s_dst + i * scale_b, static_cast<size_t>(scale_b), static_cast<off_t>(s_base + r * scale_b));
            }
        } else {
            std::vector<std::thread> pool;
            pool.reserve(static_cast<size_t>(n_thr));
            int64_t step = (n_miss + n_thr - 1) / n_thr;
            for (int t = 0; t < n_thr; ++t) {
                int64_t lo = t * step;
                int64_t hi = std::min(lo + step, n_miss);
                if (lo >= hi) break;
                pool.emplace_back([=]() {
                    for (int64_t k = lo; k < hi; ++k) {
                        int64_t i = miss_indices[static_cast<size_t>(k)];
                        int64_t r = rows[i];
                        pread_full(w_fd, w_dst + i * row_b, static_cast<size_t>(row_b), static_cast<off_t>(w_base + r * row_b));
                        pread_full(s_fd, s_dst + i * scale_b, static_cast<size_t>(scale_b), static_cast<off_t>(s_base + r * scale_b));
                    }
                });
            }
            for (auto& th : pool) th.join();
        }
        if (c != nullptr) {
            std::lock_guard<std::mutex> lock(c->mu);
            for (int64_t k = 0; k < n_miss; ++k) {
                int64_t i = miss_indices[static_cast<size_t>(k)];
                int64_t r = rows[i];
                uint64_t idx = (static_cast<uint64_t>(r) * 11400714819323198485ULL) & c->mask;
                std::memcpy(c->w_data.data() + idx * static_cast<size_t>(row_b), w_dst + i * row_b, static_cast<size_t>(row_b));
                std::memcpy(c->s_data.data() + idx * static_cast<size_t>(scale_b), s_dst + i * scale_b, static_cast<size_t>(scale_b));
                c->tags[idx] = r;
            }
        }
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("create_hotcache", &create_hotcache);
    m.def("destroy_hotcache", &destroy_hotcache);
    m.def("create_graph_task", &create_graph_task);
    m.def("launch_graph_task", &launch_graph_task);
    m.def("eager_lookup_unique", &eager_lookup_unique);
}
"""

@cache
def _load_ext():
    import importlib.util
    build_dir = Path(os.environ.get("VLLM_CACHE_ROOT", "/root/.cache/vllm")) / "sm80_engram_hostcb_v2"
    so = build_dir / "sm80_engram_hostcb_v2.so"
    if so.is_file():
        spec = importlib.util.spec_from_file_location("sm80_engram_hostcb_v2", str(so))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    from torch.utils.cpp_extension import load_inline
    build_dir.mkdir(parents=True, exist_ok=True)
    return load_inline(
        name="sm80_engram_hostcb_v2",
        cpp_sources=[_CPP_SRC],
        extra_cflags=["-O3", "-std=c++20", "-pthread"],
        extra_include_paths=["/usr/local/lib/python3.14/dist-packages/nvidia/cu13/include"],
        build_directory=str(build_dir),
        verbose=False,
    )
