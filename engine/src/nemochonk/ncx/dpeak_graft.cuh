// Native V3, DeepSeek Layer 1. CUDA implementation of the B-Line v1.5.0-rc1
// dense projection and sparse gate (src/engram_graft/graft_layer.cpp).
#pragma once
#include "../../image/vae/safetensors_lite.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <stdexcept>

namespace dpeak {
constexpr int model = 3072, embed = 6144, row_bytes = 24 * 264, threads = 256;
constexpr float eps = 1e-5f, tau = 0.705f;

struct Norms {
    float gamma, bias, e[embed], h[model], k[model];
};

__device__ inline float sum(float x, float* tmp) {
    int i = threadIdx.x;
    tmp[i] = x;
    __syncthreads();
    for (int step = threads / 2; step; step >>= 1) {
        if (i < step) tmp[i] += tmp[i + step];
        __syncthreads();
    }
    return tmp[0];
}

// A head contains 256 E4M3FN bytes followed by eight UE8M0 scales.
static __global__ void normalize(const uint8_t* rows, const Norms* p, __nv_bfloat16* out) {
    __shared__ float tmp[threads];
    float sq = 0, x[24];
    int i = threadIdx.x;
    #pragma unroll
    for (int j = 0; j < 24; ++j) {
        const uint8_t* head = rows + blockIdx.x * row_bytes + j * 264;
        __nv_fp8_e4m3 v;
        v.__x = head[i];
        int s = head[256 + (i >> 5)];
        float scale = __uint_as_float(s ? s << 23 : 0x00400000u);
        x[j] = s == 255 || (v.__x & 127) == 127 ? 0.f : float(v) * scale;
        sq += x[j] * x[j];
    }
    float r = rsqrtf(sum(sq, tmp) / embed + eps);
    #pragma unroll
    for (int j = 0; j < 24; ++j) {
        int col = j * threads + i;
        out[blockIdx.x * embed + col] = __float2bfloat16(x[j] * r * p->e[col]);
    }
}

static __global__ void residual(float* streams, const float* kv, const Norms* p, float alpha, unsigned* active) {
    __shared__ float a[threads], b[threads], c[threads];
    float* h = streams + (blockIdx.x * 3 + 2) * model;
    const float* k = kv + blockIdx.x * 2 * model;
    float hh = 0, kk = 0, dot = 0;
    for (int i = threadIdx.x; i < model; i += threads) {
        hh += h[i] * h[i];
        kk += k[i] * k[i];
    }
    float rh = rsqrtf(sum(hh, a) / model + eps);
    float rk = rsqrtf(sum(kk, b) / model + eps);
    for (int i = threadIdx.x; i < model; i += threads)
        dot += (h[i] * rh * p->h[i]) * (k[i] * rk * p->k[i]);
    float z = sum(dot, c) * rsqrtf(float(model)) + p->bias;
    float gate = fmaxf(0.f, 1.f / (1.f + expf(-z)) - tau);
    if (gate == 0) return;
    if (threadIdx.x == 0) atomicAdd(active, 1u);
    for (int i = threadIdx.x; i < model; i += threads)
        h[i] += (alpha * p->gamma * gate) * k[model + i];
}

inline void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

class Graft {
    __nv_bfloat16 *w = nullptr, *x = nullptr;
    float* kv = nullptr;
    Norms* p = nullptr;
    unsigned* count = nullptr;
    uint8_t* rows = nullptr;
    int tile = 0;
public:
    Graft() = default;
    Graft(const Graft&) = delete;
    Graft& operator=(const Graft&) = delete;
    ~Graft() { if (w) cudaFree(w); }

    // The host pins the exact adapter by SHA-256. Check its packed tensor layout
    // before uploading W_key and W_val as a single row-major matrix.
    void load(const std::string& path, int max_tokens) {
        strata::image::StFile file;
        auto err = strata::image::st_read_header(path, file);
        if (!err.empty()) throw std::runtime_error(err);
        size_t offset = 0;
        auto tensor = [&](const char* name, int n, int m = 0) {
            const auto& t = file.tensors.at(std::string("layer1.engram_graft.") + name);
            auto shape = std::vector<int64_t>{n};
            if (m) shape.push_back(m);
            size_t end = offset + (m ? n * m * 2 : n * 4);
            if (t.shape != shape || t.dtype != (m ? "BF16" : "F32") || t.begin != offset || t.end != end)
                throw std::runtime_error(std::string("Invalid DPeak tensor: ") + name);
            offset = end;
        };
        tensor("gamma", 1);
        tensor("gate_bias", 1);
        tensor("norm_e.weight", embed);
        tensor("norm_h.weight", model);
        tensor("norm_k.weight", model);
        tensor("w_key.weight", model, embed);
        tensor("w_val.weight", model, embed);
        if (w || file.tensors.size() != 7 || max_tokens < 1) throw std::runtime_error("Invalid DPeak adapter setup");
        std::vector<uint8_t> data;
        err = strata::image::st_read_all(path, file, data);
        if (!err.empty()) throw std::runtime_error(err);
        tile = std::min(max_tokens, 256);
        check(cudaMalloc(&w, offset + sizeof(unsigned) + tile * (embed * 6 + row_bytes)));
        x = w + 2 * model * embed;
        kv = reinterpret_cast<float*>(x + tile * embed);
        p = reinterpret_cast<Norms*>(kv + tile * 2 * model);
        count = reinterpret_cast<unsigned*>(p + 1);
        rows = reinterpret_cast<uint8_t*>(count + 1);
        check(cudaMemcpy(w, data.data() + sizeof(Norms), offset - sizeof(Norms), cudaMemcpyHostToDevice));
        check(cudaMemcpy(p, data.data(), sizeof(Norms), cudaMemcpyHostToDevice));
        check(cudaMemset(count, 0, sizeof(unsigned)));
        check(cudaStreamSynchronize(nullptr));
    }

    // Input [T,24,264], all zero for invalid tokens. One stream per instance.
    void apply(float* streams, const uint8_t* host_rows, int T, cudaStream_t st, cublasHandle_t cb, float alpha = 1.f) {
        if (!alpha || !T) return;
        if (!w || !streams || !host_rows || T < 0) throw std::runtime_error("Invalid DPeak inputs");
        const float one = 1.f, zero = 0.f;
        for (int t = 0; t < T; t += tile) {
            int n = std::min(tile, T - t);
            check(cudaMemcpyAsync(rows, host_rows + size_t(t) * row_bytes, n * row_bytes, cudaMemcpyHostToDevice, st));
            normalize<<<n, threads, 0, st>>>(rows, p, x);
            check(cudaPeekAtLastError());
            if (cublasSetStream(cb, st) != CUBLAS_STATUS_SUCCESS ||
                cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, 2 * model, n, embed,
                             &one, w, CUDA_R_16BF, embed, x, CUDA_R_16BF, embed,
                             &zero, kv, CUDA_R_32F, 2 * model, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)
                    != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("DPeak projection failed");
            residual<<<n, threads, 0, st>>>(streams + size_t(t) * 3 * model, kv, p, alpha, count);
            check(cudaPeekAtLastError());
        }
    }

    // Call only after synchronizing the inference stream.
    unsigned active() const {
        unsigned n = 0;
        if (count) check(cudaMemcpy(&n, count, sizeof(n), cudaMemcpyDeviceToHost));
        return n;
    }
};
} // namespace dpeak
