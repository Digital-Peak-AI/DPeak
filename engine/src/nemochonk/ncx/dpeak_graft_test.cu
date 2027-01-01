// nvcc -std=c++17 -arch=sm_86 dpeak_graft_test.cu -lcublas -o graft_test
// graft_test <pinned Native V3 adapter>. No donor shard or base model needed.
#include "dpeak_graft.cuh"
#include <cmath>
#include <cstring>

int main(int argc, char** argv) {
    using namespace dpeak;
    if (argc != 2) return 2;
    Graft g;
    g.load(argv[1], 2);  // Exercise two full tiles and a one-token tail.
    cudaStream_t st;
    check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cublasHandle_t cb;
    if (cublasCreate(&cb) != CUBLAS_STATUS_SUCCESS) return 2;

    // Each one-hot input has a single subnormal E4M3 value scaled by 2^3.
    // With h = 1, the pinned columns give sigmoid scores 0.70406, 0.70598,
    // 0.80005 and 0.97713. The middle token has no donor match.
    constexpr int cols[] = {1797, 1131, -1, 5487, 4092}, T = 5;
    constexpr float l2[] = {0.f, .0049752f, 0.f, .2837143f, .8893501f};
    constexpr float first[] = {0.f, .00003337f, 0.f, .00299801f, .01890712f};
    std::vector<uint8_t> input(T * row_bytes);
    for (int t = 0; t < T; ++t) if (cols[t] >= 0) {
        auto head = input.data() + t * row_bytes + (cols[t] / 256) * 264;
        head[cols[t] % 256] = 1;
        head[256 + (cols[t] % 256) / 32] = 130;
    }
    std::vector<float> original(T * 3 * model, 1.f), out(original.size());
    auto bytes = original.size() * sizeof(float);
    float* d;
    check(cudaMalloc(&d, bytes));
    check(cudaMemcpyAsync(d, original.data(), bytes, cudaMemcpyHostToDevice, st));
    for (int enabled : {0, 1}) {
        g.apply(d, input.data(), T, st, cb, float(enabled));
        check(cudaMemcpyAsync(out.data(), d, bytes, cudaMemcpyDeviceToHost, st));
        check(cudaStreamSynchronize(st));
        if (g.active() != 3u * enabled) return 1;
        for (int t = 0; t < T; ++t) {
            int base = t * 3 * model;
            bool changed = enabled && l2[t] > 0;
            size_t same = (changed ? 2 : 3) * model * sizeof(float);
            if (std::memcmp(&original[base], &out[base], same)) return 1;
            if (!changed) continue;
            const float* h = &out[base + 2 * model];
            double sq = 0;
            for (int i = 0; i < model; ++i) sq += (h[i] - 1) * (h[i] - 1);
            if (!(std::abs(std::sqrt(sq) - l2[t]) < 1e-5 && std::abs(h[0] - 1 - first[t]) < 1e-6)) return 1;
        }
    }
    check(cudaFree(d));
    cublasDestroy(cb);
    check(cudaStreamDestroy(st));
    std::puts("Native V3 gate and stream checks passed");
}
