#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <dlfcn.h>
#include <cstdio>

// cuBLAS types and enums (avoid linking cublas_v2.h which requires the library)
typedef struct cublasContext* cublasHandle_t;
typedef enum { CUBLAS_STATUS_SUCCESS = 0 } cublasStatus_t;
typedef enum { CUBLAS_OP_N = 0 } cublasOperation_t;
typedef enum { CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99 } cublasGemmAlgo_t;

// cuBLAS function pointers
typedef cublasStatus_t (*cublasCreate_t)(cublasHandle_t*);
typedef cublasStatus_t (*cublasSetStream_t)(cublasHandle_t, cudaStream_t);
typedef cublasStatus_t (*cublasGemmEx_t)(
    cublasHandle_t, cublasOperation_t, cublasOperation_t,
    int, int, int, const void*,
    const void*, int, int,  // cudaDataType
    const void*, int, int,
    const void*,
    void*, int, int,
    int,  // computeType
    int   // algo
);

static cublasHandle_t g_handle = nullptr;
static cudaStream_t g_stream = nullptr;
static cublasCreate_t p_cublasCreate = nullptr;
static cublasSetStream_t p_cublasSetStream = nullptr;
static cublasGemmEx_t p_cublasGemmEx = nullptr;

static __half* g_half_A = nullptr;
static __half* g_half_B = nullptr;
static size_t g_half_buf_size = 0;

static cudaGraph_t g_graph = nullptr;
static cudaGraphExec_t g_graphExec = nullptr;
static size_t g_cached_N = 0;
static const float* g_cached_A = nullptr;
static const float* g_cached_B = nullptr;
static float* g_cached_C = nullptr;

__global__ void convert_f32_to_f16(const float* __restrict__ input, __half* __restrict__ output, size_t count) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t count4 = count / 4;
    for (size_t i = idx; i < count4; i += stride) {
        float4 val = reinterpret_cast<const float4*>(input)[i];
        __half2 h01 = __floats2half2_rn(val.x, val.y);
        __half2 h23 = __floats2half2_rn(val.z, val.w);
        reinterpret_cast<__half2*>(output)[i * 2] = h01;
        reinterpret_cast<__half2*>(output)[i * 2 + 1] = h23;
    }
    size_t rem_start = count4 * 4;
    for (size_t i = rem_start + idx; i < count; i += stride) {
        output[i] = __float2half(input[i]);
    }
}

static void ensure_init() {
    if (g_handle != nullptr) return;

    void* lib = dlopen("libcublas.so", RTLD_NOW);
    if (!lib) lib = dlopen("libcublas.so.12", RTLD_NOW);
    if (!lib) lib = dlopen("libcublas.so.11", RTLD_NOW);

    p_cublasCreate = (cublasCreate_t)dlsym(lib, "cublasCreate_v2");
    p_cublasSetStream = (cublasSetStream_t)dlsym(lib, "cublasSetStream_v2");
    p_cublasGemmEx = (cublasGemmEx_t)dlsym(lib, "cublasGemmEx");

    p_cublasCreate(&g_handle);
    cudaStreamCreate(&g_stream);
    p_cublasSetStream(g_handle, g_stream);
}

static void ensure_half_buffers(size_t n) {
    size_t needed = n * n * sizeof(__half);
    if (needed > g_half_buf_size) {
        if (g_half_A) cudaFree(g_half_A);
        if (g_half_B) cudaFree(g_half_B);
        cudaMalloc(&g_half_A, needed);
        cudaMalloc(&g_half_B, needed);
        g_half_buf_size = needed;
        if (g_graphExec) { cudaGraphExecDestroy(g_graphExec); g_graphExec = nullptr; }
        if (g_graph) { cudaGraphDestroy(g_graph); g_graph = nullptr; }
        g_cached_N = 0;
    }
}

extern "C" void solution(const float* input_a, const float* input_b, float* output_c, size_t n) {
    ensure_init();
    ensure_half_buffers(n);

    bool need_recapture = (g_graphExec == nullptr ||
                           g_cached_N != n ||
                           g_cached_A != input_a ||
                           g_cached_B != input_b ||
                           g_cached_C != output_c);

    if (need_recapture) {
        if (g_graphExec) { cudaGraphExecDestroy(g_graphExec); g_graphExec = nullptr; }
        if (g_graph) { cudaGraphDestroy(g_graph); g_graph = nullptr; }

        size_t total = n * n;
        int threads = 256;
        int blocks = (int)((total / 4 + threads - 1) / threads);
        if (blocks > 65535) blocks = 65535;

        float alpha = 1.0f;
        float beta = 0.0f;
        int N = (int)n;

        cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeRelaxed);

        convert_f32_to_f16<<<blocks, threads, 0, g_stream>>>(input_a, g_half_A, total);
        convert_f32_to_f16<<<blocks, threads, 0, g_stream>>>(input_b, g_half_B, total);

        // CUDA_R_16F = 2, CUDA_R_32F = 0, CUBLAS_COMPUTE_32F = 68
        p_cublasGemmEx(g_handle,
                       (cublasOperation_t)0, (cublasOperation_t)0,
                       N, N, N,
                       &alpha,
                       g_half_B, 2, N,   // CUDA_R_16F
                       g_half_A, 2, N,   // CUDA_R_16F
                       &beta,
                       output_c, 0, N,   // CUDA_R_32F
                       68,               // CUBLAS_COMPUTE_32F
                       99);              // CUBLAS_GEMM_DEFAULT_TENSOR_OP

        cudaStreamEndCapture(g_stream, &g_graph);
        cudaGraphInstantiate(&g_graphExec, g_graph, NULL, NULL, 0);

        g_cached_N = n;
        g_cached_A = input_a;
        g_cached_B = input_b;
        g_cached_C = output_c;
    }

    cudaGraphLaunch(g_graphExec, g_stream);
    cudaStreamSynchronize(g_stream);
}
