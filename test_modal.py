"""Quick test: validate a CUDA kernel on Modal."""
from modal_runner import validate_kernel_on_modal

code = r"""
#include <cuda_runtime.h>

extern "C" void solution(const float* A, const float* B, float* C, int N) {
    // Simple tiled matmul - no main() needed
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (N + 15) / 16);

    // Would call kernel here
}

__global__ void matmul_kernel(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; k++)
            sum += A[row * N + k] * B[k * N + col];
        C[row * N + col] = sum;
    }
}
"""

print("Validating kernel on Modal T4...")
result = validate_kernel_on_modal(code, gpu_type="T4")
print(f"Result: {result}")
