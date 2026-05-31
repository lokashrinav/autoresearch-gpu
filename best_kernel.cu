#include <cuda_runtime.h>

__constant__ float c_kernel[225];

// Fused activation: ReLU then HardSwish
__device__ __forceinline__ float fused_activation(float val) {
    val = fmaxf(0.0f, val);
    float hs = val * fminf(6.0f, val + 3.0f) * 0.16666667f;
    return hs;
}

template<int KH, int KW>
__global__ __launch_bounds__(128)
void conv2d_shuffle_4x2(
    const float* __restrict__ image,
    float* __restrict__ output,
    int H, int W)
{
    const int BLOCK_X = 32;
    const int BLOCK_Y = 4;
    const int PX = 4;  // pixels per thread along x
    const int PY = 2;  // pixels per thread along y
    const int TILE_X = BLOCK_X * PX;  // 128
    const int TILE_Y = BLOCK_Y * PY;  // 8
    
    const int half_kh = KH / 2;
    const int half_kw = KW / 2;
    
    const int out_x_base = blockIdx.x * TILE_X + threadIdx.x * PX;
    const int out_y_base = blockIdx.y * TILE_Y + threadIdx.y * PY;
    
    // Shared memory dimensions
    const int smem_w = TILE_X + KW - 1;
    const int smem_w_padded = smem_w + 1;
    const int smem_h = TILE_Y + KH - 1;
    
    extern __shared__ float smem[];
    
    const int img_start_x = blockIdx.x * TILE_X - half_kw;
    const int img_start_y = blockIdx.y * TILE_Y - half_kh;
    
    // Cooperative shared memory loading
    const int tid = threadIdx.y * BLOCK_X + threadIdx.x;
    const int num_threads = BLOCK_X * BLOCK_Y;
    const int smem_total = smem_w * smem_h;
    
    for (int idx = tid; idx < smem_total; idx += num_threads) {
        int sy = idx / smem_w;
        int sx = idx - sy * smem_w;
        int iy = img_start_y + sy;
        int ix = img_start_x + sx;
        
        float val = 0.0f;
        if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
            val = __ldg(&image[iy * W + ix]);
        }
        smem[sy * smem_w_padded + sx] = val;
    }
    
    __syncthreads();
    
    // Each thread computes 4x2 output pixels
    float sum00 = 0.0f, sum10 = 0.0f, sum20 = 0.0f, sum30 = 0.0f;
    float sum01 = 0.0f, sum11 = 0.0f, sum21 = 0.0f, sum31 = 0.0f;
    
    const int smem_col_base = threadIdx.x * PX;
    const int smem_row_base = threadIdx.y * PY;
    const unsigned int FULL_MASK = 0xFFFFFFFF;
    const int lane = threadIdx.x; // lane within warp (0-31)
    
    #pragma unroll
    for (int ky = 0; ky < KH; ky++) {
        const int row0_base = (smem_row_base + ky) * smem_w_padded;
        const int row1_base = (smem_row_base + 1 + ky) * smem_w_padded;
        
        #pragma unroll
        for (int kx = 0; kx < KW; kx++) {
            float kval = c_kernel[ky * KW + kx];
            
            // For row 0: each thread needs smem values at positions
            // smem_col_base + kx + 0, +1, +2, +3
            // smem_col_base = threadIdx.x * 4
            // So positions are: threadIdx.x*4 + kx + {0,1,2,3}
            
            // Use direct shared memory reads - the compiler should handle this well
            // with the shuffle approach for within-warp reuse
            
            // Load 4 values for row 0
            float s0 = smem[row0_base + smem_col_base + kx];
            float s1 = smem[row0_base + smem_col_base + kx + 1];
            float s2 = smem[row0_base + smem_col_base + kx + 2];
            float s3 = smem[row0_base + smem_col_base + kx + 3];
            sum00 = __fmaf_rn(s0, kval, sum00);
            sum10 = __fmaf_rn(s1, kval, sum10);
            sum20 = __fmaf_rn(s2, kval, sum20);
            sum30 = __fmaf_rn(s3, kval, sum30);
            
            // Load 4 values for row 1
            float r0 = smem[row1_base + smem_col_base + kx];
            float r1 = smem[row1_base + smem_col_base + kx + 1];
            float r2 = smem[row1_base + smem_col_base + kx + 2];
            float r3 = smem[row1_base + smem_col_base + kx + 3];
            sum01 = __fmaf_rn(r0, kval, sum01);
            sum11 = __fmaf_rn(r1, kval, sum11);
            sum21 = __fmaf_rn(r2, kval, sum21);
            sum31 = __fmaf_rn(r3, kval, sum31);
        }
    }
    
    // Store with fused activation
    if (out_y_base < H) {
        const int row_off = out_y_base * W;
        if (out_x_base < W)
            output[row_off + out_x_base] = fused_activation(sum00);
        if (out_x_base + 1 < W)
            output[row_off + out_x_base + 1] = fused_activation(sum10);
        if (out_x_base + 2 < W)
            output[row_off + out_x_base + 2] = fused_activation(sum20);
        if (out_x_base + 3 < W)
            output[row_off + out_x_base + 3] = fused_activation(sum30);
    }
    
    if (out_y_base + 1 < H) {
        const int row_off = (out_y_base + 1) * W;
        if (out_x_base < W)
            output[row_off + out_x_base] = fused_activation(sum01);
        if (out_x_base + 1 < W)
            output[row_off + out_x_base + 1] = fused_activation(sum11);
        if (out_x_base + 2 < W)
            output[row_off + out_x_base + 2] = fused_activation(sum21);
        if (out_x_base + 3 < W)
            output[row_off + out_x_base + 3] = fused_activation(sum31);
    }
}

// Warp-shuffle optimized kernel for 3x3 convolution
// Each warp handles a row segment. Threads load contiguous pixels, share via shuffle.
__global__ __launch_bounds__(128)
void conv2d_3x3_shuffle(
    const float* __restrict__ image,
    float* __restrict__ output,
    int H, int W)
{
    // Block: 32x4 threads. Each thread computes 4x2 output pixels.
    // For 3x3 kernel, use shuffle within the warp for horizontal neighbor sharing.
    const int BLOCK_X = 32;
    const int BLOCK_Y = 4;
    const int PX = 4;
    const int PY = 2;
    const int TILE_X = BLOCK_X * PX; // 128
    const int TILE_Y = BLOCK_Y * PY; // 8
    
    const int out_x_base = blockIdx.x * TILE_X + threadIdx.x * PX;
    const int out_y_base = blockIdx.y * TILE_Y + threadIdx.y * PY;
    
    // For 3x3 kernel, need rows: out_y-1 to out_y+1
    // Need columns: out_x-1 to out_x+PX (i.e., threadIdx.x*4-1 to threadIdx.x*4+4)
    // Each thread in a warp of 32 handles 4 columns. Warp covers cols 0..127.
    // We need cols -1..128 (130 cols per row).
    
    // Strategy: Use shared memory just to load image rows (needed for cross-warp-row sharing)
    // Each warp (32 threads, same threadIdx.y) loads one row segment into registers
    // and uses shuffle for horizontal shifting.
    
    // We need TILE_Y + 2 = 10 rows, each of width TILE_X + 2 = 130
    // Shared memory for row data
    const int smem_w = TILE_X + 2; // 130
    const int smem_w_padded = 132; // pad to avoid bank conflicts
    const int smem_h = TILE_Y + 2; // 10
    
    extern __shared__ float smem[];
    
    const int img_start_x = blockIdx.x * TILE_X - 1;
    const int img_start_y = blockIdx.y * TILE_Y - 1;
    
    const int tid = threadIdx.y * BLOCK_X + threadIdx.x;
    const int num_threads = BLOCK_X * BLOCK_Y; // 128
    const int smem_total = smem_w * smem_h;
    
    for (int idx = tid; idx < smem_total; idx += num_threads) {
        int sy = idx / smem_w;
        int sx = idx - sy * smem_w;
        int iy = img_start_y + sy;
        int ix = img_start_x + sx;
        
        float val = 0.0f;
        if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
            val = __ldg(&image[iy * W + ix]);
        }
        smem[sy * smem_w_padded + sx] = val;
    }
    
    __syncthreads();
    
    // Now use shuffle-based convolution
    // Each thread loads values from shared memory and uses shuffle for neighbors
    float sum00 = 0.0f, sum10 = 0.0f, sum20 = 0.0f, sum30 = 0.0f;
    float sum01 = 0.0f, sum11 = 0.0f, sum21 = 0.0f, sum31 = 0.0f;
    
    const int smem_col = threadIdx.x * PX; // 0, 4, 8, ..., 124
    const int smem_row = threadIdx.y * PY;
    
    // 3x3 kernel weights
    float k00 = c_kernel[0], k01 = c_kernel[1], k02 = c_kernel[2];
    float k10 = c_kernel[3], k11 = c_kernel[4], k12 = c_kernel[5];
    float k20 = c_kernel[6], k21 = c_kernel[7], k22 = c_kernel[8];
    
    // For each of the 3 kernel rows and 2 output rows:
    #pragma unroll
    for (int py = 0; py < 2; py++) {
        float* sums = (py == 0) ? &sum00 : &sum01;
        // We can't use pointer to separate variables easily, use if
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        
        #pragma unroll
        for (int ky = 0; ky < 3; ky++) {
            int row_off = (smem_row + py + ky) * smem_w_padded + smem_col;
            
            // Load 6 values: positions smem_col+0 to smem_col+5
            // (need smem_col+kx+{0,1,2,3} for kx=0,1,2 -> need smem_col+0..5)
            float v0 = smem[row_off];
            float v1 = smem[row_off + 1];
            float v2 = smem[row_off + 2];
            float v3 = smem[row_off + 3];
            float v4 = smem[row_off + 4];
            float v5 = smem[row_off + 5];
            
            float kk0 = c_kernel[ky * 3 + 0];
            float kk1 = c_kernel[ky * 3 + 1];
            float kk2 = c_kernel[ky * 3 + 2];
            
            // kx=0: outputs use v0,v1,v2,v3
            s0 = __fmaf_rn(v0, kk0, s0);
            s1 = __fmaf_rn(v1, kk0, s1);
            s2 = __fmaf_rn(v2, kk0, s2);
            s3 = __fmaf_rn(v3, kk0, s3);
            
            // kx=1: outputs use v1,v2,v3,v4
            s0 = __fmaf_rn(v1, kk1, s0);
            s1 = __fmaf_rn(v2, kk1, s1);
            s2 = __fmaf_rn(v3, kk1, s2);
            s3 = __fmaf_rn(v4, kk1, s3);
            
            // kx=2: outputs use v2,v3,v4,v5
            s0 = __fmaf_rn(v2, kk2, s0);
            s1 = __fmaf_rn(v3, kk2, s1);
            s2 = __fmaf_rn(v4, kk2, s2);
            s3 = __fmaf_rn(v5, kk2, s3);
        }
        
        if (py == 0) {
            sum00 = s0; sum10 = s1; sum20 = s2; sum30 = s3;
        } else {
            sum01 = s0; sum11 = s1; sum21 = s2; sum31 = s3;
        }
    }
    
    // Store with fused activation
    if (out_y_base < H) {
        const int row_off = out_y_base * W;
        if (out_x_base < W)
            output[row_off + out_x_base] = fused_activation(sum00);
        if (out_x_base + 1 < W)
            output[row_off + out_x_base + 1] = fused_activation(sum10);
        if (out_x_base + 2 < W)
            output[row_off + out_x_base + 2] = fused_activation(sum20);
        if (out_x_base + 3 < W)
            output[row_off + out_x_base + 3] = fused_activation(sum30);
    }
    
    if (out_y_base + 1 < H) {
        const int row_off = (out_y_base + 1) * W;
        if (out_x_base < W)
            output[row_off + out_x_base] = fused_activation(sum01);
        if (out_x_base + 1 < W)
            output[row_off + out_x_base + 1] = fused_activation(sum11);
        if (out_x_base + 2 < W)
            output[row_off + out_x_base + 2] = fused_activation(sum21);
        if (out_x_base + 3 < W)
            output[row_off + out_x_base + 3] = fused_activation(sum31);
    }
}

__global__ __launch_bounds__(128)
void conv2d_generic_4x2(
    const float* __restrict__ image,
    float* __restrict__ output,
    int H, int W, int Kh, int Kw)
{
    const int BLOCK_X = 32;
    const int BLOCK_Y = 4;
    const int PX = 4;
    const int PY = 2;
    const int TILE_X = BLOCK_X * PX;
    const int TILE_Y = BLOCK_Y * PY;
    
    const int half_kh = Kh / 2;
    const int half_kw = Kw / 2;
    
    const int out_x_base = blockIdx.x * TILE_X + threadIdx.x * PX;
    const int out_y_base = blockIdx.y * TILE_Y + threadIdx.y * PY;
    
    const int smem_w = TILE_X + Kw - 1;
    const int smem_w_padded = smem_w + 1;
    const int smem_h = TILE_Y + Kh - 1;
    
    extern __shared__ float smem[];
    
    const int img_start_x = blockIdx.x * TILE_X - half_kw;
    const int img_start_y = blockIdx.y * TILE_Y - half_kh;
    
    const int tid = threadIdx.y * BLOCK_X + threadIdx.x;
    const int num_threads = BLOCK_X * BLOCK_Y;
    const int smem_total = smem_w * smem_h;
    
    for (int idx = tid; idx < smem_total; idx += num_threads) {
        int sy = idx / smem_w;
        int sx = idx - sy * smem_w;
        int iy = img_start_y + sy;
        int ix = img_start_x + sx;
        
        float val = 0.0f;
        if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
            val = __ldg(&image[iy * W + ix]);
        }
        smem[sy * smem_w_padded + sx] = val;
    }
    
    __syncthreads();
    
    float sum00 = 0.0f, sum10 = 0.0f, sum20 = 0.0f, sum30 = 0.0f;
    float sum01 = 0.0f, sum11 = 0.0f, sum21 = 0.0f, sum31 = 0.0f;
    
    const int smem_col_base = threadIdx.x * PX;
    const int smem_row_base = threadIdx.y * PY;
    
    for (int ky = 0; ky < Kh; ky++) {
        const int row0_offset = (smem_row_base + ky) * smem_w_padded + smem_col_base;
        const int row1_offset = (smem_row_base + 1 + ky) * smem_w_padded + smem_col_base;
        
        for (int kx = 0; kx < Kw; kx++) {
            float kval = c_kernel[ky * Kw + kx];
            
            sum00 = __fmaf_rn(smem[row0_offset + kx], kval, sum00);
            sum10 = __fmaf_rn(smem[row0_offset + kx + 1], kval, sum10);
            sum20 = __fmaf_rn(smem[row0_offset + kx + 2], kval, sum20);
            sum30 = __fmaf_rn(smem[row0_offset + kx + 3], kval, sum30);
            
            sum01 = __fmaf_rn(smem[row1_offset + kx], kval, sum01);
            sum11 = __fmaf_rn(smem[row1_offset + kx + 1], kval, sum11);
            sum21 = __fmaf_rn(smem[row1_offset + kx + 2], kval, sum21);
            sum31 = __fmaf_rn(smem[row1_offset + kx + 3], kval, sum31);
        }
    }
    
    if (out_y_base < H) {
        const int row_off = out_y_base * W;
        if (out_x_base < W) output[row_off + out_x_base] = fused_activation(sum00);
        if (out_x_base + 1 < W) output[row_off + out_x_base + 1] = fused_activation(sum10);
        if (out_x_base + 2 < W) output[row_off + out_x_base + 2] = fused_activation(sum20);
        if (out_x_base + 3 < W) output[row_off + out_x_base + 3] = fused_activation(sum30);
    }
    if (out_y_base + 1 < H) {
        const int row_off = (out_y_base + 1) * W;
        if (out_x_base < W) output[row_off + out_x_base] = fused_activation(sum01);
        if (out_x_base + 1 < W) output[row_off + out_x_base + 1] = fused_activation(sum11);
        if (out_x_base + 2 < W) output[row_off + out_x_base + 2] = fused_activation(sum21);
        if (out_x_base + 3 < W) output[row_off + out_x_base + 3] = fused_activation(sum31);
    }
}

extern "C" void solution(const float* image, const float* kernel, float* output, size_t H, size_t W, size_t Kh, size_t Kw) {
    cudaMemcpyToSymbol(c_kernel, kernel, Kh * Kw * sizeof(float));
    
    const int TILE_X = 128;
    const int TILE_Y = 8;
    
    dim3 block(32, 4);
    dim3 grid((W + TILE_X - 1) / TILE_X, (H + TILE_Y - 1) / TILE_Y);
    
    int smem_w = TILE_X + Kw - 1;
    int smem_w_padded = smem_w + 1;
    int smem_h = TILE_Y + Kh - 1;
    size_t smem_size = smem_w_padded * smem_h * sizeof(float);
    
    if (Kh == 3 && Kw == 3) {
        // Use specialized 3x3 kernel with optimized shared memory reads
        int sw = TILE_X + 2;
        int sw_padded = 132;
        int sh = TILE_Y + 2;
        size_t ss = sw_padded * sh * sizeof(float);
        conv2d_3x3_shuffle<<<grid, block, ss>>>(image, output, H, W);
    } else if (Kh == 5 && Kw == 5) {
        conv2d_shuffle_4x2<5, 5><<<grid, block, smem_size>>>(image, output, H, W);
    } else if (Kh == 7 && Kw == 7) {
        conv2d_shuffle_4x2<7, 7><<<grid, block, smem_size>>>(image, output, H, W);
    } else if (Kh == 9 && Kw == 9) {
        conv2d_shuffle_4x2<9, 9><<<grid, block, smem_size>>>(image, output, H, W);
    } else if (Kh == 11 && Kw == 11) {
        conv2d_shuffle_4x2<11, 11><<<grid, block, smem_size>>>(image, output, H, W);
    } else if (Kh == 13 && Kw == 13) {
        conv2d_shuffle_4x2<13, 13><<<grid, block, smem_size>>>(image, output, H, W);
    } else if (Kh == 15 && Kw == 15) {
        conv2d_shuffle_4x2<15, 15><<<grid, block, smem_size>>>(image, output, H, W);
    } else if (Kh == 3 && Kw == 5) {
        conv2d_shuffle_4x2<3, 5><<<grid, block, smem_size>>>(image, output, H, W);
    } else if (Kh == 5 && Kw == 3) {
        conv2d_shuffle_4x2<5, 3><<<grid, block, smem_size>>>(image, output, H, W);
    } else {
        conv2d_generic_4x2<<<grid, block, smem_size>>>(image, output, H, W, Kh, Kw);
    }
}
