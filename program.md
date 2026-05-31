# GPU Kernel Autoresearch Program

## Objective
Optimize GPU kernels to minimize execution time on target hardware.
Submit solutions to Tensara for official benchmarking.

## Target
Tensara GPU kernel optimization problems. CUDA or Triton.

## Rules
- Each agent proposes a complete kernel solution
- Solutions are validated on Modal first (correctness + rough perf)
- Only validated improvements get submitted to Tensara
- Do NOT modify the problem interface (input/output signatures must match)
- Numerical correctness is required. Fast but wrong is useless.

## GPU Optimization Strategies (ordered by typical impact)

### Memory optimization
- Coalesced global memory access patterns
- Shared memory tiling to reduce global memory traffic
- Vectorized loads (float4, int4) for bandwidth
- Minimize bank conflicts in shared memory
- Register blocking to keep data close

### Compute optimization
- Warp-level primitives (shuffle, vote, reduce)
- Tensor cores (wmma) for matrix operations when applicable
- Loop unrolling for instruction-level parallelism
- Fused operations to reduce kernel launch overhead
- Minimize thread divergence within warps

### Occupancy optimization
- Tune block size (threads per block) for hardware
- Balance register usage vs occupancy
- Use launch bounds to control register allocation
- Shared memory size vs number of concurrent blocks

### Triton-specific
- Block size tuning (BLOCK_M, BLOCK_N, BLOCK_K)
- Number of stages for software pipelining
- Number of warps per block
- Autotune configurations
- tl.load/tl.store with masking for edge cases

## Strategy
- Start broad: try fundamentally different algorithms/approaches
- Then optimize the best approach: memory access, compute, occupancy
- Combine winning techniques from different agents
- When stuck, try a completely different algorithmic approach
- Always verify correctness before optimizing further
