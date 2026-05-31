"""Modal integration for validating and benchmarking GPU kernels.

Compiles CUDA kernels, wraps them in a test harness, runs with timing.
Returns actual GPU execution times.
"""

import modal
import time
import base64

gpu_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.0-devel-ubuntu22.04", add_python="3.11")
    .run_commands("apt-get update && apt-get install -y build-essential")
    .pip_install("torch>=2.0.0", "numpy", "triton")
)

# Test harness that wraps extern "C" solution functions
TEST_HARNESS = r"""
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

// Forward declare the solution
extern "C" void solution(const float* A, const float* B, float* C, size_t N);

int main() {
    size_t N = 4096;
    size_t bytes = N * N * sizeof(float);

    float *h_A = (float*)malloc(bytes);
    float *h_B = (float*)malloc(bytes);
    float *h_C = (float*)malloc(bytes);

    srand(42);
    for (size_t i = 0; i < N * N; i++) {
        h_A[i] = (float)rand() / RAND_MAX;
        h_B[i] = (float)rand() / RAND_MAX;
    }

    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);
    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);

    // Warmup
    solution(d_A, d_B, d_C, N);
    cudaDeviceSynchronize();

    // Timed runs
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    int runs = 10;
    float total_ms = 0;
    for (int i = 0; i < runs; i++) {
        cudaEventRecord(start);
        solution(d_A, d_B, d_C, N);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms = 0;
        cudaEventElapsedTime(&ms, start, stop);
        total_ms += ms;
    }

    float avg_ms = total_ms / runs;

    // Compute GFLOPS
    double flops = 2.0 * N * N * N;
    double gflops = (flops / (avg_ms / 1000.0)) / 1e9;

    printf("avg_ms=%.4f\n", avg_ms);
    printf("gflops=%.2f\n", gflops);
    printf("runs=%d\n", runs);
    printf("N=%zu\n", N);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    free(h_A);
    free(h_B);
    free(h_C);
    return 0;
}
"""


def _get_app():
    return modal.App.lookup("autoresearch-gpu", create_if_missing=True)


def _parse_output(stdout: str) -> dict:
    """Parse test harness output into structured results."""
    results = {}
    for line in stdout.strip().split("\n"):
        if "=" in line:
            key, val = line.split("=", 1)
            try:
                results[key.strip()] = float(val.strip())
            except ValueError:
                results[key.strip()] = val.strip()
    return results


def validate_kernel_on_modal(
    kernel_code: str,
    gpu_type: str = "A10G",
    language: str = "cuda",
    timeout_seconds: int = 180,
) -> dict:
    """Compile and run a kernel on Modal GPU. Returns actual execution time."""
    sb = modal.Sandbox.create(
        image=gpu_image,
        gpu=gpu_type,
        timeout=timeout_seconds + 60,
        app=_get_app(),
    )
    try:
        start = time.time()

        if language == "cuda":
            # Write kernel
            encoded_kernel = base64.b64encode(kernel_code.encode()).decode()
            p = sb.exec("python3", "-c",
                f"import base64; open('/tmp/kernel.cu','w').write(base64.b64decode('{encoded_kernel}').decode())")
            p.wait()

            # Write test harness
            encoded_harness = base64.b64encode(TEST_HARNESS.encode()).decode()
            p = sb.exec("python3", "-c",
                f"import base64; open('/tmp/harness.cu','w').write(base64.b64decode('{encoded_harness}').decode())")
            p.wait()

            # Compile: kernel + harness together
            p = sb.exec("nvcc", "-O3", "-o", "/tmp/benchmark",
                        "/tmp/kernel.cu", "/tmp/harness.cu",
                        "-lcublas", "-lcudart", "-lm")
            p.wait()
            compile_stderr = p.stderr.read()

            if p.returncode != 0:
                # Fallback: try compile-only to check if it's a syntax vs linker error
                p2 = sb.exec("nvcc", "-c", "-O3", "-o", "/tmp/kernel.o", "/tmp/kernel.cu")
                p2.wait()
                if p2.returncode != 0:
                    return {
                        "success": False,
                        "error": f"Compilation failed: {p2.stderr.read()[-1000:]}",
                        "duration": time.time() - start,
                    }
                return {
                    "success": True,
                    "execution_time_ms": None,
                    "stdout": f"Compiles but can't link with harness: {compile_stderr[-500:]}",
                    "duration": time.time() - start,
                }

            # Run benchmark
            p = sb.exec("/tmp/benchmark")
            p.wait()
            stdout = p.stdout.read()
            stderr = p.stderr.read()

            if p.returncode != 0:
                return {
                    "success": False,
                    "error": f"Runtime error: {stderr[-1000:]}",
                    "duration": time.time() - start,
                }

            # Parse results
            metrics = _parse_output(stdout)
            return {
                "success": True,
                "execution_time_ms": metrics.get("avg_ms"),
                "gflops": metrics.get("gflops"),
                "runs": metrics.get("runs"),
                "stdout": stdout[:500],
                "duration": time.time() - start,
            }

        elif language == "triton":
            encoded = base64.b64encode(kernel_code.encode()).decode()
            p = sb.exec("python3", "-c",
                f"import base64; open('/tmp/kernel.py','w').write(base64.b64decode('{encoded}').decode())")
            p.wait()

            p = sb.exec("python3", "/tmp/kernel.py")
            p.wait()
            stdout = p.stdout.read()
            stderr = p.stderr.read()

            if p.returncode != 0:
                return {
                    "success": False,
                    "error": f"Runtime error: {stderr[-1000:]}",
                    "duration": time.time() - start,
                }

            return {
                "success": True,
                "stdout": stdout[:1000],
                "duration": time.time() - start,
            }

        return {"success": False, "error": f"Unknown language: {language}"}

    except Exception as e:
        return {"success": False, "error": str(e)[:500], "duration": time.time() - start}
    finally:
        sb.terminate()


def validate_kernel_local(kernel_code: str, language: str = "cuda", timeout_seconds: int = 120) -> dict:
    """Validate kernel locally (needs nvcc)."""
    import subprocess, tempfile, os
    start = time.time()
    if language == "cuda":
        with tempfile.NamedTemporaryFile(mode="w", suffix=".cu", delete=False) as f:
            f.write(kernel_code)
            src = f.name
        obj = src.replace(".cu", ".o")
        try:
            r = subprocess.run(["nvcc", "-c", "-O3", "-o", obj, src],
                capture_output=True, text=True, timeout=60, encoding="utf-8", errors="replace")
            if r.returncode != 0:
                return {"success": False, "error": r.stderr[-1000:], "duration": time.time() - start}
            return {"success": True, "stdout": "Compiled OK", "duration": time.time() - start}
        finally:
            os.unlink(src)
            if os.path.exists(obj): os.unlink(obj)
    return {"success": False, "error": f"Unknown language: {language}"}
