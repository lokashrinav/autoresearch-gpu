"""GPU kernel profiling via Lambda Labs.

Spins up a Lambda GPU instance, runs ncu on the kernel,
parses output into structured agent-ready JSON, shuts down.
"""

import subprocess
import json
import time
import os
import re
import tempfile
from dataclasses import dataclass, asdict
from typing import Optional
from pathlib import Path

import requests


LAMBDA_API_URL = "https://cloud.lambdalabs.com/api/v1"


@dataclass
class KernelProfile:
    kernel_name: str
    bottleneck: str  # "memory_bound", "compute_bound", "balanced", "latency_bound"
    headroom: str  # "high", "medium", "low"
    occupancy_pct: float
    compute_throughput_pct: float
    memory_throughput_pct: float
    execution_time_us: float
    registers_per_thread: int
    shared_memory_bytes: int
    block_size: list[int]
    grid_size: list[int]
    suggested_methods: list[str]
    raw_metrics: dict


def classify_bottleneck(compute_pct: float, memory_pct: float) -> tuple[str, list[str]]:
    """Classify kernel bottleneck and suggest optimization methods.

    Uses the ncu-cli approach: 20% threshold for classification.
    """
    if compute_pct > memory_pct + 20:
        bottleneck = "compute_bound"
        methods = [
            "warp_level_primitives",
            "tensor_cores",
            "reduce_thread_divergence",
            "loop_unrolling",
            "instruction_level_parallelism",
        ]
    elif memory_pct > compute_pct + 20:
        bottleneck = "memory_bound"
        methods = [
            "shared_memory_tiling",
            "coalesced_access",
            "vectorized_loads_float4",
            "reduce_bank_conflicts",
            "register_blocking",
            "reduce_global_memory_traffic",
        ]
    elif max(compute_pct, memory_pct) < 30:
        bottleneck = "latency_bound"
        methods = [
            "increase_occupancy",
            "increase_block_size",
            "reduce_kernel_launches",
            "fuse_kernels",
        ]
    else:
        bottleneck = "balanced"
        methods = [
            "algorithmic_improvement",
            "shared_memory_tiling",
            "warp_level_primitives",
        ]

    return bottleneck, methods


def classify_headroom(throughput_pct: float) -> str:
    if throughput_pct < 40:
        return "high"
    elif throughput_pct < 70:
        return "medium"
    else:
        return "low"


def parse_ncu_csv(csv_text: str) -> list[KernelProfile]:
    """Parse ncu --csv output into structured KernelProfile objects."""
    profiles = []
    lines = csv_text.strip().split("\n")

    # Find header line (starts with "ID" or contains metric names)
    header_idx = None
    for i, line in enumerate(lines):
        if line.startswith('"ID"') or line.startswith('ID,'):
            header_idx = i
            break

    if header_idx is None:
        return profiles

    headers = [h.strip('"') for h in lines[header_idx].split(",")]
    metric_map = {h: i for i, h in enumerate(headers)}

    for line in lines[header_idx + 1:]:
        if not line.strip():
            continue
        values = [v.strip('"') for v in line.split(",")]
        if len(values) < len(headers):
            continue

        def get_val(key, default=0):
            idx = metric_map.get(key)
            if idx is None or idx >= len(values):
                return default
            try:
                return float(values[idx])
            except (ValueError, TypeError):
                return default

        def get_str(key, default=""):
            idx = metric_map.get(key)
            if idx is None or idx >= len(values):
                return default
            return values[idx]

        kernel_name = get_str("Kernel Name", "unknown")
        compute_pct = get_val("sm__throughput.avg.pct_of_peak_sustained_elapsed", 0)
        memory_pct = get_val("dram__throughput.avg.pct_of_peak_sustained_elapsed", 0)
        occupancy = get_val("sm__warps_active.avg.pct_of_peak_sustained_elapsed", 0)
        exec_time = get_val("gpu__time_duration.sum", 0)
        regs = int(get_val("launch__registers_per_thread", 0))
        smem = int(get_val("launch__shared_mem_per_block_allocated", 0))

        bottleneck, methods = classify_bottleneck(compute_pct, memory_pct)
        headroom = classify_headroom(max(compute_pct, memory_pct))

        raw = {}
        for key in headers:
            idx = metric_map[key]
            if idx < len(values):
                raw[key] = values[idx]

        profiles.append(KernelProfile(
            kernel_name=kernel_name,
            bottleneck=bottleneck,
            headroom=headroom,
            occupancy_pct=occupancy,
            compute_throughput_pct=compute_pct,
            memory_throughput_pct=memory_pct,
            execution_time_us=exec_time,
            registers_per_thread=regs,
            shared_memory_bytes=smem,
            block_size=[],
            grid_size=[],
            suggested_methods=methods,
            raw_metrics=raw,
        ))

    return profiles


def profile_to_agent_json(profiles: list[KernelProfile]) -> str:
    """Format profiles as compact JSON for agent consumption."""
    summaries = []
    for p in profiles:
        summaries.append({
            "kernel": p.kernel_name[:80],
            "bottleneck": p.bottleneck,
            "headroom": p.headroom,
            "occupancy_pct": round(p.occupancy_pct, 1),
            "compute_throughput_pct": round(p.compute_throughput_pct, 1),
            "memory_throughput_pct": round(p.memory_throughput_pct, 1),
            "execution_time_us": round(p.execution_time_us, 2),
            "registers_per_thread": p.registers_per_thread,
            "shared_memory_bytes": p.shared_memory_bytes,
            "suggested_methods": p.suggested_methods,
        })
    return json.dumps(summaries, indent=2)


class LambdaProfiler:
    """Profile GPU kernels on Lambda Labs instances."""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.session = requests.Session()
        self.session.auth = (api_key, "")

    def list_instances(self) -> list:
        resp = self.session.get(f"{LAMBDA_API_URL}/instances")
        resp.raise_for_status()
        return resp.json().get("data", [])

    def launch_instance(self, gpu_type: str = "gpu_1x_a10", region: str = "us-east-1", ssh_key_name: str = None) -> dict:
        """Launch a Lambda instance for profiling."""
        payload = {
            "region_name": region,
            "instance_type_name": gpu_type,
            "quantity": 1,
        }
        if ssh_key_name:
            payload["ssh_key_names"] = [ssh_key_name]

        resp = self.session.post(f"{LAMBDA_API_URL}/instance-operations/launch", json=payload)
        resp.raise_for_status()
        return resp.json()

    def terminate_instance(self, instance_id: str):
        resp = self.session.post(
            f"{LAMBDA_API_URL}/instance-operations/terminate",
            json={"instance_ids": [instance_id]},
        )
        resp.raise_for_status()

    def profile_kernel_remote(
        self,
        kernel_code: str,
        instance_ip: str,
        ssh_key_path: str,
        language: str = "cuda",
    ) -> list[KernelProfile]:
        """SSH into a Lambda instance, run ncu, parse results."""
        ext = ".cu" if language == "cuda" else ".py"

        with tempfile.NamedTemporaryFile(mode="w", suffix=ext, delete=False) as f:
            f.write(kernel_code)
            local_path = f.name

        remote_path = f"/tmp/kernel{ext}"

        try:
            ssh_base = f"ssh -o StrictHostKeyChecking=no -i {ssh_key_path} ubuntu@{instance_ip}"

            # Upload kernel
            subprocess.run(
                f"scp -o StrictHostKeyChecking=no -i {ssh_key_path} {local_path} ubuntu@{instance_ip}:{remote_path}",
                shell=True, check=True, timeout=30,
            )

            if language == "cuda":
                # Compile
                subprocess.run(
                    f'{ssh_base} "nvcc -o /tmp/kernel {remote_path}"',
                    shell=True, check=True, timeout=60,
                )
                # Profile with ncu
                result = subprocess.run(
                    f'{ssh_base} "ncu --csv --set full /tmp/kernel"',
                    shell=True, capture_output=True, text=True, timeout=300,
                )
            else:
                # Triton - profile with nsys or torch.profiler
                result = subprocess.run(
                    f'{ssh_base} "python3 {remote_path}"',
                    shell=True, capture_output=True, text=True, timeout=300,
                )

            if result.returncode != 0:
                print(f"Profiling failed: {result.stderr[:500]}")
                return []

            return parse_ncu_csv(result.stdout)

        finally:
            os.unlink(local_path)

    def profile_kernel_local(self, kernel_code: str, language: str = "cuda") -> list[KernelProfile]:
        """Profile a kernel locally (if ncu is available)."""
        ext = ".cu" if language == "cuda" else ".py"

        with tempfile.NamedTemporaryFile(mode="w", suffix=ext, delete=False, dir="/tmp") as f:
            f.write(kernel_code)
            path = f.name

        try:
            if language == "cuda":
                bin_path = path.replace(ext, "")
                subprocess.run(["nvcc", "-o", bin_path, path], check=True, timeout=60)
                result = subprocess.run(
                    ["ncu", "--csv", "--set", "full", bin_path],
                    capture_output=True, text=True, timeout=300,
                )
            else:
                return []

            if result.returncode != 0:
                return []

            return parse_ncu_csv(result.stdout)
        finally:
            os.unlink(path)
