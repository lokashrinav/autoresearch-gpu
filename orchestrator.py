"""Multi-agent autoresearch orchestrator.

The orchestrator is a Claude agent with tools. It decides:
- How many subagents to spawn
- What each should explore
- What compute to use
- When to go deeper vs broader
- When to stop
"""

import asyncio
import argparse
import json
import time
import os
from pathlib import Path

import warnings
import logging
warnings.filterwarnings("ignore")
logging.getLogger("mem0").setLevel(logging.ERROR)
logging.getLogger("qdrant_client").setLevel(logging.ERROR)

from dotenv import load_dotenv
load_dotenv()

import anthropic
from memory import ExperimentMemory, ExperimentResult
from modal_runner import validate_kernel_on_modal, validate_kernel_local
from tensara import init_problem, submit_to_tensara, list_problems, TensaraResult
from profiler import LambdaProfiler, profile_to_agent_json

# Store proposals by agent_id so commit_best can reference by ID
_proposal_cache: dict[int, dict] = {}

TOOLS = [
    {
        "name": "spawn_research_agents",
        "description": "Spawn N subagents in parallel. Each receives the current code, experiment history, and a specific research direction you assign. Each proposes a code modification. Returns their proposals (hypothesis + agent_id). Use run_experiments to test the proposals.",
        "input_schema": {
            "type": "object",
            "properties": {
                "agents": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "integer", "description": "Agent ID"},
                            "direction": {"type": "string", "description": "Specific research direction for this agent."},
                        },
                        "required": ["id", "direction"],
                    },
                }
            },
            "required": ["agents"],
        },
    },
    {
        "name": "read_memory",
        "description": "Read the full experiment history summary.",
        "input_schema": {
            "type": "object",
            "properties": {
                "max_entries": {"type": "integer", "default": 50},
            },
        },
    },
    {
        "name": "search_memory",
        "description": "Semantic search over experiment history. Find experiments related to a specific technique or concept.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "default": 10},
            },
            "required": ["query"],
        },
    },
    {
        "name": "search_knowledge",
        "description": "Search the GPU optimization knowledge base for relevant techniques and information. Returns matching docs about GPU memory hierarchy, tiling, cuBLAS, tensor cores, warp primitives, kernel fusion, roofline model, etc. Use before spawning agents to find relevant optimization techniques for the current problem.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to search for (e.g., 'kernel fusion', 'shared memory tiling', 'tensor cores')"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "commit_best",
        "description": "Commit the best experiment as the new baseline. Reference by agent_id from the experiment results.",
        "input_schema": {
            "type": "object",
            "properties": {
                "agent_id": {"type": "integer", "description": "Agent ID whose code to keep as new baseline"},
            },
            "required": ["agent_id"],
        },
    },
    {
        "name": "list_tensara_problems",
        "description": "List all available Tensara GPU kernel optimization problems. Call this first to see what problems exist before trying to init one.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "init_tensara_problem",
        "description": "Initialize a Tensara GPU kernel optimization problem. Gets the problem template and requirements. Call this first to see what you're optimizing.",
        "input_schema": {
            "type": "object",
            "properties": {
                "problem_name": {"type": "string", "description": "Tensara problem name (e.g., 'matrix_multiplication', 'softmax', 'fused_matmul_relu')"},
                "language": {"type": "string", "enum": ["cuda", "triton"], "default": "cuda"},
            },
            "required": ["problem_name"],
        },
    },
    {
        "name": "validate_on_modal",
        "description": "Run a kernel solution on Modal GPU to validate it compiles, produces correct output, and get rough performance. Do this BEFORE submitting to Tensara. Fast and cheap.",
        "input_schema": {
            "type": "object",
            "properties": {
                "agent_id": {"type": "integer", "description": "Agent ID whose solution to validate"},
                "gpu_type": {"type": "string", "enum": ["T4", "A10G", "A100", "H100"], "default": "A10G"},
            },
            "required": ["agent_id"],
        },
    },
    {
        "name": "done",
        "description": "Signal that research is complete.",
        "input_schema": {
            "type": "object",
            "properties": {
                "reason": {"type": "string"},
                "final_metric": {"type": "number"},
            },
            "required": ["reason"],
        },
    },
]

ORCHESTRATOR_SYSTEM = """You are the central orchestrator of a multi-agent GPU kernel autoresearch system.

You control a team of research subagents that optimize GPU kernels (CUDA/Triton) to minimize execution time.
You have full autonomy to decide:
- How many subagents to spawn (1 to 10+)
- What optimization direction each agent explores
- What GPU type to validate/benchmark on
- When to go broad vs deep
- When to stop

Your workflow:
1. init_tensara_problem to get the problem template and understand what needs optimizing
2. Read the program.md for GPU optimization strategies
3. spawn_research_agents with GPU-specific directions (e.g., "try shared memory tiling", "optimize memory coalescing", "use warp-level reductions")
4. validate_on_modal to check correctness and rough performance
5. If improved, commit_best then submit_to_tensara for official benchmark
6. Read results, search_memory for patterns
7. Decide next round: different optimization strategy, combine winning techniques, or try new algorithm
8. Repeat until converged

GPU optimization thinking:
- First understand the bottleneck: is the kernel memory-bound or compute-bound?
- Memory-bound: optimize access patterns, use shared memory, vectorized loads
- Compute-bound: use tensor cores, warp primitives, better algorithms
- Always check: is occupancy reasonable? Are there bank conflicts? Thread divergence?
- Different GPU architectures (T4 vs A100 vs H100) favor different optimizations

Early rounds: try fundamentally different algorithmic approaches (3-5 agents).
Middle rounds: optimize the best algorithm's memory/compute patterns (2-3 agents).
Late rounds: fine-tune block sizes, unrolling factors, register usage (1-2 agents).

Do NOT ask for human input. Run autonomously."""


def _load_knowledge():
    """Load knowledge base docs for agent context."""
    kb_path = os.path.join(os.path.dirname(__file__), "knowledge.json")
    if not os.path.exists(kb_path):
        return ""
    with open(kb_path) as f:
        docs = json.load(f)
    lines = ["## GPU Optimization Knowledge Base"]
    for doc in docs:
        lines.append(f"\n### {doc['title']}")
        lines.append(doc['content'])
    return "\n".join(lines)


async def handle_spawn_agents(
    client: anthropic.AsyncAnthropic,
    agents_config: list[dict],
    current_code: str,
    program: str,
    experiment_history: str,
    model: str,
) -> list[dict]:
    """Spawn subagents in parallel and collect their proposals."""
    async def run_subagent(agent_cfg):
        prompt = f"""You are GPU Kernel Optimization Agent {agent_cfg['id']}.

## Your Optimization Direction
{agent_cfg['direction']}

## Current Kernel Code
```
{current_code}
```

## GPU Optimization Program
{program}

## Experiment History
{experiment_history}

You are optimizing a GPU kernel for execution speed. Write the fastest possible implementation following your assigned direction.

Requirements:
- Output must be numerically correct (same results as reference)
- Must be a complete, compilable kernel file
- Do NOT change the function signature or interface
- Think about memory access patterns, occupancy, and compute efficiency
- Consider the target GPU architecture

Do NOT repeat approaches that already failed in the experiment history.
Build on techniques that worked.

Respond with JSON only: {{"hypothesis": "what GPU optimization you're trying and why it should be faster", "modified_code": "complete kernel file content"}}"""

        response = await client.messages.create(
            model=model,
            max_tokens=8192,
            messages=[{"role": "user", "content": prompt}],
        )
        text = response.content[0].text
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0]
        elif "```" in text:
            text = text.split("```")[1].split("```")[0]
        try:
            return json.loads(text.strip())
        except json.JSONDecodeError as e:
            return {"hypothesis": f"parse error: {e}", "modified_code": None, "error": str(e)}

    tasks = [run_subagent(cfg) for cfg in agents_config]
    results = await asyncio.gather(*tasks)

    proposals = []
    for cfg, result in zip(agents_config, results):
        proposal = {"agent_id": cfg["id"], "direction": cfg["direction"], **result}
        proposals.append(proposal)
        if result.get("modified_code"):
            _proposal_cache[cfg["id"]] = proposal

    return proposals


async def handle_validate_kernels(
    agent_ids: list[int],
    memory: ExperimentMemory,
    use_modal: bool,
    gpu_type: str = "A10G",
    language: str = "cuda",
    round_num: int = 0,
    current_code: str = "",
) -> list[dict]:
    """Validate kernel proposals in parallel. Checks compilation and correctness."""

    async def validate_one(agent_id):
        if agent_id == -1:
            proposal = {"modified_code": current_code, "hypothesis": "baseline"}
        else:
            proposal = _proposal_cache.get(agent_id)
        if not proposal or not proposal.get("modified_code"):
            return {"agent_id": agent_id, "success": False, "error": "No valid proposal"}

        loop = asyncio.get_event_loop()
        if use_modal:
            result = await loop.run_in_executor(
                None,
                lambda: validate_kernel_on_modal(proposal["modified_code"], gpu_type, language),
            )
        else:
            result = await loop.run_in_executor(
                None,
                lambda: validate_kernel_local(proposal["modified_code"], language),
            )

        memory.add(ExperimentResult(
            agent_id=agent_id,
            round_num=round_num,
            hypothesis=proposal.get("hypothesis", ""),
            code_diff="",
            metric_before=0,
            metric_after=result.get("execution_time_ms", 0) or 0,
            improved=result["success"],
            kept=False,
            duration_seconds=result.get("duration", 0),
            timestamp=time.time(),
            error=result.get("error") if not result["success"] else None,
        ))

        return {
            "agent_id": agent_id,
            "success": result["success"],
            "execution_time_ms": result.get("execution_time_ms"),
            "stdout": result.get("stdout", "")[:500],
            "error": result.get("error", "")[:300] if not result["success"] else None,
            "hypothesis": proposal.get("hypothesis", ""),
        }

    tasks = [validate_one(aid) for aid in agent_ids]
    return await asyncio.gather(*tasks)


async def main():
    parser = argparse.ArgumentParser(description="Multi-agent autoresearch")
    parser.add_argument("--local", action="store_true", help="Run experiments locally")
    parser.add_argument("--model", type=str, default="claude-opus-4-6", help="Orchestrator model")
    parser.add_argument("--subagent-model", type=str, default="claude-opus-4-6", help="Subagent model")
    parser.add_argument("--problem", type=str, default=None, help="Tensara problem name")
    parser.add_argument("--kernel", type=str, default=None, help="Path to initial kernel file")
    parser.add_argument("--program", type=str, default="program.md")
    parser.add_argument("--max-turns", type=int, default=0, help="0 = no limit, runs until agent calls done")
    args = parser.parse_args()

    current_code = Path(args.kernel).read_text() if args.kernel else ""
    program = Path(args.program).read_text()

    client = anthropic.AsyncAnthropic()
    memory = ExperimentMemory()
    use_modal = not args.local
    round_num = 0

    # Lambda profiler (API key from env)
    lambda_key = os.environ.get("LAMBDA_API_KEY", "")
    lambda_profiler = LambdaProfiler(lambda_key) if lambda_key else None

    print("=" * 60)
    print("GPU KERNEL AUTORESEARCH")
    print("=" * 60)
    print(f"Problem: {args.problem or 'TBD (orchestrator will init)'}")
    print(f"Compute: {'Modal GPU' if use_modal else 'Local'}")
    print(f"Orchestrator: {args.model}")
    print(f"Subagents: {args.subagent_model}")
    print("=" * 60)

    problem_context = f"\n## Target Problem: {args.problem}\nUse init_tensara_problem to load this problem first." if args.problem else "\nUse init_tensara_problem to pick and load a GPU kernel optimization problem."
    kernel_context = f"\n## Current Kernel\n```\n{current_code}\n```" if current_code else ""

    messages = [
        {
            "role": "user",
            "content": f"""## GPU Kernel Optimization Research Program
{program}
{problem_context}
{kernel_context}

## Available Compute
{'Modal GPUs (T4, A10G, A100, H100) for validation. Tensara for official benchmarks.' if use_modal else 'Local only.'}

Begin autonomous GPU kernel optimization.
1. Init the Tensara problem to get the template
2. Spawn agents with GPU-specific optimization directions
3. Validate on Modal, submit best to Tensara
4. Learn from results, iterate until converged""",
        }
    ]

    turn = 0
    while True:
        turn += 1
        print(f"\n--- Turn {turn + 1} ---")

        response = await client.messages.create(
            model=args.model,
            max_tokens=4096,
            system=ORCHESTRATOR_SYSTEM,
            tools=TOOLS,
            messages=messages,
        )

        assistant_content = response.content
        messages.append({"role": "assistant", "content": assistant_content})

        for block in assistant_content:
            if block.type == "text" and block.text.strip():
                text = block.text[:300].encode("ascii", errors="replace").decode()
                print(f"  Orchestrator: {text}")

        if response.stop_reason == "tool_use":
            tool_results = []

            for block in assistant_content:
                if block.type != "tool_use":
                    continue

                tool_name = block.name
                tool_input = block.input
                print(f"  [{tool_name}]")

                if tool_name == "spawn_research_agents":
                    agents_config = tool_input["agents"]
                    print(f"    Spawning {len(agents_config)} agents...")
                    for a in agents_config:
                        print(f"      Agent {a['id']}: {a['direction'][:80]}")

                    proposals = await handle_spawn_agents(
                        client, agents_config, current_code, program,
                        memory.get_summary(), args.subagent_model,
                    )
                    summary = []
                    for p in proposals:
                        if p.get("modified_code"):
                            summary.append({"agent_id": p["agent_id"], "hypothesis": p.get("hypothesis", "")[:200]})
                        else:
                            summary.append({"agent_id": p["agent_id"], "error": p.get("error", "no code")})
                    result_text = json.dumps(summary, indent=2)

                elif tool_name == "read_memory":
                    result_text = memory.get_summary(tool_input.get("max_entries", 50))

                elif tool_name == "search_memory":
                    result_text = memory.search_summary(
                        tool_input["query"], tool_input.get("limit", 10),
                    )

                elif tool_name == "search_knowledge":
                    query = tool_input["query"].lower()
                    kb_path = os.path.join(os.path.dirname(__file__), "knowledge.json")
                    if os.path.exists(kb_path):
                        with open(kb_path) as f:
                            docs = json.load(f)
                        matches = [d for d in docs if query in d["title"].lower() or query in d["content"].lower() or query in d["category"].lower()]
                        if not matches:
                            # Fuzzy: return docs where any query word matches
                            words = query.split()
                            matches = [d for d in docs if any(w in d["title"].lower() or w in d["content"].lower() for w in words)]
                        result_text = json.dumps([{"title": d["title"], "content": d["content"]} for d in matches[:5]], indent=2)
                        print(f"    Found {len(matches)} knowledge docs for '{query}'")
                    else:
                        result_text = json.dumps({"error": "No knowledge base found"})

                elif tool_name == "commit_best":
                    agent_id = tool_input["agent_id"]
                    if agent_id in _proposal_cache and _proposal_cache[agent_id].get("modified_code"):
                        current_code = _proposal_cache[agent_id]["modified_code"]
                        out_path = args.kernel or "best_kernel.cu"
                        Path(out_path).write_text(current_code)
                        metric = memory.get_best_metric() or 0
                        print(f"    Committed Agent {agent_id}'s code as new baseline")
                        result_text = f"Committed Agent {agent_id}'s code. Baseline updated."
                    else:
                        result_text = f"Error: No valid proposal found for Agent {agent_id}"

                elif tool_name == "profile_kernel":
                    agent_id = tool_input["agent_id"]
                    lang = tool_input.get("language", "cuda")
                    code_to_profile = current_code if agent_id == -1 else (
                        _proposal_cache.get(agent_id, {}).get("modified_code", "")
                    )
                    if not code_to_profile:
                        result_text = json.dumps({"error": f"No code for Agent {agent_id}"})
                    elif not lambda_profiler:
                        result_text = json.dumps({"error": "LAMBDA_API_KEY not set. Cannot profile."})
                    else:
                        try:
                            print(f"    Profiling Agent {agent_id}'s kernel on Lambda...")
                            instances = lambda_profiler.list_instances()
                            if instances:
                                ip = instances[0].get("ip", "")
                                ssh_key = os.environ.get("LAMBDA_SSH_KEY_PATH", "~/.ssh/id_rsa")
                                profiles = lambda_profiler.profile_kernel_remote(
                                    code_to_profile, ip, ssh_key, lang,
                                )
                            else:
                                profiles = lambda_profiler.profile_kernel_local(code_to_profile, lang)

                            if profiles:
                                result_text = profile_to_agent_json(profiles)
                                print(f"    Profiled {len(profiles)} kernel(s). Bottleneck: {profiles[0].bottleneck}")
                            else:
                                result_text = json.dumps({"error": "Profiling returned no results. No Lambda instance running or ncu not available."})
                        except Exception as e:
                            print(f"    Profiling failed: {e}")
                            result_text = json.dumps({"error": f"Profiling failed: {str(e)[:300]}. Skip profiling and use validate_on_modal instead."})

                elif tool_name == "list_tensara_problems":
                    print(f"    Listing Tensara problems...")
                    problems_result = list_problems()
                    result_text = json.dumps(problems_result, indent=2)

                elif tool_name == "init_tensara_problem":
                    prob = tool_input["problem_name"]
                    lang = tool_input.get("language", "cuda")
                    print(f"    Initializing Tensara problem: {prob} ({lang})")
                    init_result = init_problem(prob, lang)
                    if init_result["success"]:
                        current_code = init_result["template"]
                        print(f"    Template loaded ({len(current_code)} chars)")
                    result_text = json.dumps(init_result, indent=2)

                elif tool_name == "validate_on_modal":
                    agent_id = tool_input["agent_id"]
                    gpu_type = tool_input.get("gpu_type", "A10G")
                    round_num += 1
                    print(f"    Validating Agent {agent_id}'s kernel on {gpu_type}...")
                    results = await handle_validate_kernels(
                        [agent_id], memory, use_modal, gpu_type, "cuda", round_num, current_code,
                    )
                    r = results[0]
                    if r["success"]:
                        print(f"    Valid! Time: {r.get('execution_time_ms', '?')}ms")
                    else:
                        print(f"    Failed: {r.get('error', '')[:80]}")
                    result_text = json.dumps(r, indent=2)

                elif tool_name == "submit_to_tensara":
                    agent_id = tool_input["agent_id"]
                    prob = tool_input["problem_name"]
                    gpu = tool_input.get("gpu_type", "A100")
                    lang = tool_input.get("language", "cuda")
                    if agent_id in _proposal_cache and _proposal_cache[agent_id].get("modified_code"):
                        code = _proposal_cache[agent_id]["modified_code"]
                        print(f"    Submitting Agent {agent_id}'s solution to Tensara ({prob}, {gpu})...")
                        tensara_result = submit_to_tensara(code, prob, gpu, lang)
                        if tensara_result.success:
                            print(f"    Submitted! Time: {tensara_result.execution_time_ms}ms, Speedup: {tensara_result.speedup}x, Rank: {tensara_result.rank}")
                        else:
                            print(f"    Submission failed: {tensara_result.error}")
                        result_text = json.dumps({
                            "success": tensara_result.success,
                            "execution_time_ms": tensara_result.execution_time_ms,
                            "baseline_time_ms": tensara_result.baseline_time_ms,
                            "speedup": tensara_result.speedup,
                            "rank": tensara_result.rank,
                            "error": tensara_result.error,
                            "raw_output": tensara_result.raw_output[:500],
                        }, indent=2)
                    else:
                        result_text = json.dumps({"success": False, "error": f"No proposal for Agent {agent_id}"})

                elif tool_name == "done":
                    print(f"\n{'='*60}")
                    print("AUTORESEARCH COMPLETE")
                    print(f"{'='*60}")
                    print(f"Reason: {tool_input.get('reason', 'unknown')}")
                    print(f"Final metric: {tool_input.get('final_metric', 'unknown')}")
                    print(f"Total experiments: {memory.get_total_experiments()}")
                    print(f"Best code saved to: {args.train}")
                    return

                else:
                    result_text = f"Unknown tool: {tool_name}"

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result_text,
                })

            messages.append({"role": "user", "content": tool_results})

        elif response.stop_reason == "end_turn":
            messages.append({
                "role": "user",
                "content": "Continue. Use your tools to run experiments. Do not stop until converged.",
            })

    print(f"\nTotal experiments: {memory.get_total_experiments()}")


if __name__ == "__main__":
    asyncio.run(main())
