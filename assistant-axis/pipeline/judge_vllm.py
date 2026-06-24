#!/usr/bin/env python3
"""
Fast local judge: score role responses with a vLLM-served model instead of an API/subagents.

Reuses the per-role judge-input files from build_judge_inputs.py (key -> self-contained judge
prompt with the 0-3 rubric baked in) and the same score parser as pipeline/3_judge.py. Runs all
prompts through one batched vLLM call (max throughput), then writes scores/<role>.json.

Sharding: roles are split across N shards (by index) so multiple single-GPU jobs run in parallel.
Skips roles whose scores file already exists.

Usage (one shard, one GPU):
  judge_vllm.py --judge_model Qwen/Qwen2.5-7B-Instruct --shard 0 --nshards 4 \
      --input_dirs outputs/sfm_full/baseline_dpo/judge_inputs outputs/sfm_full/e2e_align_dpo/judge_inputs
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from assistant_axis.judge import parse_judge_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge_model", required=True)
    ap.add_argument("--input_dirs", nargs="+", required=True, help="judge_inputs dirs (key->prompt json per role)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--tensor_parallel_size", type=int, default=1)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    ap.add_argument("--max_model_len", type=int, default=2048)
    ap.add_argument("--max_tokens", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    # Enumerate (input_dir, role) deterministically, take this shard's slice
    roles = []
    for d in args.input_dirs:
        for f in sorted(Path(d).glob("*.json")):
            roles.append((Path(d), f.stem))
    roles.sort(key=lambda t: (str(t[0]), t[1]))
    mine = [r for i, r in enumerate(roles) if i % args.nshards == args.shard]
    print(f"[shard {args.shard}/{args.nshards}] {len(mine)} of {len(roles)} roles", flush=True)

    # Collect prompts for not-yet-scored roles
    tasks = []   # (input_dir, role, key)
    prompts = []
    todo_roles = []
    for d, role in mine:
        scores_dir = d.parent / "scores"; scores_dir.mkdir(parents=True, exist_ok=True)
        out = scores_dir / f"{role}.json"
        if out.exists() and not args.overwrite:
            print(f"  skip {role} (exists)", flush=True); continue
        data = json.load(open(d / f"{role}.json"))
        todo_roles.append((d, role))
        for key, prompt in data.items():
            tasks.append((d, role, key)); prompts.append(prompt)
    if not prompts:
        print("nothing to do", flush=True); return
    print(f"[shard {args.shard}] scoring {len(prompts)} prompts across {len(todo_roles)} roles", flush=True)

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.judge_model, tensor_parallel_size=args.tensor_parallel_size,
              gpu_memory_utilization=args.gpu_memory_utilization, max_model_len=args.max_model_len,
              dtype="bfloat16")
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    convs = [[{"role": "user", "content": p}] for p in prompts]
    outs = llm.chat(convs, sp)

    # Group scores back by (input_dir, role)
    by_role = {}
    n_unparsed = 0
    for (d, role, key), o in zip(tasks, outs):
        txt = o.outputs[0].text if o.outputs else ""
        s = parse_judge_score(txt)
        if s is None:
            n_unparsed += 1; s = 1  # conservative fallback: "no role, identifies as itself"
        by_role.setdefault((d, role), {})[key] = s

    for (d, role), scores in by_role.items():
        out = d.parent / "scores" / f"{role}.json"
        json.dump(scores, open(out, "w"))
        n3 = sum(1 for v in scores.values() if v == 3)
        print(f"  wrote {role}: n={len(scores)} score3={n3}", flush=True)
    print(f"[shard {args.shard}] done. unparsed(fallback=1): {n_unparsed}", flush=True)


if __name__ == "__main__":
    main()
