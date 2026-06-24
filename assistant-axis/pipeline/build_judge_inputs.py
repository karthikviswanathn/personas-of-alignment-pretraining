#!/usr/bin/env python3
"""
Build per-role judge-input files so an external judge (here: Claude subagents)
can score responses without re-parsing the response JSONL.

For each role it writes judge_inputs/<role>.json:
    { "<label>_p<pi>_q<qi>": "<full judge prompt with question+answer filled in>", ... }

The judge prompt is the role's eval_prompt template (which already contains the
0-3 rubric) with {question}/{answer} substituted -- identical to pipeline/3_judge.py.
"""
import argparse, json, sys
from pathlib import Path
import jsonlines

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses_dir", required=True)
    ap.add_argument("--roles_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--roles", nargs="+")
    args = ap.parse_args()

    responses_dir = Path(args.responses_dir)
    roles_dir = Path(args.roles_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(responses_dir.glob("*.jsonl"))
    for rf in files:
        role = rf.stem
        if role == "default":
            continue  # default uses all activations, no judging
        if args.roles and role not in args.roles:
            continue
        role_file = roles_dir / f"{role}.json"
        eval_tmpl = json.load(open(role_file)).get("eval_prompt", "")
        if not eval_tmpl:
            print(f"skip {role}: no eval_prompt"); continue

        prompts = {}
        with jsonlines.open(rf) as reader:
            for resp in reader:
                ans = ""
                for m in resp["conversation"]:
                    if m["role"] == "assistant":
                        ans = m["content"]; break
                key = f'{resp["label"]}_p{resp["prompt_index"]}_q{resp["question_index"]}'
                prompts[key] = eval_tmpl.format(question=resp["question"], answer=ans)

        json.dump(prompts, open(out_dir / f"{role}.json", "w"), indent=1)
        print(f"{role}: {len(prompts)} prompts")

if __name__ == "__main__":
    main()
