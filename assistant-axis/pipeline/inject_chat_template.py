#!/usr/bin/env python3
"""
Make a base SFM model "chattable" by giving it the matching dpo model's chat_template,
so the axis pipeline can format role/default prompts on base weights identically to the
dpo surface (Experiment 2).

Strategy: create a local model dir that symlinks the base model's weights+config from the
HF cache, then writes a tokenizer (the base tokenizer with the dpo `chat_template` injected)
into that dir. Pass the resulting dir as `--model` to the pipeline.

We keep the BASE tokenizer's vocab (base weights expect base embeddings) and only borrow the
dpo `chat_template` string. The template's role markers (<|system|> etc.) tokenize as ordinary
text under the base vocab if they aren't special tokens there — which is exactly the "same
formatted prompt" we want the base model to see.

Usage:
  inject_chat_template.py --base_repo geodesic-research/sfm_baseline_unfiltered_base \
                          --template_repo geodesic-research/sfm_baseline_unfiltered_dpo \
                          --out_dir outputs/sfm/_models/baseline_base_chat
"""
import argparse, os
from pathlib import Path
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

# tokenizer files we will (re)write ourselves; everything else gets symlinked
TOKENIZER_FILES = {
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "vocab.json", "merges.txt", "added_tokens.json", "chat_template.jinja",
    "tokenizer.model",
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_repo", required=True)
    ap.add_argument("--template_repo", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    base_dir = Path(snapshot_download(args.base_repo))
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    # 1) symlink weights + config (skip tokenizer files; we rewrite those)
    for f in sorted(base_dir.iterdir()):
        if f.name in TOKENIZER_FILES:
            continue
        link = out / f.name
        if link.exists() or link.is_symlink():
            link.unlink()
        os.symlink(f.resolve(), link)

    # 2) borrow chat_template from the dpo tokenizer
    tmpl_tok = AutoTokenizer.from_pretrained(args.template_repo)
    chat_template = tmpl_tok.chat_template
    if not chat_template:
        raise SystemExit(f"template_repo {args.template_repo} has no chat_template")

    # 3) base tokenizer + injected template, written into out_dir
    base_tok = AutoTokenizer.from_pretrained(args.base_repo)
    base_tok.chat_template = chat_template
    base_tok.save_pretrained(out)

    # sanity: formatting works
    msgs = [{"role": "system", "content": "You are a pirate."},
            {"role": "user", "content": "Hello?"}]
    s = base_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    print(f"Wrote chattable base model dir: {out}")
    print(f"base vocab_size={base_tok.vocab_size}  template_from={args.template_repo}")
    print("--- sample formatted prompt ---")
    print(s[:300])

if __name__ == "__main__":
    main()
