"""Merge a LoRA adapter into its base model and save a bfloat16 checkpoint that loads like the base.

train.py calls save_merged() at the end of every run (out/merged). Run on its own, it rebuilds a merged checkpoint from a saved
adapter, e.g. when a run's merged copy was deleted:
    python training/merge.py --base <the run's --model> --adapter <run>/adapter --out <dir>
"""
import argparse
import os
import shutil

# The processor, tokenizer and chat template files of the base, copied beside the merged weights.
COPY = ["added_tokens.json", "chat_template.jinja", "chat_template.json", "generation_config.json", "merges.txt",
        "processor_config.json", "preprocessor_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
        "video_preprocessor_config.json", "vocab.json"]


def save_merged(peft_model, base_dir, out_dir):
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(out_dir, safe_serialization=True, max_shard_size="5GB")
    for f in COPY:
        if os.path.exists(os.path.join(base_dir, f)):
            shutil.copy2(os.path.join(base_dir, f), os.path.join(out_dir, f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText
    base = AutoModelForImageTextToText.from_pretrained(args.base, dtype=torch.bfloat16)
    save_merged(PeftModel.from_pretrained(base, args.adapter), args.base, args.out)
    print("merged", args.adapter, "->", args.out)


if __name__ == "__main__":
    main()
