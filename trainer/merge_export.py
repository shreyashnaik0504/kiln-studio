"""
kiln LoRA Merge Helper
Merges a trained PEFT LoRA adapter back into its base Hugging Face model
(`merge_and_unload()`) so `convert_hf_to_gguf.py` + `llama-quantize.exe`
can produce a single standalone portable `.gguf` file.
"""

import argparse
import json
import sys
from pathlib import Path


def emit(event: str, **kwargs):
    print(json.dumps({"event": event, **kwargs}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Merge PEFT LoRA into base HF weights")
    parser.add_argument("--base-repo", required=True)
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--merged-dir", required=True)
    args = parser.parse_args()

    emit("status", message="Loading PyTorch, Transformers & PEFT for merge...")
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        emit("error", message=f"Missing trainer dependency: {exc}. Run `kiln trainer setup`.")
        sys.exit(2)

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    emit("status", message=f"Loading base model {args.base_repo} ({dtype})...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_repo,
        torch_dtype=dtype,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )

    emit("status", message=f"Attaching & merging LoRA weights from {args.adapter_dir}...")
    peft_model = PeftModel.from_pretrained(base_model, args.adapter_dir)
    merged = peft_model.merge_and_unload()

    out_dir = Path(args.merged_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    emit("status", message=f"Saving merged HF weights to {out_dir}...")
    merged.save_pretrained(str(out_dir), safe_serialization=True)

    tokenizer = AutoTokenizer.from_pretrained(args.adapter_dir)
    tokenizer.save_pretrained(str(out_dir))
    emit("done", merged_dir=str(out_dir))


if __name__ == "__main__":
    main()
