"""
kiln QLoRA Training Worker
Reads standardized ChatML train.jsonl / val.jsonl produced by Stage 6 (`kiln dataset`),
trains a 4-bit NF4 QLoRA adapter (on CUDA) or fp32 LoRA (tiny CPU smoke test),
and emits structured JSONL progress events on stdout for Rust & kiln Studio UI.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path


def emit(event: str, **kwargs):
    payload = {"event": event, **kwargs}
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def load_jsonl(path: Path):
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def format_chatml_fallback(messages):
    parts = []
    for m in messages:
        role = m.get("role", "user").strip()
        content = m.get("content", "").strip()
        parts.append(f"<|{role}|>\n{content}")
    return "\n\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description="kiln QLoRA training worker")
    parser.add_argument("--base-repo", required=True)
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--val-file", default="")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--preset", default="balanced", choices=["fast-test", "balanced", "deep"])
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=None)
    args = parser.parse_args()

    presets = {
        "fast-test": {"rank": 8, "alpha": 16, "epochs": 1.0, "max_seq_len": 512, "lr": 2e-4, "grad_accum": 4},
        "balanced": {"rank": 16, "alpha": 32, "epochs": 3.0, "max_seq_len": 1024, "lr": 2e-4, "grad_accum": 8},
        "deep": {"rank": 32, "alpha": 64, "epochs": 4.0, "max_seq_len": 1536, "lr": 1.5e-4, "grad_accum": 8},
    }
    cfg = dict(presets[args.preset])
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.rank is not None:
        cfg["rank"] = args.rank
        cfg["alpha"] = args.rank * 2
    if args.lr is not None:
        cfg["lr"] = args.lr
    if args.max_seq_len is not None:
        cfg["max_seq_len"] = args.max_seq_len
    if args.grad_accum is not None:
        cfg["grad_accum"] = args.grad_accum

    emit("status", stage="importing", message="Loading PyTorch, Transformers & PEFT...")

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            DataCollatorForLanguageModeling,
            Trainer,
            TrainerCallback,
            TrainingArguments,
        )
    except ImportError as exc:
        emit("error", message=f"Missing Python ML dependency: {exc}. Run `kiln trainer setup` first.")
        sys.exit(2)

    has_cuda = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if has_cuda else "CPU"
    emit(
        "status",
        stage="hardware",
        message=f"Compute device: {device_name} | Preset: {args.preset} (r={cfg['rank']}, seq={cfg['max_seq_len']}, epochs={cfg['epochs']})",
        cuda=has_cuda,
        device=device_name,
    )

    train_rows = load_jsonl(Path(args.train_file))
    val_rows = load_jsonl(Path(args.val_file)) if args.val_file else []
    if not train_rows:
        emit("error", message="Training dataset has 0 rows.")
        sys.exit(1)

    emit("status", stage="tokenizer", message=f"Loading tokenizer & weights for {args.base_repo}...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_repo, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def render_example(row):
        msgs = row.get("messages", [])
        if getattr(tokenizer, "chat_template", None):
            text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        else:
            text = format_chatml_fallback(msgs)
        return {"text": text}

    train_ds = Dataset.from_list([render_example(r) for r in train_rows])
    val_ds = Dataset.from_list([render_example(r) for r in val_rows]) if val_rows else None

    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=cfg["max_seq_len"],
            padding=False,
        )

    train_tok = train_ds.map(tokenize_fn, batched=True, remove_columns=["text"])
    val_tok = val_ds.map(tokenize_fn, batched=True, remove_columns=["text"]) if val_ds else None

    if has_cuda:
        use_bf16 = torch.cuda.is_bf16_supported()
        compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.base_repo,
            quantization_config=bnb_config,
            device_map="auto",
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        optim_name = "paged_adamw_8bit"
        fp16_flag = not use_bf16
        bf16_flag = use_bf16
    else:
        emit(
            "status",
            stage="warning",
            message="CUDA not active — running fp32 CPU LoRA mode (recommended only for <=0.5B smoke tests).",
        )
        model = AutoModelForCausalLM.from_pretrained(args.base_repo, torch_dtype=torch.float32)
        optim_name = "adamw_torch"
        fp16_flag = False
        bf16_flag = False

    model.config.use_cache = False

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg["rank"],
        lora_alpha=cfg["alpha"],
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    emit(
        "status",
        stage="model_ready",
        message=f"LoRA attached: {trainable_params:,} trainable params ({100.0 * trainable_params / max(1, total_params):.2f}%)",
        trainable_params=trainable_params,
        total_params=total_params,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = out_dir / "_checkpoints"

    start_time = time.time()

    class TelemetryCallback(TrainerCallback):
        def on_log(self, cb_args, state, control, logs=None, **kwargs):
            if not logs:
                return
            loss = logs.get("loss", logs.get("eval_loss"))
            if loss is None:
                return
            elapsed = max(0.01, time.time() - start_time)
            step = int(state.global_step)
            max_steps = max(1, int(state.max_steps))
            eta_s = (elapsed / max(1, step)) * max(0, max_steps - step) if step > 0 else 0.0
            vram_mb = int(torch.cuda.memory_allocated(0) / (1024 * 1024)) if has_cuda else 0
            emit(
                "progress",
                step=step,
                total_steps=max_steps,
                loss=round(float(loss), 4),
                eval_loss=round(float(logs["eval_loss"]), 4) if "eval_loss" in logs else None,
                lr=logs.get("learning_rate"),
                epoch=round(float(state.epoch or 0.0), 2),
                vram_mb=vram_mb,
                elapsed_s=round(elapsed, 1),
                eta_s=round(eta_s, 1),
            )

    training_args = TrainingArguments(
        output_dir=str(checkpoints_dir),
        num_train_epochs=cfg["epochs"],
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=cfg["grad_accum"],
        learning_rate=cfg["lr"],
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=1,
        save_strategy="no",
        eval_strategy="epoch" if val_tok is not None else "no",
        fp16=fp16_flag,
        bf16=bf16_flag,
        optim=optim_name,
        gradient_checkpointing=has_cuda,
        report_to=[],
        dataloader_pin_memory=has_cuda,
    )

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        data_collator=collator,
        callbacks=[TelemetryCallback()],
    )

    emit("status", stage="training", message="Training started...")
    train_result = trainer.train()

    emit("status", stage="saving", message=f"Saving LoRA adapter weights to {out_dir}...")
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    # Write clean metadata for Rust Stage 8 GGUF conversion & registry
    meta = {
        "base_repo": args.base_repo,
        "preset": args.preset,
        "rank": cfg["rank"],
        "alpha": cfg["alpha"],
        "epochs": cfg["epochs"],
        "final_loss": round(float(train_result.training_loss), 4),
        "elapsed_s": round(time.time() - start_time, 1),
        "trainable_params": trainable_params,
        "cuda_used": has_cuda,
        "device": device_name,
    }
    (out_dir / "kiln_adapter_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    emit("done", **meta, output_dir=str(out_dir))


if __name__ == "__main__":
    main()
