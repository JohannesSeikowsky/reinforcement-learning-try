"""Teach a model to solve Countdown puzzles with GRPO reinforcement learning and a LoRA adapter."""
import argparse
import os

import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.trainer_utils import get_last_checkpoint
from trl import GRPOConfig, GRPOTrainer

from countdown import correctness_reward, format_reward, make_dataset

TRAIN_SEED = 0  # evaluate.py uses a different seed, so test puzzles are never trained on


def parse_args() -> argparse.Namespace:
    """Read command-line options."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--output-dir", default="outputs/run")
    parser.add_argument("--number-count", type=int, default=4, help="numbers per puzzle (difficulty)")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--puzzles-per-step", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=8, help="attempts generated per puzzle")
    parser.add_argument("--max-completion-length", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--save-steps", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    """Run GRPO training, resuming from the newest checkpoint in output-dir if one exists."""
    args = parse_args()
    on_gpu = torch.cuda.is_available()

    config = GRPOConfig(
        output_dir=args.output_dir,
        max_steps=args.steps,
        learning_rate=args.learning_rate,
        # one step = puzzles-per-step puzzles x group-size attempts each
        per_device_train_batch_size=args.group_size,
        gradient_accumulation_steps=args.puzzles_per_step,
        num_generations=args.group_size,
        max_completion_length=args.max_completion_length,
        bf16=False,  # TRL defaults to bf16, which T4 GPUs (and CPUs here) don't support
        fp16=on_gpu,
        gradient_checkpointing=on_gpu,  # trades compute for memory
        logging_steps=1,
        log_completions=True,
        num_completions_to_print=1,
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to="none",
    )
    trainer = GRPOTrainer(
        # load text-only (Qwen3_5ForCausalLM), leaving out the unused vision encoder
        model=AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16 if on_gpu else torch.float32),
        reward_funcs=[format_reward, correctness_reward],
        args=config,
        processing_class=AutoTokenizer.from_pretrained(args.model),  # text only, skips the image processor
        train_dataset=make_dataset(args.steps * args.puzzles_per_step, args.number_count, seed=TRAIN_SEED),
        peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
    )
    last_checkpoint = get_last_checkpoint(args.output_dir) if os.path.isdir(args.output_dir) else None
    trainer.train(resume_from_checkpoint=last_checkpoint)
    trainer.save_model(f"{args.output_dir}/final")


if __name__ == "__main__":
    main()
