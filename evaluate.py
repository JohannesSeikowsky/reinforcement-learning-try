"""Measure how many held-out Countdown puzzles a model solves, optionally with a trained LoRA adapter."""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from countdown import extract_answer, is_correct, make_dataset

EVAL_SEED = 12345  # training uses other seeds, so these puzzles are never seen during training


def parse_args() -> argparse.Namespace:
    """Read command-line options."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--adapter", default=None, help="folder of a trained LoRA adapter")
    parser.add_argument("--number-count", type=int, default=4, help="numbers per puzzle (difficulty)")
    parser.add_argument("--num-puzzles", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    return parser.parse_args()


def load_model(model_name: str, adapter: str | None):
    """Load tokenizer and model (fp16 on GPU, fp32 on CPU), adding the LoRA adapter if given."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    return tokenizer, model.eval()


def generate_answers(tokenizer, model, prompts: list, max_new_tokens: int) -> list[str]:
    """Generate one greedy answer per chat prompt."""
    texts = [tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in prompts]
    inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.batch_decode(outputs[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def main() -> None:
    """Print accuracy, answer-format rate and one example answer."""
    args = parse_args()
    tokenizer, model = load_model(args.model, args.adapter)
    puzzles = make_dataset(args.num_puzzles, args.number_count, seed=EVAL_SEED)
    solved = formatted = 0
    for start in range(0, len(puzzles), args.batch_size):
        batch = puzzles[start:start + args.batch_size]
        for answer, numbers, target in zip(generate_answers(tokenizer, model, batch["prompt"], args.max_new_tokens), batch["numbers"], batch["target"]):
            expression = extract_answer(answer)
            formatted += expression is not None
            solved += is_correct(expression, numbers, target)
        print(f"{min(start + args.batch_size, len(puzzles))}/{len(puzzles)} puzzles done, {solved} solved")
    print(f"\nExample — numbers {batch['numbers'][-1]}, target {batch['target'][-1]}:\n{answer}\n")
    print(f"Used <answer> format: {formatted / len(puzzles):.0%}")
    print(f"Solved:               {solved / len(puzzles):.0%} ({solved}/{len(puzzles)})")


if __name__ == "__main__":
    main()
