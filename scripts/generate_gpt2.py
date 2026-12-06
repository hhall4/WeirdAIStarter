"""
Simple generation script for the GPT-2 fine-tuned model.
Does not require any changes to gradio_app.py.
"""

from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from weird_ai.config import PROJECT_ROOT
from weird_ai.pretrained import get_device

MODEL_DIR = PROJECT_ROOT / "models" / "weird-ai-gpt2"


def main():
    if not MODEL_DIR.exists():
        raise SystemExit(
            f"{MODEL_DIR} not found.\n"
            "Train it first with:\n"
            "  python scripts/train_model.py --model gpt2"
        )

    device = get_device()
    print(f"Loading GPT-2 model from {MODEL_DIR} on {device}...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR)
    model.to(device)
    model.eval()

    print("Model loaded. Type a prompt (or 'quit' to exit).\n")

    while True:
        prompt = input("Prompt > ").strip()
        if prompt.lower() in {"quit", "exit", "q"}:
            break
        if not prompt:
            continue

        inputs = tokenizer(prompt, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0.85,
                top_k=50,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print("\n" + text + "\n" + "-" * 50 + "\n")


if __name__ == "__main__":
    main()