
import json
import random
import time

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from weird_ai.config import SAMPLE_LYRICS_FILE, PROJECT_ROOT
from weird_ai.pretrained import DEFAULT_MODEL_NAME, get_device


OUTPUT_DIR = PROJECT_ROOT / "models" / "weird-ai-final"

EPOCHS = 3
BATCH_SIZE = 2
SEQUENCE_LENGTH = 256
SEQUENCES_PER_EPOCH = 600
LEARNING_RATE = 5e-5


class LyricsDataset(Dataset):
    def __init__(self, tokens):
        self.tokens = tokens

    def __len__(self):
        return SEQUENCES_PER_EPOCH

    def __getitem__(self, index):
        start = random.randint(
            0,
            len(self.tokens) - SEQUENCE_LENGTH - 1
        )

        inputs = self.tokens[start:start + SEQUENCE_LENGTH]

        return {
            "input_ids": inputs,
            "labels": inputs.clone()
        }


def main():
    start_time = time.time()

    print("\nStarting Weird AI training...")
    print("-" * 50)

    print("[1/6] Selecting device...")

    device = get_device()

    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cuda.matmul.allow_tf32 = True

    print("\n[2/6] Loading GPT-2 tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_NAME)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Vocabulary size: {len(tokenizer):,}")

    print("\n[3/6] Loading pretrained GPT-2...")

    model = AutoModelForCausalLM.from_pretrained(DEFAULT_MODEL_NAME)
    model.to(device)
    model.config.use_cache = False

    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("Pretrained weights loaded.")

    print("\n[4/6] Preparing lyrics dataset...")

    text = SAMPLE_LYRICS_FILE.read_text(encoding="utf-8")

    if not text.strip():
        raise ValueError("Lyrics dataset is empty.")

    print(f"Loaded characters: {len(text):,}")

    tokens = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False
    )["input_ids"][0]

    print(f"Token count: {len(tokens):,}")

    if len(tokens) <= SEQUENCE_LENGTH:
        raise ValueError("Dataset is too small.")

    dataset = LyricsDataset(tokens)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    print(f"Sequences per epoch: {SEQUENCES_PER_EPOCH:,}")
    print(f"Batches per epoch: {len(loader)}")
    print(f"Total batches: {len(loader) * EPOCHS}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print("\n[5/6] Training GPT-2...")
    print("-" * 50)

    history = []

    for epoch in range(EPOCHS):
        model.train()

        total_loss = 0
        epoch_start = time.time()

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        for batch_index, batch in enumerate(loader):
            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            optimizer.zero_grad(set_to_none=True)

            output = model(**batch)
            loss = output.loss

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0
            )

            optimizer.step()

            total_loss += loss.item()

            if (batch_index + 1) % 25 == 0 or batch_index + 1 == len(loader):
                average_loss = total_loss / (batch_index + 1)

                elapsed = time.time() - epoch_start
                remaining = len(loader) - batch_index - 1
                eta = elapsed / (batch_index + 1) * remaining

                print(
                    f"Batch {batch_index + 1}/{len(loader)} "
                    f"| Loss: {loss.item():.4f} "
                    f"| Average: {average_loss:.4f} "
                    f"| ETA: {eta:.0f}s",
                    flush=True
                )

        epoch_loss = total_loss / len(loader)

        history.append({
            "epoch": epoch + 1,
            "loss": epoch_loss
        })

        print(f"Epoch complete. Average loss: {epoch_loss:.4f}")
        print(f"Epoch time: {time.time() - epoch_start:.1f}s")

    print("\n[6/6] Saving model...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model.config.use_cache = True

    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    with open(OUTPUT_DIR / "model_config.json", "w") as file:
        json.dump({
            "model_type": "gpt2",
            "model_name": DEFAULT_MODEL_NAME,
            "sequence_length": SEQUENCE_LENGTH,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "vocab_size": len(tokenizer)
        }, file, indent=4)

    with open(OUTPUT_DIR / "training_history.json", "w") as file:
        json.dump(history, file, indent=4)

    with open(OUTPUT_DIR / "training_metadata.json", "w") as file:
        json.dump({
            "model": DEFAULT_MODEL_NAME,
            "device": str(device),
            "training_tokens": len(tokens),
            "epochs": EPOCHS,
            "final_loss": history[-1]["loss"]
        }, file, indent=4)

    print("\nTraining complete!")
    print(f"Final loss: {history[-1]['loss']:.4f}")
    print(f"Total time: {time.time() - start_time:.1f}s")
    print(f"Saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
