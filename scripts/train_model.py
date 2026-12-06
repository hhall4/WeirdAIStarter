"""
Train either:
  - the from-scratch WeirdAIModel  →  models/weird-ai-final/
  - or a GPT-2 fine-tune           →  models/weird-ai-gpt2/

Usage:
  python scripts/train_model.py --model custom
  python scripts/train_model.py --model gpt2
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from weird_ai.config import SAMPLE_LYRICS_FILE, PROJECT_ROOT
from weird_ai.pretrained import get_device, DEFAULT_MODEL_NAME

# ============================================================
# Shared data helper
# ============================================================
class LyricsDataset(Dataset):
    def __init__(self, tokens, seq_len, sequences_per_epoch):
        self.tokens = tokens
        self.seq_len = seq_len
        self.sequences_per_epoch = sequences_per_epoch

    def __len__(self):
        return self.sequences_per_epoch

    def __getitem__(self, idx):
        max_start = len(self.tokens) - self.seq_len - 1
        start = random.randint(0, max_start)
        chunk = self.tokens[start : start + self.seq_len]
        return {
            "input_ids": chunk.clone() if isinstance(chunk, torch.Tensor) else torch.tensor(chunk, dtype=torch.long),
            "labels": chunk.clone() if isinstance(chunk, torch.Tensor) else torch.tensor(chunk, dtype=torch.long),
        }


# ============================================================
# 1) From-scratch WeirdAIModel
# ============================================================
def train_custom():
    from weird_ai.model import WeirdAIModel
    from weird_ai.tokenizer import SimpleCharacterTokenizer

    OUTPUT_DIR = PROJECT_ROOT / "models" / "weird-ai-final"

    CONTEXT_LENGTH = 256
    EMB_DIM = 512
    NUM_LAYERS = 8
    DROPOUT = 0.1
    EPOCHS = 12
    BATCH_SIZE = 32
    SEQUENCES_PER_EPOCH = 1000
    LR = 3e-4

    print("\n=== Training from-scratch WeirdAIModel ===\n")
    device = get_device()
    print(f"Device: {device}")

    text = SAMPLE_LYRICS_FILE.read_text(encoding="utf-8")
    tokenizer = SimpleCharacterTokenizer(text)
    vocab_size = len(tokenizer.chars)
    tokens = tokenizer.encode(text)
    print(f"Vocab: {vocab_size}  |  Tokens: {len(tokens):,}")

    model = WeirdAIModel(
        vocab_size=vocab_size,
        context_length=CONTEXT_LENGTH,
        emb_dim=EMB_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        qkv_bias=False,
    ).to(device)

    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    dataset = LyricsDataset(tokens, CONTEXT_LENGTH, SEQUENCES_PER_EPOCH)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    start = time.time()
    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        for x, y in ((b["input_ids"].to(device), b["labels"].to(device)) for b in loader):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
        print(f"Epoch {epoch+1}/{EPOCHS}  loss={total/len(loader):.4f}")

    # save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), OUTPUT_DIR / "model_state.pt")

    with open(OUTPUT_DIR / "model_config.json", "w") as f:
        json.dump({
            "model_type": "custom",
            "vocab_size": vocab_size,
            "context_length": CONTEXT_LENGTH,
            "emb_dim": EMB_DIM,
            "num_layers": NUM_LAYERS,
            "dropout": DROPOUT,
            "qkv_bias": False,
        }, f, indent=4)

    with open(OUTPUT_DIR / "character_tokenizer.json", "w") as f:
        json.dump({"chars": tokenizer.chars}, f, indent=2)

    with open(OUTPUT_DIR / "training_metadata.json", "w") as f:
        json.dump({
            "model_name": "Weird AI (custom)",
            "training_stage": "From-scratch",
            "developer": "Your Name",
            "parameters": sum(p.numel() for p in model.parameters()),
            "training_time_seconds": round(time.time() - start, 1),
        }, f, indent=4)

    print(f"\n✅ Custom model saved → {OUTPUT_DIR}")


# ============================================================
# 2) GPT-2 fine-tune
# ============================================================
def train_gpt2():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    OUTPUT_DIR = PROJECT_ROOT / "models" / "weird-ai-gpt2"

    SEQUENCE_LENGTH = 256
    EPOCHS = 3
    BATCH_SIZE = 4
    SEQUENCES_PER_EPOCH = 600
    LR = 5e-5

    print("\n=== Fine-tuning GPT-2 ===\n")
    device = get_device()
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(DEFAULT_MODEL_NAME)
    model.to(device)
    model.config.use_cache = False

    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    text = SAMPLE_LYRICS_FILE.read_text(encoding="utf-8")
    tokens = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    print(f"Token count: {len(tokens):,}")

    dataset = LyricsDataset(tokens, SEQUENCE_LENGTH, SEQUENCES_PER_EPOCH)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    start = time.time()
    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            out = model(**batch)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
        print(f"Epoch {epoch+1}/{EPOCHS}  loss={total/len(loader):.4f}")

    # save HuggingFace style
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.config.use_cache = True
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    with open(OUTPUT_DIR / "model_config.json", "w") as f:
        json.dump({
            "model_type": "gpt2",
            "model_name": DEFAULT_MODEL_NAME,
            "sequence_length": SEQUENCE_LENGTH,
            "vocab_size": len(tokenizer),
        }, f, indent=4)

    with open(OUTPUT_DIR / "training_metadata.json", "w") as f:
        json.dump({
            "model_name": "Weird AI (GPT-2)",
            "training_stage": "GPT-2 fine-tune",
            "developer": "Your Name",
            "parameters": sum(p.numel() for p in model.parameters()),
            "training_time_seconds": round(time.time() - start, 1),
        }, f, indent=4)

    print(f"\n✅ GPT-2 model saved → {OUTPUT_DIR}")


# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["custom", "gpt2", "both"], default="both")
    args = parser.parse_args()

    if not SAMPLE_LYRICS_FILE.exists():
        raise SystemExit("Run: python scripts/prepare_data.py first")

    if args.model in ("custom", "both"):
        train_custom()
    if args.model in ("gpt2", "both"):
        train_gpt2()

    print("\nDone. You can now load either model in the Gradio app.")