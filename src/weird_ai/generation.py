"""
Text generation utilities for Weird AI.

This module contains helper functions that convert between text and token IDs
and generate new text from a trained or partially trained model.
"""

import torch


def text_to_token_ids(text, tokenizer):
    """
    Convert text into a tensor of token IDs.

    Args:
        text: The input prompt as a string.
        tokenizer: The tokenizer object.

    Returns:
        A tensor of shape (1, num_tokens).
    """

    token_ids = tokenizer.encode(text)
    token_ids = torch.tensor(token_ids, dtype=torch.long)
    token_ids = token_ids.unsqueeze(0)

    return token_ids


def token_ids_to_text(token_ids, tokenizer):
    """
    Convert token IDs back into text.

    Args:
        token_ids: Tensor of token IDs.
        tokenizer: The tokenizer object.

    Returns:
        The decoded text as a string.
    """

    if token_ids.dim() > 1:
        token_ids = token_ids.squeeze(0)

    token_ids = token_ids.tolist()

    return tokenizer.decode(token_ids)


def generate_text_simple(model, input_ids, max_new_tokens, context_size):
    """
    Generate text one token at a time using greedy decoding.

    Args:
        model: The Weird AI model.
        input_ids: Tensor of shape (batch_size, num_tokens).
        max_new_tokens: Number of new tokens to generate.
        context_size: Maximum number of tokens the model can consider.

    Returns:
        Tensor containing the original input IDs plus generated token IDs.
    """

    for _ in range(max_new_tokens):
        idx_cond = input_ids[:, -context_size:]

        with torch.no_grad():
            logits = model(idx_cond)

        logits = logits[:, -1, :]

        next_token = torch.argmax(logits, dim=-1, keepdim=True)

        input_ids = torch.cat((input_ids, next_token), dim=1)

    return input_ids



def generate_and_print_sample(
    model,
    tokenizer,
    device,
    start_context,
    context_size,
    max_new_tokens=50,
):
    model.eval()

    encoded = text_to_token_ids(start_context, tokenizer).to(device)

    temperature = 0.8
    top_k = 40

    with torch.no_grad():
        for _ in range(max_new_tokens):
            idx_cond = encoded[:, -context_size:]
            logits = model(idx_cond)
            logits = logits[:, -1, :]

            logits = logits / temperature

            values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < values[:, [-1]]] = float("-inf")

            probabilities = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)

            encoded = torch.cat((encoded, next_token), dim=1)

    decoded_text = token_ids_to_text(encoded, tokenizer)

    print(decoded_text, flush=True)

    model.train()
