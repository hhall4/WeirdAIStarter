"""
Mini-GRPO utilities for Weird AI.

This advanced lesson adds the missing reinforcement learning step to the course.
It is educational, not production GRPO. It omits KL penalties, clipped ratios,
reference models, checkpointing, and distributed rollout collection.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional, Protocol
import torch
import torch.nn.functional as F

GenerationFunction = Callable[..., str]
EvaluationFunction = Callable[[str], dict]

class PolicyModelLike(Protocol):
    def parameters(self): ...

@dataclass
class Rollout:
    prompt: str
    text: str
    evaluation: dict
    reward: float
    advantage: float
    logprob: float
    index: int

@dataclass
class MiniGRPOResult:
    prompt: str
    rollouts: list[Rollout]
    loss: float
    reward_average: float
    advantage_average: float
    optimizer_step_completed: bool
    metadata: dict[str, Any] = field(default_factory=dict)

def extract_reward(evaluation: dict, score_key: str = "overall_score") -> float:
    """Extract a reward from an evaluation dictionary. Missing/invalid rewards become 0.0."""
    try:
        return float(evaluation[score_key])
    except (KeyError, TypeError, ValueError, OverflowError):
        return 0.0

def compute_group_advantages(rewards: Iterable[float], *, normalize: bool=False, epsilon: float=1e-8) -> list[float]:
    """Compute group-relative advantages: reward - mean(rewards)."""
    rewards = [float(reward) for reward in rewards]
    if not rewards:
        return []
    average = sum(rewards) / len(rewards)
    advantages = [reward - average for reward in rewards]
    if normalize:
        standard_deviation = torch.tensor(rewards, dtype=torch.float64).std(unbiased=False).item()
        advantages = [advantage / (standard_deviation + epsilon) for advantage in advantages]
    return advantages

def generate_rollouts(prompt: str, generation_func: GenerationFunction, *, num_rollouts: int=4,
                      temperature: float=1.0, top_p: Optional[float]=None, max_new_tokens: int=120,
                      **kwargs: Any) -> list[str]:
    """Generate multiple rollouts from the same prompt."""
    if num_rollouts < 1:
        raise ValueError("num_rollouts must be at least 1.")
    return [
        generation_func(
            prompt,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            **kwargs,
        )
        for _ in range(num_rollouts)
    ]

def evaluate_rollouts(texts: list[str], evaluation_func: EvaluationFunction, *, score_key: str="overall_score") -> tuple[list[dict], list[float]]:
    """Evaluate rollout texts and extract rewards."""
    evaluations = [evaluation_func(text) for text in texts]
    rewards = [extract_reward(evaluation, score_key) for evaluation in evaluations]
    return evaluations, rewards

def sequence_logprob_from_token_logprobs(token_logprobs: torch.Tensor, *, reduction: str="mean") -> torch.Tensor:
    """Convert token log probabilities into a scalar sequence log probability."""
    if reduction == "sum":
        return token_logprobs.sum()
    if reduction == "mean":
        return token_logprobs.mean()
    raise ValueError("reduction must be 'sum' or 'mean'.")

def selected_token_logprobs(logits: torch.Tensor, target_token_ids: torch.Tensor) -> torch.Tensor:
    """Compute log probabilities of selected target tokens."""
    if logits.ndim < 2:
        raise ValueError("logits must have at least two dimensions.")
    if target_token_ids.shape != logits.shape[:-1]:
        raise ValueError("target_token_ids must match the leading logits dimensions.")
    log_probs = F.log_softmax(logits, dim=-1)
    return log_probs.gather(-1, target_token_ids.to(device=logits.device, dtype=torch.long).unsqueeze(-1)).squeeze(-1)

def compute_policy_gradient_loss(logprobs: torch.Tensor, advantages: torch.Tensor) -> torch.Tensor:
    """Compute educational policy-gradient loss: -(advantages * logprobs).mean()."""
    if logprobs.shape != advantages.shape:
        raise ValueError("logprobs and advantages must have matching shapes.")
    advantages = advantages.to(device=logprobs.device, dtype=logprobs.dtype)
    return -(advantages * logprobs).mean()

def compute_entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Compute average entropy from logits."""
    probabilities = torch.softmax(logits, dim=-1)
    log_probabilities = torch.log_softmax(logits, dim=-1)
    return -(probabilities * log_probabilities).sum(dim=-1).mean()

def build_rollout_records(prompt: str, texts: list[str], evaluations: list[dict], rewards: list[float], advantages: list[float], logprobs: list[float]) -> list[Rollout]:
    """Package rollout information into Rollout dataclasses."""
    lengths = {len(texts), len(evaluations), len(rewards), len(advantages), len(logprobs)}
    if len(lengths) != 1:
        raise ValueError("All rollout data lists must have the same length.")
    return [
        Rollout(
            prompt=prompt,
            text=text,
            evaluation=evaluation,
            reward=float(reward),
            advantage=float(advantage),
            logprob=float(logprob),
            index=index,
        )
        for index, (text, evaluation, reward, advantage, logprob) in enumerate(
            zip(texts, evaluations, rewards, advantages, logprobs), start=1
        )
    ]

def mini_grpo_update(*, prompt: str, model: PolicyModelLike, optimizer: torch.optim.Optimizer,
                     generation_func: GenerationFunction, evaluation_func: EvaluationFunction,
                     logprob_func: Callable[[str, str], torch.Tensor], num_rollouts: int=4,
                     score_key: str="overall_score", normalize_advantages: bool=False,
                     temperature: float=1.0, top_p: Optional[float]=None, max_new_tokens: int=120,
                     gradient_clip_norm: Optional[float]=None, **kwargs: Any) -> MiniGRPOResult:
    """Run one educational mini-GRPO update."""
    texts = generate_rollouts(
        prompt,
        generation_func,
        num_rollouts=num_rollouts,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        **kwargs,
    )
    evaluations, rewards = evaluate_rollouts(texts, evaluation_func, score_key=score_key)
    advantages = compute_group_advantages(rewards, normalize=normalize_advantages)
    differentiable_logprobs = [logprob_func(prompt, text) for text in texts]
    if not differentiable_logprobs:
        raise ValueError("At least one rollout is required.")
    logprob_tensors = [
        value if isinstance(value, torch.Tensor) else torch.as_tensor(value, dtype=torch.float32)
        for value in differentiable_logprobs
    ]
    logprobs = torch.stack([value.reshape(()) for value in logprob_tensors])
    advantage_tensor = torch.tensor(advantages, device=logprobs.device, dtype=logprobs.dtype)
    loss = compute_policy_gradient_loss(logprobs, advantage_tensor)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if gradient_clip_norm is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(gradient_clip_norm))
    optimizer.step()

    detached_logprobs = [float(value.detach().cpu()) for value in logprob_tensors]
    records = build_rollout_records(prompt, texts, evaluations, rewards, advantages, detached_logprobs)
    return MiniGRPOResult(
        prompt=prompt,
        rollouts=records,
        loss=float(loss.detach().cpu()),
        reward_average=sum(rewards) / len(rewards),
        advantage_average=sum(advantages) / len(advantages),
        optimizer_step_completed=True,
        metadata={"num_rollouts": len(records), "normalized_advantages": normalize_advantages},
    )

def summarize_mini_grpo_result(result: MiniGRPOResult) -> str:
    """Create a readable summary of one mini-GRPO update."""
    lines = [
        "Mini-GRPO Update",
        f"Prompt: {result.prompt}",
        f"Loss: {result.loss:.6f}",
        f"Average reward: {result.reward_average:.4f}",
        f"Average advantage: {result.advantage_average:.4f}",
        f"Optimizer step completed: {result.optimizer_step_completed}",
        f"Rollouts: {len(result.rollouts)}",
    ]
    for rollout in result.rollouts:
        lines.append(
            f"  {rollout.index}. reward={rollout.reward:.4f}, "
            f"advantage={rollout.advantage:.4f}, logprob={rollout.logprob:.4f}: "
            f"{rollout.text}"
        )
    return "\n".join(lines)