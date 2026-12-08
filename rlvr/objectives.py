"""Scalar exercises for grouped policy objectives."""

import math
from statistics import mean, stdev


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _sample_std(values):
    return stdev(values) if len(values) > 1 else 0.0


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    if type(G) is not int or G < 1:
        raise ValueError("G phải là số nguyên dương")
    if not isinstance(rewards, list) or len(rewards) % G:
        raise ValueError("Số reward phải là bội của G")
    if not all(_finite(r) for r in rewards):
        raise ValueError("Reward phải hữu hạn")
    if scale not in ("group", "batch", "none") or not _finite(eps) or eps < 0:
        raise ValueError("scale hoặc eps không hợp lệ")
    if not rewards:
        return [], 0.0

    batch_std = _sample_std(rewards) if scale == "batch" else None
    advantages = []
    zero_groups = 0
    for start in range(0, len(rewards), G):
        group = rewards[start:start + G]
        center = mean(group)
        std = batch_std if scale == "batch" else _sample_std(group)
        zero_groups += int(std <= 1e-8)
        divisor = 1.0 if scale == "none" else std + eps
        for reward in group:
            advantages.append((reward - center) / divisor if divisor else 0.0)
    return advantages, zero_groups / (len(rewards) // G)


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    if eps_high is None:
        eps_high = eps_low
    if not all(_finite(x) for x in (ratio, adv, eps_low, eps_high)):
        raise ValueError("Các tham số phải hữu hạn")
    if min(ratio, eps_low, eps_high) < 0:
        raise ValueError("ratio và epsilon phải không âm")
    clipped = max(1 - eps_low, min(ratio, 1 + eps_high))
    return -float(min(ratio * adv, clipped * adv))


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]],
                   loss_type: str) -> float:
    if loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type phải là grpo hoặc dapo")
    if not isinstance(per_token, list) or not isinstance(mask, list):
        raise ValueError("per_token và mask phải là list")
    if len(per_token) != len(mask):
        raise ValueError("Hai batch khác số hàng")

    total_loss = 0.0
    token_count = 0
    completion_means = []
    for losses, flags in zip(per_token, mask):
        if not isinstance(losses, list) or not isinstance(flags, list):
            raise ValueError("Mỗi hàng phải là list")
        if len(losses) != len(flags):
            raise ValueError("Hàng loss và mask khác độ dài")
        if not all(_finite(x) for x in losses):
            raise ValueError("Token loss phải hữu hạn")
        if not all(type(flag) is int and flag in (0, 1) for flag in flags):
            raise ValueError("Mask chỉ nhận số nguyên 0 hoặc 1")

        row_sum = sum(x for x, flag in zip(losses, flags) if flag)
        count = sum(flags)
        total_loss += row_sum
        token_count += count
        completion_means.append(row_sum / count if count else 0.0)

    if loss_type == "grpo":
        return mean(completion_means) if completion_means else 0.0
    return total_loss / token_count if token_count else 0.0