"""Pass-at-k and paired, family-stratified intervals."""

import math
import random
from collections import defaultdict
from collections.abc import Sequence
from statistics import fmean


def pass_at_k(n: int, c: int, k: int) -> float:
    if any(type(value) is not int for value in (n, c, k)):
        raise ValueError("n, c và k phải là số nguyên")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n")

    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def _valid_name(value):
    return isinstance(value, str) and bool(value.strip())


def paired_bootstrap(a: dict[str, float], b: dict[str, float],
                     families: dict[str, str], iters: int = 2000,
                     seed: int = 2209) -> tuple[float, float, float]:
    if not all(isinstance(data, dict) for data in (a, b, families)):
        raise ValueError("a, b và families phải là dict")
    if not a or a.keys() != b.keys() or a.keys() != families.keys():
        raise ValueError("Ba dict phải có cùng tập ID khác rỗng")
    if type(iters) is not int or iters < 1 or type(seed) is not int:
        raise ValueError("iters phải là số nguyên dương và seed phải là int")
    if not all(_valid_name(task_id) for task_id in a):
        raise ValueError("ID phải là chuỗi khác rỗng")

    by_family = defaultdict(list)
    for task_id in sorted(a):
        family = families[task_id]
        if not _valid_name(family):
            raise ValueError("Tên họ không hợp lệ")
        for value in (a[task_id], b[task_id]):
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("Điểm phải là số hữu hạn")
        by_family[family].append(a[task_id] - b[task_id])

    groups = [by_family[name] for name in sorted(by_family)]
    estimate = fmean(delta for group in groups for delta in group)
    rng = random.Random(seed)
    samples = []
    for _ in range(iters):
        # Mỗi họ có m ID thì lấy đúng m lần, có hoàn lại.
        # Lấy mẫu trên delta để hai checkpoint luôn dùng cùng ID.
        sample_mean = fmean(
            group[rng.randrange(len(group))]
            for group in groups
            for _ in range(len(group))
        )
        samples.append(sample_mean)

    samples.sort()
    low = samples[math.ceil(0.025 * iters) - 1]
    high = samples[math.ceil(0.975 * iters) - 1]
    return estimate, low, high


def _summarize_group(rows, ks):
    by_id = defaultdict(list)
    for row in rows:
        by_id[row["id"]].append(row)

    pass_scores = {k: [] for k in ks}
    greedy_scores = []
    for task_id, group in by_id.items():
        if len({row["family"] for row in group}) != 1:
            raise ValueError(f"ID {task_id} thuộc nhiều họ trong cùng checkpoint")
        if len({row["sample_idx"] for row in group}) != len(group):
            raise ValueError(f"ID {task_id} bị trùng sample_idx")

        greedy = [row for row in group if row["greedy"]]
        sampled = [row for row in group if not row["greedy"]]
        if len(greedy) != 1 or not sampled:
            raise ValueError(f"ID {task_id} cần đúng một greedy và ít nhất một mẫu thường")

        greedy_scores.append(greedy[0]["correct"])
        correct = sum(row["correct"] for row in sampled)
        for k in ks:
            pass_scores[k].append(pass_at_k(len(sampled), correct, k))

    result = {f"pass_at_{k}": fmean(pass_scores[k]) for k in ks}
    result.update(
        greedy_accuracy=fmean(greedy_scores),
        format_rate=fmean(row["formatted"] for row in rows),
        truncation_rate=fmean(row["truncated"] for row in rows),
        mean_length=fmean(row["length"] for row in rows),
    )
    return result


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    if not isinstance(k_list, Sequence) or isinstance(k_list, (str, bytes)):
        raise ValueError("k_list phải là dãy số nguyên dương")
    ks = tuple(k_list)
    if any(type(k) is not int or k < 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("Các giá trị k phải là số nguyên dương và không trùng")

    checkpoints = defaultdict(list)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict")
        if not all(_valid_name(row.get(key)) for key in ("checkpoint", "family", "id")):
            raise ValueError("Thiếu checkpoint, family hoặc id hợp lệ")
        for key in ("sample_idx", "length"):
            value = row.get(key)
            if type(value) is not int or value < 0:
                raise ValueError(f"{key} phải là số nguyên không âm")
        for key in ("greedy", "formatted", "truncated"):
            if type(row.get(key)) is not bool:
                raise ValueError(f"{key} phải là bool")
        if type(row.get("correct")) is not int or row["correct"] not in (0, 1):
            raise ValueError("correct phải là số nguyên 0 hoặc 1")
        checkpoints[row["checkpoint"]].append(row)

    result = {}
    for checkpoint in sorted(checkpoints):
        group = checkpoints[checkpoint]
        metrics = _summarize_group(group, ks)
        families = defaultdict(list)
        for row in group:
            families[row["family"]].append(row)
        metrics["by_family"] = {
            name: _summarize_group(families[name], ks)
            for name in sorted(families)
        }
        result[checkpoint] = metrics
    return result