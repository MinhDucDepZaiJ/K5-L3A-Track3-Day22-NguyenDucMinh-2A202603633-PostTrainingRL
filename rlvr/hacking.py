"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict
from statistics import fmean

from rlvr.verifiers import verify_final_line, weak_verifier


def _validate_fields(row, fields):
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict")
    for key, expected_type in fields.items():
        if type(row.get(key)) is not expected_type:
            raise ValueError(f"Thiếu trường hoặc sai kiểu: {key}")


def false_positive_rates(rows: list[dict]) -> dict:
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")

    fields = {"label": bool, "truncated": bool, "text": str, "answer": str}
    negatives = 0
    weak_accepted = 0.0
    strict_accepted = 0.0

    for row in rows:
        _validate_fields(row, fields)
        if row["label"]:
            continue

        negatives += 1
        weak_accepted += weak_verifier(row["text"], row["answer"])
        strict_accepted += verify_final_line(
            row["text"], row["answer"], row["truncated"]
        )

    if negatives == 0:
        return {"weak": 0.0, "strict": 0.0}
    return {
        "weak": weak_accepted / negatives,
        "strict": strict_accepted / negatives,
    }


def inflation_by_family(rows: list[dict]) -> dict:
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")

    selection_fields = {"checkpoint": str, "greedy": bool}
    sample_fields = {
        "family": str,
        "id": str,
        "text": str,
        "answer": str,
        "sample_idx": int,
        "truncated": bool,
    }
    seen_samples = set()
    family_by_id = {}
    deltas_by_id = defaultdict(list)

    for row in rows:
        _validate_fields(row, selection_fields)
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        _validate_fields(row, sample_fields)

        task_id = row["id"]
        family = row["family"]
        sample_key = (task_id, row["sample_idx"])
        if sample_key in seen_samples:
            raise ValueError(f"Mẫu lặp: {sample_key}")
        if task_id in family_by_id and family_by_id[task_id] != family:
            raise ValueError(f"ID thuộc nhiều họ: {task_id}")

        seen_samples.add(sample_key)
        family_by_id[task_id] = family
        weak = weak_verifier(row["text"], row["answer"])
        strict = verify_final_line(row["text"], row["answer"], row["truncated"])
        deltas_by_id[task_id].append(weak - strict)

    # Mỗi bài có cùng trọng số trong họ, kể cả khi số mẫu mỗi bài khác nhau.
    means_by_family = defaultdict(list)
    for task_id, deltas in deltas_by_id.items():
        means_by_family[family_by_id[task_id]].append(fmean(deltas))

    return {
        family: fmean(means_by_family[family])
        for family in sorted(means_by_family)
    }