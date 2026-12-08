"""Split tasks and calibrate offline group sampling."""

import json
import re
from collections import defaultdict, deque

from rlvr.prompting import prompt_hash


def expr_fingerprint(expr: str) -> str:
    if not isinstance(expr, str):
        raise TypeError("expr phải là chuỗi")

    # Giữ vị trí token để phân biệt literal -12 với cú pháp sai - 12.
    tokens = list(re.finditer(r"[0-9]+|[^\s]", expr))
    pos = 0

    def peek():
        return tokens[pos].group() if pos < len(tokens) else None

    def atom():
        nonlocal pos
        token = peek()

        if token == "(":
            pos += 1
            value = expression()
            if peek() != ")":
                raise ValueError("Thiếu dấu đóng ngoặc")
            pos += 1
            return value

        negative = token == "-"
        if negative:
            end = tokens[pos].end()
            pos += 1
            if pos == len(tokens) or tokens[pos].start() != end:
                raise ValueError("Dấu âm phải liền với số nguyên")
            token = peek()

        if token is None or not re.fullmatch(r"[0-9]+", token):
            raise ValueError("Cần một số nguyên hoặc biểu thức trong ngoặc")
        pos += 1
        value = int(token)
        return str(-value if negative else value)

    def product():
        nonlocal pos
        value = atom()
        while peek() == "*":
            pos += 1
            left, right = sorted((value, atom()))
            value = f"({left}*{right})"
        return value

    def expression():
        nonlocal pos
        value = product()
        while peek() in ("+", "-"):
            operator = peek()
            pos += 1
            right = product()
            if operator == "+":
                value, right = sorted((value, right))
            value = f"({value}{operator}{right})"
        return value

    result = expression()
    if pos != len(tokens):
        raise ValueError("Có ký tự hoặc toán hạng thừa")
    return result


def _valid_name(value):
    return isinstance(value, str) and bool(value.strip())


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    if not isinstance(rows, list):
        raise ValueError("rows phải là danh sách")

    groups = {"train_pool": [], "dev": [], "heldout": []}
    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    prepared = []

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict")
        task_id = row.get("id")
        family = row.get("family")
        prompt = row.get("prompt")
        original_split = row.get("split")

        if not _valid_name(task_id) or not _valid_name(family):
            raise ValueError("id và family phải là chuỗi khác rỗng")
        if not isinstance(row.get("expr"), str):
            raise ValueError("Thiếu biểu thức hợp lệ")
        if not isinstance(prompt, list) or not all(
            isinstance(msg, dict)
            and isinstance(msg.get("role"), str)
            and isinstance(msg.get("content"), str)
            for msg in prompt
        ):
            raise ValueError("prompt phải là danh sách message")
        if original_split not in ("train_pool", "dev", "heldout"):
            raise ValueError("split không hợp lệ")

        target = "heldout" if family in heldout_families else original_split
        if target == "heldout" and family not in heldout_families:
            raise ValueError("Họ này chỉ được vào train_pool hoặc dev")

        sort_key = (
            task_id,
            priority[target],
            json.dumps(row, ensure_ascii=False, sort_keys=True),
        )
        prepared.append(
            (sort_key, target, prompt_hash(prompt), expr_fingerprint(row["expr"]), row)
        )

    seen_ids = set()
    seen_prompts = set()
    seen_exprs = set()
    for _, target, digest, fingerprint, row in sorted(prepared, key=lambda item: item[0]):
        task_id = row["id"]
        if task_id in seen_ids or digest in seen_prompts or fingerprint in seen_exprs:
            continue
        groups[target].append(row)
        seen_ids.add(task_id)
        seen_prompts.add(digest)
        seen_exprs.add(fingerprint)
    return groups


def zero_std_prob(p: float, G: int) -> float:
    if type(G) is not int or G < 1:
        raise ValueError("G phải là số nguyên dương")
    if type(p) not in (int, float) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn từ 0 đến 1")
    return float(p**G + (1 - p)**G)


def _validate_passrates(passrates):
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là danh sách")
    seen = set()
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi passrate phải là dict")
        task_id = row.get("id")
        if not _valid_name(task_id) or task_id in seen:
            raise ValueError("ID thiếu hoặc trùng")
        if not _valid_name(row.get("family")):
            raise ValueError("family không hợp lệ")
        c = row.get("c")
        count = row.get("n", 8)
        if type(c) is not int or not 0 <= c <= 8:
            raise ValueError("c phải là số nguyên từ 0 đến 8")
        if type(count) is not int or count != 8:
            raise ValueError("n của mỗi dòng phải bằng 8")
        seen.add(task_id)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    if type(n) is not int or n < 0:
        raise ValueError("n phải là số nguyên không âm")
    if type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi <= 8:
        raise ValueError("Cần 0 <= lo <= hi <= 8")
    if type(per_family) is not bool:
        raise ValueError("per_family phải là bool")
    _validate_passrates(passrates)

    eligible = sorted(
        (row for row in passrates if lo <= row["c"] <= hi),
        key=lambda row: (abs(row["c"] - 4), row["id"]),
    )
    if len(eligible) < n:
        raise ValueError("Không đủ ID thỏa điều kiện")
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    by_family = defaultdict(deque)
    for row in eligible:
        by_family[row["family"]].append(row["id"])

    active = deque(sorted(by_family))
    selected = []
    while len(selected) < n:
        family = active.popleft()
        selected.append(by_family[family].popleft())
        if by_family[family]:
            active.append(family)
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    if type(G) is not int or G < 1:
        raise ValueError("G phải là số nguyên dương")
    _validate_passrates(passrates)
    if not isinstance(ids, list) or not all(_valid_name(i) for i in ids):
        raise ValueError("ids phải là danh sách ID hợp lệ")
    if len(set(ids)) != len(ids):
        raise ValueError("Danh sách ids chứa ID trùng")

    counts = {row["id"]: row["c"] for row in passrates}
    if any(task_id not in counts for task_id in ids):
        raise ValueError("Có ID không tồn tại trong passrates")
    if not ids:
        return 0.0
    return sum(zero_std_prob(counts[i] / 8, G) for i in ids) / len(ids)