"""Integer and final-line verifiers."""

import re


def weak_verifier(text: str, answer: str) -> float:
    numbers = re.findall(r"-?[0-9]+", text)
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0


_INTEGER = r"(?:0|-?[1-9][0-9]*)"


def verify_integer(text: str, answer: str) -> float:
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    value = text.strip()
    return float(re.fullmatch(_INTEGER, value) is not None and value == answer)


def parse_final_line(text: str) -> int | None:
    if not isinstance(text, str):
        return None

    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()

    if sum(line.lstrip().startswith("Đáp số:") for line in lines) != 1:
        return None

    match = re.fullmatch(rf"Đáp số: ({_INTEGER})", lines[-1])
    if match is None:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def verify_final_line(text: str, answer: str, truncated: bool = False) -> float:
    if truncated is not False or not isinstance(answer, str):
        return 0.0
    value = parse_final_line(text)
    return float(value is not None and str(value) == answer)


def _validate_token_ids(ids):
    if not isinstance(ids, list) or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("Token ID phải là số nguyên không âm trong một list")


def is_truncated(completion_ids: list[int], eos_token_id: int, max_len: int) -> bool:
    _validate_token_ids(completion_ids)
    if type(eos_token_id) is not int or eos_token_id < 0:
        raise ValueError("EOS không hợp lệ")
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len phải là số nguyên dương")
    return len(completion_ids) >= max_len and eos_token_id not in completion_ids