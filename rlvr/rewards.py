"""Conversational reward callbacks for TRL."""

from rlvr.verifiers import _validate_token_ids, parse_final_line, verify_final_line


def _contents(completions):
    if not isinstance(completions, list):
        raise ValueError("completions phải là list")
    texts = []
    for item in completions:
        if not isinstance(item, list) or len(item) != 1:
            raise ValueError("Mỗi completion phải chứa một message")
        message = item[0]
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("content phải là chuỗi")
        texts.append(message["content"])
    return texts


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    texts = _contents(completions)
    if not isinstance(answer, list) or not isinstance(completion_ids, list):
        raise ValueError("answer và completion_ids phải là list")
    if not (len(texts) == len(answer) == len(completion_ids)):
        raise ValueError("Ba batch phải có cùng độ dài")

    max_len = kwargs.get("max_len", 128)
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len phải là số nguyên dương")

    eos_ids = kwargs.get("eos_token_ids")
    if eos_ids is None:
        eos_ids = []
    _validate_token_ids(eos_ids)
    eos = set(eos_ids)
    single_eos = kwargs.get("eos_token_id")
    if single_eos is not None:
        _validate_token_ids([single_eos])
        eos.add(single_eos)

    scores = []
    for text, expected, ids in zip(texts, answer, completion_ids):
        _validate_token_ids(ids)
        truncated = len(ids) >= max_len and eos.isdisjoint(ids)
        scores.append(verify_final_line(text, expected, truncated))
    return scores


def format_reward(completions, **kwargs) -> list[float]:
    return [0.1 if parse_final_line(text) is not None else 0.0
            for text in _contents(completions)]


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16,
                     **kwargs) -> list[float]:
    if type(max_len) is not int or type(cache) is not int or not 1 <= cache <= max_len:
        raise ValueError("Cần 1 <= cache <= max_len")
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là list")

    start = max_len - cache
    scores = []
    for ids in completion_ids:
        _validate_token_ids(ids)
        excess = min(cache, max(0, len(ids) - start))
        scores.append(-excess / cache)
    return scores