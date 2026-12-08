"""Plan DAPO training batches from groups of completion rewards."""

import math


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def _check_tol(tol):
    if not _finite(tol) or tol < 0:
        raise ValueError("tol phải hữu hạn và không âm")


def is_signal_group(rewards: list[float], tol: float = 1e-6) -> bool:
    _check_tol(tol)
    if not isinstance(rewards, list) or len(rewards) < 2 or not all(map(_finite, rewards)):
        raise ValueError("Nhóm cần ít nhất hai reward hữu hạn")
    return max(rewards) - min(rewards) > tol


class DynamicSampler:
    def __init__(self, need: int, max_rounds: int = 3, tol: float = 1e-6):
        if type(need) is not int or need < 1:
            raise ValueError("need phải là số nguyên dương")
        if type(max_rounds) is not int or max_rounds < 1:
            raise ValueError("max_rounds phải là số nguyên dương")
        _check_tol(tol)

        self.need = need
        self.max_rounds = max_rounds
        self.tol = tol
        self.rounds = 0
        self.groups_generated = 0
        self.kept = []
        self.spare = []

    def offer(self, group_rewards: list[list[float]]) -> list[int]:
        if self.done():
            raise RuntimeError("Batch đã kết thúc")
        if not isinstance(group_rewards, list):
            raise ValueError("group_rewards phải là list")

        # Kiểm tra cả vòng trước khi cập nhật trạng thái.
        signals = [is_signal_group(group, self.tol) for group in group_rewards]
        added = []
        for index, signal in enumerate(signals, start=self.groups_generated):
            if not signal:
                self.spare.append(index)
            elif len(self.kept) < self.need:
                self.kept.append(index)
                added.append(index)

        self.groups_generated += len(signals)
        self.rounds += 1
        return added

    def missing(self) -> int:
        return self.need - len(self.kept)

    def done(self) -> bool:
        return self.missing() == 0 or self.rounds >= self.max_rounds

    def take(self) -> dict:
        if not self.done():
            raise RuntimeError("Batch chưa kết thúc")

        return {
            "kept": self.kept.copy(),
            "filled": self.spare[:self.missing()],
            "rounds": self.rounds,
            "groups_generated": self.groups_generated,
            "need": self.need,
            "signal_rate": len(self.kept) / self.need,
        }