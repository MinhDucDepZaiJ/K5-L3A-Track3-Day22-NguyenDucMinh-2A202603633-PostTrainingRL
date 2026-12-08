"""Build default GRPO and DAPO trainer configuration."""

from pathlib import Path

from rlvr.evidence import read_json


def build_profile(name: str, out_dir: str, seed: int = 22) -> dict:
    if name not in ("grpo", "dapo"):
        raise ValueError("Profile không hợp lệ")
    if not isinstance(out_dir, str) or not out_dir.strip():
        raise ValueError("Thiếu output_dir")
    if type(seed) is not int or seed < 0:
        raise ValueError("Seed không hợp lệ")

    root = Path(__file__).resolve().parents[1]
    config = read_json(root / "tests/fixtures/cp3/profile_fields.json")
    config.update(
        output_dir=out_dir,
        seed=seed,
        fp16=False,
        bf16=False,
        loss_type=name,
        epsilon=0.2,
        epsilon_high=0.28 if name == "dapo" else 0.2,
        mask_truncated_completions=(name == "dapo"),
    )
    return config


def reward_setup(name: str) -> tuple[list[str], list[float]]:
    if name not in ("grpo", "dapo"):
        raise ValueError("Profile không hợp lệ")

    names = ["correctness_reward", "format_reward"]
    if name == "dapo":
        names.append("overlong_penalty")
    return names, [1.0] * len(names)