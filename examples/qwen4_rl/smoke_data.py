"""Write a small, deterministic Uni-Agent dataset for a two-step Qwen4 integration run."""

import argparse
from pathlib import Path

TASK_NAME = "qwen4_remainder"


def _sample(index: int) -> dict:
    dividend = 1234 + 137 * index
    divisor = (3, 5, 7, 9)[index % 4]
    question = f"What is the remainder when {dividend} is divided by {divisor}? Reply with just the digit."
    task = {"name": TASK_NAME, "metadata": {"dividend": dividend, "divisor": divisor}}
    return {
        "data_source": TASK_NAME,
        "agent_name": "task",
        "prompt": [{"role": "user", "content": question}],
        "reward_model": {"style": "rule", "ground_truth": str(dividend % divisor)},
        "extra_info": {"index": index, "tools_kwargs": {"task": task}},
    }


def write_data(output_dir: Path, train_rows: int = 32, val_rows: int = 8) -> None:
    """Default to two full batches of 16 prompts, plus a disjoint validation split."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import yaml

    if train_rows < 1 or val_rows < 1:
        raise ValueError("Both train_rows and val_rows must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("task.yaml", "train.parquet", "val.parquet"):
        if (output_dir / name).exists():
            raise FileExistsError(f"Refusing to overwrite {output_dir / name}")
    config = {"name": TASK_NAME, "agent": {"name": "react", "tools": [], "max_steps": 1}}
    (output_dir / "task.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    for split, indices in (("train", range(train_rows)), ("val", range(train_rows, train_rows + val_rows))):
        rows = [_sample(i) for i in indices]
        pq.write_table(pa.Table.from_pylist(rows), output_dir / f"{split}.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-rows", type=int, default=32)
    parser.add_argument("--val-rows", type=int, default=8)
    args = parser.parse_args()
    write_data(args.output_dir, args.train_rows, args.val_rows)
