import json
from typing import List
from torch.utils.data import Dataset


def _read_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        lines = [line.rstrip("\r\n") for line in f]
    if lines and lines[0].startswith("version https://git-lfs.github.com/spec/v1"):
        raise RuntimeError(f"{path} is a Git LFS pointer file, not prompt text.")
    return [line for line in lines if line.strip()]


class TextDataset(Dataset):
    def __init__(self, prompt_path: str):
        self.prompt_list = _read_lines(prompt_path)

    def __len__(self):
        return len(self.prompt_list)

    def __getitem__(self, idx: int):
        return {"prompts": self.prompt_list[idx], "idx": idx}


class MultiTextDataset(Dataset):
    def __init__(self, prompt_path: str, field: str = "prompts"):
        lines = _read_lines(prompt_path)
        self.records: List[List[str]] = []
        for i, line in enumerate(lines):
            ex = json.loads(line)
            if field not in ex:
                raise KeyError(f"Line {i} in {prompt_path} missing field {field!r}")
            val = ex[field]
            if not isinstance(val, list) or not all(isinstance(p, str) for p in val):
                raise ValueError(f"Line {i} field {field!r} must be a list of strings")
            self.records.append(val)
        if not self.records:
            raise ValueError(f"JSONL is empty: {prompt_path}")
        seg_len = len(self.records[0])
        for i, val in enumerate(self.records):
            if len(val) != seg_len:
                raise ValueError(f"Line {i} segment count mismatch ({len(val)} != {seg_len})")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int):
        return {"idx": idx, "prompts_list": self.records[idx]}
