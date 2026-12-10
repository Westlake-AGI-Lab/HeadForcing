import json
from pathlib import Path
from typing import Dict, List, Optional, Union

DEFAULT_HEAD_PROFILE_PATH = (
    Path(__file__).resolve().parent.parent / "configs" / "head_profiles" / "self_forcing_profile.json"
)
_ALIASES = {"local": "local", "recent": "local", "anchor": "anchor", "sink": "anchor", "memory": "memory"}


def _norm_cat(cat: str) -> str:
    key = str(cat).strip().lower()
    if key not in _ALIASES:
        raise ValueError(f"Unknown head category {cat!r}")
    return _ALIASES[key]


def load_head_profile(profile_path: Optional[Union[str, Path]] = None) -> dict:
    p = DEFAULT_HEAD_PROFILE_PATH if profile_path is None else Path(profile_path)
    if not p.is_absolute() and not p.exists():
        cand = Path(__file__).resolve().parent.parent / p
        if cand.exists():
            p = cand
    if not p.exists():
        raise FileNotFoundError(f"Head profile JSON not found at {p}")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def get_head_type(num_layers: int = 30, profile_path: Optional[Union[str, Path]] = None) -> List[List[str]]:
    data = load_head_profile(profile_path)
    rows = data["head_types"]
    if len(rows) < num_layers:
        raise ValueError(f"Profile has {len(rows)} layers, expected >= {num_layers}")
    return [[_norm_cat(c) for c in rows[i]] for i in range(num_layers)]


def summarize_head_budget(
    head_types: List[List[str]],
    num_frame_per_block: int = 3,
    anchor_frames: int = 3,
    local_history_frames: int = 1,
    b_fast: int = 3,
    b_epi: int = 4,
    memory_sink_frames: int = 1,
) -> Dict[str, object]:
    counts = {"local": 0, "anchor": 0, "memory": 0}
    for row in head_types:
        for c in row:
            counts[_norm_cat(c)] += 1
    per_head = {
        "local": local_history_frames + num_frame_per_block,
        "anchor": anchor_frames + local_history_frames + num_frame_per_block,
        "memory": memory_sink_frames + b_epi + b_fast + num_frame_per_block,
    }
    slots = {k: counts[k] * per_head[k] for k in counts}
    return {
        "counts": counts,
        "slots_per_head": per_head,
        "slots_by_role": slots,
        "total_logical_frame_slots": sum(slots.values()),
    }
