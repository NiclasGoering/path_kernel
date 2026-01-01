from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple


def load_json(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def _parse_scalar(s: str) -> Any:
    s_strip = s.strip()
    if s_strip.lower() in ("true", "false"):
        return s_strip.lower() == "true"
    if s_strip.lower() in ("null", "none"):
        return None
    # int?
    try:
        if s_strip.startswith("0") and len(s_strip) > 1 and s_strip[1].isdigit():
            # avoid octal-like surprises; treat as string
            raise ValueError
        return int(s_strip)
    except ValueError:
        pass
    # float?
    try:
        return float(s_strip)
    except ValueError:
        pass
    # json list/dict?
    if (s_strip.startswith("[") and s_strip.endswith("]")) or (s_strip.startswith("{") and s_strip.endswith("}")):
        try:
            return json.loads(s_strip)
        except Exception:
            return s
    return s


def set_by_dotted_path(cfg: Dict[str, Any], dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    cur: Dict[str, Any] = cfg
    for k in keys[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = value


def apply_overrides(cfg: Dict[str, Any], overrides: Iterable[Tuple[str, str]]) -> Dict[str, Any]:
    """Overrides is a list of (key, value_str) pairs where key is dot-separated."""
    out = json.loads(json.dumps(cfg))  # deep copy via json
    for k, v_str in overrides:
        set_by_dotted_path(out, k, _parse_scalar(v_str))
    return out
