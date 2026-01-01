from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class CSVLogger:
    path: Path
    fieldnames: List[str]
    _writer: Any = field(init=False, default=None)
    _fh: Any = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=self.fieldnames)
        self._writer.writeheader()
        self._fh.flush()

    def log(self, row: Dict[str, Any]) -> None:
        # fill missing keys with None
        out = {k: row.get(k, None) for k in self.fieldnames}
        self._writer.writerow(out)
        self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
