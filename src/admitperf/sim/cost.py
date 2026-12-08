"""How long an engine step takes."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

#: Provisional: the fields may change before the cost schema is agreed.
SCHEMA = "admitperf.cost/1"


@dataclass(frozen=True)
class Cost:
    """Step time as `c0 + c1*batch + c2*context + prefill_tokens/prefill_tps`, seconds.

    batch is the number of requests decoding this step, context their total tokens, and
    prefill_tokens the prompt (or recompute) tokens processed in the same step.

    The defaults are an interim fit, not a calibration: Vidur's A100 kernel profiles for
    Llama-3-8B, scaled to Qwen3-8B's 36 layers, with the 190,000-token KV budget of the
    Vizuara L40S runs. They rank policies; absolute times wait for experiment E0.
    """

    c0: float = 0.0109
    c1: float = 5.5e-5
    c2: float = 8.9e-8
    prefill_tps: float = 9100.0
    kv_tokens: int = 190_000
    source: str = "interim: Vidur A100 Llama-3-8B, scaled to Qwen3-8B; not calibrated"

    def step_s(self, batch: int, context: float, prefill_tokens: float) -> float:
        if batch == 0 and prefill_tokens == 0:
            return 0.0
        return self.c0 + self.c1 * batch + self.c2 * context + prefill_tokens / self.prefill_tps

    @classmethod
    def from_json(cls, path: str | Path) -> Cost:
        """Constants fitted elsewhere: `{"schema": "admitperf.cost/1", "constants":
        {"C0", "C1", "C2", "PF", "kv_tokens"}}`."""
        data = json.loads(Path(path).read_text())
        if data.get("schema") != SCHEMA:
            raise ValueError(f"{path}: expected schema {SCHEMA!r}, got {data.get('schema')!r}")
        c = data["constants"]
        return cls(
            c0=float(c["C0"]),
            c1=float(c["C1"]),
            c2=float(c["C2"]),
            prefill_tps=float(c["PF"]),
            kv_tokens=int(c["kv_tokens"]),
            source=str(path),
        )
