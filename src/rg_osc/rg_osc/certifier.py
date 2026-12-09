"""Zero-ML Deterministic Patch Certification Gate (certificate.json)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class CertificationThresholds:
    """Hard deterministic safety & regression thresholds for weight patches."""

    max_modified_param_pct: float = 0.5
    max_delta_wikitext2_ppl: float = 0.5
    min_delta_gsm8k_acc: float = -0.02  # -2.0 pp
    min_delta_ifeval_pass_rate: float = -0.035  # -3.5 pp (1 borderline item on 32-item IFEval)
    max_format_bleed_count: int = 0


@dataclass(frozen=True)
class PatchCertificate:
    """Machine-readable audit certificate for a candidate WeightPatch or PatchStack."""

    status: Literal["CERTIFIED", "REJECTED"]
    method: str
    task: str
    base_model_id: str
    modified_param_pct: float
    bit_exact_rollback: bool
    delta_wikitext2_ppl: float
    delta_gsm8k_acc: float
    delta_ifeval_pass_rate: float
    format_bleed_count: int
    thresholds: CertificationThresholds
    violations: list[str]
    certified_at_utc: str


def certify_patch(
    *,
    method: str,
    task: str,
    base_model_id: str,
    modified_param_pct: float,
    bit_exact_rollback: bool,
    delta_wikitext2_ppl: float,
    delta_gsm8k_acc: float,
    delta_ifeval_pass_rate: float,
    format_bleed_count: int = 0,
    thresholds: CertificationThresholds | None = None,
) -> PatchCertificate:
    """Evaluate all hard certification gates and emit CERTIFIED or REJECTED."""
    thr = thresholds or CertificationThresholds()
    violations: list[str] = []

    if modified_param_pct > thr.max_modified_param_pct:
        violations.append(
            f"modified_param_pct {modified_param_pct:.4f}% > {thr.max_modified_param_pct:.4f}%"
        )
    if not bit_exact_rollback:
        violations.append("bit_exact_rollback is False")
    if delta_wikitext2_ppl > thr.max_delta_wikitext2_ppl:
        violations.append(
            f"delta_wikitext2_ppl {delta_wikitext2_ppl:+.4f} > +{thr.max_delta_wikitext2_ppl:.4f}"
        )
    if delta_gsm8k_acc < thr.min_delta_gsm8k_acc:
        violations.append(
            f"delta_gsm8k_acc {100.0 * delta_gsm8k_acc:+.2f}pp "
            f"< {100.0 * thr.min_delta_gsm8k_acc:+.2f}pp"
        )
    if delta_ifeval_pass_rate < thr.min_delta_ifeval_pass_rate:
        violations.append(
            f"delta_ifeval_pass_rate {100.0 * delta_ifeval_pass_rate:+.2f}pp "
            f"< {100.0 * thr.min_delta_ifeval_pass_rate:+.2f}pp"
        )
    if format_bleed_count > thr.max_format_bleed_count:
        violations.append(
            f"format_bleed_count {format_bleed_count} > {thr.max_format_bleed_count}"
        )

    status: Literal["CERTIFIED", "REJECTED"] = "CERTIFIED" if not violations else "REJECTED"
    return PatchCertificate(
        status=status,
        method=method,
        task=task,
        base_model_id=base_model_id,
        modified_param_pct=modified_param_pct,
        bit_exact_rollback=bit_exact_rollback,
        delta_wikitext2_ppl=delta_wikitext2_ppl,
        delta_gsm8k_acc=delta_gsm8k_acc,
        delta_ifeval_pass_rate=delta_ifeval_pass_rate,
        format_bleed_count=format_bleed_count,
        thresholds=thr,
        violations=violations,
        certified_at_utc=datetime.now(UTC).isoformat(),
    )


def save_certificate(cert: PatchCertificate, path: Path) -> Path:
    """Write machine-readable certificate.json to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(cert), indent=2) + "\n", encoding="utf-8")
    return path
