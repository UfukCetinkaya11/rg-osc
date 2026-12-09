"""Build all publication figures and LaTeX tables directly from locked JSON artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from rg_osc.paper.figures import write_all_figures
from rg_osc.paper.tables import write_all_tables

REQUIRED_JSONS = (
    "phase2/phase2_scorecard.json",
    "phase2_1/phase2_1_scorecard.json",
    "phase2_2/phase2_2_scorecard.json",
    "phase3a/phase3a_scorecard.json",
    "phase3b/phase3b_scorecard.json",
    "phase4a/phase4a_ablations_scorecard.json",
    "phase4a/cross_arch/phase4a_cross_arch_scorecard.json",
    "phase4a/p5_gsm8k_diagnostic.json",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def build_assets(artifacts_dir: Path, paper_dir: Path) -> dict[str, Any]:
    """Parse locked JSON artifacts and generate paper/figures/* and paper/tables/*."""
    source_hashes: dict[str, str] = {}
    loaded: dict[str, dict[str, Any]] = {}
    for rel in REQUIRED_JSONS:
        p = artifacts_dir / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing locked artifact JSON: {p}")
        source_hashes[rel] = _sha256_file(p)
        loaded[rel] = _load_json(p)

    p21 = loaded["phase2_1/phase2_1_scorecard.json"]
    p3b = loaded["phase3b/phase3b_scorecard.json"]
    p4a = loaded["phase4a/phase4a_ablations_scorecard.json"]
    cross = loaded["phase4a/cross_arch/phase4a_cross_arch_scorecard.json"]
    diag = loaded["phase4a/p5_gsm8k_diagnostic.json"]

    table_paths = write_all_tables(
        paper_dir / "tables", p21=p21, p3b=p3b, p4a=p4a, cross=cross, diag=diag
    )
    figure_paths = write_all_figures(
        paper_dir / "figures", p21=p21, p3b=p3b, p4a=p4a, cross=cross
    )

    manifest: dict[str, Any] = {
        "source_json_sha256": source_hashes,
        "generated_tables": {p.name: _sha256_file(p) for p in table_paths},
        "generated_figures": {p.name: _sha256_file(p) for p in figure_paths},
    }
    (paper_dir / "assets_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build publication figures & LaTeX tables")
    p.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    p.add_argument("--paper-dir", type=Path, default=Path("paper"))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    manifest = build_assets(args.artifacts_dir, args.paper_dir)
    t_dir = args.paper_dir / "tables"
    f_dir = args.paper_dir / "figures"
    print(f"Generated {len(manifest['generated_tables'])} LaTeX tables in {t_dir}:")
    for name in sorted(manifest["generated_tables"]):
        print(f"  - {name}")
    print(f"Generated {len(manifest['generated_figures'])} figure files in {f_dir}:")
    for name in sorted(manifest["generated_figures"]):
        print(f"  - {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
