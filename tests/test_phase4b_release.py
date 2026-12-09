"""Phase 4B offline tests: CLI subcommands and programmatic paper assets integrity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from rg_osc import cli
from rg_osc.weights.editor import build_patch, compute_model_checksum
from rg_osc.weights.patch_format import save_patch


class _TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.up_proj = nn.Linear(8, 8, bias=False)


class _TinyLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mlp = _TinyMLP()


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_TinyLayer()])


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_cli_info_and_verify_rollback_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    torch.manual_seed(7)
    model = _TinyModel().to(dtype=torch.bfloat16)
    base_state = {k: v.clone() for k, v in model.state_dict().items()}
    base_hash = compute_model_checksum(model)

    layer0 = model.layers[0]
    assert isinstance(layer0, _TinyLayer)
    delta = torch.zeros_like(layer0.mlp.up_proj.weight, dtype=torch.float32)
    delta[0, :] = 0.05
    patch = build_patch(model, {"layers.0.mlp.up_proj.weight": delta}, base_model_id="dummy/tiny")
    pdir = tmp_path / "p1_dummy"
    save_patch(patch, pdir)
    (pdir / "certificate.json").write_text(
        json.dumps(
            {
                "status": "CERTIFIED",
                "delta_wikitext2_ppl": 0.12,
                "delta_gsm8k_acc": 0.0,
                "delta_ifeval_pass_rate": 0.0,
                "format_bleed_count": 0,
            }
        ),
        encoding="utf-8",
    )

    # 1. Test `rg-osc info <patch_dir> --json`
    rc = cli.main(["info", str(pdir), "--json"])
    assert rc == 0
    info_out = json.loads(capsys.readouterr().out)
    assert info_out["base_model_id"] == "dummy/tiny"
    assert info_out["base_hash"] == base_hash
    assert info_out["certificate"]["status"] == "CERTIFIED"

    # 2. Test `rg-osc verify-rollback` with monkeypatched loader
    def _fake_loader(_model_id: str, device: str = "auto") -> tuple[Any, Any]:
        m = _TinyModel().to(dtype=torch.bfloat16)
        m.load_state_dict(base_state)
        return m, None

    monkeypatch.setattr(cli, "load_model_and_tokenizer", _fake_loader)
    rc2 = cli.main(["verify-rollback", "--model", "dummy/tiny", "--patches", str(pdir)])
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "PASS" in out2
    assert base_hash in out2


def test_generated_paper_assets_match_locked_json_checksums() -> None:
    root = Path(__file__).resolve().parent.parent
    manifest_path = root / "paper" / "assets_manifest.json"
    assert manifest_path.exists(), "Run scripts/build_paper_assets.py first"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Verify every source JSON artifact matches its locked SHA-256
    for rel, expected_sha in manifest["source_json_sha256"].items():
        src_path = root / "artifacts" / rel
        assert src_path.exists(), f"Missing artifact {src_path}"
        assert _sha256(src_path) == expected_sha

    # Verify all 5 LaTeX tables and all 8 figure files (4 PDF + 4 PNG) exist and are non-empty
    assert len(manifest["generated_tables"]) == 5
    for fname, expected_sha in manifest["generated_tables"].items():
        tpath = root / "paper" / "tables" / fname
        assert tpath.exists() and tpath.stat().st_size > 200
        assert _sha256(tpath) == expected_sha

    assert len(manifest["generated_figures"]) == 8
    for fname, expected_sha in manifest["generated_figures"].items():
        fpath = root / "paper" / "figures" / fname
        assert fpath.exists() and fpath.stat().st_size > 5_000
        assert _sha256(fpath) == expected_sha

    # Verify paper/main.tex and paper/references.bib exist and reference all tables/figures
    main_tex = (root / "paper" / "main.tex").read_text(encoding="utf-8")
    assert (root / "paper" / "references.bib").exists()
    assert (root / "LICENSE").exists() and "Apache License" in (root / "LICENSE").read_text(
        encoding="utf-8"
    )
    for fname in manifest["generated_tables"]:
        assert f"tables/{fname}" in main_tex
    for stem in (
        "fig1_degradation_curves",
        "fig2_sparsity_frontier",
        "fig3_geometric_ablation",
        "fig4_surgical_uninstall",
    ):
        assert f"figures/{stem}.pdf" in main_tex


def test_paper_presubmission_audit_is_clean() -> None:
    import sys

    root = Path(__file__).resolve().parent.parent
    scripts_dir = str(root / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import audit_paper

    rep = audit_paper.audit_paper(root / "paper", compile_pdf=False)
    assert rep.missing_cites == []
    assert rep.unused_bibs == []
    assert rep.dangling_refs == []
    assert rep.missing_assets == []
    assert rep.table_warnings == []
    assert rep.bundle_path.exists() and rep.bundle_path.stat().st_size > 20_000
    assert rep.ok
