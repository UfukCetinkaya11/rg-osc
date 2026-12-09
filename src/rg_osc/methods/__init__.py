"""Weight-space editing methods for RG-OSC."""

from rg_osc.methods.wsp import (
    AlphaSweepEntry,
    WSPConfig,
    WSPDiagnostics,
    build_wsp_patch,
    build_wsp_patch_from_directions,
    compute_repetition_direction,
    compute_wsp_down_proj_delta,
    detect_token_loop_spans,
)

__all__ = [
    "AlphaSweepEntry",
    "WSPConfig",
    "WSPDiagnostics",
    "build_wsp_patch",
    "build_wsp_patch_from_directions",
    "compute_repetition_direction",
    "compute_wsp_down_proj_delta",
    "detect_token_loop_spans",
]
