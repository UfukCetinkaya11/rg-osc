"""Automated LaTeX, citation, and Overleaf-bundle pre-submission audit for paper/."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BibEntry:
    key: str
    entry_type: str
    author: str
    title: str
    year: str
    venue: str


@dataclass(frozen=True)
class AuditReport:
    missing_cites: list[str]
    unused_bibs: list[str]
    dangling_refs: list[str]
    missing_assets: list[str]
    table_warnings: list[str]
    bib_entries: list[BibEntry]
    pdf_compiled: bool
    pdf_undefined_refs: bool
    bundle_path: Path

    @property
    def ok(self) -> bool:
        return not (
            self.missing_cites
            or self.unused_bibs
            or self.dangling_refs
            or self.missing_assets
            or self.table_warnings
            or self.pdf_undefined_refs
        )


def parse_bib_entries(bib_text: str) -> list[BibEntry]:
    entries: list[BibEntry] = []
    blocks = re.split(r"(?=@\w+\s*\{)", bib_text)
    for block in blocks:
        m = re.match(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", block)
        if not m:
            continue
        etype, key = m.group(1), m.group(2)

        def _field(name: str, text: str = block) -> str:
            fm = re.search(rf"\b{name}\s*=\s*\{{((?:[^{{}}]|\{{[^{{}}]*\}})*)\}}", text, re.I)
            if fm:
                return re.sub(r"\s+", " ", fm.group(1).strip())
            fm2 = re.search(rf"\b{name}\s*=\s*([A-Za-z0-9_.-]+)", text, re.I)
            return fm2.group(1).strip() if fm2 else ""

        venue = (
            _field("booktitle")
            or _field("journal")
            or _field("howpublished")
            or _field("url")
            or "N/A"
        )
        entries.append(
            BibEntry(
                key=key,
                entry_type=etype,
                author=_field("author") or "N/A",
                title=_field("title").replace("{", "").replace("}", "") or "N/A",
                year=_field("year") or "N/A",
                venue=venue,
            )
        )
    return entries


def _strip_tex_comments(text: str) -> str:
    return re.sub(r"(?<!\\)%.*$", "", text, flags=re.M)


def _check_table_escaping(table_path: Path) -> list[str]:
    warnings: list[str] = []
    raw = table_path.read_text(encoding="utf-8")
    for lineno, line in enumerate(raw.splitlines(), start=1):
        code = _strip_tex_comments(line)
        if re.search(r"\\(label|input|includegraphics|caption)\{", code):
            continue
        # Remove math mode ($...$) before checking for unescaped underscores
        no_math = re.sub(r"\$[^$]*\$", "", code)
        if re.search(r"(?<!\\)_", no_math):
            warnings.append(f"{table_path.name}:{lineno}: unescaped '_' outside math mode")
        if re.search(r"(?<!\\)%", no_math):
            warnings.append(f"{table_path.name}:{lineno}: unescaped '%' in table body")
    return warnings


def _build_overleaf_bundle(paper_dir: Path) -> Path:
    bundle = paper_dir / "overleaf_bundle.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in ("main.tex", "references.bib"):
            p = paper_dir / rel
            if p.exists():
                zf.write(p, arcname=rel)
        for tpath in sorted((paper_dir / "tables").glob("*.tex")):
            zf.write(tpath, arcname=f"tables/{tpath.name}")
        for fpath in sorted((paper_dir / "figures").glob("*.pdf")):
            zf.write(fpath, arcname=f"figures/{fpath.name}")
    return bundle


def _try_compile_pdf(paper_dir: Path) -> tuple[bool, bool]:
    pdflatex = shutil.which("pdflatex")
    bibtex = shutil.which("bibtex")
    if not pdflatex or not bibtex:
        return False, False
    cmd_pdf = [pdflatex, "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
    for step in (cmd_pdf, [bibtex, "main"], cmd_pdf, cmd_pdf):
        res = subprocess.run(step, cwd=paper_dir, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            return False, True
    log_text = (paper_dir / "main.log").read_text(encoding="utf-8", errors="ignore")
    undef = "There were undefined references" in log_text or "Citation `" in log_text
    return (paper_dir / "main.pdf").exists(), undef


def audit_paper(paper_dir: Path, *, compile_pdf: bool = True) -> AuditReport:
    main_tex = _strip_tex_comments((paper_dir / "main.tex").read_text(encoding="utf-8"))
    bib_entries = parse_bib_entries((paper_dir / "references.bib").read_text(encoding="utf-8"))
    bib_keys = {e.key for e in bib_entries}

    # Combine main.tex + included tables for label/ref/cite verification
    table_texts: list[str] = []
    table_warnings: list[str] = []
    for tpath in sorted((paper_dir / "tables").glob("*.tex")):
        table_texts.append(_strip_tex_comments(tpath.read_text(encoding="utf-8")))
        table_warnings.extend(_check_table_escaping(tpath))
    full_tex = "\n".join([main_tex, *table_texts])

    cited: set[str] = set()
    for m in re.finditer(r"\\cite[pt]?\{([^}]+)\}", full_tex):
        for k in m.group(1).split(","):
            if k.strip():
                cited.add(k.strip())

    labels = set(re.findall(r"\\label\{([^}]+)\}", full_tex))
    refs = set(re.findall(r"\\ref\{([^}]+)\}", full_tex))

    missing_assets: list[str] = []
    for pat in (r"\\input\{([^}]+)\}", r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}"):
        for rel in re.findall(pat, main_tex):
            if not (paper_dir / rel).exists():
                missing_assets.append(rel)

    bundle = _build_overleaf_bundle(paper_dir)
    pdf_ok, pdf_undef = _try_compile_pdf(paper_dir) if compile_pdf else (False, False)

    return AuditReport(
        missing_cites=sorted(cited - bib_keys),
        unused_bibs=sorted(bib_keys - cited),
        dangling_refs=sorted(refs - labels),
        missing_assets=sorted(missing_assets),
        table_warnings=table_warnings,
        bib_entries=bib_entries,
        pdf_compiled=pdf_ok,
        pdf_undefined_refs=pdf_undef,
        bundle_path=bundle,
    )


def main() -> int:
    p = argparse.ArgumentParser(description="Pre-submission LaTeX & citation audit")
    p.add_argument("--paper-dir", type=Path, default=Path("paper"))
    p.add_argument("--no-compile", action="store_true")
    args = p.parse_args()

    rep = audit_paper(args.paper_dir, compile_pdf=not args.no_compile)
    print("=== RG-OSC Pre-Submission Paper Audit ===")
    print(f"  Missing citations : {len(rep.missing_cites)} {rep.missing_cites}")
    print(f"  Unused .bib keys  : {len(rep.unused_bibs)} {rep.unused_bibs}")
    print(f"  Dangling \\ref     : {len(rep.dangling_refs)} {rep.dangling_refs}")
    print(f"  Missing assets    : {len(rep.missing_assets)} {rep.missing_assets}")
    print(f"  Table warnings    : {len(rep.table_warnings)} {rep.table_warnings}")
    pdflatex_bin = shutil.which("pdflatex")
    print(f"  Local PDF built   : {rep.pdf_compiled} (pdflatex on PATH: {pdflatex_bin})")
    print(f"  Overleaf bundle   : {rep.bundle_path} ({rep.bundle_path.stat().st_size:,} bytes)")
    print("\n=== Manual Citation Verification List ===")
    for idx, e in enumerate(rep.bib_entries, start=1):
        print(f"  {idx}. [{e.key}] ({e.year}) {e.author} — \"{e.title}\" | {e.venue}")
    return 0 if rep.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
