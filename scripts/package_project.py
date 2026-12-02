#!/usr/bin/env python3
"""Package source, synthetic inputs, docs, and measured results; omit private data."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT.parent / "output/CSCI596_CT_Repository_Aditya_Subramanian.zip")
    args = parser.parse_args()
    files = [ROOT / name for name in ("README.md", "LICENSE", "CITATION.cff", "pyproject.toml", "Makefile", ".gitignore",
                                      "requirements.txt", "requirements-optional.txt",
                                      "requirements-report.txt")]
    for folder, pattern in [("src", "*.py"), ("src", "*.cpp"),
                            ("tests", "*.py"), ("scripts", "*.py"),
                            ("docs", "*.md"), ("docs", "*.pdf"),
                            ("data/config", "*.json"),
                            ("data/generated", "*.npz"),
                            ("data/generated", "manifest.json"),
                            ("results", "*.csv"), ("results", "feasibility.json"),
                            ("results", "precision_pilot.json"),
                            ("results/figures", "*.png")]:
        files.extend((ROOT / folder).glob(pattern))
    files = sorted(set(files))
    for folder,extensions in [('src',{'.py','.cpp','.hpp','.cu'}),('tests',{'.py','.cpp'}),
                              ('scripts',{'.py'}),('docs',{'.md','.pdf','.svg','.png'}),
                              ('presentation',{'.md','.html','.pdf'}),('.github',{'.yml','.yaml'}),
                              ('results/final',{'.csv','.json','.txt'}),('data/generated',{'.json','.npz'})]:
        files.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix in extensions)
    files.extend(ROOT.glob('requirements*.txt'))
    files=sorted(set(files))
    if not any(p.suffix == ".pdf" for p in files):
        raise ValueError("Build the planning PDF before packaging")
    manifest = []
    for path in files:
        relative = path.relative_to(ROOT)
        if "private" in relative.parts or path.suffix.lower() in {".dcm", ".dicom"}:
            raise ValueError(f"Private input unexpectedly selected: {relative}")
        payload = path.read_bytes()
        manifest.append({"path": relative.as_posix(), "size_bytes": len(payload),
                         "sha256": hashlib.sha256(payload).hexdigest()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "w", ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, "parallel-ct/" + path.relative_to(ROOT).as_posix())
        archive.writestr("parallel-ct/PACKAGE_MANIFEST.json",
                         json.dumps({"contains_patient_images": False,
                                     "stage": "gpu_validated_v1.0.3",
                                     "files": manifest}, indent=2) + "\n")
    print(json.dumps({"output": str(args.output.resolve()), "files": len(files),
                      "size_bytes": args.output.stat().st_size,
                      "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()}, indent=2))


if __name__ == "__main__":
    main()
