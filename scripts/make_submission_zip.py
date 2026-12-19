"""Create and extract-verify the requested submission ZIP."""
import json
import re
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 200_000_000
NAME = "Hanan_Anas_Noor.zip"
INCLUDED_DIRS = ("src", "scripts", "notebooks", "docs/report", "results", "features", "slides",
                 "data/processed/images")
INCLUDED_FILES = ("README.md", "group_members.txt", "DATASET_SOURCE.txt", "requirements.txt", "docs/demo_script.md",
                  "data/processed/subset.parquet", "data/processed/splits.json")
EXCLUDED = {".venv", "__pycache__", ".ipynb_checkpoints", ".git", "AGENTS.md"}


def source_files():
    files = {ROOT / name for name in INCLUDED_FILES}
    for name in INCLUDED_DIRS:
        files.update(p for p in (ROOT / name).rglob("*")
                     if p.is_file() and not p.is_symlink()
                     and not EXCLUDED.intersection(p.relative_to(ROOT).parts)
                     and p.suffix not in {".tmp", ".lock", ".pyc"} and p.name != ".gitkeep")
    return sorted(files)


def write_zip(path, files):
    with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=5) as archive:
        for source in files:
            archive.write(source, source.relative_to(ROOT).as_posix())


def extract_verify(path, output):
    with ZipFile(path) as archive:
        entries = archive.namelist()
        assert len(entries) == len(set(entries))
        if archive.testzip() is not None:
            raise ValueError("Archive CRC verification failed.")
        for name in entries:
            parts = PurePosixPath(name)
            if parts.is_absolute() or ".." in parts.parts or EXCLUDED.intersection(parts.parts):
                raise ValueError(f"Unexpected archive member {name}")
        with TemporaryDirectory(prefix="submission-check-", dir=output) as folder:
            archive.extractall(folder)
            extracted = Path(folder)
            readme = (extracted / "README.md").read_text(encoding="utf-8")
            links = re.findall(r"\]\(([^\s)]+)\)", readme)
            local = [link.split("#", 1)[0] for link in links if "://" not in link]
            commands = re.findall(r"`python ([\w/.-]+\.py)`", readme)
            required = [*INCLUDED_FILES, *local, *commands,
                        "features/labels.npy", "features/extraction_times.json",
                        "results/predictions/early_all_test_proba.npy",
                        "results/tables/final_comparison.csv",
                        "slides/DS311_Multimodal_Project.pptx",
                        "docs/report/DS311_Multimodal_Project_Report.docx"]
            for name in required:
                if name and not (extracted / name).is_file():
                    raise FileNotFoundError(f"Missing README or required path: {name}")
            notebooks = list((extracted / "notebooks").glob("*.ipynb"))
            if len(notebooks) != 6:
                raise ValueError(f"Expected six notebooks, got {len(notebooks)}.")
            images = list((extracted / "data" / "processed" / "images").glob("*.jpg"))
            splits = json.loads((extracted / "data" / "processed" / "splits.json").read_text(encoding="utf-8"))
            if images and len(images) != sum(map(len, splits.values())):
                raise ValueError("The archive contains an incomplete processed image set.")
        return entries


def build():
    output = ROOT / "dist"
    output.mkdir(exist_ok=True)
    target = output / NAME
    trial = output / f"{NAME}.tmp"
    files = source_files()
    try:
        write_zip(trial, files)
        if trial.stat().st_size > LIMIT:
            files = [p for p in files if not p.is_relative_to(ROOT / "results" / "models")]
            print("Omitting fitted models to meet the size limit.")
            write_zip(trial, files)
        if trial.stat().st_size > LIMIT:
            files = [p for p in files if not p.is_relative_to(ROOT / "data" / "processed" / "images")]
            print("Omitting processed JPEGs to meet the size limit; notebook 01 can regenerate them.")
            write_zip(trial, files)
        if trial.stat().st_size > LIMIT:
            raise ValueError(f"Required submission is {trial.stat().st_size:,} bytes, over the limit.")
        entries = extract_verify(trial, output)
        trial.replace(target)
    finally:
        trial.unlink(missing_ok=True)
    print(f"{target} — {target.stat().st_size:,} bytes ({target.stat().st_size / 1e6:.2f} MB)")
    print(f"Verified extraction and README paths. {len(entries):,} files:")
    print("\n".join(entries))
    return target


if __name__ == "__main__":
    build()
