"""Package source and the finished PDF, excluding environments and temporary files."""

from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
TOP_LEVEL = [
    "README.md", "Dockerfile", "compose.yaml", "requirements.txt",
    "requirements-dev.txt", ".dockerignore", ".gitignore",
    "submission_metadata.json", "VALIDATION.md",
]
FOLDERS = ["app", "tests", "probability", "scripts", "output/pdf", "evidence"]


def submission_files():
    files = [ROOT / name for name in TOP_LEVEL if (ROOT / name).is_file()]
    for folder in FOLDERS:
        directory = ROOT / folder
        if directory.exists():
            files.extend(p for p in directory.rglob("*") if p.is_file()
                         and "__pycache__" not in p.parts and p.suffix != ".pyc")
    return sorted(files, key=lambda p: p.relative_to(ROOT).as_posix())


def main():
    required = [ROOT / "app/main.py", ROOT / "Dockerfile", ROOT / "README.md",
                ROOT / "output/pdf/Assignment1_Submission.pdf"]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    target = ROOT / "output" / "Assignment1_Submission.zip"
    files = submission_files()
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, "assignment1/" + path.relative_to(ROOT).as_posix())
    with ZipFile(target) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == len(files)
    print(f"Created {target}")
    print(f"Files: {len(files)}; bytes: {target.stat().st_size}")
    print(f"SHA256: {sha256(target.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
