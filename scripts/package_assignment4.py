"""Package the checked Assignment 4 files without datasets, environments, or Git state."""

from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
FILES = ["README.md", "README.assignment3.md", "README.assignment2.md", "README.assignment1.md",
         "VALIDATION.md", "VALIDATION.assignment3.md", "VALIDATION.assignment2.md", "VALIDATION.assignment1.md", "Dockerfile", "compose.yaml",
         ".gitignore", ".dockerignore", "requirements.txt", "requirements-torch.txt",
         "requirements-dev.txt", "submission_metadata.json", "output/pdf/Assignment4_Submission.pdf",
         "output/pdf/Assignment3_Submission.pdf",
         "probability/verify.py", "probability/solutions.md"]
SCRIPTS = ["train_diffusion.py", "evaluate_diffusion.py", "train_ebm.py", "evaluate_ebm.py",
           "verify_diffusion_ebm_http.py", "build_assignment4.py", "package_assignment4.py",
           "train_gan.py", "evaluate_gan.py", "verify_gan_http.py", "build_assignment3.py",
           "package_assignment3.py", "train_cnn.py", "evaluate_cnn.py", "verify_cnn_http.py",
           "verify_http.py"]
FOLDERS = ["app", "helper_lib", "tests", "theory", "models", "examples", ".github/workflows"]


def main():
    paths = [ROOT / name for name in FILES if (ROOT / name).is_file()]
    paths += [ROOT / "scripts" / name for name in SCRIPTS]
    for folder in FOLDERS:
        paths.extend(path for path in (ROOT / folder).rglob("*")
                     if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc")
    paths.extend(path for path in (ROOT / "evidence").glob("assignment[34]_*") if path.is_file())
    for required in ["app/main.py", "app/diffusion.py", "app/ebm.py", "helper_lib/model.py",
                     "models/cifar10_diffusion.pt", "models/diffusion_training_metrics.json",
                     "models/cifar10_ebm.pt", "models/ebm_training_metrics.json", "models/ebm_chain_bank.pt",
                     "models/mnist_gan.pt",
                     "Dockerfile", "README.md", "output/pdf/Assignment4_Submission.pdf"]:
        if ROOT / required not in paths:
            raise FileNotFoundError(required)
    for weights, metrics in [("cifar10_diffusion.pt", "diffusion_training_metrics.json"),
                             ("cifar10_ebm.pt", "ebm_training_metrics.json"),
                             ("mnist_gan.pt", "gan_training_metrics.json")]:
        metadata = json.loads((ROOT / "models" / metrics).read_text(encoding="utf-8"))
        assert metadata["checkpoint_sha256"] == sha256((ROOT / "models" / weights).read_bytes()).hexdigest()
    target = ROOT / "output/Assignment4_Submission.zip"
    paths = sorted(set(paths), key=lambda path: path.relative_to(ROOT).as_posix())
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
        for path in paths:
            relative = path.relative_to(ROOT).as_posix()
            content = path.read_bytes()
            if path.suffix in {".py", ".md", ".json", ".txt", ".yaml", ".yml"} or path.name in {"Dockerfile", ".dockerignore", ".gitignore"}:
                content = content.replace(b"\r\n", b"\n")  # Keep line endings Linux-friendly.
            archive.writestr("assignment4/" + relative, content)
    with ZipFile(target) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == len(paths)
        assert not any(part in name.split("/") for name in archive.namelist()
                       for part in [".git", ".venv", "data", "runs", "__pycache__"])
    print(json.dumps({"path": str(target), "files": len(paths), "bytes": target.stat().st_size,
                      "sha256": sha256(target.read_bytes()).hexdigest()}, indent=2))


if __name__ == "__main__":
    main()
