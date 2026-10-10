"""Package checked Assignment 2 files without datasets, environments, or Git state."""

from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
FILES = ["README.md", "VALIDATION.md", "Dockerfile", "compose.yaml", ".gitignore", ".dockerignore",
         "requirements.txt", "requirements-torch.txt", "requirements-dev.txt", "submission_metadata.json",
         "output/pdf/Assignment2_Submission.pdf", "probability/verify.py"]
SCRIPTS = ["train_cnn.py", "evaluate_cnn.py", "verify_cnn_http.py", "verify_http.py",
           "build_assignment2.py", "package_assignment2.py"]
FOLDERS = ["app", "tests", "theory", "models", "examples"]
EVIDENCE = ["assignment2_validation.json", "assignment2_http_verification.json", "assignment2_tests.txt",
            "assignment2_requirements_resolved.txt", "assignment2_embedding_http_verification.json",
            "assignment2_embedding_apple.json", "assignment2_ci_job.txt",
            "assignment2_docker_verification.json", "assignment2_ci_verification.json",
            "assignment2_docker_tests.txt", "assignment2_docker_build.txt", "assignment2_runtime.json",
            "assignment2_pip_check.txt", "assignment2_container_state.json", "assignment2_container.txt",
            "assignment2_tested_source.json", "assignment2_local_docker_status.json",
            "assignment2_theory_verification.txt", "assignment1_theory_regression.txt",
            "assignment2_tests.xml"]


def main():
    paths = [ROOT / name for name in FILES] + [ROOT / "scripts" / name for name in SCRIPTS]
    for folder in FOLDERS:
        paths.extend(path for path in (ROOT / folder).rglob("*") if path.is_file()
                     and "__pycache__" not in path.parts and path.suffix not in {".pyc", ".tmp"})
    paths.extend(ROOT / "evidence" / name for name in EVIDENCE if (ROOT / "evidence" / name).is_file())
    paths.extend((ROOT / ".github/workflows").glob("*.yml"))
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    for required in ["models/cifar10_cnn.pt", "models/training_metrics.json", "examples/cifar10_test_0.png",
                     "theory/solutions.md", "evidence/assignment2_validation.json",
                     "evidence/assignment2_ci_verification.json", "evidence/assignment2_tested_source.json",
                     "evidence/assignment2_http_verification.json", "evidence/assignment2_docker_tests.txt"]:
        if ROOT / required not in paths:
            raise FileNotFoundError(required)
    metrics = json.loads((ROOT / "models/training_metrics.json").read_text())
    assert metrics["training"]["epochs_completed"] > 0
    assert metrics["test"]["samples"] == 10000
    assert metrics["checkpoint_sha256"] == sha256((ROOT / "models/cifar10_cnn.pt").read_bytes()).hexdigest()
    validation = json.loads((ROOT / "evidence/assignment2_validation.json").read_text())
    assert validation["docker_ci"]["conclusion"] == "success", "Successful Docker evidence is required."
    manifest = json.loads((ROOT / "evidence/assignment2_tested_source.json").read_text())
    target = ROOT / "output/Assignment2_Submission.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    paths = sorted(set(paths), key=lambda path: path.relative_to(ROOT).as_posix())
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
        for path in paths:
            relative = path.relative_to(ROOT).as_posix()
            content = path.read_bytes()
            if path.suffix in {".py", ".md", ".json", ".txt", ".yaml", ".yml", ".xml"} or path.name in {"Dockerfile", ".dockerignore", ".gitignore"}:
                content = content.replace(b"\r\n", b"\n")
            if relative in manifest["files_sha256"]:
                assert sha256(content).hexdigest() == manifest["files_sha256"][relative], relative
            archive.writestr("assignment2/" + relative, content)
    with ZipFile(target) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == len(paths)
        assert all(not any(part in name.split("/") for part in [".git", ".venv", "data", "__pycache__"])
                   for name in archive.namelist())
    checksum = sha256(target.read_bytes()).hexdigest()
    target.with_suffix(".zip.sha256").write_text(f"{checksum}  {target.name}\n")
    print(json.dumps({"path": str(target), "files": len(paths), "bytes": target.stat().st_size, "sha256": checksum}, indent=2))


if __name__ == "__main__":
    main()
