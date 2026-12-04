"""Verify the local FinRisk AI CPU development environment."""

import argparse
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
import struct
import subprocess
import sys


PACKAGES = {
    "torch": "torch",
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "scikit-learn": "sklearn",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "jupyter": "jupyter",
    "pytest": "pytest",
    "tqdm": "tqdm",
}


def check_torch(torch):
    cuda_available = torch.cuda.is_available()
    print(f"CUDA build: {torch.version.cuda!r}; available: {cuda_available}")
    if torch.version.cuda is not None or cuda_available or torch.version.hip is not None:
        raise RuntimeError("The local environment requires a CPU-only PyTorch build.")

    matrix = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="cpu")
    torch.testing.assert_close(
        matrix @ matrix, torch.tensor([[7.0, 10.0], [15.0, 22.0]], device="cpu")
    )

    model = torch.nn.Linear(2, 1, bias=False, device="cpu")
    with torch.no_grad():
        model.weight.fill_(1.0)
    features = torch.tensor([[2.0, 3.0]], device="cpu", requires_grad=True)
    prediction = model(features)
    torch.testing.assert_close(prediction, torch.tensor([[5.0]], device="cpu"))
    prediction.sum().backward()
    torch.testing.assert_close(model.weight.grad, torch.tensor([[2.0, 3.0]], device="cpu"))
    torch.testing.assert_close(features.grad, torch.ones_like(features))
    print("PyTorch CPU tensor, forward, and backward checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_git = Path(__file__).resolve().parents[1] / ".tools" / "git" / "cmd" / "git.exe"
    parser.add_argument("--git", default=str(default_git) if default_git.is_file() else "git")
    args = parser.parse_args()

    bits = struct.calcsize("P") * 8
    print(f"Python {sys.version.split()[0]} ({bits}-bit) | {sys.executable}")
    if sys.version_info[:2] != (3, 13) or bits != 64 or sys.prefix == sys.base_prefix:
        raise RuntimeError("Run this check using the Python 3.13 x64 virtual environment.")

    subprocess.run([args.git, "--version"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    for distribution, module in PACKAGES.items():
        import_module(module)
        print(f"{distribution}=={version(distribution)}")
    check_torch(sys.modules["torch"])


if __name__ == "__main__":
    main()
