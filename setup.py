from pathlib import Path

import setuptools

root = Path(__file__).parent

setuptools.setup(
    name="aelim",
    version="0.1.0",
    description="Alpha Elimination for sparse matrix factorization",
    long_description=(root / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    url="https://github.com/misterpawan/alphaEliminationPaper",
    packages=setuptools.find_packages(include=["aelim", "aelim.*"]),
    python_requires=">=3.11",
    install_requires=(root / "requirements.txt").read_text().splitlines(),
)
