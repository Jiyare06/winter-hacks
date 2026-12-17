"""Assemble the AirLayer for `sam build`: infra/layers/air/python/{air, cpcb_aqi, hb_common.py}.

The air logic lives in backend/ and shared/ (also used by the container processor), so the zip Lambdas get the
same code through a Lambda layer instead of a copy. Pure stdlib Python, no dependencies to install.

    python infra/build_layer.py && cd infra && sam build && sam deploy
"""

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "infra" / "layers" / "air" / "python"
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "*.md")


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    shutil.copytree(ROOT / "backend" / "src" / "air", OUT / "air", ignore=IGNORE)
    shutil.copytree(ROOT / "shared" / "src" / "cpcb_aqi", OUT / "cpcb_aqi", ignore=IGNORE)
    shutil.copy2(ROOT / "infra" / "functions" / "common" / "hb_common.py", OUT / "hb_common.py")
    files = sum(1 for p in OUT.rglob("*") if p.is_file())
    print(f"AirLayer ready: {OUT.relative_to(ROOT)} ({files} files)")


if __name__ == "__main__":
    main()
