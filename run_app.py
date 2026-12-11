"""
Unified launcher for NeuroLens AI (ConvNeXt-Tiny Backend + Multi-Plane XAI + 3D Next.js Frontend).
Serves both the API and the exported static frontend on http://127.0.0.1:8000.
"""

import os
import sys
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT / "frontendd"
FRONTEND_OUT = FRONTEND_DIR / "out"


def ensure_frontend_built():
    if FRONTEND_OUT.exists() and (FRONTEND_OUT / "index.html").exists():
        return
    print("Building Next.js frontend into frontendd/out ...")
    npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
    if not (FRONTEND_DIR / "node_modules").exists():
        subprocess.run([npm_cmd, "install"], cwd=str(FRONTEND_DIR), check=True)
    subprocess.run([npm_cmd, "run", "build"], cwd=str(FRONTEND_DIR), check=True)


def main():
    ensure_frontend_built()
    import uvicorn

    print("Starting NeuroLens AI at http://127.0.0.1:8000 ...")
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    main()
