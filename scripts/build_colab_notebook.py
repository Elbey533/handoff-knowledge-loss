"""Write notebooks/colab_run_all.ipynb.  The notebook contains the repository as a zip archive, so
one file is enough to run everything on Colab.

    python scripts/build_colab_notebook.py
"""
from __future__ import annotations

import base64
import io
import json
import textwrap
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ("src", "scripts", "tests", "configs")
TOP_LEVEL = ("requirements.txt", "pytest.ini", "README.md", "LICENSE")


def archive() -> str:
    buffer = io.BytesIO()
    files = [p for d in INCLUDE for p in sorted((ROOT / d).rglob("*")) 
             if p.is_file() and "__pycache__" not in p.parts and p.name != "build_paper.py"]
    files += [ROOT / f for f in TOP_LEVEL if (ROOT / f).exists()]
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in files:
            info = zipfile.ZipInfo(p.relative_to(ROOT).as_posix(), date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, p.read_bytes().replace(b"\r\n", b"\n"))
    return "\n".join(textwrap.wrap(base64.b64encode(buffer.getvalue()).decode(), 120))


INTRO = """# Handoff Knowledge Loss: tam təcrübə (bir kliklə)

1. Yuxarı menyu: **Runtime → Change runtime type → T4 GPU → Save**
2. **Runtime → Run all**
3. Bu pəncərəni bağlamayın. Sonda `results_bundle.zip` avtomatik yüklənir.

Bütün rəqəmlər bu sessiyada modellərin real cavablarından hesablanır."""

SETUP = '''#@title 1. GPU yoxlaması və quraşdırma
import base64, io, os, subprocess, sys, time, zipfile
import torch

assert torch.cuda.is_available(), "GPU yoxdur! Runtime -> Change runtime type -> T4 GPU seçin, sonra yenidən Run all."
print("GPU:", torch.cuda.get_device_name(0))

REPO = "/content/handoff-knowledge-loss"
CONFIG = "fast_final"
ARCHIVE = """
%s
"""
os.makedirs(REPO, exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(ARCHIVE))).extractall(REPO)
os.chdir(REPO)


def run(*args):
    """Əmri işə salır, çıxışını göstərir və xəta olarsa notebook-u dayandırır."""
    start = time.time()
    env = dict(os.environ, PYTHONUNBUFFERED="1", HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false")
    p = subprocess.Popen([sys.executable, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    for line in p.stdout:
        print(line, end="")
    if p.wait():
        raise RuntimeError("Xəta baş verdi. Yuxarıdakı mesajın şəklini və ya mətnini göndərin.")
    print(f"--- hazırdır ({(time.time() - start) / 60:.1f} dəq)")


run("-m", "pip", "install", "-q", "transformers==5.27.1", "accelerate>=1.16", "PyYAML", "pytest")'''

CELLS = [
    ("#@title 2. Kodun qısa yoxlanması\n"
     'run("-m", "pytest", "-q", "tests/test_agents.py", "tests/test_metrics.py")'),
    ("#@title 3. Təcrübə: real modellərlə bütün zəncirlər\n"
     "# Yarımçıq qalsa, bu xananı yenidən işə salın: qaldığı yerdən davam edir.\n"
     'run("scripts/run_experiments.py", "--config", f"configs/{CONFIG}.yaml")'),
    ("#@title 4. CSV cədvəlləri\n"
     'run("scripts/export_results_csv.py", "--run", CONFIG)'),
    ("#@title 5. PyTorch decay modelləri\n"
     'run("scripts/fit_decay_models.py", "--run", CONFIG)'),
    ("#@title 6. Fiqurlar\n"
     'run("src/visualization/make_paper_figures.py", "--run", CONFIG)\n'
     "from IPython.display import Image, display\n"
     'for name in ("retention_by_category", "protocol_comparison", "decay_curves"):\n'
     '    display(Image(f"results/{CONFIG}/figures/{name}.png", width=800))'),
    ("#@title 7. results_bundle.zip\n"
     "from pathlib import Path\n"
     'target, root = Path("/content/results_bundle.zip"), Path("results") / CONFIG\n'
     'with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:\n'
     '    for p in sorted(root.rglob("*")):\n'
     '        if p.is_file() and "cache" not in p.relative_to(root).parts:\n'
     '            z.write(p, Path("results") / CONFIG / p.relative_to(root))\n'
     '    z.write(f"configs/{CONFIG}.yaml")\n'
     'print(f"{target}: {target.stat().st_size / 1e6:.1f} MB")\n'
     "from google.colab import files\n"
     "files.download(str(target))\n"
     'print("Yüklənmə başlamasa: sol paneldə qovluq işarəsi -> results_bundle.zip -> Download")'),
]


def main() -> None:
    def code(i: int, text: str) -> dict:
        return {"cell_type": "code", "id": f"cell{i}", "execution_count": None, "outputs": [],
                "metadata": {"cellView": "form"}, "source": text.splitlines(keepends=True)}
    cells = [{"cell_type": "markdown", "id": "intro", "metadata": {}, "source": INTRO.splitlines(keepends=True)}]
    cells += [code(i, text) for i, text in enumerate([SETUP % archive(), *CELLS], 1)]
    notebook = {"nbformat": 4, "nbformat_minor": 5, "cells": cells, "metadata": {
        "accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []}, "language_info": {"name": "python"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"}}}
    target = ROOT / "notebooks" / "colab_run_all.ipynb"
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"{target} ({target.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
