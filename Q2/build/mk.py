"""Build a .ipynb from a list of cells. Usage: from mk import nb, md, code; nb(path, [md(...), code(...)])"""
import json, ast, sys

def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}

def nb(path, cells):
    # compile-check every code cell (skip IPython magics / shell lines)
    for i, c in enumerate(cells):
        if c["cell_type"] == "code":
            src = "\n".join(l for l in c["source"].splitlines() if not l.lstrip().startswith(("!", "%")))
            try:
                ast.parse(src)
            except SyntaxError as e:
                print(f"SYNTAX ERROR in {path} cell {i}: {e}\n{src}")
                sys.exit(1)
    doc = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "colab": {"provenance": [], "gpuType": "T4"},
            "accelerator": "GPU",
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    json.dump(doc, open(path, "w"), indent=1, ensure_ascii=False)
    n_code = sum(c["cell_type"] == "code" for c in cells)
    print(f"wrote {path}: {len(cells)} cells ({n_code} code)")
