"""Execute ``experiments.ipynb`` top to bottom on the GPU server, saving it after every cell.

Usage (from ``hw2/``)::

    python -m scripts.execute_notebook [--notebook experiments.ipynb] [--timeout 14400]

The kernel is the ``python3`` kernel of the interpreter that runs this script. The notebook
itself duplicates its log to ``logs/experiments.log``; this script logs cell progress.
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

logger = logging.getLogger("execute_notebook")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--notebook", default="experiments.ipynb")
    parser.add_argument("--timeout", type=int, default=4 * 3600, help="seconds per cell")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", force=True)
    # the kernel inherits the environment: make the project importable wherever the notebook lives
    root = str(Path(__file__).resolve().parents[1])
    os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (root, os.environ.get("PYTHONPATH")) if p)
    path = Path(args.notebook)
    nb = nbformat.read(path, as_version=4)
    n_cells = len(nb.cells)
    started = time.time()

    def on_cell_executed(cell: nbformat.NotebookNode, cell_index: int, execute_reply: dict) -> None:
        status = execute_reply.get("content", {}).get("status", "?")
        minutes = (time.time() - started) / 60
        logger.info("cell %d/%d done (%s), %.1f min elapsed", cell_index + 1, n_cells, status, minutes)
        nbformat.write(nb, path)

    client = NotebookClient(
        nb,
        timeout=args.timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(path.parent.resolve())}},
        on_cell_executed=on_cell_executed,
    )
    try:
        client.execute()
    finally:
        nbformat.write(nb, path)
    logger.info("notebook executed in %.1f min", (time.time() - started) / 60)


if __name__ == "__main__":
    main()
