"""Execute a Jupyter notebook (.ipynb) in-place using jupyter_client & ipykernel.

Captures stdout/stderr streams, rich display outputs (PNG plots, HTML tables),
and execute_result payloads into the notebook JSON, failing loudly on any cell error.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

from jupyter_client import KernelManager


def execute_notebook(notebook_path: Path, timeout_per_cell: int = 600) -> None:
    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="f1_nb_exec_", ignore_cleanup_errors=True) as tmp_dir:
        tmp_path = Path(tmp_dir)
        env = os.environ.copy()
        env["IPYTHONDIR"] = str(tmp_path / "ipython")
        env["JUPYTER_RUNTIME_DIR"] = str(tmp_path / "jupyter_runtime")
        env["JUPYTER_CONFIG_DIR"] = str(tmp_path / "jupyter_config")
        env["MPLCONFIGDIR"] = str(tmp_path / "mplconfig")
        for sub in ("ipython", "jupyter_runtime", "jupyter_config", "mplconfig"):
            (tmp_path / sub).mkdir(parents=True, exist_ok=True)

        os.environ["JUPYTER_RUNTIME_DIR"] = env["JUPYTER_RUNTIME_DIR"]
        km = KernelManager(kernel_name="python3")
        # Ensure we always launch the current venv's Python ipykernel cleanly
        km.kernel_cmd = [
            sys.executable,
            "-m",
            "ipykernel_launcher",
            "--HistoryManager.enabled=False",
            "-f",
            "{connection_file}",
        ]
        km.start_kernel(cwd=str(notebook_path.parent), env=env)
        kc = km.client()
        kc.start_channels()
        kc.wait_for_ready(timeout=60)

        try:
            # Enable matplotlib inline backend cleanly before running user cells
            setup_id = kc.execute(
                "%matplotlib inline\nimport matplotlib; matplotlib.rcParams['figure.dpi'] = 120",
                store_history=False,
            )
            while True:
                msg = kc.get_iopub_msg(timeout=30)
                if msg["parent_header"].get("msg_id") == setup_id and msg["msg_type"] == "status":
                    if msg["content"].get("execution_state") == "idle":
                        break

            exec_count = 0
            for idx, cell in enumerate(nb.get("cells", [])):
                if cell.get("cell_type") != "code":
                    continue

                source = "".join(cell.get("source", []))
                if not source.strip():
                    cell["execution_count"] = None
                    cell["outputs"] = []
                    continue

                exec_count += 1
                t0 = time.perf_counter()
                msg_id = kc.execute(source, store_history=True)
                outputs: list[dict] = []
                cell_error: str | None = None

                while True:
                    msg = kc.get_iopub_msg(timeout=timeout_per_cell)
                    if msg["parent_header"].get("msg_id") != msg_id:
                        continue
                    mtype = msg["msg_type"]
                    content = msg["content"]

                    if mtype == "stream":
                        outputs.append(
                            {
                                "output_type": "stream",
                                "name": content["name"],
                                "text": content["text"].splitlines(keepends=True),
                            }
                        )
                    elif mtype == "display_data":
                        outputs.append(
                            {
                                "output_type": "display_data",
                                "data": content["data"],
                                "metadata": content.get("metadata", {}),
                            }
                        )
                    elif mtype == "execute_result":
                        outputs.append(
                            {
                                "output_type": "execute_result",
                                "execution_count": exec_count,
                                "data": content["data"],
                                "metadata": content.get("metadata", {}),
                            }
                        )
                    elif mtype == "error":
                        outputs.append(
                            {
                                "output_type": "error",
                                "ename": content["ename"],
                                "evalue": content["evalue"],
                                "traceback": content["traceback"],
                            }
                        )
                        cell_error = f"{content['ename']}: {content['evalue']}"
                    elif mtype == "status" and content.get("execution_state") == "idle":
                        break

                cell["execution_count"] = exec_count
                cell["outputs"] = outputs
                dt = time.perf_counter() - t0
                print(
                    f"[{notebook_path.name}] Cell {idx:02d} (exec #{exec_count:02d}) finished in {dt:.1f}s ({len(outputs)} outputs)"
                )

                if cell_error is not None:
                    notebook_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
                    raise RuntimeError(f"Error in {notebook_path.name} cell {idx}: {cell_error}")

            notebook_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"Successfully executed and saved: {notebook_path}")
        finally:
            kc.stop_channels()
            km.shutdown_kernel(now=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute Jupyter notebooks in-place using current Python venv.")
    parser.add_argument("notebooks", nargs="+", type=Path, help="Path(s) to .ipynb files to execute.")
    parser.add_argument("--timeout", type=int, default=600, help="Per-cell timeout in seconds.")
    args = parser.parse_args()
    for nb_path in args.notebooks:
        execute_notebook(nb_path.resolve(), timeout_per_cell=args.timeout)


if __name__ == "__main__":
    main()
