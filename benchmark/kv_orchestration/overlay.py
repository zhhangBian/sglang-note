"""Build private AIPerf instrumentation; no changes to the installed venv."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from agentx_lifecycle import install

ROOT = Path(__file__).resolve().parent


def create(dest, python_bin=sys.executable):
    probe = "from importlib.util import find_spec; print(find_spec('aiperf').submodule_search_locations[0])"
    src = Path(subprocess.check_output([python_bin, "-c", probe], text=True).strip())
    dst = dest / "aiperf"
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
    worker = dst / "workers/worker.py"
    worker_src = worker.read_text()
    if (
        "self._dataset_catch_up = DatasetConfigCatchUp(" not in worker_src
        and "_retry_group_dataset_state_until_ready" not in worker_src
    ):
        patch_file = ROOT / "worker-readiness.patch"
        if not patch_file.is_file():
            raise RuntimeError(
                "Installed AIPerf lacks worker dataset-readiness recovery; "
                "install a current SemiAnalysisAI/agentx-harness build."
            )
        subprocess.run(
            [
                "patch",
                "--batch",
                "--forward",
                "-F0",
                str(worker),
                "-i",
                str(patch_file),
            ],
            check=True,
        )
    install(src / "workers/inference_client.py", dst / "workers/inference_client.py")

    def replace(rel, before, after):
        p = dst / rel
        s = p.read_text()
        if s.count(before) != 1:
            raise ValueError(f"Unexpected AIPerf source: {rel}")
        p.write_text(s.replace(before, after))

    # The stock snapshot primer requests just one token. Preserve its real turn.
    replace(
        "timing/strategies/agentic_replay.py",
        "_WARMUP_MAX_TOKENS = 1",
        "_WARMUP_MAX_TOKENS = None",
    )
    replace(
        "timing/strategies/cache_bust.py",
        'unique_str = f"{benchmark_id}:',
        'unique_str = f"linker-tp2-v1:',
    )
    for line, name in [
        ("self.started_at_perf_ns = perf_ns", "phase_start"),
        ("self.sending_complete_at_ns = time.time_ns()", "phase_send_complete"),
        ("self.grace_period_triggered = True", "phase_complete"),
    ]:
        replace(
            "timing/phase/lifecycle.py",
            line,
            line
            + f'\n        from agentx_lifecycle import observe_phase\n        observe_phase("{name}", self._config, self)',
        )
    shutil.copy2(ROOT / "agentx_lifecycle.py", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--python-bin", default=sys.executable)
    args = parser.parse_args()
    create(args.dest, args.python_bin)
