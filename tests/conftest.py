"""Shared test setup: no test may query the real GPU.

A VRAM override now asks nvidia-smi for the compute capability, so results would
otherwise depend on the GPU in the machine that runs the tests.
"""

import subprocess

_real_run = subprocess.run


def _run_without_nvidia_smi(cmd, *args, **kwargs):
    if isinstance(cmd, (list, tuple)) and cmd and cmd[0] == "nvidia-smi":
        raise FileNotFoundError("nvidia-smi is disabled in tests")
    return _real_run(cmd, *args, **kwargs)


# Set at import, because some test modules build plans while pytest collects them.
subprocess.run = _run_without_nvidia_smi
