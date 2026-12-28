import subprocess
import sys
from concurrent.futures import Future, ProcessPoolExecutor
from copy import copy
from pathlib import Path

import pytest

from fractal_stardist_segmentation_task.segmentation_utils import StarDistLoadingMode

_NUM_CONCURRENT_LOADS = 8
_RAW_SCRIPT = """
from fractal_stardist_segmentation_task.segmentation_utils import StarDistModelPreset
from fractal_stardist_segmentation_task.segmentation_utils import load_stardist_model

model = load_stardist_model(StarDistModelPreset.versatile_fluo_2d, loading_mode='LOADING_MODE')
print('OK.')
"""  # noqa: E501


def fun(script_path: Path):
    res = subprocess.run(
        [sys.executable, script_path.as_posix()],
        capture_output=True,
        encoding="utf-8",
    )
    return res


@pytest.mark.parametrize(
    "loading_mode",
    (
        pytest.param(
            StarDistLoadingMode.SIMPLE, marks=pytest.mark.xfail(reason="FIXME")
        ),
        StarDistLoadingMode.RETRY,
        StarDistLoadingMode.COPY,
    ),
)
def test_concurrent_loading(loading_mode: StarDistLoadingMode, tmp_path: Path):
    """
    Test running `_NUM_CONCURRENT_LOADS` concurrent loads of a stardist model,
    either via `_loader_from_pretrained` or through the `_load_with_retry`
    wrapper.
    """
    script_path = tmp_path / "script.py"
    script_content = copy(_RAW_SCRIPT).replace("LOADING_MODE", loading_mode)
    script_path.write_text(script_content)
    with ProcessPoolExecutor(max_workers=_NUM_CONCURRENT_LOADS) as executor:
        futures: list[Future[subprocess.CompletedProcess]] = []
        for _ in range(_NUM_CONCURRENT_LOADS):
            futures.append(executor.submit(fun, script_path))
        fail = False
        for future in futures:
            res = future.result()
            if res.returncode == 0 and "OK" in res.stdout:
                print("OK")
                print(res.stdout)
            else:
                error = str(res.stderr)
                error_last_line = error.splitlines()[-1]
                print(f"FAIL, {error_last_line}")
                fail = True
                raise RuntimeError(res.stderr + "\n\n" + res.stdout)
    if fail:
        raise RuntimeError("Test failed.")
