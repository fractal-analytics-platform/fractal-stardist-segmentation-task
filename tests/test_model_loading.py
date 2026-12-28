import subprocess
import sys
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path

import pytest

_NUM_CONCURRENT_LOADS = 10

_SCRIPT_NO_RETRY = """
from fractal_stardist_segmentation_task.segmentation_utils import StarDistModelPreset
from fractal_stardist_segmentation_task.segmentation_utils import _loader_from_pretrained

loader = _loader_from_pretrained(StarDistModelPreset.versatile_fluo_2d)
model = loader()
print('OK.')
"""  # noqa: E501

_SCRIPT_WITH_RETRY = """
from fractal_stardist_segmentation_task.segmentation_utils import StarDistModelPreset
from fractal_stardist_segmentation_task.segmentation_utils import _loader_from_pretrained
from fractal_stardist_segmentation_task.segmentation_utils import _load_with_retry

loader = _loader_from_pretrained(StarDistModelPreset.versatile_fluo_2d)
model = _load_with_retry(loader, description="test")
print('OK.')
"""  # noqa: E501

_SCRIPTS = {
    "no_retry": _SCRIPT_NO_RETRY,
    "with_retry": _SCRIPT_WITH_RETRY,
}


def fun(script_path: Path):
    res = subprocess.run(
        [sys.executable, script_path.as_posix()],
        capture_output=True,
        encoding="utf-8",
    )
    return res


@pytest.mark.parametrize("test_case", list(_SCRIPTS.keys()))
def test_concurrent_loading(test_case: str, tmp_path: Path):
    """
    Test running `_NUM_CONCURRENT_LOADS` concurrent loads of a stardist model,
    either via `_loader_from_pretrained` or through the `_load_with_retry`
    wrapper.
    """
    script_path = tmp_path / "script.py"
    script_path.write_text(_SCRIPTS[test_case])
    with ProcessPoolExecutor(max_workers=_NUM_CONCURRENT_LOADS) as executor:
        futures: list[Future[subprocess.CompletedProcess]] = []
        for _ in range(_NUM_CONCURRENT_LOADS):
            futures.append(executor.submit(fun, script_path))
        fail = False
        for future in futures:
            res = future.result()
            if res.returncode == 0 and "OK" in res.stdout:
                print("OK")
            else:
                error = str(res.stderr)
                error_last_line = error.splitlines()[-1]
                print(f"FAIL, {error_last_line}")
                fail = True
    if fail:
        raise RuntimeError("Test failed.")
