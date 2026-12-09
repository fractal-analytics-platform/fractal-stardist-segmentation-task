import subprocess
import sys
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path

import pytest

NUM_LOADS = 10


def fun(script_path: Path, ind: int):
    res = subprocess.run(
        [sys.executable, script_path.as_posix()],
        capture_output=True,
        encoding="utf-8",
    )
    return res


SCRIPT_RAW = """from fractal_stardist_segmentation_task.segmentation_utils import _loader_from_pretrained
from fractal_stardist_segmentation_task.segmentation_utils import StarDistModelPreset
load = _loader_from_pretrained(StarDistModelPreset.versatile_fluo_2d)
model = load()
print('OK.')
"""  # noqa: E501


SCRIPT_WITH_RETRY = """from fractal_stardist_segmentation_task.segmentation_utils import load_stardist_model
from fractal_stardist_segmentation_task.segmentation_utils import StarDistModelPreset
model = load_stardist_model(stardist_model=StarDistModelPreset.versatile_fluo_2d)
print('OK.')
"""  # noqa: E501

SCRIPTS = {
    "_loader_from_pretrained": SCRIPT_RAW,
    "load_stardist_model": SCRIPT_WITH_RETRY,
}


@pytest.mark.parametrize(
    "key",
    (
        pytest.param("_loader_from_pretrained", marks=pytest.mark.xfail),
        "load_stardist_model",
    ),
)
def test_model_loading(key: str, tmp_path: Path):
    script_path = tmp_path / "script.py"
    script_path.write_text(SCRIPTS[key])
    with ProcessPoolExecutor(max_workers=NUM_LOADS) as executor:
        futures: list[Future[subprocess.CompletedProcess]] = []
        for ind in range(NUM_LOADS):
            fut = executor.submit(fun, script_path, ind)
            futures.append(fut)
        fail = False
        for fut in futures:
            res = fut.result()
            if res.returncode == 0:
                print("OK")
            else:
                error = str(res.stderr)
                error_last_line = error.splitlines()[-1]
                print(f"FAIL, {error_last_line}")
                fail = True
    if fail:
        raise RuntimeError("Test failed.")
