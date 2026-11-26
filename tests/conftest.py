import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from forgeai.cli import DEMOS  # noqa: E402
from forgeai.factory import run_factory  # noqa: E402


@pytest.fixture(scope="session")
def demo_results(tmp_path_factory):
    out = {}
    for key, (folder, brief) in DEMOS.items():
        out[key] = run_factory(brief, ROOT / "demos" / folder / "docs", tmp_path_factory.mktemp(key) / "run",
                               unattended=True, use_llm=False)
    return out
