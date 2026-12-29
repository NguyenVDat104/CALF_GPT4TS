import sys
import os

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


import shutil
import pytest
import server


@pytest.fixture(autouse=True)
def isolated_data(tmp_path, monkeypatch):
    folder = tmp_path / "custom"
    folder.mkdir()
    shutil.copyfile(
        server.CUSTOM_DATASETS_DIR / server.DEFAULT, folder / server.DEFAULT
    )
    monkeypatch.setattr(server, "CUSTOM_DATASETS_DIR", folder)
