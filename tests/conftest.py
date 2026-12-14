import os

import pytest


@pytest.fixture(autouse=True, scope="session")
def smoke_env(tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    data = tmp_path_factory.mktemp("data")
    os.environ.update(DGB_OUT_DIR=str(out), DGB_DATA_DIR=str(data), DGB_WORKERS="1", DGB_DISABLE_TABICL="1", DGB_DISABLE_TABPFN="1", DGB_OFFLINE="1")
    from dgbench import config

    config.export_env(config.load("smoke"))
    yield
