import pytest

from vedit import db


@pytest.fixture
def store(tmp_path, monkeypatch):
    """Point the store (and therefore the db) at a temp dir for each test."""
    monkeypatch.setenv("VEDIT_STORE", str(tmp_path))
    return tmp_path


@pytest.fixture
def conn(store):
    connection = db.connect()
    yield connection
    connection.close()
