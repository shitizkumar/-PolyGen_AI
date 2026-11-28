import pytest

from backend import main
from backend.jobs import GenerationJobs


@pytest.fixture(autouse=True)
def isolated_queue(tmp_path_factory, monkeypatch):
    jobs = GenerationJobs(1, 4, 128, path=tmp_path_factory.mktemp("queue") / "jobs.sqlite3")
    monkeypatch.setattr(main, "generation_jobs", jobs)
    try:
        yield
    finally:
        jobs.stop()
