import pytest

from scripts import faceforensics_download_v4 as downloader


class FakeResponse:
    headers = {}

    def __init__(self, chunks):
        self.chunks = iter(chunks)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self, _size):
        return next(self.chunks, b"")


def _small_limits(monkeypatch, *, downloads=8, extracted=8, temp=8, total=16):
    monkeypatch.setattr(
        downloader,
        "DIRECTORY_LIMITS",
        {"downloads": downloads, "extracted": extracted, "temp": temp},
    )
    monkeypatch.setattr(downloader, "TOTAL_LIMIT_BYTES", total)


def test_metadata_bytes_count_toward_total_limit(tmp_path, monkeypatch):
    _small_limits(monkeypatch, total=5)
    root = tmp_path / "dataset"
    (root / "metadata").mkdir(parents=True)
    (root / "metadata" / "state.json").write_bytes(b"1234")

    budget = downloader.StorageBudget(root)

    with pytest.raises(RuntimeError, match="total quota"):
        budget.require_capacity("temp", 2)


def test_directory_quota_is_checked_before_writing(tmp_path, monkeypatch):
    _small_limits(monkeypatch, downloads=4)
    root = tmp_path / "dataset"
    (root / "downloads").mkdir(parents=True)
    (root / "downloads" / "existing.mp4").write_bytes(b"1234")
    budget = downloader.StorageBudget(root)

    with pytest.raises(RuntimeError, match="downloads/ quota exceeded"):
        budget.require_directory_capacity("downloads", 1)


def test_streaming_stops_at_temp_quota_and_removes_partial(tmp_path, monkeypatch):
    _small_limits(monkeypatch, temp=3)
    monkeypatch.setattr(downloader, "DOWNLOAD_CHUNK_BYTES", 2)
    monkeypatch.setattr(
        downloader.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: FakeResponse([b"12", b"34"]),
    )
    budget = downloader.StorageBudget(tmp_path / "dataset")
    target = budget.directories["downloads"] / "video.mp4"

    with pytest.raises(RuntimeError, match="temp/ quota exceeded"):
        downloader.download_file("https://example.invalid/video.mp4", target, budget)

    assert not target.exists()
    assert list(budget.directories["temp"].iterdir()) == []
    assert budget.used["temp"] == 0
    assert budget.total_used == 0


def test_completed_download_is_moved_from_temp_into_downloads(tmp_path, monkeypatch):
    _small_limits(monkeypatch)
    monkeypatch.setattr(
        downloader.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: FakeResponse([b"data"]),
    )
    budget = downloader.StorageBudget(tmp_path / "dataset")
    target = budget.directories["downloads"] / "video.mp4"

    downloader.download_file("https://example.invalid/video.mp4", target, budget)

    assert target.read_bytes() == b"data"
    assert list(budget.directories["temp"].iterdir()) == []
    assert budget.used["temp"] == 0
    assert budget.used["downloads"] == 4
    assert budget.total_used == 4


def test_streaming_total_quota_includes_metadata_and_cleans_partial(
    tmp_path, monkeypatch
):
    _small_limits(monkeypatch, total=5)
    monkeypatch.setattr(
        downloader.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: FakeResponse([b"123"]),
    )
    root = tmp_path / "dataset"
    (root / "metadata").mkdir(parents=True)
    (root / "metadata" / "state.json").write_bytes(b"1234")
    budget = downloader.StorageBudget(root)
    target = budget.directories["downloads"] / "video.mp4"

    with pytest.raises(RuntimeError, match="total quota"):
        downloader.download_file("https://example.invalid/video.mp4", target, budget)

    assert not target.exists()
    assert list(budget.directories["temp"].iterdir()) == []
    assert budget.total_used == 4


@pytest.mark.parametrize(
    "filename", ["../outside.mp4", "nested\\video.mp4", "/absolute.mp4"]
)
def test_remote_filelist_paths_cannot_escape_download_directory(tmp_path, filename):
    with pytest.raises(ValueError, match="Unsafe filename"):
        downloader._safe_destination(tmp_path, filename)
