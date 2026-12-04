"""Shared integrity checks and mirror fallback for catalogued wheels."""
import hashlib
from pathlib import Path
import threading

from backend.utils.hf_download import download_url_with_fallback
from tools.network_mirror import invalidate_hf_cache, wheel_download_urls


def verified_wheel(path: Path, entry: dict) -> bool:
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == entry["sha256"]


def fetch_wheel(entry: dict, dest: Path, emit, *, detailed_progress: bool) -> Path:
    urls = wheel_download_urls(entry)
    progress: dict = {}
    lock = threading.Lock()
    if not detailed_progress:
        emit(stage="downloading", message=entry["name"])

    def on_log(message: str) -> None:
        with lock:
            phase = progress.get("phase")
        if detailed_progress and "next source" in message:
            emit(stage="retrying", message=message)
        elif detailed_progress and phase == "connecting":
            emit(stage="connecting", message=message)
        else:
            emit(message=message)

    def on_progress(_line: str) -> None:
        with lock:
            event = dict(downloaded=int(progress.get("downloaded") or 0),
                         total=int(progress.get("total") or entry["size"]))
            if detailed_progress:
                event["speed"] = float(progress.get("speed") or 0.0) * 1048576.0
        emit(stage="downloading", **event)

    download_url_with_fallback(
        urls, dest, progress=progress, lock=lock, on_log=on_log, on_progress=on_progress,
        label=entry["name"], expected_size=entry["size"], expected_sha256=entry["sha256"],
        on_source_fail=lambda _url, _err: invalidate_hf_cache(),
    )
    emit(stage="downloaded" if detailed_progress else "downloading", downloaded=entry["size"], total=entry["size"])
    return dest
