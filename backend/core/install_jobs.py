"""Shared lifecycle for optional acceleration installers."""
from collections import deque
from collections.abc import Callable
import threading
import time
from uuid import uuid4

from backend.core.realtime import realtime_tasks
from backend.tasks import tm


class InstallJobs:
    def __init__(self, name: str, *, log_lines: int = 80):
        self.name = name
        self.log_lines = log_lines
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    def snapshot(self, job_id: str) -> dict:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return {"done": True, "success": False, "status": "error", "error": "Task expired / 任务已过期",
                        "error_code": "environmentJobNotFound"}
            progress = dict(job["progress"])
            error = job.get("error")
            error_code = None
            if job["done"] and not job.get("success"):
                error_code = progress.get("error_code")
                if not error:
                    error = progress.get("error_summary")
            snap = {"done": job["done"], "success": job.get("success"),
                    "returncode": job.get("returncode"),
                    "status": ("finished" if job.get("success") else "error") if job["done"] else "running",
                    "progress": progress, "lines": "\n".join(job["log"]),
                    "elapsed": time.time() - job["start"], "error": error}
            if error_code:
                snap["error_code"] = error_code
            return snap

    async def start(self, installer: Callable[..., int | None], *, message: str = "", **options) -> dict:
        job_id = uuid4().hex[:12]
        owner = self.name + ":" + job_id
        if not tm.claim_external(owner):
            return {"success": False, "message": "Finish the active training or GPU task first / 请先结束正在运行的训练或 GPU 任务",
                    "error_code": "environmentGpuTaskBusy"}
        job = {"start": time.time(), "done": False, "progress": {}, "log": deque(maxlen=self.log_lines)}
        with self._lock:
            self._jobs[job_id] = job

        def remove():
            with self._lock:
                self._jobs.pop(job_id, None)

        def emit(**event):
            with self._lock:
                job["progress"].update({key: value for key, value in event.items() if key != "message"})
                if event.get("message"):
                    job["log"].append(str(event["message"]))

        def work():
            code, error = -1, None
            try:
                code = installer(emit, **options)
            except Exception as exc:
                error = str(exc)
                emit(stage="error", message=error)
            finally:
                try:
                    from backend.utils.accelerator import clear_accelerator_cache

                    clear_accelerator_cache(packages_only=True)
                except Exception:
                    pass
                tm.release_external(owner)
                with self._lock:
                    job.update(done=True, success=code in (None, 0), returncode=code, error=error)

        try:
            await realtime_tasks.register(job_id, self.name + "-install", lambda: self.snapshot(job_id), on_expire=remove)
            threading.Thread(target=work, daemon=True).start()
        except BaseException:
            tm.release_external(owner)
            realtime_tasks.unregister(job_id)
            remove()
            raise
        result = {"success": True, "job_id": job_id}
        if message:
            result["message"] = message
        return result
