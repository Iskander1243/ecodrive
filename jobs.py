"""
Фоновая очередь анализа видео для сайта.

Видео обрабатываются по одному в отдельном потоке, поэтому сайт не зависает,
а страница опрашивает статус задачи через /api/jobs/<id>.
Модель YOLO загружается лениво — при первой задаче, а не при старте сервера.
"""

import logging
import queue
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, Optional

logger = logging.getLogger("ecodrive.jobs")


@dataclass
class Job:
    id: str
    filename: str
    path: str
    status: str = "queued"  # queued | running | done | error
    progress: float = 0.0  # 0..100
    violations: int = 0
    error: str = ""
    created: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        data = asdict(self)
        data.pop("path", None)  # путь на диске наружу не отдаём
        return data


class JobManager:
    """Очередь задач анализа с одним рабочим потоком."""

    def __init__(self, analyzer_factory: Callable[[], object], show_window: bool = False,
                 max_jobs_kept: int = 100):
        self._factory = analyzer_factory
        self._analyzer = None
        self._show = show_window
        self._max_kept = max_jobs_kept
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()
        self._queue: "queue.Queue[str]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None

    def _ensure_worker(self):
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._worker, daemon=True, name="video-jobs")
            self._thread.start()

    def submit(self, filename: str, path: str) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], filename=filename, path=path)
        with self._lock:
            self._jobs[job.id] = job
            self._trim()
        self._queue.put(job.id)
        self._ensure_worker()
        return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def _trim(self):
        if len(self._jobs) <= self._max_kept:
            return
        finished = sorted((j for j in self._jobs.values() if j.status in ("done", "error")),
                          key=lambda j: j.created)
        for job in finished[: len(self._jobs) - self._max_kept]:
            del self._jobs[job.id]

    def wait_idle(self, timeout: float = 30.0) -> bool:
        """Ждёт окончания всех задач (используется в тестах)."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._lock:
                busy = any(j.status in ("queued", "running") for j in self._jobs.values())
            if not busy:
                return True
            time.sleep(0.05)
        return False

    def _worker(self):
        while True:
            job_id = self._queue.get()
            job = self.get(job_id)
            if job is None:
                continue
            job.status = "running"
            try:
                if self._analyzer is None:
                    self._analyzer = self._factory()

                def on_progress(done: int, total: int, _job=job):
                    if total:
                        _job.progress = round(min(100.0, done * 100.0 / total), 1)

                job.violations = int(self._analyzer.process_video(
                    job.path, show=self._show, progress=on_progress) or 0)
                job.progress = 100.0
                job.status = "done"
            except Exception as e:  # ошибку показываем пользователю, сервер продолжает работу
                logger.exception("Ошибка анализа видео %s", job.filename)
                job.status = "error"
                job.error = str(e) or e.__class__.__name__
            finally:
                self._queue.task_done()
