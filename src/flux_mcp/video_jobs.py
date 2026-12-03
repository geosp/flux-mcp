"""
Background video jobs

A video takes minutes, longer than many MCP clients wait for one tool call.
So each video runs as an asyncio task under a random job id: the tool that
starts it waits a little, and check_video picks it up later by id.

Each job is also kept as <job_id>.json in a directory (the images volume):
what kind of job it is, the state it needs to run again (the filled graph,
or a long video's plan with the parts done so far and the ComfyUI prompt in
flight) and, once finished, a reference to its result or its error. After a
restart the service rebuilds finished jobs from these records and resumes
unfinished ones. Finished jobs stay readable for a while, then are dropped.
"""

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from .images import ID_PATTERN

logger = logging.getLogger(__name__)


class JobFailed(RuntimeError):
    """A job restored from its record had failed; the message is its error"""


@dataclass(eq=False)
class VideoJob:
    job_id: str
    # What the service runs again to resume it, e.g. "graph" or "long_video"
    kind: str
    # JSON-serializable; the job keeps its progress here and calls save()
    state: dict[str, Any]
    started_at: float
    task: asyncio.Task | None = None
    # Latest progress message ("queued, 1 of 2", "part 2 of 4: step 3/4", ...)
    status: str = "queued"
    elapsed_s: float = 0.0
    finished_at: float | None = None
    # A job restored from its record has no task, only its outcome
    restored_result: Any = None
    restored_error: str | None = None
    on_save: Callable[["VideoJob"], None] | None = field(default=None, repr=False)

    @property
    def done(self) -> bool:
        return self.task.done() if self.task is not None else True

    @property
    def cancelled(self) -> bool:
        return self.status == "cancelled"

    def result(self) -> Any:
        """The job's result; raises what the job raised"""
        if self.task is not None:
            return self.task.result()
        if self.restored_error is not None:
            raise JobFailed(self.restored_error)
        return self.restored_result

    async def report(self, elapsed: float, status: str) -> None:
        """Progress callback for the job's ComfyUI waits"""
        self.elapsed_s, self.status = elapsed, status

    def save(self) -> None:
        """Write the job's record (call after changing state)"""
        if self.on_save is not None:
            self.on_save(self)


class VideoJobs:
    def __init__(
        self,
        retention_s: float,
        directory: Path | None = None,
        describe: Callable[[Any], dict[str, Any]] = lambda result: {},
        clock: Callable[[], float] = time.monotonic,
    ):
        """
        Args:
            retention_s: How long finished jobs (and their records) are kept
            directory: Where job records go; None keeps jobs in memory only
            describe: Turns a job's result into the JSON stored in its record
            clock: For tests
        """
        self.retention_s = retention_s
        self.directory = directory
        self.describe = describe
        self.clock = clock
        self._jobs: dict[str, VideoJob] = {}

    def start(
        self,
        run: Callable[[VideoJob], Awaitable[Any]],
        kind: str = "graph",
        state: dict[str, Any] | None = None,
        job_id: str | None = None,
    ) -> VideoJob:
        """
        Run ``run(job)`` in the background and return the job

        Args:
            job_id: Reuse an id, to resume a job from its record
        """
        self._purge()
        job = VideoJob(job_id or uuid.uuid4().hex, kind, state or {}, self.clock(),
                       on_save=self._write)
        job.task = asyncio.create_task(run(job))
        job.task.add_done_callback(lambda task: self._finished(job))
        self._jobs[job.job_id] = job
        job.save()
        return job

    def get(self, job_id: str) -> VideoJob | None:
        """A job this process started or restored"""
        self._purge()
        return self._jobs.get(job_id.strip())

    def record(self, job_id: str) -> dict[str, Any] | None:
        """The stored record of a job, or None"""
        path = self._path(job_id.strip())
        if path is None or not path.is_file():
            return None
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError) as e:
            logger.warning(f"Unreadable video job record {path}: {e}")
            return None

    def restore(self, record: dict[str, Any], result: Any = None) -> VideoJob:
        """Rebuild a finished job from its record, with its result loaded by the caller"""
        job = VideoJob(record["job_id"], record.get("kind", "graph"), record.get("state", {}),
                       self.clock(), status=record["status"],
                       elapsed_s=record.get("elapsed_s", 0.0), finished_at=self.clock(),
                       restored_result=result, restored_error=record.get("error"),
                       on_save=self._write)
        self._jobs[job.job_id] = job
        return job

    def mark(self, record: dict[str, Any], status: str, error: str | None = None) -> None:
        """Change the status of a job known only from its record"""
        record.update(status=status, error=error)
        path = self._path(record["job_id"])
        if path is not None:
            path.write_text(json.dumps(record, ensure_ascii=False))

    def cancel(self, job: VideoJob) -> bool:
        """Cancel a running job; False if it had already finished"""
        if job.done:
            return False
        job.task.cancel()
        return True

    async def wait(self, job: VideoJob, wait_s: float) -> bool:
        """Wait up to ``wait_s`` for a job, without cancelling it; True once it is done"""
        if not job.done and wait_s > 0:
            await asyncio.wait({job.task}, timeout=wait_s)
        return job.done

    def _finished(self, job: VideoJob) -> None:
        job.finished_at = self.clock()
        if job.task.cancelled():
            job.status = "cancelled"
        elif job.task.exception() is not None:  # also marks the exception as retrieved
            job.status = "failed"
            logger.warning(f"Video job {job.job_id} failed: {job.task.exception()}")
        else:
            job.status = "done"
        job.save()

    def _write(self, job: VideoJob) -> None:
        path = self._path(job.job_id)
        if path is None:
            return
        record = {"job_id": job.job_id, "kind": job.kind, "status": job.status,
                  "elapsed_s": round(job.elapsed_s, 1), "state": job.state,
                  "result": None, "error": None}
        if job.done and job.status == "done":
            record["result"] = self.describe(job.task.result())
        elif job.status == "failed":
            record["error"] = str(job.task.exception())
        elif not job.done:
            record["status"] = "running"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, ensure_ascii=False))
            tmp.replace(path)
        except (OSError, TypeError, ValueError) as e:
            logger.warning(f"Could not save video job {job.job_id}: {e}")

    def _path(self, job_id: str) -> Path | None:
        if self.directory is None or not ID_PATTERN.match(job_id):
            return None
        return self.directory / f"{job_id}.json"

    def _purge(self) -> None:
        now = self.clock()
        for job_id, job in list(self._jobs.items()):
            if job.finished_at is not None and now >= job.finished_at + self.retention_s:
                del self._jobs[job_id]
        if self.directory is not None and self.directory.is_dir():
            cutoff = time.time() - self.retention_s
            for path in self.directory.glob("*.json"):
                try:
                    if path.stat().st_mtime < cutoff:
                        path.unlink()
                except OSError:
                    pass
