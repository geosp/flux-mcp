"""
Background video jobs

A video takes minutes, longer than many MCP clients wait for one tool call.
So each video runs as an asyncio task under a random job id: the tool that
starts it waits a little, and check_video picks it up later by id.

Jobs live in memory only: a restart forgets them (ComfyUI may still finish
the work, but its result is not stored). Finished jobs stay readable for a
while, then are dropped.
"""

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from .comfy_client import ProgressCallback

logger = logging.getLogger(__name__)


@dataclass
class VideoJob:
    job_id: str
    task: asyncio.Task
    started_at: float
    # Latest progress message from ComfyUI ("queued, 1 of 2", "generating", ...)
    status: str = "queued"
    elapsed_s: float = 0.0
    finished_at: float | None = None

    @property
    def done(self) -> bool:
        return self.task.done()

    def result(self) -> Any:
        """The job's result; raises what the job raised"""
        return self.task.result()


class VideoJobs:
    def __init__(self, retention_s: float, clock: Callable[[], float] = time.monotonic):
        self.retention_s = retention_s
        self.clock = clock
        self._jobs: dict[str, VideoJob] = {}

    def start(self, run: Callable[[ProgressCallback], Awaitable[Any]]) -> VideoJob:
        """Run ``run(on_progress)`` in the background and return its job"""
        self._purge()
        job_id = uuid.uuid4().hex

        async def on_progress(elapsed: float, status: str) -> None:
            job.elapsed_s, job.status = elapsed, status

        job = VideoJob(job_id, asyncio.create_task(run(on_progress)), self.clock())
        job.task.add_done_callback(lambda task: self._finished(job))
        self._jobs[job_id] = job
        return job

    def get(self, job_id: str) -> VideoJob | None:
        self._purge()
        return self._jobs.get(job_id.strip())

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

    def _purge(self) -> None:
        now = self.clock()
        for job_id, job in list(self._jobs.items()):
            if job.finished_at is not None and now >= job.finished_at + self.retention_s:
                del self._jobs[job_id]
