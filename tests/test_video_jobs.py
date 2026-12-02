import asyncio

import pytest

from flux_mcp.video_jobs import VideoJobs


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


async def test_wait_returns_result_or_keeps_running():
    jobs = VideoJobs(retention_s=60)
    release = asyncio.Event()

    async def run(on_progress):
        await on_progress(3.0, "generating")
        await release.wait()
        return "video"

    job = jobs.start(run)
    assert not await jobs.wait(job, 0.01)
    assert (job.status, job.elapsed_s) == ("generating", 3.0)
    assert not job.task.cancelled()  # waiting never cancels the job
    release.set()
    assert await jobs.wait(job, 1)
    assert job.result() == "video" and job.status == "done"
    assert jobs.get(job.job_id) is job


async def test_failed_job_keeps_its_error():
    jobs = VideoJobs(retention_s=60)

    async def run(on_progress):
        raise ValueError("boom")

    job = jobs.start(run)
    assert await jobs.wait(job, 1)
    assert job.status == "failed"
    with pytest.raises(ValueError, match="boom"):
        job.result()


async def test_finished_jobs_expire():
    clock = Clock()
    jobs = VideoJobs(retention_s=60, clock=clock)

    async def run(on_progress):
        return "video"

    job = jobs.start(run)
    await jobs.wait(job, 1)
    clock.now += 59
    assert jobs.get(job.job_id) is job
    clock.now += 2
    assert jobs.get(job.job_id) is None
    assert jobs.get("not-a-job") is None
