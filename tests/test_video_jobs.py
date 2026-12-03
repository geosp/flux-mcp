import asyncio
import json
import os
import time

import pytest

from flux_mcp.video_jobs import JobFailed, VideoJobs


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


async def test_wait_returns_result_or_keeps_running():
    jobs = VideoJobs(retention_s=60)
    release = asyncio.Event()

    async def run(job):
        await job.report(3.0, "generating")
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

    async def run(job):
        raise ValueError("boom")

    job = jobs.start(run)
    assert await jobs.wait(job, 1)
    assert job.status == "failed"
    with pytest.raises(ValueError, match="boom"):
        job.result()


async def test_finished_jobs_expire():
    clock = Clock()
    jobs = VideoJobs(retention_s=60, clock=clock)

    async def run(job):
        return "video"

    job = jobs.start(run)
    await jobs.wait(job, 1)
    clock.now += 59
    assert jobs.get(job.job_id) is job
    clock.now += 2
    assert jobs.get(job.job_id) is None
    assert jobs.get("not-a-job") is None


async def test_records_follow_the_job(tmp_path):
    jobs = VideoJobs(60, tmp_path, describe=lambda result: {"video": result})
    release = asyncio.Event()

    async def run(job):
        job.state["prompt_id"] = "p1"
        job.save()
        await release.wait()
        return "abc"

    job = jobs.start(run, "graph", {"graph": {"1": {}}})
    await asyncio.sleep(0)
    record = jobs.record(job.job_id)
    assert record["status"] == "running" and record["kind"] == "graph"
    assert record["state"] == {"graph": {"1": {}}, "prompt_id": "p1"}
    release.set()
    await jobs.wait(job, 1)
    record = jobs.record(job.job_id)
    assert (record["status"], record["result"]) == ("done", {"video": "abc"})
    # A record can't be addressed by anything but a job id
    assert jobs.record("../../etc/passwd") is None


async def test_failed_record_restores_as_failed(tmp_path):
    jobs = VideoJobs(60, tmp_path)

    async def run(job):
        raise RuntimeError("CUDA out of memory")

    job = jobs.start(run)
    await jobs.wait(job, 1)
    record = jobs.record(job.job_id)
    assert record["error"] == "CUDA out of memory"
    restored = VideoJobs(60, tmp_path).restore(record)
    assert restored.done and restored.status == "failed"
    with pytest.raises(JobFailed, match="out of memory"):
        restored.result()


async def test_cancel(tmp_path):
    jobs = VideoJobs(60, tmp_path)

    async def run(job):
        await asyncio.Event().wait()

    job = jobs.start(run)
    assert jobs.cancel(job)
    assert await jobs.wait(job, 1)
    assert job.cancelled and jobs.record(job.job_id)["status"] == "cancelled"
    assert not jobs.cancel(job)


async def test_old_records_are_purged(tmp_path):
    jobs = VideoJobs(60, tmp_path)
    stale = tmp_path / ("0" * 32 + ".json")
    stale.write_text(json.dumps({"job_id": "0" * 32, "status": "running"}))
    old = time.time() - 120
    os.utime(stale, (old, old))

    async def run(job):
        return None

    await jobs.wait(jobs.start(run), 1)
    assert not stale.exists()
