"""REST and WebSocket access to background jobs. Jobs are started by the features that own them."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect

from jobs import FINISHED, Job, JobManager

_STREAM_INTERVAL = 0.25


def build_jobs_router(manager: JobManager) -> APIRouter:
    router = APIRouter()

    def find(job_id: str) -> Job:
        job = manager.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return job

    @router.get("/api/jobs")
    def list_jobs() -> dict[str, Any]:
        return {"jobs": manager.list()}

    @router.get("/api/jobs/{job_id}")
    def get_job(job_id: str, since: int = Query(0, ge=0)) -> dict[str, Any]:
        _, summary, lines = manager.snapshot(find(job_id), since)
        return {"job": summary, "lines": lines}

    @router.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, Any]:
        job = find(job_id)
        manager.cancel(job)
        return {"job": manager.summary(job)}

    @router.delete("/api/jobs/{job_id}")
    def remove_job(job_id: str) -> dict[str, Any]:
        if not manager.remove(find(job_id)):
            raise HTTPException(status_code=409, detail="Cancel the job before removing it.")
        return {"removed": job_id}

    @router.websocket("/api/ws/jobs/{job_id}")
    async def stream_job(websocket: WebSocket, job_id: str, since: int = Query(0, ge=0)) -> None:
        """Send {job, lines} now and on every change, then close once the job has finished.

        A page that reconnects passes the last `seq` it has as `since`.
        """
        await websocket.accept()
        job = manager.get(job_id)
        if job is None:
            await websocket.send_json({"type": "error", "detail": "Job not found."})
            await websocket.close()
            return
        # Nothing is expected from the client; receiving is how a closed socket is noticed
        closed = asyncio.create_task(websocket.receive())
        sent_version = -1
        try:
            while True:
                if job.version != sent_version:
                    sent_version, summary, lines = manager.snapshot(job, since)
                    if lines:
                        since = lines[-1]["seq"]
                    await websocket.send_json({"type": "update", "job": summary, "lines": lines})
                    if summary["status"] in FINISHED:
                        break
                done, _ = await asyncio.wait({closed}, timeout=_STREAM_INTERVAL)
                if done:
                    return
            await websocket.close()
        except (WebSocketDisconnect, RuntimeError, OSError):
            pass
        finally:
            closed.cancel()

    return router
