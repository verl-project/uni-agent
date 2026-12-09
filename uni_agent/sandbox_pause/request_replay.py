"""Same-request replay across callback TCP reconnections, scoped to a session."""

import asyncio
import hashlib
import json

from fastapi import HTTPException
from fastapi.responses import Response


class RequestReplay:
    def __init__(self):
        self.sessions = {}

    async def run(self, session_id, request_id, payload, handler):
        if not request_id or len(request_id) > 128:
            raise HTTPException(400, "Invalid callback request ID")
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        entries = self.sessions.setdefault(session_id, {})
        if request_id in entries:
            previous, task = entries[request_id]
            if previous != digest:
                raise HTTPException(409, "Callback request ID was reused with a different body")
        else:
            # A sequential agent only needs its latest response. Keep pending
            # work until completion; retries never invoke the model twice.
            for key, (_, task) in list(entries.items()):
                if task.done():
                    entries.pop(key)
            if len(entries) >= 2:
                raise HTTPException(409, "Too many pending callback requests")

            async def materialize():
                response = await handler()
                if hasattr(response, "body_iterator"):
                    chunks = [
                        chunk.encode() if isinstance(chunk, str) else chunk async for chunk in response.body_iterator
                    ]
                    body = b"".join(chunks)
                else:
                    body = response.body
                # This response is fully materialized. Recompute its framing;
                # streaming transport headers do not describe the cached body.
                excluded = {b"content-length", b"transfer-encoding", b"connection", b"keep-alive"}
                headers = [(key, value) for key, value in response.raw_headers if key.lower() not in excluded]
                headers.append((b"content-length", str(len(body)).encode("ascii")))
                return response.status_code, headers, body

            task = asyncio.create_task(materialize())
            task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
            entries[request_id] = (digest, task)
        status, headers, body = await asyncio.shield(task)
        response = Response(body, status_code=status)
        response.raw_headers = list(headers)
        return response

    async def discard(self, session_id):
        entries = self.sessions.pop(session_id, {})
        for _, task in entries.values():
            task.cancel()
        await asyncio.gather(*(task for _, task in entries.values()), return_exceptions=True)
