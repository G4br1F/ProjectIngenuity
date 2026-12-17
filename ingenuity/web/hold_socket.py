"""One independent, expiring operator per accessory. No queued movement commands."""
import asyncio
import secrets
import time
from urllib.parse import urlsplit

from fastapi import HTTPException, WebSocketDisconnect

from ingenuity.auth.authentication import verify_access_token

LEASE = 0.30
INTERVAL = 0.075


def release_hold(rt, device):
    if rt.holds.pop(device, None) is None:
        return
    if device == 'horn':
        rt.signals.apply('release')
    else:
        rt.controller.release_manual()


def release_all(rt):
    release_hold(rt, 'horn')
    release_hold(rt, 'gimbal')


async def hold_socket(ws, rt, action):
    token = ws.cookies.get('access_token')
    origin = ws.headers.get('origin')
    try:
        verify_access_token(token or '')
        if origin and urlsplit(origin).netloc != ws.headers.get('host'):
            raise HTTPException(403)
        if action not in ('horn', 'left', 'right', 'up', 'down'):
            raise HTTPException(400)
    except HTTPException:
        await ws.close(code=1008)
        return

    await ws.accept()
    device = 'horn' if action == 'horn' else 'gimbal'
    if (rt.shutting_down or device in rt.holds
            or (device == 'gimbal' and not rt.controller)):
        await ws.close(code=1013)
        return

    owner = object()
    rt.holds[device] = owner
    deadline = time.monotonic() + LEASE
    first = True
    code = 1000
    try:
        while rt.holds.get(device) is owner and not rt.shutting_down:
            tick = secrets.token_hex(8)
            await ws.send_json({'tick': tick})
            packet = await asyncio.wait_for(ws.receive_json(), deadline - time.monotonic())
            verify_access_token(token)
            now = time.monotonic()
            if (not isinstance(packet, dict) or packet.get('tick') != tick or now >= deadline
                    or rt.shutting_down or rt.holds.get(device) is not owner):
                break
            deadline = now + LEASE
            if device == 'horn':
                if not rt.signals.apply('hold', until=deadline):
                    code = 1013
                    break
            else:
                rt.controller.hold_manual(action, deadline, first=first)
            first = False
            # A disconnect or unexpected extra input ends the hold immediately.
            try:
                await asyncio.wait_for(ws.receive_json(), INTERVAL)
                break
            except asyncio.TimeoutError:
                pass
    except (WebSocketDisconnect, asyncio.TimeoutError):
        pass
    except (HTTPException, ValueError, OSError):
        code = 1013
    finally:
        if rt.holds.get(device) is owner:
            release_hold(rt, device)
        try:
            await ws.close(code=code)
        except (RuntimeError, WebSocketDisconnect, OSError):
            pass
