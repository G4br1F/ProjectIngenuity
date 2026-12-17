import asyncio
import secrets
import time
from urllib.parse import urlsplit

from fastapi import HTTPException, WebSocketDisconnect

from ingenuity.auth.authentication import verify_access_token
from ingenuity.navigation.drive import VECTORS, approach


async def drive_socket(ws, rt):
    token = ws.cookies.get('access_token')
    origin = ws.headers.get('origin')
    try:
        verify_access_token(token or '')
        if origin and urlsplit(origin).netloc != ws.headers.get('host'):
            raise HTTPException(403)
    except HTTPException:
        await ws.close(code=1008)
        return
    await ws.accept()
    drive = rt.drive
    owner = object()
    if rt.shutting_down or drive.owner is not None or drive.mode == 'errore':
        await ws.close(code=1013)
        return
    drive.owner = owner
    try:
        while drive.owner is owner:
            challenge = secrets.token_hex(8)
            await ws.send_json({'tick': challenge})
            packet = await asyncio.wait_for(ws.receive_json(), timeout=0.45)
            verify_access_token(token)
            if drive.owner is not owner:
                break
            if not isinstance(packet, dict) or packet.get('tick') != challenge:
                break
            action = packet.get('action')
            if not isinstance(action, str) or action == 'stop':
                break
            if rt.camera is None or not rt.camera.get_status().get('online'):
                drive.reason = 'Videocamera offline'
                break
            if action == 'approach' and rt.controller and rt.camera:
                now = time.monotonic()
                action, drive.reason = approach(rt.controller.snapshot(), rt.camera.get_detection_snapshot(),
                                                drive.readings(now), now)
            elif action in VECTORS:
                if rt.controller and rt.controller.snapshot()['mode'] != 'IDLE':
                    drive.reason = 'Ferma il tracking per la guida manuale'
                    break
                drive.reason = 'Comando manuale'
            else:
                break
            drive.command(action)
            await asyncio.sleep(0.10)
    except (HTTPException, WebSocketDisconnect, asyncio.TimeoutError, ValueError):
        pass
    finally:
        if drive.owner is owner:
            drive.stop()
        try:
            await ws.close()
        except (RuntimeError, WebSocketDisconnect, OSError):
            pass

