import asyncio
from urllib.parse import urlsplit
from fastapi import HTTPException, WebSocketDisconnect
from ingenuity.auth.authentication import verify_access_token


async def status_socket(websocket, status_provider, events):
    token = websocket.cookies.get('access_token')
    origin = websocket.headers.get('origin')
    try:
        if not token or (origin and urlsplit(origin).netloc != websocket.headers.get('host')):
            raise HTTPException(401,'Autenticazione richiesta')
        verify_access_token(token)
    except HTTPException:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    cursor = 0
    try:
        while True:
            verify_access_token(token)
            data = await asyncio.to_thread(status_provider)
            records = events.after(cursor)
            if records:
                data['events'] = records
                cursor = records[-1]['id']
            await websocket.send_json(data)
            await asyncio.sleep(0.1)
    except HTTPException:
        await websocket.close(code=1008)
    except WebSocketDisconnect:
        pass
