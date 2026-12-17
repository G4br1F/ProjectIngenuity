import logging
import time

import pytest
from starlette.websockets import WebSocketDisconnect

from test_web import batch, client, login
from test_signals import gpio


def answer(ws):
    packet = ws.receive_json()
    ws.send_json(packet)
    return packet


def test_hold_auth_and_origin(client):
    assert client.post('/api/stop').status_code == 401
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect('/ws/hold/up'):
            pass
    login(client)
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect('/ws/hold/horn', headers={'origin': 'https://other.invalid'}):
            pass
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect('/ws/hold/forward'):
            pass


@pytest.mark.parametrize('direction,axis', [('up', 1), ('down', 1), ('left', 0), ('right', 0)])
def test_continuous_gimbal_and_release(client, direction, axis):
    login(client)
    with client.websocket_connect('/ws/hold/' + direction) as ws:
        for i in range(6):
            answer(ws)
            if i:
                assert client.gimbal.speed[axis] != 0
                assert client.gimbal.speed[1-axis] == 0
        with client.websocket_connect('/ws/hold/down') as other:
            with pytest.raises(WebSocketDisconnect):
                other.receive_json()
        assert client.post('/api/gimbal/jog', json={'direction': 'up'}).status_code == 409
    assert client.gimbal.speed == [0, 0]


def test_timeout_and_replay_stop_gimbal(client):
    login(client)
    for replay in (False, True):
        with client.websocket_connect('/ws/hold/left') as ws:
            old = answer(ws)
            ws.receive_json()
            assert client.gimbal.speed[0]
            if replay:
                ws.send_json(old)
            with pytest.raises(WebSocketDisconnect):
                ws.receive_json()
            assert client.gimbal.speed == [0, 0]


def test_stop_revokes_holds_even_with_a_delayed_reply(gpio, client):
    login(client)
    rt = client.app.state.runtime
    with client.websocket_connect('/ws/hold/horn') as horn, client.websocket_connect('/ws/hold/right') as jog:
        answer(horn)
        answer(jog)
        pending = jog.receive_json()
        assert rt.signals.sound == 'Manuale' and client.gimbal.speed[0]
        assert client.post('/api/stop').status_code == 200
        assert rt.signals.sound != 'Manuale'
        assert client.gimbal.speed == [0, 0]
        jog.send_json(pending)
        with pytest.raises(WebSocketDisconnect):
            jog.receive_json()
        assert client.gimbal.speed == [0, 0]


def test_selection_preempts_manual_and_blocks_drive(client):
    login(client)
    with client.websocket_connect('/ws/hold/up') as ws:
        answer(ws)
        ws.receive_json()
        client.camera.batch = batch(stamp=time.monotonic())
        assert client.post('/api/tracking/select', json={'index': 0, 'version': 1}).status_code == 200
    with client.websocket_connect('/ws/hold/left') as ws:
        answer(ws)
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()
    with client.websocket_connect('/ws/drive') as ws:
        ws.send_json({**ws.receive_json(), 'action': 'forward'})
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()
    assert client.app.state.runtime.drive.action == 'stop'
    assert client.get('/api/tracking/status').json()['tracking']['mode'] == 'TRACKING'


def test_horn_is_independent_and_released(gpio, client):
    login(client)
    rt = client.app.state.runtime
    with client.websocket_connect('/ws/hold/horn') as ws:
        for i in range(6):
            answer(ws)
            if i:
                assert rt.signals.sound == 'Manuale'
    assert rt.signals.sound != 'Manuale'


def test_application_logs_are_incremental(client):
    login(client)
    log = logging.getLogger('ingenuity.hardware.signals')
    for i in range(55):
        log.warning('Prova %s', i)
    with client.websocket_connect('/ws/status') as ws:
        records = ws.receive_json()['events']
        assert len(records) == 50 and records[0]['message'] == 'Prova 5'
        assert 'events' not in ws.receive_json()
        log.warning('Prova dal vivo')
        assert ws.receive_json()['events'][0]['message'] == 'Prova dal vivo'
