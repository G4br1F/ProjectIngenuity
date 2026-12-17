"""Authenticated dashboard with a single hardware owner per process."""
import asyncio
from contextlib import asynccontextmanager
import logging
import os
import subprocess
from typing import Literal
from urllib.parse import urlsplit
import time
from pathlib import Path
from types import SimpleNamespace

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from ingenuity.auth.authentication import (credentials_valid, create_access_token,
    get_current_user, validate_configuration, verify_access_token)
from ingenuity.hardware.signals import Signals
from ingenuity.navigation.drive import Drive
from ingenuity.web.drive_socket import drive_socket
from ingenuity.web.events import EventLog
from ingenuity.web.hold_socket import hold_socket, release_all, release_hold
from ingenuity.core.system_monitor import SystemMonitor
from ingenuity.hardware.inclinometer import Inclinometer
from ingenuity.hardware.pan_tracker import PanTracker
from ingenuity.vision.tracking import TrackingManager

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]


class Selection(BaseModel):
    index: int = Field(strict=True, ge=0)
    version: int = Field(strict=True, ge=0)


class Jog(BaseModel):
    direction: Literal['up', 'down', 'left', 'right']


class SignalCommand(BaseModel):
    action: Literal['front_on', 'front_off', 'rear_on', 'rear_off', 'auto', 'beep']


class ObstacleTone(BaseModel):
    hz: int = Field(strict=True, ge=1000, le=4000)


class PowerOff(BaseModel):
    confirm: Literal['shutdown']


def login_manager(*args):
    return subprocess.run(
        ['/usr/bin/busctl', '--system', '--allow-interactive-authorization=no',
         'call', 'org.freedesktop.login1', '/org/freedesktop/login1',
         'org.freedesktop.login1.Manager', *args],
        check=True, capture_output=True, text=True, timeout=5)


def power_method():
    try:
        if login_manager('CanPowerOff').stdout.strip() == 's "yes"':
            return 'logind'
    except (OSError, subprocess.SubprocessError):
        pass
    return 'sudo'


def system_shutdown():
    if power_method() == 'logind':
        login_manager('PowerOff', 'b', 'false')
    else:
        subprocess.run(['/usr/bin/sudo', '-n', '/usr/sbin/shutdown', 'now'],
                       check=True, capture_output=True, timeout=5)


def make_camera():
    from ingenuity.vision.camera import Camera
    return Camera()


def make_gimbal():
    from ingenuity.hardware.gimbal import Gimbal
    return Gimbal()


def telemetry(runtime):
    data = SystemMonitor.get_status()
    camera = runtime.camera
    state = camera.get_status() if camera else {'online': False, 'ai_online': False,
        'fps': 0, 'inference_fps': 0, 'camera_error': runtime.camera_error}
    batch = camera.get_detection_snapshot() if camera else {'version': 0, 'objects': []}
    data['camera'] = state['online']
    data['camera_data'] = {**state, 'objects': batch['objects'], 'version': batch['version']}
    data['tracking'] = runtime.controller.snapshot() if runtime.controller else {
        **runtime.tracker.snapshot(), 'actuation': 'disabled', 'error': runtime.gimbal_error}
    data['inclination'] = runtime.imu.snapshot()
    data['shutting_down'] = runtime.shutting_down
    data['signals'] = runtime.signals.snapshot()
    data['drive'] = runtime.drive_status
    return data


def create_app(camera_factory=make_camera, gimbal_factory=make_gimbal, drive_factory=Drive,
               imu_factory=Inclinometer, shutdown=system_shutdown):
    @asynccontextmanager
    async def lifespan(app):
        load_dotenv(ROOT/'.env')
        validate_configuration()
        rt = SimpleNamespace(camera=None, gimbal=None, controller=None, tracker=TrackingManager(),
                             camera_error=None, gimbal_error=None)
        rt.shutting_down = False
        rt.holds = {}
        rt.imu = imu_factory()
        rt.imu.start()
        rt.drive = drive_factory()
        rt.drive.open()
        def sample_drive():
            rt.drive.poll()
            rt.drive.watchdog(time.monotonic())
            rt.drive_status = {'sonar_enabled': rt.drive.sonar.enabled, 'mode': rt.drive.mode, 'action': rt.drive.action,
                               'reason': rt.drive.reason, **rt.drive.readings(time.monotonic())}

        async def sample_loop():
            while True:
                sample_drive()
                if not rt.shutting_down and rt.signals.chip is not None:
                    rt.signals.tick(time.monotonic(), rt.drive_status, getattr(rt.camera, 'light_sample', None))
                await asyncio.sleep(0.05)

        sample_drive()
        sampler = asyncio.create_task(sample_loop())
        rt.signals = Signals()
        rt.signals.start()
        app.state.runtime = rt
        rt.events = EventLog()
        logging.getLogger('ingenuity').addHandler(rt.events)
        try:
            try:
                rt.camera = await asyncio.to_thread(camera_factory)
            except Exception as exc:
                rt.camera_error = str(exc)
                log.exception('Camera non disponibile')
            try:
                rt.gimbal = await asyncio.to_thread(gimbal_factory)
                rt.controller = PanTracker(rt.camera, rt.gimbal, rt.tracker)
            except Exception as exc:
                rt.gimbal_error = str(exc)
                log.exception('Gimbal non disponibile: tracking disabilitato')
                if rt.gimbal is not None:
                    await asyncio.to_thread(rt.gimbal.close)
                    rt.gimbal = None
            rt.signals.boot(time.monotonic())
            yield
        finally:
            logging.getLogger('ingenuity').removeHandler(rt.events)
            rt.events.close()
            rt.signals.close()
            sampler.cancel()
            await asyncio.gather(sampler, return_exceptions=True)
            rt.drive.close()
            # Each resource is closed even when another cleanup fails.
            for resource, method in ((rt.imu,'close'), (rt.controller,'stop'), (rt.gimbal,'close'), (rt.camera,'stop')):
                if resource is not None:
                    try:
                        await asyncio.to_thread(getattr(resource,method))
                    except Exception:
                        log.exception('Errore rilascio risorsa %s',method)

    app = FastAPI(title='Project Ingenuity', lifespan=lifespan)
    templates = Jinja2Templates(directory=str(ROOT/'ingenuity/templates'))
    app.mount('/static',StaticFiles(directory=str(ROOT/'ingenuity/static')),name='static')

    def runtime(request: Request):
        return request.app.state.runtime

    def controller(request: Request):
        value = runtime(request).controller
        if value is None:
            raise HTTPException(503,'Gimbal o camera non disponibili')
        return value

    def require_running(rt):
        if rt.shutting_down:
            raise HTTPException(409, 'Spegnimento in corso')

    @app.post('/api/gimbal/jog', dependencies=[Depends(get_current_user)])
    async def jog(command: Jog, request: Request):
        require_running(runtime(request))
        if 'gimbal' in runtime(request).holds:
            raise HTTPException(409, 'Gimbal occupata')
        try:
            controller(request).jog(command.direction)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {'success': True}

    @app.post('/api/inclination/zero', dependencies=[Depends(get_current_user)])
    async def zero(request: Request):
        try:
            runtime(request).imu.zero()
        except ValueError as exc:
            raise HTTPException(503, str(exc)) from exc
        return {'success': True}

    @app.get('/api/system/power-check', dependencies=[Depends(get_current_user)])
    async def power_check():
        method = await asyncio.to_thread(power_method)
        return {'autorizzazione_logind': method == 'logind', 'metodo': method}

    @app.post('/api/signals', dependencies=[Depends(get_current_user)])
    async def set_signals(command: SignalCommand, request: Request):
        origin = request.headers.get('origin')
        if origin and urlsplit(origin).netloc != request.headers.get('host'):
            raise HTTPException(403, 'Origine non consentita')
        rt = runtime(request)
        require_running(rt)
        if not rt.signals.apply(command.action):
            raise HTTPException(503, 'Luci e buzzer non disponibili')
        return rt.signals.snapshot()

    @app.post('/api/signals/obstacle-tone', dependencies=[Depends(get_current_user)])
    async def set_tone(command: ObstacleTone, request: Request):
        rt = runtime(request)
        require_running(rt)
        if not rt.signals.passive or rt.signals.chip is None:
            raise HTTPException(409, 'Buzzer passivo non disponibile')
        rt.signals.alert_hz = command.hz
        return {'alert_hz': rt.signals.alert_hz}

    @app.post('/api/system/shutdown', dependencies=[Depends(get_current_user)], status_code=202)
    async def power_off(command: PowerOff, request: Request):
        origin = request.headers.get('origin')
        if origin and urlsplit(origin).netloc != request.headers.get('host'):
            raise HTTPException(403, 'Origine non consentita')
        rt = runtime(request)
        require_running(rt)
        rt.shutting_down = True
        try:
            rt.drive.stop()
            release_all(rt)
            if rt.controller:
                rt.controller.stop_tracking()
            await rt.signals.shutdown_chime()
            await asyncio.to_thread(shutdown)
        except Exception as exc:
            rt.shutting_down = False
            rt.signals.report_error()
            log.exception('Spegnimento fallito')
            raise HTTPException(503, 'Spegnimento fallito. Controlla il permesso di spegnimento del servizio e i log della dashboard.') from exc
        return {'success': True}

    @app.get('/login')
    async def login_page(request: Request):
        return templates.TemplateResponse(request=request,name='login.html')

    @app.post('/login')
    async def login(request: Request):
        form = await request.form()
        if not await asyncio.to_thread(credentials_valid,form.get('username'),form.get('password')):
            return templates.TemplateResponse(request=request,name='login.html',
                context={'error':'Credenziali non valide'},status_code=401)
        response = RedirectResponse('/',status_code=303)
        secure = request.url.scheme == 'https' or os.getenv('COOKIE_SECURE','0') == '1'
        response.set_cookie('access_token',create_access_token(form['username']),
                            httponly=True,samesite='strict',secure=secure,max_age=3600)
        return response

    @app.post('/logout',dependencies=[Depends(get_current_user)])
    async def logout(request: Request):
        runtime(request).drive.stop()
        release_all(runtime(request))
        if runtime(request).controller:
            runtime(request).controller.stop_tracking()
        response = RedirectResponse('/login',status_code=303)
        response.delete_cookie('access_token')
        return response

    @app.get('/')
    async def home(request: Request):
        try:
            username = get_current_user(request)
        except HTTPException:
            return RedirectResponse('/login',status_code=303)
        return templates.TemplateResponse(request=request,name='dashboard.html',context={'username':username})

    @app.get('/api/status',dependencies=[Depends(get_current_user)])
    async def api_status(request: Request):
        return await asyncio.to_thread(telemetry,runtime(request))

    @app.post('/api/tracking/select',dependencies=[Depends(get_current_user)])
    async def tracking_select(selection: Selection, request: Request):
        require_running(runtime(request))
        if runtime(request).camera is None:
            raise HTTPException(503, 'Camera non disponibile')
        runtime(request).drive.stop()
        release_hold(runtime(request), 'gimbal')
        try:
            state = controller(request).select(selection.index,selection.version)
        except ValueError as exc:
            raise HTTPException(409,str(exc)) from exc
        return {'success':True,'tracking':state}

    @app.post('/api/tracking/stop',dependencies=[Depends(get_current_user)])
    async def tracking_stop(request: Request):
        runtime(request).drive.stop()
        release_hold(runtime(request), 'gimbal')
        return {'success':True,'tracking':controller(request).stop_tracking()}

    @app.get('/api/tracking/status',dependencies=[Depends(get_current_user)])
    async def tracking_status(request: Request):
        return {'success':True,'tracking':telemetry(runtime(request))['tracking']}

    @app.get('/api/camera/status',dependencies=[Depends(get_current_user)])
    async def camera_status(request: Request):
        return telemetry(runtime(request))['camera_data']

    @app.get('/api/camera/stream',dependencies=[Depends(get_current_user)])
    @app.get('/video_feed',dependencies=[Depends(get_current_user)])
    async def video_feed(request: Request):
        camera = runtime(request).camera
        if camera is None:
            raise HTTPException(503,'Camera non disponibile')
        token = request.cookies['access_token']
        async def frames():
            last = -1
            while camera.is_running() and not await request.is_disconnected():
                try:
                    verify_access_token(token)
                except HTTPException:
                    return
                last,jpeg = await asyncio.to_thread(camera.next_jpeg,last,.5)
                if jpeg is not None:
                    yield camera.multipart(jpeg)
        return StreamingResponse(frames(),media_type='multipart/x-mixed-replace; boundary=frame',
            headers={'Cache-Control':'no-cache, no-store, must-revalidate','X-Accel-Buffering':'no'})

    @app.websocket('/ws/hold/{action}')
    async def websocket_hold(websocket: WebSocket, action: str):
        await hold_socket(websocket, websocket.app.state.runtime, action)

    @app.post('/api/stop', dependencies=[Depends(get_current_user)])
    async def stop_all(request: Request):
        rt = runtime(request)
        rt.drive.stop()
        release_all(rt)
        if rt.controller:
            rt.controller.stop_tracking()
        return {'success': True}

    @app.websocket('/ws/drive')
    async def websocket_drive(websocket: WebSocket):
        await drive_socket(websocket, websocket.app.state.runtime)

    @app.post('/api/drive/stop', dependencies=[Depends(get_current_user)])
    async def drive_stop(request: Request):
        runtime(request).drive.stop()
        return {'success': True}

    @app.websocket('/ws/status')
    async def websocket_status(websocket: WebSocket):
        from ingenuity.web.websocket import status_socket
        rt = websocket.app.state.runtime
        await status_socket(websocket, lambda: telemetry(rt), rt.events)

    return app


app = create_app()
