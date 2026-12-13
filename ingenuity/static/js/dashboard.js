/* Versioned selections: never use an index against a different detection batch. */
const byId = id => document.getElementById(id);
const setText = (id, text) => { const el = byId(id); if (el) el.textContent = text; };
let displayedVersion = -1;
let renderedKey = null;
let lastMessage = 0;
let reconnectTimer;
let socket;
let closing = false;

function message(text) { setText('tracking-message', text); }
function connection(online) {
    setText('connection-status', online ? 'ONLINE' : 'OFFLINE');
    byId('connection-status')?.classList.toggle('connected', online);
    byId('connection-status')?.classList.toggle('disconnected', !online);
    if (!online) {
        renderSignals(null);
        instrumentStatus(null);
        releaseDrive();
        document.querySelectorAll('[data-drive]').forEach(button => { button.disabled = true; });
        renderedKey = null;
        setText('robot-status', 'Offline');
        setText('camera-status', 'stato sconosciuto');
        setText('ai-status', 'stato sconosciuto');
        document.querySelectorAll('.tracking-button').forEach(b => { b.disabled = true; });
    }
}
async function trackingRequest(path, body) {
    const response = await fetch(path, {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: body === undefined ? undefined : JSON.stringify(body)
    });
    if (response.status === 401) {
        window.location.assign('/login');
        throw new Error('Sessione scaduta');
    }
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Richiesta non valida');
    return data;
}
let signalBusy = false;
function renderSignals(state, stopping = false) {
    const ready = state?.ready && !stopping && !powerPending;
    setText('signal-state', !state || stopping || powerPending ? '—' :
        ready ? 'Pronti' : state.enabled ? 'Errore GPIO' : 'Disattivati');
    const lights = state?.lights_enabled !== false;
    setText('signal-title', lights ? 'Luci e buzzer' : 'Buzzer');
    const light = state?.light;
    setText('ambient', 'Luce ambiente · ' + (Number.isFinite(light)
        ? Math.round(light) + ' ' + state.unit + (state.unit === '%' ? ' · LDR' : ' · Camera')
        : 'N/D'));
    setText('signal-info', ready ? [lights ? 'Posteriori · ' + state.rear_mode : '',
        state.buzzer_type === 'passive' ? 'Passivo · PWM' : 'Attivo', state.sound,
        state.tone_hz ? state.tone_hz + ' Hz' : '',
        state.low && state.rear_mode !== 'Batteria bassa' ? 'Batteria bassa' : ''].filter(Boolean).join('  /  ') : '');
    document.querySelectorAll('[data-signal]').forEach(button => {
        button.disabled = !ready || signalBusy;
        const key = button.dataset.signal;
        if (key === 'beep') return;
        button.hidden = !lights;
        if (!lights) { button.disabled = true; return; }
        if (key === 'auto') {
            const auto = ready && state.manual?.front == null && !state.manual?.rear;
            button.setAttribute('aria-pressed', String(Boolean(auto)));
            button.textContent = auto ? 'Auto · attivo' : 'Ripristina Auto';
            return;
        }
        const on = key === 'rear' ? Boolean(state?.manual?.rear) : Boolean(state?.front);
        if (key === 'rear' && ready && state.rear_mode !== 'Spente' && !on) {
            button.textContent = 'Posteriori · Auto';
            button.disabled = true;
            button.setAttribute('aria-pressed', 'false');
            button.classList.remove('status-ok');
            return;
        }
        button.setAttribute('aria-pressed', String(on));
        button.textContent = (key === 'front' ? 'Anteriori' : 'Posteriori') +
            (ready ? (on ? ' · ON' : ' · OFF') : '');
        button.classList.toggle('status-ok', on);
    });
}
document.querySelectorAll('[data-signal]').forEach(button => {
    button.onclick = async () => {
        if (signalBusy || button.disabled || powerPending || Date.now() - lastMessage > 3000) return;
        const key = button.dataset.signal;
        const action = ['auto', 'beep'].includes(key) ? key : key + (button.getAttribute('aria-pressed') === 'true' ? '_off' : '_on');
        signalBusy = true;
        setText('signal-error', '');
        try {
            const state = await trackingRequest('/api/signals', {action});
            signalBusy = false;
            if (Date.now() - lastMessage <= 3000) renderSignals(state);
        } catch (error) {
            setText('signal-error', error.message);
        } finally {
            signalBusy = false;
        }
    };
});
function updateObjects(camera, tracking) {
    const container = byId('ai-object-list');
    if (!container) return;
    const key = `${camera.version}:${camera.ai_online}:${tracking.actuation}`;
    if (key === renderedKey || container.matches(':active')) return;
    renderedKey = key;
    if (!Array.isArray(camera.objects) || camera.objects.length === 0)
        container.replaceChildren();
    const detections = Array.isArray(camera.objects) ? camera.objects : [];
    displayedVersion = camera.version;
    if (!detections.length) {
        container.textContent = 'Nessun oggetto rilevato';
        return;
    }
    if (!container.firstElementChild) container.textContent = '';
    while (container.children.length > detections.length) container.lastElementChild.remove();
    detections.forEach((detection, index) => {
        const existing = container.children[index];
        if (existing) {
            existing.firstChild.textContent = detection.class + ' ' + (Number(detection.confidence)*100).toFixed(1) + '%';
            existing.lastChild.disabled = !camera.ai_online || tracking.actuation !== 'enabled';
            return;
        }
        const row = document.createElement('div');
        row.className = 'ai-object-item';
        const label = document.createElement('span');
        label.textContent = `${detection.class} ${(Number(detection.confidence) * 100).toFixed(1)}%`;
        const button = document.createElement('button');
        button.className = 'tracking-button';
        button.type = 'button';
        button.textContent = 'SEGUI';
        button.disabled = !camera.ai_online || tracking.actuation !== 'enabled';
        let pressedVersion;
        button.addEventListener('pointerdown', () => { pressedVersion = displayedVersion; });
        button.addEventListener('pointercancel', () => { pressedVersion = undefined; });
        button.addEventListener('click', async event => {
            const version = event.detail && pressedVersion !== undefined ? pressedVersion : displayedVersion;
            pressedVersion = undefined;
            button.disabled = true;
            try {
                const result = await trackingRequest('/api/tracking/select', {index, version});
                setText('tracking-status', result.tracking.mode);
                message('Bersaglio selezionato');
            } catch (error) { message(error.message); }
            finally { if (button.isConnected) button.disabled = false; }
        });
        row.append(label, button);
        container.append(row);
    });
}
function updateDashboard(data) {
    lastMessage = Date.now();
    connection(true);
    renderSignals(data.signals, data.shutting_down);
    instrumentStatus(data);
    setText('cpu-value', `${Number(data.cpu).toFixed(1)}%`);
    setText('ram-value', `${Number(data.ram).toFixed(1)}%`);
    setText('temperature-value', data.temperature == null ? '--' : `${Number(data.temperature).toFixed(1)} °C`);
    const seconds = Math.max(0, Number(data.uptime) || 0);
    setText('uptime-value', `${Math.floor(seconds / 86400)}g ${Math.floor(seconds / 3600) % 24}h ${Math.floor(seconds / 60) % 60}m`);
    setText('network-ip', data.ip ?? '--');
    setText('robot-status', 'Online');
    const tracking = data.tracking ?? {};
    const camera = data.camera_data ?? {};
    const drive = data.drive ?? {};
    const measure = (key, unit, decimals = 0) => Number.isFinite(drive[key])
        ? drive[key].toFixed(decimals) + ' ' + unit : 'N/D';
    setText('voltage', measure('battery_v', 'V', 2));
    setText('charge', measure('charge_pct', '%'));
    setText('distance', drive.sonar_enabled && drive.range_cm == null
        ? 'Eco assente' : measure('range_cm', 'cm', 1));
    for (let motor = 1; motor <= 4; motor++) {
        setText('rpm-' + motor, measure('rpm_' + motor, 'RPM', 1));
    }
    setText('pan-angle', measure('pan_deg', '°'));
    setText('disk', data.disk + '%');
    setText('video-fps', Number(camera.fps ?? 0).toFixed(1) + ' FPS');
    setText('drive-mode', drive.mode ?? '—');
    setText('motors-status', directions[drive.action] ?? '—');
    setText('drive-message', drive.reason);
    document.querySelectorAll('[data-drive]').forEach(button => {
        button.disabled = powerPending || data.shutting_down || drive.mode === 'errore' || !camera.online
            || (button.dataset.drive === 'approach' && tracking.mode !== 'TRACKING');
    });
    setText('camera-status', camera.online ? 'online' : 'offline');
    byId('camera-status')?.classList.toggle('status-ok', Boolean(camera.online));
    setText('ai-status', camera.ai_online ? 'online' : 'offline');
    setText('ai-objects', `${camera.objects?.length ?? 0} oggetti`);
    setText('ai-inference-fps', `${Number(camera.inference_fps ?? 0).toFixed(1)} FPS`);
    setText('tracking-status', tracking.mode ?? 'IDLE');
    if (tracking.mode === 'TRACKING' && !tracking.reason && !tracking.error && !camera.ai_error && !camera.camera_error) {
        message(camera.face_error ? 'Rilevamento volto non disponibile: ' + camera.face_error
            : tracking.control_reason === 'face_missing' ? 'Volto non visibile: movimento sospeso'
            : tracking.control_reason === 'face_ambiguous' ? 'Volto ambiguo: movimento sospeso'
            : tracking.control_reason === 'face_pending' ? 'Verifica del volto in corso'
            : tracking.control_reason === 'face_rejected' ? 'Posizione del volto incoerente'
            : tracking.target?.face_source === 'visual' ? 'Volto seguito tra due rilevazioni'
            : tracking.aim_kind === 'face' ? 'Inseguimento volto attivo'
            : 'Inseguimento attivo');
    }
    if (tracking.reason || tracking.error || camera.ai_error || camera.camera_error) {
        const search = tracking.reason === 'target_missing' && tracking.prediction;
        message(tracking.error || camera.ai_error || camera.camera_error
            || (search ? 'Bersaglio perso, riaggancio lungo la traiettoria stimata' : tracking.reason));
    }
    updateObjects(camera, tracking);
}
function connectWebSocket() {
    if (closing) return;
    socket = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/status`);
    socket.onmessage = event => {
        try { updateDashboard(JSON.parse(event.data)); }
        catch (error) { message(`Telemetria non valida: ${error.message}`); }
    };
    socket.onclose = event => {
        connection(false);
        if (event.code === 1008) { location.assign('/login'); return; }
        if (!closing) reconnectTimer = setTimeout(connectWebSocket, 2000);
    };
    socket.onerror = () => socket.close();
}
byId('tracking-stop')?.addEventListener('click', async () => {
    try {
        const result = await trackingRequest('/api/tracking/stop');
        setText('tracking-status', result.tracking.mode);
        message('Gimbal fermata');
    } catch (error) { message(`STOP non confermato: ${error.message}`); }
});
const watchdog = setInterval(() => {
    if (!lastMessage || Date.now() - lastMessage > 3000) connection(false);
}, 1000);
window.addEventListener('pagehide', () => {
    closing = true;
    clearInterval(watchdog);
    clearTimeout(reconnectTimer);
    socket?.close();
});


const directions = {stop:'Ferme', forward:'Avanti', reverse:'Indietro', left:'Sinistra',
    right:'Destra', turn_left:'Rotazione a sinistra', turn_right:'Rotazione a destra'};
let driveSocket = null;
function releaseDrive() {
    const ws = driveSocket;
    driveSocket = null;
    ws?.close();
}
function holdDrive(button) {
    if (videoFailed || driveSocket || button.disabled || Date.now() - lastMessage > 1500) return;
    const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/drive`);
    driveSocket = ws;
    ws.onmessage = event => {
        if (driveSocket !== ws || videoFailed || document.hidden || button.disabled || Date.now()-lastMessage > 1500) {
            ws.close();
            return;
        }
        ws.send(JSON.stringify({tick: JSON.parse(event.data).tick, action: button.dataset.drive}));
    };
    ws.onclose = event => {
        if (driveSocket === ws) driveSocket = null;
        if (event.code === 1013) message('Controller occupato o seriale non disponibile');
    };
}
document.querySelectorAll('[data-drive]').forEach(button => {
    button.addEventListener('pointerdown', event => {
        if (event.button !== 0 || !event.isPrimary) return;
        button.setPointerCapture(event.pointerId);
        holdDrive(button);
    });
    for (const name of ['pointerup', 'pointercancel', 'lostpointercapture', 'blur'])
        button.addEventListener(name, releaseDrive);
    button.addEventListener('keydown', event => {
        if (!event.repeat && [' ', 'Enter'].includes(event.key)) {
            event.preventDefault();
            holdDrive(button);
        }
    });
    button.addEventListener('keyup', releaseDrive);
});
window.addEventListener('blur', releaseDrive);
window.addEventListener('pagehide', releaseDrive);
document.addEventListener('visibilitychange', () => { if (document.hidden) releaseDrive(); });
byId('drive-stop').onclick = async () => {
    releaseDrive();
    try { await trackingRequest('/api/drive/stop'); }
    catch (error) { message(error.message); }
};
const video = byId('live-video');
let videoFailed = false;
video.onerror = () => { videoFailed = true; releaseDrive(); setText('video-message', 'Stream interrotto. Premi Ricollega video.'); };
video.onload = () => { videoFailed = false; setText('video-message', ''); };
byId('refresh-video').onclick = () => { releaseDrive(); videoFailed = false; video.src = '/video_feed?t=' + Date.now(); };
let powerPending = false;
let jogPending = false;

function instrumentStatus(data) {
    const stopped = !data || powerPending || data.shutting_down;
    const manual = !stopped && data.tracking?.actuation === 'enabled' && data.tracking.mode === 'IDLE';
    document.querySelectorAll('[data-jog]').forEach(button => { button.disabled = !manual || jogPending; });
    const tracking = data?.tracking;
    setText('jog-state', manual ? 'Un piccolo movimento per pressione'
        : tracking && tracking.mode !== 'IDLE' ? 'Ferma il tracking per comandare la gimbal'
        : 'Controllo manuale indisponibile');
    byId('power-off').disabled = Boolean(stopped);
    if (data?.shutting_down) setText('power-state', 'Spegnimento del Raspberry in corso…');
    const imu = data?.inclination;
    for (const axis of ['roll', 'pitch']) {
        const angle = imu?.[axis];
        const available = imu?.online && Number.isFinite(angle);
        byId(axis + '-vehicle').style.visibility = available ? 'visible' : 'hidden';
        const rotation = axis === 'pitch' ? -angle : angle;
        if (available) byId(axis + '-vehicle').setAttribute('transform', 'rotate(' + rotation + ' 100 80)');
        setText(axis + '-degrees', available ? angle.toFixed(1).replace('.', ',') + '°' : '—');
    }
    byId('inclination-zero').disabled = Boolean(stopped || !imu?.online);
    setText('inclination-state', imu?.online ? 'GY-521 · sul telaio' : 'GY-521 · lettura indisponibile');
}

document.querySelectorAll('[data-jog]').forEach(button => {
    button.addEventListener('click', async () => {
        if (button.disabled || jogPending) return;
        jogPending = true;
        try {
            await trackingRequest('/api/gimbal/jog', {direction: button.dataset.jog});
        } catch (error) { message(error.message); }
        finally { jogPending = false; }
    });
});
byId('inclination-zero').onclick = async () => {
    try { await trackingRequest('/api/inclination/zero'); }
    catch (error) { message(error.message); }
};
byId('power-off').onclick = async () => {
    if (powerPending || !window.confirm('Fermare i motori e spegnere il Raspberry Pi?')) return;
    powerPending = true;
    releaseDrive();
    instrumentStatus(null);
    setText('power-state', 'Invio del comando di spegnimento…');
    try {
        await trackingRequest('/api/system/shutdown', {confirm: 'shutdown'});
        setText('power-state', 'Spegnimento del Raspberry in corso…');
    } catch (error) {
        powerPending = false;
        setText('power-state', error.message);
    }
};
connection(false);
connectWebSocket();
