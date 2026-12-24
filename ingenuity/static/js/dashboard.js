/* Versioned selections: never use an index against a different detection batch. */
const byId = id => document.getElementById(id);
const setText = (id, text) => { const el = byId(id); if (el && el.textContent !== text) el.textContent = text; };
let lastMessage = 0;
let reconnectTimer;
let socket;
let closing = false;

let powerPending = false;
let videoFailed = false;
let auto = false;
let switching = false;
let selecting = false;
let latest = null;
const changes = new Map();
const held = new Map();
const video = byId('live-video');
const modeSwitch = byId('mode-switch');

function logEvent(source, text, warning = false, date = new Date()) {
    const list = byId('events');
    const row = document.createElement('li');
    if (warning) row.className = 'warning';
    const time = document.createElement('time');
    time.textContent = date.toLocaleTimeString('it-IT');
    const label = document.createElement('b');
    label.textContent = source;
    const value = document.createElement('span');
    value.textContent = text;
    row.append(time, label, value);
    list.prepend(row);
    if (list.children.length > 100) list.lastChild.remove();
}
function changed(key, source, text, warning = false) {
    if (changes.get(key) === text) return;
    changes.set(key, text);
    if (text) logEvent(source, text, warning);
}
byId('clear-log').onclick = () => byId('events').replaceChildren();
function message(text) {
    setText('tracking-message', text);
    changed('message', 'Sistema', text);
}
const jogNames = {left: 'Pan sinistra', right: 'Pan destra', up: 'Tilt su', down: 'Tilt giù'};
function manualCommand(tracking) {
    return jogNames[tracking.manual_direction] || (tracking.pan_speed ? 'Pan manuale' : 'Tilt manuale');
}
function report(data) {
    const camera = data.camera_data;
    const drive = data.drive;
    const tracking = data.tracking;
    for (const entry of data.events ?? []) {
        logEvent('Server', entry.message, true, new Date(entry.time * 1000));
    }
    changed('camera', 'Video', camera.online ? 'Videocamera online' : 'Videocamera offline', !camera.online);
    changed('ai', 'Visione', camera.ai_online ? 'Rilevamento attivo' : 'IA offline', !camera.ai_online);
    changed('drive', 'Guida', directions[drive.action] + ' · ' + drive.mode, drive.mode === 'errore');
    changed('reason', 'Guida', drive.reason);
    changed('tracking', 'Gimbal', tracking.mode + (tracking.target ? ' · ' + tracking.target.class : ''));
    changed('signal', 'Buzzer', data.signals?.sound);
    const manual = tracking.mode === 'IDLE' && (tracking.pan_speed || tracking.tilt_speed);
    changed('manual', 'Gimbal', manual ? manualCommand(tracking) + ' · ' + Math.round(manual * 100) + '%' : '');
    const pulse = tracking.last_correction;
    if (pulse && changes.get('correction') !== pulse.id) {
        changes.set('correction', pulse.id);
        const commands = [];
        if (pulse.pan_ms) commands.push('Pan ' + pulse.pan_pct + '% · ' + pulse.pan_ms + ' ms');
        if (pulse.tilt_ms) commands.push('Tilt ' + pulse.tilt_pct + '% · ' + pulse.tilt_ms + ' ms');
        if (commands.length) logEvent('Tracking', commands.join(' / '));
    }
    changed('imu', 'Assetto', data.inclination?.online ? 'GY-521 online' : 'GY-521 offline');
    changed('low', 'Energia', data.signals?.low ? 'Batteria bassa' : '', true);
    changed('range', 'Sonar', drive.range_cm > 0 && drive.range_cm < 40 ? 'Ostacolo sotto i 40 cm' : '', true);
}

function connection(online) {
    if (online || changes.has('connection')) {
        changed('connection', 'Rete', online ? 'Telemetria connessa' : 'Telemetria assente', !online);
    }
    setText('connection-status', online ? 'Online' : 'Offline');
    byId('connection-status')?.classList.toggle('connected', online);
    byId('connection-status')?.classList.toggle('disconnected', !online);
    if (!online) {
        latest = null;
        lastMessage = 0;
        modeSwitch.disabled = true;
        setText('stream-state', 'Offline');
        document.querySelectorAll('.telemetry dd, .highlights strong').forEach(el => { el.textContent = '—'; });
        renderSignals(null);
        instrumentStatus(null);
        releaseAll();
        document.querySelectorAll('[data-drive]').forEach(button => { button.disabled = true; });
        resetObjects();
        setText('drive-message', 'Telemetria non disponibile');
        setText('camera-status', 'stato sconosciuto');
        setText('ai-status', 'stato sconosciuto');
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
const tone = byId('tone');
let tuning = false;
tone.onchange = async () => {
    tuning = true;
    tone.disabled = true;
    try {
        const result = await trackingRequest('/api/signals/obstacle-tone', {hz: Number(tone.value)});
        setText('signal-error', '');
        logEvent('Buzzer', 'Clacson e ostacoli · ' + result.alert_hz + ' Hz');
    } catch (error) {
        setText('signal-error', error.message);
    } finally {
        tuning = false;
    }
};
function renderSignals(state, stopping = false) {
    const ready = state?.ready && !stopping && !powerPending;
    setText('signal-state', !state || stopping || powerPending ? '—' :
        ready ? 'Pronti' : state.enabled ? 'Errore GPIO' : 'Disattivati');
    const lights = Boolean(state?.lights_enabled);
    byId('tone-control').hidden = !ready || state.buzzer_type !== 'passive';
    tone.disabled = !ready || tuning;
    if (ready && !tuning && state.alert_hz && document.activeElement !== tone) {
        const value = String(state.alert_hz);
        if (!Array.from(tone.options).some(option => option.value === value)) {
            tone.add(new Option(value + ' Hz', value));
        }
        if (tone.value !== value) tone.value = value;
    }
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
        const key = button.dataset.signal;
        button.disabled = !ready || (key !== 'beep' && signalBusy);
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
    if (button.dataset.signal === 'beep') return;
    button.onclick = async () => {
        if (signalBusy || button.disabled || powerPending || Date.now() - lastMessage > 3000) return;
        const key = button.dataset.signal;
        const action = key === 'auto' ? key : key + (button.getAttribute('aria-pressed') === 'true' ? '_off' : '_on');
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
const slots = new TargetSlots();
const objectList = byId('ai-object-list');
const rows = new Map();

function resetObjects() {
    slots.reset();
    rows.clear();
    setText('target-count', '');
    objectList.replaceChildren();
    objectList.scrollTop = 0;
}

function createObjectRow(track) {
    const row = document.createElement('div');
    row.className = 'ai-object-item';
    row.style.gridRow = String(track.slot + 1);
    const label = document.createElement('span');
    const button = document.createElement('button');
    button.className = 'tracking-button';
    button.type = 'button';
    button.textContent = 'SEGUI';
    let pressed;
    button.addEventListener('pointerdown', () => { pressed = track.selection; });
    button.addEventListener('pointercancel', () => { pressed = null; });
    button.addEventListener('click', async event => {
        // Freeze both fields, not just the version, while the finger is down.
        const selection = event.detail ? pressed : track.selection;
        pressed = null;
        if (!selection || !track.selection || !rows.has(track) || !auto || switching ||
            selecting || !available(button) || !latest.camera_data.ai_online) return;
        releaseAll();
        selecting = true;
        modeSwitch.disabled = true;
        button.disabled = true;
        try {
            const result = await trackingRequest('/api/tracking/select', selection);
            setText('tracking-status', result.tracking.mode);
            message('Bersaglio selezionato');
        } catch (error) { message(error.message); }
        finally { selecting = false; }
    });
    row.append(label, button);
    rows.set(track, row);
    objectList.append(row);
    return row;
}

function updateObjects(camera, tracking) {
    if (!auto || switching) return;
    if (!camera.ai_online) {
        if (slots.version !== null) resetObjects();
        objectList.dataset.empty = 'Rilevamento non disponibile';
        return;
    }
    slots.update(camera.version, camera.objects ?? [], performance.now());
    const visible = slots.rows();
    const present = new Set(visible);
    let removed = false;
    for (const [track, row] of rows) {
        if (!present.has(track)) {
            removed = true;
            row.remove();
            rows.delete(track);
        }
    }
    setText('target-count', visible.length ? String(visible.length) : '');
    objectList.dataset.empty = slots.tracks.length ? 'Verifica in corso…' : 'Nessun oggetto rilevato';
    for (const track of visible) {
        const row = rows.get(track) ?? createObjectRow(track);
        const object = track.object;
        const confidence = (Number(object.confidence) * 100).toFixed(0) + '%';
        const text = object.class + ' · ' + (track.selection ? confidence : 'in attesa');
        if (row.firstChild.textContent !== text) row.firstChild.textContent = text;
        row.classList.toggle('waiting', !track.selection);
        row.lastChild.disabled = !track.selection || selecting || tracking.actuation !== 'enabled'
            || powerPending || latest.shutting_down;
    }
    // Keep occupied rows fixed. Scroll only if expired rows left the entire
    // viewport empty (e.g. the last of six objects is the only one left).
    if (removed && visible.length && !objectList.matches(':active')) {
        const bounds = objectList.getBoundingClientRect();
        const inView = visible.some(track => {
            const rect = rows.get(track).getBoundingClientRect();
            return rect.bottom > bounds.top + 1 && rect.top < bounds.bottom - 1;
        });
        if (!inView) {
            const first = rows.get(visible[0]).getBoundingClientRect();
            objectList.scrollTop += first.top - bounds.top;
        }
    }
}

function updateDashboard(data) {
    lastMessage = Date.now();
    latest = data;
    connection(true);
    report(data);
    if (!switching && data.tracking.mode !== 'IDLE' && !auto) setMode(true);
    modeSwitch.disabled = switching || selecting || powerPending || data.shutting_down;
    if (data.shutting_down) releaseAll();
    renderSignals(data.signals, data.shutting_down);
    instrumentStatus(data);
    setText('cpu-value', `${Number(data.cpu).toFixed(1)}%`);
    setText('ram-value', `${Number(data.ram).toFixed(1)}%`);
    setText('temperature-value', data.temperature == null ? '--' : `${Number(data.temperature).toFixed(1)} °C`);
    const seconds = Math.max(0, Number(data.uptime) || 0);
    setText('uptime-value', `${Math.floor(seconds / 86400)}g ${Math.floor(seconds / 3600) % 24}h ${Math.floor(seconds / 60) % 60}m`);
    setText('network-ip', data.ip ?? '--');
    setText('hostname', data.hostname ?? '—');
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
    for (const axis of ['pan', 'tilt']) {
        const value = tracking[axis + '_speed'];
        setText(axis + '-speed', Number.isFinite(value) ? Math.round(value * 100) + ' %' : 'N/D');
    }
    byId('distance').classList.toggle('warning', drive.range_cm > 0 && drive.range_cm < 40);
    byId('charge').classList.toggle('warning', Boolean(data.signals?.low));
    setText('target-name', tracking.target?.class ?? '—');
    const obs = tracking.observation;
    setText('aim-offset', obs ? obs.dx_px + ' / ' + obs.dy_px + ' px' : '—');
    setText('aim-age', obs ? obs.age_ms + ' ms' : '—');
    const trackingActive = tracking.mode === 'TRACKING';
    setText('aim-samples', trackingActive ? String(tracking.samples_1s ?? '—') : '—');
    setText('aim-detail', trackingActive ? String(tracking.detail_samples_1s ?? '—') : '—');
    setText('face-detector', camera.face_enabled ? camera.face_detector : 'Disattivato');
    setText('stream-state', videoFailed || !camera.online ? 'Offline' : 'Live · ' + Number(camera.fps ?? 0).toFixed(1) + ' FPS');
    setText('disk', data.disk + '%');
    setText('video-fps', Number(camera.fps ?? 0).toFixed(1) + ' FPS');
    setText('drive-mode', drive.mode ?? '—');
    setText('motors-status', directions[drive.action] ?? '—');
    setText('drive-message', drive.reason);
    document.querySelectorAll('[data-drive]').forEach(button => {
        button.disabled = switching || powerPending || data.shutting_down || drive.mode === 'errore'
            || videoFailed || !camera.online || (button.dataset.drive === 'approach'
                ? !auto || tracking.mode !== 'TRACKING' || Boolean(tracking.error)
                  || Boolean(tracking.control_reason?.startsWith('face_'))
                : auto || tracking.mode !== 'IDLE');
    });
    setText('camera-status', camera.online ? 'online' : 'offline');
    byId('camera-status')?.classList.toggle('status-ok', Boolean(camera.online));
    setText('ai-status', camera.ai_online ? 'online' : 'offline');
    setText('ai-objects', `${camera.objects?.length ?? 0} oggetti`);
    setText('ai-inference-fps', `${Number(camera.inference_fps ?? 0).toFixed(1)} FPS`);
    setText('tracking-status', tracking.mode ?? 'IDLE');
    if (tracking.mode === 'TRACKING' && !tracking.reason && !tracking.error && !camera.ai_error && !camera.camera_error) {
        message(camera.face_error ? 'Rilevamento volto non disponibile: ' + camera.face_error
            : tracking.control_reason === 'face_edge' ? 'Volto al bordo · recupero orizzontale'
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
    for (const [device, active] of held) if (active.button.disabled) release(device);
}
function connectWebSocket() {
    if (closing) return;
    const current = socket = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/status`);
    socket.onmessage = event => {
        if (current !== socket || closing) return;
        try { updateDashboard(JSON.parse(event.data)); }
        catch (error) { message(`Telemetria non valida: ${error.message}`); }
    };
    socket.onclose = event => {
        if (current !== socket) return;
        connection(false);
        if (event.code === 1008) { location.assign('/login'); return; }
        if (!closing) reconnectTimer = setTimeout(connectWebSocket, 2000);
    };
    socket.onerror = () => current.close();
}
setInterval(() => {
    if (lastMessage && Date.now() - lastMessage > 1500) { connection(false); socket?.close(); }
}, 250);
window.addEventListener('pagehide', () => {
    closing = true;
    releaseAll();
    clearTimeout(reconnectTimer);
    socket?.close();
});


const directions = {stop:'Ferme', forward:'Avanti', reverse:'Indietro', left:'Sinistra',
    right:'Destra', turn_left:'Rotazione a sinistra', turn_right:'Rotazione a destra'};
function setMode(automatic) {
    releaseAll();
    auto = automatic;
    modeSwitch.setAttribute('aria-checked', String(auto));
    byId('manual').hidden = auto;
    byId('automatic').hidden = !auto;
    document.querySelector('.control-body').scrollTop = 0;
    resetObjects();
    message('');
    logEvent('Guida', auto ? 'Modalità automatica' : 'Modalità manuale');
}

async function stopAndSwitch(automatic) {
    releaseAll();
    if (switching) return;
    switching = true;
    modeSwitch.disabled = true;
    try {
        await trackingRequest('/api/stop');
        setMode(automatic);
        logEvent('Sistema', 'Arresto confermato');
    } catch (error) {
        message('STOP non confermato · ' + error.message);
    } finally {
        switching = false;
    }
}
modeSwitch.onclick = () => stopAndSwitch(!auto);
byId('drive-stop').onclick = byId('tracking-stop').onclick = () => stopAndSwitch(false);

function release(device) {
    const active = held.get(device);
    if (!active) return;
    held.delete(device);
    active.button.classList.remove('held');
    active.ws.close();
}
function releaseAll() {
    for (const device of held.keys()) release(device);
}
function available(button) {
    return !button.disabled && !switching && !powerPending && !document.hidden &&
        latest && !latest.shutting_down && Date.now() - lastMessage < 1500 &&
        (!button.dataset.drive || !videoFailed);
}
function hold(device, button, pointerId) {
    if (held.has(device) || !available(button)) return;
    const action = button.dataset.drive || button.dataset.jog || 'horn';
    const path = device === 'drive' ? '/ws/drive' : '/ws/hold/' + action;
    const ws = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + path);
    const active = {ws, button, pointerId};
    held.set(device, active);
    button.classList.add('held');
    ws.onmessage = event => {
        if (held.get(device) !== active) return;
        if (!available(button) || ws.readyState !== WebSocket.OPEN) {
            release(device);
            return;
        }
        ws.send(JSON.stringify({tick: JSON.parse(event.data).tick, action}));
    };
    ws.onclose = event => {
        if (held.get(device) !== active) return;
        release(device);
        if (event.code === 1013) message('Comando occupato o non disponibile');
        else if (device !== 'drive') message('Comando interrotto. Premi di nuovo.');
    };
}
document.querySelectorAll('[data-drive], [data-jog], [data-signal="beep"]').forEach(button => {
    const device = button.dataset.drive ? 'drive' : button.dataset.jog ? 'gimbal' : 'horn';
    function owns(pointerId) {
        const active = held.get(device);
        return active?.button === button && active.pointerId === pointerId;
    }
    button.addEventListener('contextmenu', event => event.preventDefault());
    button.addEventListener('pointerdown', event => {
        if (event.button !== 0 || !available(button) || held.has(device)) return;
        event.preventDefault();
        button.setPointerCapture(event.pointerId);
        hold(device, button, event.pointerId);
    });
    button.addEventListener('pointermove', event => {
        if (!owns(event.pointerId)) return;
        const box = button.getBoundingClientRect();
        if (!event.buttons || event.clientX < box.left || event.clientX > box.right ||
            event.clientY < box.top || event.clientY > box.bottom) release(device);
    });
    for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) {
        button.addEventListener(name, event => { if (owns(event.pointerId)) release(device); });
    }
    button.addEventListener('keydown', event => {
        if (![' ', 'Enter'].includes(event.key)) return;
        event.preventDefault();
        if (!event.repeat) hold(device, button, event.key);
    });
    button.addEventListener('keyup', event => { if (owns(event.key)) release(device); });
    button.addEventListener('blur', () => { if (held.get(device)?.button === button) release(device); });
});
window.addEventListener('blur', releaseAll);
window.addEventListener('orientationchange', releaseAll);
document.addEventListener('visibilitychange', () => { if (document.hidden) releaseAll(); });
window.addEventListener('pageshow', event => {
    if (event.persisted) {
        clearTimeout(reconnectTimer);
        closing = false;
        connectWebSocket();
        video.src = '/video_feed?t=' + Date.now();
    }
});
video.onerror = () => {
    videoFailed = true;
    release('drive');
    video.hidden = true;
    setText('video-message', 'Video non disponibile. Tocca ↶ per ricollegarti.');
    changed('stream', 'Video', 'Stream interrotto', true);
};
video.onload = () => {
    if (!videoFailed && changes.get('stream') === 'Stream connesso') return;
    videoFailed = false;
    video.hidden = false;
    setText('video-message', '');
    changed('stream', 'Video', 'Stream connesso');
};
byId('refresh-video').onclick = () => {
    release('drive');
    video.src = '/video_feed?t=' + Date.now();
};
function instrumentStatus(data) {
    const stopped = !data || powerPending || data.shutting_down;
    const manual = !stopped && !auto && !switching && data.tracking?.actuation === 'enabled' && data.tracking.mode === 'IDLE';
    document.querySelectorAll('[data-jog]').forEach(button => { button.disabled = !manual; });
    const tracking = data?.tracking;
    const speed = tracking?.pan_speed || tracking?.tilt_speed;
    setText('jog-command', manual && speed ? (speed > 0 ? '+' : '') + Math.round(speed * 100) + '%' : '');
    setText('jog-state', manual && speed ? manualCommand(tracking)
        : manual ? 'Tieni premuto per muovere'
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

byId('inclination-zero').onclick = async () => {
    try { await trackingRequest('/api/inclination/zero'); logEvent('Assetto', 'Inclinometro azzerato'); }
    catch (error) { message(error.message); }
};
byId('power-off').onclick = async () => {
    if (powerPending || !window.confirm('Fermare i motori e spegnere il Raspberry Pi?')) return;
    powerPending = true;
    releaseAll();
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
video.src = '/video_feed';
