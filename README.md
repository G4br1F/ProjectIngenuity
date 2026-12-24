# Project Ingenuity

Dashboard FastAPI, video Picamera2/IMX708 e tracking selezionato dall'utente con gimbal a servo **a rotazione continua**. L'implementazione attiva è in `ingenuity/`; `app.main:app` è un alias del server. Nessun dispositivo viene aperto importando il server.

## Installazione sul Raspberry Pi

Usare un sistema con Picamera2/libcamera funzionanti e Python >= 3.11. Su Raspberry Pi OS installare Picamera2 dai pacchetti di sistema, evitando copie libcamera incompatibili dal package manager Python:

```bash
sudo apt update
sudo apt install python3-picamera2 python3-venv opencv-data
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
python -c 'import secrets; print(secrets.token_urlsafe(48))'
```

Inserire il valore generato in `JWT_SECRET` e impostare una password non vuota in `ROBOT_PASSWORD`. È supportato anche `ROBOT_PASSWORD_HASH` (Argon2), che ha precedenza sulla password in chiaro. `.env` rimane escluso da Git. Abilitare I²C e verificare che il dispositivo PCA9685 sia collegato correttamente prima del test gimbal.

`requirements.txt` usa le dipendenze dichiarate in `pyproject.toml`, senza il vecchio elenco di pacchetti CUDA/NVIDIA. Non installare contemporaneamente le varianti `opencv-python` e `opencv-python-headless` nello stesso ambiente: espongono entrambe `cv2`. Ultralytics richiede comunque PyTorch; verificare disponibilità dei pacchetti ARM64 e spazio libero. L'installazione hardware completa non è verificabile su un host privo del Raspberry.

Ingenuity usa OpenCV 4.x. Il rilevatore principale YuNet e il modello ONNX si installano con il progetto. La modalità alternativa `FACE_DETECTOR=haar` usa `cv2.CascadeClassifier`. Per aggiornare un ambiente esistente che usa `opencv-python` 5.x, eseguire dalla directory del progetto:

```bash
.venv/bin/python -m pip install --only-binary=:all: 'opencv-python>=4.10,<5'
.venv/bin/python -c "import cv2; c = cv2.CascadeClassifier('/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml'); assert not c.empty(), 'XML non caricato'; print(cv2.__version__, 'XML caricato')"
```

## Modello NCNN

I pesi sono esclusi da Git. Esportare un modello compatibile con la versione Ultralytics installata, anche su un altro computer, e copiare **l'intera directory** nel repository:

```bash
yolo export model=yolo26n.pt format=ncnn imgsz=320
```

Sono necessari `model.ncnn.param`, `model.ncnn.bin` e `metadata.yaml` dentro `yolo26n_ncnn_model/`. In alternativa impostare `YOLO_MODEL_PATH` a un percorso assoluto. `YOLO_IMGSZ` deve corrispondere alle dimensioni quadrate dell'esportazione. Il codice verifica i metadati e mantiene il video disponibile con IA offline se il modello manca o è incompatibile.

La pipeline passa il frame BGR pulito a Ultralytics, che preserva il rapporto d'aspetto e restituisce coordinate sull'immagine originale. `INFERENCE_INTERVAL=0.25` indica l'intervallo minimo tra gli inizi delle inferenze, non garantisce 4 FPS sul Raspberry. Se il tempo d'inferenza supera 1,5 secondi, il risultato viene scartato e la gimbal resta ferma. `python ncnn_benchmark.py` misura il percorso reale di inferenza, includendo preprocessing e postprocessing.

## Avvio

Dalla directory del progetto:

```bash
source .venv/bin/activate
python main.py
# equivalente:
python -m uvicorn ingenuity.web.server:app --host 0.0.0.0 --port 8000 --workers 1
```

Usare **un solo processo worker**, senza `--reload` quando si controlla l'hardware. La camera e la gimbal appartengono al lifespan del server e vengono rilasciate allo spegnimento. Un errore hardware lascia disponibile la dashboard autenticata per la diagnosi. Se si usa HTTPS impostare `COOKIE_SECURE=1`; per HTTP locale resta `0`. Configurare correttamente il proxy fidato se HTTPS termina a monte.

## Tracking gimbal

- PAN sul canale **0**, TILT sul canale **2**. Neutri iniziali: **1500 µs** per entrambi gli assi, configurabili tramite `.env`.
- `pan()` e `tilt()` ricevono una **velocità normalizzata tra -1 e +1**, mai un angolo. Valori non finiti o fuori intervallo vengono rifiutati. `center()` disabilita il PWM, non posiziona il servo.
- La dashboard invia indice **e versione** dell'elenco. Quando l’elenco cambia, il server recupera la versione visualizzata e verifica il bersaglio sul fotogramma corrente. Se la selezione è scaduta o ambigua, la rifiuta mantenendo l’eventuale tracking già attivo.
- Il bersaglio viene associato per classe, distanza e variazione di dimensione. Se due candidati sono troppo simili, il sistema si ferma anziché scegliere arbitrariamente. Non è un identificatore biometrico o una garanzia d'identità durante occlusioni/incroci.
- Il controllore verifica le scadenze ogni 5 ms nominali e abbrevia l’attesa quando un impulso sta per terminare. Il pan normalmente usa 20–26 ms sul volto e fino a 35 ms sugli altri oggetti. Al bordo il pan può usare 40 ms se un volto confermato si allontana dal centro con continuità, oppure se entro 1,2 s rimane almeno il 90% dello scarto sullo stesso lato senza rientro significativo.
- Il tilt automatico parte da 20 ms, oppure 40 ms quando lo scarto raggiunge il 55% della semialtezza. Se nuove misure dopo l’assestamento confermano almeno il 90% dello scarto sullo stesso lato entro 1,2 s, il passo successivo può durare 20 ms in più (massimo 60 ms). L’inversione sul volto e il confronto visivo senza nuova conferma del rilevatore restano limitati a 20 ms. Il software non prolunga mai un impulso attivo.
- Ogni asse si ferma alla propria scadenza, all’ingresso in zona centrale o all’attraversamento del centro. Se una nuova immagine durante il movimento mostra che lo scarto verticale si è più che dimezzato ed è sotto il 30% della semialtezza, il controllore interrompe prima l’impulso. Le variazioni dello scarto includono i movimenti del soggetto e della camera.
- Se il soggetto si sposta con regolarità, il controllore può anticipare la correzione. Usa più misure distinte di età massima 160 ms e verifica che un singolo salto non determini quasi tutto lo spostamento. Vicino al centro richiede una tendenza più lunga. Un volto mantenuto soltanto per somiglianza visiva dopo una mancata rilevazione non attiva la risposta rapida.
- Sul volto i due assi normalmente si alternano. In diagonale possono partire insieme se entrambi gli scarti crescono in modo coerente. Dopo una correzione sul volto, l’attesa per il pan può scendere da 120 a 60 ms. Dopo un impulso di tilt, anche in diagonale, il controllore attende 180 ms prima di raccogliere nuove conferme. Le velocità osservate prima della rotazione vengono scartate.
- Per invertire il verso sul volto, ogni asse attende normalmente almeno 340 ms di osservazioni coerenti. Una traiettoria che si allontana dal centro sul lato opposto può anticipare l’inversione. Una correzione sull’altro asse conserva il tempo di attesa già trascorso, ma servono nuove conferme a camera ferma. L’inversione verticale usa il comando della direzione richiesta con la durata minima.
- Su entrambi gli assi, se il soggetto si sta già avvicinando al centro, il controllore stima se entrerà nella zona centrale entro il ritardo di acquisizione più 150 ms, con un limite complessivo di 300 ms. In quel caso rimanda la correzione e rivaluta la prossima misura. Le durate e i limiti PWM restano invariati.
- Agli incroci tra soggetti della stessa classe, se la traiettoria confermata e la vicinanza all’ultima posizione indicano candidati diversi, il controllore sospende l’inseguimento. Dopo un’ambiguità può usare la traiettoria per riassociare il bersaglio, ma sospende gli impulsi predittivi fino a una nuova conferma. Un movimento della camera invalida la vecchia previsione.
- In assenza di una traiettoria coerente, dopo il centraggio orizzontale il pan resta fermo entro il 14% della semilarghezza (circa 67 pixel a 960 px). Per una deriva moderata oltre questa soglia servono più immagini coerenti per almeno 160 ms. Uno spostamento oltre il 25% può ottenere una correzione dopo due osservazioni coerenti.
- La freschezza è misurata dall'acquisizione del frame, includendo il tempo d'inferenza. STOP e comandi vengono serializzati; dopo la risposta STOP non vengono emessi nuovi movimenti senza un'altra selezione.
- Quando il volto entra nel 20% laterale dell’immagine, il pan ha priorità sulla prima piccola correzione verticale. Se il volto resta sul lato, i due assi riprendono ad alternarsi. Un dettaglio verificato può mantenere il volto parzialmente tagliato se ne resta visibile almeno il 60% per ciascuna dimensione. Per una sola persona il tracker può accettare anche un riquadro che si restringe sullo stesso margine e resta sovrapposto a quello precedente.
- Se il volto appena confermato scompare sul lato e la stessa persona resta visibile sul bordo, è consentito un solo passo orizzontale di 20 ms con una nuova misura del corpo. La correzione è esclusa con più persone, immagini scadute o associazioni ambigue. Il corpo da solo non autorizza il tilt o l’avvicinamento assistito.
- In `LOST`, il tracker prevede una posizione per il riaggancio fino a tre secondi. Una perdita recente con velocità coerente può autorizzare un singolo impulso orizzontale di 20 ms entro 500 ms dall'ultima osservazione. L'impulso viene escluso se il bersaglio è ambiguo, la camera ha appena corretto o la posizione prevista è al limite dell'inquadratura.
- `PAN_DIRECTION=-1` mantiene il verso del codice precedente. Invertire a `1` se il movimento allontana il bersaglio dal centro.
- Per il montaggio calibrato di Ingenuity, `TRACK_TILT_ENABLED=1` e `TRACK_FACE_ENABLED=1` sono i valori predefiniti. I valori già presenti nel file `.env` o nel servizio hanno precedenza. Su un montaggio diverso si può disabilitare il tilt durante la calibrazione.

Per diagnosticare il centraggio, aprire **Telemetria → Visione**. **Scarto X / Y** indica la distanza in pixel tra il punto seguito e il centro dell’immagine. X è positivo verso destra e Y verso il basso. **Età misura** indica i millisecondi trascorsi dall’acquisizione dell’immagine usata dal controllore, inclusa l’eventuale misura visiva tra due inferenze. I valori sono disponibili anche in `tracking.observation` su `/api/tracking/status` e scompaiono dopo 450 ms o alla perdita del bersaglio. Un trattino indica un dato indisponibile.

**Misure/s** conta le posizioni distinte e valide ricevute nell’ultimo secondo dal controllore. **Dal video** indica quante di queste provengono dal confronto visivo tra due inferenze. Le misure durante l’attesa di assestamento sono escluse. I campi API sono `tracking.samples_1s` e `tracking.detail_samples_1s`. A bersaglio fermo e ben illuminato, se **Dal video** rimane a zero, le correzioni dipendono dalla sola cadenza delle inferenze. Verificare anche **Età misura** e **Inferenza**.

Per una verifica sul robot, selezionare un volto a telaio fermo e osservare prima il movimento orizzontale, poi quello verticale. Tornare verso il centro, fermarsi e controllare che il servo non inverta ripetutamente il verso. Ripetere con una breve occlusione. Se è attivo il rilevamento dei volti, anche l’avvicinamento assistito a una persona richiede un volto confermato e valido.

Con `FACE_DETECTOR=yunet` (default), si usa un ritaglio del riquadro di YOLO quando è visibile una sola persona, così il volto conserva più dettaglio. L'immagine passata al rilevatore ha lato massimo 384 px. Il riquadro ciano richiede due rilevazioni coerenti sulla stessa persona, confidenza di almeno 0,88 e punti facciali plausibili. Quando ti abbassi, un volto sotto il 72% dell’altezza del riquadro della persona (fino al 90%) è accettato soltanto se una rilevazione forte concorda con il dettaglio visivo del volto già confermato negli ultimi 550 ms e c’è una sola persona. Una rilevazione più debole può mantenere un volto già confermato quando posizione e geometria sono coerenti. Con una sola persona visibile si possono coprire fino a due rilevazioni mancanti confrontando un dettaglio del volto con l'immagine corrente, entro 550 ms dall'ultima conferma. Se il confronto fallisce, il tilt si ferma e resta possibile soltanto il breve recupero laterale descritto sopra. In caso di ambiguità si fermano entrambi gli assi. Un quadro verde `person` proviene da YOLO. In `/api/camera/status`, `face_detector` indica il metodo attivo e `face_source` vale `detected` o `visual` per i volti confermati.

Il modello YuNet 2023mar proviene da [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet). La licenza MIT si trova accanto al modello.

Tra due inferenze, la camera cerca un piccolo dettaglio del volto o dell'oggetto
selezionato nei fotogrammi puliti. Usa un ritaglio a metà risoluzione e verifica
che il risultato sia distinto dal secondo candidato. Se il confronto è vicino alla soglia, per dettagli sufficientemente grandi prova anche due dimensioni del riferimento (87% e 113%). I candidati in posizioni diverse e di qualità simile restano esclusi. Il riquadro del dettaglio selezionato segue l’ultima corrispondenza sul video senza modificare le coordinate originali di YOLO. Ogni inferenza rinnova il
riferimento. La finestra massima è di 600 ms e il controllore accetta un punto
intermedio vecchio al massimo 120 ms. Con poco contrasto o una corrispondenza
incerta rimangono disponibili le osservazioni YOLO e del rilevatore di volti.
Per oggetti in moto, due centri consecutivi permettono anche di associare una
nuova detection poco oltre il limite usuale di 180 px, fino a 270 px, se
posizione, classe e dimensioni sono coerenti e il candidato è univoco.

Questi servo non forniscono posizione assoluta: il software non può conoscere i finecorsa o il numero di giri dei cavi senza sensori aggiuntivi. I limiti temporali software non sostituiscono un arresto hardware in caso di processo bloccato, guasto I²C o alimentazione anomala.

### Prova sul robot

1. Arrestare eventuali altre istanze del server. Liberare la corsa dei cavi e sostenere la camera.
2. Eseguire `python test_neutral.py`: entrambi gli assi devono restare fermi. Regolare i neutri prima di procedere.
3. Avviare il server, accedere e selezionare un oggetto isolato. Verificare il verso PAN con il bersaglio poco fuori centro.
4. Premere STOP: conferma `IDLE` e assi fermi. Nascondere il bersaglio: deve comparire `LOST` e cessare il movimento.
5. Selezionare una persona e muoversi in diagonale. Verificare che pan e tilt riportino il volto verso il centro. Restare fermi e controllare che il pan mantenga la posizione. Ripetere con un oggetto che attraversa lateralmente l'inquadratura.

I file `test_*.py` alla radice e in `tests/` sono **prove manuali**, eseguibili esplicitamente e protette dal guard `__main__`. `test_pan_tracking.py` usa lo stesso controllore del server; non eseguirlo insieme al server. Le copie `.bak`, `.backup` e `.before-*` sono storiche e non vengono importate. `tracking_phase1.patch` è una proposta storica già superata, non una patch da applicare al codice attuale.

## Test automatici senza hardware

In un ambiente di sviluppo separato:

```bash
python -m pip install -e '.[test]'
python -m pytest
node --check ingenuity/static/js/dashboard.js
```

La suite predefinita è `tests/unit/`: camera, modello e gimbal simulati, autenticazione HTTP/WebSocket, selezioni obsolete, timeout, isteresi, STOP, pulizia risorse e salvataggio foto. Non apre periferiche reali. La convalida su IMX708, NCNN ARM64 e servi resta un passaggio distinto.

Documentazione di riferimento: [Picamera2](https://datasheets.raspberrypi.com/camera/picamera2-manual.pdf), [Ultralytics predict](https://docs.ultralytics.com/modes/predict/), [export NCNN](https://docs.ultralytics.com/modes/export/), [FastAPI lifespan](https://fastapi.tiangolo.com/advanced/events/).


## Cronologia delle tarature

Le sezioni seguenti documentano le versioni precedenti del controllore. I valori correnti e la procedura di prova si trovano sopra, in **Tracking gimbal**.

### Calibrazione hardware verificata il 8 novembre 2026

Sul PCA9685 di questo robot il clock di riferimento e impostato a 27.750.000 Hz:
con il valore nominale di 25 MHz un impulso richiesto da 1500 us misurava circa
1350 us. La misura Arduino dopo correzione e circa 1494–1501 us. Entrambi i servo
sono fermi a 1500 us. STOP disabilita il PWM, comportamento verificato sui servo
installati; non garantisce coppia di mantenimento o arresto in caso di bus guasto.
Questa calibrazione e specifica dell'hardware, non universale.

Il pan usa 1550 us nel verso positivo e 1415 us nel negativo. La durata e
proporzionale all'errore, da 25 a 60 ms, e torna al minimo dopo un'inversione.
Ogni movimento termina senza estensioni dovute a nuove detection. Prima di un
altro movimento serve un'immagine acquisita almeno 60 ms dopo l'arresto.
La zona centrale e l'isteresi restano attive. Le temporizzazioni dipendono dallo
scheduling Linux: non sono un arresto hardware garantito. Tilt disabilitato di
default: non e stata misurata la sua risposta nei due versi.

SEGUI risolve l'indice nel lotto originale mostrato dalla dashboard (storico
limitato a 32 lotti), ne verifica la freschezza e associa il bersaglio al lotto
corrente per classe, posizione e dimensioni. Rifiuta associazioni ambigue e dati
scaduti, senza annullare un inseguimento gia attivo. Nessun retry automatico
applica lo stesso indice a un lotto diverso. La grazia di riaggancio decorre dalla
perdita del bersaglio, non dall'acquisizione dell'ultima immagine valida.

Validazione software: test con clock, camera e servo simulati. Il controllo a
impulsi brevi richiede ancora verifica fisica di verso, overshoot e STOP sul robot.


### Riaggancio dopo detection intermittenti

La finestra di riaggancio e 3 secondi dalla prima perdita. Durante LOST i motori
restano fermi; non si allunga la validita delle immagini (sempre 1,5 secondi).
Oltre al limite di centro di 180 pixel, una detection della stessa classe puo
corrispondere se IoU >= 0,25 e lo spostamento non supera il 60% della diagonale
del riquadro precedente. Il filtro di rapporto delle aree resta 0,4–2,5.
Se piu candidati sono plausibili e uno richiede il criterio esteso, l'associazione
viene rifiutata. Sono euristiche geometriche, non identificazione della persona:
incroci e occlusioni possono ancora richiedere una selezione manuale.


### Stabilizzazione attorno al centro

Il pan usa la mediana degli ultimi tre errori normalizzati ammissibili. Servono
tre osservazioni coerenti sullo stesso lato vicino al centro (errore < 0,25),
due piu lontano. La stessa versione non viene contata due volte. STOP, perdita
e fine movimento azzerano le evidenze; un attraversamento del centro ripristina
l'isteresi di uscita. La zona centrale non viene allargata. Il filtro aggiunge
latenza dipendente dagli FPS di inferenza e deve essere verificato sul robot.


### Taratura a passi piu piccoli

Durata aggiornata: 20–35 ms in senso antiorario (1415 us) e 20–26,25 ms
in senso orario (1550 us). Restano la conferma temporale delle detection,
l'attesa di 60 ms dopo l'arresto e la richiesta di una nuova immagine successiva
all'attesa. Nessun movimento viene prolungato dall'arrivo di altre detection.
Questi sono tempi richiesti al software, non misure dello spostamento angolare:
la risposta meccanica e i ritardi dello scheduling vanno verificati sul robot.

### Tracking verticale calibrato (12 novembre 2026)

Collegamenti attuali: PAN canale 0, TILT canale 2. Sul tilt, neutro configurato
a 1500 us, salita a 1550 us (comando +0,20), discesa a 1425 us (-0,30).
Il test hardware alternato con 100 ms ha prodotto piccoli movimenti e arresto
alla disabilitazione del PWM; 50 ms non ha prodotto movimento visibile.
La calibrazione e specifica di questo montaggio. Non prova un guasto dei canali
1 o 2, ne la presenza di limiti angolari o feedback di posizione.

Per abilitare: TRACK_TILT_ENABLED=1, TILT_NEUTRAL_US=1500, TILT_DIRECTION=-1.
Il default resta disabilitato per installazioni non ancora calibrate.
Il segno -1 comanda salita quando il bersaglio e sopra il centro dell'immagine
(coordinata y minore) e discesa quando e sotto.

Il tilt usa impulsi richiesti di 100 ms, indipendenti dalla durata del pan.
Ciascun asse termina il proprio impulso se raggiunge la zona centrale,
attraversa il centro o scade il suo tempo. STOP, LOST, errore e shutdown fermano
entrambi. Non si prolunga un impulso all'arrivo di nuove detection.
Ogni asse usa la mediana delle ultime tre osservazioni e la conferma di due
campioni coerenti (tre vicino al centro). La stessa versione non conta due volte.
Dopo l'arresto di entrambi, occorre una nuova immagine acquisita almeno 60 ms
dopo l'arresto e nuova conferma: il movimento di un asse altera tutta la vista.
Il pan mantiene i comandi e le durate calibrate; durante un movimento combinato
attende anche la fine del tilt prima di autorizzare il movimento successivo.

Nessun blocco ai bordi laterali e stato reintrodotto. I test software simulano
gli assi; la prima prova integrata sul robot va fatta con corsa libera,
cavo non in tensione e STOP accessibile. Non ci sono encoder o finecorsa:
il software non conosce l'inclinazione assoluta e i tempi dipendono da Linux.

### Primo riferimento al volto (sperimentale)

TRACK_FACE_ENABLED=1 abilita il rilevatore frontale Haar di OpenCV, senza cambiare
il modello YOLO NCNN. Il default e 0. FACE_CASCADE_PATH permette di indicare
haarcascade_frontalface_default.xml; in assenza di override si cerca nei dati
di cv2 e in /usr/share/opencv4/haarcascades. Un file mancante o non valido appare
in camera_data.face_error: non installare un secondo OpenCV alla cieca.

Il rilevatore lavora una volta per inferenza YOLO, solo quando sono presenti
persone, su immagine ridotta a lato massimo 640. Non e riconoscimento di identita.
Ciascun volto deve ricadere in un solo riquadro persona e quella persona deve
avere un solo volto candidato. Ambiguita e assenza del volto sospendono entrambi
gli assi per la persona selezionata, senza rimuovere la selezione del corpo.
Al ritorno del volto servono nuove osservazioni coerenti. STOP resta immediato
rispetto al ciclo software, con i limiti I2C/Linux gia descritti.

Il riquadro e il centro del corpo restano usati dall'associazione del tracker.
Solo il controllo gimbal usa aim_center del volto; il video mostra il riquadro
volto e il punto di mira in ciano. Oggetti diversi dalle persone conservano
il centro originale. La dashboard distingue volto attivo, assente e ambiguo.

Questa prima fase NON cerca automaticamente verso l'alto quando sono visibili
solo le gambe e NON stima le spalle. Nessun volto non significa necessariamente
gambe visibili: puo essere profilo, occlusione o mancata detection. Il rilevatore
frontale puo perdere volti ruotati, piccoli o poco illuminati. Verificare precisione,
FPS di inferenza e temperatura sul Raspberry prima di introdurre una ricerca
verticale limitata. Per tornare al tracking del corpo impostare TRACK_FACE_ENABLED=0
e riavviare il servizio.

### ING-008 · Guida del telaio

In orizzontale la telemetria scorre a sinistra, il video rimane al centro e i comandi sono a destra. Se c'è spazio sotto il video, il registro mostra i cambi di stato e gli avvisi applicativi di Ingenuity. Il server conserva in memoria gli ultimi 50 avvisi e la pagina fino a 100 eventi. **Pulisci** agisce sulla pagina. Per i log completi del servizio usare `journalctl -u ingenuity-dashboard.service`.

- **Manuale** permette di guidare il telaio e muovere la gimbal. L'interruttore cambia pannello dopo aver fermato i comandi in corso.
- **Automatica** permette di selezionare un bersaglio con **SEGUI**. L’elenco scorre separatamente dai comandi. Per comparire, un oggetto deve essere riconosciuto in due aggiornamenti distinti consecutivi. Se scompare o l’associazione diventa ambigua, la riga resta al suo posto per 1,2 s dall’ultima conferma con **SEGUI** disabilitato. La gimbal segue il soggetto. Le ruote si muovono solo tenendo premuto il comando di avvicinamento assistito, con le verifiche sui sensori già previste. **Ferma tracking** riporta alla modalità manuale.
- **STOP** interrompe trazione, gimbal, tracking e clacson manuale. Gli avvisi automatici rimangono abilitati.
- Per la prima prova tenere sollevate le ruote, lasciare liberi i cavi e usare pressioni brevi. I servo a rotazione continua non misurano il fine corsa.

La dashboard apre un solo stream MJPEG. I pulsanti della guida richiedono pressione continua, con tastiera, mouse o touch. Senza DRIVE_PORT le ruote lavorano in simulazione. La perdita del collegamento, il rilascio del comando e STOP interrompono il rinnovo della velocità. Usare un solo worker Uvicorn.

Per l'hardware installare le dipendenze del progetto nel venv con
`python -m pip install -e '.[hardware]'`. Impostare nel file .env DRIVE_PORT al percorso stabile USB di Arduino e DRIVE_WHEEL_MAP alla sequenza fisica per M1…M4. Gli indici 1,2,3,4 indicano anteriore sinistra, anteriore destra, posteriore sinistra, posteriore destra in configurazione mecanum X. Un indice negativo inverte il verso. Verificare su supporto i quattro versi e il watchdog del firmware prima della prova a terra. La seriale usa 115200 baud, righe V con quattro RPM, limite 12 RPM e stop s. Nessun caricamento firmware automatico.

Il firmware può pubblicare su USB una riga di misure, per esempio
`SENS {"battery_v":7.6,"charge_pct":72,"range_cm":84,"pan_deg":-12}`.
Omettere i campi non misurati. Le misure di navigazione devono essere aggiornate entro 450 ms, quelle di batteria entro 5 s. Carica e tensione sono indipendenti. Angolo pan positivo verso destra rispetto al telaio, zero in avanti. La guida assistita associa il bersaglio selezionato, ruota per allinearsi e avanza solo con bersaglio fresco e spazio frontale oltre 45 cm. Senza le due misure di navigazione rimane in arresto. La distanza è quella del primo ostacolo frontale, non una distanza identificata dall'immagine. Per la prossima prova prevedere un sensore frontale solidale al telaio e un sensore assoluto sul pan. Gli encoder delle ruote potranno alimentare l'odometria.

### Inclinometro, gimbal manuale e spegnimento

La dashboard legge il GY-521 a 20 Hz dal bus I²C 6, indirizzo 0x68. Per installare le librerie nel venv usare
`.venv/bin/python -m pip install adafruit-extended-bus adafruit-circuitpython-mpu6050`.
Il sensore può essere assente durante l'avvio. Il servizio riprova dopo un errore I²C. Le letture scadute compaiono come indisponibili.

Sul GY-521 di Ingenuity **rollio e beccheggio sono scambiati** per impostazione predefinita (`IMU_SWAP_AXES=1`). La correzione avviene una sola volta dopo l’azzeramento e mantiene il segno delle letture. Dashboard, WebSocket e API ricevono gli stessi valori. Per ripristinare l’ordine precedente impostare `IMU_SWAP_AXES=0` nel file `.env` e riavviare il servizio. La gimbal è indipendente dai due indicatori.

Fissare il modulo con Z verso l'alto. In `.env` impostare `IMU_X_DIRECTION` in base alla freccia +X vista nel senso di marcia. Usare `forward` per il davanti (predefinito), `right` per la destra o `left` per la sinistra. Riavviare il servizio dopo la modifica. Sul robot fermo e in piano premere **Azzera** per compensare una lieve inclinazione di montaggio. Lo zero vale fino al riavvio del servizio. I quadranti usano la direzione filtrata della gravità. Durante accelerazioni e frenate la lettura può variare anche a telaio in piano.

Accanto al titolo **Gimbal**, la percentuale indica il comando di velocità richiesto al servo. La gimbal non misura la rotazione effettiva. Con il montaggio predefinito, il pan destro mantiene −56% e il tilt in discesa −38% fino al rilascio. Il pan sinistro manuale rimane a +20% e la salita manuale a +28%.

Con neutri a 1500 µs, i nuovi comandi negativi corrispondono rispettivamente a 1360 e 1405 µs nominali. Sono valori di prova da verificare sul robot. Per regolare separatamente i due versi negativi si possono impostare `PAN_NEGATIVE_PERCENT` e `TILT_NEGATIVE_PERCENT` in `.env` (interi senza segno, da 20 a 60 per il pan e da 20 a 40 per il tilt) e riavviare il servizio. Il comando negativo del pan automatico è limitato al 40% nella parte centrale dell’immagine. Ai margini usa il valore impostato anche per il manuale. Se un servo ronza o rimane bloccato, rilasciare il comando e verificare a robot spento che i cavi e la corsa siano liberi.

Il log della dashboard riporta l’ultimo impulso automatico richiesto tra due aggiornamenti di stato. La durata è quella programmata e può essere interrotta prima. `tracking.last_correction` contiene percentuali e millisecondi, mentre `pan_speed` e `tilt_speed` indicano il comando corrente.

Gimbal e clacson restano attivi finché si tiene premuto il pulsante (touch, mouse, Spazio o Invio). Il rilascio, l'uscita dall'area del tasto e la perdita di focus chiudono il collegamento di comando. Il Raspberry richiede conferme su WebSocket ogni 75 ms circa e applica una scadenza di 300 ms dall'ultima conferma valida, più il tempo del ciclo di controllo. Una pressione scaduta richiede un nuovo tocco. Il tracking esclude i movimenti manuali anche durante il riaggancio. L'API HTTP `/api/gimbal/jog` conserva il movimento a passo singolo.

Il pan automatico attende quando il bersaglio sta già entrando nella zona centrale e accorcia l'impulso successivo dopo una correzione ampia.

**Spegni** chiede conferma, ferma trazione e gimbal e richiede lo spegnimento a systemd-logind. Sul Raspberry con Debian Trixie installare una volta la regola polkit del servizio:

```bash
sudo install -o root -g root -m 0644 deploy/49-ingenuity-poweroff.rules /etc/polkit-1/rules.d/49-ingenuity-poweroff.rules
sudo systemctl restart ingenuity-dashboard.service
```

Serve il pacchetto Debian `polkitd`. La regola autorizza solo il processo del servizio dashboard, anche quando una sessione SSH è aperta. Per controllare senza spegnere, aprire `/api/system/power-check` nel browser già autenticato: `autorizzazione_logind: true` indica che logind accetta la richiesta. Le installazioni con il precedente permesso sudo per `/usr/sbin/shutdown now` possono continuare a usarlo come fallback. In caso di errore consultare `journalctl -u ingenuity-dashboard.service -n 40 --no-pager`.

### HC-SR04 frontale e riscontro Arduino

Montare il sensore sul telaio. A Raspberry disalimentato collegare VCC al 5 V regolato del pin 4 tramite derivazione e GND al pin 9. TRIG va al pin 11 (GPIO17). ECHO passa attraverso 330 Ω prima del nodo collegato al pin 13 (GPIO27). Collegare il nodo a GND con 470 Ω. Verificare che i pin siano liberi. Il modulo standard richiede il partitore su ECHO.

Controllare con `.venv/bin/python -c "import lgpio"`. Sul Pi 4 con il cablaggio pronto aggiungere `SONAR_ENABLED=1` al file .env e riavviare il servizio. Il valore predefinito 0 conserva la sorgente seriale. Con il sonar locale attivo, la distanza via USB viene ignorata. Il comando avanti si interrompe entro la soglia impostata di 45 cm o su perdita di eco. Per una nuova partenza manuale rilasciare e premere di nuovo. La copertura è solo frontale. Per l'avvicinamento assistito occorre anche pan_deg.

Con DRIVE_PORT configurato, i dati Arduino nel formato `M1 T:12 RPM:10.15 PWM:20 | M2 T:-12 RPM:-11.00 PWM:24` alimentano la telemetria di M1…M4. Dopo un secondo le misure scadono. Il controllo software revoca la guida dopo 400 ms senza rinnovi. Mantenere il watchdog indipendente del firmware per perdita della connessione USB.

### Buzzer passivo su GPIO21 e luci opzionali

Con SIGNALS_ENABLED=1 il profilo predefinito è BUZZER_TYPE=passive e
LIGHTS_ENABLED=0. I GPIO16 e 20 restano liberi. Per il vecchio montaggio
impostare esplicitamente BUZZER_TYPE=active e LIGHTS_ENABLED=1.

Buzzer passivo con S8050, base dal pin fisico 40 tramite 1 kΩ, 10 kΩ
tra base ed emettitore, emettitore al pin 34. Collettore al negativo
del buzzer. Per il circuito di prova collegare +5 V tramite 330 Ω al
positivo del buzzer, con diodo in parallelo e fascia sul positivo dopo
la resistenza. Verificare le specifiche del trasduttore e il cablaggio
prima di alimentare. La resistenza misurata non indica la tensione nominale.

Con servizio fermo eseguire `.venv/bin/python -m ingenuity.hardware.signals`.
Il test usa solo GPIO21 e genera tre toni (1600, 2000 e 2500 Hz) con
duty cycle 50% per 200 ms ciascuno, poi rilascia il pin. Il software
non misura il volume. Sul robot clacson e allarme di prossimità condividono la frequenza selezionata (2500 Hz all’avvio salvo configurazione). La retromarcia usa 1200 Hz. Durante la pressione del clacson, il servizio accoda brevi impulsi PWM senza interrompere il segnale a ogni rinnovo.

#### Configurazione precedente con LED e buzzer attivo

Con Raspberry Pi 4 disalimentato, usare tre stadi separati con NPN S8050.
GPIO16 (pin 36) comanda i due LED bianchi, GPIO20 (38) i due rossi e
GPIO21 (40) il buzzer attivo da 5 V (max 20 mA per questo circuito).
Per ciascuno collegare GPIO tramite 1 kΩ alla base, 10 kΩ tra base ed
emettitore, emettitore a massa comune (34), collettore al negativo del carico.
Controllare la piedinatura del transistor effettivo. Alimentare dal 5 V
regolato del Pi in derivazione, mai dal positivo dei servo. Ogni LED ha la
propria resistenza da 330 Ω fra 5 V e anodo. Sul buzzer mettere un diodo
in parallelo, fascia verso il positivo. Non collegare mai 5 V ai GPIO.

Verificare che i pin siano liberi e che lgpio sia importabile nel venv.
Impostare le variabili indicate sopra nel file .env e riavviare il servizio.

#### Tono di avvicinamento

A robot fermo, con buzzer passivo, scegliere prima 1000 Hz e poi 4000 Hz in **Clacson e ostacoli** e premere **Clacson** dopo ciascuna scelta. La prova funziona anche senza eco del sonar. Per provare l’avviso, rilasciare il clacson e tenere un oggetto a circa 30 cm dal sonar. Scegliere quella che si sente meglio. La frequenza cambia il timbro e può variare il livello acustico in base alla risposta del buzzer. Il duty cycle del PWM rimane al 50%. La scelta vale per il servizio in esecuzione. Per mantenerla al riavvio impostare nel file `.env` ad esempio `OBSTACLE_TONE_HZ=2200` (intervallo 1000–4000 Hz, predefinito 2500 Hz). I buzzer attivi hanno una frequenza propria.

#### Comportamento automatico (luci solo se abilitate)

Il controllo automatico parte insieme al servizio, anche senza dashboard aperta.
- Tre note crescenti all'avvio, decrescenti al comando OFF dopo lo stop dei motori.
- Beep manuale prioritario. Solo con distanza valida inferiore a 40 cm,
  due impulsi di 180 ms ogni 900 ms, anche da fermo. A 40 cm o senza eco
  cessa l'allarme di distanza. L'arresto della marcia resta a 45 cm.
  Seguono in ordine di priorità retromarcia (1 Hz) e notifiche.
- Doppio tono grave al 20% di batteria o meno, riarmato dal 25%.
  Tre note alto-basso-alto all'ingresso in errore della guida o se OFF fallisce.
  La camera scollegata non fa suonare il buzzer.
- Posteriori fissi in marcia o con fari accesi. Il passaggio da un comando
  di movimento a stop genera tre lampeggi in 1,2 s. Ripartendo tornano fissi.
  Si usa il comando, non una misura della decelerazione. Anche in simulazione
  le uscite abilitate reagiscono ai comandi.
- Con charge_pct <= 20% avviso in dashboard e lampeggio lento da fermo
  dopo la frenata. Si azzera al 25% o alla scadenza del dato. Nessuna
  stima dalla tensione. Serve la telemetria SENS di Arduino.
- Fari automatici sotto LIGHT_ON_LUX=40, spegnimento da 60 lx (1,5 volte
  la soglia). Valore stimato dalla scena IMX708, sensibile a pan e riflessi.
  Due secondi stabili per cambiare. Senza dati conserva la decisione precedente,
  inizialmente spenta. I comandi manuali restano fino al ripristino Auto o
  al riavvio. I posteriori manuali aggiungono luce di posizione da fermo.
- Per usare la fotoresistenza su Arduino Uno a 5 V, se A0 è libero, collegare
  +5 V Arduino — LDR — A0 — 10 kΩ — GND Arduino. Nessun filo ai GPIO del Pi.
  Aggiungere al loop esistente (senza sostituire il firmware motori) oppure
  includere light_pct nel pacchetto SENS già emesso. Occorre DRIVE_PORT.

```cpp
static unsigned long ultimoLdr = 0;
if (millis() - ultimoLdr >= 500UL) {
    ultimoLdr = millis();
    Serial.print(F("SENS {\"light_pct\":"));
    Serial.print(analogRead(A0) * 100L / 1023);
    Serial.println('}');
}
```

La lettura relativa LDR prevale sulla camera per 5 s dall'ultimo dato valido.
Fari accesi sotto il 30%, spenti dal 45%. Montarla lontano dai fari.
Per disattivare luci e suoni impostare SIGNALS_ENABLED=0 e riavviare.
