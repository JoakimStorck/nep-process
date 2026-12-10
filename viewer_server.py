"""
Bildruteserver — simuleringen sänder, viewers lyssnar.

Servern har ett enda ansvar: att aldrig låta en tittare bromsa
simuleringen. Det styr hela konstruktionen.

  * `publish()` lägger bildrutan i ett fack och återvänder. Packningen sker
    i serverns egen packartråd (0299), en gång per ruta oavsett antalet
    tittare, och inte alls om ingen är ansluten. Kommer en ny ruta innan
    den förra packats ersätter den den förra: den senaste vinner, som i
    sändningen.
  * Varje klient har en egen tråd som skickar den *senaste* bildrutan, inte
    nästa i en kö. En långsam klient hoppar över bildrutor i stället för att
    släpa efter. Det är rätt beteende för en visning: en gammal bild är
    värdelös, en tappad bild är gratis.
  * Kadensen är väggklocka, inte tick. Simuleringen kan gå tusen tick i
    sekunden utan att någon behöver rita tusen bilder.

Att flera klienter kan titta samtidigt följer av att packningen sker en
gång och delas. Kostnaden per extra tittare är en socketskrivning.

Samma port tar två slags klienter (0304, P9 A6). pygame-klienten skickar en
rad JSON och får råa meddelanden över TCP. En webbläsare skickar en
HTTP-förfrågan: `GET /ws?protocol=N` uppgraderas till en WebSocket, där varje
meddelande går som ett binärt WebSocket-meddelande och kommandona som text, och
varje annan `GET` serveras som en fil ur `web/`. Allt med standardbiblioteket:
handskakningen är en SHA-1 och några rader.

Skärmbilderna (0554): sidan skickar `POST /bild` med bilden som PNG och
vyns läge, och servern sparar den med körningens och modellens uppgifter
(`ViewerServer.bilder`, satt av körningen). Metadatan står både i PNG-filen
(iTXt) och i en JSON-fil bredvid.

Servern binder till 127.0.0.1 som förval. Det är inte en begränsning utan
en säkerhetsposition: nå den utifrån med en SSH-tunnel

    ssh -N -L 8765:localhost:8765 arbetsstationen

så sköter SSH autentisering och kryptering, och simuleringen behöver
varken lösenord eller certifikat. Vill du ändå binda brett, sätt
`--serve-host 0.0.0.0` och var medveten om att vem som helst på nätet då
kan se världen.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import json
import os
import socket
import struct
import threading
import time
import zlib
from urllib.parse import parse_qs, urlsplit

from viewframe import (PROTOCOL_VERSION, TileGeneration, ViewFrame, pack,
                       pack_static, pack_tiles, static_from_frame, tiles_from_rects)


class _Client:
    # `view` måste stå här. Klassen har `__slots__`, så ett fält som bara
    # tilldelas i `__init__` ger AttributeError vid första anslutningen — och
    # felet dyker upp i accept-tråden, alltså efter att servern rapporterat att
    # den lyssnar och utan att körningen avbryts.
    __slots__ = ("ws", "send_lock", "sock", "addr", "wake", "thread", "reader", "alive", "sent",
                 "dropped", "view", "nara", "sent_static", "tile_rects", "tile_seq", "want", "want_key",
                 "have", "tile_bytes", "plant_rects", "plant_want")

    def __init__(self, sock: socket.socket, addr, ws: bool = False) -> None:
        # En WebSocket ramar in varje meddelande; skrivningar från sändar- och
        # läsartråden (svar på ping) får inte flätas in i varandra.
        self.ws = bool(ws)
        self.send_lock = threading.Lock()
        self.sock = sock
        self.addr = addr
        self.wake = threading.Event()
        self.thread: threading.Thread | None = None
        self.reader: threading.Thread | None = None
        self.alive = True
        self.sent = 0
        self.dropped = 0
        # Senast begärda synliga utsnitt: (cx, cy, hw, hh) i världskoordinater,
        # eller None för "inga anspråksrader".
        self.view = None
        self.nara = None          # närbandets cirkel (x, y, r) i längdenheter
        # Statiken skickas vid handskakningen, men bara om det redan finns en
        # bildruta att härleda den ur. Annars tar sändarslingan den vid första
        # rutan.
        self.sent_static = False
        # Rutorna (protokoll 11): de rektanglar klienten senast bett om, vad de
        # blir som ruta -> nivå för världens mått, och vad klienten redan har,
        # (grupp, ruta) -> (nivå, version). Inga rutor förrän klienten frågat.
        self.tile_rects: list = []
        self.tile_seq = 0
        self.want: dict[int, int] = {}
        self.want_key = None
        self.have: dict[tuple[str, int], tuple[int, int]] = {}
        self.tile_bytes = 0
        # Mellanbandets plantrutor (protokoll 17): rektanglarna i rutor och
        # vad de blir för världens mått.
        self.plant_rects: list = []
        self.plant_want: tuple = ()

    @property
    def name(self) -> str:
        return f"{self.addr[0]}:{self.addr[1]}" + (" (webb)" if self.ws else "")

    def send(self, data: bytes, opcode: int = 2) -> None:
        """Ett meddelande till klienten: rått över TCP, en binär ram över WebSocket."""
        with self.send_lock:
            if self.ws:
                self.sock.sendall(_ws_header(opcode, len(data)) + data)
            else:
                self.sock.sendall(data)


# WebSocket, RFC 6455: GUID:en som handskakningens nyckel hashas med.
_WS_GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

# Filtyper för det som serveras ur `web/`. JavaScript-moduler måste ha en
# JavaScript-typ, annars vägrar webbläsaren köra dem.
_MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".png": "image/png", ".txt": "text/plain; charset=utf-8",
         "": "text/plain; charset=utf-8"}

# Närbandets största radie, längdenheter (1 km). Plantorna skickas i varje
# bildruta; vid 4 plantor per cell är 1 km omkring 125 000 plantor och 2,8 MB.
NARA_MAX_R = 100.0

# Mellanbandets plantor: en ny ögonblicksbild högst så här ofta, sekunder
# väggklocka. En planta växer inte synbart på några sekunder; vid 4 plantor
# per cell är en bild av en 256²-värld omkring 3 MB.
PLANTOR_VAR_S = 4.0

WEB_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")


def _ws_header(opcode: int, n: int) -> bytes:
    """Ramhuvud från servern: FIN, opkod, längd, ingen mask."""
    b0 = 0x80 | int(opcode)
    if n < 126:
        return struct.pack("!BB", b0, n)
    if n < 65536:
        return struct.pack("!BBH", b0, 126, n)
    return struct.pack("!BBQ", b0, 127, n)


class ViewerServer:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        fps: float = 10.0,
        compress: bool = True,
        verbose: bool = True,
        control: bool = False,
        selftest: bool = False,
        web_root: str = WEB_ROOT,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self.min_interval = 1.0 / max(0.1, float(fps))
        self.compress = bool(compress)
        self.verbose = bool(verbose)

        self.control = bool(control)
        # Självtestet: Adler-32 per array och rutblock i varje meddelande.
        self.selftest = bool(selftest)
        self.web_root = os.path.realpath(web_root)
        self.paused = False
        self.paused_by = ""
        self.paused_seconds = 0.0
        self._resume = threading.Event()
        self._resume.set()

        self._latest: bytes | None = None
        self._latest_frame: ViewFrame | None = None
        # Rutorna ur den senaste bildrutan (protokoll 11). Byggs i packartråden
        # tillsammans med rutan och byts ut som ett par.
        self._latest_tiles: TileGeneration | None = None
        # Facket mellan simuleringens tråd och packartråden. Rutan som ligger
        # här är redan en kopia (`frame_from_pop` bygger nya arrayer), så
        # simuleringen kan gå vidare medan den packas.
        self._pending: ViewFrame | None = None
        self._pack_wake = threading.Event()
        # Den statiska posten packas vid första bildrutan och skickas till
        # varje klient efter handskakningen. Se `_static_blob`.
        self._static: bytes | None = None
        self._lock = threading.Lock()
        self._clients: list[_Client] = []
        self._running = True
        self._plant_t = 0.0            # senaste plantbildens tid
        self._plant_tids: set = set()   # och rutorna den täckte
        self._last_publish = 0.0
        self.frames_packed = 0
        # Planetens karta för rymdvyn (0526, `planetkarta.webbpaket`): en funktion
        # som ger paketet, satt av körningen när världen ligger på ett klot. Den
        # anropas vid första `GET /planet.bin`, i den anslutningens tråd, och
        # svaret sparas. None = ingen planet (torusen), och sidan får 404.
        self.planet = None
        self._planet_bytes: bytes | None = None
        self._planet_lock = threading.Lock()
        # Skärmbilderna (0554): `{"katalog": ..., "korning": {...}, "modell":
        # {...}}`, satt av körningen. None = sidan får 404 på `POST /bild`.
        # Katalogen skapas vid första bilden.
        self.bilder: dict | None = None
        self._bild_lock = threading.Lock()

        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind((self.host, self.port))
        self._srv.listen(8)
        self._srv.settimeout(0.5)

        self._acceptor = threading.Thread(target=self._accept_loop, daemon=True)
        self._acceptor.start()
        self._packer = threading.Thread(target=self._pack_loop, daemon=True)
        self._packer.start()
        self._log(
            f"lyssnar på {self.host}:{self.port} (protokoll {PROTOCOL_VERSION}, "
            f"styrning {'på' if self.control else 'av'}"
            f"{', självtest' if self.selftest else ''}); "
            f"webbläsaren: http://{self.host}:{self.port}/"
        )

    # ---------- publikt ----------
    def claim_cells(self, grid) -> object:
        """
        Cellerna någon viewer zoomat in tillräckligt på, eller None.

        Unionen över klienterna, inte en per klient: bildrutan packas en gång
        och sänds till alla, och det vanliga fallet är en enda viewer. Två
        viewers på olika ställen får därför varandras celler också, vilket är
        billigare än att packa två rutor.

        `None` betyder inga anspråksrader alls. Det är förvalet tills en klient
        bett om något — en klient som aldrig frågar får floran som
        celltäckning, vilket är det enda som ändå syns utzoomat.
        """
        with self._lock:
            views = [c.view for c in self._clients if getattr(c, "view", None)]
        if not views:
            return None
        out = []
        for v in views:
            try:
                out.append(grid.cells_in_rect(v[0], v[1], v[2], v[3]))
            except Exception:
                continue
        if not out:
            return None
        import numpy as _np
        return _np.unique(_np.concatenate(out)) if len(out) > 1 else out[0]

    def nara_cells(self, grid) -> object:
        """
        Cellerna i närbandets cirklar (P9 C1), eller None.

        Unionen över klienterna, av samma skäl som `claim_cells`. En cirkel är
        (x, y, r) i längdenheter och sätts med kommandot `nara`.
        """
        with self._lock:
            cirklar = [c.nara for c in self._clients if getattr(c, "nara", None)]
        if not cirklar:
            return None
        import numpy as _np
        out = [grid.cells_in_circle(*v) for v in cirklar]
        return _np.unique(_np.concatenate(out)) if len(out) > 1 else out[0]

    def plantor_cells(self, grid) -> object:
        """
        Mellanbandets ögonblicksbild om en är på tur: `(celler, rutor)` för
        rutorna klienterna bett om med `plantrutor`, annars None.

        På tur är den när `PLANTOR_VAR_S` sekunder gått sedan förra, eller
        genast när en klient bett om en ruta som förra bilden inte täckte.
        Fråga efter `wants_frame`; tiden räknas från frågan.
        """
        from viewframe import TILE, tile_extent, tiles_from_rects
        with self._lock:
            rects = [r for c in self._clients for r in (getattr(c, "plant_rects", None) or [])]
        if not rects:
            return None
        W, H = int(grid.width), int(grid.height)
        tids = sorted(tiles_from_rects(W, H, [list(r[:4]) + [0] for r in rects]))
        nu = time.monotonic()
        nya = not set(tids) <= self._plant_tids
        if not nya and nu - self._plant_t < PLANTOR_VAR_S:
            return None
        self._plant_t = nu
        self._plant_tids = set(tids)
        import numpy as _np
        cells = []
        for tid in tids:
            c0, r0, w, h = tile_extent(W, H, tid)
            rr, cc = _np.meshgrid(_np.arange(r0, r0 + h), _np.arange(c0, c0 + w), indexing="ij")
            cells.append((rr * W + cc).ravel())
        # Rutornas platser är bildens ruta; regionens celler bland dem tas ur
        # `rc_cell`, så att en sexhörnig region ger sina egna cell-ID.
        alla = _np.concatenate(cells)
        rc = _np.asarray(grid.rc_cell)[alla]
        return rc[rc >= 0].astype(_np.int64), _np.asarray(tids, dtype=_np.int32)

    def wants_frame(self) -> bool:
        """
        Är det dags att bygga en bildruta?

        Fråga *före* `frame_from_pop`, inte efter. Att bygga bildrutan och
        sedan låta `publish` kasta den kostar ett par millisekunder per tick
        även när ingen tittar — argumentet beräknas ju innan anropet sker.
        """
        if not self._clients:
            return False
        return (time.monotonic() - self._last_publish) >= self.min_interval

    def _static_blob(self, frame: ViewFrame) -> bytes:
        """
        Den statiska posten, packad en gång och sedan återanvänd.

        Höjden ändras inte under en körning, så blobben byggs vid första
        bildrutan och delas av alla klienter — samma princip som att rutan
        packas en gång oavsett hur många som tittar.
        """
        with self._lock:
            if self._static is not None:
                return self._static
        blob = pack_static(static_from_frame(frame))
        with self._lock:
            self._static = blob
        return blob

    def publish(self, frame: ViewFrame) -> bool:
        """
        Erbjud en bildruta. Returnerar True om den togs emot för packning.

        Kontrollerar samma villkor som `wants_frame` en gång till, så att ett
        anrop utan föregående fråga inte kan slå ut kadensen. Packningen och
        sändningen sker i packartråden; simuleringens tråd betalar bara för
        att lägga rutan i facket.
        """
        if not self.wants_frame():
            return False
        self._last_publish = time.monotonic()
        with self._lock:
            self._pending = frame
        self._pack_wake.set()
        return True

    def _pack_loop(self) -> None:
        """
        Packa den senast erbjudna rutan och väck klienterna.

        En enda packartråd, så att stämpling och packning av samma ruta aldrig
        sker samtidigt — `_republish` går också hit.
        """
        while self._running:
            if not self._pack_wake.wait(timeout=0.5):
                continue
            self._pack_wake.clear()
            with self._lock:
                frame, self._pending = self._pending, None
            if frame is None:
                continue
            try:
                blob = self._stamp_and_pack(frame)
                with self._lock:
                    prev = self._latest_tiles
                tiles = TileGeneration(frame, prev)
            except Exception as exc:
                self._log(f"packningen misslyckades: {exc}")
                continue
            with self._lock:
                self._latest_frame = frame
                self._latest = blob
                self._latest_tiles = tiles
                clients = list(self._clients)
            for c in clients:
                if not c.wake.is_set():
                    c.wake.set()
                else:
                    c.dropped += 1

    def wait_while_paused(self) -> float:
        """
        Blockera så länge körningen är pausad. Returnerar väntad tid.

        Anropas överst i tickloopen, före steget, så att pausen aldrig
        träffar mitt i en tick. Den returnerade tiden ska dras av från den
        förflutna tiden: väggklockan går under paus, och utan avdraget blir
        varje ms/tick-siffra från en session där någon pausat obrukbar —
        och den ser inte fel ut, den ser bara långsam ut.
        """
        if not self.paused:
            return 0.0
        t0 = time.monotonic()
        while self.paused and self._running:
            self._resume.wait(timeout=0.1)
        dt = time.monotonic() - t0
        self.paused_seconds += dt
        return dt

    def set_paused(self, paused: bool, who: str = "") -> None:
        """Sätt pausläget och underrätta alla klienter omedelbart."""
        paused = bool(paused)
        if paused == self.paused:
            return
        self.paused = paused
        self.paused_by = who if paused else ""
        if paused:
            self._resume.clear()
        else:
            self._resume.set()
        self._log(("pausad av " if paused else "återupptagen av ") + (who or "okänd"))
        self._republish()

    @property
    def n_clients(self) -> int:
        return len(self._clients)

    def close(self) -> None:
        self._running = False
        self._pack_wake.set()
        try:
            self._srv.close()
        except OSError:
            pass
        for c in list(self._clients):
            c.alive = False
            c.wake.set()
            try:
                c.sock.close()
            except OSError:
                pass

    # ---------- internt ----------
    def _stamp_and_pack(self, frame: ViewFrame) -> bytes:
        frame.paused = self.paused
        frame.paused_by = self.paused_by
        frame.control_enabled = self.control
        self.frames_packed += 1
        return pack(frame, compress=self.compress, selftest=self.selftest)

    def _republish(self) -> None:
        """
        Packa om den senaste bildrutan och skicka den.

        Under paus ändras inte världen, så ingen ny bildruta produceras.
        Utan omstämpling skulle klienten fortsätta visa `paused=False` tills
        någon återupptog körningen — alltså precis tvärtom mot vad som gäller.

        Omstämplingen går genom packartråden. En väntande nyare ruta har
        företräde; den stämplas ändå med det aktuella läget.
        """
        with self._lock:
            if self._pending is None:
                self._pending = self._latest_frame
            if self._pending is None:
                return
        self._pack_wake.set()

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"[viewer-server] {msg}", flush=True)

    def _accept_loop(self) -> None:
        # Handskakningen går i en egen tråd per anslutning, så att en
        # webbläsare som hämtar tio filer inte håller upp nästa anslutning.
        while self._running:
            try:
                sock, addr = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handshake, args=(sock, addr), daemon=True).start()

    def _handshake(self, sock: socket.socket, addr) -> None:
        try:
            sock.settimeout(5.0)
            first, rest = self._read_until(sock, b"\n")
            if first.startswith(b"GET ") or first.startswith(b"POST "):
                head, rest = self._read_until(sock, b"\r\n\r\n", first + b"\n" + rest)
                self._http(sock, addr, head.decode("latin-1"), rest)
                return
            got = int(json.loads(first.decode("utf-8")).get("protocol", -1))
            if got != PROTOCOL_VERSION:
                reply = {
                    "ok": False,
                    "error": (
                        f"klienten talar protokoll {got}, servern "
                        f"{PROTOCOL_VERSION} — kör samma commit i båda ändar"
                    ),
                }
                sock.sendall((json.dumps(reply) + "\n").encode("utf-8"))
                sock.close()
                self._log(f"avvisade {addr}: protokoll {got}")
                return
            sock.sendall((json.dumps({"ok": True}) + "\n").encode("utf-8"))
            self._register(_Client(sock, addr))
        except Exception as exc:
            self._log(f"handskakning misslyckades mot {addr}: {exc}")
            try:
                sock.close()
            except OSError:
                pass

    def _http(self, sock: socket.socket, addr, head: str, rest: bytes) -> None:
        """En HTTP-förfrågan: uppgradering till WebSocket, eller en fil ur `web/`."""
        lines = head.split("\r\n")
        parts = lines[0].split(" ")
        metod = parts[0]
        target = parts[1] if len(parts) > 1 else "/"
        hdr = {}
        for ln in lines[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                hdr[k.strip().lower()] = v.strip()
        url = urlsplit(target)
        if metod == "POST":
            if url.path == "/bild":
                self._ta_emot_bild(sock, hdr, rest)
            else:
                self._http_reply(sock, 404, b"finns inte\n")
            return
        if url.path == "/ws":
            key = hdr.get("sec-websocket-key", "")
            if "websocket" not in hdr.get("upgrade", "").lower() or not key:
                self._http_reply(sock, 400, b"WebSocket-uppgradering saknas\n")
                return
            acc = base64.b64encode(hashlib.sha1(key.encode("ascii") + _WS_GUID).digest())
            sock.sendall(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
                         b"Connection: Upgrade\r\nSec-WebSocket-Accept: " + acc + b"\r\n\r\n")
            c = _Client(sock, addr, ws=True)
            try:
                got = int(parse_qs(url.query).get("protocol", ["-1"])[0])
            except ValueError:
                got = -1
            if got != PROTOCOL_VERSION:
                err = (f"sidan talar protokoll {got}, servern {PROTOCOL_VERSION} — "
                       f"ladda om sidan från samma server")
                c.send(json.dumps({"ok": False, "error": err}).encode("utf-8"), opcode=1)
                c.send(struct.pack("!H", 1008), opcode=8)
                sock.close()
                self._log(f"avvisade {addr} (webb): protokoll {got}")
                return
            c.send(json.dumps({"ok": True, "protocol": PROTOCOL_VERSION,
                               "selftest": self.selftest}).encode("utf-8"), opcode=1)
            self._register(c, rest)
            return
        if url.path == "/planet.bin":
            self._serve_planet(sock)
            return
        self._serve_file(sock, url.path)

    def _serve_planet(self, sock: socket.socket) -> None:
        """Planetens karta (0526): räknas en gång, vid första förfrågan."""
        if self.planet is None:
            self._http_reply(sock, 404, b"ingen planet: v\xc3\xa4rlden ligger inte p\xc3\xa5 ett klot\n")
            return
        with self._planet_lock:
            if self._planet_bytes is None:
                t0 = time.perf_counter()
                self._planet_bytes = self.planet()
                self._log(f"planetens karta: {len(self._planet_bytes) / 1e6:.1f} MB "
                          f"på {time.perf_counter() - t0:.1f} s")
            body = self._planet_bytes
        sock.settimeout(60.0)
        self._http_reply(sock, 200, body, "application/octet-stream")

    def _serve_file(self, sock: socket.socket, path: str) -> None:
        rel = path.lstrip("/") or "index.html"
        full = os.path.realpath(os.path.join(self.web_root, rel))
        # Bara filer under `web/`; `..` och symlänkar ut ur katalogen nekas.
        if (os.path.commonpath([full, self.web_root]) != self.web_root
                or not os.path.isfile(full)):
            self._http_reply(sock, 404, b"finns inte\n")
            return
        with open(full, "rb") as fh:
            body = fh.read()
        mime = _MIME.get(os.path.splitext(full)[1].lower(), "application/octet-stream")
        self._http_reply(sock, 200, body, mime)

    # Största bild som tas emot: en 8K-skärm i PNG är omkring 60 MB i base64.
    BILD_MAX_BYTE = 128 * 1024 * 1024

    def _ta_emot_bild(self, sock: socket.socket, hdr: dict, rest: bytes) -> None:
        """
        En skärmbild från sidan (0554): JSON med `png` (base64) och `vy`
        (sidans läge). Sparas av `_spara_bild`; svaret är JSON med filens väg.
        """
        if self.bilder is None:
            self._http_reply(sock, 404, b"skarmbilder ar avstangda i den har korningen\n")
            return
        try:
            n = int(hdr.get("content-length", "0"))
        except ValueError:
            n = 0
        if n <= 0 or n > self.BILD_MAX_BYTE:
            self._http_reply(sock, 400, b"Content-Length saknas eller ar for stor\n")
            return
        sock.settimeout(60.0)
        body = bytearray(rest)
        while len(body) < n:
            chunk = sock.recv(min(1 << 20, n - len(body)))
            if not chunk:
                raise ConnectionError("sidan stängde under bilden")
            body += chunk
        try:
            d = json.loads(bytes(body[:n]).decode("utf-8"))
            png = base64.b64decode(d["png"])
            if not png.startswith(b"\x89PNG\r\n\x1a\n") or png[-8:-4] != b"IEND":
                raise ValueError("inte en PNG")
            fil = self._spara_bild(png, d.get("vy") or {})
        except Exception as exc:
            self._http_reply(sock, 400, f"bilden kunde inte sparas: {exc}\n".encode("utf-8"))
            return
        self._log(f"bild sparad: {fil}")
        self._http_reply(sock, 200, json.dumps({"ok": True, "fil": fil}).encode("utf-8"),
                         "application/json")

    def bildens_metadata(self, vy: dict, nu: datetime.datetime) -> dict:
        """
        Metadatan för en skärmbild (0554). Tiden i modellen är den bildruta
        sidan visade (`vy.sim`), i månader sedan start; dygnen räknas med
        `world.DYGN`. Den verkliga tiden är serverns klocka när bilden kom.
        """
        from world import DYGN
        sim = vy.get("sim") or {}
        t = float(sim.get("t", float("nan")))
        tid = {"t_manader": t, "tick": sim.get("tick")}
        if t == t:
            ar, rest = divmod(t, 12.0)
            man = int(rest)
            dygn = (rest - man) / DYGN
            tid.update(ar=int(ar) + 1, manad=man + 1, dag=int(dygn) + 1,
                       dygn_sedan_start=t / DYGN,
                       text=f"år {int(ar) + 1}, månad {man + 1}, dag {int(dygn) + 1} sedan start "
                            f"(t = {t:.4f} månader)")
        b = self.bilder or {}
        return {
            "simulerad_tid": tid,
            "verklig_tid": nu.isoformat(timespec="seconds"),
            "korning": b.get("korning", {}),
            "modell": b.get("modell", {}),
            "vy": {k: v for k, v in vy.items() if k != "sim"},
        }

    @staticmethod
    def _png_med_text(png: bytes, falt: dict) -> bytes:
        """PNG med iTXt-block (UTF-8, okomprimerat) före IEND."""
        def chunk(typ: bytes, data: bytes) -> bytes:
            return (struct.pack("!I", len(data)) + typ + data
                    + struct.pack("!I", zlib.crc32(typ + data) & 0xFFFFFFFF))
        extra = b"".join(
            chunk(b"iTXt", k.encode("latin-1") + b"\x00\x00\x00\x00\x00" + v.encode("utf-8"))
            for k, v in falt.items())
        return png[:-12] + extra + png[-12:]

    def _spara_bild(self, png: bytes, vy: dict) -> str:
        nu = datetime.datetime.now()
        meta = self.bildens_metadata(vy, nu)
        tid = meta["simulerad_tid"]
        namn = str(meta["korning"].get("scenario_namn", "korning"))
        stam = (f"{namn}_ar{tid.get('ar', 0):03d}-m{tid.get('manad', 0):02d}"
                f"-d{tid.get('dag', 0):02d}_{nu:%Y%m%d-%H%M%S}")
        text = json.dumps(meta, ensure_ascii=False, indent=1)
        beskr = (f"{namn}, frö {meta['korning'].get('fro', '?')}: {tid.get('text', '')}; "
                 f"modellen {meta['modell'].get('kort', '?')}"
                 f"{'' if meta['modell'].get('ren', True) else ' med ändringar'}"
                 f" ({meta['modell'].get('senaste_patch', '?')}); "
                 f"tagen {meta['verklig_tid']}")
        png = self._png_med_text(png, {
            "Title": f"nep-process: {namn}",
            "Description": beskr,
            "Creation Time": meta["verklig_tid"],
            "Software": "nep-process webbklienten (viewer_server.py)",
            "nep-process": text,
        })
        with self._bild_lock:
            kat = str(self.bilder["katalog"])
            os.makedirs(kat, exist_ok=True)
            fil = os.path.join(kat, stam + ".png")
            i = 2
            while os.path.exists(fil):
                fil = os.path.join(kat, f"{stam}-{i}.png")
                i += 1
            with open(fil, "wb") as fh:
                fh.write(png)
            with open(fil[:-4] + ".json", "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
        return fil

    @staticmethod
    def _http_reply(sock: socket.socket, status: int, body: bytes,
                    mime: str = "text/plain; charset=utf-8") -> None:
        reason = {200: "OK", 400: "Bad Request", 404: "Not Found"}.get(status, "")
        try:
            sock.sendall(
                f"HTTP/1.1 {status} {reason}\r\nContent-Type: {mime}\r\n"
                f"Content-Length: {len(body)}\r\nCache-Control: no-cache\r\n"
                f"Connection: close\r\n\r\n".encode("latin-1") + body)
        finally:
            sock.close()

    def _register(self, c: _Client, rest: bytes = b"") -> None:
        """
        Lägg till en klient som klarat handskakningen och starta dess trådar.
        `rest` är det som redan lästs efter handskakningen; läsartråden börjar
        med det.
        """
        c.sock.settimeout(10.0)
        # Statiken före första bildrutan. Finns ingen ännu — ingen
        # bildruta har publicerats — skickas den när den byggs, av
        # sändarslingan. Klienten ritar utan terräng tills dess i
        # stället för att blockera.
        with self._lock:
            frame0 = self._latest_frame
        if frame0 is not None:
            c.send(self._static_blob(frame0))
            c.sent_static = True
        c.thread = threading.Thread(target=self._send_loop, args=(c,), daemon=True)
        c.reader = threading.Thread(target=self._ws_recv_loop if c.ws else self._recv_loop,
                                    args=(c, rest), daemon=True)
        with self._lock:
            self._clients.append(c)
            has_frame = self._latest is not None
            has_stale = self._latest_frame is not None
        c.thread.start()
        c.reader.start()

        # Väck den nya klienten om det redan finns en bildruta. Utan det
        # får den vänta till nästa publicering — och står körningen still,
        # pausad eller slut, kommer den aldrig. En ansluten klient som
        # visar tom skärm ser ut som ett fel i klienten.
        if has_frame:
            c.wake.set()
        elif has_stale:
            # Det finns en bildruta men ingen packad — den byggdes medan
            # ingen var ansluten, eller körningen har tagit slut. Packa om
            # den så att den första klienten får se världen ändå.
            self._republish()

        self._log(f"klient ansluten: {c.name}  (totalt {len(self._clients)})")

    @staticmethod
    def _read_until(sock: socket.socket, sep: bytes, buf: bytes = b"",
                    limit: int = 16384) -> tuple[bytes, bytes]:
        """Läs till och med `sep`; returnera det före och det som lästs efter."""
        while sep not in buf:
            chunk = sock.recv(4096)
            if not chunk:
                raise ConnectionError("klienten stängde under handskakning")
            buf += chunk
            if len(buf) > limit:
                raise ValueError("handskakningen är för lång")
        before, after = buf.split(sep, 1)
        return before, after

    def _ws_recv_loop(self, c: _Client, rest: bytes = b"") -> None:
        """
        Ta emot från en webbläsare: textramar är kommandon, en rad JSON var,
        som över TCP. Ramar från klienten är maskerade (RFC 6455 5.3). Ping
        besvaras, stängning avslutar.
        """
        buf = bytearray(rest)

        def need(n: int) -> bytes:
            while len(buf) < n:
                if not (self._running and c.alive):
                    raise ConnectionError("stängd")
                try:
                    chunk = c.sock.recv(65536)
                except socket.timeout:
                    continue
                if not chunk:
                    raise ConnectionError("klienten stängde")
                buf.extend(chunk)
            out = bytes(buf[:n])
            del buf[:n]
            return out

        msg = b""
        try:
            while self._running and c.alive:
                b0, b1 = need(2)
                op, n = b0 & 0x0F, b1 & 0x7F
                if n == 126:
                    (n,) = struct.unpack("!H", need(2))
                elif n == 127:
                    (n,) = struct.unpack("!Q", need(8))
                if n > (1 << 20):
                    raise ValueError("för stort meddelande från klienten")
                mask = need(4) if b1 & 0x80 else b"\0\0\0\0"
                data = bytes(x ^ mask[i & 3] for i, x in enumerate(need(n)))
                if op == 8:
                    break
                if op == 9:
                    c.send(data, opcode=10)
                    continue
                if op in (0, 1):
                    msg += data
                    if b0 & 0x80:
                        line, msg = msg.decode("utf-8", "replace"), b""
                        if line.strip():
                            self._handle_command(c, line)
        except Exception:
            pass
        c.alive = False
        c.wake.set()

    def _recv_loop(self, c: _Client, rest: bytes = b"") -> None:
        """
        Ta emot kommandon från en klient. En rad JSON per kommando.

        Styrningen är opt-in på servern. Är den avslagen läses raderna ändå
        och besvaras med ett tydligt nej — annars ser klienten bara en
        tangent som inte gör något.

        Varje ansluten klient får styra. Förtroendegränsen är redan
        socketen: servern binder till localhost och nås utifrån genom en
        SSH-tunnel, så finkornig behörighet innanför den vore teater. Men
        vem som gjorde vad följer med i bildrutan, så att en paus aldrig ser
        ut som en hängning för den andra tittaren.
        """
        buf = rest
        try:
            while self._running and c.alive:
                try:
                    chunk = c.sock.recv(4096)
                except socket.timeout:
                    continue
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if line.strip():
                        self._handle_command(c, line.decode("utf-8", "replace"))
        except Exception:
            pass
        c.alive = False
        c.wake.set()

    def _handle_command(self, c: _Client, line: str) -> None:
        try:
            msg = json.loads(line)
            cmd = str(msg.get("cmd", ""))
        except Exception:
            return

        # Utsnittet är inte styrning. Det ändrar inte simuleringen, bara vad
        # servern bemödar sig att packa, och ska därför inte kräva
        # `--serve-control`.
        if cmd == "view":
            try:
                if not bool(msg.get("detail", True)):
                    c.view = None
                else:
                    c.view = (float(msg["cx"]), float(msg["cy"]),
                              float(msg["hw"]), float(msg["hh"]))
            except Exception:
                c.view = None
            return

        # Närbandets cirkel kring kameran, i längdenheter: plantorna där skickas
        # en och en i bildrutan. Inte styrning. Radien begränsas, så att en
        # klient inte kan be om hela världens plantor per tick.
        if cmd == "nara":
            try:
                r = float(msg.get("r", 0.0))
                c.nara = None if r <= 0 else (float(msg["x"]), float(msg["y"]), min(r, NARA_MAX_R))
            except Exception:
                c.nara = None
            return

        # Mellanbandets plantrutor, som rektanglar i rutor (protokoll 17). Inte
        # styrning. Klienten väcks, så att en ny ruta får svar.
        if cmd == "plantrutor":
            try:
                c.plant_rects = [[int(x) for x in r[:4]] for r in msg.get("rects", [])]
            except Exception:
                c.plant_rects = []
            c.tile_seq += 1
            c.wake.set()
            return

        # Rutorna klienten vill ha, som rektanglar i rutor med nivå. Inte
        # styrning heller. Klienten väcks, så att en förfrågan under paus får
        # svar utan att vänta på en ny bildruta.
        if cmd == "tiles":
            try:
                rects = [[int(x) for x in r[:5]] for r in msg.get("rects", [])]
            except Exception:
                rects = []
            c.tile_rects = rects
            c.tile_seq += 1
            c.wake.set()
            return

        if not self.control:
            self._log(f"{c.name} bad om {cmd!r} men styrning är avslagen (--serve-control)")
            return

        if cmd == "pause":
            self.set_paused(True, c.name)
        elif cmd == "resume":
            self.set_paused(False, c.name)
        elif cmd == "toggle_pause":
            self.set_paused(not self.paused, c.name)
        else:
            self._log(f"okänt kommando från {c.name}: {cmd!r}")

    def _send_loop(self, c: _Client) -> None:
        while self._running and c.alive:
            if not c.wake.wait(timeout=0.5):
                continue
            c.wake.clear()
            with self._lock:
                blob = self._latest
                frame0 = self._latest_frame
                tiles = self._latest_tiles
            if blob is None:
                continue
            try:
                # En klient som anslöt innan första bildrutan fanns har ännu
                # ingen statik. Den måste komma före rutan, annars ritar
                # viewern en bild utan terräng och rättar den först nästa gång.
                if not c.sent_static and frame0 is not None:
                    c.send(self._static_blob(frame0))
                    c.sent_static = True
                # Rutorna före bildrutan, så att bildrutan visar sitt eget tick.
                if tiles is not None:
                    key = (c.tile_seq, tiles.width, tiles.height)
                    if key != c.want_key:
                        c.want = tiles_from_rects(tiles.width, tiles.height, c.tile_rects)
                        c.plant_want = tuple(tiles_from_rects(
                            tiles.width, tiles.height,
                            [list(r[:4]) + [0] for r in c.plant_rects]))
                        c.want_key = key
                    msg, ny = pack_tiles(tiles, c.want, c.have, selftest=self.selftest,
                                         plant_want=c.plant_want)
                    if msg is not None:
                        c.send(msg)
                        c.have.update(ny)
                        c.tile_bytes += len(msg)
                c.send(blob)
                c.sent += 1
            except Exception:
                break

        c.alive = False
        with self._lock:
            if c in self._clients:
                self._clients.remove(c)
        try:
            c.sock.close()
        except OSError:
            pass
        self._log(
            f"klient bortkopplad: {c.name}  (skickade {c.sent}, hoppade över "
            f"{c.dropped}, rutor {c.tile_bytes / 1e6:.1f} MB, kvar {len(self._clients)})"
        )
