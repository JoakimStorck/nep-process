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

Servern binder till 127.0.0.1 som förval. Det är inte en begränsning utan
en säkerhetsposition: nå den utifrån med en SSH-tunnel

    ssh -N -L 8765:localhost:8765 arbetsstationen

så sköter SSH autentisering och kryptering, och simuleringen behöver
varken lösenord eller certifikat. Vill du ändå binda brett, sätt
`--serve-host 0.0.0.0` och var medveten om att vem som helst på nätet då
kan se världen.
"""

from __future__ import annotations

import json
import socket
import threading
import time

from viewframe import (PROTOCOL_VERSION, TileGeneration, ViewFrame, pack,
                       pack_static, pack_tiles, static_from_frame, tiles_from_rects)


class _Client:
    # `view` måste stå här. Klassen har `__slots__`, så ett fält som bara
    # tilldelas i `__init__` ger AttributeError vid första anslutningen — och
    # felet dyker upp i accept-tråden, alltså efter att servern rapporterat att
    # den lyssnar och utan att körningen avbryts.
    __slots__ = ("sock", "addr", "wake", "thread", "reader", "alive", "sent",
                 "dropped", "view", "sent_static", "tile_rects", "tile_seq", "want", "want_key",
                 "have", "tile_bytes")

    def __init__(self, sock: socket.socket, addr) -> None:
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

    @property
    def name(self) -> str:
        return f"{self.addr[0]}:{self.addr[1]}"


class ViewerServer:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        fps: float = 10.0,
        compress: bool = True,
        verbose: bool = True,
        control: bool = False,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self.min_interval = 1.0 / max(0.1, float(fps))
        self.compress = bool(compress)
        self.verbose = bool(verbose)

        self.control = bool(control)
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
        self._last_publish = 0.0
        self.frames_packed = 0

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
            f"styrning {'på' if self.control else 'av'})"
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
        return pack(frame, compress=self.compress)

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
        while self._running:
            try:
                sock, addr = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break

            try:
                sock.settimeout(5.0)
                hello = self._read_line(sock)
                got = int(json.loads(hello).get("protocol", -1))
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
                    continue
                sock.sendall((json.dumps({"ok": True}) + "\n").encode("utf-8"))
                sock.settimeout(10.0)
                # Statiken före första bildrutan. Finns ingen ännu — ingen
                # bildruta har publicerats — skickas den när den byggs, av
                # sändarslingan. Klienten ritar utan terräng tills dess i
                # stället för att blockera.
                with self._lock:
                    frame0 = self._latest_frame
                if frame0 is not None:
                    sock.sendall(self._static_blob(frame0))
                    sent_static = True
                else:
                    sent_static = False
            except Exception as exc:
                self._log(f"handskakning misslyckades mot {addr}: {exc}")
                try:
                    sock.close()
                except OSError:
                    pass
                continue

            c = _Client(sock, addr)
            c.sent_static = sent_static
            c.thread = threading.Thread(target=self._send_loop, args=(c,), daemon=True)
            c.reader = threading.Thread(target=self._recv_loop, args=(c,), daemon=True)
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
    def _read_line(sock: socket.socket, limit: int = 4096) -> str:
        buf = b""
        while b"\n" not in buf:
            chunk = sock.recv(256)
            if not chunk:
                raise ConnectionError("klienten stängde under handskakning")
            buf += chunk
            if len(buf) > limit:
                raise ValueError("handskakningen är för lång")
        return buf.split(b"\n", 1)[0].decode("utf-8")

    def _recv_loop(self, c: _Client) -> None:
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
        buf = b""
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
                    c.sock.sendall(self._static_blob(frame0))
                    c.sent_static = True
                # Rutorna före bildrutan, så att bildrutan visar sitt eget tick.
                if tiles is not None:
                    key = (c.tile_seq, tiles.width, tiles.height)
                    if key != c.want_key:
                        c.want = tiles_from_rects(tiles.width, tiles.height, c.tile_rects)
                        c.want_key = key
                    msg, ny = pack_tiles(tiles, c.want, c.have)
                    if msg is not None:
                        c.sock.sendall(msg)
                        c.have.update(ny)
                        c.tile_bytes += len(msg)
                c.sock.sendall(blob)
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
