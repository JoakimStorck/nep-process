"""
webbprov.py — webbklienten i en riktig webbläsare, utan fönster (P9, docs/bilden.md 18).

Maskinen saknar node och en webbläsare under automatisk styrning, men har
Firefox, som kan styras över WebDriver BiDi (en WebSocket). Klienten här är
skriven med standardbiblioteket, som servern. Verktyget

  * startar Firefox utan fönster med en tillfällig profil,
  * laddar en sida, kör JavaScript-satser i tur och ordning (`--js`),
  * väntar tills ett uttryck är sant (`--vanta`), som självtestets utfall,
  * skriver ut uttryck som JSON (`--uttryck`), sidans konsol och fel,
  * och sparar en bild av sidan (`--bild`), till exempel ur en fast kamera,
    eller ritytan i dess egen upplösning (`--kanvas`, 0526).

    python webbprov.py --url http://127.0.0.1:8765/ \\
        --vanta "window.nep && window.nep.selftest.ok !== null" \\
        --uttryck "window.nep.selftest" --bild runs/bild3d/prov.png

Slutkoden är 0 om väntevillkoret uppfylldes och inget fel kastades på sidan.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time


class _WS:
    """En WebSocket-klient, det minsta BiDi kräver: text ut, text in."""

    def __init__(self, host: str, port: int, path: str) -> None:
        self.s = socket.create_connection((host, port), timeout=60)
        key = base64.b64encode(os.urandom(16)).decode()
        self.s.sendall((f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\n"
                        f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
                        f"Sec-WebSocket-Version: 13\r\n\r\n").encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.s.recv(4096)
            if not chunk:
                raise ConnectionError("webbläsaren stängde under handskakningen")
            buf += chunk
        head, self.buf = buf.split(b"\r\n\r\n", 1)
        if b" 101 " not in head.split(b"\r\n")[0]:
            raise ConnectionError(head.decode("latin-1"))

    def send(self, text: str) -> None:
        data = text.encode()
        n = len(data)
        if n < 126:
            hdr = struct.pack("!BB", 0x81, 0x80 | n)
        elif n < 65536:
            hdr = struct.pack("!BBH", 0x81, 0x80 | 126, n)
        else:
            hdr = struct.pack("!BBQ", 0x81, 0x80 | 127, n)
        m = os.urandom(4)
        self.s.sendall(hdr + m + bytes(b ^ m[i & 3] for i, b in enumerate(data)))

    def _need(self, n: int) -> bytes:
        while len(self.buf) < n:
            chunk = self.s.recv(1 << 20)
            if not chunk:
                raise ConnectionError("webbläsaren stängde")
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def recv(self) -> str:
        msg = b""
        while True:
            b0, b1 = self._need(2)
            n = b1 & 0x7F
            if n == 126:
                (n,) = struct.unpack("!H", self._need(2))
            elif n == 127:
                (n,) = struct.unpack("!Q", self._need(8))
            msg += self._need(n)
            if b0 & 0x80:
                return msg.decode()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Firefox:
    def __init__(self, width: int, height: int) -> None:
        port = _free_port()
        self.prof = tempfile.mkdtemp(prefix="webbprov-")
        self.p = subprocess.Popen(
            ["firefox", "--headless", "--no-remote", "--profile", self.prof,
             f"--window-size={width},{height}", f"--remote-debugging-port={port}"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.n = 0
        self.log: list[str] = []
        self.errors: list[str] = []
        try:
            t0 = time.monotonic()
            while True:
                try:
                    self.ws = _WS("127.0.0.1", port, "/session")
                    break
                except OSError:
                    if time.monotonic() - t0 > 60:
                        raise
                    time.sleep(0.2)
            self.call("session.new", {"capabilities": {}})
            self.call("session.subscribe", {"events": ["log.entryAdded"]})
            self.ctx = self.call("browsingContext.getTree", {})["contexts"][0]["context"]
        except Exception:
            self.close()
            raise

    def call(self, method: str, params: dict) -> dict:
        self.n += 1
        self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            m = json.loads(self.ws.recv())
            if m.get("id") == self.n:
                if m.get("type") == "error":
                    raise RuntimeError(f"{method}: {m.get('error')}: {m.get('message')}")
                return m["result"]
            if m.get("method") == "log.entryAdded":
                e = m["params"]
                line = f"[{e.get('level')}] {e.get('text')}"
                self.log.append(line)
                if e.get("level") == "error":
                    self.errors.append(line)

    def evaluate(self, expr: str):
        r = self.call("script.evaluate", {"expression": expr, "awaitPromise": True,
                                          "target": {"context": self.ctx},
                                          "serializationOptions": {"maxObjectDepth": 6}})
        if r.get("type") == "exception":
            raise RuntimeError(r["exceptionDetails"].get("text"))
        return _plain(r["result"])

    def close(self) -> None:
        try:
            self.call("session.end", {})
        except Exception:
            pass
        self.p.terminate()
        try:
            self.p.wait(10)
        except subprocess.TimeoutExpired:
            self.p.kill()
        shutil.rmtree(self.prof, ignore_errors=True)


def _plain(v):
    """BiDi:s serialiserade värden till vanliga Python-värden."""
    t = v.get("type")
    if t in ("string", "number", "boolean"):
        return v.get("value")
    if t in ("undefined", "null"):
        return None
    if t == "array":
        return [_plain(x) for x in v.get("value", [])]
    if t == "object":
        return {k if isinstance(k, str) else str(_plain(k)): _plain(x) for k, x in v.get("value", [])}
    return v.get("value", t)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--storlek", default="1280x720")
    ap.add_argument("--js", action="append", default=[],
                    help="sats att köra efter väntan, i tur och ordning; `vila:MS` väntar; får upprepas")
    ap.add_argument("--vanta", default="", help="uttryck att vänta på (sant)")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--uttryck", action="append", default=[], help="skriv ut som JSON; får upprepas")
    ap.add_argument("--bild", default="", help="spara en bild av sidan hit")
    ap.add_argument("--efter-ms", type=int, default=0, help="vänta så här länge före bilden")
    ap.add_argument("--kanvas", default="",
                    help="spara ritytan (#vy) som png hit, i ritytans egen upplösning (0526): "
                         "fönstret utan ram följer inte --storlek, och en bild till boken behöver "
                         "fler punkter än skärmen")
    a = ap.parse_args()

    w, h = (int(x) for x in a.storlek.lower().split("x"))
    ff = Firefox(w, h)
    code = 0
    try:
        ff.call("browsingContext.navigate", {"context": ff.ctx, "url": a.url, "wait": "complete"})
        if a.vanta:
            t0 = time.monotonic()
            while not ff.evaluate(f"!!({a.vanta})"):
                if time.monotonic() - t0 > a.timeout:
                    print(f"VÄNTAN GICK UT: {a.vanta}")
                    code = 1
                    break
                time.sleep(0.25)
        for js in a.js:
            if js.startswith("vila:"):
                time.sleep(float(js[5:]) / 1000.0)
            else:
                ff.evaluate(js)
        if a.efter_ms:
            time.sleep(a.efter_ms / 1000.0)
        for e in a.uttryck:
            print(f"{e} = {json.dumps(ff.evaluate(e), ensure_ascii=False)}")
        if a.bild:
            d = ff.call("browsingContext.captureScreenshot", {"context": ff.ctx})["data"]
            os.makedirs(os.path.dirname(os.path.abspath(a.bild)), exist_ok=True)
            with open(a.bild, "wb") as fh:
                fh.write(base64.b64decode(d))
            print(f"bild: {a.bild}")
        if a.kanvas:
            url = ff.evaluate("document.getElementById('vy').toDataURL('image/png')")
            os.makedirs(os.path.dirname(os.path.abspath(a.kanvas)), exist_ok=True)
            with open(a.kanvas, "wb") as fh:
                fh.write(base64.b64decode(url.split(",", 1)[1]))
            print(f"rityta: {a.kanvas}")
    except Exception as exc:
        print(f"FEL: {exc}")
        code = 1
    finally:
        for line in ff.log:
            print("konsol " + line)
        if ff.errors:
            code = 1
        ff.close()
    return code


if __name__ == "__main__":
    sys.exit(main())
