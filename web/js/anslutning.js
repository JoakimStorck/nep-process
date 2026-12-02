// anslutning.js — WebSocket mot simuleringens server (viewer_server.py).
//
// Samma uppträdande som pygame-klienten: sidan står och väntar, återansluter
// så länge den är öppen, och skickar om sin rutförfrågan efter varje ny
// anslutning, eftersom servern glömmer den när anslutningen bryts.
// Meddelandena avkodas i tur och ordning: rutorna före en bildruta hör till
// den bildrutan.

import { PROTOCOL_VERSION, decodeMessage } from "./protokoll.js";

export class Anslutning {
  constructor({ onStatic, onTiles, onFrame, onStatus }) {
    this.cb = { onStatic, onTiles, onFrame, onStatus };
    this.ws = null;
    this.connections = 0;
    this.bytesIn = 0;
    this.selftest = false;
    this.tileRequest = null;
    this.queue = Promise.resolve();
    this.closed = false;
    this.connect();
  }

  status(s) { this.cb.onStatus && this.cb.onStatus(s); }

  connect() {
    if (this.closed) return;
    const url = `ws://${location.host}/ws?protocol=${PROTOCOL_VERSION}`;
    this.status(`ansluter till ${location.host}`);
    const ws = new WebSocket(url);
    ws.binaryType = "arraybuffer";
    this.ws = ws;
    let ok = false;
    ws.onmessage = (ev) => {
      if (typeof ev.data === "string") {
        const m = JSON.parse(ev.data);
        if (!m.ok) { this.status(m.error || "servern avvisade anslutningen"); return; }
        ok = true;
        this.selftest = !!m.selftest;
        this.connections++;
        this.status(`ansluten till ${location.host}`);
        if (this.tileRequest) this.send(this.tileRequest);
        return;
      }
      this.bytesIn += ev.data.byteLength;
      const data = ev.data;
      this.queue = this.queue.then(async () => {
        const m = await decodeMessage(data);
        if (m.kind === "static") this.cb.onStatic(m);
        else if (m.kind === "tiles") this.cb.onTiles(m);
        else this.cb.onFrame(m);
      }).catch((e) => { console.error(e); this.status(`avkodningen misslyckades: ${e.message}`); });
    };
    ws.onclose = () => {
      this.ws = null;
      this.status(ok ? "anslutningen bröts — försöker igen" : `ingen server på ${location.host}`);
      setTimeout(() => this.connect(), 2000);
    };
  }

  send(obj) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(obj));
      return true;
    }
    return false;
  }

  // Rektanglar i rutor med nivå, som `{"cmd": "tiles"}` i viewer_server.py.
  requestTiles(rects) {
    const msg = { cmd: "tiles", rects };
    const same = JSON.stringify(msg) === JSON.stringify(this.tileRequest);
    this.tileRequest = msg;
    if (!same) this.send(msg);
  }
}
