// bild.js — skärmbilden (0554, docs/bilden.md 20): B sparar det som syns.
//
// Bilden är vyn som den står, landskapet eller planeten, med markörerna om
// de är på. HUD:en och konventionerna är text i sidan och ritas inte in.
// De följer i stället med som metadata, tillsammans med kamerans läge och
// den bildruta som visas. Servern lägger till körningen, modellens version
// och den verkliga tiden och sparar bilden (`viewer_server._spara_bild`).

function base64(buf) {
  const u8 = new Uint8Array(buf);
  let s = "";
  for (let i = 0; i < u8.length; i += 0x8000) {
    s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
  }
  return btoa(s);
}

// `vy` är huvudduken (WebGL, med preserveDrawingBuffer), `markor` den
// genomskinliga duken ovanpå, eller null när markörerna inte ritas.
export async function taBild({ vy, markor, vyLage }) {
  const c = document.createElement("canvas");
  c.width = vy.width;
  c.height = vy.height;
  const ctx = c.getContext("2d");
  ctx.drawImage(vy, 0, 0);
  if (markor) ctx.drawImage(markor, 0, 0, c.width, c.height);
  const blob = await new Promise((ok) => c.toBlob(ok, "image/png"));
  if (!blob) throw new Error("duken gav ingen bild");
  const kropp = JSON.stringify({
    png: base64(await blob.arrayBuffer()),
    vy: { ...vyLage, bildpunkter: [c.width, c.height] },
  });
  const r = await fetch("/bild", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: kropp,
  });
  if (!r.ok) throw new Error((await r.text()).trim() || `servern svarade ${r.status}`);
  return (await r.json()).fil;
}
