// geometri.js — världens mått i meter, ur `grid.py` och `docs/varldens-skala.md`.
//
// Hexgittret har rader och kolumner; udda rader är förskjutna en halv kolumn.
// Cellens yta är en areaenhet, 100 m², och längdenheten 10 m. Sidan arbetar i
// meter med y uppåt: världens x blir x, världens y blir z.

export const METER_PER_ENHET = 10.0;
export const COL_SPACING = Math.sqrt(2.0 / Math.sqrt(3.0));            // enheter
export const ROW_SPACING = COL_SPACING * Math.sqrt(3.0) / 2.0;          // enheter
export const CELL_DX = COL_SPACING * METER_PER_ENHET;                   // m mellan kolumner
export const CELL_DZ = ROW_SPACING * METER_PER_ENHET;                   // m mellan rader

export function extentM(width, height) {
  return [width * CELL_DX, height * CELL_DZ];
}

// Den öppna regionen (P10) har ingen period. Där torusens vikning räknar med
// världens mått tar den öppna regionen ett mått som ingen plats når, så att
// vikningen blir identiteten.
export const INGEN_PERIOD = 1e9;

export function periodM(varld) {
  return varld.oppen ? [INGEN_PERIOD, INGEN_PERIOD] : extentM(varld.width, varld.height);
}

// Cellens mittpunkt i meter, som `Grid.cell_center_x/y`.
export function cellCenterM(row, col) {
  return [(col + 0.5 + 0.5 * (row & 1)) * CELL_DX, (row + 0.5) * CELL_DZ];
}

// Cellen en punkt i meter faller i: närmaste cellcentrum bland raden och
// grannraderna, med torusens wrap. Räcker för kamera och klickning.
export function cellAtM(x, z, width, height) {
  const r0 = Math.floor(z / CELL_DZ - 0.5);
  let best = 0, bd = Infinity;
  for (let dr = 0; dr <= 1; dr++) {
    const r = r0 + dr;
    const odd = ((r % 2) + 2) % 2;
    const c = Math.round(x / CELL_DX - 0.5 - 0.5 * odd);
    for (let dc = -1; dc <= 1; dc++) {
      const cc = c + dc;
      const cx = (cc + 0.5 + 0.5 * odd) * CELL_DX, cz = (r + 0.5) * CELL_DZ;
      const d = (cx - x) ** 2 + (cz - z) ** 2;
      if (d < bd) {
        bd = d;
        const rr = ((r % height) + height) % height, ccw = ((cc % width) + width) % width;
        best = rr * width + ccw;
      }
    }
  }
  return best;
}
