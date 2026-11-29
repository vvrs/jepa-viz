/** The hover card: which tensor, which cell, what value. */
import type { Masks } from "../model/jepa";
import type { Axis } from "../scene/layout";
import type { Hover } from "../scene/view";

/** Gradients and weight changes are tiny; show them in scientific notation instead of as 0.0000. */
const num = (v: number) => (v !== 0 && Math.abs(v) < 1e-3 ? v.toExponential(2) : v.toFixed(4));

const esc = (s: string) => s.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c] as string);

export class Tooltip {
  constructor(
    private el: HTMLElement,
    private grid: number,
  ) {}

  private patch(p: number, masks: Masks | null): string {
    const where = `row ${Math.floor(p / this.grid) + 1}, col ${(p % this.grid) + 1}`;
    if (!masks) return `patch ${where}`;
    const k = masks.targets.findIndex((t) => t.includes(p));
    const kind = masks.context.includes(p) ? "context" : k >= 0 ? `target block ${k + 1}` : "unused";
    return `patch ${where} <span class="dim">(${kind})</span>`;
  }

  private axis(a: Axis, i: number, masks: Masks | null): string {
    if (a.kind === "token") return this.patch(a.tokens[i], masks);
    if (a.kind === "index") return a.describe ? esc(a.describe(i)) : `${esc(a.name)} ${i}`;
    return "";
  }

  /** `masks` is null when no masking is in play. `avoid` is a rectangle the card must not cover, such as the Input card. */
  show(h: Hover | null, masks: Masks | null, bounds: DOMRect, avoid?: DOMRect): void {
    if (!h) {
      this.el.hidden = true;
      return;
    }
    const s = h.block;
    const rows: string[] = [];
    if (s.image) {
      const p = Math.floor(h.row / s.image.patch) * s.image.grid + Math.floor(h.col / s.image.patch);
      rows.push(`<div>pixel ${h.col}, ${h.row} · ${this.patch(p, masks)}</div>`);
      if (s.describe) rows.push(`<div class="value">${esc(s.describe(h.col, h.row))}</div>`);
    } else if (s.colAxis.kind === "token" && s.rowAxis.kind === "token" && !s.unit) {
      rows.push(`<div>${this.patch(s.colAxis.tokens[h.col], masks)}</div><div class="dim">attends to</div><div>${this.patch(s.rowAxis.tokens[h.row], masks)}</div>`);
      rows.push(`<div class="value">${((s.value?.(h.col, h.row) ?? 0) * 100).toFixed(1)}% <span class="dim">of its attention</span></div>`);
    } else if (s.describe) {
      rows.push(`<div class="value">${esc(s.describe(h.col, h.row))}</div>`);
    } else {
      rows.push(`<div>${this.axis(s.colAxis, h.col, masks)}</div><div>${this.axis(s.rowAxis, h.row, masks)}</div>`);
      if (s.value) rows.push(`<div class="value">${num(s.value(h.col, h.row))}${s.unit ? ` <span class="dim">${esc(s.unit)}</span>` : ""}</div>`);
    }
    const note = s.inert ?? s.note;
    this.el.innerHTML = `<div class="tt-title role-${s.role}">${esc(s.title)}</div><div class="tt-shape">${s.cols} × ${s.rows} cells${s.inert ? " · untouched by this pass" : ""}</div>${rows.join("")}<div class="tt-note">${esc(note)}</div>`;
    this.el.hidden = false;
    const w = this.el.offsetWidth;
    const hgt = this.el.offsetHeight;
    let x = h.clientX - bounds.left + 18;
    let y = h.clientY - bounds.top + 18;
    if (y + hgt > bounds.height - 8) y = Math.max(8, h.clientY - bounds.top - hgt - 14);
    const covers = avoid && x + w > avoid.left - bounds.left - 8 && y < avoid.bottom - bounds.top + 8 && y + hgt > avoid.top - bounds.top - 8;
    if (x + w > bounds.width - 8 || covers) x = h.clientX - bounds.left - w - 14;
    this.el.style.transform = `translate(${Math.max(8, x)}px, ${y}px)`;
  }
}
