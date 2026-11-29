/** The three.js side: meshes for a Layout, camera moves, hover picking, labels, and the reveal animation. */
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { blockMaterial, disposeMaterial } from "./blockMaterial";
import { css, ROLE } from "./colors";
import type { ArrowSpec, BlockSpec, Layout } from "./layout";

const DEPTH = 1.6;

export interface Hover {
  block: BlockSpec;
  col: number;
  row: number;
  /** The patch the hovered column stands for, or -1. */
  patch: number;
  /** In an attention map, the patch the hovered row stands for; otherwise -1. */
  patch2: number;
  clientX: number;
  clientY: number;
}

export interface Framing {
  /** Id prefixes of the blocks to fit in view. */
  ids: string[];
  /** Radians. Positive yaw looks from the right, positive pitch from above. */
  yaw?: number;
  pitch?: number;
  /** Extra room around the fitted blocks; 1 is a tight fit. */
  pad?: number;
}

interface Item {
  spec: BlockSpec;
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial>;
  label: HTMLDivElement;
  labelShown: boolean;
  reveal: number;
  from: number;
  to: number;
  start: number;
  dur: number;
  dim: number;
  dimTo: number;
}

interface Tween {
  fromPos: THREE.Vector3;
  toPos: THREE.Vector3;
  fromTarget: THREE.Vector3;
  toTarget: THREE.Vector3;
  start: number;
  dur: number;
}

/** A prefix names a block or a dotted group of them; a trailing * makes it a raw string prefix. */
export const matches = (id: string, prefixes: readonly string[]) =>
  prefixes.some((p) => (p.endsWith("*") ? id.startsWith(p.slice(0, -1)) : id === p || id.startsWith(p + ".")));
const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

interface ArrowRange {
  from: string;
  to: string;
  start: number;
  count: number;
}

/** All arrows in one mesh. Each arrow owns a run of vertices whose alpha is set as blocks come and go. */
function arrowMesh(arrows: ArrowSpec[]): { mesh: THREE.Mesh; ranges: ArrowRange[] } {
  const pos: number[] = [];
  const col: number[] = [];
  const ranges: ArrowRange[] = [];
  const z = DEPTH / 2;
  const HEAD = 3.2;
  const HALF = 0.42;
  for (const a of arrows) {
    const start = pos.length / 3;
    const c = new THREE.Color(css(ROLE[a.role].pos));
    const tri = (x1: number, y1: number, x2: number, y2: number, x3: number, y3: number) => {
      pos.push(x1, -y1, z, x2, -y2, z, x3, -y3, z);
      for (let i = 0; i < 3; i++) col.push(c.r, c.g, c.b, 1);
    };
    const quad = (ax: number, ay: number, bx: number, by: number) => {
      const len = Math.hypot(bx - ax, by - ay) || 1;
      const nx = (-(by - ay) / len) * HALF;
      const ny = ((bx - ax) / len) * HALF;
      tri(ax + nx, ay + ny, ax - nx, ay - ny, bx - nx, by - ny);
      tri(ax + nx, ay + ny, bx - nx, by - ny, bx + nx, by + ny);
    };
    const pts = a.points.map((p) => [...p] as [number, number]);
    const n = pts.length;
    const [ex, ey] = pts[n - 1];
    const [px, py] = pts[n - 2];
    const len = Math.hypot(ex - px, ey - py) || 1;
    const ux = (ex - px) / len;
    const uy = (ey - py) / len;
    const head = Math.min(HEAD, len * 0.6);
    const bx = ex - ux * head;
    const by = ey - uy * head;
    pts[n - 1] = [bx, by];
    for (let i = 0; i < n - 1; i++) {
      // run each bend on by the half width so the corner closes
      const sdx = pts[i + 1][0] - pts[i][0];
      const sdy = pts[i + 1][1] - pts[i][1];
      const sl = Math.hypot(sdx, sdy) || 1;
      const ext = i === n - 2 ? 0 : HALF;
      quad(pts[i][0], pts[i][1], pts[i + 1][0] + (sdx / sl) * ext, pts[i + 1][1] + (sdy / sl) * ext);
    }
    const w = head * 0.5;
    tri(bx - uy * w, by + ux * w, bx + uy * w, by - ux * w, ex, ey);
    ranges.push({ from: a.from, to: a.to, start, count: pos.length / 3 - start });
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute("color", new THREE.Float32BufferAttribute(col, 4));
  const mesh = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, side: THREE.DoubleSide, depthWrite: false }));
  return { mesh, ranges };
}

export class View {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(36, 1, 1, 20000);
  private controls: OrbitControls;
  private box = new THREE.BoxGeometry(1, 1, 1).translate(0.5, 0.5, 0.5);
  private items: Item[] = [];
  private arrows: THREE.Mesh | null = null;
  private arrowRanges: ArrowRange[] = [];
  private byId = new Map<string, Item>();
  private headings: { el: HTMLDivElement; x: number; y: number; level: number; shown: boolean; half: number; of: Item[] }[] = [];
  private labels: HTMLDivElement;
  private raycaster = new THREE.Raycaster();
  private pointer: { x: number; y: number } | null = null;
  private pointerMoved = false;
  private dragging = false;
  private tween: Tween | null = null;
  private dirty = true;
  private stage = Infinity;
  private reverse = false;
  private focus: string[] | null = null;
  private hoverKey = "";
  private animating = false;

  onHover: (h: Hover | null) => void = () => {};
  /** Width in pixels of whatever covers the canvas's right edge, so framing can avoid it. */
  rightInset: () => number = () => 0;

  constructor(private host: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(0x000000, 0);
    host.appendChild(this.renderer.domElement);
    this.labels = document.createElement("div");
    this.labels.className = "labels";
    host.appendChild(this.labels);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.12;
    this.controls.screenSpacePanning = true;
    this.controls.zoomToCursor = true;
    this.controls.minDistance = 6;
    this.controls.maxDistance = 14000;
    this.controls.zoomSpeed = 1.4;
    this.controls.mouseButtons = { LEFT: THREE.MOUSE.PAN, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.ROTATE };
    this.controls.touches = { ONE: THREE.TOUCH.PAN, TWO: THREE.TOUCH.DOLLY_ROTATE };
    this.controls.addEventListener("start", () => {
      this.tween = null; // the user took the camera; stop flying it
      this.dragging = true;
    });
    this.controls.addEventListener("end", () => (this.dragging = false));
    this.controls.addEventListener("change", () => (this.dirty = true));

    const el = this.renderer.domElement;
    el.addEventListener("pointermove", (e) => {
      this.pointer = { x: e.clientX, y: e.clientY };
      this.pointerMoved = true;
    });
    el.addEventListener("pointerleave", () => {
      this.pointer = null;
      this.pointerMoved = true;
    });
    el.addEventListener("contextmenu", (e) => e.preventDefault());
    new ResizeObserver(() => this.resize()).observe(host);
    this.resize();
    this.renderer.setAnimationLoop((t) => this.frame(t));
  }

  /** Call after the canvas or whatever overlaps it changes size. */
  resize(): void {
    const w = Math.max(1, this.host.clientWidth);
    const h = Math.max(1, this.host.clientHeight);
    this.renderer.setSize(w, h);
    // Shift the optical centre left by half the inset, so "centred" means centred in the free area.
    const inset = this.inset();
    this.camera.aspect = (w + inset) / h;
    this.camera.setViewOffset(w + inset, h, inset, 0, w, h);
    this.camera.updateProjectionMatrix();
    this.dirty = true;
  }

  private inset(): number {
    return Math.min(this.rightInset(), this.host.clientWidth * 0.4);
  }

  /** An arrow is as visible as the dimmer of the two blocks it joins. */
  private fadeArrows(): void {
    if (!this.arrows) return;
    const color = this.arrows.geometry.getAttribute("color") as THREE.BufferAttribute;
    const vis = (id: string) => {
      const it = this.byId.get(id);
      return it ? (0.1 + 0.5 * it.reveal) * (1 - 0.85 * it.dim) : 0;
    };
    for (const r of this.arrowRanges) {
      const a = Math.min(vis(r.from), vis(r.to));
      for (let i = r.start; i < r.start + r.count; i++) color.setW(i, a);
    }
    color.needsUpdate = true;
  }

  /**
   * Replace everything drawn. Focus and camera carry over. So does the stage, unless `fresh` is set:
   * then every staged block starts hidden, ready for `setStage` to sweep it in.
   */
  setLayout(layout: Layout, fresh = false): void {
    if (fresh) this.stage = -1;
    this.reverse = layout.reverse ?? false;
    for (const it of this.items) {
      this.scene.remove(it.mesh);
      disposeMaterial(it.mesh.material);
      it.label.remove();
    }
    for (const h of this.headings) h.el.remove();
    if (this.arrows) {
      this.scene.remove(this.arrows);
      this.arrows.geometry.dispose();
      (this.arrows.material as THREE.Material).dispose();
    }
    this.items = layout.blocks.map((spec) => {
      const mesh = new THREE.Mesh(this.box, blockMaterial(spec, ROLE[spec.role === "weight" ? "weight" : spec.role].pos));
      mesh.scale.set(spec.cols, spec.rows, DEPTH);
      mesh.position.set(spec.x, -(spec.y + spec.rows), 0);
      mesh.userData.index = 0;
      this.scene.add(mesh);
      const label = document.createElement("div");
      label.className = `label role-${spec.role}`;
      label.textContent = spec.label;
      this.labels.appendChild(label);
      const reveal = spec.stage <= this.stage ? 1 : 0;
      const dim = this.focus && !matches(spec.id, this.focus) ? 1 : 0;
      mesh.material.uniforms.uReveal.value = reveal;
      mesh.material.uniforms.uSweep.value = this.reverse ? -1 : 1;
      mesh.material.uniforms.uDim.value = dim;
      return { spec, mesh, label, labelShown: false, reveal, from: reveal, to: reveal, start: 0, dur: 0, dim, dimTo: dim };
    });
    this.items.forEach((it, i) => (it.mesh.userData.index = i));
    this.headings = layout.headings.map((h) => {
      const el = document.createElement("div");
      el.className = `heading level-${h.level} role-${h.role}`;
      el.textContent = h.text;
      this.labels.appendChild(el);
      return { el, x: h.x, y: h.y, level: h.level, shown: false, half: el.offsetWidth / 2, of: this.items.filter((it) => matches(it.spec.id, [h.of])) };
    });
    this.byId = new Map(this.items.map((it) => [it.spec.id, it]));
    const built = arrowMesh(layout.arrows);
    this.arrows = built.mesh;
    this.arrowRanges = built.ranges;
    this.scene.add(this.arrows);
    this.fadeArrows();
    this.hoverKey = "";
    this.pointerMoved = true;
    this.dirty = true;
  }

  /** Show every block up to `stage`. Blocks of exactly this stage sweep in when `animate` is set. */
  setStage(stage: number, animate: boolean): void {
    const now = performance.now();
    const fresh = this.items.filter((it) => it.spec.stage === stage && it.reveal < 1);
    const stagger = Math.min(90, 2200 / Math.max(1, fresh.length));
    let k = 0;
    // blocks are built in the order data flows; the backward pass reaches them in the opposite order
    for (const it of this.reverse ? [...this.items].reverse() : this.items) {
      const to = it.spec.stage <= stage ? 1 : 0;
      if (animate && to === 1 && it.spec.stage === stage && it.reveal < 1) {
        it.from = it.reveal = 0;
        it.to = 1;
        it.start = now + 250 + k++ * stagger;
        it.dur = 650;
      } else {
        it.from = it.to = it.reveal = to;
        it.dur = 0;
        it.mesh.material.uniforms.uReveal.value = to;
      }
    }
    this.stage = stage;
    this.animating = true;
    this.dirty = true;
  }

  /** Fade every block whose id matches none of the prefixes. Null clears the focus. */
  setFocus(prefixes: string[] | null): void {
    this.focus = prefixes;
    for (const it of this.items) it.dimTo = prefixes && !matches(it.spec.id, prefixes) ? 1 : 0;
    this.animating = true;
    this.dirty = true;
  }

  frameOn(f: Framing, immediate = false): void {
    const hit = this.items.filter((it) => matches(it.spec.id, f.ids));
    if (hit.length === 0) return;
    const box = new THREE.Box3();
    for (const it of hit) {
      const s = it.spec;
      box.expandByPoint(new THREE.Vector3(s.x, -s.y, 0));
      box.expandByPoint(new THREE.Vector3(s.x + s.cols, -(s.y + s.rows), DEPTH));
    }
    const center = box.getCenter(new THREE.Vector3());
    const yaw = f.yaw ?? 0;
    const pitch = f.pitch ?? 0;
    const dir = new THREE.Vector3(Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch));
    const right = new THREE.Vector3().crossVectors(dir.clone().negate(), new THREE.Vector3(0, 1, 0)).normalize();
    const up = new THREE.Vector3().crossVectors(right, dir.clone().negate());

    // The closest distance at which all eight corners of the box sit inside the frustum.
    // The frustum's centre already sits in the middle of the area the Input card leaves free.
    const tanY = Math.tan((this.camera.fov * Math.PI) / 360);
    const tanX = (tanY * (this.host.clientWidth - this.inset())) / this.host.clientHeight;
    let dist = 0;
    const rel = new THREE.Vector3();
    for (let i = 0; i < 8; i++) {
      rel.set(i & 1 ? box.max.x : box.min.x, i & 2 ? box.max.y : box.min.y, i & 4 ? box.max.z : box.min.z).sub(center);
      const along = rel.dot(dir);
      dist = Math.max(dist, along + Math.abs(rel.dot(right)) / tanX, along + Math.abs(rel.dot(up)) / tanY);
    }
    const toTarget = center;
    const toPos = center.clone().addScaledVector(dir, dist * (f.pad ?? 1.12));
    if (immediate) {
      this.camera.position.copy(toPos);
      this.controls.target.copy(toTarget);
      this.tween = null;
    } else {
      this.tween = { fromPos: this.camera.position.clone(), toPos, fromTarget: this.controls.target.clone(), toTarget, start: performance.now(), dur: 1100 };
    }
    this.dirty = true;
  }

  private pick(): void {
    this.pointerMoved = false;
    let hover: Hover | null = null;
    if (this.pointer && !this.dragging) {
      const r = this.renderer.domElement.getBoundingClientRect();
      const ndc = new THREE.Vector2(((this.pointer.x - r.left) / r.width) * 2 - 1, -((this.pointer.y - r.top) / r.height) * 2 + 1);
      this.raycaster.setFromCamera(ndc, this.camera);
      const hits = this.raycaster.intersectObjects(
        this.items.filter((it) => it.reveal > 0.5).map((it) => it.mesh),
        false,
      );
      if (hits.length) {
        const it = this.items[hits[0].object.userData.index as number];
        const s = it.spec;
        const col = Math.min(s.cols - 1, Math.max(0, Math.floor(hits[0].point.x - s.x)));
        const row = Math.min(s.rows - 1, Math.max(0, Math.floor(-hits[0].point.y - s.y)));
        let patch = s.colAxis.kind === "token" ? s.colAxis.tokens[col] : -1;
        if (s.image) patch = Math.floor(row / s.image.patch) * s.image.grid + Math.floor(col / s.image.patch);
        const patch2 = s.rowAxis.kind === "token" ? s.rowAxis.tokens[row] : -1;
        hover = { block: s, col, row, patch, patch2, clientX: this.pointer.x, clientY: this.pointer.y };
      }
    }
    this.onHover(hover);
    const key = hover ? `${hover.block.id}:${hover.col}:${hover.row}` : "";
    if (key !== this.hoverKey) {
      this.hoverKey = key;
      this.highlight(hover);
    }
  }

  /** Light the hovered token's column in every block that has it, and its patch on every image. */
  private highlight(h: Hover | null): void {
    const patch = h?.patch ?? -1;
    const patch2 = h?.patch2 ?? -1;
    for (const it of this.items) {
      const u = it.mesh.material.uniforms;
      if (it.spec.image) {
        u.uHiPatch.value.set(patch, patch2);
        continue;
      }
      const own = h?.block === it.spec;
      const c = it.spec.colAxis.kind === "token" && patch >= 0 ? it.spec.colAxis.tokens.indexOf(patch) : own && h ? h.col : -1;
      const r = own && h ? h.row : -1;
      u.uHi.value.set(c, r);
    }
    this.dirty = true;
  }

  private frame(now: number): void {
    if (this.tween) {
      const t = Math.min(1, (now - this.tween.start) / this.tween.dur);
      const e = ease(t);
      this.camera.position.lerpVectors(this.tween.fromPos, this.tween.toPos, e);
      this.controls.target.lerpVectors(this.tween.fromTarget, this.tween.toTarget, e);
      if (t >= 1) this.tween = null;
      this.dirty = true;
    }
    this.controls.update();

    if (this.animating) {
      let busy = false;
      for (const it of this.items) {
        if (it.dur > 0) {
          const t = Math.min(1, Math.max(0, (now - it.start) / it.dur));
          it.reveal = it.from + (it.to - it.from) * ease(t);
          it.mesh.material.uniforms.uReveal.value = it.reveal;
          if (t >= 1) it.dur = 0;
          else busy = true;
        }
        if (it.dim !== it.dimTo) {
          const step = 0.09 * Math.sign(it.dimTo - it.dim);
          it.dim = Math.abs(it.dimTo - it.dim) <= Math.abs(step) ? it.dimTo : it.dim + step;
          it.mesh.material.uniforms.uDim.value = it.dim;
          busy = busy || it.dim !== it.dimTo;
        }
      }
      this.animating = busy;
      this.fadeArrows();
      this.dirty = true;
    }

    if (this.pointerMoved && !this.tween) this.pick();
    if (!this.dirty) return;
    this.dirty = false;

    const d = this.camera.position.distanceTo(this.controls.target);
    this.camera.near = Math.min(60, Math.max(0.4, d / 120));
    this.camera.far = Math.max(9000, d * 6);
    this.camera.updateProjectionMatrix();
    this.renderer.render(this.scene, this.camera);
    this.placeLabels();
  }

  private placeLabels(): void {
    const w = this.host.clientWidth;
    const h = this.host.clientHeight;
    const a = new THREE.Vector3();
    const b = new THREE.Vector3();
    const project = (v: THREE.Vector3, x: number, y: number) => {
      v.set(x, y, DEPTH).project(this.camera);
      return v;
    };
    for (const it of this.items) {
      const s = it.spec;
      project(a, s.x, -s.y);
      project(b, s.x + s.cols, -s.y);
      const x = (a.x * 0.5 + 0.5) * w;
      const y = (-a.y * 0.5 + 0.5) * h;
      const width = Math.abs(b.x - a.x) * 0.5 * w;
      const pxPerCell = width / s.cols;
      const need = Math.max(34, s.label.length * 5.4);
      const show = a.z < 1 && it.reveal > 0.5 && it.dim < 0.5 && pxPerCell > 1.6 && width > need && x > -200 && x < w && y > 4 && y < h + 20;
      if (show) it.label.style.transform = `translate(${x.toFixed(1)}px, ${(y - 4).toFixed(1)}px) translateY(-100%)`;
      if (show !== it.labelShown) {
        it.labelShown = show;
        it.label.classList.toggle("on", show);
      }
    }
    const free = w - this.inset();
    for (const hd of this.headings) {
      project(a, hd.x, -hd.y);
      project(b, hd.x + 10, -hd.y);
      const scale = (Math.abs(b.x - a.x) * 0.5 * w) / 10;
      const x = (a.x * 0.5 + 0.5) * w;
      const y = (-a.y * 0.5 + 0.5) * h;
      const range = hd.level === 1 ? [0.22, 9] : [1.1, 9];
      const lit = hd.of.some((it) => it.dim < 0.5 && it.reveal > 0.5);
      const show = lit && a.z < 1 && scale > range[0] && scale < range[1] && x > -hd.half && x < free && y > 16 && y < h;
      // keep the whole label clear of the canvas edge and of the Input card while its anchor is near either
      const cx = Math.min(free - hd.half - 8, Math.max(hd.half + 8, x));
      if (show) hd.el.style.transform = `translate(${cx.toFixed(1)}px, ${y.toFixed(1)}px) translate(-50%, -100%)`;
      if (show !== hd.shown) {
        hd.shown = show;
        hd.el.classList.toggle("on", show);
      }
    }
  }
}
