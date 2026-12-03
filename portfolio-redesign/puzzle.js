/*
 * puzzle.js: the hero background. A metal jigsaw that is also a chip: IT in the middle, the rest
 * of the business locked around it, client relations plugged straight into IT, and the board keeps
 * growing until it is the whole background. Pulses always run in from the edges of the
 * organisation to IT, under an even light from the top right. IT locks in last, and the circuits wake when it does.
 */
(function () {
  'use strict';

  const THREE_URL = 'https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.min.js';
  const TEAL = 0x94cbbd;
  const B = { c0: -10, c1: 7, r0: -8, r1: 8 };            // enough board to fill any hero, wide or tall
  const DEPTH = 0.14, BEVEL = 0.025, TOP = DEPTH + BEVEL, TILT = -0.36;
  const IT_LANDS = 2.0;                                    // seconds: when IT locks in and the circuits wake
  const EXTENT = 3.6;                                      // the camera frames the organisation and stays there while the board grows
  const AREAS = [                                          // [column, row], row grows upward; order is the order they lock in
    { name: 'Client relations', at: [1, 0] },              // shares an edge with IT: the one direct plug
    { name: 'Management', at: [0, 1] },
    { name: 'Operations', at: [0, -1] },
    { name: 'Accounting', at: [-1, 0] },
    { name: 'Sales', at: [1, 1] },
    { name: 'Quality control', at: [1, -1] },
    { name: 'Purchasing', at: [-1, -1] },
    { name: 'Communication', at: [-1, 1] },
    { name: 'IT', at: [0, 0] }                             // last of all: the piece that connects the rest and wakes the circuits
  ];
  const KNOB = [[0.44, 0.02, 0.33, 0.24, 0.5, 0.24], [0.67, 0.24, 0.56, 0.02, 0.64, 0]];
  const DIRS = [[0, -1], [1, 0], [0, 1], [-1, 0]];         // bottom, right, top, left
  const inside = (c, r) => c >= B.c0 && c <= B.c1 && r >= B.r0 && r <= B.r1;

  function rng(seed) {                                     // mulberry32: the same board on every visit
    return function () {
      seed |= 0; seed = seed + 0x6D2B79F5 | 0;
      let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
  }

  /* each shared edge gets one tab: + means the lower or left piece owns it */
  function edgeSigns(rand) {
    const map = new Map();
    for (let c = B.c0; c <= B.c1; c++) for (let r = B.r0; r <= B.r1; r++) {
      if (c < B.c1) map.set('x' + c + ',' + r, rand() < 0.5 ? 1 : -1);
      if (r < B.r1) map.set('y' + c + ',' + r, rand() < 0.5 ? 1 : -1);
    }
    map.set('x0,0', 1);                                    // IT reaches into Client relations
    return map;
  }
  function sides(map, c, r) {                              // outward tab sign for bottom, right, top, left
    return [
      r > B.r0 ? -map.get('y' + c + ',' + (r - 1)) : 0,
      c < B.c1 ? map.get('x' + c + ',' + r) : 0,
      r < B.r1 ? map.get('y' + c + ',' + r) : 0,
      c > B.c0 ? -map.get('x' + (c - 1) + ',' + r) : 0
    ];
  }

  function pieceShape(THREE, s) {
    const shape = new THREE.Shape();
    const edges = [[-0.5, -0.5, 1, 0], [0.5, -0.5, 0, 1], [0.5, 0.5, -1, 0], [-0.5, 0.5, 0, -1]];
    shape.moveTo(-0.5, -0.5);
    edges.forEach(([ax, ay, dx, dy], k) => {
      const nx = dy, ny = -dx, sg = s[k];                  // outward normal of a counter-clockwise edge
      const p = (u, v) => [ax + dx * u + nx * v * sg, ay + dy * u + ny * v * sg];
      if (sg) {
        shape.lineTo(...p(0.36, 0));
        for (const k2 of KNOB) shape.bezierCurveTo(...p(k2[0], k2[1]), ...p(k2[2], k2[3]), ...p(k2[4], k2[5]));
      }
      shape.lineTo(...p(1, 0));
    });
    return shape;
  }

  /* pulses ride data lines: every row and every column of the board is one, split in two at IT.
     Each half (and each bus lane) gets its own seed, so pulses come from everywhere at their own pace */
  const hash01 = (a, b, c, d) => { const s = Math.sin(a * 12.9898 + b * 78.233 + c * 37.719 + d * 4.581) * 43758.5453; return s - Math.floor(s); };
  function lineOf(axis, index, half, lane) {
    const near = Math.abs(index) <= 1;                     // lines through the organisation also send pulses out
    const out = !near ? 0.05 : index === 0 ? (lane ? 0.2 : 0.35) : (lane ? 0.12 : 0.22);
    return { axis, seed: hash01(axis === 'x' ? 1 : 2, index, half, lane), out };
  }

  /* circuits: a trace (and a bus lane beside it) from near the middle to the centre of every edge that meets a neighbour,
     jogging at 45 degrees like a board, plus a couple of short stubs */
  function circuitPaths(rand, c, r, area) {
    const paths = [];
    DIRS.forEach(([dx, dy]) => {
      if (!inside(c + dx, r + dy)) return;
      const px = -dy, py = dx;                             // across the trace
      const horizontal = dx !== 0;
      const start = area && horizontal ? 0.41 : 0.13;    // named pieces keep the middle clear for the name
      const j = start < 0.4 ? [-0.12, 0, 0.12][Math.floor(rand() * 3)] : 0;
      const pts = [[dx * start + px * j, dy * start + py * j]];
      if (j) {
        pts.push([dx * (start + 0.08) + px * j, dy * (start + 0.08) + py * j]);
        pts.push([dx * (start + 0.08 + Math.abs(j)), dy * (start + 0.08 + Math.abs(j))]);
      }
      pts.push([dx * 0.5, dy * 0.5]);
      const axis = horizontal ? 'x' : 'y', index = horizontal ? r : c;
      const half = Math.sign(horizontal ? c + dx * 0.25 : r + dy * 0.25);
      paths.push({ pts, ...lineOf(axis, index, half, 0) });
      // a second lane beside it, like a bus; offset along +x or +y so both pieces' halves meet at the edge
      const qx = Math.abs(dy) * 0.055, qy = Math.abs(dx) * 0.055, from = Math.max(start, 0.3) + 0.02;
      const lane = [[dx * from + qx, dy * from + qy], [dx * 0.5 + qx, dy * 0.5 + qy]];
      paths.push({ pts: lane, ...lineOf(axis, index, half, 1) });
    });
    for (let i = 0; i < 2; i++) {
      const sx = (rand() < 0.5 ? -1 : 1) * (0.2 + rand() * 0.14), sy = (rand() < 0.5 ? -1 : 1) * (0.2 + rand() * 0.14);
      const hx = sx > 0 ? -1 : 1, hy = sy > 0 ? -1 : 1, run = 0.06 + rand() * 0.06;
      const a = [sx, sy], b = rand() < 0.5 ? [sx + hx * run, sy] : [sx, sy + hy * run];
      const d = [b[0] + hx * 0.05, b[1] + hy * 0.05];
      paths.push({ pts: [a, b, d], axis: null, seed: rand(), out: 0 });   // a stub flickers on its own
    }
    return paths;
  }

  /* bends become short curves instead of hard corners */
  function soften(pts, radius) {
    if (pts.length < 3) return pts;
    const out = [pts[0]];
    for (let i = 1; i < pts.length - 1; i++) {
      const [px, py] = pts[i - 1], [x, y] = pts[i], [nx, ny] = pts[i + 1];
      const l1 = Math.hypot(x - px, y - py), l2 = Math.hypot(nx - x, ny - y), r = Math.min(radius, l1 / 2, l2 / 2);
      const a = [x - (x - px) / l1 * r, y - (y - py) / l1 * r], b = [x + (nx - x) / l2 * r, y + (ny - y) / l2 * r];
      for (let k = 0; k <= 6; k++) {
        const t = k / 6, u = 1 - t;
        out.push([u * u * a[0] + 2 * u * t * x + t * t * b[0], u * u * a[1] + 2 * u * t * y + t * t * b[1]]);
      }
    }
    out.push(pts[pts.length - 1]);
    return out;
  }

  /* every trace segment and joint is a quad whose `shape` coordinate is the distance field the shader draws:
     across a segment it is the offset from the centre line, on a joint the offset from its centre */
  const HALO = 0.06;                                       // how far the glow reaches around a trace
  function ribbonGeometry(THREE, paths, cx, cy, born) {
    const pos = [], line = [], shape = [], idx = [];
    const z = TOP + 0.004;
    let seed = 0, out = 0;
    const quad = (corners, shapes, ra, rb) => {
      const i = pos.length / 3;
      corners.forEach(([x, y]) => pos.push(x, y, z));
      shapes.forEach(([u, v]) => shape.push(u, v));
      line.push(ra, seed, out, ra, seed, out, rb, seed, out, rb, seed, out);
      idx.push(i, i + 1, i + 2, i + 1, i + 3, i + 2);
    };
    const disc = (x, y, h, s) => quad([[x - s, y + s], [x - s, y - s], [x + s, y + s], [x + s, y - s]],
      [[-s, s], [-s, -s], [s, s], [s, -s]], h, h);
    paths.forEach(p => {
      const pts = soften(p.pts, 0.05);
      seed = p.seed; out = p.out;
      // how far along its line a point sits: distance from IT's row or column on the finished board, or along the stub
      const run = p.axis === 'x' ? (x) => Math.abs(x + cx) : p.axis === 'y' ? (x, y) => Math.abs(y + cy)
        : (x, y) => Math.hypot(x - pts[0][0], y - pts[0][1]) * 4;
      for (let i = 0; i < pts.length - 1; i++) {
        const [ax, ay] = pts[i], [bx, by] = pts[i + 1];
        const len = Math.hypot(bx - ax, by - ay) || 1e-6, nx = -(by - ay) / len * HALO, ny = (bx - ax) / len * HALO;
        quad([[ax + nx, ay + ny], [ax - nx, ay - ny], [bx + nx, by + ny], [bx - nx, by - ny]],
          [[0, HALO], [0, -HALO], [0, HALO], [0, -HALO]], run(ax, ay), run(bx, by));
      }
      pts.forEach(([x, y]) => disc(x, y, run(x, y), HALO));   // round joints and round ends
    });
    const n = pos.length / 3;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    g.setAttribute('line', new THREE.Float32BufferAttribute(line, 3));
    g.setAttribute('shape', new THREE.Float32BufferAttribute(shape, 2));
    g.setAttribute('born', new THREE.Float32BufferAttribute(new Array(n).fill(born), 1));
    g.setIndex(idx);
    return g;
  }

  function labelTexture(THREE, text) {
    const c = document.createElement('canvas');
    c.width = 1024; c.height = 192;                        // twice the texels the label covers on a retina screen
    const g = c.getContext('2d'), t = text.toUpperCase();
    let size = 100;
    const font = s => '500 ' + s + 'px "Chivo Mono", ui-monospace, monospace';
    g.font = font(size);
    while (g.measureText(t).width > c.width * 0.9 && size > 12) { size -= 2; g.font = font(size); }
    g.fillStyle = '#f8f0e3'; g.textAlign = 'center'; g.textBaseline = 'middle';
    g.fillText(t, c.width / 2, c.height / 2 + 4);
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace; tex.anisotropy = 8;   // the board is tilted: keep the names crisp at an angle
    return { tex, aspect: c.height / c.width };
  }

  const VERT = `
    attribute vec3 line; attribute float born; attribute vec2 shape;
    varying vec3 vLine; varying float vBorn; varying vec2 vShape;
    void main() {
      vLine = line; vBorn = born; vShape = shape;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }`;
  const FRAG = `
    uniform vec3 uColor; uniform vec3 uHot;
    uniform float uClock; uniform float uPulse; uniform float uWake;
    varying vec3 vLine; varying float vBorn; varying vec2 vShape;
    float hash(float n) { return fract(sin(n) * 43758.5453); }
    // one channel of pulses travelling toward larger s; only some cycles carry a pulse, so they arrive irregularly
    float pulse(float s, float seed, float density) {
      float speed = 0.2 + fract(seed * 7.31) * 0.25;
      float ph = uPulse * speed - s * 0.42 + seed * 11.0;
      float live = step(1.0 - density, hash(floor(ph) * 1.7 + seed * 97.0));
      return live * pow(1.0 - fract(ph), 14.0);
    }
    void main() {
      float on = clamp((uClock - vBorn - 0.55) / 0.5, 0.0, 1.0);
      float run = vLine.x, seed = vLine.y, outward = vLine.z;
      float wave = pulse(-run, seed, 0.4)                  // in from the edges, line by line
                 + pulse(run, fract(seed * 3.7 + 0.31), outward);   // and, now and then, out from the organisation
      wave = min(wave, 1.0) * uWake;
      float base = mix(0.1, 0.55, uWake);                  // dim until IT is in, then clearly there
      float d = length(vShape), aa = fwidth(d) + 1e-4;
      float core = 1.0 - smoothstep(0.0085 - aa, 0.0085 + aa, d);   // a crisp core inside a soft halo
      float glow = exp(-pow(d / 0.026, 2.0));
      vec3 col = mix(uColor, uHot, wave * 0.85);           // the pulse runs white-hot
      float i = on * (core * (base + wave * 1.3) + glow * (base * 0.28 + wave * 0.55));
      gl_FragColor = vec4(col * i, i);
    }`;

  const easeOutBack = k => { const c1 = 1.2, c3 = c1 + 1; return 1 + c3 * Math.pow(k - 1, 3) + c1 * Math.pow(k - 1, 2); };
  const easeOut = k => 1 - Math.pow(1 - k, 3);

  async function mount(opts) {
    const { canvas, hero, reduced, frame } = opts;
    let THREE, renderer;
    try {
      THREE = await import(THREE_URL);
      renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'high-performance' });
    } catch (err) { return null; }
    try { await document.fonts.load('500 100px "Chivo Mono"'); } catch (err) { /* a fallback face still reads */ }

    const rand = rng(909), signs = edgeSigns(rand);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 120);
    const board = new THREE.Group();
    board.rotation.x = TILT;
    scene.add(board);

    /* every piece reads a little in the dark; an even light from the top right lights every piece as it arrives */
    scene.add(new THREE.HemisphereLight(0xcfe3dc, 0x0a120e, 0.55));
    const rim = new THREE.DirectionalLight(0xcfe3dc, 0.55); rim.position.set(-3, 4, 3); scene.add(rim);
    const lamp = new THREE.DirectionalLight(0xfff1d6, 0.9);   // even light from the top right: no pool, no hot spot
    lamp.position.set(4, 5, 6); scene.add(lamp);

    const metal = new THREE.MeshStandardMaterial({ color: 0x3a463f, metalness: 0.6, roughness: 0.4 });
    // the organisation's named areas catch a little more light than the board around them
    const named = new THREE.MeshStandardMaterial({ color: 0x435149, metalness: 0.6, roughness: 0.4, emissive: 0x0c1511, emissiveIntensity: 1 });
    const traceMat = new THREE.ShaderMaterial({
      vertexShader: VERT, fragmentShader: FRAG, transparent: true, depthWrite: false,
      blending: THREE.CustomBlending, blendEquation: THREE.MaxEquation,   // overlapping joints and halos never stack into blobs
      extensions: { derivatives: true },
      uniforms: {
        uColor: { value: new THREE.Color(TEAL) }, uHot: { value: new THREE.Color(0xe9fff8) },
        uClock: { value: 0 }, uPulse: { value: 0 }, uWake: { value: 0 }
      }
    });

    /* shapes repeat: one geometry per tab pattern and level of detail */
    const shapes = new Map();
    function pieceGeometry(s, fine) {
      const key = s.join(',') + (fine ? 'f' : 'c');
      if (!shapes.has(key)) {
        const geo = new THREE.ExtrudeGeometry(pieceShape(THREE, s), {
          depth: DEPTH, bevelEnabled: true, bevelThickness: BEVEL, bevelSize: 0.02, bevelSegments: fine ? 2 : 1, curveSegments: fine ? 10 : 6
        });
        geo.scale(0.985, 0.985, 1);                        // a hairline seam between neighbours
        shapes.set(key, geo);
      }
      return shapes.get(key);
    }

    /* the order things lock in: the areas around an empty middle, then ring after ring, and IT last */
    const around = AREAS.slice(0, -1), it = AREAS[AREAS.length - 1];
    const cells = around.map((a, i) => ({ c: a.at[0], r: a.at[1], area: a, t0: [0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0, 1.15][i] }));
    const rest = [];
    for (let c = B.c0; c <= B.c1; c++) for (let r = B.r0; r <= B.r1; r++) {
      const d = Math.max(Math.abs(c), Math.abs(r));
      if (d < 2) continue;
      const turn = (Math.atan2(r, c) + Math.PI) / (Math.PI * 2);
      rest.push({ c, r, d, t0: 1.2 + (d - 2) * 0.17 + turn * 0.15 });
    }
    rest.sort((p, q) => p.t0 - q.t0);
    cells.push(...rest);
    cells.push({ c: it.at[0], r: it.at[1], area: it, t0: IT_LANDS - 0.9 });   // named pieces take 0.9 s to fall in
    const awake = IT_LANDS;                                 // the moment IT lands: the circuits come alive

    const pieces = cells.map(cell => {
      const { c, r, area, t0 } = cell;
      const near = !!area || cell.d === 2;
      const group = new THREE.Group();
      group.add(new THREE.Mesh(pieceGeometry(sides(signs, c, r), near), area ? named : metal));

      const paths = circuitPaths(rand, c, r, area);
      group.add(new THREE.Mesh(ribbonGeometry(THREE, paths, c, r, t0), traceMat));

      let label = null;
      if (area) {
        const { tex, aspect } = labelTexture(THREE, area.name);
        const w = 0.74;
        label = new THREE.MeshStandardMaterial({ map: tex, transparent: true, depthWrite: false, roughness: 0.55, metalness: 0.1, opacity: 0,
          emissive: 0xffffff, emissiveMap: tex, emissiveIntensity: 0.22 });   // the names stay readable in the dark
        const plane = new THREE.Mesh(new THREE.PlaneGeometry(w, w * aspect), label);
        plane.position.z = TOP + 0.006;
        group.add(plane);
      }

      group.position.set(c, r, 0);
      group.visible = false;
      board.add(group);
      const from = area ? new THREE.Vector3(c * 0.6, r * 0.6 + 0.4, 2.6) : new THREE.Vector3(c, r, 0.9);
      return { group, label, home: new THREE.Vector3(c, r, 0), t0, dur: area ? 0.9 : 0.55, spin: area ? (rand() - 0.5) * 0.9 : 0, from, done: false };
    });

    const lean = { x: 0, y: 0 }, want = { x: 0, y: 0 };
    let W = 1, H = 1, view = { cx: 0.5, cy: 0.5, span: 1, spanH: 1 };

    if (!reduced) {                                        // the pointer only leans the board a touch
      hero.addEventListener('pointermove', e => {
        const rect = canvas.getBoundingClientRect();
        want.x = ((e.clientX - rect.left) / rect.width - view.cx) * 2; want.y = ((e.clientY - rect.top) / rect.height - view.cy) * 2;
      }, { passive: true });
      hero.addEventListener('pointerleave', () => { want.x = want.y = 0; });
    }

    function fit() {
      const t = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * 2;
      const need = Math.max(EXTENT / view.spanH, EXTENT / (view.span * camera.aspect));
      camera.position.set(0, 0, need / t + 0.4);
      camera.lookAt(0, 0, 0);
    }
    function resize() {
      W = canvas.clientWidth || 1; H = canvas.clientHeight || 1;
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));     // native sharpness on retina; capped so 3x phones do not triple the fill
      renderer.setSize(W, H, false);
      view = frame(W, H);
      camera.aspect = W / H;
      camera.setViewOffset(W, H, (0.5 - view.cx) * W, (0.5 - view.cy) * H, W, H);
      camera.updateProjectionMatrix();
      fit();
      if (!raf) draw(lastT);
    }

    let lastT = reduced ? 99 : 0;
    function draw(t) {
      lean.x += (want.x - lean.x) * 0.06; lean.y += (want.y - lean.y) * 0.06;
      board.rotation.set(TILT + lean.y * 0.04, lean.x * 0.05, 0);
      board.updateMatrixWorld();

      for (const p of pieces) {
        if (p.done) continue;
        const k = Math.min(1, Math.max(0, (t - p.t0) / p.dur));
        p.group.visible = k > 0;
        const e = p.label ? easeOutBack(k) : easeOut(k);
        p.group.position.lerpVectors(p.from, p.home, e);
        p.group.rotation.z = p.spin * (1 - e);
        if (p.label) p.label.opacity = Math.min(1, Math.max(0, (t - p.t0 - 0.55) / 0.5));
        if (k === 1 && (!p.label || p.label.opacity === 1)) p.done = true;
      }
      traceMat.uniforms.uClock.value = t;
      traceMat.uniforms.uPulse.value = reduced ? 0 : t;
      traceMat.uniforms.uWake.value = Math.min(1, Math.max(0, (t - awake) / 0.8));
      renderer.render(scene, camera);
    }

    let raf = 0, visible = true, lost = false, startAt = 0;
    function tick(now) {
      raf = 0;
      if (!visible || lost || document.hidden) return;
      if (!startAt) startAt = now - lastT * 1000;
      lastT = (now - startAt) / 1000;
      draw(lastT);
      raf = requestAnimationFrame(tick);
    }
    function kick() {
      if (reduced) { draw(lastT); return; }
      if (!raf && visible && !lost && !document.hidden) { startAt = 0; raf = requestAnimationFrame(tick); }
    }
    canvas.addEventListener('webglcontextlost', e => { e.preventDefault(); lost = true; if (opts.onLost) opts.onLost(); });
    new IntersectionObserver(entries => { visible = entries[0].isIntersecting; kick(); }).observe(hero);
    document.addEventListener('visibilitychange', kick);
    new ResizeObserver(resize).observe(canvas);
    resize();
    kick();

    return { resize, redraw: () => draw(lastT), get time() { return lastT; }, get pieces() { return pieces.length; } };
  }

  window.PuzzleScene = { mount };
})();
