/*
 * scene.js: draws SystemSim as a table-top model with three.js.
 * Moving the pointer leans the table; a click lifts one component into the hand,
 * where it can be turned, zoomed and put back (the 3d-orbit-inspect rig).
 */
(function () {
  'use strict';

  const THREE_URL = 'https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.min.js';
  const C = {
    cream: 0xf8f0e3, dim: 0xddd3c2, ink: 0x1f2b25, dark: 0x2c3932, ground: 0x131d18, mat: 0x18241e,
    grid: 0x212d27, gridStrong: 0x2f3d36, zone: 0x52625a, slot: 0x3d4c44,
    req: 0xfcd58d, res: 0x94cbbd, err: 0xf0926b, evt: 0xf8f0e3
  };
  const CENTER = [0.85, 0, 2.75];
  const MAT_WIDE = { x0: -27, x1: 23.5, z0: -8.6, z1: 32 }, MAT_TIGHT = { x0: -20.6, x1: 22.4, z0: -7.4, z1: 12.6 };
  const ZONES = [[-14.2, -7.1, 18.2, 12.1], [-4.9, -6.3, -2.1, 6.3], [10.5, 8.3, 17.1, 10.1]];
  const FOV = 28, HAND_D = 16, MAX_TOKENS = 640;
  const AZ_MAX = 0.11, EL_MAX = 0.04, LEAN_RATE = 4.5, GAIN_TAU = 0.3;      // hover lean
  const LIFT_T = 1, HOME_T = 0.6, HOME_FAST = 0.28;                          // seconds
  const PITCH_MIN = -0.35, PITCH_MAX = 0.95, ZOOM_MIN = 0.7, ZOOM_MAX = 1.45;

  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const lerp = (a, b, t) => a + (b - a) * t;
  const sstep = (a, b, v) => { const t = clamp((v - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };

  async function mount(opts) {
    const canvas = opts.canvas, stage = opts.stage, sim = opts.sim, reduced = !!opts.reduced;
    const KIND = window.SystemSim.KIND;
    const CAN_HOVER = window.matchMedia('(hover: hover) and (pointer: fine)').matches;

    let THREE, renderer;
    try {
      THREE = await import(THREE_URL);
      renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'high-performance' });
    } catch (err) {
      return null;                                           // the static plan stays on screen
    }
    renderer.setClearColor(0x000000, 0);
    renderer.autoClear = false;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.shadowMap.autoUpdate = false;                   // redrawn only when the model changes shape

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(FOV, 1, 1, 400);
    const root = new THREE.Group(), world = new THREE.Group();
    root.position.set(CENTER[0], CENTER[1], CENTER[2]);
    world.position.set(-CENTER[0], -CENTER[1], -CENTER[2]);
    root.add(world); scene.add(root, camera);

    const V = () => new THREE.Vector3();
    const _v = V(), _a = V(), _b = V(), _to = V(), _from = V(), _rt = V(), _cu = V(), _up = new THREE.Vector3(0, 1, 0);
    const _q1 = new THREE.Quaternion(), _qb = new THREE.Quaternion(), _qh = new THREE.Quaternion();
    const _ndc = new THREE.Vector2(), _m = new THREE.Object3D();
    const col = hex => new THREE.Color(hex);
    const INK = col(C.ink), ERR = col(C.err), KCOL = [C.req, C.res, C.err, C.evt].map(col);

    /* ---- light: one warm key from the upper left, soft fill, a lamp for the piece in hand */
    const hemi = new THREE.HemisphereLight(0xfff7ea, 0x16211b, 1.3);
    const sun = new THREE.DirectionalLight(0xfff2de, 2.2);
    sun.position.set(CENTER[0] - 16, 30, CENTER[2] + 14);
    sun.target.position.set(CENTER[0], 0, CENTER[2]);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, { left: -30, right: 30, top: 30, bottom: -30, near: 4, far: 90 });
    sun.shadow.camera.updateProjectionMatrix();
    sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.04; sun.shadow.radius = 2.5;
    const lamp = new THREE.DirectionalLight(0xffffff, 0);
    lamp.position.set(-3, 4, 0); lamp.target.position.set(0, 0, -HAND_D);
    camera.add(lamp, lamp.target);
    [hemi, sun, lamp].forEach(l => l.layers.enable(1));
    world.add(hemi, sun, sun.target);

    const M = {
      paper: new THREE.MeshStandardMaterial({ color: C.cream, roughness: 0.95, metalness: 0 }),
      dim: new THREE.MeshStandardMaterial({ color: C.dim, roughness: 0.95, metalness: 0 }),
      dark: new THREE.MeshStandardMaterial({ color: C.dark, roughness: 0.85, metalness: 0 }),
      ink: new THREE.MeshBasicMaterial({ color: C.ink }),
      edge: new THREE.LineBasicMaterial({ color: C.ink }),
      edgeLight: new THREE.LineBasicMaterial({ color: C.cream, transparent: true, opacity: 0.55 }),
      bar: new THREE.MeshBasicMaterial({ color: C.req, toneMapped: false }),
      barHot: new THREE.MeshBasicMaterial({ color: C.err, toneMapped: false }),
      evt: new THREE.MeshBasicMaterial({ color: C.evt, toneMapped: false }),
      mat: new THREE.MeshBasicMaterial({ color: C.mat, depthWrite: false }),
      shadow: new THREE.ShadowMaterial({ opacity: 0.5, depthWrite: false }),
      grid: new THREE.LineBasicMaterial({ color: C.grid }),
      gridStrong: new THREE.LineBasicMaterial({ color: C.gridStrong }),
      slot: new THREE.LineBasicMaterial({ color: C.slot }),
      zone: new THREE.LineDashedMaterial({ color: C.zone, dashSize: 0.28, gapSize: 0.2 })
    };

    /* ---- small builders --------------------------------------------------- */
    function solid(parent, geo, mat, x, y, z, edges) {
      const m = new THREE.Mesh(geo, mat);
      m.position.set(x, y, z); m.castShadow = m.receiveShadow = true;
      if (edges !== false) {
        m.userData.edges = new THREE.LineSegments(new THREE.EdgesGeometry(geo, 28), mat === M.dark ? M.edgeLight : M.edge);
        m.add(m.userData.edges);
      }
      parent.add(m);
      return m;
    }
    const box = (parent, w, h, d, mat, x, y, z, edges) => solid(parent, new THREE.BoxGeometry(w, h, d), mat, x, y, z, edges);
    const cyl = (parent, r, h, seg, mat, x, y, z, edges) => solid(parent, new THREE.CylinderGeometry(r, r, h, seg), mat, x, y, z, edges);
    function flat(parent, geo, mat, x, y, z) {               // unlit detail: no shadow, not pickable
      const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); parent.add(m); return m;
    }
    const slab = (parent, w, h, d, mat, x, y, z) => flat(parent, new THREE.BoxGeometry(w, h, d), mat, x, y, z);
    function lines(points, material) {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(points, 3));
      const l = new THREE.LineSegments(g, material);
      if (material.isLineDashedMaterial) l.computeLineDistances();
      return l;
    }
    function rect(x0, z0, x1, z1, y, out) {
      out.push(x0, y, z0, x1, y, z0, x1, y, z0, x1, y, z1, x1, y, z1, x0, y, z1, x0, y, z1, x0, y, z0);
    }

    /* ---- the cutting mat the model stands on (rebuilt when the layout changes) */
    let matGroup = null;
    function buildMat(b) {
      if (matGroup) { world.remove(matGroup); matGroup.traverse(o => { if (o.geometry) o.geometry.dispose(); }); }
      matGroup = new THREE.Group(); world.add(matGroup);
      const plane = new THREE.PlaneGeometry(b.x1 - b.x0, b.z1 - b.z0); plane.rotateX(-Math.PI / 2);
      const cx = (b.x0 + b.x1) / 2, cz = (b.z0 + b.z1) / 2;
      const base = flat(matGroup, plane, M.mat, cx, 0, cz); base.renderOrder = -2;
      flat(matGroup, plane, M.shadow, cx, 0.004, cz).receiveShadow = true;
      const minor = [], major = [];
      for (let x = Math.ceil(b.x0 + 1); x <= b.x1 - 1; x++) (x % 5 === 0 ? major : minor).push(x, 0.008, b.z0 + 1, x, 0.008, b.z1 - 1);
      for (let z = Math.ceil(b.z0 + 1); z <= b.z1 - 1; z++) (z % 5 === 0 ? major : minor).push(b.x0 + 1, 0.008, z, b.x1 - 1, 0.008, z);
      rect(b.x0 + 0.5, b.z0 + 0.5, b.x1 - 0.5, b.z1 - 0.5, 0.008, major);
      matGroup.add(lines(minor, M.grid), lines(major, M.gridStrong));
    }

    /* ---- zones and the empty slots of both pools --------------------------- */
    {
      const zone = [], slots = [];
      ZONES.forEach(z => rect(z[0], z[1], z[2], z[3], 0.012, zone));
      for (const n of sim.list) if (n.slot >= 0) rect(n.x - n.size[0] / 2 - 0.1, n.z - n.size[2] / 2 - 0.1, n.x + n.size[0] / 2 + 0.1, n.z + n.size[2] / 2 + 0.1, 0.012, slots);
      world.add(lines(zone, M.zone), lines(slots, M.slot));
    }

    /* ---- pipes: glass tubes with a fresnel rim ----------------------------- */
    class PipeCurve extends THREE.Curve {
      constructor(p) { super(); this.p = p; }
      getPoint(t, target = new THREE.Vector3()) {            // parametrised by vertex, so rings land on corners
        const p = this.p, f = clamp(t, 0, 1) * (p.n - 1), i = Math.min(p.n - 2, Math.floor(f)), u = f - i, a = i * 3;
        return target.set(lerp(p.pts[a], p.pts[a + 3], u), p.pts[a + 1], lerp(p.pts[a + 2], p.pts[a + 5], u));
      }
      getPointAt(u, target) { return this.getPoint(u, target); }
      getTangentAt(u, target) { return this.getTangent(u, target); }
    }
    function glass(base, rim) {
      return new THREE.ShaderMaterial({
        transparent: true, depthWrite: false,
        uniforms: { uColor: { value: col(C.cream) }, uBase: { value: base }, uRim: { value: rim } },
        vertexShader: [
          'varying vec3 vN; varying vec3 vV;',
          'void main() {',
          '  vec4 mv = modelViewMatrix * vec4(position, 1.0);',
          '  vN = normalMatrix * normal; vV = -mv.xyz;',
          '  gl_Position = projectionMatrix * mv;',
          '}'].join('\n'),
        fragmentShader: [
          'uniform vec3 uColor; uniform float uBase; uniform float uRim;',
          'varying vec3 vN; varying vec3 vV;',
          'void main() {',
          '  float f = pow(1.0 - abs(dot(normalize(vN), normalize(vV))), 2.0);',
          '  gl_FragColor = vec4(uColor, uBase + uRim * f);',
          '  #include <colorspace_fragment>',
          '}'].join('\n')
      });
    }
    const tubeOn = glass(0.06, 0.62), tubeOff = glass(0.015, 0.2), ownedTubes = {};
    for (const p of sim.pipes) {
      const tube = new THREE.Mesh(new THREE.TubeGeometry(new PipeCurve(p), p.n - 1, 0.2, 10, false), tubeOn);
      tube.castShadow = true; tube.renderOrder = 1; world.add(tube);
      if (p.owner) (ownedTubes[p.owner] = ownedTubes[p.owner] || []).push(tube);
    }

    /* ---- fittings: a flange where a pipe meets a component, a joint and a post at every tee */
    {
      const ports = [], joints = [];
      for (const k in sim.verts) {
        const v = sim.verts[k];
        if (!v.node) joints.push(v); else if (sim.nodes[v.node].kind !== 'ingress') ports.push(v);
      }
      const flangeGeo = new THREE.CylinderGeometry(0.27, 0.27, 0.12, 20); flangeGeo.rotateZ(Math.PI / 2);
      const flanges = new THREE.InstancedMesh(flangeGeo, M.paper, ports.length);
      ports.forEach((v, i) => {
        const e = v.edges[0], p = e.pipe, a = e.dir > 0 ? 0 : (p.n - 1) * 3, b = e.dir > 0 ? 3 : (p.n - 2) * 3;
        const dx = p.pts[b] - p.pts[a], dz = p.pts[b + 2] - p.pts[a + 2], len = Math.hypot(dx, dz) || 1;
        _m.position.set(v.x + dx / len * 0.06, 0.5, v.z + dz / len * 0.06);
        _m.rotation.set(0, Math.atan2(-dz, dx), 0); _m.updateMatrix();
        flanges.setMatrixAt(i, _m.matrix);
      });
      const balls = new THREE.InstancedMesh(new THREE.SphereGeometry(0.27, 18, 12), M.paper, joints.length);
      const posts = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.045, 0.045, 0.26, 8), M.dim, joints.length);
      _m.rotation.set(0, 0, 0);
      joints.forEach((v, i) => {
        _m.position.set(v.x, 0.5, v.z); _m.updateMatrix(); balls.setMatrixAt(i, _m.matrix);
        _m.position.set(v.x, 0.13, v.z); _m.updateMatrix(); posts.setMatrixAt(i, _m.matrix);
      });
      for (const im of [flanges, balls, posts]) { im.castShadow = im.receiveShadow = true; world.add(im); }
      for (const n of sim.list) if (n.kind === 'ingress') {  // open pipe mouths, outside the boundary
        const ring = new THREE.TorusGeometry(0.33, 0.07, 10, 28); ring.rotateY(Math.PI / 2);
        solid(world, ring, M.paper, n.x, 0.5, n.z, false);
      }
    }

    /* ---- components -------------------------------------------------------- */
    const pieces = {}, pickables = [];
    function meter(g, p, len, x, y, z) {                     // load bar on the top face
      slab(g, len, 0.02, 0.14, M.ink, x, y, z);
      const fill = new THREE.BoxGeometry(len, 0.03, 0.14); fill.translate(len / 2, 0, 0);
      p.parts.bar = flat(g, fill, M.bar, x - len / 2, y + 0.012, z);
      p.parts.bar.scale.x = 0.001;
    }
    function server(g, p, w, h, d, ventsOnX) {
      p.parts.body = box(g, w, h, d, M.paper, 0, h / 2, 0);
      box(g, w - 0.24, 0.06, d - 0.24, M.dim, 0, h + 0.03, 0);
      meter(g, p, w - 0.56, -0.06, h + 0.072, d / 2 - 0.34);
      p.parts.lightMat = new THREE.MeshBasicMaterial({ color: C.res, toneMapped: false });
      flat(g, new THREE.CylinderGeometry(0.085, 0.085, 0.05, 16), p.parts.lightMat, w / 2 - 0.3, h + 0.085, -d / 2 + 0.3);
      for (let i = 0; i < 3; i++) {
        if (ventsOnX) slab(g, 0.02, 0.045, d * 0.55, M.ink, w / 2 + 0.006, h * 0.56 + i * 0.13, 0);
        else slab(g, w * 0.55, 0.045, 0.02, M.ink, -w * 0.12, h * 0.3 + i * 0.13, d / 2 + 0.006);
      }
    }
    function discs(g, count, dh) {
      for (let i = 0; i < count; i++) {
        cyl(g, 0.93, dh, 44, M.paper, 0, i * (dh + 0.1) + dh / 2, 0);
        if (i) flat(g, new THREE.CylinderGeometry(0.85, 0.85, 0.1, 44), M.ink, 0, i * (dh + 0.1) - 0.05, 0);
      }
      const top = count * dh + (count - 1) * 0.1;
      cyl(g, 0.56, 0.05, 40, M.dim, 0, top + 0.025, 0);
      return top;
    }
    const BUILD = {
      waf(g, p) {
        box(g, 1.6, 0.18, 3.6, M.paper, 0, 0.09, 0);
        box(g, 0.5, 2.12, 3.6, M.paper, 0, 1.24, 0);
        box(g, 1.2, 1, 0.3, M.paper, 0, 0.68, 1.55); box(g, 1.2, 1, 0.3, M.paper, 0, 0.68, -1.55);
        const sleeve = new THREE.CylinderGeometry(0.32, 0.32, 1.6, 20); sleeve.rotateZ(Math.PI / 2);
        solid(g, sleeve, M.dim, 0, 0.5, 0);
        p.parts.slitMat = new THREE.MeshBasicMaterial({ color: C.ink, toneMapped: false });
        slab(g, 0.03, 0.14, 2.8, p.parts.slitMat, -0.262, 1.95, 0); slab(g, 0.03, 0.14, 2.8, p.parts.slitMat, 0.262, 1.95, 0);
      },
      lb(g, p) {
        const drum = new THREE.CylinderGeometry(1.0824, 1.0824, 1.05, 8); drum.rotateY(Math.PI / 8);
        solid(g, drum, M.paper, 0, 0.525, 0);
        cyl(g, 0.74, 0.1, 40, M.dim, 0, 1.1, 0);
        const dial = new THREE.Group(); dial.position.y = 1.19; g.add(dial);
        const needle = new THREE.BoxGeometry(0.62, 0.06, 0.1); needle.translate(0.31, 0, 0);
        flat(dial, needle, M.ink, 0, 0, 0);
        flat(dial, new THREE.CylinderGeometry(0.11, 0.11, 0.1, 16), M.ink, 0, 0, 0);
        p.parts.dial = dial;
      },
      api(g, p) { server(g, p, 1.7, 0.9, 1.1, false); },
      worker(g, p) { server(g, p, 1.1, 1.25, 1.1, true); },
      svc(g, p) {
        p.parts.body = box(g, 1, 1.3, 1.7, M.paper, 0.2, 0.65, 0);
        box(g, 0.4, 0.82, 0.9, M.dim, -0.5, 0.41, 0);        // the sidecar proxy the mesh talks to
        slab(g, 0.62, 0.5, 0.02, M.ink, 0.2, 0.84, 0.856);
        meter(g, p, 0.7, 0.2, 1.312, 0.52);
      },
      cache(g) {
        box(g, 1.9, 0.3, 1.6, M.paper, 0, 0.15, 0);
        box(g, 0.25, 0.56, 1.6, M.paper, -0.825, 0.58, 0);
        for (let i = 0; i < 5; i++) box(g, 1.5, 0.62, 0.17, M.paper, 0.15, 0.61, -0.6 + i * 0.3);
      },
      replica(g) { discs(g, 2, 0.55); },
      primary(g) { const top = discs(g, 3, 0.52); flat(g, new THREE.CylinderGeometry(0.3, 0.3, 0.06, 32), M.ink, 0, top + 0.08, 0); },
      queue(g, p) {
        box(g, 3, 0.2, 1.2, M.paper, 0, 0.1, 0);
        box(g, 3, 0.7, 0.12, M.paper, 0, 0.55, 0.54); box(g, 3, 0.7, 0.12, M.paper, 0, 0.55, -0.54);
        box(g, 0.12, 0.7, 0.96, M.paper, 1.44, 0.55, 0); box(g, 0.12, 0.7, 0.96, M.paper, -1.44, 0.55, 0);
        slab(g, 2.76, 0.02, 0.96, M.ink, 0, 0.211, 0);
        p.parts.jobs = [];
        const cube = new THREE.BoxGeometry(0.22, 0.22, 0.22);
        for (let i = 0; i < 18; i++) {                       // jobs line up from the outlet backwards
          const c = flat(g, cube, M.evt, 1.18 - (i >> 1) * 0.295, 0.34, i % 2 ? 0.22 : -0.22);
          c.visible = false; p.parts.jobs.push(c);
        }
      },
      external(g, p) {                                       // someone else's system: dark, not paper
        box(g, 1.6, 0.9, 1.6, M.dark, 0, 0.45, 0);
        p.parts.core = solid(g, new THREE.IcosahedronGeometry(0.62, 0), M.dark, 0, 1.6, 0);
      }
    };
    for (const n of sim.list) {
      if (!BUILD[n.kind]) continue;
      const s = n.size, group = new THREE.Group(), inner = new THREE.Group();
      const p = {
        id: n.id, node: n, group, inner, h: s[1], home: new THREE.Vector3(n.x, s[1] / 2, n.z),
        radius: Math.hypot(s[0], s[1], s[2]) / 2, k: n.state === 'off' ? 0 : 1, hop: 0, flash: 0, parts: {}
      };
      group.position.copy(p.home); inner.position.y = -s[1] / 2;   // the group turns about the centre of the piece
      group.add(inner); world.add(group);
      BUILD[n.kind](inner, p, n);
      inner.traverse(o => { if (o.isMesh && o.castShadow) { o.userData.piece = p; pickables.push(o); } });
      inner.scale.y = Math.max(0.001, p.k); group.visible = p.k > 0;
      pieces[n.id] = p;
    }

    /* ---- what moves: requests and responses as capsules, events as cubes --- */
    const capsule = new THREE.CapsuleGeometry(0.07, 0.2, 3, 8); capsule.rotateZ(Math.PI / 2);
    const packets = new THREE.InstancedMesh(capsule, new THREE.MeshBasicMaterial({ toneMapped: false }), MAX_TOKENS);
    const cubes = new THREE.InstancedMesh(new THREE.BoxGeometry(0.16, 0.16, 0.16), new THREE.MeshBasicMaterial({ toneMapped: false }), MAX_TOKENS);
    for (const im of [packets, cubes]) {
      im.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      im.setColorAt(0, col(C.cream)); im.instanceColor.setUsage(THREE.DynamicDrawUsage);
      im.count = 0; im.frustumCulled = false; world.add(im);
    }
    const haloPos = new Float32Array(MAX_TOKENS * 3), haloCol = new Float32Array(MAX_TOKENS * 3);
    const haloGeo = new THREE.BufferGeometry();
    haloGeo.setAttribute('position', new THREE.BufferAttribute(haloPos, 3).setUsage(THREE.DynamicDrawUsage));
    haloGeo.setAttribute('color', new THREE.BufferAttribute(haloCol, 3).setUsage(THREE.DynamicDrawUsage));
    const glow = document.createElement('canvas'); glow.width = glow.height = 64;
    {
      const g = glow.getContext('2d'), grad = g.createRadialGradient(32, 32, 0, 32, 32, 32);
      grad.addColorStop(0, 'rgba(255,255,255,0.9)'); grad.addColorStop(0.25, 'rgba(255,255,255,0.32)'); grad.addColorStop(1, 'rgba(255,255,255,0)');
      g.fillStyle = grad; g.fillRect(0, 0, 64, 64);
    }
    const halo = new THREE.Points(haloGeo, new THREE.PointsMaterial({
      size: 3, map: new THREE.CanvasTexture(glow), vertexColors: true, transparent: true, opacity: 0.55,
      blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false
    }));
    halo.frustumCulled = false; halo.renderOrder = 3; world.add(halo);

    const P = { x: 0, y: 0, z: 0, tx: 1, tz: 0 };
    function syncTokens() {
      const pm = packets.instanceMatrix.array, pc = packets.instanceColor.array;
      const cm = cubes.instanceMatrix.array, cc = cubes.instanceColor.array;
      const list = sim.tokens, n = Math.min(list.length, MAX_TOKENS);
      let np = 0, nc = 0;
      for (let i = 0; i < n; i++) {
        const t = list[i], c = KCOL[t.kind], evt = t.kind === KIND.EVT;
        sim.place(t, P);
        const m = evt ? cm : pm, cols = evt ? cc : pc, j = evt ? nc++ : np++, o = j * 16, k = j * 3, h = i * 3;
        const sl = t.kind === KIND.ERR ? 0.62 : 1, sw = t.kind === KIND.ERR ? 1.75 : 1;   // a failure is a fat pill, not only a colour
        m[o] = P.tx * sl; m[o + 1] = 0; m[o + 2] = P.tz * sl; m[o + 3] = 0;
        m[o + 4] = 0; m[o + 5] = sw; m[o + 6] = 0; m[o + 7] = 0;
        m[o + 8] = -P.tz * sw; m[o + 9] = 0; m[o + 10] = P.tx * sw; m[o + 11] = 0;
        m[o + 12] = P.x; m[o + 13] = P.y; m[o + 14] = P.z; m[o + 15] = 1;
        cols[k] = c.r; cols[k + 1] = c.g; cols[k + 2] = c.b;
        haloPos[h] = P.x; haloPos[h + 1] = P.y; haloPos[h + 2] = P.z;
        haloCol[h] = c.r; haloCol[h + 1] = c.g; haloCol[h + 2] = c.b;
      }
      packets.count = np; cubes.count = nc; haloGeo.setDrawRange(0, n);
      packets.instanceMatrix.needsUpdate = packets.instanceColor.needsUpdate = true;
      cubes.instanceMatrix.needsUpdate = cubes.instanceColor.needsUpdate = true;
      haloGeo.attributes.position.needsUpdate = haloGeo.attributes.color.needsUpdate = true;
    }

    /* ---- failures leave a ring ------------------------------------------- */
    const ringGeo = new THREE.RingGeometry(0.82, 1, 48); ringGeo.rotateX(-Math.PI / 2);
    const bursts = [];
    for (let i = 0; i < 10; i++) {
      const mesh = flat(world, ringGeo, new THREE.MeshBasicMaterial({
        color: C.err, transparent: true, opacity: 0, depthWrite: false, side: THREE.DoubleSide, toneMapped: false
      }), 0, 0, 0);
      mesh.visible = false; mesh.renderOrder = 2;
      bursts.push({ mesh, t: 1, size: 1 });
    }
    function burst(id) {
      const n = sim.nodes[id], b = bursts.find(x => x.t >= 1) || bursts[0], small = n.kind === 'waf';
      b.t = 0; b.size = small ? 0.8 : 2.1;
      b.mesh.position.set(n.x - (small ? 0.95 : 0), small ? 0.5 : 0.05, n.z); b.mesh.visible = true;
      if (pieces[id]) pieces[id].flash = 1;
    }
    function updateBursts(dt) {
      let live = false;
      for (const b of bursts) {
        if (b.t >= 1) continue;
        b.t = Math.min(1, b.t + dt / 0.65); live = true;
        const e = 1 - Math.pow(1 - b.t, 3);
        b.mesh.scale.setScalar(b.size * (0.3 + 0.7 * e));
        b.mesh.material.opacity = 0.85 * (1 - b.t) * (1 - b.t);
        if (b.t >= 1) b.mesh.visible = false;
      }
      return live;
    }

    /* ---- simulation state to model state --------------------------------- */
    const LIGHT = { healthy: C.res, booting: C.req, draining: C.req, dead: C.err, off: C.dark };
    function showState(id, state) {
      const p = pieces[id]; if (!p) return;
      if (p.parts.lightMat) p.parts.lightMat.color.set(LIGHT[state] || C.res);
      if (p.parts.body) {
        const dead = state === 'dead';
        p.parts.body.material = dead ? M.dark : M.paper;
        p.parts.body.userData.edges.material = dead ? M.edgeLight : M.edge;
      }
      (ownedTubes[id] || []).forEach(t => { t.material = state === 'off' ? tubeOff : tubeOn; });
      dirty = true;
    }
    function onEvent(e) {
      if (e.type === 'state') showState(e.id, e.data);
      else if (e.type === 'burst') burst(e.id);
      else if (opts.onLog) opts.onLog(e);
    }
    function syncNodes(dt, stepping) {
      let moving = false;
      for (const id in pieces) {
        const p = pieces[id], n = p.node, parts = p.parts, held = p === hand.piece;
        if (n.slot >= 0) {
          const target = n.state === 'off' && !held ? 0 : 1;
          if (p.k !== target) {
            p.k = reduced || Math.abs(target - p.k) < 0.004 ? target : p.k + (target - p.k) * (1 - Math.exp(-dt * 7));
            p.inner.scale.y = Math.max(0.001, p.k); p.group.visible = p.k > 0.004; moving = true;
          }
          if (n.state === 'booting') parts.lightMat.color.set(Math.sin(time * 9) > 0 ? C.req : C.dark);
        }
        if (parts.bar) { parts.bar.scale.x = Math.max(0.001, n.load); parts.bar.material = n.load > 0.9 ? M.barHot : M.bar; }
        if (!(held && hand.out)) {
          const want = !reduced && hoverId === id && !hand.piece ? 0.14 : 0;
          if (Math.abs(want - p.hop) > 0.0005) { p.hop += (want - p.hop) * (1 - Math.exp(-dt * 14)); moving = true; }
          p.group.position.y = p.home.y + p.hop;
        }
        if (p.flash > 0.002) {
          p.flash *= Math.exp(-dt * 5); moving = true;
          if (parts.slitMat) parts.slitMat.color.lerpColors(INK, ERR, p.flash);
        }
      }
      const q = pieces.queue, depth = q.node.queue.length;
      for (let i = 0; i < q.parts.jobs.length; i++) q.parts.jobs[i].visible = i < depth;
      const lb = pieces.lb, aim = lb.node.aim && sim.nodes[lb.node.aim];
      if (aim) {
        let d = Math.atan2(-(aim.z - lb.node.z), aim.x - lb.node.x) - lb.parts.dial.rotation.y;
        d = Math.atan2(Math.sin(d), Math.cos(d));
        lb.parts.dial.rotation.y += d * (reduced ? 1 : 1 - Math.exp(-dt * 10));
      }
      if (stepping) pieces.llm.parts.core.rotation.y += dt * (0.15 + 0.45 * Math.min(4, pieces.llm.node.active));
      if (moving) renderer.shadowMap.needsUpdate = true;
      return moving;
    }

    /* ---- camera: a fixed three-quarter view fitted to the free part of the stage */
    const fovR = FOV * Math.PI / 180;
    const cam = { az: 0.61, el: 0.66, dist: 60, target: V(), intro: reduced ? 0 : 1, introT: 0, scroll: 0, scrollT: 0 };
    let W = 1, H = 1, wide = null, layout = null, keyPoints = [];
    const nodePoints = [];
    for (const n of sim.list) {
      const s = n.size;
      for (const sx of [-0.5, 0.5]) for (const sz of [-0.5, 0.5]) for (const y of [0, s[1]]) nodePoints.push(new THREE.Vector3(n.x + sx * s[0], y, n.z + sz * s[2]));
    }
    function poseCamera() {
      const el = cam.el + cam.scroll * 0.26 + cam.intro * 0.12, d = cam.dist * (1 + cam.scroll * 0.08 + cam.intro * 0.25), ce = Math.cos(el);
      camera.position.set(cam.target.x + d * Math.sin(cam.az) * ce, cam.target.y + d * Math.sin(el), cam.target.z + d * Math.cos(cam.az) * ce);
      camera.lookAt(cam.target); camera.updateMatrixWorld();
    }
    function fit() {
      const f = layout, t = clamp((W / H - 0.85) / 0.75, 0, 1);
      cam.az = lerp(1.12, 0.61, t); cam.el = lerp(0.84, 0.66, t);
      const rw = Math.max(40, W - f.left - f.right), rh = Math.max(40, H - f.top - f.bottom);
      const intro = cam.intro, scroll = cam.scroll;
      cam.intro = cam.scroll = 0; cam.dist = 60; cam.target.set(CENTER[0], CENTER[1], CENTER[2]);
      for (let i = 0; i < 12; i++) {
        poseCamera();
        let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
        for (const p of keyPoints) {
          _v.copy(p).project(camera);
          const x = (_v.x + 1) * 0.5 * W, y = (1 - _v.y) * 0.5 * H;
          if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
        }
        const s = Math.min(rw / (x1 - x0), rh / (y1 - y0));    // zooming scales the picture about the centre
        const bx = W / 2 + (x0 - W / 2) * s, by = H / 2 + (y0 - H / 2) * s;
        const dx = f.left + (rw - (x1 - x0) * s) * f.ax - bx, dy = f.top + (rh - (y1 - y0) * s) * f.ay - by;
        cam.dist /= s;
        const ppu = H / (2 * cam.dist * Math.tan(fovR / 2));
        _rt.setFromMatrixColumn(camera.matrixWorld, 0); _cu.setFromMatrixColumn(camera.matrixWorld, 1);
        cam.target.addScaledVector(_rt, -dx / ppu).addScaledVector(_cu, dy / ppu);
      }
      cam.intro = intro; cam.scroll = scroll;
      poseCamera();
    }
    function resize() {
      W = Math.max(1, stage.clientWidth); H = Math.max(1, stage.clientHeight);
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.setSize(W, H, false);
      camera.aspect = W / H; camera.updateProjectionMatrix();
      layout = opts.frame(W, H);
      if (layout.wide !== wide) {
        wide = layout.wide;
        const b = wide ? MAT_WIDE : MAT_TIGHT;
        buildMat(b);
        keyPoints = wide ? nodePoints : nodePoints.concat([[b.x0, b.z0], [b.x1, b.z0], [b.x0, b.z1], [b.x1, b.z1]].map(c => new THREE.Vector3(c[0], 0, c[1])));
        if (!wide) labels.forEach(l => { l.el.style.transform = ''; });
        renderer.shadowMap.needsUpdate = true;
      }
      fit();
      halo.material.size = 0.85 / Math.tan(fovR / 2);
      if (hand.piece) fitHand();
      dirty = true;
    }

    /* ---- labels are DOM buttons pinned to their component ----------------- */
    const labels = (opts.labels ? Array.from(opts.labels.querySelectorAll('[data-node]')) : []).map(el => {
      const n = sim.nodes[el.dataset.node.split(' ')[0]];
      const at = el.dataset.at ? el.dataset.at.split(',').map(Number) : [n.x, n.size[1] + 0.5, n.z];
      const side = el.dataset.align;                           // which end of the label sits on its component
      const shift = side === 'start' ? 'translate(-0.6rem,-100%)' : side === 'end' ? 'translate(calc(-100% + 0.6rem),-100%)' : 'translate(-50%,-100%)';
      return { el, at: new THREE.Vector3(at[0], at[1], at[2]), shift: ') ' + shift + ' translateY(-0.6rem)' };
    });
    function placeLabels() {
      if (!wide) return;
      for (const l of labels) {
        _v.copy(l.at); world.localToWorld(_v); _v.project(camera);
        l.el.style.transform = 'translate3d(' + ((_v.x + 1) * 0.5 * W).toFixed(1) + 'px,' + ((1 - _v.y) * 0.5 * H).toFixed(1) + 'px,0' + l.shift;
      }
    }

    /* ---- pointer: lean on hover, lift on click, turn while in the hand ----- */
    const ptr = { x: 0, y: 0, valid: false, moved: false };
    const drag = { active: false, id: -1, x: 0, y: 0, x0: 0, y0: 0, t0: 0, far: false };
    const touches = new Map();
    const lean = { az: 0, el: 0, g: 0 };
    const ray = new THREE.Raycaster(); ray.layers.enableAll();
    let hold = false, pinch = 0, hoverId = null, labelHover = null, dirty = true, time = 0, frameNo = 0;

    const local = e => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    const spread = () => { const p = Array.from(touches.values()); return Math.hypot(p[0][0] - p[1][0], p[0][1] - p[1][1]); };
    function pick(x, y) {
      ray.setFromCamera(_ndc.set(x / W * 2 - 1, 1 - y / H * 2), camera);
      for (const hit of ray.intersectObjects(pickables, false)) {
        const p = hit.object.userData.piece;
        if (p.group.visible && (p.k > 0.6 || p === hand.piece)) return p;
      }
      return null;
    }
    function setHover(id, fromLabel) {
      if (fromLabel) labelHover = id;
      const next = labelHover || id || null;
      if (next === hoverId) return;
      hoverId = next; dirty = true;
      canvas.style.cursor = hoverId && !hand.piece ? 'pointer' : '';
      if (opts.onHover) opts.onHover(hoverId);
    }
    function updateHover() {
      if (hand.piece || labelHover) return;
      if (!CAN_HOVER || !ptr.valid) { if (hoverId) setHover(null); return; }
      if (!ptr.moved && frameNo % 10) return;                 // pieces appear and leave under a still pointer
      ptr.moved = false;
      const hit = pick(ptr.x, ptr.y);
      setHover(hit ? hit.id : null);
    }
    function updateLean(dt) {
      if (!(hold && !hand.piece)) {                          // a press freezes the lean so a click lands where it was aimed
        let tx = 0, ty = 0, tg = 0;
        if (!reduced && !hand.piece) {
          if (CAN_HOVER) {
            tg = ptr.valid ? 1 : 0;
            tx = clamp((ptr.x - W / 2) / (W * 0.5), -1, 1) * AZ_MAX;
            ty = clamp((H / 2 - ptr.y) / (H * 0.5), -1, 1) * EL_MAX;
          } else if (!sim.paused) {
            tg = 1; tx = Math.sin(time * 0.35) * AZ_MAX * 0.5; ty = Math.sin(time * 0.23 + 1) * EL_MAX * 0.5;
          }
        }
        lean.g += (tg - lean.g) * (1 - Math.exp(-dt / GAIN_TAU));
        const k = 1 - Math.exp(-dt * LEAN_RATE);
        lean.az += (tx * lean.g - lean.az) * k; lean.el += (ty * lean.g - lean.el) * k;
      }
      _rt.set(Math.cos(cam.az), 0, -Math.sin(cam.az));
      root.quaternion.setFromAxisAngle(_rt, lean.el).multiply(_q1.setFromAxisAngle(_up, -lean.az));
      return Math.abs(lean.az) + Math.abs(lean.el) > 0.0004;
    }

    canvas.addEventListener('pointerdown', e => {
      if (e.pointerType === 'mouse' && e.button !== 0) return;
      const xy = local(e);
      touches.set(e.pointerId, xy);
      if (touches.size === 2) { pinch = spread(); drag.active = false; return; }
      Object.assign(drag, { active: true, id: e.pointerId, x: xy[0], y: xy[1], x0: xy[0], y0: xy[1], t0: performance.now(), far: false });
      hold = true;
      if (hand.open) { canvas.setPointerCapture(e.pointerId); hand.vy = hand.vp = 0; hand.idle = 0; }
    });
    canvas.addEventListener('pointermove', e => {
      const xy = local(e);
      ptr.x = xy[0]; ptr.y = xy[1]; ptr.valid = e.pointerType !== 'touch'; ptr.moved = true;
      if (touches.has(e.pointerId)) touches.set(e.pointerId, xy);
      if (touches.size === 2 && hand.open) {
        const s = spread();
        if (pinch > 0) hand.zoomT = clamp(hand.zoomT * s / pinch, ZOOM_MIN, ZOOM_MAX);
        pinch = s; hand.idle = 0;
        return;
      }
      if (!drag.active || e.pointerId !== drag.id) return;
      const dx = xy[0] - drag.x, dy = xy[1] - drag.y;
      drag.x = xy[0]; drag.y = xy[1];
      if (Math.hypot(xy[0] - drag.x0, xy[1] - drag.y0) > 6) drag.far = true;
      if (hand.open && drag.far) {
        hand.yaw += dx * 0.0085; hand.pitch = clamp(hand.pitch + dy * 0.0065, PITCH_MIN, PITCH_MAX);
        hand.vy = clamp(dx * 0.0085 * 60, -6, 6); hand.vp = clamp(dy * 0.0065 * 60, -4, 4); hand.idle = 0;
      }
    });
    function release(e) {
      touches.delete(e.pointerId);
      if (touches.size < 2) pinch = 0;
      if (!drag.active || e.pointerId !== drag.id) return;
      drag.active = false; hold = false;
      if (e.type !== 'pointerup' || drag.far || performance.now() - drag.t0 > 600) return;
      const xy = local(e), hit = pick(xy[0], xy[1]);       // a click, not a drag: aim again where it ended
      if (hand.piece) { if (hand.open && hit !== hand.piece) putBack(); } else if (hit) lift(hit.id, null);
    }
    canvas.addEventListener('pointerup', release);
    canvas.addEventListener('pointercancel', release);
    canvas.addEventListener('pointerleave', () => { ptr.valid = false; });
    canvas.addEventListener('wheel', e => {
      if (!hand.open) return;                                // otherwise the page scrolls as usual
      e.preventDefault();
      hand.zoomT = clamp(hand.zoomT * Math.exp(-e.deltaY * 0.0012), ZOOM_MIN, ZOOM_MAX); hand.idle = 0;
    }, { passive: false });
    document.addEventListener('keydown', e => {
      if (!hand.open) return;
      const k = e.key;
      if (k === 'Escape') putBack();
      else if (k === 'ArrowLeft') hand.yaw -= 0.14;
      else if (k === 'ArrowRight') hand.yaw += 0.14;
      else if (k === 'ArrowUp') hand.pitch = clamp(hand.pitch - 0.14, PITCH_MIN, PITCH_MAX);
      else if (k === 'ArrowDown') hand.pitch = clamp(hand.pitch + 0.14, PITCH_MIN, PITCH_MAX);
      else if (k === '+' || k === '=') hand.zoomT = clamp(hand.zoomT * 1.15, ZOOM_MIN, ZOOM_MAX);
      else if (k === '-' || k === '_') hand.zoomT = clamp(hand.zoomT / 1.15, ZOOM_MIN, ZOOM_MAX);
      else return;
      e.preventDefault(); hand.idle = 0; hand.vy = hand.vp = 0;
    });

    /* ---- the hand: perspective-true path from the bench to in front of the camera */
    const hand = { piece: null, open: false, out: false, k: 0, e: 0, eR: 0, e0: 1, r0: 1, fast: false, yaw: 0, pitch: 0, vy: 0, vp: 0, zoom: 1, zoomT: 1, idle: 0, fit: 1 };
    const dimMat = new THREE.MeshBasicMaterial({ color: C.ground, transparent: true, opacity: 0, depthTest: false, depthWrite: false });
    const dimScene = new THREE.Scene(), dimCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    dimScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), dimMat));

    function fitHand() {
      const ppu = H / (2 * HAND_D * Math.tan(fovR / 2));
      hand.fit = Math.min(layout.band * 0.82, W * 0.62) / (2 * hand.piece.radius * ppu);
    }
    function firstUp(ids) {                                   // a group label stands for its first running member
      for (const id of ids) { const p = pieces[id]; if (p && p.k > 0.9 && p.node.state !== 'dead') return id; }
      return null;
    }
    function lift(id, opener) {
      const p = pieces[id];
      if (!p || hand.piece || p.k < 0.9) return false;
      Object.assign(hand, { piece: p, open: true, k: 0, e: 0, eR: 0, yaw: -0.5, pitch: 0.16, vy: 0, vp: 0, zoom: 1, zoomT: 1, idle: 0 });
      fitHand();
      labelHover = null; setHover(null);
      canvas.style.touchAction = 'none'; canvas.style.cursor = 'grab';
      if (opts.onLift) opts.onLift(id, opener || null);
      return true;
    }
    function putBack(fast) {
      if (!hand.piece || !hand.open) return;
      Object.assign(hand, { open: false, e0: hand.e, r0: hand.eR, k: 1, fast: !!fast });
      if (opts.onPut) opts.onPut(hand.piece.id);
    }
    function updateHand(dt) {
      const h = hand, p = h.piece;
      if (!p) return;
      const rate = reduced ? 1e3 : 1;
      if (h.open) {
        h.k = Math.min(1, h.k + dt / LIFT_T * rate);
        h.e = h.eR = 1 - Math.pow(1 - h.k, 4.4);
      } else {                                               // way home: untwist first, then travel
        h.k = Math.max(0, h.k - dt / (h.fast ? HOME_FAST : HOME_T) * rate);
        const c = 1 - h.k;
        h.eR = h.r0 * (1 - sstep(0, 0.36, c)); h.e = h.e0 * (1 - sstep(0.24, 1, c));
      }
      const out = h.open || h.e > 0.004;
      if (out !== h.out) {
        h.out = out;
        if (out) scene.attach(p.group);
        else { world.attach(p.group); p.group.position.copy(p.home); p.group.quaternion.identity(); p.group.scale.setScalar(1); }
        p.group.traverse(o => o.layers.set(out ? 1 : 0));
        renderer.shadowMap.needsUpdate = true;               // its shadow leaves the mat with it
      }
      if (!out) {
        h.piece = null; canvas.style.touchAction = ''; canvas.style.cursor = '';
        if (opts.onHome) opts.onHome(p.id);
        return;
      }
      if (h.open && !drag.active) {
        h.idle += dt;
        h.yaw += h.vy * dt; h.pitch = clamp(h.pitch + h.vp * dt, PITCH_MIN, PITCH_MAX);
        const damp = Math.exp(-2.4 * dt); h.vy *= damp; h.vp *= damp;
        if (!reduced && h.idle > 2.2) h.yaw += 0.26 * dt * Math.min(1, (h.idle - 2.2) / 0.8);
      }
      h.zoom += (h.zoomT - h.zoom) * (1 - Math.exp(-8 * dt));
      world.localToWorld(_from.copy(p.home));
      world.getWorldQuaternion(_qb);
      _to.set(layout.hand[0], layout.hand[1], 0.5).unproject(camera).sub(camera.position).normalize().multiplyScalar(HAND_D).add(camera.position);
      _a.copy(_from).applyMatrix4(camera.matrixWorldInverse); _b.copy(_to).applyMatrix4(camera.matrixWorldInverse);
      const zf = -_a.z, zt = -_b.z, z = zf + (zt - zf) * h.e;  // straight on screen while the depth changes
      p.group.position.set((_a.x / zf + (_b.x / zt - _a.x / zf) * h.e) * z, (_a.y / zf + (_b.y / zt - _a.y / zf) * h.e) * z, -z).applyMatrix4(camera.matrixWorld);
      p.group.position.addScaledVector(_up, Math.sin(Math.PI * h.e) * 0.8);
      _rt.setFromMatrixColumn(camera.matrixWorld, 0);
      _qh.setFromAxisAngle(_rt, h.pitch).multiply(_q1.setFromAxisAngle(_up, h.yaw)).multiply(_qb);
      p.group.quaternion.copy(_qb).slerp(_qh, h.eR);
      p.group.scale.setScalar(1 + (h.fit * h.zoom - 1) * h.e);
    }

    function draw() {
      renderer.clear();
      if (hand.out) {
        lamp.intensity = 0;
        camera.layers.set(0); renderer.render(scene, camera);
        dimMat.opacity = 0.8 * hand.e; renderer.render(dimScene, dimCam);
        renderer.clearDepth();
        lamp.intensity = 1.4 * hand.e;
        camera.layers.set(1); renderer.render(scene, camera);
        camera.layers.set(0);
      } else {
        renderer.render(scene, camera);
      }
    }

    /* ---- loop: runs only while the stage is on screen and something changes */
    let raf = 0, last = 0, visible = true, lost = false;
    function kick() { if (!raf && visible && !lost && !document.hidden) { last = 0; raf = requestAnimationFrame(tick); } }
    function tick(ms) {
      raf = 0;
      if (!visible || lost || document.hidden) return;
      raf = requestAnimationFrame(tick);
      const now = ms / 1000, dt = last ? Math.min(1 / 30, now - last) : 1 / 60;
      last = now; frameNo++;
      const stepping = !hand.piece && !sim.paused;
      if (stepping) { time += dt; sim.step(dt); }
      sim.takeEvents(onEvent);
      if (cam.intro > 0) { cam.introT = Math.min(1, cam.introT + dt / 2.2); cam.intro = Math.pow(1 - cam.introT, 3); dirty = true; }
      if (Math.abs(cam.scrollT - cam.scroll) > 0.0005) { cam.scroll += (cam.scrollT - cam.scroll) * (1 - Math.exp(-dt * 9)); dirty = true; }
      const leaning = updateLean(dt), moving = syncNodes(dt, stepping), ringing = updateBursts(dt);
      updateHover();
      if (!(stepping || hand.piece || leaning || moving || ringing || dirty)) return;   // nothing changed: keep the last frame
      dirty = false;
      poseCamera();
      syncTokens();
      scene.updateMatrixWorld();
      updateHand(dt);
      placeLabels();
      draw();
      if (opts.onFrame) opts.onFrame(dt);
    }

    new ResizeObserver(resize).observe(stage);
    new IntersectionObserver(entries => { visible = entries[0].isIntersecting; kick(); }).observe(stage);
    document.addEventListener('visibilitychange', kick);
    canvas.addEventListener('webglcontextlost', e => { e.preventDefault(); lost = true; if (opts.onLost) opts.onLost(); });
    canvas.addEventListener('webglcontextrestored', () => { lost = false; renderer.shadowMap.needsUpdate = true; dirty = true; kick(); });

    for (const n of sim.list) if (n.slot >= 0) showState(n.id, n.state);
    resize();
    renderer.shadowMap.needsUpdate = true;
    tick(performance.now());                                  // first frame before the canvas is shown

    return {
      three: THREE, sim, pieces, lift, putBack, firstUp, resize,
      setHover: id => setHover(id, true),
      setScroll(v) { cam.scrollT = clamp(v, 0, 1); },
      redraw() { dirty = true; kick(); },
      get inspecting() { return !!hand.piece; }
    };
  }

  window.SystemScene = { mount };
})();
