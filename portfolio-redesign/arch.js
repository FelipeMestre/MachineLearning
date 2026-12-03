/*
 * arch.js: a project's architecture as a small table-top model, built like the old system scene: paper
 * components with inked edges, glass pipes with flanges and joints, real shadows, and lit tokens that
 * travel the real request paths. Each project is plain data (ARCH below); the renderer is shared.
 * A click on a component, or on its name, lifts it into the hand (the old 3d-orbit-inspect rig): it can be
 * turned and zoomed while a panel says what it is and what it is for. The caption carries the design as text.
 */
(function () {
  'use strict';

  const THREE_URL = 'https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.min.js';
  const C = {
    cream: 0xf8f0e3, dim: 0xddd3c2, ink: 0x1f2b25, dark: 0x2c3932, mat: 0x18241e, zoneFill: 0x26352d,
    grid: 0x212d27, gridStrong: 0x2f3d36, zone: 0x6f8178,
    request: 0xfcd58d, response: 0x94cbbd, event: 0xf8f0e3
  };
  const S = 1.15;                                          // pieces are built at the old scene's size, then scaled
  const PIPE_Y = 0.5, PIPE_R = 0.2, ZONE_H = 0.1, SPEED = 4.2;   // board units; tokens move in board units per second
  const HAND_D = 14, LIFT_T = 0.9, HOME_T = 0.55, HOME_FAST = 0.25;               // the hand: distance from the camera, seconds
  const PITCH_MIN = -0.35, PITCH_MAX = 0.95, ZOOM_MIN = 0.7, ZOOM_MAX = 1.45;
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const sstep = (a, b, v) => { const t = clamp((v - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };

  /* kinds: client, monitor, frontend (the app with its proxy beside it), lb, api, pool (API replicas), worker,
     workers (worker replicas), cache, db, stream (a partitioned log), service, external (outside the system: dark).
     Zones are plates; a zone drawn inside another stands on it. */
  const ARCH = {
    worldcup: {
      zones: [
        { label: 'Frontend', rect: [-7.8, -2.4, -3.4, 2.4] },
        { label: 'Backend', rect: [-1.8, -4.6, 10.2, 4.6] }
      ],
      nodes: {                                             // info: what it is and what it is for, from the project's README
        browser: { label: 'Browser', kind: 'client', at: [-10.4, 0], info: [
          'Where the user asks about a team, a match or a player. It only ever talks to the Next.js app and gets the answer as it streams, over Server-Sent Events. The session token stays in an httpOnly cookie, out of reach of page scripts.',
          'EventSource reconnects on its own and resumes from the last event it saw.'] },
        next: { label: 'Next.js 16 · BFF proxy', kind: 'frontend', at: [-5.6, 0], info: [
          'Renders the chat, its team, match and player cards, and the admin screens. Its route handlers are a server-side gateway: they pass the JWT from the cookie to FastAPI as a Bearer token and pipe the live stream through, so the browser never sees the backend.',
          'Next.js 16 App Router, React, Tailwind, shadcn/ui.'] },
        api: { label: 'FastAPI', kind: 'api', at: [0.4, 0], info: [
          'Validates each request, checks auth and ownership, and returns plain DTOs. It does no long-running work: a chat turn goes on the Redis queue, and the reply is read back from a Redis Stream and sent on as SSE. Add replicas to take more traffic.',
          'FastAPI, Pydantic v2, PyJWT.'] },
        redis: { label: 'Redis 7', kind: 'cache', at: [4.6, -2.6], info: [
          'The job queue, a guard that allows one turn per conversation at a time, the streams that carry each reply as it is written, and a prompt-history cache. Streams keep their entries, so a reader that reconnects picks up from its cursor and no message is lost.',
          'Redis Streams, Arq queue, SET NX EX.'] },
        pg: { label: 'Postgres 16', kind: 'db', at: [4.6, 2.6], info: [
          'The durable source of truth: the World Cup 2026 dataset the analytics tools query, the Transfermarkt enrichment, the append-only chat history and the status of every ingestion job.',
          'SQLAlchemy 2 async, asyncpg, Alembic.'] },
        worker: { label: 'Arq worker', kind: 'worker', at: [8.4, -2.6], info: [
          'Runs the work that must not block a request or die with a connection: chat replies with their tool-calling loop, conversation categorization and data ingestion. It streams each reply into Redis and saves the finished message in Postgres. Add workers to answer more chats at once.',
          'Arq 0.28.'] },
        llm: { label: 'LLM Provider', kind: 'external', at: [13, -2.6], info: [
          'The language model, reached through a provider-independent gateway with tool calling, streamed reasoning, prompt caching and model fallback. It decides which analytics tools to call; the worker runs them against Postgres and streams the answer back.',
          'OpenAI-compatible chat completions, streamed.'] }
      },
      links: [['browser', 'next'], ['next', 'api'], ['api', 'redis'], ['api', 'pg'], ['worker', 'redis'], ['worker', 'pg'], ['worker', 'llm']],
      flows: [   // a chat turn: queued by the API, answered by the worker through the model, streamed back over SSE
        { path: ['browser', 'next', 'api', 'redis'], color: 'request', every: 2.6, then: 1 },
        { path: ['redis', 'worker', 'llm'], color: 'event', then: 2 },
        { path: ['llm', 'worker', 'redis', 'api', 'next', 'browser'], color: 'response' },
        { path: ['api', 'pg', 'api'], color: 'request', every: 3.4 },
        { path: ['worker', 'pg'], color: 'event', every: 4.1 }
      ]
    },
    openbank: {                                            // docker-compose.yml, nginx/nginx.conf and the README of the Banking System repo
      zones: [
        { label: 'Frontend', rect: [-16.4, -2.2, -12.4, 2.2] },
        { label: 'Backend', rect: [-11.8, -6.4, 13, 6.4] },
        { label: 'Event streaming', rect: [-2.2, -4, 7.6, 4] }   // Kafka and one Flink cluster shared by both jobs
      ],
      nodes: {
        fe: { label: 'Next.js', kind: 'client', at: [-14.4, 0], info: [
          'The only surface a customer sees. It talks to the backend over HTTP and WebSocket and holds no business logic of its own.',
          'Next.js, TypeScript.'] },
        nginx: { label: 'nginx · load balancer', kind: 'lb', at: [-9.6, 0], info: [
          'The single entry point. It spreads every request round-robin across the OpenBankAPI replicas and upgrades WebSocket connections. No sticky sessions are needed, because any replica can answer any request.',
          'nginx 1.27; it looks the replicas up again every 10 seconds, so new ones join without a reload.'] },
        api: { label: 'OpenBankAPI · ×N · FastAPI', kind: 'pool', at: [-5.2, 0], info: [
          'Translates, it does not decide. A write becomes one event on Kafka; the confirmation comes back through Redis and is pushed over WebSocket or returned to the request that waits for it. It also serves plain CRUD for reference data, and runs no Kafka consumers of its own.',
          'FastAPI, stateless replicas behind nginx.'] },
        redis: { label: 'Redis · cache + status registry', kind: 'cache', at: [-5.2, -5.2], info: [
          'Two jobs. A cache for exchange rates and reference lookups, and the status registry: SET NX drops a redelivered event, and Pub/Sub lets any API replica see a result that any worker wrote.',
          'Redis 7.'] },
        pg: { label: 'PostgreSQL · projections', kind: 'db', at: [-5.2, 5.2], info: [
          'Reference data (customers, branches, accounts, card accounts) as plain CRUD, plus the read models: balances, card balances, movement history and the exchange-rate audit. It never owns a balance; it is a view of what Flink already decided.',
          'PostgreSQL 16, Alembic migrations.'] },
        batch: { label: 'Batch worker · cron', kind: 'worker', at: [-9.6, 5.2], info: [
          'The one batch job: monthly credit card statements, interest and late fees. It runs once at startup and then hourly from cron, in its own container, so it scales and fails apart from the API.',
          'Python, idempotent runs, no workflow orchestrator.'] },
        kafka: { label: 'Kafka · KRaft', kind: 'stream', at: [0.6, 0], info: [
          'The ordered, partitioned log at the centre. Every event for one account or card lands on the same partition, in order, and the log can be replayed, which makes crash recovery and independent consumers possible without coordination.',
          'Apache Kafka 4.3 in KRaft mode, nine topics.'] },
        akhq: { label: 'AKHQ · monitoring', kind: 'monitor', at: [-0.6, -2.6], info: [
          'A read-only window into Kafka: topics, partitions and consumer-group lag. It is on no data path; it makes the system\'s internal state visible while developing and load testing.',
          'AKHQ 0.25.'] },
        acc: { label: 'Account Service · PyFlink', kind: 'service', at: [5.6, -2.8], info: [
          'The only authority over account balances: it decides whether a transfer or deposit is valid. Events are sharded by account, so one task handles each account in order, with no locks and no distributed transactions.',
          'PyFlink job on the shared Flink cluster, checkpoints every 5 seconds.'] },
        card: { label: 'Card Service · PyFlink', kind: 'service', at: [5.6, 2.8], info: [
          'The only authority over card credit: it decides whether a purchase fits the available credit, sharded by card. It shares the Flink cluster with the Account Service but keeps its own checkpoints.',
          'PyFlink job, parallelism 3.'] },
        worker: { label: 'Worker · ×N · 9 Kafka consumers', kind: 'workers', at: [10.6, 0], info: [
          'Runs all nine Kafka consumers in a process of its own. It projects Flink\'s decisions into PostgreSQL and resolves the five async outcomes (transfer, purchase, card payment, deposit, withdrawal) in Redis. Replicas share one consumer group, so Kafka splits the partitions between them.',
          'Python; scales apart from the HTTP tier.'] },
        fx: { label: 'Frankfurter · exchange rates', kind: 'external', at: [-14.4, -5.2], info: [
          'An outside source of mid-market exchange rates for USD, EUR and GBP. Rates are fetched when the cache misses and kept for 24 hours, since they change about once a day.',
          'Public HTTP API.'] }
      },
      links: [['fe', 'nginx'], ['nginx', 'api'], ['api', 'kafka'], ['kafka', 'acc'], ['kafka', 'card'], ['kafka', 'worker'], ['akhq', 'kafka'],
        ['worker', 'redis', [[10.6, -5.2]]], ['worker', 'pg', [[10.6, 5.2]]],   // around the streaming zone, not through it
        ['api', 'redis'], ['api', 'pg'], ['redis', 'fx'], ['batch', 'pg']],
      flows: [   // a transfer: one event on Kafka, decided by Flink, projected and resolved by a worker, answered from Redis
        { path: ['fe', 'nginx', 'api', 'kafka'], color: 'request', every: 2.6, then: 1 },
        { path: ['kafka', 'acc', 'kafka', 'worker', 'redis'], color: 'event', then: 2 },
        { path: ['redis', 'api', 'nginx', 'fe'], color: 'response' },
        { path: ['fe', 'nginx', 'api', 'kafka'], color: 'request', every: 4.4, then: 4 },   // a card purchase
        { path: ['kafka', 'card', 'kafka', 'worker', 'redis'], color: 'event', then: 2 },
        { path: ['worker', 'pg'], color: 'event', every: 2.2 },                              // read-model projections
        { path: ['fe', 'nginx', 'api', 'pg'], color: 'request', every: 3.8, then: 7 },        // reference data, plain CRUD
        { path: ['pg', 'api', 'nginx', 'fe'], color: 'response' },
        { path: ['api', 'redis', 'fx'], color: 'request', every: 9, then: 9 },                // an exchange rate on a cache miss
        { path: ['fx', 'redis', 'api'], color: 'response' },
        { path: ['batch', 'pg', 'batch'], color: 'event', every: 6 },                        // statements, interest, late fees
        { path: ['akhq', 'kafka', 'akhq'], color: 'request', every: 5 }                      // read-only inspection
      ]
    }
  };

  let three = null;                                        // both diagrams share one import
  const loadThree = () => three || (three = import(THREE_URL));

  /* a link runs flat on the board: through its waypoints, else straight when the ends line up, else one elbow */
  function route(a, b, via) {
    if (via) return [a, ...via, b];
    const [ax, az] = a, [bx, bz] = b;
    if (Math.abs(az - bz) < 0.01 || Math.abs(ax - bx) < 0.01) return [a, b];
    return Math.abs(bx - ax) >= Math.abs(bz - az) ? [a, [bx, az], b] : [a, [ax, bz], b];
  }
  const lengthOf = pts => pts.reduce((s, p, i) => i ? s + Math.hypot(p[0] - pts[i - 1][0], p[1] - pts[i - 1][1]) : 0, 0);
  function pointAt(pts, d) {
    for (let i = 1; i < pts.length; i++) {
      const [ax, az] = pts[i - 1], [bx, bz] = pts[i], l = Math.hypot(bx - ax, bz - az);
      if (d <= l || i === pts.length - 1) { const t = l ? Math.min(1, d / l) : 1; return [ax + (bx - ax) * t, az + (bz - az) * t]; }
      d -= l;
    }
    return pts[pts.length - 1];
  }
  const key = p => p[0].toFixed(2) + ',' + p[1].toFixed(2);
  function onSegment(p, a, b) {                            // routes are axis-aligned, so a bounds check is enough
    const e = 1e-6;
    return (Math.abs(a[0] - b[0]) < e ? Math.abs(p[0] - a[0]) < e : Math.abs(p[1] - a[1]) < e)
      && p[0] >= Math.min(a[0], b[0]) - e && p[0] <= Math.max(a[0], b[0]) + e
      && p[1] >= Math.min(a[1], b[1]) - e && p[1] <= Math.max(a[1], b[1]) + e;
  }

  async function mount(opts) {
    const { canvas, host, labels, name, reduced } = opts;
    const spec = ARCH[name];
    if (!spec) return null;
    let THREE, renderer;
    try {
      THREE = await loadThree();
      renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    } catch (err) { return null; }
    renderer.setClearColor(0x000000, 0);
    renderer.autoClear = false;                            // the board, a dimming veil, then the piece in the hand
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.shadowMap.autoUpdate = false;                 // the model stands still; redrawn only when it changes

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(26, 1, 1, 300);
    const board = new THREE.Group();
    scene.add(board);

    /* bounds of the board: every component and zone with a margin */
    const zones = spec.zones || [];
    const inside = ([ax, az, bx, bz], x, z) => x > ax && x < bx && z > az && z < bz;
    const depthOf = z => zones.filter(o => o !== z && inside(o.rect, (z.rect[0] + z.rect[2]) / 2, (z.rect[1] + z.rect[3]) / 2)).length;
    const liftOf = ([x, z]) => zones.filter(o => inside(o.rect, x, z)).length * ZONE_H;
    const xs = [], zs = [];
    Object.values(spec.nodes).forEach(n => { xs.push(n.at[0] - 2.2, n.at[0] + 2.2); zs.push(n.at[1] - 2, n.at[1] + 2); });
    zones.forEach(z => { xs.push(z.rect[0] - 0.8, z.rect[2] + 0.8); zs.push(z.rect[1] - 0.8, z.rect[3] + 0.8); });
    const x0 = Math.min(...xs), x1 = Math.max(...xs), z0 = Math.min(...zs), z1 = Math.max(...zs);
    const bw = x1 - x0, bd = z1 - z0, cx = (x0 + x1) / 2, cz = (z0 + z1) / 2;

    /* light: one warm key from the upper left with soft shadows, a soft fill, and a lamp for the piece in the hand */
    const hemi = new THREE.HemisphereLight(0xfff7ea, 0x16211b, 1.3);
    scene.add(hemi);
    const sun = new THREE.DirectionalLight(0xfff2de, 2.2);
    sun.position.set(cx - 16, 30, cz + 14); sun.target.position.set(cx, 0, cz);
    sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048);
    const half = Math.max(bw, bd) * 0.62;
    Object.assign(sun.shadow.camera, { left: -half, right: half, top: half, bottom: -half, near: 4, far: 90 });
    sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.04; sun.shadow.radius = 2.5;
    scene.add(sun, sun.target);
    const lamp = new THREE.DirectionalLight(0xffffff, 0);
    lamp.position.set(-3, 4, 0); lamp.target.position.set(0, 0, -HAND_D);
    camera.add(lamp, lamp.target); scene.add(camera);
    [hemi, sun, lamp].forEach(l => l.layers.enable(1));   // layer 1 holds the piece in the hand

    const M = {
      paper: new THREE.MeshStandardMaterial({ color: C.cream, roughness: 0.95, metalness: 0 }),
      dim: new THREE.MeshStandardMaterial({ color: C.dim, roughness: 0.95, metalness: 0 }),
      dark: new THREE.MeshStandardMaterial({ color: C.dark, roughness: 0.85, metalness: 0 }),
      ink: new THREE.MeshBasicMaterial({ color: C.ink }),
      edge: new THREE.LineBasicMaterial({ color: C.ink }),
      edgeLight: new THREE.LineBasicMaterial({ color: C.cream, transparent: true, opacity: 0.55 }),
      bar: new THREE.MeshBasicMaterial({ color: C.request, toneMapped: false }),
      light: new THREE.MeshBasicMaterial({ color: C.response, toneMapped: false }),
      job: new THREE.MeshBasicMaterial({ color: C.event, toneMapped: false })
    };

    /* small builders */
    function solid(parent, geo, mat, x, y, z) {            // a lit part with inked edges that casts a shadow
      const m = new THREE.Mesh(geo, mat);
      m.position.set(x, y, z); m.castShadow = m.receiveShadow = true;
      m.add(new THREE.LineSegments(new THREE.EdgesGeometry(geo, 28), mat === M.dark ? M.edgeLight : M.edge));
      parent.add(m); return m;
    }
    const box = (p, w, h, d, mat, x, y, z) => solid(p, new THREE.BoxGeometry(w, h, d), mat, x, y, z);
    const cyl = (p, r, h, seg, mat, x, y, z) => solid(p, new THREE.CylinderGeometry(r, r, h, seg), mat, x, y, z);
    function flat(p, geo, mat, x, y, z) { const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); p.add(m); return m; }
    const slab = (p, w, h, d, mat, x, y, z) => flat(p, new THREE.BoxGeometry(w, h, d), mat, x, y, z);
    function lines(points, material) {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(points, 3));
      return new THREE.LineSegments(g, material);
    }
    function rect(ax, az, bx, bz, y, out) {
      out.push(ax, y, az, bx, y, az, bx, y, az, bx, y, bz, bx, y, bz, ax, y, bz, ax, y, bz, ax, y, az);
    }

    /* the board: a dark cutting mat with a grid, and the zones drawn on it */
    const base = new THREE.Mesh(new THREE.BoxGeometry(bw, 0.3, bd), new THREE.MeshStandardMaterial({ color: C.mat, roughness: 0.95 }));
    base.position.set(cx, -0.15, cz); base.receiveShadow = true; board.add(base);
    {
      const minor = [], major = [];
      for (let x = Math.ceil(x0 + 1); x <= x1 - 1; x++) (x % 5 === 0 ? major : minor).push(x, 0.008, z0 + 1, x, 0.008, z1 - 1);
      for (let z = Math.ceil(z0 + 1); z <= z1 - 1; z++) (z % 5 === 0 ? major : minor).push(x0 + 1, 0.008, z, x1 - 1, 0.008, z);
      rect(x0 + 0.5, z0 + 0.5, x1 - 0.5, z1 - 0.5, 0.008, major);
      board.add(lines(minor, new THREE.LineBasicMaterial({ color: C.grid })), lines(major, new THREE.LineBasicMaterial({ color: C.gridStrong })));
      const plane = new THREE.PlaneGeometry(bw, bd); plane.rotateX(-Math.PI / 2);
      const shade = flat(board, plane, new THREE.ShadowMaterial({ opacity: 0.5, depthWrite: false }), cx, 0.012, cz);
      shade.receiveShadow = true;
      const plateMat = new THREE.MeshStandardMaterial({ color: C.zoneFill, roughness: 0.95 }), rim = new THREE.LineBasicMaterial({ color: C.zone });
      zones.forEach(z => {                                 // each zone is a raised plate; a zone inside another stands on it
        const [ax, az, bx, bz] = z.rect, geo = new THREE.BoxGeometry(bx - ax, ZONE_H, bz - az);
        const plate = new THREE.Mesh(geo, plateMat);
        plate.position.set((ax + bx) / 2, depthOf(z) * ZONE_H + ZONE_H / 2, (az + bz) / 2); plate.receiveShadow = true;
        plate.add(new THREE.LineSegments(new THREE.EdgesGeometry(geo), rim)); board.add(plate);
      });
    }

    /* components */
    function meter(g, len, x, y, z) {                      // a load bar on the top face, part full
      slab(g, len, 0.02, 0.14, M.ink, x, y, z);
      const f = 0.35 + Math.random() * 0.45;
      slab(g, len * f, 0.03, 0.14, M.bar, x - len / 2 + len * f / 2, y + 0.012, z);
    }
    function server(g, w, h, d, ventsOnX, x = 0) {
      box(g, w, h, d, M.paper, x, h / 2, 0);
      box(g, w - 0.24, 0.06, d - 0.24, M.dim, x, h + 0.03, 0);
      meter(g, w - 0.56, x - 0.06, h + 0.072, d / 2 - 0.34);
      flat(g, new THREE.CylinderGeometry(0.085, 0.085, 0.05, 16), M.light, x + w / 2 - 0.3, h + 0.085, -d / 2 + 0.3);
      for (let i = 0; i < 3; i++) {
        if (ventsOnX) slab(g, 0.02, 0.045, d * 0.55, M.ink, x + w / 2 + 0.006, h * 0.56 + i * 0.13, 0);
        else slab(g, w * 0.55, 0.045, 0.02, M.ink, x - w * 0.12, h * 0.3 + i * 0.13, d / 2 + 0.006);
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
    /* each builder returns its footprint (w, d) and height, before scaling */
    function screen(g, chart) {                            // a screen on a square foot, showing a page or a chart
      box(g, 0.9, 0.62, 0.9, M.paper, 0, 0.31, 0);
      box(g, 0.18, 0.42, 0.18, M.dim, 0, 0.83, -0.1);
      box(g, 2, 1.25, 0.1, M.paper, 0, 1.66, -0.1);
      slab(g, 1.8, 1.04, 0.02, M.ink, 0, 1.64, -0.04);
      slab(g, 1.8, 0.12, 0.024, M.dim, 0, 2.08, -0.035);                       // the title bar
      if (chart) [0.3, 0.55, 0.42, 0.7, 0.5, 0.36].forEach((h, i) => slab(g, 0.16, h, 0.024, i === 3 ? M.bar : M.dim, -0.6 + i * 0.24, 1.18 + h / 2, -0.035));
      else [0.9, 1.2, 0.7].forEach((l, i) => slab(g, l, 0.07, 0.024, M.dim, -0.7 + l / 2, 1.86 - i * 0.2, -0.035));
      return { w: 0.9, d: 0.9, h: 2.29 };
    }
    const BUILD = {
      client(g) { return screen(g, false); },
      monitor(g) { return screen(g, true); },
      lb(g, parts) {                                       // a load balancer: an octagonal drum whose dial sweeps round-robin
        const drum = new THREE.CylinderGeometry(1.0824, 1.0824, 1.05, 8); drum.rotateY(Math.PI / 8);
        solid(g, drum, M.paper, 0, 0.525, 0);
        cyl(g, 0.74, 0.1, 40, M.dim, 0, 1.1, 0);
        const dial = new THREE.Group(); dial.position.y = 1.19; g.add(dial);
        const needle = new THREE.BoxGeometry(0.62, 0.06, 0.1); needle.translate(0.31, 0, 0);
        flat(dial, needle, M.ink, 0, 0, 0);
        flat(dial, new THREE.CylinderGeometry(0.11, 0.11, 0.1, 16), M.ink, 0, 0, 0);
        parts.spin = [dial, 1.4];
        return { w: 2, d: 2, h: 1.24 };
      },
      frontend(g) {                                        // the app, with its proxy on the side that faces the backend
        box(g, 1, 1.3, 1.7, M.paper, -0.2, 0.65, 0);
        box(g, 0.4, 0.82, 0.9, M.dim, 0.5, 0.41, 0);
        slab(g, 0.62, 0.5, 0.02, M.ink, -0.2, 0.84, 0.856);
        meter(g, 0.7, -0.2, 1.312, 0.52);
        return { w: 1.4, d: 1.7, h: 1.3 };
      },
      service(g) {
        box(g, 1.4, 1.3, 1.7, M.paper, 0, 0.65, 0);
        box(g, 1.16, 0.06, 1.46, M.dim, 0, 1.33, 0);
        slab(g, 0.8, 0.5, 0.02, M.ink, 0, 0.84, 0.856);
        meter(g, 0.84, 0, 1.372, 0.52);
        return { w: 1.4, d: 1.7, h: 1.36 };
      },
      api(g) { server(g, 1.9, 1, 1.3, false); return { w: 1.9, d: 1.3, h: 1.06 }; },
      worker(g) { server(g, 1.1, 1.25, 1.1, true); return { w: 1.1, d: 1.1, h: 1.31 }; },
      pool(g) { [-0.8, 0, 0.8].forEach(x => server(g, 0.66, 1.05, 1, false, x)); return { w: 2.26, d: 1, h: 1.11 }; },        // N interchangeable replicas
      workers(g) { [-0.72, 0, 0.72].forEach(x => server(g, 0.6, 1.3, 1, true, x)); return { w: 2.04, d: 1, h: 1.36 }; },
      cache(g) {                                           // a rack of slots
        box(g, 1.9, 0.3, 1.6, M.paper, 0, 0.15, 0);
        box(g, 0.25, 0.56, 1.6, M.paper, -0.825, 0.58, 0);
        for (let i = 0; i < 5; i++) box(g, 1.5, 0.62, 0.17, M.paper, 0.15, 0.61, -0.6 + i * 0.3);
        return { w: 1.9, d: 1.6, h: 0.92 };
      },
      db(g) {
        const top = discs(g, 3, 0.52);
        flat(g, new THREE.CylinderGeometry(0.3, 0.3, 0.06, 32), M.ink, 0, top + 0.08, 0);
        return { w: 1.86, d: 1.86, h: top + 0.1 };
      },
      stream(g) {                                          // an open tray, its partitions filled with records
        box(g, 3, 0.2, 1.5, M.paper, 0, 0.1, 0);
        box(g, 3, 0.7, 0.12, M.paper, 0, 0.55, 0.69); box(g, 3, 0.7, 0.12, M.paper, 0, 0.55, -0.69);
        box(g, 0.12, 0.7, 1.26, M.paper, 1.44, 0.55, 0); box(g, 0.12, 0.7, 1.26, M.paper, -1.44, 0.55, 0);
        slab(g, 2.76, 0.02, 1.26, M.ink, 0, 0.211, 0);
        const cube = new THREE.BoxGeometry(0.22, 0.22, 0.22);
        [7, 5, 8].forEach((n, lane) => { for (let i = 0; i < n; i++) flat(g, cube, M.job, 1.18 - i * 0.295, 0.34, -0.4 + lane * 0.4); });
        return { w: 3, d: 1.5, h: 0.9 };
      },
      external(g, parts) {                                 // someone else's system: dark, not paper
        box(g, 1.6, 0.9, 1.6, M.dark, 0, 0.45, 0);
        parts.spin = [solid(g, new THREE.IcosahedronGeometry(0.62, 0), M.dark, 0, 1.6, 0), 0.35];
        return { w: 1.6, d: 1.6, h: 2.22 };
      }
    };
    const foot = {}, heights = {}, spins = [], clients = [], pieces = {}, pickables = [];
    Object.entries(spec.nodes).forEach(([id, n]) => {
      const pivot = new THREE.Group(), g = new THREE.Group(), parts = {};
      g.scale.setScalar(S); pivot.add(g); board.add(pivot);
      const f = BUILD[n.kind](g, parts), lift = liftOf(n.at);
      g.updateMatrixWorld(true);
      const bb = new THREE.Box3().setFromObject(g), mid = bb.getCenter(new THREE.Vector3());
      pivot.position.set(n.at[0] + mid.x, lift + mid.y, n.at[1] + mid.z); g.position.copy(mid).negate();   // turns about its own centre
      foot[id] = [f.w * S / 2, f.d * S / 2]; heights[id] = f.h * S + lift;
      const p = { id, node: n, group: pivot, home: pivot.position.clone(), radius: bb.getSize(new THREE.Vector3()).length() / 2, hop: 0 };
      g.traverse(o => { if (o.isMesh && o.castShadow) { o.userData.piece = p; pickables.push(o); } });
      pieces[id] = p;
      if (parts.spin) spins.push(parts.spin);
      if (n.kind === 'client' || n.kind === 'monitor') clients.push(g);
    });

    /* pipes: glass tubes split at every shared point, so overlapping links draw once */
    const links = new Map();
    const routes = spec.links.map(([a, b, via]) => [a, b, route(spec.nodes[a].at, spec.nodes[b].at, via)]);
    const points = routes.flatMap(r => r[2]);
    const segs = new Map(), degree = new Map();
    routes.forEach(([a, b, pts]) => {
      links.set(a + '>' + b, pts); links.set(b + '>' + a, pts.slice().reverse());
      for (let i = 1; i < pts.length; i++) {
        const s = pts[i - 1], e = pts[i];
        const cuts = points.filter(p => onSegment(p, s, e)).sort((p, q) => Math.hypot(p[0] - s[0], p[1] - s[1]) - Math.hypot(q[0] - s[0], q[1] - s[1]));
        for (let j = 1; j < cuts.length; j++) {
          const u = cuts[j - 1], v = cuts[j], k = [key(u), key(v)].sort().join('|');
          if (key(u) === key(v) || segs.has(k)) continue;
          segs.set(k, [u, v]);
          [u, v].forEach(p => degree.set(key(p), (degree.get(key(p)) || 0) + 1));
        }
      }
    });
    const nodeAt = {};
    Object.entries(spec.nodes).forEach(([id, n]) => { nodeAt[key(n.at)] = id; });
    const glass = new THREE.ShaderMaterial({                // a fresnel rim: clear face-on, bright at the edges
      transparent: true, depthWrite: false,
      uniforms: { uColor: { value: new THREE.Color(C.cream) }, uBase: { value: 0.06 }, uRim: { value: 0.62 } },
      vertexShader: 'varying vec3 vN; varying vec3 vV;\nvoid main() {\n  vec4 mv = modelViewMatrix * vec4(position, 1.0);\n  vN = normalMatrix * normal; vV = -mv.xyz;\n  gl_Position = projectionMatrix * mv;\n}',
      fragmentShader: 'uniform vec3 uColor; uniform float uBase; uniform float uRim;\nvarying vec3 vN; varying vec3 vV;\nvoid main() {\n  float f = pow(1.0 - abs(dot(normalize(vN), normalize(vV))), 2.0);\n  gl_FragColor = vec4(uColor, uBase + uRim * f);\n  #include <colorspace_fragment>\n}'
    });
    const flangeGeo = new THREE.CylinderGeometry(0.27, 0.27, 0.12, 20);
    segs.forEach(([u, v]) => {
      const alongX = Math.abs(u[1] - v[1]) < 1e-6, ax = alongX ? 0 : 1, dir = Math.sign(v[ax] - u[ax]);
      let s = u[ax], e = v[ax];
      const trim = (p, sign) => {                          // stop at the component's side and fit a flange there
        const id = nodeAt[key(p)];
        if (!id) return null;
        const at = p[ax] + sign * foot[id][alongX ? 0 : 1];
        const f = new THREE.Mesh(flangeGeo, M.paper); f.castShadow = true;
        if (alongX) { f.rotation.z = Math.PI / 2; f.position.set(at + sign * 0.06, PIPE_Y, p[1]); }
        else { f.rotation.x = Math.PI / 2; f.position.set(p[0], PIPE_Y, at + sign * 0.06); }
        return { at, f };
      };
      const a = trim(u, dir), b = trim(v, -dir);
      if (a) s = a.at; if (b) e = b.at;
      if ((e - s) * dir <= 0.05) return;
      [a, b].forEach(t => { if (t) board.add(t.f); });
      const tube = new THREE.Mesh(new THREE.CylinderGeometry(PIPE_R, PIPE_R, Math.abs(e - s), 14, 1, true), glass);
      const mid = (s + e) / 2;
      if (alongX) { tube.rotation.z = Math.PI / 2; tube.position.set(mid, PIPE_Y, u[1]); }
      else { tube.rotation.x = Math.PI / 2; tube.position.set(u[0], PIPE_Y, mid); }
      tube.castShadow = true; tube.renderOrder = 1; board.add(tube);
    });
    const ballGeo = new THREE.SphereGeometry(0.27, 18, 12), postGeo = new THREE.CylinderGeometry(0.045, 0.045, PIPE_Y - 0.24, 8);
    degree.forEach((n, k) => {                             // a joint and its post at every elbow and tee
      if (n < 2 || nodeAt[k]) return;
      const [x, z] = k.split(',').map(Number);
      const ball = new THREE.Mesh(ballGeo, M.paper), post = new THREE.Mesh(postGeo, M.dim);
      ball.position.set(x, PIPE_Y, z); post.position.set(x, (PIPE_Y - 0.24) / 2, z);
      ball.castShadow = post.castShadow = true; board.add(ball, post);
    });

    /* tokens: requests and responses as capsules, events as cubes, each with a soft glow */
    const glowTex = (() => {
      const c = document.createElement('canvas'); c.width = c.height = 64;
      const g = c.getContext('2d'), grad = g.createRadialGradient(32, 32, 0, 32, 32, 32);
      grad.addColorStop(0, 'rgba(255,255,255,0.9)'); grad.addColorStop(0.25, 'rgba(255,255,255,0.32)'); grad.addColorStop(1, 'rgba(255,255,255,0)');
      g.fillStyle = grad; g.fillRect(0, 0, 64, 64);
      return new THREE.CanvasTexture(c);
    })();
    const capsule = new THREE.CapsuleGeometry(0.07, 0.2, 3, 8); capsule.rotateZ(Math.PI / 2);
    const cube = new THREE.BoxGeometry(0.16, 0.16, 0.16);
    const tokenMat = {}, glowMat = {};
    ['request', 'response', 'event'].forEach(k => {
      tokenMat[k] = new THREE.MeshBasicMaterial({ color: C[k], toneMapped: false });
      glowMat[k] = new THREE.SpriteMaterial({ map: glowTex, color: C[k], transparent: true, opacity: 0.55, blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false });
    });
    const pools = { capsule: [], cube: [] }, live = [];
    function spawn(flowIndex) {
      const f = spec.flows[flowIndex], kind = f.color === 'event' ? 'cube' : 'capsule';
      const pts = [];
      for (let i = 1; i < f.path.length; i++) {
        const leg = links.get(f.path[i - 1] + '>' + f.path[i]);
        if (!leg) continue;
        leg.forEach((p, k) => { if (!(k === 0 && pts.length)) pts.push(p); });
      }
      let mesh = pools[kind].pop();
      if (!mesh) {
        mesh = new THREE.Mesh(kind === 'cube' ? cube : capsule, tokenMat.request);
        const glow = new THREE.Sprite(glowMat.request); glow.scale.setScalar(0.9); glow.renderOrder = 3; mesh.add(glow);
      }
      mesh.material = tokenMat[f.color]; mesh.children[0].material = glowMat[f.color];
      mesh.position.set(pts[0][0], PIPE_Y, pts[0][1]); mesh.visible = true; board.add(mesh);
      live.push({ mesh, kind, pts, len: lengthOf(pts), d: 0, flow: flowIndex });
    }
    const timers = spec.flows.map((f, i) => (f.every ? { i, every: f.every, next: Math.random() * f.every } : null)).filter(Boolean);

    /* camera: a three-quarter view that fits the whole board, leaning a touch toward the pointer */
    const lean = { x: 0, y: 0 }, want = { x: 0, y: 0 };
    let W = 1, H = 1, tags = [], zoneTags = [];
    function fit() {
      W = canvas.clientWidth || 1; H = canvas.clientHeight || 1;
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.setSize(W, H, false);
      camera.aspect = W / H; camera.updateProjectionMatrix();
      const tall = camera.aspect < 1;
      frame();
      host.classList.toggle('is-tall', tall);
      host.classList.toggle('is-compact', !tall && W < 1000);  // a small stage: names only, the panel gives the roles
      clients.forEach(g => { g.rotation.y = tall ? Math.PI / 2 : 0; });   // screens face the camera
      renderer.shadowMap.needsUpdate = true;
      tags.concat(zoneTags).forEach(t => { t.w = t.el.offsetWidth; t.h = t.el.offsetHeight; });   // measured here, not per frame
    }
    function aim(el, az, dist) {
      camera.position.set(cx + Math.sin(az) * Math.sin(el) * dist, Math.cos(el) * dist, cz + Math.cos(az) * Math.sin(el) * dist);
      camera.lookAt(cx, 0, cz);
    }
    /* framing is measured, not tuned: size the board's projected box to the stage, then centre it with a view offset.
       A tall stage looks along the board, so the flow runs down the screen; a stage less wide than the board
       looks down more steeply, so the board fills its height instead of floating in a band */
    const TALL_EL = 0.45, TALL_AZ = Math.PI / 2 - 0.12;
    const corners = [], pv = new THREE.Vector3();
    [x0, x1].forEach(x => [z0, z1].forEach(z => corners.push(new THREE.Vector3(x, 0, z), new THREE.Vector3(x, 3, z))));
    let viewDist = 1, viewEl = 0.92, viewAz = -0.18;
    function frame() {
      const tall = camera.aspect < 1;
      const snug = !tall && camera.aspect < 2;             // a stage squarer than the board: look across it on a diagonal
      viewEl = tall ? TALL_EL : snug ? 0.78 : 0.92;
      viewAz = tall ? TALL_AZ : snug ? -0.4 : -0.18;
      camera.clearViewOffset();
      const b = {};
      const measure = () => {
        aim(viewEl, viewAz, viewDist); camera.updateMatrixWorld();
        b.x0 = b.y0 = Infinity; b.x1 = b.y1 = -Infinity;
        corners.forEach(c => { pv.copy(c).project(camera); b.x0 = Math.min(b.x0, pv.x); b.x1 = Math.max(b.x1, pv.x); b.y0 = Math.min(b.y0, pv.y); b.y1 = Math.max(b.y1, pv.y); });
      };
      viewDist = Math.max(bw, bd / camera.aspect) / (Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * 2);
      for (let i = 0; i < 4; i++) { measure(); viewDist *= Math.max((b.x1 - b.x0) / 1.9, (b.y1 - b.y0) / 1.84); }
      measure();
      camera.setViewOffset(W, H, (b.x0 + b.x1) / 4 * W, -(b.y0 + b.y1) / 4 * H, W, H);
    }
    function place() { aim(viewEl + lean.y * 0.05, viewAz + lean.x * 0.08, viewDist); }
    if (!reduced) {
      host.addEventListener('pointermove', e => {
        const r = canvas.getBoundingClientRect();
        want.x = ((e.clientX - r.left) / r.width - 0.5) * 2; want.y = ((e.clientY - r.top) / r.height - 0.5) * 2;
      }, { passive: true });
      host.addEventListener('pointerleave', () => { want.x = want.y = 0; });
    }

    /* names: buttons pinned above each component (they lift it, like a click on the piece), and each zone's name */
    const split = label => { const cut = label.indexOf(' · '); return cut < 0 ? [label, ''] : [label.slice(0, cut), label.slice(cut + 3)]; };
    tags = Object.entries(spec.nodes).map(([id, n]) => {
      const el = document.createElement('button');
      el.type = 'button';
      el.className = 'arch__label' + (n.kind === 'external' ? ' arch__label--out' : '');
      const [main, sub] = split(n.label);                  // "Account Service · PyFlink": the name, then its role on a second line
      el.textContent = main;
      if (sub) { const s = document.createElement('span'); s.className = 'arch__sub'; s.textContent = sub; el.append(s); }
      el.setAttribute('aria-label', sub ? main + ', ' + sub : main);
      el.setAttribute('aria-haspopup', 'dialog');
      el.addEventListener('click', () => lift(id));
      el.addEventListener('pointerenter', () => setHover(id));
      el.addEventListener('pointerleave', () => setHover(null));
      labels.append(el);
      return {                                             // on a tall stage the right column hangs its name below, clear of the row's other names
        id, el, w: 0, at: new THREE.Vector3(n.at[0], heights[id] + 0.35, n.at[1]),
        below: n.at[1] < cz - 1 ? new THREE.Vector3(n.at[0] + foot[id][0] + 0.25, liftOf(n.at), n.at[1]) : null
      };
    });
    zoneTags = zones.map(z => {
      const el = document.createElement('span');
      el.className = 'arch__label arch__label--zone'; el.textContent = z.label;
      labels.append(el);
      const [ax, , bx, bz] = z.rect, y = (depthOf(z) + 1) * ZONE_H;
      return {                                             // the near left corner on screen: inside the plate when wide, hanging under its edge when tall
        el, wide: new THREE.Vector3(ax + 0.3, y, bz - 0.3), tall: new THREE.Vector3(bx, y, bz - 0.3)
      };
    });
    const v = new THREE.Vector3();
    const boxes = [];
    function pinLabels() {
      const tall = camera.aspect < 1;
      boxes.length = 0;
      tags.forEach(t => {
        const under = tall && t.below;
        v.copy(under ? t.below : t.at).project(camera);
        const x = Math.min(Math.max((v.x + 1) / 2 * W, t.w / 2 + 6), W - t.w / 2 - 6);   // never cut by the stage edge
        const y = (1 - v.y) / 2 * H, top = under ? y : y - t.h;
        t.el.style.transform = 'translate(' + x.toFixed(1) + 'px,' + y.toFixed(1) + 'px) translate(-50%, ' + (under ? '0' : '-100%') + ')';
        boxes.push([x - t.w / 2, top, x + t.w / 2, top + t.h]);
      });
      zoneTags.forEach(t => {                              // a zone's name gives way to a component's: the plate still shows the zone
        v.copy(tall ? t.tall : t.wide).project(camera);
        const x = (v.x + 1) / 2 * W, y = (1 - v.y) / 2 * H, top = tall ? y + 3 : y - t.h;
        t.el.style.transform = 'translate(' + x.toFixed(1) + 'px,' + y.toFixed(1) + 'px) translate(0, ' + (tall ? '3px' : '-100%') + ')';
        const hit = boxes.some(([ax, ay, bx, by]) => x < bx && ax < x + t.w && top < by && ay < top + t.h);
        t.el.style.visibility = hit ? 'hidden' : '';
      });
    }

    /* the panel: what the piece in the hand is and what it is for */
    const panel = document.createElement('div'), titleId = 'arch-' + name + '-title';
    panel.className = 'arch__inspect'; panel.hidden = true;
    panel.setAttribute('role', 'dialog'); panel.setAttribute('aria-labelledby', titleId);
    const ptitle = document.createElement('h4'), prole = document.createElement('p'), pbody = document.createElement('p');
    const ptech = document.createElement('p'), phint = document.createElement('p'), pclose = document.createElement('button');
    ptitle.id = titleId; ptitle.className = 'arch__inspect-title display';
    prole.className = 'arch__inspect-role'; pbody.className = 'arch__inspect-body'; ptech.className = 'arch__inspect-tech';
    phint.className = 'arch__inspect-hint'; phint.textContent = 'Drag to turn it, scroll or pinch to zoom. The arrow keys and plus or minus do the same.';
    pclose.type = 'button'; pclose.className = 'button button--quiet'; pclose.textContent = 'Put it back';
    panel.append(ptitle, prole, pbody, ptech, phint, pclose);
    canvas.parentElement.append(panel);
    pclose.addEventListener('click', () => putBack());

    /* the hand: a perspective-true path from the board to in front of the camera, where the piece can be turned */
    const hand = { piece: null, open: false, out: false, k: 0, e: 0, eR: 0, e0: 1, r0: 1, fast: false, yaw: 0, pitch: 0, vy: 0, vp: 0, zoom: 1, zoomT: 1, idle: 0, fit: 1 };
    const dimMat = new THREE.MeshBasicMaterial({ color: 0x131d18, transparent: true, opacity: 0, depthTest: false, depthWrite: false });
    const dimScene = new THREE.Scene(), dimCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    dimScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), dimMat));
    const _a = new THREE.Vector3(), _b = new THREE.Vector3(), _to = new THREE.Vector3(), _rt = new THREE.Vector3(), _up = new THREE.Vector3(0, 1, 0);
    const _q1 = new THREE.Quaternion(), _qh = new THREE.Quaternion(), _id = new THREE.Quaternion();
    const handAt = () => (camera.aspect < 1 ? [0, 0.6] : [-0.42, 0.04]);              // beside the panel when wide, above it when tall
    function fitHand() {
      const band = camera.aspect < 1 ? Math.min(W * 0.6, H * 0.28) : Math.min(H * 0.7, W * 0.34);
      const ppu = H / (2 * HAND_D * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
      hand.fit = band / (2 * hand.piece.radius * ppu);
    }
    function lift(id) {
      const p = pieces[id];
      if (!p || hand.open) return;
      if (hand.piece) dropNow();                           // another piece still on its way home: put it there at once
      Object.assign(hand, { piece: p, open: true, k: 0, e: 0, eR: 0, yaw: -0.5, pitch: 0.16, vy: 0, vp: 0, zoom: 1, zoomT: 1, idle: 0 });
      fitHand(); setHover(null);
      canvas.style.touchAction = 'none'; canvas.style.cursor = 'grab';
      canvas.setAttribute('data-lenis-prevent-wheel', '');  // the wheel zooms the piece, not the page
      const [main, sub] = split(p.node.label), info = p.node.info || [];
      ptitle.textContent = main; prole.textContent = sub; prole.hidden = !sub;
      pbody.textContent = info[0] || ''; ptech.textContent = info[1] || ''; ptech.hidden = !info[1];
      panel.hidden = false; host.classList.add('is-inspecting');
      pclose.focus({ preventScroll: true });
      if (camera.aspect < 1) canvas.parentElement.scrollIntoView({ block: 'nearest', behavior: reduced ? 'auto' : 'smooth' });
      kick();
    }
    function putBack(fast) {
      if (!hand.piece || !hand.open) return;
      Object.assign(hand, { open: false, e0: hand.e, r0: hand.eR, k: 1, fast: !!fast });
      const hadFocus = panel.contains(document.activeElement);
      panel.hidden = true; host.classList.remove('is-inspecting');
      if (hadFocus) tags.find(t => t.id === hand.piece.id).el.focus({ preventScroll: true });   // back to the piece's name
      kick();
    }
    function settle(p) {                                   // the piece is home: back on the board's layer and in its place
      p.group.traverse(o => o.layers.set(0));
      p.group.position.copy(p.home); p.group.quaternion.identity(); p.group.scale.setScalar(1); p.hop = 0;
      canvas.style.touchAction = ''; canvas.style.cursor = ''; canvas.removeAttribute('data-lenis-prevent-wheel');
      renderer.shadowMap.needsUpdate = true;
    }
    function dropNow() {                                   // the figure left the screen: no flight home, just put it there
      if (!hand.piece) return;
      const p = hand.piece;
      Object.assign(hand, { piece: null, open: false, out: false, e: 0, eR: 0 });
      panel.hidden = true; host.classList.remove('is-inspecting');
      settle(p);
    }
    function updateHand(dt) {
      const h = hand, p = h.piece;
      if (!p) return;
      const rate = reduced ? 1e3 : 1;
      if (h.open) {
        h.k = Math.min(1, h.k + dt / LIFT_T * rate);
        h.e = h.eR = 1 - Math.pow(1 - h.k, 4.4);
      } else {                                             // the way home: untwist first, then travel
        h.k = Math.max(0, h.k - dt / (h.fast ? HOME_FAST : HOME_T) * rate);
        const c = 1 - h.k;
        h.eR = h.r0 * (1 - sstep(0, 0.36, c)); h.e = h.e0 * (1 - sstep(0.24, 1, c));
      }
      const out = h.open || h.e > 0.004;
      if (out !== h.out) {
        h.out = out;
        if (out) { p.group.traverse(o => o.layers.set(1)); renderer.shadowMap.needsUpdate = true; }   // its shadow leaves the board with it
      }
      if (!out) { h.piece = null; settle(p); return; }
      if (h.open && !drag.active) {
        h.idle += dt;
        h.yaw += h.vy * dt; h.pitch = clamp(h.pitch + h.vp * dt, PITCH_MIN, PITCH_MAX);
        const damp = Math.exp(-2.4 * dt); h.vy *= damp; h.vp *= damp;
        if (!reduced && h.idle > 2.2) h.yaw += 0.26 * dt * Math.min(1, (h.idle - 2.2) / 0.8);   // left alone, it turns slowly
      }
      h.zoom += (h.zoomT - h.zoom) * (1 - Math.exp(-8 * dt));
      const at = handAt();
      _to.set(at[0], at[1], 0.5).unproject(camera).sub(camera.position).normalize().multiplyScalar(HAND_D).add(camera.position);
      _a.copy(p.home).applyMatrix4(camera.matrixWorldInverse); _b.copy(_to).applyMatrix4(camera.matrixWorldInverse);
      const zf = -_a.z, zt = -_b.z, z = zf + (zt - zf) * h.e;   // straight on screen while the depth changes
      p.group.position.set((_a.x / zf + (_b.x / zt - _a.x / zf) * h.e) * z, (_a.y / zf + (_b.y / zt - _a.y / zf) * h.e) * z, -z).applyMatrix4(camera.matrixWorld);
      p.group.position.addScaledVector(_up, Math.sin(Math.PI * h.e) * 0.8);
      _rt.setFromMatrixColumn(camera.matrixWorld, 0);
      _qh.setFromAxisAngle(_rt, h.pitch).multiply(_q1.setFromAxisAngle(_up, h.yaw));
      p.group.quaternion.copy(_id).slerp(_qh, h.eR);
      p.group.scale.setScalar(1 + (h.fit * h.zoom - 1) * h.e);
    }

    /* pointer: hover raises a piece, a click lifts it, a drag turns the one in the hand */
    const CAN_HOVER = window.matchMedia('(hover: hover) and (pointer: fine)').matches;
    const drag = { active: false, id: -1, x: 0, y: 0, x0: 0, y0: 0, t0: 0, far: false }, touches = new Map();
    const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
    ray.layers.enableAll();
    let hoverId = null, pinch = 0;
    const local = e => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    const spread = () => { const p = Array.from(touches.values()); return Math.hypot(p[0][0] - p[1][0], p[0][1] - p[1][1]); };
    function pick(x, y) {
      ray.setFromCamera(ndc.set(x / W * 2 - 1, 1 - y / H * 2), camera);
      const hit = ray.intersectObjects(pickables, false)[0];
      return hit ? hit.object.userData.piece : null;
    }
    function setHover(id) {
      if (hand.piece) id = null;
      if (id === hoverId) return;
      hoverId = id;
      if (!hand.piece) canvas.style.cursor = id ? 'pointer' : '';
      kick();
    }
    canvas.addEventListener('pointerdown', e => {
      if (e.pointerType === 'mouse' && e.button !== 0) return;
      const xy = local(e);
      touches.set(e.pointerId, xy);
      if (touches.size === 2) { pinch = spread(); drag.active = false; return; }
      Object.assign(drag, { active: true, id: e.pointerId, x: xy[0], y: xy[1], x0: xy[0], y0: xy[1], t0: performance.now(), far: false });
      if (hand.open) {
        try { canvas.setPointerCapture(e.pointerId); } catch (err) { /* a pointer that is already gone: turning still works without capture */ }
        hand.vy = hand.vp = 0; hand.idle = 0;
      }
    });
    canvas.addEventListener('pointermove', e => {
      const xy = local(e);
      if (touches.has(e.pointerId)) touches.set(e.pointerId, xy);
      if (touches.size === 2 && hand.open) {
        const s = spread();
        if (pinch > 0) hand.zoomT = clamp(hand.zoomT * s / pinch, ZOOM_MIN, ZOOM_MAX);
        pinch = s; hand.idle = 0;
        return;
      }
      if (CAN_HOVER && e.pointerType === 'mouse' && !hand.piece) { const p = pick(xy[0], xy[1]); setHover(p ? p.id : null); }
      if (!drag.active || e.pointerId !== drag.id) return;
      const dx = xy[0] - drag.x, dy = xy[1] - drag.y;
      drag.x = xy[0]; drag.y = xy[1];
      if (Math.hypot(xy[0] - drag.x0, xy[1] - drag.y0) > 6) drag.far = true;
      if (hand.open && drag.far) {
        hand.yaw += dx * 0.0085; hand.pitch = clamp(hand.pitch + dy * 0.0065, PITCH_MIN, PITCH_MAX);
        hand.vy = clamp(dx * 0.51, -6, 6); hand.vp = clamp(dy * 0.39, -4, 4); hand.idle = 0;
      }
    });
    function release(e) {
      touches.delete(e.pointerId);
      if (touches.size < 2) pinch = 0;
      if (!drag.active || e.pointerId !== drag.id) return;
      drag.active = false;
      if (e.type !== 'pointerup' || drag.far || performance.now() - drag.t0 > 600) return;
      const xy = local(e), hit = pick(xy[0], xy[1]);     // a click, not a drag
      if (hand.piece) { if (hand.open && hit !== hand.piece) putBack(); } else if (hit) lift(hit.id);
    }
    canvas.addEventListener('pointerup', release);
    canvas.addEventListener('pointercancel', release);
    canvas.addEventListener('pointerleave', () => setHover(null));
    canvas.addEventListener('wheel', e => {
      if (!hand.open) return;                              // otherwise the page scrolls as usual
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

    function step(dt) {
      const wx = hand.piece ? 0 : want.x, wy = hand.piece ? 0 : want.y;   // the board holds still while a piece is in the hand
      lean.x += (wx - lean.x) * Math.min(1, dt * 4); lean.y += (wy - lean.y) * Math.min(1, dt * 4);
      spins.forEach(([o, speed]) => { o.rotation.y += dt * speed; });
      for (const id in pieces) {                           // a hovered piece rises a little
        const p = pieces[id];
        if (p === hand.piece) continue;
        const target = hoverId === id ? 0.14 : 0;
        if (Math.abs(target - p.hop) > 0.0005) { p.hop += (target - p.hop) * (1 - Math.exp(-dt * 14)); p.group.position.y = p.home.y + p.hop; }
      }
      if (hand.piece) return;                              // the traffic waits while a piece is in the hand
      timers.forEach(tm => { tm.next -= dt; if (tm.next <= 0) { spawn(tm.i); tm.next = tm.every * (0.7 + Math.random() * 0.6); } });
      for (let k = live.length - 1; k >= 0; k--) {
        const tok = live[k];
        tok.d += SPEED * dt;
        const [x, z] = pointAt(tok.pts, tok.d), p = tok.mesh.position;
        if (Math.abs(x - p.x) + Math.abs(z - p.z) > 1e-4) tok.mesh.rotation.y = -Math.atan2(z - p.z, x - p.x);   // capsules point the way they go
        p.set(x, PIPE_Y, z);
        if (tok.d >= tok.len) {
          live.splice(k, 1); tok.mesh.visible = false; pools[tok.kind].push(tok.mesh);
          const then = spec.flows[tok.flow].then;
          if (then !== undefined) spawn(then);             // the next leg of the same story starts where this one ended
        }
      }
    }
    function render() {
      renderer.clear();
      if (!hand.out) { renderer.render(scene, camera); return; }
      lamp.intensity = 0; renderer.render(scene, camera);  // the board, then a veil over it, then the piece on top
      dimMat.opacity = 0.8 * hand.e; renderer.render(dimScene, dimCam);
      renderer.clearDepth();
      lamp.intensity = 1.4 * hand.e; camera.layers.set(1); renderer.render(scene, camera); camera.layers.set(0);
    }
    function draw(dt = 0) { place(); camera.updateMatrixWorld(); updateHand(dt); render(); pinLabels(); }

    let raf = 0, last = 0, visible = false;
    function tick(now) {
      raf = 0;
      if (!visible || document.hidden) return;
      const dt = last ? Math.min(0.05, (now - last) / 1000) : 0;
      last = now;
      if (!reduced) step(dt);
      draw(dt);
      if (reduced && !hand.piece) return;                  // reduced motion: a still frame, unless a piece is in the hand
      raf = requestAnimationFrame(tick);
    }
    function kick() {
      if (reduced && !hand.piece) { draw(); return; }
      if (!raf && visible && !document.hidden) { last = 0; raf = requestAnimationFrame(tick); }
    }
    new IntersectionObserver(entries => { visible = entries[0].isIntersecting; if (!visible) dropNow(); kick(); }).observe(host);
    document.addEventListener('visibilitychange', kick);
    new ResizeObserver(() => { fit(); if (hand.piece) fitHand(); if (!raf) draw(); }).observe(canvas);
    fit(); draw();
    return { redraw: draw };
  }

  window.ArchScene = { mount };
})();
