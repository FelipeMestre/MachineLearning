/*
 * sim.js: discrete-event model of a request path through a web system.
 * Pure logic: no DOM and no rendering. scene.js draws it, sim.test.js checks it.
 * Times are model seconds; distances are model units of pipe length.
 */
(function (root) {
  'use strict';

  const PIPE_Y = 0.5;
  const API_Z = [-5.25, -3.75, -2.25, -0.75, 0.75, 2.25, 3.75, 5.25];
  const API_ORDER = [3, 4, 2, 5, 1, 6, 0, 7];            // replicas fill from the centre out
  const SERVICES = [['auth', 'Auth service', -4.5], ['catalog', 'Catalog service', -1.5], ['orders', 'Orders service', 1.5], ['chat', 'Chat service', 4.5]];
  const STORES = [['cache', 'cache', 'Cache', -3], ['pgr1', 'replica', 'Read replica 1', 0], ['pgr2', 'replica', 'Read replica 2', 3], ['pg', 'primary', 'Primary database', 6]];
  const WORKER_X = [11.4, 13, 14.6, 16.2];
  const REQ = 0, RES = 1, ERR = 2, EVT = 3;
  // footprint [x, y, z] of each kind of component; its ports sit on these faces
  const SIZE = {
    ingress: [0.5, 1, 1], waf: [1.6, 2.3, 3.6], lb: [2, 1.3, 2], api: [1.7, 1, 1.1], svc: [1.4, 1.3, 1.7],
    cache: [1.9, 1, 1.6], replica: [1.86, 1.25, 1.86], primary: [1.86, 1.8, 1.86], queue: [3, 0.9, 1.2],
    worker: [1.1, 1.35, 1.1], external: [1.6, 2, 1.6]
  };

  const DEFAULTS = {
    seed: 7,
    speed: 11,                 // pipe units per second for requests and responses
    eventSpeed: 8,
    baseRate: 4.5, baseSwing: 1.5, basePeriod: 40,
    waveFirst: 5, waveEvery: 34, waveRate: 8, waveLength: 8,
    spikeRate: 14, spikeLength: 6,
    badShare: 0.08,
    mix: { browse: 0.46, login: 0.12, order: 0.18, ask: 0.24 },
    cacheHit: 0.8,
    api: { min: 2, max: 8, cap: 10, queue: 30, boot: 2, out: 0.72, target: 0.6, outFor: 0.8, in: 0.36, inFor: 4, cooldown: 1.5 },
    worker: { min: 1, max: 4, cap: 4, boot: 2, lagPer: 4, out: 1, target: 1, in: 0.05, outFor: 1.5, inFor: 4, cooldown: 2 },
    healthCheck: 1,
    msPerSecond: 60            // model seconds shown as milliseconds in the console
  };

  function mulberry32(a) {
    return function () {
      a |= 0; a = a + 0x6D2B79F5 | 0;
      let t = Math.imul(a ^ a >>> 15, 1 | a);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
  }

  /* A pipe is a Manhattan polyline with filleted corners, sampled once.
     Straight runs need only their end points: positions are interpolated by arc length. */
  function samplePipe(points) {
    const out = [], n = points.length;
    const push = (x, z) => out.push(x, PIPE_Y, z);
    push(points[0][0], points[0][1]);
    for (let i = 1; i < n - 1; i++) {
      const a = points[i - 1], b = points[i], c = points[i + 1];
      const d1 = Math.hypot(b[0] - a[0], b[1] - a[1]), d2 = Math.hypot(c[0] - b[0], c[1] - b[1]);
      const r = Math.min(0.45, d1 / 2, d2 / 2);
      const p1 = [b[0] + (a[0] - b[0]) / d1 * r, b[1] + (a[1] - b[1]) / d1 * r];
      const p2 = [b[0] + (c[0] - b[0]) / d2 * r, b[1] + (c[1] - b[1]) / d2 * r];
      for (let j = 0; j <= 6; j++) {
        const t = j / 6, u = 1 - t;
        push(u * u * p1[0] + 2 * u * t * b[0] + t * t * p2[0], u * u * p1[1] + 2 * u * t * b[1] + t * t * p2[1]);
      }
    }
    push(points[n - 1][0], points[n - 1][1]);
    const pts = new Float32Array(out), m = pts.length / 3, cum = new Float32Array(m);
    let len = 0;
    for (let i = 1; i < m; i++) {
      len += Math.hypot(pts[i * 3] - pts[i * 3 - 3], pts[i * 3 + 2] - pts[i * 3 - 1]);
      cum[i] = len;
    }
    return { pts, cum, len, n: m };
  }

  function createTopology() {
    const nodes = {}, list = [], pipes = [], verts = {};
    const key = p => p[0].toFixed(2) + ',' + p[1].toFixed(2);
    const vert = p => verts[key(p)] || (verts[key(p)] = { key: key(p), x: p[0], z: p[1], edges: [], node: null });

    function node(id, kind, name, x, z, ports, extra) {
      const n = Object.assign({
        id, kind, name, x, z, ports, size: SIZE[kind], state: 'on', active: 0, inbound: 0, cap: 1e9,
        queue: [], load: 0, pulse: 0, gen: 0, slot: -1, lbHealthy: false, aim: null
      }, extra);
      nodes[id] = n; list.push(n);
      ports.forEach(p => { vert(p).node = id; });
      return n;
    }
    function pipe(points, owner) {
      const p = samplePipe(points);
      p.index = pipes.length; p.owner = owner || null; p.count = 0;
      p.a = vert(points[0]); p.b = vert(points[points.length - 1]);
      p.a.edges.push({ pipe: p, to: p.b, dir: 1 });
      p.b.edges.push({ pipe: p, to: p.a, dir: -1 });
      pipes.push(p);
      return p;
    }
    const chain = (values, make) => { for (let i = 1; i < values.length; i++) pipe([make(values[i - 1]), make(values[i])]); };
    const sorted = values => Array.from(new Set(values)).sort((a, b) => a - b);

    // outside the boundary: where requests come from
    [-4.5, 0, 4.5].forEach((z, i) => node('in' + i, 'ingress', 'Internet', -18.5, z, [[-18.5, z]]));
    pipe([[-18.5, -4.5], [-14.5, -4.5], [-14.5, 0]]);
    pipe([[-18.5, 0], [-14.5, 0]]);
    pipe([[-18.5, 4.5], [-14.5, 4.5], [-14.5, 0]]);

    // edge: firewall, then the load balancer and its distribution header
    node('waf', 'waf', 'Firewall', -12, 0, [[-12.8, 0], [-11.2, 0]]);
    node('lb', 'lb', 'Load balancer', -8.5, 0, [[-9.5, 0], [-7.5, 0]]);
    pipe([[-14.5, 0], [-12.8, 0]]);
    pipe([[-11.2, 0], [-9.5, 0]]);
    pipe([[-7.5, 0], [-6, 0]]);
    chain(sorted(API_Z.concat(0)), z => [-6, z]);

    // application tier: eight pre-plumbed replica slots
    API_Z.forEach((z, k) => {
      node('api' + k, 'api', 'api-' + (k + 1), -3.5, z, [[-4.35, z], [-2.65, z]], { state: 'off', cap: 0, slot: k });
      pipe([[-6, z], [-4.35, z]], 'api' + k);
      pipe([[-2.65, z], [-0.5, z]], 'api' + k);
    });

    // service mesh trunk and the services on it
    chain(sorted(API_Z.concat(SERVICES.map(s => s[2]))), z => [-0.5, z]);
    SERVICES.forEach(([id, name, z]) => {
      node(id, 'svc', name, 2.5, z, [[1.8, z], [3.2, z]], { cap: 6 });
      pipe([[-0.5, z], [1.8, z]]);
      pipe([[3.2, z], [5.5, z]]);
    });

    // data trunk, stores, replication
    chain(sorted(SERVICES.map(s => s[2]).concat(STORES.map(s => s[3]))), z => [5.5, z]);
    STORES.forEach(([id, kind, name, z]) => {
      const ports = [[7.55, z]];
      if (kind !== 'cache') ports.push([9.4, z]);
      if (kind === 'primary') ports.push([8.5, 6.95]);
      node(id, kind, name, 8.5, z, ports, { cap: kind === 'primary' ? 3 : kind === 'replica' ? 4 : 8 });
      pipe([[5.5, z], [7.55, z]]);
    });
    pipe([[9.4, 6], [10.6, 6], [10.6, 3]]);
    pipe([[10.6, 3], [9.4, 3]]);
    pipe([[10.6, 3], [10.6, 0], [9.4, 0]]);

    // async lane: queue, workers, and the way out to the model provider
    node('queue', 'queue', 'Job queue', 7.6, 9.2, [[6.1, 9.2], [9.1, 9.2]]);
    pipe([[5.5, 6], [5.5, 9.2], [6.1, 9.2]]);
    pipe([[8.5, 6.95], [8.5, 7.6]]);
    chain([8.5].concat(WORKER_X), x => [x, 7.6]);
    pipe([[9.1, 9.2], [10, 9.2], [10, 10.8], [WORKER_X[0], 10.8]]);
    chain(WORKER_X, x => [x, 10.8]);
    WORKER_X.forEach((x, j) => {
      node('worker' + j, 'worker', 'worker-' + (j + 1), x, 9.2, [[x, 8.65], [x, 9.75]], { state: 'off', cap: 0, slot: j });
      pipe([[x, 8.65], [x, 7.6]], 'worker' + j);
      pipe([[x, 10.8], [x, 9.75]], 'worker' + j);
    });
    node('llm', 'external', 'Model API', 20.2, 7.6, [[19.4, 7.6]]);
    pipe([[WORKER_X[3], 7.6], [19.4, 7.6]]);

    /* Shortest path over the pipe graph. A port is a dead end unless it is the destination,
       so no route passes through another component. */
    const routes = {};
    function route(from, to) {
      const k = from + '>' + to;
      if (routes[k]) return routes[k];
      const dist = {}, prev = {}, open = [];
      nodes[from].ports.forEach(p => { dist[key(p)] = 0; open.push(vert(p)); });
      let end = null;
      while (open.length) {
        open.sort((a, b) => dist[a.key] - dist[b.key]);
        const v = open.shift();
        if (v.node === to) { end = v; break; }
        if (v.node && v.node !== from) continue;
        for (const e of v.edges) {
          const d = dist[v.key] + e.pipe.len;
          if (dist[e.to.key] === undefined || d < dist[e.to.key]) {
            dist[e.to.key] = d; prev[e.to.key] = { v, e };
            if (open.indexOf(e.to) < 0) open.push(e.to);
          }
        }
      }
      if (!end) throw new Error('no route ' + k);
      const legs = [];
      let len = 0;
      for (let cur = end; prev[cur.key]; cur = prev[cur.key].v) {
        legs.unshift({ pipe: prev[cur.key].e.pipe, dir: prev[cur.key].e.dir });
        len += prev[cur.key].e.pipe.len;
      }
      return (routes[k] = { legs, len });
    }
    return { nodes, list, pipes, verts, route };
  }

  function create(options) {
    const cfg = Object.assign({}, DEFAULTS, options);
    const rnd = mulberry32(cfg.seed);
    const topo = createTopology(), nodes = topo.nodes;
    const apis = API_ORDER.map(k => nodes['api' + k]);
    const workers = WORKER_X.map((_, j) => nodes['worker' + j]);
    const pools = {
      api: { name: 'api', label: 'API replica', members: apis, conf: cfg.api, util: 0, hot: 0, cold: 0, cool: 0 },
      worker: { name: 'worker', label: 'worker', members: workers, conf: cfg.worker, util: 0, hot: 0, cold: 0, cool: 0 }
    };
    for (const name in pools) {                            // the minimum of each pool is already up
      for (let i = 0; i < pools[name].conf.min; i++) {
        const n = pools[name].members[i];
        n.state = 'healthy'; n.cap = pools[name].conf.cap; n.lbHealthy = true; n.gen = 1;
      }
    }
    const tokens = [], spare = [], timers = [], events = [];
    const count = { arrived: 0, ok: 0, errors: 0, lost: 0, blocked: 0, live: 0, lookups: 0, hits: 0, published: 0, jobsDone: 0, jobsLost: 0 };
    const lat = new Float32Array(240), sortBuf = new Float32Array(240);
    let latN = 0, latI = 0, now = 0, paused = false, nextId = 1;
    let owed = 0, gap = 1, rps = 0, recentOk = 0, recentErr = 0, rr = 0, spikeFrom = -1e9;

    const jitter = s => s * (0.75 + rnd() * 0.5);
    const after = (delay, fn, a, b) => { timers.push({ t: now + delay, fn, a, b }); };
    const emit = (type, id, data) => { if (events.length < 400) events.push({ type, id, data, t: now }); };
    const log = (source, text) => emit('log', source, text);

    /* ---- moving things -------------------------------------------------- */
    function launch(kind, from, to, payload, done) {
      const r = topo.route(from, to), t = spare.pop() || {};
      t.kind = kind; t.route = r; t.leg = 0; t.s = 0; t.from = from; t.to = to;
      t.speed = kind === EVT ? cfg.eventSpeed : cfg.speed;
      t.payload = payload; t.done = done;
      r.legs[0].pipe.count++;
      tokens.push(t);
    }
    function moveTokens(dt) {
      for (let i = tokens.length - 1; i >= 0; i--) {
        const t = tokens[i], legs = t.route.legs;
        t.s += t.speed * dt;
        while (t.leg < legs.length && t.s >= legs[t.leg].pipe.len) {
          t.s -= legs[t.leg].pipe.len; legs[t.leg].pipe.count--; t.leg++;
          if (t.leg < legs.length) legs[t.leg].pipe.count++;
        }
        if (t.leg >= legs.length) {
          tokens[i] = tokens[tokens.length - 1]; tokens.pop();
          const done = t.done, payload = t.payload, to = t.to, from = t.from;
          t.done = t.payload = t.route = null; spare.push(t);
          if (done) done(payload, to, from);
        }
      }
    }
    function runTimers() {
      for (let i = 0; i < timers.length;) {
        const tm = timers[i];
        if (tm.t <= now) { timers[i] = timers[timers.length - 1]; timers.pop(); tm.fn(tm.a, tm.b); } else i++;
      }
    }

    /* ---- remote calls: every hop pushes a return address ----------------- */
    const call = (req, from, to) => { req.stack.push(from); launch(REQ, from, to, req, onCall); };
    const ret = (req, from) => { launch(req.status >= 500 ? ERR : RES, from, req.stack.pop(), req, onBack); };
    function onCall(req, at, from) { handlers[nodes[at].kind].call(req, nodes[at], from); }
    function onBack(req, at, from) { handlers[nodes[at].kind].back(req, nodes[at], from); }

    /* A station with `cap` servers and a FIFO queue. */
    function work(n, seconds, fn, a) {
      if (n.active < n.cap) { n.active++; after(jitter(seconds), finish, n, { fn, a }); }
      else n.queue.push({ s: seconds, fn, a });
    }
    function finish(n, job) {
      n.active--; n.pulse = 1;
      job.fn(job.a, n);
      if (n.queue.length && n.active < n.cap) { const next = n.queue.shift(); n.active++; after(jitter(next.s), finish, n, next); }
    }

    function complete(req) {
      count.live--;
      lat[latI] = now - req.t0; latI = (latI + 1) % lat.length; latN = Math.min(lat.length, latN + 1);
      if (req.status >= 500) { count.errors++; recentErr++; } else { count.ok++; recentOk++; }
    }
    function lose(req, n) { count.live--; count.lost++; recentErr++; emit('burst', n.id, ERR); }

    /* ---- application replicas hold a slot until the answer leaves -------- */
    function startApi(req, n) { after(jitter(0.1), forward, req, n); }
    function forward(req, n) {
      if (n.gen !== req.gen) return lose(req, n);
      call(req, n.id, req.kind === 'login' ? 'auth' : req.kind === 'order' ? 'orders' : req.kind === 'ask' ? 'chat' : 'catalog');
    }
    function leaveApi(req, n) {
      if (n.gen !== req.gen) return lose(req, n);
      n.active--; n.pulse = 1;
      ret(req, n.id);
      while (n.queue.length && n.active < n.cap) { const next = n.queue.shift(); n.active++; startApi(next, n); }
      if (n.state === 'draining' && n.active === 0 && n.inbound === 0) stop(n);
    }
    function pickApi() {
      let best = null, load = 1e9;
      for (let i = 0; i < apis.length; i++) {
        const n = apis[(i + rr) % apis.length], l = n.active + n.queue.length + n.inbound;
        if (n.lbHealthy && l < load) { best = n; load = l; }
      }
      rr = (rr + 1) % apis.length;
      return best;
    }

    /* ---- async lane ------------------------------------------------------ */
    function publish(from, type) {
      count.published++;
      launch(EVT, from, 'queue', { type, stack: [], status: 200, gen: 0 }, enqueue);
    }
    function enqueue(msg) { nodes.queue.queue.push(msg); nodes.queue.pulse = 1; pumpQueue(); }
    function pumpQueue() {
      const q = nodes.queue.queue;
      while (q.length) {
        let w = null;
        for (const n of workers) if (n.state === 'healthy' && n.active < n.cap && (!w || n.active < w.active)) w = n;
        if (!w) return;
        const msg = q.shift();
        w.active++; msg.gen = w.gen;
        launch(EVT, 'queue', w.id, msg, takeJob);
      }
    }
    function takeJob(msg, at) {
      const w = nodes[at];
      if (msg.type === 'job') call(msg, w.id, 'llm'); else after(jitter(0.4), writeResult, msg, w);
    }
    function writeResult(msg, w) { call(msg, w.id, 'pg'); }
    function replicated(_, at) { nodes[at].pulse = 1; }

    const handlers = {
      ingress: { back: complete },
      waf: {
        call(req, n) {
          work(n, 0.1, () => {
            if (req.kind !== 'bad') return call(req, n.id, 'lb');
            count.live--; count.blocked++; emit('burst', n.id, ERR);
            if (count.blocked % 25 === 0) log('firewall', count.blocked + ' malicious requests blocked so far');
          });
        },
        back(req, n) { ret(req, n.id); }
      },
      lb: {
        call(req, n) {
          const target = pickApi();
          n.pulse = 1;
          if (!target) { req.status = 503; return ret(req, n.id); }
          n.aim = target.id; target.inbound++;
          call(req, n.id, target.id);
        },
        back(req, n) { ret(req, n.id); }
      },
      api: {
        call(req, n) {
          n.inbound--; req.gen = n.gen;
          if (n.state !== 'healthy' && n.state !== 'draining') { req.status = 502; return ret(req, n.id); }
          if (n.active < n.cap) { n.active++; startApi(req, n); }
          else if (n.queue.length < cfg.api.queue) n.queue.push(req);
          else { req.status = 503; ret(req, n.id); }
        },
        back(req, n) { after(jitter(0.05), leaveApi, req, n); }
      },
      svc: {
        call(req, n) {
          work(n, 0.12, () => {
            if (n.id === 'chat') { publish(n.id, 'job'); return ret(req, n.id); }   // the turn is queued; answer 202 now
            call(req, n.id, n.id === 'orders' ? 'pg' : 'cache');
          });
        },
        back(req, n, from) {
          if (n.id === 'catalog' && from === 'cache' && !req.hit) return call(req, n.id, rnd() < 0.5 ? 'pgr1' : 'pgr2');
          if (n.id === 'orders') publish(n.id, 'order');
          ret(req, n.id);
        }
      },
      cache: {
        call(req, n) {
          work(n, 0.03, () => {
            req.hit = req.kind !== 'browse' || rnd() < cfg.cacheHit;
            if (req.kind === 'browse') { count.lookups++; if (req.hit) count.hits++; }
            ret(req, n.id);
          });
        }
      },
      replica: { call(req, n) { work(n, 0.18, () => ret(req, n.id)); } },
      primary: {
        call(req, n) {
          work(n, 0.22, () => {
            launch(EVT, 'pg', 'pgr1', null, replicated); launch(EVT, 'pg', 'pgr2', null, replicated);
            ret(req, n.id);
          });
        }
      },
      external: {
        call(req, n) { n.active++; after(1.1 + rnd() * 0.9, () => { n.active--; n.pulse = 1; ret(req, n.id); }); }
      },
      worker: {
        back(msg, n, from) {
          if (from === 'llm') return call(msg, n.id, 'pg');                         // store the model's reply
          n.active--; n.pulse = 1; count.jobsDone++;
          if (n.state === 'draining' && n.active === 0) stop(n);
          pumpQueue();
        }
      }
    };

    /* ---- pools: start, drain, stop, fail --------------------------------- */
    const running = (pool, state) => pool.members.reduce((c, n) => c + (n.state === state ? 1 : 0), 0);
    function start(pool) {
      const n = pool.members.find(m => m.state === 'off');
      if (!n) return null;
      n.state = 'booting'; n.gen++; n.cap = pool.conf.cap; n.active = 0; n.queue.length = 0;
      const gen = n.gen;
      emit('state', n.id, 'booting');
      after(pool.conf.boot, () => {
        if (n.gen !== gen || n.state !== 'booting') return;
        n.state = 'healthy'; n.lbHealthy = true; emit('state', n.id, 'healthy');
        if (pool === pools.worker) pumpQueue();
      });
      return n;
    }
    function drain(pool) {
      for (let i = pool.members.length - 1; i >= 0; i--) {
        const n = pool.members[i];
        if (n.state !== 'healthy') continue;
        n.state = 'draining'; n.lbHealthy = false; emit('state', n.id, 'draining');
        log('autoscaler', 'Load is low, draining ' + n.name);
        if (n.active === 0 && n.inbound === 0) stop(n);
        return n;
      }
      return null;
    }
    function stop(n) { n.state = 'off'; n.gen++; n.cap = 0; n.active = 0; n.lbHealthy = false; emit('state', n.id, 'off'); }
    function kill() {
      const alive = apis.filter(n => n.state === 'healthy');
      if (!alive.length) return null;
      const n = alive[Math.floor(rnd() * alive.length)];
      n.state = 'dead'; n.gen++;
      n.queue.forEach(req => lose(req, n));
      n.queue.length = 0; n.active = 0;
      emit('state', n.id, 'dead'); emit('burst', n.id, ERR);
      log('chaos', n.name + ' terminated');
      after(cfg.healthCheck, () => {
        if (n.state !== 'dead') return;
        n.lbHealthy = false;
        log('load balancer', n.name + ' failed its health check and left the rotation');
      });
      after(2.6, () => { if (n.state === 'dead') { n.state = 'off'; n.cap = 0; n.lbHealthy = false; emit('state', n.id, 'off'); } });
      return n.id;
    }

    function autoscale(dt) {
      const k = 1 - Math.exp(-dt / 0.6), backlog = nodes.queue.queue.length;
      for (const name in pools) {
        const pool = pools[name], conf = pool.conf, isApi = pool === pools.api;
        const healthy = running(pool, 'healthy'), booting = running(pool, 'booting');
        let load;
        if (isApi) {
          let busy = 0;
          for (const n of pool.members) if (n.state === 'healthy') busy += n.active + n.queue.length;
          load = healthy ? busy / (healthy * conf.cap) : 1;
        } else {
          load = backlog / (Math.max(1, healthy) * conf.lagPer);
        }
        pool.util += (load - pool.util) * k;
        pool.cool -= dt;
        if (healthy + booting < conf.min) {
          const n = start(pool);
          if (n) log('autoscaler', 'Below the minimum, starting ' + n.name);
          continue;
        }
        const high = pool.util > conf.out, low = pool.util < conf.in && (isApi || backlog === 0);
        pool.hot = high ? pool.hot + dt : 0;
        pool.cold = low ? pool.cold + dt : 0;
        if (pool.hot >= conf.outFor && pool.cool <= 0 && healthy + booting < conf.max) {
          // target tracking: enough replicas to bring the load back to the target
          // replicas still booting count, so a sustained signal does not overshoot
          const want = Math.min(conf.max, Math.ceil(healthy * Math.min(pool.util, 1.5) / conf.target)), started = [];
          for (let i = healthy + booting; i < want; i++) { const n = start(pool); if (n) started.push(n.name); }
          if (started.length) {
            const why = isApi ? 'Load at ' + Math.round(pool.util * 100) + '%' : 'Backlog of ' + backlog + ' jobs';
            log('autoscaler', why + ', starting ' + (started.length > 1 ? started.length + ' ' + pool.label + 's' : started[0]));
            pool.cool = conf.cooldown;
          }
          pool.hot = 0;
        } else if (pool.cold >= conf.inFor && pool.cool <= 0 && healthy > conf.min && booting === 0) {
          drain(pool);
          pool.cool = conf.cooldown; pool.cold = conf.inFor * 0.6;
        }
      }
    }

    /* ---- arrivals -------------------------------------------------------- */
    const bump = u => (u < 0.3 ? u / 0.3 : u > 0.7 ? Math.max(0, (1 - u) / 0.3) : 1);
    function offered() {
      let r = cfg.baseRate + cfg.baseSwing * Math.sin(now * 2 * Math.PI / cfg.basePeriod);
      const w = (now - cfg.waveFirst) % cfg.waveEvery;
      if (now >= cfg.waveFirst && w < cfg.waveLength) r += cfg.waveRate * bump(w / cfg.waveLength);
      if (now - spikeFrom < cfg.spikeLength) r += cfg.spikeRate * bump((now - spikeFrom) / cfg.spikeLength);
      return Math.max(0, r);
    }
    function arrive() {
      let kind = 'bad';
      if (rnd() >= cfg.badShare) {
        const u = rnd(), m = cfg.mix;
        kind = u < m.browse ? 'browse' : u < m.browse + m.login ? 'login' : u < m.browse + m.login + m.order ? 'order' : 'ask';
      }
      count.arrived++; count.live++;
      call({ id: nextId++, kind, t0: now, stack: [], status: 200, hit: false, gen: 0 }, 'in' + Math.floor(rnd() * 3), 'waf');
    }
    function arrivals(dt) {
      let n = 0;
      owed += offered() * dt;
      while (owed >= gap) { owed -= gap; gap = -Math.log(1 - rnd()); arrive(); n++; }
      rps += (n / dt - rps) * (1 - Math.exp(-dt / 1.5));
    }

    function step(dt) {
      if (paused) return;
      now += dt;
      arrivals(dt);
      runTimers();
      moveTokens(dt);
      runTimers();
      autoscale(dt);
      const fade = Math.exp(-dt * 5), slow = Math.exp(-dt / 10), k = 1 - Math.exp(-dt * 4);
      recentOk *= slow; recentErr *= slow;
      for (const n of topo.list) {
        n.pulse *= fade;
        const cap = n.kind === 'api' || n.kind === 'worker' ? n.cap : Math.min(n.cap, 8);
        n.load += ((cap ? Math.min(1, n.active / cap) : 0) - n.load) * k;
      }
    }

    function percentile(q) {
      if (!latN) return 0;
      const view = sortBuf.subarray(0, latN);
      view.set(lat.subarray(0, latN)); view.sort();
      return view[Math.min(latN - 1, Math.floor(q * latN))] * cfg.msPerSecond;
    }
    function metrics() {
      return {
        t: now, rps, offered: offered(), p50: percentile(0.5), p95: percentile(0.95),
        api: running(pools.api, 'healthy'), apiBooting: running(pools.api, 'booting'), apiMax: cfg.api.max, apiLoad: pools.api.util,
        workers: running(pools.worker, 'healthy'), workersMax: cfg.worker.max,
        queue: nodes.queue.queue.length, blocked: count.blocked, failed: count.errors + count.lost,
        errorRate: recentOk + recentErr > 0.5 ? recentErr / (recentOk + recentErr) : 0,
        hitRate: count.lookups ? count.hits / count.lookups : 0,
        tokens: tokens.length
      };
    }

    /* Position of a token: arc-length lookup on its pipe, moved to the right-hand lane. */
    function place(t, out) {
      const leg = t.route.legs[t.leg], p = leg.pipe, cum = p.cum, pts = p.pts;
      const d = leg.dir > 0 ? t.s : p.len - t.s;
      let lo = 0, hi = p.n - 1;
      while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (cum[mid] <= d) lo = mid; else hi = mid; }
      const span = cum[hi] - cum[lo] || 1, u = Math.min(1, Math.max(0, (d - cum[lo]) / span));
      const ax = pts[lo * 3], az = pts[lo * 3 + 2], bx = pts[hi * 3], bz = pts[hi * 3 + 2];
      const tx = (bx - ax) / span * leg.dir, tz = (bz - az) / span * leg.dir;
      out.x = ax + (bx - ax) * u - tz * 0.085; out.y = PIPE_Y; out.z = az + (bz - az) * u + tx * 0.085;
      out.tx = tx; out.tz = tz;
      return out;
    }

    return {
      cfg, nodes, list: topo.list, pipes: topo.pipes, verts: topo.verts, tokens, count, pools,
      step, metrics, place, kill,
      spike() { spikeFrom = now; log('traffic', 'Spike: ' + cfg.spikeRate + ' extra requests per second for ' + cfg.spikeLength + ' s'); },
      takeEvents(fn) { for (let i = 0; i < events.length; i++) fn(events[i]); events.length = 0; },
      warm(seconds) { for (let i = 0, n = Math.round(seconds * 30); i < n; i++) step(1 / 30); },
      get time() { return now; },
      get paused() { return paused; },
      set paused(v) { paused = !!v; }
    };
  }

  const api = { create, DEFAULTS, SIZE, PIPE_Y, API_Z, WORKER_X, KIND: { REQ, RES, ERR, EVT } };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.SystemSim = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
