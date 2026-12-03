/* app.js: page behaviour. Without it the page is still a complete static document. */
(function () {
  'use strict';

  const $ = (s, r) => (r || document).querySelector(s);
  const $$ = (s, r) => Array.from((r || document).querySelectorAll(s));
  const root = document.documentElement;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const wide = matchMedia('(min-width: 60rem)');
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const header = $('#site-header');
  let lenis = null;

  const live = $('#announce');
  function announce(text) {                                // clear first so a repeated message is read again
    live.textContent = '';
    setTimeout(() => { live.textContent = text; }, 30);
  }

  /* ---- navigation ------------------------------------------------------- */
  function nav() {
    const toggle = $('.nav-toggle'), menu = $('#site-nav');
    const setOpen = open => { toggle.setAttribute('aria-expanded', String(open)); menu.toggleAttribute('data-open', open); };
    toggle.addEventListener('click', () => setOpen(toggle.getAttribute('aria-expanded') !== 'true'));
    document.addEventListener('keydown', e => {
      if (e.key === 'Escape' && toggle.getAttribute('aria-expanded') === 'true') { setOpen(false); toggle.focus(); }
    });
    const solid = () => header.classList.toggle('is-solid', window.scrollY > 16);
    addEventListener('scroll', solid, { passive: true });
    solid();

    document.addEventListener('click', e => {                // in-page links: scroll, then move focus with it
      const a = e.target.closest('a[href^="#"]');
      const target = a && document.getElementById(a.getAttribute('href').slice(1));
      if (!target) return;
      e.preventDefault();
      setOpen(false);
      const y = target.id === 'top' ? 0 : target.getBoundingClientRect().top + window.scrollY - header.offsetHeight + 1;
      if (lenis) lenis.scrollTo(y); else window.scrollTo({ top: y, behavior: reduced ? 'auto' : 'smooth' });
      history.pushState(null, '', '#' + target.id);
      target.setAttribute('tabindex', '-1');
      target.focus({ preventScroll: true });
    });
  }

  /* ---- contact ---------------------------------------------------------- */
  function copyEmail() {
    const button = $('#copy-email'), email = $('#email'), idle = button.textContent;
    button.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(email.textContent.trim());
        button.textContent = 'Copied';
        announce('Email address copied');
      } catch (err) {                                        // no clipboard permission: select it for a manual copy
        getSelection().selectAllChildren(email);
        button.textContent = 'Selected, now copy it';
      }
      setTimeout(() => { button.textContent = idle; }, 2200);
    });
  }

  /* ---- registry filter -------------------------------------------------- */
  function registry() {
    const chips = $$('.chip'), rows = $$('#registry tbody tr'), count = $('#registry-count');
    chips.forEach(chip => chip.addEventListener('click', () => {
      const area = chip.dataset.area;
      let shown = 0;
      rows.forEach(row => { row.hidden = area !== 'all' && row.dataset.area !== area; if (!row.hidden) shown++; });
      chips.forEach(c => c.setAttribute('aria-pressed', String(c === chip)));
      count.textContent = area === 'all' ? 'Showing all ' + rows.length + ' projects' : 'Showing ' + shown + ' of ' + rows.length + ' projects';
    }));
  }

  /* ---- line charts: a crosshair that snaps to the epoch, one readout for every series */
  function charts() {
    $$('[data-chart]').forEach(frame => {
      const data = JSON.parse(frame.dataset.chart), n = data.x.length;
      const plot = $('.chart__plot', frame), cross = $('.chart__cross', frame), tip = $('.chart__tip', frame);
      let at = -1;
      function show(i) {
        i = clamp(i, 0, n - 1);
        if (i === at) return;
        at = i;
        const pct = i / (n - 1) * 100;
        tip.textContent = '';
        const head = document.createElement('p');
        head.textContent = data.xLabel + ' ' + data.x[i];
        tip.append(head);
        data.series.forEach((s, k) => {                      // values lead, the series name follows
          const row = document.createElement('p'), key = document.createElement('i'), value = document.createElement('b');
          key.className = 'chart__key' + (k ? ' chart__key--b' : '');
          value.textContent = s.values[i].toFixed(1) + '%';
          row.append(key, value, s.name);
          tip.append(row);
        });
        cross.style.left = tip.style.left = pct + '%';
        tip.dataset.side = pct > 55 ? 'left' : 'right';
        cross.hidden = tip.hidden = false;
      }
      function hide() { at = -1; cross.hidden = tip.hidden = true; }
      plot.addEventListener('pointermove', e => {
        const r = plot.getBoundingClientRect();
        show(Math.round((e.clientX - r.left) / r.width * (n - 1)));
      });
      plot.addEventListener('pointerleave', () => { if (document.activeElement !== frame) hide(); });
      frame.addEventListener('focus', () => show(at < 0 ? n - 1 : at));
      frame.addEventListener('blur', hide);
      frame.addEventListener('keydown', e => {
        if (e.key === 'ArrowLeft') show(at - 1);
        else if (e.key === 'ArrowRight') show(at + 1);
        else if (e.key === 'Home') show(0);
        else if (e.key === 'End') show(n - 1);
        else return;
        e.preventDefault();
      });
    });
  }

  /* ---- dog breed recognizer: the ONNX model runs here, the photo goes nowhere */
  const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
  function dogs() {
    const demo = $('#dogs-demo');
    if (!demo) return;
    const pick = $('#dogs-pick'), file = $('#dogs-file'), status = $('#dogs-status'), bar = $('#dogs-bar');
    const out = $('#dogs-out'), preview = $('#dogs-preview'), list = $('#dogs-results');
    const percent = share => share < 0.001 ? 'under 0.1%' : (share * 100).toFixed(1) + '%';
    const painted = () => new Promise(done => requestAnimationFrame(() => setTimeout(done)));
    const progress = share => { bar.style.transform = 'scaleX(' + share + ')'; };
    let loading = null;

    async function download(url) {                           // fetched by hand so the bar shows real bytes
      const response = await fetch(url);
      if (!response.ok) throw new TypeError('model not found');
      const total = +response.headers.get('Content-Length'), reader = response.body.getReader(), parts = [];
      let got = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        parts.push(value); got += value.length;
        const mb = (got / 1e6).toFixed(0);
        status.textContent = total ? 'Downloading the model, ' + mb + ' of ' + (total / 1e6).toFixed(0) + ' MB' : 'Downloading the model, ' + mb + ' MB';
        if (total) progress(Math.min(1, got / total) * 0.9);
      }
      const bytes = new Uint8Array(got);
      parts.reduce((at, part) => (bytes.set(part, at), at + part.length), 0);
      return bytes;
    }
    const load = () => loading || (loading = (async () => {
      const [ort, meta, bytes] = await Promise.all([import(ORT + 'ort.wasm.min.mjs'), fetch('assets/dogs/breeds.json').then(r => r.json()), download('assets/dogs/model.onnx')]);
      status.textContent = 'Starting the model';
      await painted();
      ort.env.wasm.wasmPaths = ORT;
      ort.env.wasm.numThreads = 1;                           // threads need cross-origin isolation, which a static host lacks
      const session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
      return { ort, meta, session };
    })().catch(err => { loading = null; throw err; }));

    async function pixels(blob, size) {                      // shorter side to `size`, centre crop: what the model was tested with
      const photo = await createImageBitmap(blob, { imageOrientation: 'from-image' });
      const side = Math.min(photo.width, photo.height), canvas = document.createElement('canvas');
      canvas.width = canvas.height = size;
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(photo, (photo.width - side) / 2, (photo.height - side) / 2, side, side, 0, 0, size, size);
      const rgba = ctx.getImageData(0, 0, size, size).data, n = size * size, chw = new Float32Array(3 * n);
      for (let i = 0; i < n; i++) { chw[i] = rgba[i * 4] / 255; chw[n + i] = rgba[i * 4 + 1] / 255; chw[2 * n + i] = rgba[i * 4 + 2] / 255; }
      return chw;
    }
    async function classify(blob) {
      const input = await pixels(blob, 224).catch(() => { throw new Error('not an image'); });
      const { ort, meta, session } = await load();
      progress(0.95);
      status.textContent = 'Reading the photo';
      await painted();
      const scores = (await session.run({ pixels: new ort.Tensor('float32', input, [1, 3, meta.input_size, meta.input_size]) })).probabilities.data;
      return Array.from(scores, (share, i) => ({ breed: meta.breeds[i], share })).sort((a, b) => b.share - a.share).slice(0, 5);
    }
    window.__dogs = classify;                                // handy in the console: await __dogs(blob)

    async function read(blob) {
      if (!blob || pick.disabled) return;
      pick.disabled = true;
      out.hidden = true;
      progress(0);
      URL.revokeObjectURL(preview.src);
      preview.src = URL.createObjectURL(blob);
      preview.hidden = false;
      demo.dataset.state = 'busy';
      status.textContent = loading ? 'Reading the photo' : 'Downloading the model';
      const started = performance.now();
      try {
        const top = await classify(blob);
        // a second photo takes a tenth of a second: hold the scan long enough to be seen
        await new Promise(done => setTimeout(done, reduced ? 0 : Math.max(0, 900 - (performance.now() - started))));
        $('#dogs-label').textContent = top[0].share < 0.5 ? 'Not sure. Best guess' : 'Most likely';
        $('#dogs-top').textContent = top[0].breed;
        $('#dogs-share').textContent = percent(top[0].share);
        list.textContent = '';
        top.forEach((row, i) => {
          const li = document.createElement('li'), name = document.createElement('span'), share = document.createElement('b'), meter = document.createElement('i');
          name.textContent = row.breed;
          share.textContent = percent(row.share);
          li.style.setProperty('--i', i);
          meter.style.setProperty('--share', (row.share * 100).toFixed(1) + '%');
          li.append(name, share, meter); list.append(li);
        });
        out.hidden = false;
        demo.dataset.state = 'done';
        status.textContent = 'Done: ' + top[0].breed + ', ' + percent(top[0].share) + '.';
      } catch (err) {
        if (err.message === 'not an image') preview.hidden = true;
        demo.dataset.state = preview.hidden ? 'idle' : 'error';
        status.textContent = err.message === 'not an image'
          ? 'The browser could not read that file as an image. Try a JPEG or PNG photo.'
          : 'The model could not be downloaded. Check the connection and choose the photo again.';
      }
      pick.disabled = false;
    }

    pick.addEventListener('click', () => file.click());
    file.addEventListener('change', () => {
      read(file.files[0]);
      file.value = '';                                       // choosing the same photo again still fires a change
    });
    ['dragenter', 'dragover'].forEach(type => pick.addEventListener(type, e => { e.preventDefault(); pick.dataset.over = ''; }));
    ['dragleave', 'drop'].forEach(type => pick.addEventListener(type, e => { e.preventDefault(); delete pick.dataset.over; }));
    pick.addEventListener('drop', e => read(e.dataTransfer.files[0]));
  }

  /* ---- motion: GSAP reveals and one smooth-scroll engine ---------------- */
  function motion() {
    const gsap = window.gsap, ScrollTrigger = window.ScrollTrigger;
    if (reduced || !gsap || !ScrollTrigger) { root.classList.remove('motion'); return; }
    gsap.registerPlugin(ScrollTrigger);
    window.__motion = true;

    if (window.Lenis) {
      lenis = new window.Lenis({ lerp: 0.12 });
      lenis.on('scroll', ScrollTrigger.update);
      gsap.ticker.add(time => lenis.raf(time * 1000));
      gsap.ticker.lagSmoothing(0);
    }

    // Headings rise word by word behind a mask. The words are a visual copy: the real text stays for assistive tech.
    $$('[data-split]').forEach(el => {
      const text = el.textContent.trim();
      el.textContent = '';
      const real = document.createElement('span'); real.className = 'sr-only'; real.textContent = text;
      const show = document.createElement('span'); show.setAttribute('aria-hidden', 'true');
      text.split(/\s+/).forEach((word, i) => {
        if (i) show.append(' ');
        const w = document.createElement('span'); w.className = 'w';
        const inner = document.createElement('span'); inner.className = 'w__i'; inner.textContent = word;
        w.append(inner); show.append(w);
      });
      el.append(real, show);
      gsap.set(el, { opacity: 1 });
      gsap.set($$('.w__i', el), { yPercent: 112 });
    });
    const rise = (el, delay) => gsap.to($$('.w__i', el), { yPercent: 0, duration: 0.9, ease: 'expo.out', stagger: 0.07, delay: delay || 0 });
    const fade = (els, delay) => gsap.fromTo(els, { opacity: 0, y: 12, filter: 'blur(4px)' },
      { opacity: 1, y: 0, filter: 'blur(0px)', duration: 0.3, ease: 'power1.out', stagger: 0.1, delay: delay || 0, clearProps: 'filter,transform' });

    // Hero: the claim first, the rest right behind it. Everything is readable within the first second.
    const hero = $('.hero');
    rise($('[data-split]', hero), 0.05);
    fade($$('[data-reveal]', hero), 0.2);

    $$('[data-split]').filter(el => !hero.contains(el)).forEach(el => {
      ScrollTrigger.create({ trigger: el, start: 'top 88%', once: true, onEnter: () => rise(el) });
    });
    ScrollTrigger.batch($$('[data-reveal]').filter(el => !hero.contains(el)), { start: 'top 90%', once: true, onEnter: batch => fade(batch) });

    // How I use AI: the rail fills with the scroll and each step lights up as the rail reaches it
    const flow = $('#ai-flow');
    if (flow) {
      gsap.to($('.flow__rail i', flow), { scaleY: 1, ease: 'none', scrollTrigger: { trigger: flow, start: 'top 60%', end: 'bottom 60%', scrub: 0.4 } });
      $$('.flow__step', flow).forEach(step => ScrollTrigger.create({ trigger: step, start: 'top 60%',     // stays lit once passed
        onEnter: () => step.classList.add('is-on'), onLeaveBack: () => step.classList.remove('is-on') }));
    }
    // Parallel worktrees: three tasks run at their own pace and each reports back when it is done
    const lanes = $('#ai-lanes');
    if (lanes) {
      ScrollTrigger.create({ trigger: lanes, start: 'top 70%', once: true, onEnter: () => {
        $$('.lane', lanes).forEach((lane, i) => {
          const time = [1.6, 2.4, 1.1][i] || 1.6;          // different speeds read as independent work
          gsap.to($('.lane__bar i', lane), { scaleX: 1, duration: time, ease: 'power2.out', delay: 0.2 + i * 0.08 });
          gsap.fromTo($('.lane__state', lane), { opacity: 0, y: 4 }, { opacity: 1, y: 0, duration: 0.3, ease: 'power2.out', delay: 0.2 + i * 0.08 + time });
        });
      } });
    }
  }

  /* ---- the system model -------------------------------------------------- */
  const INFO = {
    waf: ['Every request meets the firewall first. About one in twelve is malicious and is dropped here, before it can cost anything downstream.'],
    lb: ['Sends each request to the healthy replica with the fewest open connections. A replica that fails its health check leaves the rotation within a second.'],
    api: ['A stateless API replica. It holds one of its ten slots per request until every call behind it has answered, which is why the pool has to grow with the load.', 'FastAPI in my own projects; Node.js and .NET in my work at HoneyJar and Inzol Consulting.'],
    worker: ['Pulls a job from the queue, calls the model provider and stores the result. A slow model costs a worker a few seconds, never a user request.', 'An Arq worker in World Cup AI Scout; background jobs at HoneyJar.'],
    auth: ['Checks the session on a login. It reads from the cache and stays off the databases on the hot path.'],
    catalog: ['Serves the reads. Four in five are answered by the cache; the rest go to a read replica.'],
    orders: ['Takes the writes. Each order goes to the primary database, then an event is published so the follow-up work happens in the background.'],
    chat: ['Accepts a chat turn, puts a job on the queue and answers at once. The model call happens later, in a worker.'],
    cache: ['Keeps hot reads in memory so that most requests never reach a database.', 'Redis, in both of my projects and at HoneyJar.'],
    replica: ['A read-only copy of the primary. It serves the reads the cache misses and receives every change through replication.'],
    primary: ['The one place writes go. After each write it ships the change to both replicas.', 'PostgreSQL, in both of my projects and at HoneyJar.'],
    queue: ['Holds jobs until a worker is free. Its depth is the signal that scales the worker pool.', 'A Redis queue consumed by Arq in World Cup AI Scout.'],
    external: ['Someone else’s system, outside the boundary, and the slowest hop on the board at one to two seconds per call.', 'OpenRouter in World Cup AI Scout. At HoneyJar it was the Anthropic API, where I built prompt caching to cut repeated context.']
  };

  async function system() {
    const hero = $('.hero'), stage = $('#stage'), canvas = $('#system'), consoleEl = $('#console');
    if (!window.SystemSim || !window.SystemScene) { hero.classList.add('is-static'); return; }

    const sim = window.SystemSim.create({ seed: (Date.now() % 100000) + 1 });
    const history = [], startLog = [];
    for (let i = 0; i < 63; i++) { sim.warm(2 / 3); history.push(sim.metrics().rps); }   // arrive in the middle of a wave
    sim.takeEvents(e => { if (e.type === 'log') startLog.push(e); });
    if (reduced) sim.paused = true;                          // a still frame until the visitor asks for motion

    const el = { rps: $('#m-rps'), p95: $('#m-p95'), api: $('#m-api'), workers: $('#m-workers'), queue: $('#m-queue'), blocked: $('#m-blocked'), failed: $('#m-failed') };
    const cells = $$('#slots i'), log = $('#log');
    const sparkLine = $('#spark polyline'), sparkDot = $('#spark circle');
    const labels = $$('#labels [data-node]').map(node => ({ el: node, ids: node.dataset.node.split(' '), stat: $('.sys-label__stat', node) }));
    const labelFor = id => labels.find(l => l.ids.includes(id));
    let active = null, view = null;

    const put = (node, value) => { value = String(value); if (node.textContent !== value) node.textContent = value; };
    function statFor(id) {
      const n = sim.nodes[id], m = sim.metrics();
      switch (n.kind) {
        case 'waf': return sim.count.blocked + ' blocked so far';
        case 'lb': return m.api + ' healthy targets';
        case 'api': case 'worker': return n.name + ': ' + n.active + ' of ' + n.cap + ' busy' + (n.queue.length ? ', ' + n.queue.length + ' waiting' : '');
        case 'cache': return Math.round(m.hitRate * 100) + '% of reads hit';
        case 'queue': return n.queue.length + ' jobs waiting';
        case 'external': return n.active + ' calls open';
        default: return n.active + ' in flight';
      }
    }
    function facts(n) {
      const m = sim.metrics();
      if (n.slot >= 0) return [['State', n.state], ['Busy', n.active + ' of ' + n.cap], ['Waiting', n.queue.length]];
      if (n.kind === 'waf') return [['Blocked so far', sim.count.blocked]];
      if (n.kind === 'lb') return [['Healthy targets', m.api], ['Policy', 'Least connections']];
      if (n.kind === 'cache') return [['Hit rate', Math.round(m.hitRate * 100) + '%'], ['Lookups', sim.count.lookups]];
      if (n.kind === 'queue') return [['Jobs waiting', n.queue.length], ['Published', sim.count.published]];
      if (n.kind === 'external') return [['Calls open', n.active]];
      return [['In flight', n.active], ['Waiting', n.queue.length]];
    }
    function drawSpark() {
      const max = Math.max(16, Math.max.apply(null, history)), n = history.length;
      const pts = history.map((v, i) => ((90 - n + i) / 89 * 68 + 2).toFixed(1) + ',' + (20 - v / max * 18).toFixed(1));
      sparkLine.setAttribute('points', pts.join(' '));
      const lastPoint = pts[n - 1].split(',');
      sparkDot.setAttribute('cx', lastPoint[0]); sparkDot.setAttribute('cy', lastPoint[1]);
    }
    function readings() {
      const m = sim.metrics();
      put(el.rps, m.rps.toFixed(1)); put(el.p95, Math.round(m.p95)); put(el.api, m.api); put(el.workers, m.workers);
      put(el.queue, m.queue); put(el.blocked, m.blocked); put(el.failed, m.failed);
      for (let k = 0; k < cells.length; k++) cells[k].dataset.s = sim.nodes['api' + k].state;
      if (active) put(active.stat, statFor(active.id));
    }
    function onLog(e) {
      const t = Math.floor(e.t), li = document.createElement('li'), when = document.createElement('span'), what = document.createElement('span'), who = document.createElement('b');
      when.textContent = String(Math.floor(t / 60)).padStart(2, '0') + ':' + String(t % 60).padStart(2, '0');
      who.textContent = e.id; what.append(who, ' ' + e.data);
      li.append(when, what); log.prepend(li);
      while (log.children.length > 4) log.lastChild.remove();
    }
    let tick = 0, sample = 0;
    function onFrame(dt) {
      if (!view || sim.paused || view.inspecting) return;    // the first frame is drawn before mount() returns
      tick += dt; sample += dt;
      if (tick >= 0.2) { tick = 0; readings(); }
      if (sample >= 2 / 3) { sample = 0; history.push(sim.metrics().rps); if (history.length > 90) history.shift(); drawSpark(); }
    }
    function onHover(id) {
      if (active) active.el.classList.remove('is-active');
      const l = id && labelFor(id);
      active = l && l.stat ? { el: l.el, stat: l.stat, id } : null;
      if (active) { active.el.classList.add('is-active'); put(active.stat, statFor(id)); }
    }

    /* inspect: the component is in the hand, everything else steps back */
    const panel = $('#inspect'), close = $('#inspect-close');
    const backdrop = [header, $('#hero-copy'), $('#controls'), consoleEl, $('#labels'), $('.site-footer')].concat($$('main > :not(.hero)'));
    let opener = null;
    function onLift(id, from) {
      const n = sim.nodes[id], info = INFO[n.kind === 'svc' ? id : n.kind], list = $('#inspect-stats'), real = $('#inspect-real');
      opener = from || (labelFor(id) || {}).el || null;
      $('#inspect-title').textContent = n.name;
      $('#inspect-body').textContent = info[0];
      real.textContent = info[1] || ''; real.hidden = !info[1];
      list.textContent = '';
      facts(n).forEach(pair => {
        const row = document.createElement('div'), dt = document.createElement('dt'), dd = document.createElement('dd');
        dt.textContent = pair[0]; dd.textContent = pair[1]; row.append(dt, dd); list.append(row);
      });
      panel.hidden = false;
      hero.classList.add('is-inspecting');
      backdrop.forEach(node => { node.inert = true; });
      if (lenis) lenis.stop();
      if (!wide.matches) window.scrollTo({ top: stage.getBoundingClientRect().top + window.scrollY - header.offsetHeight, behavior: reduced ? 'auto' : 'smooth' });
      close.focus({ preventScroll: true });
      announce(n.name + ' lifted. Drag or use the arrow keys to turn it. Escape puts it back.');
    }
    function onPut(id) {
      panel.hidden = true;
      hero.classList.remove('is-inspecting');
      backdrop.forEach(node => { node.inert = false; });
      if (lenis) lenis.start();
      if (opener && opener.isConnected && opener.offsetParent) opener.focus({ preventScroll: true });
      announce(sim.nodes[id].name + ' is back on the table.');
    }
    close.addEventListener('click', () => view.putBack());
    panel.addEventListener('keydown', e => { if (e.key === 'Tab') e.preventDefault(); });   // one control: focus stays on it

    hero.classList.add('is-live');                           // the console is measured for the framing below
    view = await window.SystemScene.mount({
      canvas, stage, sim, reduced, labels: $('#labels'),
      frame(W, H) {
        if (!wide.matches) return { wide: false, left: 12, right: 12, top: 12, bottom: 12, ax: 0.5, ay: 0.5, hand: [0, 0.12], band: H * 0.72 };
        return { wide: true, left: W * 0.27, right: 24, top: header.offsetHeight + 30, bottom: consoleEl.offsetHeight + 26, ax: 1, ay: 0.42, hand: [0.24, 0.12], band: H * 0.58 };
      },
      onHover, onLift, onPut, onLog, onFrame,
      onLost() { stage.classList.remove('is-live'); hero.classList.remove('is-live'); hero.classList.add('is-static'); }
    });
    if (!view) { hero.classList.remove('is-live'); hero.classList.add('is-static'); return; }
    window.__system = view;                                  // handy in the console: __system.sim.spike()

    startLog.slice(-3).forEach(onLog);
    readings(); drawSpark();
    stage.classList.add('is-live');

    labels.forEach(l => {
      if (l.el.tagName !== 'BUTTON') return;
      const on = () => view.setHover(view.firstUp(l.ids)), off = () => view.setHover(null);
      l.el.addEventListener('pointerenter', on); l.el.addEventListener('pointerleave', off);
      l.el.addEventListener('focus', on); l.el.addEventListener('blur', off);
      l.el.addEventListener('click', () => {
        const id = view.firstUp(l.ids);
        if (id) view.lift(id, l.el); else announce('Nothing is running there right now.');
      });
    });

    const spike = $('#btn-spike'), kill = $('#btn-kill'), pause = $('#btn-pause');
    function syncPause() {
      pause.textContent = sim.paused ? 'Play the simulation' : 'Pause';
      spike.disabled = kill.disabled = sim.paused;
      view.redraw();
    }
    pause.addEventListener('click', () => { sim.paused = !sim.paused; syncPause(); announce(sim.paused ? 'Simulation paused.' : 'Simulation running.'); });
    spike.addEventListener('click', () => { sim.spike(); announce('Traffic spike sent.'); });
    kill.addEventListener('click', () => {
      const id = sim.kill();
      announce(id ? sim.nodes[id].name + ' terminated.' : 'There is no healthy replica to kill.');
    });
    syncPause();

    const onScroll = () => {
      const h = hero.offsetHeight || 1;
      view.setScroll(clamp(window.scrollY / h, 0, 1)); view.redraw();
      if (view.inspecting && window.scrollY > h * 0.45) view.putBack(true);
    };
    addEventListener('scroll', onScroll, { passive: true });
    wide.addEventListener('change', () => view.resize());
  }

  nav(); copyEmail(); registry(); charts(); dogs();
  try { motion(); } catch (err) { root.classList.remove('motion'); }
  system();
})();
