/* app.js: page behaviour. Without it the page is still a complete static document. */
(function () {
  'use strict';

  const $ = (s, r) => (r || document).querySelector(s);
  const $$ = (s, r) => Array.from((r || document).querySelectorAll(s));
  const root = document.documentElement;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const wide = matchMedia('(min-width: 60rem)');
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
    const hero = $('.hero--puzzle');
    rise($('[data-split]', hero), 0.05);
    fade($$('[data-reveal]', hero), 0.2);

    $$('[data-split]').filter(el => !hero.contains(el)).forEach(el => {
      ScrollTrigger.create({ trigger: el, start: 'top 88%', once: true, onEnter: () => rise(el) });
    });
    // These get an entrance of their own further down, so they leave the generic fade.
    const own = $$('.spec[data-reveal], .flow__step[data-reveal], .arch[data-reveal], .roll[data-reveal]');
    own.forEach(el => el.removeAttribute('data-reveal'));

    ScrollTrigger.batch($$('[data-reveal]').filter(el => !hero.contains(el)), { start: 'top 90%', once: true, onEnter: batch => fade(batch) });

    // How I use AI: the rail fills with the scroll and each step lights up as the rail reaches it
    const flow = $('#ai-flow');
    if (flow) {
      gsap.to($('.flow__rail i', flow), { scaleY: 1, ease: 'none', scrollTrigger: { trigger: flow, start: 'top 60%', end: 'bottom 60%', scrub: 0.4 } });
      $$('.flow__step', flow).forEach(step => ScrollTrigger.create({ trigger: step, start: 'top 60%',     // stays lit once passed
        onEnter: () => step.classList.add('is-on'), onLeaveBack: () => step.classList.remove('is-on') }));
    }

    // Experience: each company arrives with the scroll. Its name slides in from its own side, its span on the
    // bar draws from 2021, and its facts land one after another.
    $$('.xp__entry').forEach(entry => {
      const from = entry.classList.contains('xp__entry--alt') ? 1 : -1;
      gsap.fromTo($('h3', entry), { xPercent: 45 * from, opacity: 0 }, { xPercent: 0, opacity: 1, ease: 'none',
        scrollTrigger: { trigger: entry, start: 'top 92%', end: 'top 45%', scrub: 0.5 } });
      gsap.fromTo($('.project__when', entry), { opacity: 0 }, { opacity: 1, ease: 'none',
        scrollTrigger: { trigger: entry, start: 'top 80%', end: 'top 50%', scrub: 0.5 } });
      const bar = $('.xp__bar', entry);
      gsap.fromTo(bar, { clipPath: 'inset(0 100% 0 0)' }, { clipPath: 'inset(0 0% 0 0)', ease: 'none',
        scrollTrigger: { trigger: bar, start: 'top 90%', end: 'top 50%', scrub: 0.4 } });
      gsap.from($$('.spec > div', entry), { opacity: 0, y: 28, duration: 0.5, ease: 'power2.out', stagger: 0.07,
        scrollTrigger: { trigger: $('.spec', entry), start: 'top 85%', once: true } });
    });

    // Key phrases: their rule draws itself the first time they are on screen.
    $$('.hl').forEach(el => ScrollTrigger.create({ trigger: el, start: 'top 85%', once: true, onEnter: () => el.classList.add('is-in') }));

    // Page: a thin line under the header fills with the scroll, so the reader knows how far along they are.
    const progress = document.createElement('i');
    progress.className = 'progress'; progress.setAttribute('aria-hidden', 'true');
    $('#site-header').append(progress);
    gsap.fromTo(progress, { scaleX: 0 }, { scaleX: 1, ease: 'none', scrollTrigger: { start: 0, end: 'max', scrub: 0.3 } });

    // Lists of facts (About, Projects): the rows land one after another instead of the whole list fading at once.
    $$('.spec').filter(dl => !dl.closest('.xp__entry')).forEach(dl => {
      gsap.from(dl.children, { opacity: 0, y: 20, duration: 0.5, ease: 'power2.out', stagger: 0.06,
        scrollTrigger: { trigger: dl, start: 'top 88%', once: true } });
    });

    // Experience: the outlined title drifts sideways while it crosses the screen.
    const xpTitle = $('#experience-title');
    if (xpTitle) gsap.fromTo(xpTitle, { xPercent: 5 }, { xPercent: -5, ease: 'none',
      scrollTrigger: { trigger: xpTitle, start: 'top bottom', end: 'bottom top', scrub: 0.6 } });
    // Experience: Inzol's two client projects rise one after the other.
    $$('.xp__entry--alt .project__aside').forEach(aside => {
      const titles = $$('.project__item', aside), texts = $$('.project__item-text', aside);
      titles.forEach((title, i) => gsap.from([title, texts[i]], { opacity: 0, y: 32, duration: 0.6, ease: 'power3.out', delay: i * 0.12,
        scrollTrigger: { trigger: aside, start: 'top 85%', once: true } }));
    });

    // Projects: each architecture model opens up from a slightly smaller frame.
    $$('.arch').forEach(figure => {
      gsap.from(figure, { opacity: 0, scale: 0.94, duration: 0.9, ease: 'expo.out', clearProps: 'transform',
        scrollTrigger: { trigger: figure, start: 'top 88%', once: true } });
    });

    // Machine learning: the numbers count up to their value the first time they are seen.
    $$('.facts dd').forEach(dd => {
      const text = dd.textContent, state = { t: 0 };
      const at = t => text.replace(/\d[\d,]*(?:\.\d+)?/g, token => {
        const decimals = (token.split('.')[1] || '').length, value = parseFloat(token.replace(/,/g, '')) * t;
        const shown = value.toFixed(decimals);
        return token.includes(',') ? Number(shown).toLocaleString('en-US') : shown;
      });
      dd.setAttribute('aria-label', text);                   // assistive tech reads the real value, not the count
      dd.textContent = at(0);
      gsap.to(state, { t: 1, duration: 1.2, ease: 'power2.out', onUpdate: () => { dd.textContent = at(state.t); },
        onComplete: () => { dd.textContent = text; }, scrollTrigger: { trigger: dd, start: 'top 90%', once: true } });
    });
    // Machine learning: the score writes itself from left to right as it comes up the screen.
    $$('.roll__plot').forEach(plot => {
      gsap.fromTo(plot, { clipPath: 'inset(0 100% 0 0)' }, { clipPath: 'inset(0 0% 0 0)', ease: 'none',
        scrollTrigger: { trigger: plot, start: 'top 92%', end: 'top 45%', scrub: 0.5 } });
    });
    $$('.roll__label, .roll__axis, .roll figcaption').forEach(el => {
      gsap.from(el, { opacity: 0, duration: 0.4, ease: 'power1.out', scrollTrigger: { trigger: el, start: 'top 92%', once: true } });
    });
    // Machine learning: the classifier panel rises into place.
    const panel = $('.feature--panel');
    if (panel) gsap.from(panel, { opacity: 0, y: 48, scale: 0.98, duration: 0.8, ease: 'expo.out', clearProps: 'transform',
      scrollTrigger: { trigger: panel, start: 'top 88%', once: true } });

    // How I use AI: each step slides in from the side the rail is on.
    $$('.flow__step').forEach(step => {
      gsap.from(step, { opacity: 0, x: 48, duration: 0.6, ease: 'power3.out', clearProps: 'transform',
        scrollTrigger: { trigger: step, start: 'top 88%', once: true } });
    });

    // Contact: the address grows to full size as the reader arrives at it.
    const email = $('.contact__email');
    if (email) gsap.fromTo(email, { scale: 0.82 }, { scale: 1, ease: 'none',
      scrollTrigger: { trigger: email, start: 'top 100%', end: 'top 55%', scrub: 0.5 } });

    // About: the statement lights up word by word as it is read. The words are a visual copy, like the headings.
    $$('[data-words]').forEach(el => {
      const text = el.textContent.trim().replace(/\s+/g, ' '), parts = Array.from(el.childNodes);
      el.textContent = '';
      const real = document.createElement('span'); real.className = 'sr-only'; real.textContent = text;
      const show = document.createElement('span'); show.setAttribute('aria-hidden', 'true');
      parts.forEach(node => {                                // words inside <em> keep their emphasis
        const key = node.nodeType === 1;
        node.textContent.split(/(\s+)/).forEach(part => {
          if (!part) return;
          if (/^\s+$/.test(part)) { show.append(' '); return; }
          const w = document.createElement('span'); w.textContent = part;
          if (key) w.className = 'is-key';
          show.append(w);
        });
      });
      el.append(real, show);
      gsap.fromTo(show.children, { opacity: 0.2 }, { opacity: 1, ease: 'none', stagger: 0.1,
        scrollTrigger: { trigger: el, start: 'top 85%', end: 'bottom 55%', scrub: 0.3 } });
    });
  }

  /* ---- a soft light follows the pointer across the classifier panel -------- */
  function spotlight() {
    if (!matchMedia('(hover: hover) and (pointer: fine)').matches) return;
    $$('.feature--panel').forEach(panel => panel.addEventListener('pointermove', e => {
      const r = panel.getBoundingClientRect();
      panel.style.setProperty('--mx', (e.clientX - r.left) + 'px');
      panel.style.setProperty('--my', (e.clientY - r.top) + 'px');
    }, { passive: true }));
  }

  /* ---- the puzzle hero: IT in the middle of the business ------------------ */
  async function puzzle() {
    const hero = $('.hero--puzzle');
    if (!window.PuzzleScene) { hero.classList.add('is-static'); return; }
    const view = await window.PuzzleScene.mount({
      canvas: $('#puzzle'), hero, reduced,
      frame() { return wide.matches ? { cx: 0.7, cy: 0.47, span: 0.5, spanH: 0.86 } : { cx: 0.5, cy: 0.28, span: 0.98, spanH: 0.46 }; },
      onLost() { hero.classList.add('is-static'); }
    });
    if (!view) { hero.classList.add('is-static'); return; }
    window.__puzzle = view;
    wide.addEventListener('change', () => view.resize());
  }

  /* ---- architecture diagrams in the project cards -------------------------- */
  function diagrams() {
    $$('[data-arch]').forEach(async figure => {
      const view = window.ArchScene && await window.ArchScene.mount({
        name: figure.dataset.arch, host: figure, canvas: $('canvas', figure), labels: $('.arch__labels', figure), reduced
      });
      if (!view) figure.classList.add('is-static');        // no WebGL: the facts beside it still say it all
    });
  }

  nav(); copyEmail(); dogs(); spotlight();
  try { motion(); } catch (err) { root.classList.remove('motion'); }
  puzzle(); diagrams();
})();
