/* Self-check for sim.js. Run: node sim.test.js   (add --trace for a timeline) */
'use strict';
const assert = require('assert');
const { create } = require('./sim.js');

const DT = 1 / 30;
function run(sim, seconds, each) {
  for (let i = 0, n = Math.round(seconds / DT); i < n; i++) { sim.step(DT); if (each) each(sim); }
}
const up = (sim, pool) => sim.pools[pool].members.filter(n => n.state === 'healthy').length;

function invariants(sim) {
  const c = sim.count;
  assert.strictEqual(c.arrived, c.ok + c.errors + c.lost + c.blocked + c.live, 'every request is accounted for');
  for (const n of sim.list) {
    assert.ok(n.active >= 0 && n.inbound >= 0, n.id + ' has a negative counter');
    assert.ok(n.active <= n.cap, n.id + ' is over capacity');
  }
  for (const name in sim.pools) {
    const p = sim.pools[name], on = p.members.filter(n => n.state !== 'off').length;
    assert.ok(on <= p.conf.max, name + ' pool is over its maximum');
  }
  for (const p of sim.pipes) assert.ok(p.count >= 0, 'pipe ' + p.index + ' has a negative count');
}

const tests = {
  'normal traffic is served without errors and the pool follows the waves'() {
    const sim = create();
    let peak = 0;
    run(sim, 100, s => { invariants(s); peak = Math.max(peak, up(s, 'api')); });
    const c = sim.count;
    assert.strictEqual(c.errors + c.lost, 0, 'no request fails under normal load');
    assert.ok(peak >= 4, 'a wave scales the API pool out, peak was ' + peak);
    assert.ok(Math.abs(c.blocked / c.arrived - sim.cfg.badShare) < 0.03, 'the firewall drops the malicious share');
    assert.ok(Math.abs(c.hits / c.lookups - sim.cfg.cacheHit) < 0.08, 'cache hit ratio matches the model');
    assert.ok(c.jobsDone > 0 && c.jobsLost === 0, 'workers finish jobs');
  },
  'a spike adds replicas and the system drains back to its minimum'() {
    const sim = create({ baseRate: 0, baseSwing: 0, waveRate: 0 });
    run(sim, 2, invariants);
    assert.strictEqual(sim.count.arrived, 0);
    sim.spike();
    let peak = 0;
    run(sim, 12, s => { invariants(s); peak = Math.max(peak, up(s, 'api')); });
    assert.ok(peak > sim.cfg.api.min, 'the autoscaler reacts to the spike, peak was ' + peak);
    run(sim, 90, invariants);
    assert.strictEqual(sim.count.live, 0, 'no request is left in flight');
    assert.strictEqual(sim.tokens.length, 0, 'the pipes are empty');
    assert.strictEqual(sim.nodes.queue.queue.length, 0, 'the queue is empty');
    assert.strictEqual(sim.count.published, sim.count.jobsDone, 'every published job was processed');
    assert.strictEqual(up(sim, 'api'), sim.cfg.api.min, 'API pool is back at its minimum');
    assert.strictEqual(up(sim, 'worker'), sim.cfg.worker.min, 'worker pool is back at its minimum');
    for (const n of sim.list) assert.ok(n.active === 0 && n.inbound === 0, n.id + ' is idle');
  },
  'a killed replica leaves the rotation and is replaced'() {
    const sim = create({ waveRate: 0 });
    run(sim, 10, invariants);
    const id = sim.kill();
    assert.ok(id, 'there was a replica to kill');
    assert.strictEqual(sim.nodes[id].state, 'dead');
    run(sim, sim.cfg.healthCheck + 0.1, invariants);
    assert.strictEqual(sim.nodes[id].lbHealthy, false, 'the health check removed it');
    run(sim, 8, invariants);
    assert.ok(up(sim, 'api') >= sim.cfg.api.min, 'the pool recovered');
    assert.ok(sim.count.errors + sim.count.lost > 0, 'the failure was visible to some requests');
    const failed = sim.count.errors + sim.count.lost;
    run(sim, 20, invariants);
    assert.strictEqual(sim.count.errors + sim.count.lost, failed, 'no errors once it recovered');
  },
  'overload returns 503s instead of losing requests'() {
    const sim = create({ baseRate: 60, waveRate: 0 });
    run(sim, 30, invariants);
    assert.ok(sim.count.errors > 0, 'saturated replicas shed load');
    assert.strictEqual(up(sim, 'api'), sim.cfg.api.max, 'the pool is at its maximum');
  },
  'the same seed gives the same run'() {
    const a = create(), b = create();
    run(a, 40); run(b, 40);
    assert.deepStrictEqual(a.count, b.count);
  }
};

if (process.argv.includes('--trace')) {
  const sim = create();
  console.log('   t   rps  api(+boot) util  wrk queue  tok  p95ms  fail');
  for (let t = 0; t < 110; t += 2) {
    if (t === 60) sim.spike();
    if (t === 80) sim.kill();
    run(sim, 2);
    const m = sim.metrics();
    console.log([m.t.toFixed(0).padStart(4), m.rps.toFixed(1).padStart(5), (m.api + '(+' + m.apiBooting + ')').padStart(7),
      m.apiLoad.toFixed(2).padStart(6), String(m.workers).padStart(4), String(m.queue).padStart(5),
      String(m.tokens).padStart(5), m.p95.toFixed(0).padStart(6), String(m.failed).padStart(5)].join(' '));
  }
  sim.takeEvents(e => { if (e.type === 'log') console.log(e.t.toFixed(1).padStart(6), e.id + ':', e.data); });
} else {
  for (const name in tests) { tests[name](); console.log('ok  ' + name); }
}
