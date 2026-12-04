// Run with: npm test
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { decodeTokens, encodeMelody, isForbidden, sampleTopK } from "./tokens.mjs";

const V = JSON.parse(readFileSync(new URL("../../../public/accompaniment/vocab.json", import.meta.url)));

test("encodes the hand-computed bar", () => {
  const notes = [
    { start: 8, length: 4, pitch: 76, velocity: 80 },
    { start: 0, length: 4, pitch: 72, velocity: 80 },
  ];
  assert.deepEqual(encodeMelody(notes, { beats: 4, bars: 1 }, V), [4, 9, 206, 113, 172, 17, 206, 117, 172]);
});

test("emits a BAR token for empty bars and shares one POSITION between simultaneous notes", () => {
  const notes = [
    { start: 12, length: 2, pitch: 64, velocity: 80 },
    { start: 12, length: 2, pitch: 60, velocity: 80 },
  ];
  assert.deepEqual(encodeMelody(notes, { beats: 3, bars: 3 }, V), [3, 3, 9, 206, 101, 170, 206, 105, 170, 3]);
});

test("round trip: encoded notes decode back to the same notes", () => {
  const notes = [
    { start: 0, length: 4, pitch: 72, velocity: 88 },
    { start: 0, length: 8, pitch: 76, velocity: 88 },
    { start: 14, length: 6, pitch: 79, velocity: 40 },
    { start: 35, length: 1, pitch: 60, velocity: 120 },
    { start: 60, length: 32, pitch: 84, velocity: 88 },
  ];
  assert.deepEqual(decodeTokens(encodeMelody(notes, { beats: 4, bars: 4 }, V), V), notes);
});

test("sampling never returns padding, a chord or the start token, and stays inside the top k", () => {
  const logits = new Float32Array(V.VOCABULARY_SIZE).map((_, token) => (isForbidden(token, V) ? 99 : token / 100));
  const allowed = [...logits.keys()].filter((token) => !isForbidden(token, V)).sort((a, b) => logits[b] - logits[a]).slice(0, 20);
  for (let i = 0; i < 200; i++) assert.ok(allowed.includes(sampleTopK(logits, V)));
  assert.equal(sampleTopK(logits, V, { random: () => 0 }), V.END_OF_SENTENCE);
});
