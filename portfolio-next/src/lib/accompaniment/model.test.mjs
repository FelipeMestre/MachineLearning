// Parity with the training code: the exported model must predict the reference argmax at every position.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import * as ort from "onnxruntime-web";
import { createModel, generate } from "./model.mjs";
import { decodeTokens } from "./tokens.mjs";

const read = (name) => readFileSync(new URL(`../../../public/accompaniment/${name}`, import.meta.url));
const V = JSON.parse(read("vocab.json"));
const reference = JSON.parse(read("reference.json"));
ort.env.wasm.numThreads = 1;
const model = createModel(ort, read("model.onnx"));

test("argmax matches reference.json at every position", async () => {
  const logits = await (await model)(reference.melody, reference.decoder_in);
  const argmax = reference.decoder_in.map((_, position) => {
    const row = logits.subarray(position * V.VOCABULARY_SIZE, (position + 1) * V.VOCABULARY_SIZE);
    return row.indexOf(Math.max(...row));
  });
  assert.deepEqual(argmax, reference.argmax);
});

test("generates an accompaniment that stays inside the melody's bars", async () => {
  const tokens = await generate(await model, reference.melody, V, { bars: 4 });
  const notes = decodeTokens(tokens, V);
  assert.ok(notes.length > 0, "no notes generated");
  assert.ok(notes.every((note) => note.start < 4 * 16), "a note starts after the last bar");
});
