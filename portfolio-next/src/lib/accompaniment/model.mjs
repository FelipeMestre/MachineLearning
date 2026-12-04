// The accompaniment transformer, behind whichever onnxruntime build the caller passes in:
// the CDN build in the browser worker, the npm package in the parity test.
import { isBar, sampleTopK } from "./tokens.mjs";

export async function createModel(ort, bytes) {
  const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  const tensor = (tokens) => new ort.Tensor("float32", Float32Array.from(tokens), [1, tokens.length]);
  // Inputs go in by name: their order in the file differs from the training code.
  // Returns the logits as one flat array of [positions x vocabulary].
  return async (melody, decoderIn) => Object.values(await session.run({ melody: tensor(melody), decoder_in: tensor(decoderIn) }))[0].data;
}

// Writes the accompaniment one sampled token at a time. Stops at the end token, at the window length,
// when the model opens a bar the melody does not have, or when `cancelled()` turns true.
export async function generate(logitsOf, melody, V, { bars, onToken = () => {}, cancelled = () => false }) {
  const decoded = [V.START_OF_SENTENCE];
  let written = 0;
  while (decoded.length < V.WINDOWS_LENGTH && !cancelled()) {
    const logits = await logitsOf(melody, decoded);
    const token = sampleTopK(logits.subarray(logits.length - V.VOCABULARY_SIZE), V);
    if (token === V.END_OF_SENTENCE || (isBar(token, V) && written === bars)) break;
    if (isBar(token, V)) written++;
    decoded.push(token);
    onToken(decoded.length - 1, written);
  }
  return decoded.slice(1);
}
