// Runs the accompaniment model off the main thread, so the page keeps scrolling while it writes.
//   in:  { type: "generate", id, notes, beats, bars } | { type: "cancel" }
//   out: { id, type: "ready" } | { id, type: "progress", bar } | { id, type: "done", notes } | { id, type: "error" }
import { createModel, generate } from "./model.mjs";
import { decodeTokens, encodeMelody } from "./tokens.mjs";

const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/"; // the build the dog classifier already loads
const FILES = "/accompaniment/";

let loading;
let current = 0; // the newest request; older ones stop at their next token

function load() {
  loading ??= (async () => {
    const [ort, V, bytes] = await Promise.all([
      import(/* webpackIgnore: true */ /* turbopackIgnore: true */ ORT + "ort.wasm.min.mjs"),
      fetch(FILES + "vocab.json").then((response) => response.json()),
      fetch(FILES + "model.onnx").then((response) => response.arrayBuffer()),
    ]);
    ort.env.wasm.wasmPaths = ORT;
    ort.env.wasm.numThreads = 1; // threads need cross-origin isolation, which a static host lacks
    return { V, logitsOf: await createModel(ort, new Uint8Array(bytes)) };
  })();
  loading.catch(() => (loading = undefined)); // a failed download can be retried
  return loading;
}

self.onmessage = async ({ data }) => {
  const id = (current = data.type === "generate" ? data.id : -1);
  if (data.type !== "generate") return;
  try {
    const { V, logitsOf } = await load();
    if (id !== current) return;
    self.postMessage({ id, type: "ready" });
    const tokens = await generate(logitsOf, encodeMelody(data.notes, data, V), V, {
      bars: data.bars,
      cancelled: () => id !== current,
      onToken: (_, bar) => self.postMessage({ id, type: "progress", bar }),
    });
    if (id === current) self.postMessage({ id, type: "done", notes: decodeTokens(tokens, V) });
  } catch {
    self.postMessage({ id, type: "error" });
  }
};
