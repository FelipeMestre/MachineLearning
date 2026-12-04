// The token language of the accompaniment model. Every number comes from vocab.json (`V`), which ships
// beside the model. A note is { start, length, pitch, velocity }: start and length in sixteenth-note
// steps counted from the first bar, pitch as a MIDI number, velocity 0..127.

export const stepsPerBar = (beats, V) => beats * V.STEPS_PER_BEAT;

// Melody notes -> encoder tokens: one BAR token per bar (empty bars included), a POSITION token each
// time the step changes, then velocity, pitch and duration for every note.
export function encodeMelody(notes, { beats, bars }, V) {
  const barSteps = stepsPerBar(beats, V);
  const sorted = [...notes].sort((a, b) => a.start - b.start || a.pitch - b.pitch);
  const tokens = [];
  for (let bar = 0; bar < bars; bar++) {
    tokens.push(V.BAR_OFFSET + beats - 1);
    let position = -1;
    for (const note of sorted) {
      if (Math.floor(note.start / barSteps) !== bar) continue;
      const step = note.start % barSteps;
      if (step !== position) tokens.push(V.POSITION_OFFSET + (position = step));
      tokens.push(
        V.VELOCITY_OFFSET + Math.min(Math.floor((note.velocity * V.VELOCITY_BINS) / 128), V.VELOCITY_BINS - 1),
        V.PITCH_OFFSET + note.pitch,
        V.DURATION_OFFSET + Math.min(Math.max(note.length, 1), V.MAX_DURATION) - 1,
      );
    }
  }
  return tokens;
}

const between = (token, offset, count) => token >= offset && token < offset + count;
export const isBar = (token, V) => between(token, V.BAR_OFFSET, V.MAX_BAR_BEATS);

// Tokens -> notes. Anything that is not a bar, position, velocity, pitch or duration is ignored.
export function decodeTokens(tokens, V) {
  const velocityStep = 128 / V.VELOCITY_BINS;
  const notes = [];
  let barStart = 0, barSteps = 0, position = 0, velocity = 0, pitch = null;
  for (const token of tokens) {
    if (isBar(token, V)) {
      barStart += barSteps;
      barSteps = (token - V.BAR_OFFSET + 1) * V.STEPS_PER_BEAT;
      position = 0;
    } else if (between(token, V.POSITION_OFFSET, V.MAX_POSITION)) position = token - V.POSITION_OFFSET;
    else if (between(token, V.VELOCITY_OFFSET, V.VELOCITY_BINS)) velocity = (token - V.VELOCITY_OFFSET) * velocityStep + velocityStep / 2;
    else if (between(token, V.PITCH_OFFSET, V.DURATION_OFFSET - V.PITCH_OFFSET)) pitch = token - V.PITCH_OFFSET;
    else if (between(token, V.DURATION_OFFSET, V.MAX_DURATION) && pitch !== null) {
      notes.push({ start: barStart + position, length: token - V.DURATION_OFFSET + 1, pitch, velocity });
      pitch = null;
    }
  }
  return notes;
}

// The model must never write padding, a chord or the start token.
export const isForbidden = (token, V) => token === 0 || (token >= V.CHORD_OFFSET && token <= V.START_OF_SENTENCE);

// Top-k sampling over one position's logits. Greedy argmax collapses into silence with this model.
export function sampleTopK(logits, V, { k = 20, temperature = 1, random = Math.random } = {}) {
  const top = [];
  for (let token = 0; token < logits.length; token++) if (!isForbidden(token, V)) top.push(token);
  top.sort((a, b) => logits[b] - logits[a]);
  top.length = Math.min(k, top.length);
  const weights = top.map((token) => Math.exp((logits[token] - logits[top[0]]) / temperature));
  let pick = random() * weights.reduce((sum, weight) => sum + weight, 0);
  for (let i = 0; i < top.length; i++) if ((pick -= weights[i]) <= 0) return top[i];
  return top[top.length - 1];
}
