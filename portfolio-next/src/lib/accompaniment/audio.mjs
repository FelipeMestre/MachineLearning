// Playback with the Web Audio API: one oscillator per note, all scheduled up front on the audio clock,
// so the melody and the accompaniment stay in time with each other whatever the page is doing.
const frequency = (pitch) => 440 * 2 ** ((pitch - 69) / 12);

function voice(context, out, { pitch, velocity, melody }, start, end) {
  const oscillator = context.createOscillator();
  const gain = context.createGain();
  const peak = (velocity / 127) * (melody ? 0.3 : 0.32);
  oscillator.type = melody ? "sawtooth" : "triangle";
  oscillator.frequency.value = frequency(pitch);
  gain.gain.setValueAtTime(0, start);
  gain.gain.linearRampToValueAtTime(peak, start + 0.01);
  gain.gain.setTargetAtTime(peak * 0.35, start + 0.01, 0.25); // a plucked decay, like a piano key held down
  gain.gain.setTargetAtTime(0, end, 0.03);
  oscillator.connect(gain).connect(out);
  oscillator.start(start);
  oscillator.stop(end + 0.3);
  return oscillator;
}

// notes: [{ start, length, pitch, velocity, melody }] in sixteenth-note steps.
// Returns the audio-clock time of step 0, the seconds per step, and a way to silence it.
export function play(context, notes, bpm) {
  const step = 60 / bpm / 4;
  const startedAt = context.currentTime + 0.1;
  const tone = context.createBiquadFilter(); // takes the buzz off the sawtooth
  tone.type = "lowpass";
  tone.frequency.value = 2400;
  tone.connect(context.createDynamicsCompressor()).connect(context.destination);
  const oscillators = notes.map((note) => voice(context, tone, note, startedAt + note.start * step, startedAt + (note.start + note.length) * step));
  return {
    startedAt,
    step,
    stop() {
      tone.disconnect();
      for (const oscillator of oscillators) oscillator.stop();
    },
  };
}

// A short preview of one pitch, for when a note is placed.
export const blip = (context, pitch) => play(context, [{ start: 0, length: 1, pitch, velocity: 80, melody: true }], 100);
