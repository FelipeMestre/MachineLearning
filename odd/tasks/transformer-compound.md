# Compound-token POP909 accompaniment transformer

Objective: a new model version (compound tokens, decoder-planned chords, 8-bar windows) in its own notebook, keeping the current REMI model and notebook untouched.
Branch: `feat/transformer-compound` (from `main` at 12b2ef8). Delivery: `single-pr`. Test runner: `pytest` in `neural-networks-from-scratch/transformer`.

## Specs

- S1. A separate notebook for this version: "Podés usar otro notebook para esta version ?". The previous model, its notebook and its Drive runs stay as they are ("Genera otra versión del modelo, no borres la anterior").
- S2. The notebook explains "que evalué el entrenamiento y como podría hacer que el modelo fuese más eficiente tanto para entrenar como para ejecutar ? Y a su vez, que sea más musical ?": the evaluation of the previous runs, and the efficiency and musicality changes of this version with their reasons.
- S3. Compound tokens: one step per note (and per bar or chord), with one embedding per field at the input and one output head per field, so a note is no longer 3-4 separate tokens.
- S4. Chords are inferred, never given: "El usuario no debe de usar los acordes como input. La idea es que el sistema los infiera". The encoder receives the melody only; the decoder writes the chord at the start of each bar and at every change, before the notes.
- S5. 8-bar windows: fixed 8-bar windows for validation and test, random-length windows for training.
- S6. Cheaper execution: the encoder runs once per generation, and generation keeps the bar count and bar lengths of the melody. Assumption: grammar-constrained sampling (valid fields per step type, non-decreasing positions within a bar) is part of this.
- S7. Training on Colab, with results compared against the previous runs (REMI with chords: val 0.656 / test 0.671; without chords: val 0.638 / test 0.649), noting the metrics are not directly comparable.
- S8. A browser export of the new model (encoder, decoder and heads), checked against Keras.

## Tasks

| ID | Specs | Route | Status | Evidence |
|---|---|---|---|---|
| T1 | - | inline | done | branch created, this document |
| T2 | S3, S4, S5 | inline | done | RED: test_compound import error; GREEN: 16 passed (5 new + 11 existing); REMI tokens identical before/after on 11,922 windows of 60 songs |
| T3 | S5 | inline | done | REMI build_dataset batches identical before/after (train and val, 2 epochs); compound batch shapes (8,128,7)/(8,384,7) |
| T4 | S3, S4, S6 | inline | done | RED: 3 of 5 model tests failed (numpy/tensor mix); GREEN: 21 passed; padding masks verified; CPU smoke fit with mixed_float16 (2 epochs, 40 songs) and 8-bar generation OK |
| T5 | S1, S2 | inline | done | compound_transformer.ipynb: all 13 code cells executed locally on 30 songs, 1 epoch (field accuracy, generation, WAV/MIDI written) |
| T6 | S7 | inline (Colab) | done | 27 epochs in 63.3 min on a T4 (~138 s/epoch); best val_loss 5.6132 at epoch 22, early stopping at 27; test field accuracy type .949, beats .994, position .861, pitch .751, duration .587, velocity .658, chord .467, all .767; sample: 126 steps for 8 bars, chords in A-flat major |
| T7 | S8 | inline | done | 0f0627f: random-weight export matches Keras (encoder 1.4e-6, decoder 1.9e-6, heads 7 fields x 188 steps); onnxruntime-web 1316/1316 argmax, 17.6 ms per step at 120 steps (~2.1 s per 8 bars) |

Routes: no Writer trigger applies (one model behavior, sequential units, each depending on the previous), so the parent writes inline.

## Log

- L1 (2026-12-04): "Hagamos la nueva versión del modelo. Podés usar otro notebook para esta version ? Explicando que evalué el entrenamiento y como podría hacer que el modelo fuese más eficiente tanto para entrenar como para ejecutar ? Y a su vez, que sea más musical ?"
- L2: Scope agreed in the previous answer: compound tokens + chords planned by the decoder + 8-bar windows, as a separate version ("combinar 4 + 5 en un solo reentrenamiento").
- L3: Forecast ~900 authored lines including the notebook; delivery strategy `single-pr` (one feature branch, the user decides the merge). RDD is off globally, so no native review runs.
- L4: 8-bar window lengths over all 909 songs: melody median 42 steps (p99.9 109), piano+chords median 121 (p99.9 326); the same piano bars take a median of 368 REMI tokens (3.0x). Chosen ENCODER_LENGTH 128, DECODER_LENGTH 384 (truncates 0.03% of windows).
- L5: tokenization.bar_events now shared by bar_tokens (REMI) and compound.bar_steps; song_windows takes bars/min_bars/hop; dataset._windows_dataset shared by build_dataset and build_compound_dataset.
- L6: Model: 4,498,237 parameters (REMI: ~4.19M). Chained heads: type <- state; beats, position <- +type; chord, pitch <- +position; duration, velocity <- +pitch. Split encoder/decoder/heads share weights with the training model (logits equal to 1e-5). Keras warns that EncoderLayer 'destroys the mask' because the kwarg is named mask; checked that padding content does not change valid positions in both the compound and the REMI encoder, so the warning is cosmetic.
- L7: The local notebook run showed an untrained model stacking three chords on one sixteenth; the data never has that (quantize_chords merges them), so sampling now requires a later sixteenth for a chord change (RED on 6/6 seeds, GREEN on 8/8; suite 23 passed).
- L8: heads.onnx failed to load (ONNX has no Erfc, used by Keras' exact gelu); the heads now use the same GELU written with erf, test-pinned, weights unchanged. Sizes: encoder 8.4 MB, decoder 12.4 MB, heads 2.1 MB.
- L9: Next step: when training ends, read the test field accuracy and the sample, export the best checkpoint with export_compound_onnx.py to runs/compound_chords_8bars/web, and compare by ear with remi_bridge_windows_nochords.
- L10: Trained export: compound_22_5.6132.weights.h5 exported in Colab to runs/compound_chords_8bars/web (encoder, decoder, heads, vocab.json, reference.json); export_compound_onnx.py exits non-zero on any Keras mismatch, and it exited 0. The notebook's generation cell took 25.5 s for 126 steps in Keras eager mode on Colab; the browser measurement with ONNX was 17.6 ms per step.
- L11: Pending, for the user: listen and compare with remi_bridge_windows_nochords; PR and merge of feat/transformer-compound are the user's decision.
- L12 (2026-12-05): User: "Elimina esos htmls". Removed web/check.html and web/check_compound.html; the parity check stays in export_compound_onnx.py (Keras vs ONNX on every field and step).
