# Kotlin Port of Beatrice 2.0.0-rc.0

This directory contains the Kotlin/Android port of the **Beatrice** voice conversion engine, weight version `2.0.0-rc.0`. The port reproduces the computation graph and the DSP of the web reference (beatrice-web): `dsp.ts`, `rc0/graphs.ts`, `beta/graphs.ts`, `beta/synth.ts`, `onnx.ts` and `layouts.ts`.

The engine runs on ONNX Runtime. The ONNX graphs are not shipped: they are assembled in memory at load time from the raw model weights.

---

## 1. Files

| File | Role |
|---|---|
| `LiveProcessor.kt` | Common interface for backends (live and offline conversion). Positions are absolute 16 kHz input sample indices. |
| `EngineParams.kt` | Shared user parameters. The Beatrice fields are read by this port; the RVC v2 fields are ignored here. |
| `Layouts.kt` | Size constants (`C`, `PITCH`, `PHONE`, `WG`), float16 decoding, and splitting of the `.bin` files into named weights. |
| `Model.kt` | `BeatriceModel`, `ModelLoader` (full load or summary only), and a minimal TOML reader. |
| `Proto.kt` | Minimal ONNX `ModelProto` writer (`Pb`, `GraphBuilder`). |
| `Rc0Graphs.kt` | Streaming ONNX graphs: pitch, phone, vocoder. Recurrent state is declared as graph inputs and outputs. |
| `OrtSession.kt` | `StatefulSession`: an ORT session whose state (convolution history, attention caches) lives in Kotlin arrays. |
| `Rc0Processor.kt` | Orchestration: analysis, synthesis preparation, vocoder, waveform synthesis, gains and denoising. Implements `LiveProcessor`. |
| `PitchDsp.kt` | Pitch features (instantaneous frequency spectrum, correlation), `samplePitch`, bin/Hz/MIDI conversions, official target pitch, formant index. |
| `WaveformSynth.kt` | Source-filter part of the vocoder: pulses, aperiodic noise, filtering, emission in 240-sample blocks. |
| `Fft.kt` | Complex FFT (radix-2, and Bluestein for non-power-of-two sizes 480, 512, 768), plus `rfft` / `irfft`. |
| `BeatriceAdapter.kt` | Existing Android adapter that calls the native library `voracle_beatrice` (JNI). This is not the Kotlin port: it is an alternative to replace or compare against. |

---

## 2. Dependencies

These classes are used but **not included** in this directory:

- `ai.onnxruntime.*` (ONNX Runtime for Android)
- `org.voice.changer.audio.RnNoise`: 16 kHz and 24 kHz denoising (`process`, `reset`, `close`)
- `org.voice.changer.hook.StreamResampler`: resampling (used by `BeatriceAdapter`)
- `android.content.Context` and `SharedPreferences` (`BeatriceAdapter` only)

---

## 3. Model directory

`ModelLoader.load(dir)` expects a directory containing:

```
beatrice_paraphernalia_*.toml   # [model] name / version / description, [voice.N] name / description / average_pitch
pitch_estimator.bin             # raw float16, no header
phone_extractor.bin
waveform_generator.bin
speaker_embeddings.bin          # codebook + additive + formant + key/value, for n speakers
embedding_setter.bin            # 4 dump_kv blocks
```

- File names are matched case-insensitively.
- `version` must be exactly `2.0.0-rc.0`, otherwise `load` throws.
- To read only the name and voices without loading the weights (about 300 MB), use `ModelLoader.describe(dir)`.

---

## 4. Processing flow

```
PcmSource (16 kHz, absolute indices)
   │  input gain, optional denoising (RnNoise 16 kHz)
   ▼
analyze()  ── per block of `chunk` frames (10 ms per frame)
   ├─ phone_extractor (ONNX): wav window → 128 phonetic units
   ├─ PitchFeatureExtractor: spectrum (64 bins), correlation, energy
   └─ pitch_estimator (ONNX) → 448 logits → samplePitch → bin + voicing
   ▼
next()  ── synthesis preparation, running 2 frames ahead
   ├─ VQ quantization (top-k cosine, k = vqNeighbors ≤ 8) + RMS normalization
   ├─ target pitch (officialTargetPitch: shift, intonation, correction)
   ├─ embedding = SiLU(embedPhone + embedQPitch[target] + embedPitchFeat + speaker + formant)
   └─ vocoder (ONNX) → ir (512), aperiodicity (240), post_filter (512)
   ▼
WaveformSynth.push()  ── 240-sample blocks at 24 kHz
   ▼
output gain, optional denoising (RnNoise 24 kHz) → ChunkAudio
```

The three ONNX graphs (pitch, phone, vocoder) keep their state from one step to the next. Each frame therefore passes through each layer exactly once, and the result does not depend on how the stream is split into chunks.

---

## 5. Usage

### Offline conversion of a clip

```kotlin
val env = OrtEnvironment.getEnvironment()
val model = ModelLoader.load(modelDir)
val processor = Rc0Processor.create(env, model, chunkFrames = 8)
processor.setParams(EngineParams(pitchShift = 3.0, formantShift = 0.0))

val pcm16k: FloatArray = /* mono clip at 16 kHz, between 30 ms and 60 s */
val out24k: FloatArray = processor.convert(pcm16k) { p -> /* progress 0..1 */ }

processor.close()
```

`convert` resets the state, then produces `ceil(len/160)*160` samples at 24 kHz, trimmed to `1.5 × len` samples. It throws if the clip is outside 3 to 6000 frames.

### Live conversion (illustrative)

```kotlin
val src = PcmSource { index -> ring.read(index) }  // absolute index, silence outside bounds

// Each time new captured input is available:
while (capturedSamples >= processor.requiredSamples) {
    val chunk = processor.next(src)   // chunk.audio may be empty
    player.write(chunk.audio)
}
```

`ring` and `player` are provided by the application. `next` may return an empty array when the backend still needs look-ahead.

---

## 6. Main parameters (`EngineParams`)

| Field | Default | Effect |
|---|---|---|
| `pitchShift` | 0.0 | Pitch shift in semitones. |
| `inputGain`, `outputGain` | 1.0 | Linear gains. `outputGain` is applied per block, so changes take effect immediately. |
| `chunkFrames` | 8 | Frames per inference, rounded to a multiple of 4 (minimum 4). Changes latency, not quality. Requires rebuilding the engine. |
| `averageSourcePitch` | 52.0 | Average source pitch, in bins. |
| `intonationIntensity` | 1.0 | Strength of intonation. |
| `pitchCorrection`, `pitchCorrectionType` | 0.0, 0 | Pitch correction ([0,1]); types 0 and 1. |
| `formantShift` | 0.0 | Formant shift, from -2 to 2 semitones in 0.5 steps (9 embeddings). |
| `speaker` | 0 | Speaker index. |
| `vqNeighbors` | 0 | Number of codebook neighbours (0 to 8). |
| `minMidi`, `maxMidi` | 33.125, 80.875 | Analysed pitch range. |
| `denoiseInput`, `denoiseOutput` | false | RnNoise denoising. |
| `noiseGateDb` | -50 | Noise gate declared in `EngineParams`. **Not applied in the files provided** (see section 8). |
| `f0Tail` | 0 | Documented for the RVC backend; **not used by Rc0Processor**. |

### Latency

According to the `EngineParams` documentation, `chunkFrames` of 12, 8 or 4 gives blocks of 120, 80 or 40 ms, with look-ahead of 262, 182 or 102 ms.

---

## 7. Equivalence with the reference

The port follows the reference line by line: same operations, same ONNX attributes, same accumulation order. The FFTs and the synthesis accumulation use `Double`, as the reference does.

To validate the port, compare outputs with beatrice-web on the same clip, using a fixed random generator (see section 8). Measure the maximum sample difference and the per-frame pitch error.

---

## 8. Points of attention

1. **Missing dependencies.** `RnNoise` and `StreamResampler` are not included. The port does not compile without them.
2. **Global caches are not thread-safe.** In `Fft.kt`, `fftCache` and `scratchCache` are shared `HashMap`s. Do not call `rfft`/`irfft` from several threads at once.
3. **Non-reproducible randomness.** `WaveformSynth` draws its initial phase and noise from `Random`. Pass a seeded `Random` for reproducible tests.
4. **`coldStartSamples` not overridden.** `Rc0Processor` keeps the default value `0`, although the first output appears only after `chunk + 2` frames have been analysed. Check this against the `LiveProcessor` consumer.
5. **No noise gate.** `noiseGateDb` is documented as shared, but no file in this directory applies it.
6. **`BeatriceAdapter` is a separate path.** It goes through the native library `voracle_beatrice`, not the Kotlin port. Both paths should not be active at the same time without an explicit choice.
7. **Conversion limits.** `convert` only accepts clips from 30 ms to 60 s.

---

## 9. Next steps

- Add regression tests: compare `convert` outputs against recorded reference outputs.
- Check that `Rc0Processor` respects the `LiveProcessor` contract (in particular `coldStartSamples`).
- Document the `.bin` formats from the official exporter (`Layouts.kt` relies on it).

---

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
