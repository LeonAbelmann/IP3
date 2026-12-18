# Lowpass filtering — Assignment 4.2 workspace

This directory contains `filter.py`, a self-contained script that loads a real
heart sound recording (phonocardiogram, PCG), applies a Butterworth bandpass
filter, and helps you see, hear and understand what the filter does.

## The data

`heart_single_channel_physionet_49829_TV.wav` (not committed; see the
repository `.gitignore`) is a real PCG from the PhysioNet CirCor DigiScope
dataset (patient 49829), recorded with a digital stethoscope at the tricuspid
valve (TV) auscultation location. Mono, 16-bit, Fs = 4 kHz, 29.3 s.
See `audio_description.md` for details and things to be aware of.

## What the script does

- **Load**: reads the wav file, converts to float amplitude in [-1, 1],
  reports sample rate and duration.
- **Filter**: designs an *order-2 Butterworth bandpass* (10–800 Hz) using
  `signal.butter`. Cutoffs are normalized by the Nyquist frequency
  (Fs/2 = 2 kHz): 10/2000 = 0.005 and 800/2000 = 0.4.
- **Zero-phase filtering**: applies the filter with `signal.filtfilt`
  (forward + backward), so the phase response cancels and S1/S2 peaks
  keep their exact positions.
- **Display**: plots original (blue) and filtered (red) amplitude vs time,
  focused on the clean 12–25 s section, with artifact spikes clipped via a
  robust percentile scale (see `audio_description.md`).
- **Play**: plays the audio while a moving cursor tracks playback on the
  plot. Play the original or the filtered signal (A/B listening).

## Usage

```bash
conda activate IP3
python filter.py           # plot + play: original vs filtered signal
python filter.py --bode    # generate bode.pdf (filter frequency response)
```

Settings live as named constants at the top of the script:

| Constant | Meaning |
|---|---|
| `ORDER` | Butterworth filter order (assignment: 2) |
| `F_LOW`, `F_HIGH` | Cutoff frequencies 10 and 800 Hz |
| `SECTION` | Time window shown/played, e.g. (12, 25) s |
| `CLIP_PERCENTILE` | Robust display scale that ignores artifact spikes |
| `PLAY_ORIGINAL` | Play original (True) or filtered (False) audio |

Outputs: an interactive plot window, and with `--bode` the file `bode.pdf`
(amplitude top, phase bottom, 0–4 kHz, vector PDF).

## What you can learn from it

1. **Nyquist normalization.** `signal.butter` expects cutoffs divided by
   Fs/2. With Fs = 4 kHz: [10, 800] Hz -> [0.005, 0.4].
2. **Zero-phase filtering.** `filtfilt` runs the filter forwards and
   backwards, so the phase cancels exactly and peaks stay in place - compare
   the red and blue curves. The effective filter order doubles (2 -> 4),
   as does the damping. Peak positions matter because Modules 3-4
   localize S1/S2 in time.
3. **Reading a Bode plot.** `--bode` shows the maximally flat passband,
   the transition band, and the phase non-linearity of the one-pass filter
   near the top of the passband - the reason pulse shapes distort without
   `filtfilt`.
4. **Zeros at DC and Nyquist.** A digital *bandpass* Butterworth has zeros
   exactly at z = 1 (0 Hz) and z = -1 (Nyquist, 2 kHz), so its damping at
   those frequencies is (numerically about -240 dB) infinite. A *lowpass*
   Butterworth does not share this at DC.
5. **Robust scaling.** The recording contains impulsive artifacts several
   times larger than the heart sounds. Naive normalization on max|x| lets
   the artifacts set the scale; a percentile-based scale (or clipping /
   median filtering) keeps S1/S2 readable. Same lesson applies to the
   bandpass: filtering also suppresses out-of-band artifacts.
6. **Digital filter periodicity.** In the Bode plot the response above
   2 kHz mirrors the response below it: a digital filter's response is
   periodic in Fs. Nothing above Nyquist exists in the recording.

## Energy detection and Shannon envelope (assignment 4.5)

`shannon_energy.py` extends `filter.py` with the 4.5 assignments:

1. **Robust normalization** (4.5.1, made robust): `x_n = x / x_thres`
   with `x_thres = percentile(|x_filtered|, 100 P)`. `--percentile 1.0`
   gives the naive `x / max|x|` of the manual; the default `0.999`
   ignores the top 0.1 percent so artifact spikes do not set the scale.
   The threshold is computed on the *filtered* signal (artifacts are
   gone there) and applied to raw and filtered alike, so both stay
   comparable. The normalized data is clipped to [-1, 1]: the Shannon
   function is negative for |x| > 1.
2. **Shannon energy** (4.5.2): `E(t) = -x_n^2 log(x_n^2)`, computed with
   a zero-mask because `0 * log(0) = NaN` in floating point while the
   mathematical limit is 0.
3. **Shannon Energy Envelope (SEE)**: `E(t)` lowpassed at 10-20 Hz
   (`--see-cutoff`, default 15 Hz, zero-phase).
4. **Peak detection** (4.6): the SEE is normalized to max = 1 (no mean
   subtraction) and `scipy.signal.find_peaks` marks the peaks above
   `--peak-height` (default 0.1) with `--peak-distance` (default 0.25 s,
   S1-S2 spacing) - black triangles in the graph, times printed.
   S1/S2 labeling (systole < diastole) is the next step.

One graph shows raw, filtered and SEE (envelope on a right-hand axis):

```bash
python shannon_energy.py                     # P = 0.999
python shannon_energy.py --percentile 1.0    # naive 4.5.1 scaling
```

Things to try: compare `--percentile 0.999` with `--percentile 1.0`
and observe how the naive scaling moves the S1/S2 amplitudes away from
the 0.61 working point of the Shannon nonlinearity; try `--no-clip`
to see negative energy spikes at the artifacts.

## Next steps

- Vary `ORDER` (2 vs 4) and observe passband flatness vs roll-off steepness.
- Add the filter's impulse response (g = filtfilt(b, a, impulse)).
- Continue with segmentation (4.6): run `find_peaks` on the SEE.
