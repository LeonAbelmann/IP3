"""
IP3 - M3/M4 (assignment 6.6.2): simulated linear-array recordings.

Generates 6 sample-synchronous wav files that mimic the real "LINEAR
ARRAY RECORDINGS" as closely as possible (same geometry, naming, format):

- 6 microphones, uniform linear array, spacing d = 10 cm, rotated about
  the ARRAY CENTRE by theta (as in the real experiment: the source is
  fixed, the array is rotated "like a radar dish").
- Source: real-valued white Gaussian noise, Fs = 48 kHz, 10.0 s,
  a plane wave arriving from theta (theta = 0 is broadside).
- Per microphone m (positions x_m = (m - 2.5) d about the centre):
      x_m(t) = g_m * s(t - x_m sin(theta) / v) + noise
  - exact FRACTIONAL delays (FFT phase shift, no integer rounding)
  - g_m: unequal microphone sensitivities (like the real recordings;
    see measurement file, "RMS levels differ across channels")
  - noise: iid Gaussian per channel, per-channel SNR = snr dB
- Output: one folder per angle, files
    lineararray_1src<theta>deg_channel_<N>.wav  (N = 1..6)
  16-bit mono, plus conditions.txt documenting all parameters.

USAGE
    python simulate_array.py                        # theta=0, snr=20 dB
    python simulate_array.py --theta 30 --snr 40
    python simulate_array.py --theta 60 --outdir my_sim

NOTE ON SPATIAL ALIASING: with d = 10 cm the array is unambiguous only
below f = v/(2d) ~ 1.7 kHz. The generated noise is full-band (like the
real recording), so analysis must bandpass below ~1.7 kHz (see
conditions.txt). Use --fhigh to lowpass the simulated data instead.

Requires: numpy, scipy
"""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.io import wavfile

# --- Defaults matching the real measurement ---------------------------------
M = 6                  # microphones
D = 0.10               # spacing [m]
V = 343.0              # speed of sound [m/s]
FS = 48000             # sample rate [Hz]
DURATION = 10.0         # seconds


def fractional_delay(x, tau, fs):
    """Delay signal x by tau seconds (exact, via FFT phase shift).

    tau may be fractional: this is essential, since d sin(theta)/v is
    generally not an integer number of samples.
    """
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), d=1.0 / fs)
    return np.fft.irfft(X * np.exp(-2j * np.pi * f * tau), n=len(x))


def simulate(theta_deg, snr_db, fs=FS, duration=DURATION, d=D, v=V,
             gain_spread=0.2, seed=42, fhigh=None, theta2_deg=None, g2=1.0):
    """Simulate one 6-channel recording of a noise source at theta_deg.

    Optionally a SECOND, independent noise source at theta2_deg (its own
    white noise realization, like a second loudspeaker) with amplitude
    g2 is added. If theta2_deg is None, only one source is simulated.

    Returns (x, gains) with x of shape (M, N): channel 1 = x[0].
    """
    rng = np.random.default_rng(seed)
    n = int(round(duration * fs))

    def make_signal():
        # Transmitted signal: white Gaussian noise (opt. lowpassed)
        s = rng.standard_normal(n)
        if fhigh is not None:
            S = np.fft.rfft(s)
            f = np.fft.rfftfreq(n, d=1.0 / fs)
            S[f > fhigh] = 0
            s = np.fft.irfft(S, n=n)
        return s

    # Microphone positions about the ARRAY CENTRE (rotation point)
    pos = (np.arange(M) - (M - 1) / 2) * d          # (M,)

    # Unequal microphone sensitivities, e.g. 0.8 .. 1.2
    gains = 1.0 + gain_spread * (2 * rng.random(M) - 1)

    # Per-channel SNR: noise std relative to received signal std
    sigma_n = 10 ** (-snr_db / 20)

    # Sources: (angle [deg], signal, amplitude). Independent realizations.
    sources = [(theta_deg, make_signal(), 1.0)]
    if theta2_deg is not None:
        sources.append((theta2_deg, make_signal(), g2))

    x = np.zeros((M, n))
    noise = rng.standard_normal((M, n))            # iid per channel
    for th, sig, g in sources:
        taus = pos * np.sin(np.deg2rad(th)) / v
        for m in range(M):
            x[m] = x[m] + g * fractional_delay(sig, taus[m], fs)
    x = gains[:, None] * (x + sigma_n * noise)
    return x, gains


def write_recording(x, theta_deg, outdir, fs=FS, scale=8000.0):
    """Write the 6 mono 16-bit wav files with the standard naming."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for m in range(x.shape[0]):
        data = np.clip(np.round(x[m] * scale), -32768, 32767)
        data = data.astype(np.int16)
        fname = outdir / f"lineararray_1src{theta_deg:02.0f}deg_channel_{m + 1}.wav"
        wavfile.write(fname, fs, data)
        print(f"  wrote {fname}")


def write_conditions(theta_deg, snr_db, gains, outdir, fs=FS,
                     duration=DURATION, d=D, v=V, seed=42, fhigh=None,
                     theta2_deg=None, g2=1.0):
    """Document the generation conditions next to the wav files."""
    pos = (np.arange(M) - (M - 1) / 2) * d
    lines = [
        "SIMULATED LINEAR ARRAY RECORDING (mimics the real M3/M4 data)",
        "=" * 62,
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "SETUP",
        f"- Array: {M} microphones, uniform linear, spacing d = {d:.2f} m",
        f"  (aperture {(M - 1) * d:.2f} m), rotated about its centre.",
        f"- Source: noise source at theta = {theta_deg} deg",
        f"  (theta = 0 is broadside). Far-field plane wave assumed.",
        (f"- Second source: theta2 = {theta2_deg} deg, amplitude {g2:g},"
         " INDEPENDENT noise realization")
        if theta2_deg is not None else "- Single source.",
        f"- Speed of sound: v = {v:.0f} m/s",
        "",
        "SIGNAL AND FILES",
        f"- Transmitted: white Gaussian noise, Fs = {fs} Hz, "
        f"{duration:.1f} s" +
        (f", lowpassed at {fhigh} Hz" if fhigh else " (full band, like the real data)"),
        f"- Per-channel SNR: {snr_db:.1f} dB",
        f"- Random seed: {seed}",
        "- Files: lineararray_1src"
        f"{theta_deg:02.0f}deg_channel_<N>.wav, N = 1..6, mono 16-bit.",
        "- The 6 files are sample-synchronous: load and stack into a",
        f"  {M} x {int(duration * fs)} matrix.",
        "",
        "MICROPHONE POSITIONS AND SIMULATED SENSITIVITIES",
        "(positions x_m about the array centre; delays tau_m = x_m sin(theta)/v)",
    ]
    for m in range(M):
        tau = pos[m] * np.sin(np.deg2rad(theta_deg)) / v
        lines.append(f"  mic {m + 1}: x = {pos[m]:+.2f} m, "
                      f"gain = {gains[m]:.3f}, tau = {tau * 1e3:+.4f} ms")
    lines += [
        "",
        "THINGS TO BE AWARE OF",
        "- RMS levels differ across channels: this is the simulated",
        "  unequal microphone sensitivity (see calibration, Ch. 10),",
        "  NOT a property of the sound field.",
        f"- Spatial aliasing: with d = {d:.2f} m the array is unambiguous",
        f"  only below f = v/(2d) = {v / (2 * d):.0f} Hz. Choose your",
        "  frequency band accordingly.",
        "- Delays are exact (FFT fractional delay), so a correct",
        "  estimator should localize the source without bias.",
    ]
    p = Path(outdir) / "conditions.txt"
    p.write_text("\n".join(lines) + "\n")
    print(f"  wrote {p}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--theta", type=float, default=0.0,
                   help="angle of incidence [deg] (default 0, broadside)")
    p.add_argument("--snr", type=float, default=20.0,
                   help="per-channel SNR [dB] (default 20)")
    p.add_argument("--d", type=float, default=D, help="spacing [m]")
    p.add_argument("--v", type=float, default=V, help="speed of sound [m/s]")
    p.add_argument("--fs", type=int, default=FS, help="sample rate [Hz]")
    p.add_argument("--duration", type=float, default=DURATION,
                   help="duration [s]")
    p.add_argument("--fhigh", type=float, default=None,
                   help="lowpass the noise at this frequency [Hz] "
                        "(default: full band, like the real data)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gain-spread", type=float, default=0.2,
                   help="mic gain spread (+/- fraction, default 0.2)")
    p.add_argument("--theta2", type=float, default=None,
                   help="second source angle [deg] (default: none)")
    p.add_argument("--g2", type=float, default=1.0,
                   help="second source amplitude (default 1.0)")
    p.add_argument("--outdir", type=str, default="simulated",
                   help="output base directory")
    args = p.parse_args()

    if args.theta2 is None:
        subdir = Path(args.outdir) / f"1 source {args.theta:.0f} degrees"
    else:
        subdir = Path(args.outdir) / (f"2 sources {args.theta:.0f} "
                                     f"and {args.theta2:.0f} degrees")
    print(f"Simulating {M} channels, theta = {args.theta:.0f} deg"
          + (f", theta2 = {args.theta2:.0f} deg"
             if args.theta2 is not None else "")
          + f", SNR = {args.snr:.0f} dB, "
          f"{args.duration:.1f} s @ {args.fs} Hz")

    x, gains = simulate(args.theta, args.snr, fs=args.fs,
                       duration=args.duration, d=args.d, v=args.v,
                       gain_spread=args.gain_spread, seed=args.seed,
                       fhigh=args.fhigh, theta2_deg=args.theta2,
                       g2=args.g2)

    write_recording(x, args.theta, subdir, fs=args.fs)
    write_conditions(args.theta, args.snr, gains, subdir, fs=args.fs,
                     duration=args.duration, d=args.d, v=args.v,
                     seed=args.seed, fhigh=args.fhigh,
                     theta2_deg=args.theta2, g2=args.g2)
    print("Done. Stack the 6 files into a "
          f"{M} x {int(args.duration * args.fs)} matrix and go beamform.")


if __name__ == "__main__":
    main()
