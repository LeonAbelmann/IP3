"""
IP3 - M3: spatial-spectrum vs frequency map for RECORDED data.

Same picture as narrowband_Rx_graph.py, but reads a real multichannel
recording instead of simulating one:

    horizontal axis : DoA angle [deg]
    vertical axis   : bin center frequency [Hz], 0 .. fmax
    color           : beamformer power, dB below the global maximum

Recorded data layout (one folder per angle):

* One folder per angle: "1 source 00 degrees", "1 source 30 degrees",
  "1 source 60 degrees".
* Files:   lineararray_1src<theta>deg_channel_<N>.wav, N = 1..6.
* Format:  WAV, Fs = 48 kHz, 16-bit integer, mono, 10.0 s each.
* The 6 files of one angle were recorded simultaneously and are
  sample-synchronous: load them and stack them into a 6 x 480000 matrix.

The true source angle is parsed from the folder name ("NN degrees"),
or can be forced with --theta.

Usage:
    python spatial_spectrum_analysis.py --data "1 source 30 degrees"
    python spatial_spectrum_analysis.py --data "1 source 60 degrees" --method mvdr
    python spatial_spectrum_analysis.py --data "1 source 00 degrees" --thmin -90 --thmax 90

Requires: numpy, matplotlib, scipy, and (same directory)
narrowband_Rx.py, beamformers.py
"""

import argparse
import os
import re

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile

from beamformers import matchedbeamformer, mvdr
from narrowband_Rx import narrowband_Rx


def load_recording(folder):
    """Load the 6 sample-synchronous WAV files of one measurement
    folder and stack them into an (M, N) matrix (rows = channels)."""
    pattern = re.compile(r"channel_(\d+)\.wav$", re.IGNORECASE)
    entries = []
    for fn in os.listdir(folder):
        m = pattern.search(fn)
        if m:
            entries.append((int(m.group(1)), fn))
    if not entries:
        raise FileNotFoundError(f"no *_channel_<N>.wav files in {folder!r}")
    entries.sort()

    channels, fs = [], None
    for n, fn in entries:
        rate, data = wavfile.read(os.path.join(folder, fn))
        if data.ndim > 1:                       # paranoia: keep mono
            data = data[:, 0]
        if fs is None:
            fs = rate
        elif rate != fs:
            raise ValueError(f"{fn}: Fs {rate} != {fs} of first channel")
        data = data.astype(np.float64) / 32768.0   # 16-bit int -> [-1, 1]
        channels.append(data)
        print(f"  channel {n}: {fn} ({len(data)} samples, Fs = {rate} Hz)")

    # all channels must be sample-synchronous: same length
    n_len = {len(c) for c in channels}
    if len(n_len) != 1:
        raise ValueError(f"channels have different lengths: {sorted(n_len)}")
    return np.vstack(channels), fs


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=str, required=True,
                   help="measurement folder with lineararray_1src<theta>deg_channel_<N>.wav, "
                        "N = 1..6 (e.g. "1 source 30 degrees")")
    p.add_argument("--theta", type=float, default=None,
                   help="true source angle [deg] (default: parsed from the folder name)")
    p.add_argument("--nperseg", type=int, default=512,
                   help="window length in samples (default 512)")
    p.add_argument("--fmax", type=float, default=4000.0,
                   help="highest plotted frequency [Hz] (default 4000)")
    p.add_argument("--thmin", type=float, default=-180.0,
                   help="lowest plotted angle [deg] (default -180)")
    p.add_argument("--thmax", type=float, default=180.0,
                   help="highest plotted angle [deg] (default 180)")
    p.add_argument("--method", choices=["mbf", "mvdr"], default="mbf",
                   help="beamformer (default mbf)")
    p.add_argument("--scale", choices=["db", "linear"], default="db",
                   help="color scale (default db)")
    p.add_argument("--db-floor", type=float, default=40.0,
                   help="color scale floor, dB below max (default 40)")
    p.add_argument("--save", type=str, default=None,
                   help="also save the figure to this .png file")
    args = p.parse_args()

    # --- Array geometry (matches the measurement setup) ---------------------
    M, d, v = 6, 0.10, 343.0
    th_min = max(args.thmin, -180.0)      # restrict angular axis to -180..+180
    th_max = min(args.thmax, 180.0)
    th_range = np.deg2rad(np.arange(th_min, th_max + 0.5, 0.5))

    # --- 1. Load recorded data and compute per-bin covariances --------------
    print(f"loading {args.data} ...")
    X, fs = load_recording(args.data)
    if X.shape[0] != M:
        print(f"warning: found {X.shape[0]} channels, expected {M}")

    theta_true = args.theta
    if theta_true is None:
        m = re.search(r"(\d+)\s*degrees", args.data, re.IGNORECASE)
        if m:
            theta_true = float(m.group(1))
    print(f"true source angle: "
          f"{theta_true if theta_true is not None else 'unknown'}")

    f_bins, Rx_all = narrowband_Rx(X, fs, args.nperseg)

    # select bins up to fmax (skip DC bin 0)
    sel = np.where((f_bins > 0) & (f_bins <= args.fmax))[0]
    print(f"{len(sel)} bins in 0..{args.fmax:.0f} Hz "
          f"(Delta_f = {fs / args.nperseg:.2f} Hz)")

    # --- 2. Spatial spectrum per bin -> image -------------------------------
    beamformer = mvdr if args.method == "mvdr" else matchedbeamformer
    spec = np.full((len(sel), len(th_range)), np.nan)
    for row, k in enumerate(sel):
        spec[row] = beamformer(Rx_all[k], th_range, M, d, v, f_bins[k])

    spec /= spec.max()                        # global normalization
    freqs = f_bins[sel]

    # --- 3. Plot -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    cmap = "magma"
    if args.scale == "db":
        image = 10 * np.log10(np.fmax(spec, 1e-16))
        vmin, vmax = -args.db_floor, 0.0
        cbar_label = "power [dB rel. max]"
    else:
        image = spec
        vmin, vmax = 0.0, 1.0
        cbar_label = "power [linear, rel. max]"
        cmap = "viridis"
    im = ax.imshow(image, origin="lower", aspect="auto", cmap=cmap,
                   extent=[th_min, th_max, freqs[0] - (fs / args.nperseg) / 2,
                           freqs[-1] + (fs / args.nperseg) / 2],
                   vmin=vmin, vmax=vmax, interpolation="nearest")

    # mark the array endfire directions (+/-90 deg)
    ax.axvline(-90, color="red", lw=1, alpha=0.7)
    ax.axvline(+90, color="red", lw=1, alpha=0.7, label="endfire +/-90 deg")

    if theta_true is not None:
        ax.axvline(theta_true, color="cyan", ls=":", lw=1.5,
                   label=f"true source: {theta_true:+.0f} deg")
        ax.axvline(180 - theta_true, color="cyan", ls=":", lw=0.8, alpha=0.5,
                   label=f"mirror 180-theta: {180 - theta_true:+.0f} deg")
    f_alias = v / (2 * d)
    ax.axhline(f_alias, color="white", ls="--", lw=1,
               label=f"aliasing limit v/(2d) = {f_alias:.0f} Hz")

    # Analytic grating-lobe ridges (only if the true angle is known):
    # sin(theta') = sin(theta0) - k*v/(f*d).
    if theta_true is not None:
        f_grid = np.linspace(max(freqs[0], 1.0), freqs[-1], 400)
        s0 = np.sin(np.deg2rad(theta_true))
        for k in range(1, 5):
            arg = s0 - k * v / (f_grid * d)
            vis = np.abs(arg) <= 1
            if not np.any(vis):
                continue
            th_alias = np.degrees(np.arcsin(np.clip(arg, -1, 1)))
            ax.plot(np.where(vis, th_alias, np.nan), f_grid,
                    color="white", ls=":", lw=0.9, alpha=0.8,
                    label=("grating lobes k*v/(f*d)" if k == 1 else None))

    ax.set_xlabel("DoA angle theta [deg]")
    ax.set_ylabel("bin center frequency [Hz]")
    ax.set_title(f"{args.method} spatial spectrum per frequency bin, "
                 f"{args.scale} scale "
                 f"(recorded: {args.data}, nperseg={args.nperseg})")
    fig.colorbar(im, ax=ax, label=cbar_label)

    # legend outside the plot: figure-level legend to the right,
    # next to the colorbar ("outside ..." needs layout="constrained")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside center right", fontsize=9)

    # --- 4. Quick numeric verdict (only if the true angle is known) ---------
    if theta_true is not None:
        th_deg = np.degrees(th_range)
        errors = []
        for row, k in enumerate(sel):
            if f_bins[k] > f_alias:
                continue
            P = beamformer(Rx_all[k], th_range, M, d, v, f_bins[k])
            errors.append(abs(th_deg[np.argmax(P)] - theta_true))
        print(f"median |DoA error| below the aliasing limit: "
              f"{np.median(errors):.2f} deg")

    if args.save:
        fig.savefig(args.save, dpi=150)
        print(f"saved {args.save}")
    plt.show()


if __name__ == "__main__":
    main()
