"""
IP3 - M3 (assignment 6.6.2): spatial-spectrum vs frequency map.

Runs the full pipeline on SIMULATED data (or a narrowband_Rx result)
and shows the spatial spectrum of every STFT bin as one image:

    horizontal axis : DoA angle [deg]
    vertical axis   : bin center frequency [Hz], 0 .. fmax
    color           : beamformer power, dB below the global maximum

This is the natural way to see, in a single picture:
- the DoA ridge at the true source angle (vertical bright band),
- the mirror ridge at 180 deg - theta (the ULA left/right ambiguity
  sin(theta) = sin(180 deg - theta); the manual avoids showing it by
  restricting theta to -90..+90 deg),
- the grating-lobe ridges above the spatial-aliasing limit
  f = v/(2d) ~ 1.7 kHz (marked), which wander with frequency,
- which frequency bands localize well and which do not.

Usage:
    python narrowband_Rx_graph.py                    # theta=30, snr=30
    python narrowband_Rx_graph.py --theta 60 --snr 0
    python narrowband_Rx_graph.py --method mvdr --fmax 3000
    python narrowband_Rx_graph.py --thmin -90 --thmax 90   # manual's view

Requires: numpy, matplotlib, scipy, and (same directory)
narrowband_Rx.py, beamformers.py, simulate_array.py, a_lin.py
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from beamformers import matchedbeamformer, mvdr
from narrowband_Rx import narrowband_Rx
from simulate_array import simulate


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--theta", type=float, default=30.0,
                   help="true source angle [deg] (default 30)")
    p.add_argument("--theta2", type=float, default=None,
                   help="second source angle [deg] (default: single source)")
    p.add_argument("--snr", type=float, default=30.0,
                   help="per-channel SNR [dB] (default 30)")
    p.add_argument("--nperseg", type=int, default=512,
                   help="window length in samples (default 512)")
    p.add_argument("--fmax", type=float, default=4000.0,
                   help="highest plotted frequency [Hz] (default 4000; "
                        ">= 8000 shows multiple grating-lobe ridges)")
    p.add_argument("--thmin", type=float, default=-180.0,
                   help="lowest plotted angle [deg] (default -180)")
    p.add_argument("--thmax", type=float, default=180.0,
                   help="highest plotted angle [deg] (default 180)")
    p.add_argument("--method", choices=["mbf", "mvdr"], default="mbf",
                   help="beamformer (default mbf)")
    p.add_argument("--scale", choices=["db", "linear"], default="db",
                   help="color scale (default db; linear shows the global "
                        "picture, dB the low-power detail)")
    p.add_argument("--duration", type=float, default=10.0,
                   help="simulated recording length [s] (default 10)")
    p.add_argument("--db-floor", type=float, default=40.0,
                   help="color scale floor, dB below max (default 40)")
    p.add_argument("--save", type=str, default=None,
                   help="also save the figure to this .png file")
    args = p.parse_args()

    # --- Simulation settings (match simulate_array.py defaults) -----------
    M, d, v, fs = 6, 0.10, 343.0, 48000
    th_min = max(args.thmin, -180.0)      # restrict angular axis to -180..+180
    th_max = min(args.thmax, 180.0)
    th_range = np.deg2rad(np.arange(th_min, th_max + 0.5, 0.5))

    # --- 1. Simulated recording and per-bin covariances ---------------------
    X, gains = simulate(args.theta, args.snr, fs=fs,
                        duration=args.duration, d=d, v=v,
                        gain_spread=0.2, seed=42,
                        theta2_deg=args.theta2)
    f_bins, Rx_all = narrowband_Rx(X, fs, args.nperseg)

    # select bins up to fmax (skip DC bin 0)
    sel = np.where((f_bins > 0) & (f_bins <= args.fmax))[0]
    print(f"{len(sel)} bins in 0..{args.fmax:.0f} Hz "
          f"(Delta_f = {fs / args.nperseg:.2f} Hz)")

    # --- 2. Spatial spectrum per bin -> image ------------------------------
    beamformer = mvdr if args.method == "mvdr" else matchedbeamformer
    spec = np.full((len(sel), len(th_range)), np.nan)
    for row, k in enumerate(sel):
        spec[row] = beamformer(Rx_all[k], th_range, M, d, v, f_bins[k])

    spec /= spec.max()                        # global normalization
    freqs = f_bins[sel]

    # --- 3. Plot ------------------------------------------------------------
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

    ax.axvline(args.theta, color="cyan", ls=":", lw=1.5,
               label=f"true source: {args.theta:+.0f} deg")
    ax.axvline(180 - args.theta, color="cyan", ls=":", lw=0.8, alpha=0.5,
               label=f"mirror 180-theta: {180 - args.theta:+.0f} deg")
    if args.theta2 is not None:
        ax.axvline(args.theta2, color="lime", ls=":", lw=1.5,
                   label=f"true source 2: {args.theta2:+.0f} deg")
        ax.axvline(180 - args.theta2, color="lime", ls=":", lw=0.8,
                   alpha=0.5)
    f_alias = v / (2 * d)
    ax.axhline(f_alias, color="white", ls="--", lw=1,
               label=f"aliasing limit v/(2d) = {f_alias:.0f} Hz")

    # Analytic grating-lobe ridges: sin(theta') = sin(theta0) - k*v/(f*d).
    # Each ridge k enters view at f = k*v/(d*(1+sin(theta0))) at -90 deg and
    # sweeps upward toward the source direction as f grows.
    f_grid = np.linspace(max(freqs[0], 1.0), freqs[-1], 400)
    src_angles = [args.theta] + ([args.theta2]
                                 if args.theta2 is not None else [])
    for s_idx, th_src in enumerate(src_angles):
        s0 = np.sin(np.deg2rad(th_src))
        for k in range(1, 5):
            arg = s0 - k * v / (f_grid * d)
            vis = np.abs(arg) <= 1
            if not np.any(vis):
                continue
            th_alias = np.degrees(np.arcsin(np.clip(arg, -1, 1)))
            ax.plot(np.where(vis, th_alias, np.nan), f_grid,
                    color="white", ls=":", lw=0.9, alpha=0.8,
                    label=("grating lobes k*v/(f*d)"
                           if (k == 1 and s_idx == 0) else None))

    ax.set_xlabel("DoA angle theta [deg]")
    ax.set_ylabel("bin center frequency [Hz]")
    ax.set_title(f"{args.method} spatial spectrum per frequency bin, "
                 f"{args.scale} scale "
                 f"(simulated: {args.snr:.0f} dB SNR, nperseg={args.nperseg})")
    fig.colorbar(im, ax=ax, label=cbar_label)
    # legend outside the plot: figure-level legend to the right,
    # next to the colorbar ("outside ..." needs layout="constrained")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside center right", fontsize=9)

    # --- 4. Quick numeric verdict, consistent with narrowband_Rx.py --------
    th_deg = np.degrees(th_range)
    errors = []
    both_found = []
    for row, k in enumerate(sel):
        if f_bins[k] > f_alias:
            continue
        P = beamformer(Rx_all[k], th_range, M, d, v, f_bins[k])
        if args.theta2 is None:
            errors.append(abs(th_deg[np.argmax(P)] - args.theta))
        else:
            # greedy top-2 peak picking, at least 5 deg apart
            peaks = []
            for i in np.argsort(P)[::-1]:
                if all(abs(th_deg[i] - p) > 5.0 for p in peaks):
                    peaks.append(th_deg[i])
                if len(peaks) == 2:
                    break
            ok1 = any(abs(p - args.theta) < 2.0 for p in peaks)
            ok2 = any(abs(p - args.theta2) < 2.0 for p in peaks)
            both_found.append(ok1 and ok2)
    if args.theta2 is None:
        print(f"median |DoA error| below the aliasing limit: "
              f"{np.median(errors):.2f} deg")
    else:
        print(f"bins below aliasing limit recovering BOTH sources: "
              f"{sum(both_found)}/{len(both_found)} "
              f"(within 2 deg, peaks >5 deg apart)")

    if args.save:
        fig.savefig(args.save, dpi=150)
        print(f"saved {args.save}")
    plt.show()


if __name__ == "__main__":
    main()
