"""
IP3 - M1 (assignment 4.5.3): normalization + Shannon energy envelope.

Based on filter.py: loads the heart sound recording, applies the
zero-phase Butterworth bandpass (10-800 Hz), then:

1. ROBUST NORMALIZATION (section 4.5.1, made robust):
       x_n = x / x_thres,   x_thres = percentile(|x_ref|, 100 * P)
   where P (0..1) is the fraction of |x| samples below the threshold.
   P = 1 gives the naive normalization of 4.5.1 (x_thres = max|x|),
   which lets the impulsive artifacts set the scale. P = 0.999 ignores
   the top 0.1 percent (artifacts) so the heart sounds land near the
   working range of the Shannon nonlinearity.
   By default x_thres is computed on the FILTERED signal (the bandpass
   has already removed the out-of-band artifacts, so its |x| percentile
   is a meaningful S1/S2 scale) and the SAME threshold is then applied
   to the raw and the filtered signal, so both remain comparable.
   Normalized data is clipped to [-1, 1] afterwards: the Shannon
   function E = -x^2 log(x^2) is decreasing for |x| > 0.61 and becomes
   NEGATIVE for |x| > 1, so samples above the threshold (artifacts)
   would otherwise contribute negative "energy".

2. SHANNON ENERGY (section 4.5.2):
       E(t) = -x_n^2 log(x_n^2)      (0 where x_n = 0)
   computed with a mask, because log(0) = -inf and 0 * -inf = NaN in
   floating point, while mathematically -x^2 log(x^2) -> 0 as x -> 0.

3. SHANNON ENERGY ENVELOPE (SEE): E(t) lowpassed at 10-20 Hz
   (default 15 Hz, Butterworth, zero phase) - the smooth envelope in
   which S1 and S2 appear as bumps.

4. PEAK DETECTION (section 4.6): the SEE is normalized to max = 1
   (scale-independent threshold; the manual advises NOT to subtract the
   mean), and scipy.signal.find_peaks picks the peaks above a minimum
   height with a minimum distance (default 0.25 s: S1 and S2 are ~0.3 s
   apart, beats ~0.8 s). Peaks are marked in the graph and their times
   printed - the starting point for S1/S2 labeling (systole < diastole).

Plots the raw data, the filtered data and the SEE in one graph
(SEE on a right-hand axis).

Usage:
    python shannon_energy.py                       # P = 0.999
    python shannon_energy.py --select             # learn -> shannon_params.json
    python shannon_energy.py --select --apply     # learn and apply at once
    python shannon_energy.py --apply              # apply the SAVED parameters
    python shannon_energy.py --select --play filtered   # + playback of it

Everything learned from the selection (region, peak list, height
threshold, intervals S and D) is written to a JSON file (--params,
default shannon_params.json). --apply without --select reads that file,
so the whole-recording detection can be re-run without zooming again.

With --select, the first figure is interactive:
step 1: ZOOM into a clean section (select EXPECTED_BEATS = 4
        beats), then CLOSE the window; the script reads the zoom
        coordinates (ax.get_xlim()).
step 2: the 2 * EXPECTED_BEATS strongest peaks in the region are
        listed (timestamps + amplitudes); weaker bumps are noise.
        Figure 2 shows scale bars for the measured S and D intervals.
step 3: the detection parameters are LEARNED from the region: the peak
        height threshold (0.7 * the lowest peak in the region), an upper
        bound that rejects artifacts (2 * the TALLEST peak in the
        region - spikes taller than a clean heart sound are noise), and
        the beat intervals S (systole, S1->S2, short) and D (diastole,
        S2->S1, long) from the peak-to-peak distances.
With --apply, find_peaks is re-run on the WHOLE recording with the
learned parameters; the peaks are then LABELLED S1/S2 (manual 4.6,
step 3): the systole S1->S2 is SHORTER than the diastole S2->S1, so a
peak followed by a gap ~S is an S1 and one followed by ~D is an S2.
Gaps matching neither (within --tol) mark suspected missed or extra
peaks. Detected peaks and labels are written to shannon_peaks.json.
    python shannon_energy.py --percentile 1.0      # naive max|x| scaling
    python shannon_energy.py --percentile 0.95 --see-cutoff 20

Playback (--play): plays the selected signal over the default audio
output while a cursor moves over the graph, like filter.py. Choose
'original' (raw recording), 'filtered' (bandpassed) or 'normalized'
(the normalized, clipped filtered signal that the Shannon energy is
computed from). Requires sounddevice.

Requires: numpy, scipy, matplotlib, (sounddevice for --play)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import blended_transform_factory
from scipy import signal
from scipy.io import wavfile

# Reuse the building blocks of filter.py
from filter import AUDIO_FILE, load_audio, butterworth_bandpass

# --- Display settings --------------------------------------------------------
SECTION = None #(12.0, 25.0)     # seconds; None = whole file

# --- Normalization settings (assignment 4.5.3) -------------------------------
NORMALIZE_PERCENTILE = 0.999   # fraction of |x| samples below x_thres
                              # 1.0 = naive 4.5.1 normalization (max |x|)
CLIP_NORMALIZED = True        # clip x_n to [-1, 1] (Shannon stays >= 0)

# --- Shannon Energy Envelope settings (section 4.5.2) ------------------------
SEE_CUTOFF = 15.0             # lowpass cutoff for the envelope [Hz]
SEE_ORDER = 2                 # Butterworth order of the envelope filter

# --- Peak detection settings (assignment 4.6) ---------------------------------
PEAK_HEIGHT = 0.1              # min height on the normalized SEE
PEAK_DISTANCE = 0.25           # min distance between peaks [s]
EXPECTED_BEATS = 4             # beats the user selects in the zoom;
                              # 2 * EXPECTED_BEATS peaks are expected


def normalize(data, x_thres):
    """Divide by a robust amplitude threshold; optionally clip to [-1, 1].

    Clipping keeps the Shannon energy non-negative: E = -x^2 log(x^2)
    is negative for |x| > 1, and the samples above x_thres are exactly
    the artifacts we do NOT want to emphasize anyway.
    """
    if x_thres <= 0:
        raise ValueError(f"x_thres must be > 0, got {x_thres}")
    x_n = data / x_thres
    if CLIP_NORMALIZED:
        x_n = np.clip(x_n, -1.0, 1.0)
    return x_n


def shannon_energy(x):
    """E(t) = -x^2 log(x^2), defined as exactly 0 where x = 0.

    log(0) = -inf in floating point and 0 * -inf = NaN, so zeros are
    masked out; mathematically lim(x->0) -x^2 log(x^2) = 0.
    """
    x2 = x * x
    E = np.zeros_like(x2)
    nz = x2 > 0
    E[nz] = -x2[nz] * np.log(x2[nz])
    return E


def shannon_envelope(E, fs, cutoff=SEE_CUTOFF, order=SEE_ORDER):
    """Shannon Energy Envelope: E(t) lowpassed (manual: 10-20 Hz)."""
    nyquist = fs / 2.0
    b, a = signal.butter(order, cutoff / nyquist, btype="low")
    return signal.filtfilt(b, a, E)   # zero phase: peaks stay in place


def label_s1_s2(peak_times, S, D, tol=0.2):
    """Label peaks as S1/S2 from the interval structure (manual 4.6, 3).

    Physiology: systole S1->S2 is SHORTER than diastole S2->S1. Each
    gap between consecutive peaks is classified against the expected
    intervals (relative tolerance tol):
      "S"  ~S      : left peak is S1,  right peak is S2
      "D"  ~D      : left peak is S2,  right peak is S1
      "M"  ~S+D    : one peak missing in between (beat without a peak)
      "X"  ~S/2    : gap too short: probably an extra (false) peak
      "?"  none    : irregular
    Labels propagate through recognized gaps; peaks adjacent to
    M/X/? gaps are left None (unresolved) rather than guessed.
    Returns (labels, kinds): lists of length n and n-1.
    """
    gaps = np.diff(peak_times)
    kinds = []
    for g in gaps:
        if abs(g - S) <= tol * S:
            kinds.append("S")
        elif abs(g - D) <= tol * D:
            kinds.append("D")
        elif abs(g - (S + D)) <= tol * (S + D):
            kinds.append("M")
        elif abs(g - 0.5 * S) <= tol * S:
            kinds.append("X")
        else:
            kinds.append("?")
    pair = {"S": ("S1", "S2"), "D": ("S2", "S1")}
    labels = [None] * len(peak_times)
    for i, k in enumerate(kinds):
        if k not in pair:
            continue
        l, r = pair[k]
        if labels[i] in (None, l) and labels[i + 1] in (None, r):
            labels[i], labels[i + 1] = l, r
        # else: conflict with an earlier assignment; leave both as
        # they are - the alternating pattern will resolve neighbours
    return labels, kinds


def plot_labels(ax, peak_times, peak_heights, labels, ms=7):
    """Plot S1 (red), S2 (blue) and unresolved (grey x) markers.\"""
    for lab, col in (("S1", "tab:red"), ("S2", "tab:blue")):
        m = [i for i, lb in enumerate(labels) if lb == lab]
        if m:
            ax.plot(peak_times[m], peak_heights[m], "v", color=col,
                    ms=ms, mfc=col, mew=0.5, label=f"{lab} (n={len(m)})")
    m = [i for i, lb in enumerate(labels) if lb is None]
    if m:
        ax.plot(peak_times[m], peak_heights[m], "x", color="grey",
                ms=ms, label=f"unresolved (n={len(m)})")


def apply_learned(SEE_n, t, fs, height, S, D, height_max=None,
                  tol=0.2, peaks_json="shannon_peaks.json"):
    """find_peaks on the WHOLE recording with learned parameters.

    Peaks are accepted only if height <= height < height_max: peaks
    TALLER than height_max (e.g. 2x the tallest peak in the clean
    reference region) are treated as artifacts/noise and excluded.
    Prints the result and the alternation check (manual 4.6, step 4),
    and returns a summary figure of the whole recording with the
    detected peaks. SEE_n is the globally normalized SEE."""
    if height_max is not None:
        h_range = (height, height_max)   # find_peaks accepts an interval
    else:
        h_range = height
    peaks2, props2 = signal.find_peaks(
        SEE_n, height=h_range,
        distance=max(1, int(round(0.8 * S * fs))))
    peak_times, peak_heights = peaks2 / fs, props2["peak_heights"]
    hmax_txt = (f", height < {height_max:.2f}" if height_max is not None
                else "")
    print(f"applied to the whole recording: {len(peaks2)} peaks "
          f"(height >= {height:.2f}{hmax_txt}, "
          f"distance >= {0.8 * S:.2f} s)")
    # robustness check (manual 4.6, step 4): gaps should alternate ~S, ~D
    g2 = np.diff(peak_times)
    missed = int(np.sum(g2 > 0.8 * (S + D)))   # ~2 beats in one gap
    extra = int(np.sum(g2 < 0.6 * S))         # gap < systole
    print(f"    alternation check: {missed} long gap(s) "
          f"(missed peak?), {extra} short gap(s) (extra peak?)")
    labels, kinds = label_s1_s2(peak_times, S, D, tol)
    print(f"    S1/S2 labelling: {labels.count('S1')} S1, "
          f"{labels.count('S2')} S2, {labels.count(None)} unresolved; "
          f"suspected {kinds.count('M')} missing, "
          f"{kinds.count('X')} extra")
    with open(peaks_json, "w") as fp:
        json.dump({"times": peak_times.tolist(),
                   "heights": peak_heights.tolist(),
                   "labels": labels,
                   "gap_kinds": kinds,
                   "S": S, "D": D, "tol": tol}, fp, indent=2)
    print(f"    peaks and labels written to {peaks_json}")
    fig, axF = plt.subplots(figsize=(12, 5))
    stepF = max(1, len(t) // 4000)
    axF.plot(t[::stepF], SEE_n[::stepF], lw=1.0, color="tab:green",
             label="SEE (Shannon energy envelope)")
    plot_labels(axF, peak_times, peak_heights, labels, ms=6)
    axF.set_xlabel("Time [s]")
    axF.set_ylabel("SEE, normalized [-]")
    axF.set_title(f"Whole recording, learned parameters + S1/S2 "
                  f"labelling (tol = {tol:.0%})")
    axF.grid(True, alpha=0.3)
    axF.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(
        description="Robust normalization + Shannon energy envelope.")
    parser.add_argument("--percentile", "-p", type=float,
                        default=NORMALIZE_PERCENTILE,
                        help="fraction of |x| samples below the threshold "
                             "x_thres (default 0.999; 1.0 = naive max|x)")
    parser.add_argument("--see-cutoff", type=float, default=SEE_CUTOFF,
                        help="envelope lowpass cutoff [Hz] (default 15)")
    parser.add_argument("--peak-height", type=float, default=PEAK_HEIGHT,
                        help="minimum normalized SEE height of a peak "
                             "(default 0.1, see manual p. 41)")
    parser.add_argument("--peak-distance", type=float, default=PEAK_DISTANCE,
                        help="minimum distance between peaks [s] "
                             "(default 0.25; S1-S2 is ~0.3 s)")
    parser.add_argument("--no-clip", action="store_true",
                        help="do not clip the normalized data to [-1, 1]")
    parser.add_argument("--select", action="store_true",
                        help="interactive 3-step workflow: (1) zoom into a "
                             "clean section and close the window, "
                             "(2) list its peaks, (3) learn the peak "
                             "height threshold and the intervals S and D "
                             "from the selection")
    parser.add_argument("--apply", action="store_true",
                        help="re-run find_peaks on the whole recording "
                             "with the learned height and distance and "
                             "show the result; without --select the "
                             "parameters are read from --params")
    parser.add_argument("--tol", type=float, default=0.2,
                        help="relative tolerance for matching a peak "
                             "gap to S, D, S+D or S/2 in the S1/S2 "
                             "labelling (default 0.2)")
    parser.add_argument("--params", type=str, default="shannon_params.json",
                        help="JSON file with the learned parameters, "
                             "written by --select and read by --apply "
                             "(default shannon_params.json)")
    parser.add_argument("--play",
                        choices=["off", "original", "filtered", "normalized"],
                        default="off",
                        help="play audio with a moving cursor: 'original' "
                             "raw recording, 'filtered' bandpassed, "
                             "'normalized' normalized+clipped filtered "
                             "signal (default off)")
    parser.add_argument("--save", type=str, default=None,
                        help="also save the figure to this .png/.pdf file")
    args = parser.parse_args()
    if not 0.0 < args.percentile <= 1.0:
        sys.exit("--percentile must be in (0, 1]")
    global CLIP_NORMALIZED
    CLIP_NORMALIZED = not args.no_clip

    if not AUDIO_FILE.exists():
        sys.exit(f"Audio file not found: {AUDIO_FILE}\n"
                 f"Place it in the same directory as shannon_energy.py.")
    data, fs = load_audio(AUDIO_FILE)
    filtered = butterworth_bandpass(data, fs)

    # --- 1. Robust normalization ------------------------------------------
    # Threshold from the FILTERED signal (artifacts are gone there), then
    # applied to both raw and filtered data so they stay comparable.
    x_thres = np.percentile(np.abs(filtered), 100.0 * args.percentile)
    print(f"x_thres = percentile(|x_filtered|, {100 * args.percentile:.1f}) "
          f"= {x_thres:.4f}")
    print(f"  naive max|x| (raw) = {np.max(np.abs(data)):.4f} "
          f"-> raw scaling with that would shrink S1/S2 by "
          f"{np.max(np.abs(data)) / x_thres:.1f}x")
    raw_n = normalize(data, x_thres)
    filt_n = normalize(filtered, x_thres)

    # --- 2. Shannon energy of the normalized filtered data ------------------
    E = shannon_energy(filt_n)

    # --- 3. Shannon Energy Envelope ------------------------------------------
    SEE = shannon_envelope(E, fs, args.see_cutoff)
    print(f"SEE: E lowpassed at {args.see_cutoff:.0f} Hz "
          f"(zero-phase, order {SEE_ORDER}); "
          f"max SEE = {np.max(SEE):.3f}")

    # --- 4. Peak detection on the SEE (manual section 4.6) --------------------
    # Normalize the SEE to max = 1 so that the detection threshold is
    # scale-independent. (The manual: do NOT subtract the mean, the pdf
    # of the SEE is not symmetric.)
    SEE_n = SEE / np.max(SEE)
    peak_distance = max(1, int(round(args.peak_distance * fs)))
    peaks, props = signal.find_peaks(SEE_n, height=args.peak_height,
                                     distance=peak_distance)
    peak_times = peaks / fs
    peak_heights = props["peak_heights"]
    print(f"peaks: {len(peaks)} found in {len(SEE) / fs:.1f} s "
          f"(height > {args.peak_height}, "
          f"distance >= {args.peak_distance:.2f} s)")
    if len(peaks):
        print(f"  first 10 peak times [s]: "
              f"{np.round(peak_times[:10], 3)}")

    # --- 4. Plot: raw, filtered, envelope in one graph ------------------------
    n = len(data)
    t = np.arange(n) / fs
    if SECTION is not None:
        i0, i1 = int(SECTION[0] * fs), min(int(SECTION[1] * fs), n)
        sl = slice(i0, i1)
    else:
        sl = slice(None)
    t_plot = t[sl]

    # Decimate for DISPLAY only: the 13 s section holds ~52k samples, and
    # redrawing 3 traces of 52k points 20x/s makes the playback cursor lag
    # behind the sound. ~4000 points is already more than screen pixels.
    # The full-resolution data is still used for all computations.
    DISPLAY_MAX_POINTS = 4000
    step = max(1, len(t_plot) // DISPLAY_MAX_POINTS)
    t_d = t_plot[::step]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(t_d, raw_n[sl][::step], lw=0.5, color="tab:blue", alpha=0.6,
            label="raw (normalized)")
    ax.plot(t_d, filt_n[sl][::step], lw=0.7, color="tab:red",
            label="filtered (normalized)")
    ax.axhline(1.0, color="grey", ls=":", lw=1)
    ax.axhline(-1.0, color="grey", ls=":", lw=1)
    ax.set_xlim(t_plot[0], t_plot[-1])
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Normalized amplitude [-]")
    ax.set_title(f"Shannon energy envelope "
                 f"(P = {args.percentile}, x_thres = {x_thres:.3f}, "
                 f"SEE cutoff {args.see_cutoff:.0f} Hz)")
    ax.grid(True, alpha=0.3)

    ax2 = ax.twinx()
    ax2.plot(t_d, SEE[sl][::step], lw=1.5, color="tab:green",
             label="SEE (Shannon energy envelope)")
    in_view = (peak_times >= t_plot[0]) & (peak_times <= t_plot[-1])
    ax2.plot(peak_times[in_view], peak_heights[in_view], "v",
             color="black", ms=7, mfc="none", mew=1.5,
             label=f"peaks (n={len(peaks)})")
    ax2.set_ylabel("Shannon energy envelope [-]", color="tab:green")
    ax2.tick_params(axis="y", labelcolor="tab:green")

    # combined legend
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=9)
    fig.tight_layout()

    # --- 5. Optional interactive section selection ------------------------
    selected = False
    applied = False
    if args.select:
        print("SELECT: zoom into a section with two clearly identifiable "
              "beats, then CLOSE the window.")
        plt.show()                        # interactive: zoom, then close
        x0, x1 = sorted(ax.get_xlim())    # read back the zoom coordinates
        t0 = float(np.clip(x0, t[0], t[-1]))
        t1 = float(np.clip(x1, t[0], t[-1]))
        print(f"selected time frame: {t0:.2f} - {t1:.2f} s")
        w0, w1 = int(t0 * fs), min(int(t1 * fs) + 1, len(SEE))
        sl, t_plot = slice(w0, w1), t[w0:w1]
        selected = True

        # --- step 2: peak list from the selected region ----------------
        # Normalize the SEE within the region (manual 4.6: max = 1) and
        # find ALL local maxima with a permissive threshold, so nothing
        # in the region is missed.
        wSEE = SEE[w0:w1]
        wSEE_n = wSEE / np.max(wSEE)
        cand, cprops = signal.find_peaks(
            wSEE_n, height=0.05, distance=max(1, int(0.05 * fs)))
        cand_t = t[w0:w1][cand]
        cand_h = cprops["peak_heights"]
        n_expected = 2 * EXPECTED_BEATS        # S1 + S2 per beat
        if len(cand) > n_expected:
            # keep the n_expected STRONGEST candidates (the user selects
            # EXPECTED_BEATS clean beats, so weaker bumps are noise),
            # restored to time order
            keep = np.sort(np.argsort(cand_h)[::-1][:n_expected])
            cand_t, cand_h = cand_t[keep], cand_h[keep]
            print(f"    kept the {n_expected} strongest of "
                  f"{len(cand)} candidates")
        if len(cand_t) != n_expected:
            print(f"    warning: expected {n_expected} peaks "
                  f"({EXPECTED_BEATS} beats), found {len(cand_t)}")
        print(f"step 2: {len(cand_t)} peaks in the selected region:")
        for tc, hc in zip(cand_t, cand_h):
            print(f"    t = {tc:8.3f} s    height = {hc:6.3f}")

        # --- step 3: learn height threshold and intervals S, D -----------
        if len(cand) < 2:
            sys.exit("Too few peaks in the selected region; zoom wider.")
        # The candidate heights live on the REGION-normalized scale
        # (tallest peak in the region = 1), but find_peaks in --apply
        # runs on the GLOBALLY normalized SEE_n, whose maximum may be an
        # artifact spike OUTSIDE the region. Rescale the learned
        # thresholds to the global scale so that they select the same
        # peaks on both scales.
        region_to_global = float(np.max(wSEE)) / float(np.max(SEE))
        learned_height = 0.7 * np.min(cand_h) * region_to_global
        # upper bound: peaks much taller than the clean reference region
        # are artifacts (e.g. the disturbance spikes), not heart sounds
        HEIGHT_MAX_FACTOR = 2.0
        learned_height_max = (HEIGHT_MAX_FACTOR * np.max(cand_h)
                              * region_to_global)
        gaps = np.diff(cand_t)
        mid = (np.min(gaps) + np.max(gaps)) / 2.0
        S = float(np.median(gaps[gaps <= mid]))   # systole: S1 -> S2
        D = float(np.median(gaps[gaps >= mid]))   # diastole: S2 -> S1
        print("step 3: parameters learned from the selection:")
        print(f"    peak height threshold : {learned_height:.3f} "
              f"(0.7 * lowest peak in region, "
              f"{0.7 * np.min(cand_h):.3f} on the region scale)")
        print(f"    peak height max       : {learned_height_max:.3f} "
              f"(noise rejection: {HEIGHT_MAX_FACTOR:.1f} * tallest peak "
              f"in region, {HEIGHT_MAX_FACTOR * np.max(cand_h):.3f} on "
              f"the region scale)")
        print(f"    S (systole, S1->S2)   : {S:.3f} s")
        print(f"    D (diastole, S2->S1)  : {D:.3f} s")
        print(f"    beat period S + D     : {S + D:.3f} s "
              f"(~{60.0 / (S + D):.0f} bpm)")
        print(f"    -> find_peaks distance: {0.8 * S:.3f} s (0.8 * S)")

        # second figure: the selected region, everything marked
        fig2, axS = plt.subplots(figsize=(12, 5))
        axS.plot(t_plot, raw_n[sl], lw=0.5, color="tab:blue", alpha=0.6,
                 label="raw (normalized)")
        axS.plot(t_plot, filt_n[sl], lw=0.7, color="tab:red",
                 label="filtered (normalized)")
        axS.set_xlabel("Time [s]")
        axS.set_ylabel("Normalized amplitude [-]")
        axS.set_title(f"Selected section {t0:.2f}-{t1:.2f} s: "
                      f"{len(cand)} peaks, S = {S:.2f} s, D = {D:.2f} s")
        axS.grid(True, alpha=0.3)
        axS2 = axS.twinx()
        axS2.plot(t_plot, SEE[sl], lw=1.5, color="tab:green",
                  label="SEE (Shannon energy envelope)")
        axS2.set_ylabel("Shannon energy envelope [-]", color="tab:green")
        axS2.tick_params(axis="y", labelcolor="tab:green")
        labels2, kinds2 = label_s1_s2(cand_t, S, D, args.tol)
        plot_labels(axS2, cand_t, cand_h * np.max(wSEE), labels2, ms=8)
        print(f"    region labelling: {labels2.count('S1')} S1, "
              f"{labels2.count('S2')} S2, "
              f"{labels2.count(None)} unresolved")
        # scale bars for S (systole) and D (diastole): drawn between
        # consecutive reference peaks; x in seconds (data coords),
        # y in axes fractions so the bars sit near the top of the plot
        tr = blended_transform_factory(axS.transData, axS.transAxes)
        done = {"S": False, "D": False}
        for i in range(len(cand_t) - 1):
            g = cand_t[i + 1] - cand_t[i]
            lab = "S" if g <= mid else "D"
            if done[lab]:
                continue
            y = 0.90 if lab == "S" else 0.80
            val = S if lab == "S" else D
            axS.annotate("", xy=(cand_t[i + 1], y), xytext=(cand_t[i], y),
                         xycoords=tr, textcoords=tr,
                         arrowprops=dict(arrowstyle="<->", color="black",
                                         lw=1.2, shrinkA=0, shrinkB=0))
            axS.text((cand_t[i] + cand_t[i + 1]) / 2.0, y + 0.03,
                     f"{lab} = {val:.2f} s", ha="center", va="bottom",
                     fontsize=9, transform=tr)
            done[lab] = True
        h1, l1 = axS.get_legend_handles_labels()
        h2, l2 = axS2.get_legend_handles_labels()
        axS.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=9)
        fig2.tight_layout()

        # --- store the learned information as JSON ---------------------
        params = {
            "recording": AUDIO_FILE.name,
            "fs": fs,
            "percentile": args.percentile,
            "see_cutoff": args.see_cutoff,
            "region": {"t0": t0, "t1": t1},
            "region_peaks": {"times": cand_t.tolist(),
                             "heights": cand_h.tolist()},
            "learned": {"height": learned_height,
                        "height_max": learned_height_max,
                        "S": S, "D": D, "distance": 0.8 * S},
        }
        ppath = Path(args.params)
        with open(ppath, "w") as f:
            json.dump(params, f, indent=2)
        print(f"step 3 results written to {ppath}")

        # --- optional: apply the learned parameters everywhere ----------
        if args.apply:
            fig3 = apply_learned(SEE_n, t, fs, learned_height, S, D,
                                 learned_height_max, args.tol,
                                 args.params.replace(
                                     "params", "peaks"))
            applied = True

    # --- optional: --apply without --select: load the saved params ----
    if args.apply and not selected:
        ppath = Path(args.params)
        if not ppath.exists():
            sys.exit(f"{ppath} not found: run with --select first to "
                     f"learn the parameters from a selected region.")
        with open(ppath) as f:
            params = json.load(f)
        L = params["learned"]
        print(f"loaded learned parameters from {ppath}: "
              f"height >= {L['height']:.2f}, S = {L['S']:.3f} s, "
              f"D = {L['D']:.3f} s (recording: {params['recording']})")
        fig3 = apply_learned(SEE_n, t, fs, L["height"], L["S"], L["D"],
                              L.get("height_max"), args.tol,
                              args.params.replace("params", "peaks"))
        applied = True

    # --- 6. Optional playback with a moving cursor (as in filter.py) -----
    if args.play != "off":
        import sounddevice as sd  # noqa: F811 (imported here to keep the
        #                              import optional at module level)
        audio = {"original": data, "filtered": filtered,
                 "normalized": filt_n}[args.play]
        audio_seg, t_start = audio[sl].copy(), t_plot[0]
        y_margin = 1.05 * max(1.0, np.max(np.abs(raw_n[sl])),
                              np.max(np.abs(filt_n[sl])))
        ax.set_ylim(-y_margin, y_margin)
        line, = ax.plot([], [], color="black", lw=1.5)  # playback cursor
        duration = len(audio_seg) / fs

        # Resample for PLAYBACK ONLY to the native device rate (48 kHz).
        # Measured with sync_test.py on macOS: the 4 kHz CoreAudio path
        # runs ~3% slow (1 s over 30 s), so the cursor overtakes the
        # sound. At 48 kHz the sync is exact. Analysis stays at fs.
        PLAY_FS = 48000
        g = np.gcd(fs, PLAY_FS)
        audio_play = signal.resample_poly(audio_seg,
                                          PLAY_FS // g, fs // g)

        print(f"Playing section {t_plot[0]:.1f}-{t_plot[-1]:.1f} s "
              f"({args.play}, {duration:.1f} s, "
              f"playback resampled {fs} -> {PLAY_FS} Hz)...")
        # Show the window and do the FIRST full draw while it is still
        # silent, so the cursor does not start behind the sound.
        # NOTE: no blitting here (copy_from_bbox/restore_region): it is
        # unreliable on the macOS backend (the window never appears).
        # The cursor/sound desync is prevented by the display decimation
        # above (~4000 points per trace instead of ~100k), which makes
        # each re-render cheap enough for the audio callback thread to
        # keep up.
        # macOS: the first render must be FORCED and given event-loop
        # time before the audio starts, otherwise the window stays an
        # empty gray box until playback ends. show(block=False) maps the
        # window, canvas.draw() renders, and the pause lets the event
        # loop actually paint it.
        plt.show(block=False)
        fig.canvas.draw()
        plt.pause(0.2)
        sd.play(audio_play, PLAY_FS)
        t0 = time.perf_counter()
        try:
            while True:
                # Wall-clock cursor. Reliable now that playback runs at
                # 48 kHz (measured exact with sync_test.py); the audio
                # device clock stream.time stays 0 on this macOS setup
                # and must not be used.
                elapsed = time.perf_counter() - t0
                if elapsed >= duration or not sd.get_stream().active:
                    break
                current = t_start + elapsed
                line.set_data([current, current], [-y_margin, y_margin])
                plt.pause(0.04)
            sd.wait()
        except Exception:
            sd.stop()
            raise
        finally:
            print("Done.")

    if args.save:
        (fig3 if applied else fig2 if selected else fig)\
            .savefig(args.save, dpi=150)
        print(f"saved {args.save}")
    plt.show()


if __name__ == "__main__":
    main()
