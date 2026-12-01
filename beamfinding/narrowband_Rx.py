"""
IP3 - M3 (assignment 6.6.2, item 1): narrowband covariance matrices.

narrowband_Rx(X, fs, nperseg) implements the steps of manual Sec. 6.5:
compute the STFT of all M microphone signals at once, then form, for
every frequency bin k, the narrowband data matrix
    X_k = Sx_all[:, k, :]        (M x T complex: mics x time slices)
and its covariance
    Rx_all[k] = (1/T) X_k X_k^H.

The returned Rx_all[k] is directly usable as
    matchedbeamformer(Rx_all[k], th_range, M, d, v, f0=f_bins[k])
    mvdr(Rx_all[k], th_range, M, d, v, f0=f_bins[k])
note the per-bin center frequency f0 = f_bins[k]!

main() runs an END-TO-END VALIDATION on simulated data: generate a
noise source at a known angle with simulate_array.simulate(), form all
narrowband covariances, beamform per bin, and report the estimated DoA
per bin against ground truth. Bins above the spatial-aliasing limit
f = v/(2d) ~ 1.7 kHz are included in the report to demonstrate the
grating-lobe artifacts there.

Sign convention check built in: if the per-bin estimates come out at
MINUS the simulated angle, a phase convention is flipped somewhere
(STFT phase, einsum conjugation order, or a_lin sign).

Usage:
    python narrowband_Rx.py                    # theta=30, snr=30 dB
    python narrowband_Rx.py --theta 60 --snr 10
    python narrowband_Rx.py --nperseg 1024

Requires: numpy, scipy, and (same directory) simulate_array.py,
beamformers.py, a_lin.py
"""

import argparse

import numpy as np
from scipy.signal import ShortTimeFFT

from a_lin import a_lin
from beamformers import matchedbeamformer, mvdr
from simulate_array import simulate


def narrowband_Rx(X, fs, nperseg):
    """Narrowband covariance matrices for all STFT bins.

    Parameters
    ----------
    X : ndarray (M, N)
        Received signals, one row per microphone.
    fs : int
        Sample rate [Hz].
    nperseg : int
        Window length in samples; sets the bin bandwidth
        Delta_f = fs / nperseg.

    Returns
    -------
    f_bins : ndarray (K,)
        Center frequency of each bin [Hz].
    Rx_all : ndarray (K, M, M)
        Rx_all[k] = (1/T) X_k X_k^H, the narrowband covariance at bin k.

    Notes
    -----
    - The STFT values must stay COMPLEX: np.abs(Sx) destroys the phase
      differences that carry all direction information.
    - Rx = (1/T) X X^H follows the manual's 6.3.3 convention
      (np.cov would subtract means and divide by T-1; peak locations
      are unaffected, but this keeps scales comparable).
    - noverlap = nperseg // 2: adjacent time slices overlap, so the T
      "snapshots" are correlated. This does not bias Rx, it only
      reduces the effective number of independent snapshots.
    """
    SFT = ShortTimeFFT.from_window('hann', fs, nperseg,
                                   noverlap=nperseg // 2)
    Sx_all = SFT.stft(X)          # (M, K, T): mics x freq bins x time slices
    f_bins = SFT.f                # (K,) = k * fs / nperseg

    T = Sx_all.shape[2]
    # Rx[k, m, n] = (1/T) sum_t Sx_all[m, k, t] * conj(Sx_all[n, k, t])
    Rx_all = np.einsum('mkt,nkt->kmn', Sx_all, Sx_all.conj()) / T
    return f_bins, Rx_all


def estimate_doa(Rx, th_range, M, d, v, f0, method="mbf"):
    """Peak location of a spatial spectrum, in degrees."""
    if method == "mvdr":
        P = mvdr(Rx, th_range, M, d, v, f0)
    else:
        P = matchedbeamformer(Rx, th_range, M, d, v, f0)
    return np.degrees(th_range[np.argmax(P)])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--theta", type=float, default=30.0,
                   help="true source angle [deg] (default 30)")
    p.add_argument("--snr", type=float, default=30.0,
                   help="per-channel SNR [dB] (default 30)")
    p.add_argument("--nperseg", type=int, default=512,
                   help="window length in samples (default 512)")
    p.add_argument("--duration", type=float, default=10.0,
                   help="simulated recording length [s] (default 10)")
    p.add_argument("--method", choices=["mbf", "mvdr"], default="mbf",
                   help="beamformer for the validation (default mbf)")
    args = p.parse_args()

    # --- Simulation settings (match simulate_array.py defaults) -----------
    M, d, v, fs = 6, 0.10, 343.0, 48000
    th_range = np.deg2rad(np.arange(-90.0, 90.0 + 0.25, 0.25))

    # --- 1. Simulated recording ---------------------------------------------
    X, gains = simulate(args.theta, args.snr, fs=fs,
                        duration=args.duration, d=d, v=v,
                        gain_spread=0.2, seed=42)
    print(f"Simulated: {M} mics, source at {args.theta:.0f} deg, "
          f"SNR {args.snr:.0f} dB, {X.shape[1]} samples @ {fs} Hz")
    print(f"Mic gains (unequal, by construction): "
          f"{np.round(gains, 3)}")

    # --- 2. Narrowband covariances ------------------------------------------
    f_bins, Rx_all = narrowband_Rx(X, fs, args.nperseg)
    delta_f = fs / args.nperseg
    D = (M - 1) * d
    print(f"\nSTFT: nperseg={args.nperseg}, Delta_f = {delta_f:.2f} Hz, "
          f"{len(f_bins)} bins, ~{2 * X.shape[1] // args.nperseg} time slices")
    print(f"Narrowband condition per bin: B*D/v = "
          f"{delta_f * D / v:.3f} (should be << 1)")
    print(f"Spatial aliasing limit: v/(2d) = {v / (2 * d):.0f} Hz")

    # --- 3. DoA per bin ------------------------------------------------------
    print(f"\n{'bin f [Hz]':>10} {'theta_hat [deg]':>16} "
          f"{'error [deg]':>12}   remark")
    print("-" * 62)

    f_alias = v / (2 * d)
    # every bin in [250, 1600] Hz, decimated to ~10-Hz-spaced report lines
    sel = [(i, f) for i, f in enumerate(f_bins)
           if 250 <= f <= 1600 and i % 8 == 0]
    # plus a few above the aliasing limit to demonstrate grating lobes
    hi = [(i, f) for i, f in enumerate(f_bins)
          if 2000 <= f <= 3000 and i % 40 == 0]

    errors = []
    for i, f in sel + hi:
        th_hat = estimate_doa(Rx_all[i], th_range, M, d, v, f,
                              method=args.method)
        err = th_hat - args.theta
        remark = "aliasing regime!" if f > f_alias else ""
        print(f"{f:10.0f} {th_hat:16.2f} {err:12.2f}   {remark}")
        if f <= f_alias:
            errors.append(abs(err))

    # --- 4. Verdict ----------------------------------------------------------
    errors = np.array(errors)
    print("-" * 62)
    print(f"Validation ({args.method}): median |error| over the "
          f"unambiguous band: {np.median(errors):.2f} deg")
    print(f"  grid resolution is 0.25 deg, so ~0.1 deg is perfect")
    if np.median(errors) > 5:
        print("  CHECK CONVENTIONS: is the error close to "
              f"{-2 * args.theta:.0f} deg? Then a phase/sign is flipped.")
    else:
        print("  End-to-end pipeline validated: wav -> STFT -> "
              "Rx per bin -> beamformer -> DoA.")


if __name__ == "__main__":
    main()
