"""
IP3 - M3 (assignment 6.3.3): matched beamformer vs MVDR, interactive.

Two spatial spectra over theta = -90..+90 deg, as in the manual Fig. 6.7:

    P_mbf(theta)  = a^H(theta) Rx a(theta)              (matched BF)
    P_mvdr(theta) = 1 / (a^H(theta) Rx^-1 a(theta))      (MVDR / Capon)

with Rx built from up to two unit-power sources with adjustable
amplitudes, plus iid noise:

    Rx = g1^2 a(theta1) a^H(theta1) + g2^2 a(theta2) a^H(theta2)
         + sigma_n^2 I

Interactive controls:
    - sliders: theta1 and theta2 (source directions)
    - text fields: g1, g2 (source amplitudes; 0 switches a source off)
      and sigma_n (noise amplitude; sigma_n^2 is the noise floor)

Both spectra are shown normalized to their own peak, in dB, so the
overlay is directly comparable (as in Fig. 6.7).

Requires: numpy, matplotlib, and beamfinding.a_lin (this directory).
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider, TextBox

from a_lin import a_lin

# --- Fixed settings ---------------------------------------------------------
M = 6
d = 0.10
v = 340.0
f0 = 500.0

# --- Beamforming grid ------------------------------------------------------
TH_RANGE = np.deg2rad(np.arange(-90.0, 90.0 + 0.25, 0.25))
TH_LABELS = np.rad2deg(TH_RANGE)
DB_FLOOR = -80.0        # display floor, dB below the peak


# --- The two beamformer spectra --------------------------------------------
def matchedbeamformer(Rx, th_range, M, d, v, f0):
    """Matched-beamformer spatial spectrum P_mbf(theta) = a^H Rx a."""
    A = a_lin(th_range, M, d, v, f0)              # (M, Q)
    P = np.einsum('mq,mn,nq->q', A.conj(), Rx, A).real
    return P


def mvdr(Rx, th_range, M, d, v, f0):
    """MVDR (Capon) spatial spectrum 1 / (a^H Rx^-1 a).

    Uses linalg.solve instead of inv: numerically more stable.
    Raises LinAlgError if Rx is singular (no noise, source off).
    """
    A = a_lin(th_range, M, d, v, f0)              # (M, Q)
    X = np.linalg.solve(Rx, A)                     # Rx^-1 A
    P = np.einsum('mq,mq->q', A.conj(), X).real    # a^H Rx^-1 a
    return 1.0 / P


def build_Rx(theta1, theta2, g1, g2, sigma_n, M, d, v, f0):
    """Rx for up to two sources with amplitudes g1, g2, plus iid noise."""
    Rx = (sigma_n ** 2) * np.eye(M)
    for th, g in ((theta1, g1), (theta2, g2)):
        if g > 0:
            a = a_lin(np.array([th]), M, d, v, f0)    # (M, 1)
            Rx = Rx + (g ** 2) * (a @ a.conj().T)
    return Rx


def main():
    # --- Initial values ----------------------------------------------------
    theta1, theta2 = np.deg2rad(-15.0), np.deg2rad(15.0)
    g1, g2, sigma_n = 1.0, 1.0, 0.1

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_axes([0.07, 0.42, 0.88, 0.52])   # main plot
    ax_s1 = fig.add_axes([0.12, 0.30, 0.55, 0.03])  # slider theta1
    ax_s2 = fig.add_axes([0.12, 0.22, 0.55, 0.03])  # slider theta2
    ax_g1 = fig.add_axes([0.12, 0.11, 0.14, 0.05])  # textbox g1
    ax_g2 = fig.add_axes([0.31, 0.11, 0.14, 0.05])  # textbox g2
    ax_sn = fig.add_axes([0.50, 0.11, 0.17, 0.05])  # textbox sigma_n
    ax_help = fig.add_axes([0.70, 0.03, 0.27, 0.20])
    ax_help.axis("off")

    ax.set_xlabel("theta [deg]")
    ax.set_ylabel("spatial spectrum, normalized, [dB]")
    ax.set_xlim(-90, 90)
    ax.set_ylim(DB_FLOOR, 3)
    ax.grid(True, alpha=0.3)

    (line_mbf,) = ax.plot([], [], color="tab:blue",
                          label="matched beamformer")
    (line_mvdr,) = ax.plot([], [], color="tab:orange",
                          label="MVDR")
    line_src1 = ax.axvline(0, color="tab:green", ls=":", lw=1)
    line_src2 = ax.axvline(0, color="tab:red", ls=":", lw=1)
    ax.legend(loc="upper right", fontsize=9)

    s1 = Slider(ax_s1, "theta1 [deg]", -90, 90, valinit=-15, valstep=1)
    s2 = Slider(ax_s2, "theta2 [deg]", -90, 90, valinit=15, valstep=1)
    t_g1 = TextBox(ax_g1, "g1", initial="1.0")
    t_g2 = TextBox(ax_g2, "g2", initial="1.0")
    t_sn = TextBox(ax_sn, "sigma_n", initial="0.1")

    def to_float(box, old):
        try:
            val = float(box.text)
            return val, None
        except ValueError:
            return old, "invalid entry, kept " + str(old)

    def update(val=None):
        nonlocal g1, g2, sigma_n
        g1, err1 = to_float(t_g1, g1)
        g2, err2 = to_float(t_g2, g2)
        sigma_n, err3 = to_float(t_sn, sigma_n)
        msg = (err1 or err2 or err3 or "")

        Rx = build_Rx(np.deg2rad(s1.val), np.deg2rad(s2.val),
                      g1, g2, max(sigma_n, 1e-6), M, d, v, f0)

        P1 = matchedbeamformer(Rx, TH_RANGE, M, d, v, f0)
        P2 = np.full_like(P1, np.nan)
        try:
            P2 = mvdr(Rx, TH_RANGE, M, d, v, f0)
        except np.linalg.LinAlgError:
            msg += "  Rx singular: MVDR undefined"

        to_db = lambda P: 10 * np.log10(np.fmax(P, 1e-16) / P.max())
        line_mbf.set_data(TH_LABELS, np.maximum(to_db(P1), DB_FLOOR))
        line_mvdr.set_data(TH_LABELS, np.maximum(to_db(P2), DB_FLOOR))

        line_src1.set_data([s1.val, s1.val], [DB_FLOOR, 3])
        line_src2.set_data([s2.val, s2.val], [DB_FLOOR, 3])

        n_src = (g1 > 0) + (g2 > 0)
        ax.set_title(f"two sources: {n_src} active "
                     f"(theta1={s1.val:+.0f}, theta2={s2.val:+.0f} deg, "
                     f"g1={g1:g}, g2={g2:g}, sigma_n={sigma_n:g})"
                     + (" -- " + msg if msg else ""))
        fig.canvas.draw_idle()

    s1.on_changed(update)
    s2.on_changed(update)
    t_g1.on_submit(update)
    t_g2.on_submit(update)
    t_sn.on_submit(update)

    ax_help.text(0.0, 0.9,
                 "Experiments to try:\n"
                 "- theta1=theta2: the sources merge\n"
                 "  (MVDR needs them apart AND sigma_n>0)\n"
                 "- g2=0: single source (matched BF optimal)\n"
                 "- sigma_n=0: MVDR peaks shoot to infinity\n"
                 "  (Rx singular: a noise floor regularizes)\n"
                 "- small sigma_n: MVDR resolves close sources\n"
                 "  that matched BF blends into one blob\n"
                 "- g2 >> g1: weak source buried by strong one",
                 fontsize=9, va="top")

    update()
    plt.show()


if __name__ == "__main__":
    main()
