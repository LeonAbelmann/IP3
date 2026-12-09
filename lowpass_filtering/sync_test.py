"""
IP3 - M1: sound/graph synchronization test.

Generates a click track (a 10 ms ping every 1 s), plots it, and plays
it with a moving cursor. Use it to measure any offset between what you
HEAR and what you SEE, without needing the heart sound recording.

Two clocks are available for the cursor:

    --clock wall     the wall clock (time.perf_counter), as used so far
    --clock stream   the audio device's own clock (sounddevice stream.time)

Every second the terminal prints both clock readings and their
difference, so any lag shows up as numbers. Typical outcomes:

    lag ~ constant +5000 ms  -> device starts the audio late / large
                                output buffer; --clock stream fixes it
    lag grows linearly       -> device plays at a wrong effective rate;
                                try --fs 48000 (native device rate)
    lag ~ +/- 100 ms         -> normal output latency; imperceptible

Usage:
    python sync_test.py                       # 30 s, Fs = 4 kHz, wall clock
    python sync_test.py --clock stream        # cursor on the audio clock
    python sync_test.py --fs 48000            # test at native audio rate
    python sync_test.py --latency low         # try low-latency mode
    python sync_test.py --save clicktrack.wav

Requires: numpy, matplotlib, sounddevice
"""

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
import sounddevice as sd


def make_clicks(fs, duration):
    """10 ms decaying 1 kHz ping at every whole second (visible AND audible)."""
    n = int(duration * fs)
    x = np.zeros(n)
    ping = int(0.010 * fs)
    tt = np.arange(ping) / fs
    burst = np.sin(2 * np.pi * 1000.0 * tt) * np.exp(-tt / 0.002)
    for k in range(int(duration)):
        i = int(k * fs)
        if i + ping <= n:
            x[i:i + ping] = burst
    return x


def main():
    p = argparse.ArgumentParser(description="Sound/graph sync diagnostics.")
    p.add_argument("--duration", type=float, default=30.0,
                   help="length of the click track [s] (default 30)")
    p.add_argument("--fs", type=int, default=4000,
                   help="sample rate [Hz] (default 4000, like the PCG data)")
    p.add_argument("--clock", choices=["wall", "stream"], default="wall",
                   help="clock driving the cursor (default wall)")
    p.add_argument("--latency", choices=["default", "low", "high"],
                   default="default",
                   help="sounddevice latency mode (default: library default)")
    p.add_argument("--save", type=str, default=None,
                   help="also write the click track to this .wav file")
    args = p.parse_args()

    fs = args.fs
    x = make_clicks(fs, args.duration)
    if args.save:
        from scipy.io import wavfile
        wavfile.write(args.save, fs, (x * 32767.0).astype(np.int16))
        print(f"wrote {args.save}")

    t = np.arange(len(x)) / fs
    fig, ax = plt.subplots(figsize=(12, 4))
    step = max(1, len(t) // 4000)
    ax.plot(t[::step], x[::step], lw=0.6, color="tab:blue",
            label="click track (1 ping per second)")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Amplitude [-]")
    ax.set_xlim(0, args.duration)
    ax.set_title(f"Sync test: Fs = {fs} Hz, cursor clock = {args.clock}")
    ax.grid(True, alpha=0.3)
    line, = ax.plot([], [], color="red", lw=1.5, label="playback cursor")
    ax.legend(loc="upper right")

    plt.pause(0.01)                       # show window while silent
    if args.latency != "default":
        sd.default.latency = args.latency
    sd.play(x, fs)
    stream = sd.get_stream()
    print(f"stream latency: {stream.latency * 1000:.1f} ms, "
          f"fs = {stream.samplerate} Hz")

    duration = len(x) / fs
    t0 = time.perf_counter()
    next_report = 1.0
    try:
        while True:
            t_wall = time.perf_counter() - t0
            t_stream = stream.time if stream is not None else None
            t_cur = t_wall if args.clock == "wall" else (t_stream or 0.0)
            if t_cur >= duration:
                break
            line.set_data([t_cur, t_cur], [-1.1, 1.1])
            if t_wall >= next_report and t_stream is not None:
                lag_ms = (t_stream - t_wall) * 1000.0
                print(f"t_wall = {t_wall:6.2f} s   t_stream = {t_stream:6.2f} s"
                      f"   lag = {lag_ms:+8.1f} ms")
                next_report += 1.0
            plt.pause(0.03)
    except Exception:
        sd.stop()
        raise
    finally:
        sd.stop()
    print("Done. Compare: does each ping sound exactly when the cursor "
          "crosses its spike?")
    plt.show()


if __name__ == "__main__":
    main()
