"""EMG during a proboscis extension reflex (PER) conditioning task: raw EMG, spike raster and PSTH.

For each bee in data/<bee>/ (files trial_NN.bin and test_NN.bin) this makes one figure with three stacked
panels on a shared time axis, saved to figures/emg_<bee>.png and shown on screen:
  1. raw EMG, one trace per trial (stacked)
  2. spike raster, one row per trial
  3. PSTH, one curve per trial (100 ms bins, smooth curve through the bin midpoints)

Spikes are detected on the 1 kHz low-passed signal as positive peaks above 4 x the baseline SD, where the
baseline is the 0-6 s period before the CS (centered on its median).

usage: python analysis.py [data folder]      (default: ./data)
"""
import glob, os, sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, find_peaks
from scipy.interpolate import PchipInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "data")
FIG_DIR = os.path.join(HERE, "figures")

FS = 15000  # sampling rate (Hz)
CS = (6, 10)  # CS (hexanol) from 6 s to 10 s
REWARD = (9, 12)  # sucrose reward window; shaded on training trials only (not given on test trials)
LOWPASS_HZ = 1000
SOS = butter(4, LOWPASS_HZ, btype="low", fs=FS, output="sos")
BASELINE_END = 6  # baseline = 0-6 s, before CS onset
THRESH_MULT = 4  # spike threshold = 4 x baseline SD
BIN_S = 0.1  # PSTH bin size (s)

BEES = [  # (folder name, title)
    ("bee_learnt", "bee that learned"),
    ("bee_no_learning", "bee that did not learn"),
]


def load_trials(folder):
    """Training trials first, then test trials. Returns a list of dicts with the raw trace and spike times."""
    files = sorted(glob.glob(os.path.join(folder, "trial_*.bin"))) + sorted(glob.glob(os.path.join(folder, "test_*.bin")))
    trials = []
    for path in files:
        stem = os.path.splitext(os.path.basename(path))[0]  # e.g. trial_03
        kind, num = stem.split("_")
        raw = np.fromfile(path, dtype=">i2").astype(float)  # big-endian int16
        filt = sosfiltfilt(SOS, raw)
        base = filt[: BASELINE_END * FS]
        centered = filt - np.median(base)
        thr = THRESH_MULT * base.std()
        spikes, _ = find_peaks(centered, height=thr)
        trials.append(dict(
            name=f"{kind.capitalize()} {int(num)}",
            rewarded=(kind == "trial"),  # test trials had no sucrose
            t=np.arange(len(raw)) / FS,
            raw=raw - np.median(raw[: BASELINE_END * FS]),
            spikes=spikes / FS,
        ))
        print(f"{os.path.basename(folder)} | {trials[-1]['name']}: threshold={thr:.1f}, spikes={len(spikes)}")
    return trials


def make_figure(trials, title):
    n = len(trials)
    names = [tr["name"] for tr in trials]
    colors = plt.cm.tab10(np.arange(n) % 10)
    duration = max(len(tr["raw"]) for tr in trials) / FS
    edges = np.arange(0, duration + BIN_S, BIN_S)
    mids = (edges[:-1] + edges[1:]) / 2
    tfine = np.linspace(mids[0], mids[-1], 20 * len(mids))
    spacing = 2 * max(np.percentile(np.abs(tr["raw"]), 99.9) for tr in trials)

    fig, (ax_emg, ax_ras, ax_psth) = plt.subplots(
        3, 1, figsize=(11, 10), sharex=True, gridspec_kw=dict(height_ratios=[3, 2, 2])
    )
    for i, tr in enumerate(trials):
        ax_emg.plot(tr["t"], tr["raw"] + i * spacing, lw=0.4, color=colors[i])
    ax_emg.set_yticks([i * spacing for i in range(n)])
    ax_emg.set_yticklabels(names)
    ax_emg.set_title(f"Raw EMG - {title}")

    ax_ras.eventplot([tr["spikes"] for tr in trials], colors=colors, linelengths=0.8, linewidths=0.6)
    ax_ras.set_yticks(range(n))
    ax_ras.set_yticklabels(names)
    ax_ras.invert_yaxis()
    ax_ras.set_title("Spike raster")

    for i, tr in enumerate(trials):
        counts, _ = np.histogram(tr["spikes"], bins=edges)
        ax_psth.plot(tfine, PchipInterpolator(mids, counts)(tfine), color=colors[i], lw=1, label=tr["name"])
    ax_psth.set_ylabel("spikes / bin")
    ax_psth.set_xlabel("time (s)")
    ax_psth.set_title("PSTH")
    ax_psth.legend(loc="upper right", ncol=2, fontsize=7)

    for ax in (ax_emg, ax_ras, ax_psth):
        ax.axvspan(*CS, color="tab:blue", alpha=0.15, label="CS (hexanol, 6-10 s)" if ax is ax_emg else None)
    # sucrose reward: shaded only in the rows of rewarded (training) trials; in the PSTH, where trials are
    # superimposed, the whole panel is shaded
    first = True
    for i, tr in enumerate(trials):
        if not tr["rewarded"]:
            continue
        label = "Sucrose (training trials only)" if first else None
        first = False
        ax_emg.fill_between(REWARD, i * spacing - spacing / 2, i * spacing + spacing / 2,
                            color="tab:red", alpha=0.15, lw=0, label=label)
        ax_ras.fill_between(REWARD, i - 0.5, i + 0.5, color="tab:red", alpha=0.15, lw=0)
    if any(tr["rewarded"] for tr in trials):
        ax_psth.axvspan(*REWARD, color="tab:red", alpha=0.10)
    ax_emg.set_ylim(-spacing / 2, (n - 1) * spacing + spacing / 2)
    ax_emg.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    for folder, title in BEES:
        path = os.path.join(DATA_DIR, folder)
        if not os.path.isdir(path):
            print(f"skipping {folder}: {path} not found")
            continue
        fig = make_figure(load_trials(path), title)
        out = os.path.join(FIG_DIR, f"emg_{folder}.png")
        fig.savefig(out, dpi=150)  # overwritten on every run
        print("saved", out)
    plt.show()
