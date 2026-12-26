# EMG recordings during a PER conditioning task

EMG recorded from muscle M17 of the honey bee (*Apis mellifera*) during a proboscis extension reflex (PER)
conditioning task. One bee learned the odor-sucrose association; the other did not.

This work was done at the Neuronal Systems Laboratory, University of Hyderabad, under the supervision of Dr. Joby Joseph.

| Bee that learned | Bee that did not learn |
|---|---|
| ![learned](figures/emg_bee_learnt.png) | ![no learning](figures/emg_bee_no_learning.png) |

## Task

| Event | Time in trial |
|---|---|
| CS: hexanol | 6-10 s |
| US: sucrose reward | delivered at 9 s on training trials (not delivered on test trials) |

- `bee_learnt`: 7 training trials and 2 test trials. Test trials were identical to training trials except that the
  sucrose reward at 9 s was not given.
- `bee_no_learning`: 9 trials.

A conditioned response appears as EMG activity after CS onset and before the reward, i.e. between 6 s and 9 s.

## Figures

Each figure has three panels on a shared time axis, one trace/row/curve per trial (training trials first, then test trials):

1. **Raw EMG**, stacked with a vertical offset.
2. **Spike raster**, one row per trial.
3. **PSTH**, spikes per 100 ms bin, one smooth curve per trial through the bin midpoints.

The blue band marks the CS (hexanol, 6-10 s). The red band marks the sucrose reward window (9-12 s) and is drawn only
on training trials, in each trial's own row; test trials had no reward, so they have no red band. In the PSTH panel,
where trials are superimposed, the red band covers the whole panel.

## Analysis

1. Low-pass filter at 1 kHz (4th-order Butterworth, zero-phase).
2. Baseline = SD of the filtered signal over 0-6 s (before CS onset), after subtracting its median.
3. Spikes = positive peaks above 4 x the baseline SD of that trial.
4. Raster and PSTH are computed from those spike times.

## Data

**The raw recordings are not part of this repository.** `analysis.py` expects them in `data/`:

```
data/
  bee_learnt/        trial_01.bin ... trial_07.bin, test_01.bin, test_02.bin
  bee_no_learning/   trial_01.bin ... trial_09.bin
```

Each file is one trial of raw EMG: big-endian int16, 15 kHz sampling rate, 15 s long.

```python
emg = np.fromfile("data/bee_learnt/trial_01.bin", dtype=">i2")
```

## Run

```
pip install -r requirements.txt
python analysis.py            # or: python analysis.py /path/to/data
```

Figures are saved to `figures/` and shown on screen. A bee whose folder is missing is skipped.

## Notes and limitations

- Two animals, no statistics.
- A dense burst of EMG is counted as many peaks (there is no minimum spacing between spikes), so spike counts
  reflect how intense the activity is as well as how many events there are.
- The detection threshold is set per trial from its own baseline, so thresholds differ between trials.
