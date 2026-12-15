"""
Rebuild a headphone equalization filter from a subset of the saved raw repeats
(REC_DIR/<id>/<hp>_hp_repeats.npz), e.g. when one repeat is bad (mic fell out).

Self-contained copy of the calibrate_headphones() processing (chirp,
compute_headphone_equalization with beta=0.01, n_samp_out=1024, save as npz),
so it does not import calibrate_headphones.py. The previous
<hp>_equalization.npz is kept as <hp>_equalization_all_repeats.npz.
"""
import shutil
from pathlib import Path
import numpy
import pyfar
import slab

SUB_ID = 'CA'
HP_ID = 'DT990'
KEEP = [0, 1]            # 0-based repeat indices to average (repeat 2 = mic fell out)

REC_DIR = Path(__file__).resolve().parents[3] / 'data' / 'hrtf' / 'rec'

# --- identical to calibrate_headphones.py config ---
fs = 48828
LEVEL = 70
LOW_CUTOFF = 20
HIGH_CUTOFF = fs / 2
CHIRP_DURATION = 1.0
RAMP_DURATION = .001
BETA = 0.01              # value calibrate_headphones() passes
N_SAMP_OUT = 1024
slab.set_default_samplerate(fs)


def generate_chirp():
    signal = slab.Binaural.chirp(duration=CHIRP_DURATION, level=LEVEL,
                                 from_frequency=LOW_CUTOFF, to_frequency=HIGH_CUTOFF,
                                 kind="logarithmic")
    return signal.ramp('both', RAMP_DURATION)


def compute_headphone_equalization(recording, excitation, beta, n_samp_out=1024):
    hp_raw = pyfar.Signal(recording.data.T, recording.samplerate)
    sig = pyfar.Signal(excitation.data.T, excitation.samplerate)
    signal_inv = pyfar.dsp.regularized_spectrum_inversion(sig, frequency_range=(60, HIGH_CUTOFF))
    hp_ir = hp_raw * signal_inv
    hp_ir.time *= 1 / numpy.max(hp_ir.time)
    onset = pyfar.dsp.find_impulse_response_start(hp_ir, threshold=20)
    shift_s = 0.01 - onset / hp_ir.sampling_rate
    hp_ir = pyfar.dsp.time_shift(hp_ir, shift_s, unit="s")
    reg = pyfar.dsp.filter.low_shelf(pyfar.signals.impulse(hp_ir.n_samples), 60, 20, 2)
    reg = pyfar.dsp.filter.high_shelf(reg, 6000, 20, 2) * 0.1
    hp_inv_reg = pyfar.dsp.regularized_spectrum_inversion(hp_ir, (0, 20e3), regu_final=reg.freq * beta)
    hp_inv_reg = pyfar.dsp.minimum_phase(hp_inv_reg, truncate=False)
    return pyfar.dsp.time_window(hp_inv_reg, [0, n_samp_out - 1], shape="right",
                                 window='boxcar', crop='window')


rec_dir = REC_DIR / SUB_ID
npz = numpy.load(rec_dir / f"{HP_ID}_hp_repeats.npz")
repeats = npz['repeats']                     # (n_rep, n_samples, n_channels)
assert int(npz['samplerate']) == fs, 'repeats were recorded at a different samplerate'
print(f"{repeats.shape[0]} repeats on disk, averaging {KEEP}")

recording = slab.Sound(data=repeats[KEEP].mean(axis=0), samplerate=fs)
eq_filter = compute_headphone_equalization(recording, generate_chirp(), beta=BETA,
                                           n_samp_out=N_SAMP_OUT)

save_path = rec_dir / f"{HP_ID}_equalization.npz"
backup = rec_dir / f"{HP_ID}_equalization_all_repeats.npz"
if save_path.exists() and not backup.exists():
    shutil.copy2(save_path, backup)
    print(f"Old filter backed up to {backup.name}")
numpy.savez(save_path, filter=eq_filter.time.astype("float32"),
            samplerate=numpy.array(eq_filter.sampling_rate))
print(f"New filter written: {save_path}  shape {eq_filter.time.shape}")
