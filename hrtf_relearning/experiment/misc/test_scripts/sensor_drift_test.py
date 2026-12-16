"""
Drift test for the MetaMotion head sensor.

Put the sensor down somewhere it cannot move (e.g. the anechoic chamber floor),
run the cells top to bottom. Each run logs the RAW fused Euler angles (no
calibration offset) at the sensor's own update rate for `DURATION_S`, then
reports drift per axis and saves a PNG + NPZ to DOCUMENTATION_DIR/sensor_drift.

How to read the result:
  - yaw drifts, pitch/roll flat  -> heading reference (magnetometer in NDOF,
                                    gyro bias in IMU_PLUS)
  - pitch/roll drift too          -> not magnetic; sensor/firmware issue
  - drift in NDOF but not IMU_PLUS -> magnetic disturbance / uncalibrated mag
"""
#%% parameters
import time
import logging
import datetime
from pathlib import Path
import numpy
import matplotlib.pyplot as plt
from mbientlab.metawear import (libmetawear, SensorFusionMode, SensorFusionData,
                                FnVoid_VoidP_DataP, parse_value)
from hrtf_relearning.experiment.misc import meta_motion
from hrtf_relearning.utils.paths import DOCUMENTATION_DIR

logging.basicConfig(level=logging.INFO)
DURATION_S = 5 * 60        # per run
BASELINE_S = 10            # drift is measured relative to the median of the first 10 s
CAL_POLL_S = 10            # how often to ask the sensor for its calibration state
OUT_DIR = DOCUMENTATION_DIR / "sensor_drift"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def set_mode(sensor, mode):
    """Switch fusion mode properly (stop -> configure -> restart).
    mode: 'NDOF', 'IMU_PLUS', 'M4G' or 'COMPASS'."""
    board = sensor.state.device.board
    libmetawear.mbl_mw_sensor_fusion_stop(board)
    libmetawear.mbl_mw_sensor_fusion_set_mode(board, getattr(SensorFusionMode, mode))
    libmetawear.mbl_mw_sensor_fusion_write_config(board)
    libmetawear.mbl_mw_sensor_fusion_enable_data(board, SensorFusionData.EULER_ANGLE)
    libmetawear.mbl_mw_sensor_fusion_start(board)
    time.sleep(1.0)  # let the filter restart before logging


class CalibrationReader:
    """Reads the fusion calibration state (0 = unreliable ... 3 = high) for
    accelerometer, gyro and magnetometer. Best effort: older firmware does not
    expose it, in which case the run just goes ahead without it."""
    def __init__(self, sensor):
        self.last = None
        self.ok = False
        try:
            self.signal = libmetawear.mbl_mw_sensor_fusion_calibration_state_data_signal(
                sensor.state.device.board)
            self._cb = FnVoid_VoidP_DataP(self._handler)  # keep a reference!
            libmetawear.mbl_mw_datasignal_subscribe(self.signal, None, self._cb)
            self.ok = True
        except Exception as e:
            logging.warning('Calibration state not available: %s', e)

    def _handler(self, ctx, data):
        v = parse_value(data)
        self.last = (getattr(v, 'accelrometer', -1),   # sic, mbientlab spelling
                     getattr(v, 'gyroscope', -1),
                     getattr(v, 'magnetometer', -1))

    def request(self):
        if self.ok:
            libmetawear.mbl_mw_datasignal_read(self.signal)

    def close(self):
        if self.ok:
            libmetawear.mbl_mw_datasignal_unsubscribe(self.signal)


def record(sensor, mode, duration_s=DURATION_S):
    """Log every distinct sensor packet for `duration_s`. Returns dict of arrays."""
    if mode != 'NDOF':  # the sensor comes up in NDOF from meta_motion._connect
        set_mode(sensor, mode)
    cal = CalibrationReader(sensor)
    t, heading, pitch, roll, yaw, cal_log = [], [], [], [], [], []
    state = sensor.state
    last = state.samples
    t0 = time.time()
    next_cal = t0
    logging.info('Recording %s for %d s -- do not touch the sensor', mode, duration_s)
    while (now := time.time()) - t0 < duration_s:
        if now >= next_cal:
            cal.request()
            next_cal += CAL_POLL_S
            if cal.last is not None:
                cal_log.append((now - t0, *cal.last))
        if state.samples == last:
            time.sleep(0.001)
            continue
        last = state.samples
        p = state.pose
        t.append(now - t0)
        heading.append(p.heading); pitch.append(p.pitch)
        roll.append(p.roll); yaw.append(p.yaw)
    cal.close()
    rec = dict(t=numpy.array(t), heading=numpy.array(heading), pitch=numpy.array(pitch),
               roll=numpy.array(roll), yaw=numpy.array(yaw),
               cal=numpy.array(cal_log).reshape(-1, 4), mode=mode)
    logging.info('%d samples (%.1f Hz)', len(t), len(t) / duration_s)
    return rec


def drift_stats(rec):
    """Per axis: total change (last vs first BASELINE_S, medians), linear slope
    (deg/min) and peak-to-peak, all relative to the baseline median. Angles are
    unwrapped so a +-180 crossing does not count as drift."""
    t = rec['t']
    first, last = t < BASELINE_S, t > t[-1] - BASELINE_S
    out = {}
    for ax in ('yaw', 'pitch', 'roll'):
        x = numpy.rad2deg(numpy.unwrap(numpy.deg2rad(rec[ax])))
        x = x - numpy.median(x[first])
        out[ax] = dict(trace=x,
                       total=float(numpy.median(x[last])),
                       slope=float(numpy.polyfit(t / 60, x, 1)[0]),
                       p2p=float(numpy.ptp(x)))
    return out


def report(rec, label):
    stats = drift_stats(rec)
    print(f"\n{label}  ({rec['t'][-1] / 60:.1f} min)")
    print(f"{'axis':>6} {'total [deg]':>12} {'slope [deg/min]':>16} {'p2p [deg]':>10}")
    for ax, s in stats.items():
        print(f"{ax:>6} {s['total']:>12.2f} {s['slope']:>16.3f} {s['p2p']:>10.2f}")
    if len(rec['cal']):
        print('calibration state (acc, gyro, mag; 0-3) first/last:',
              rec['cal'][0, 1:].astype(int), rec['cal'][-1, 1:].astype(int))

    fig, axes = plt.subplots(3 + bool(len(rec['cal'])), 1, sharex=True, figsize=(8, 8))
    for a, (ax, s) in zip(axes, stats.items()):
        a.plot(rec['t'] / 60, s['trace'], lw=0.8)
        a.set_ylabel(f'{ax} [deg]')
        a.set_title(f"{ax}: total {s['total']:.2f} deg, {s['slope']:.3f} deg/min",
                    fontsize=9, loc='left')
    if len(rec['cal']):
        for i, name in enumerate(('acc', 'gyro', 'mag')):
            axes[3].step(rec['cal'][:, 0] / 60, rec['cal'][:, i + 1], where='post', label=name)
        axes[3].set_ylabel('cal state'); axes[3].set_ylim(-0.2, 3.2); axes[3].legend(fontsize=8)
    axes[-1].set_xlabel('time [min]')
    fig.suptitle(label)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f'{label}.png', dpi=120)
    numpy.savez(OUT_DIR / f'{label}.npz', **{k: v for k, v in rec.items()})
    plt.show()
    print('saved to', OUT_DIR / f'{label}.png')
    return stats


def label_for(sensor, mode):
    mac = sensor.state.device.address.replace(':', '')[-4:]
    return f"drift_{mac}_{mode}_{datetime.datetime.now():%Y-%m-%d_%H-%M}"


#%% connect (if both sensors are on, it asks which MAC to use)
sensor = meta_motion.Sensor(meta_motion.State(meta_motion.get_device()))
time.sleep(2)

#%% run 1: NDOF (what the experiment uses)
rec_ndof = record(sensor, 'NDOF')
stats_ndof = report(rec_ndof, label_for(sensor, 'NDOF'))

#%% run 2: IMU_PLUS (no magnetometer) -- contrast run
rec_imu = record(sensor, 'IMU_PLUS')
stats_imu = report(rec_imu, label_for(sensor, 'IMU_PLUS'))

#%% back to NDOF and disconnect (next script reconnects in NDOF anyway)
set_mode(sensor, 'NDOF')
sensor.halt()
