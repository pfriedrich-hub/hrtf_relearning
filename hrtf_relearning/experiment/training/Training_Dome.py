"""
Dome loudspeaker training ("coin game").

Class-based port of the original `training_dome.py` script, brought in line with
the rest of the experiment package: `Subject` persistence, per-trial pose traces,
the shared target helpers, and the MetaMotion sensor used by `Localization_dome`
and `Training_AR`.

What is deliberately UNCHANGED
------------------------------
Stimulus playback on the processors is exactly the old circuit and the old tag
protocol (`play_buf_pulse.rcx` on both RX8s):

    source      1 -> pulse-train buffer, 0 -> goal-sound buffer
    data        pulse-train stimulus            (via freefield.set_signal_and_speaker)
    playbuflen  its length                      (via freefield.set_signal_and_speaker)
    chan        analog channel of the target speaker, 99 on the other processor
    interval    inter-pulse interval in ms, updated continuously from head pose
    goal_data   coin / coins / buzzer sound
    goal_len    its length
    goal_playback  read to wait for the goal sound to finish
    zBusA       start the pulse train      zBusB   goal sound / interrupt

The circuit itself lives in `experiment/training/rcx/` -- the freefield package
has no pulse circuit, so it is kept with the game that needs it.

What changed relative to the old script
---------------------------------------
* Class with a session -> game -> trial structure identical to `Training_AR`, so
  trials land in `subject.trials` in the schema `training_analysis` expects.
* Head pose from `misc.meta_motion` (BLE MetaMotion) instead of the freefield
  sensor, so the RP2/arduino circuit is no longer needed. The sensor is
  recalibrated at the start of every trial, as before.
* The full head trajectory of every trial is recorded (`pose_trace`).
* No trial or game time limit. A game presents every speaker of the region
  `n_repeats` times (default twice) in random order, consecutive targets at
  least `min_dist` apart; a trial lasts until the target is found, or until the
  experimenter skips it with Esc.
* `goal_len` is now written together with every `goal_data` (the old script wrote
  it once, so `coins.wav` played truncated to the length of `coin.wav`), and the
  goal sounds are converted to mono at the playback rate before they are written
  (`coin.wav` and `hi_score.wav` are 44.1 kHz stereo, so the old script sent an
  interleaved buffer to the mono goal tag -- half the sound, wrong pitch).
* A fresh pink noise token is generated for every trial, so a speaker cannot be
  recognised by its token. Playback stays uncalibrated (`equalize=False`), as in
  the old script, because no whole-dome equalization is currently measured --
  set `equalize=True` once one exists, so that per-speaker level differences
  stop being a non-spatial cue to the target.
* The old 3 degree azimuth "freebie" in the distance metric is gone; the target
  window is a plain circular-azimuth / linear-elevation distance, identical to
  the one used in AR, so the two conditions are comparable.
* Dome high scores are kept in `subject.highscore_dome`, separate from the AR
  `subject.highscore` shown on the training scoreboard -- the two conditions are
  not equally difficult, so one number for both would be meaningless.

Quick selection
---------------
Edit the config block below (or set the environment variables) and run:

    python -m hrtf_relearning.experiment.training.Training_Dome

`REGION` picks the target area -- 'dome' (all speakers) or 'midline' (the az 0
column) -- and `SETTINGS` overrides any game parameter. From a console or
protocol cell:

    from hrtf_relearning.experiment.misc.Subject import Subject
    from hrtf_relearning.experiment.training.Training_Dome import TrainingDome

    training = TrainingDome(Subject('AH'), region='midline',
                            settings={'n_repeats': 2, 'target_size': 5})
    training.run()

Targets are balanced, not weighted: every speaker of the region comes up
exactly `n_repeats` times per game, whatever the last localization run showed.
"""
import datetime
import logging
import os
import time
from pathlib import Path

import numpy
import slab
import freefield
# read_speaker_table() reads the module-level SETUP of freefield.freefield;
# `import freefield` only exposes a copy of it (star import in __init__),
# so the module itself is needed to select a table before initialize().
from freefield import freefield as freefield_core
from pynput import keyboard

from hrtf_relearning.experiment.misc import meta_motion
from hrtf_relearning.experiment.misc.response_pad import get_pad
from hrtf_relearning.experiment.misc.Subject import Subject
from hrtf_relearning.experiment.training.training_helpers.pulse import distance_to_interval
from hrtf_relearning.utils import paths
from hrtf_relearning.utils.pose_trace import pack_trace
from hrtf_relearning.experiment.localization.localization_helpers.stimulus import (
    draw_ripple_shape, apply_spectral_shape)

# ==================== quick config ====================
# SUBJECT_ID = os.environ.get('TRAINING_SUBJECT_ID', 'test')
# REGION = os.environ.get('TRAINING_REGION', 'dome')      # 'dome' | 'midline'
# SETTINGS = {}       # e.g. {'n_repeats': 2, 'target_size': 5}
SUBJECT_ID = 'NW'
REGION = 'midline'      # 'dome' | 'midline'
SETTINGS = {}       # e.g. {'n_repeats': 2, 'target_size': 5}
# ======================================================

# TDT playback rate. The stimulus is synthesised with slab, whose module default
# is 8000 Hz -- see the same note in Localization_dome.
SAMPLERATE = 48828

# Length of the pulse-train noise token. Trials are open-ended, so the token is
# not matched to a trial length: the circuit's SerSource loops over it for as
# long as the trial runs. 10 s stays inside the circuit's data buffer
# (Size=500000 samples = 10.24 s at 48828 Hz).
STIM_DURATION = 10.0    # s

# Pulse-train circuit. It is not part of the freefield package (which has no
# pulse circuit at all), so it is kept next to the game that needs it. The
# freefield rcx folder is still searched, in case the rig has a newer copy there.
RCX_PULSE = 'play_buf_pulse.rcx'
RCX_DIR = Path(__file__).resolve().parent / 'rcx'

# Marks the processors as configured for this game, so re-running the class in an
# open console does not re-initialize, but coming from a localization block
# (mode 'play_rec', i.e. play_buf.rcx without the pulse tags) does.
PROCESSOR_MODE = 'training_dome'

# Target areas. Elevation is capped at +-37.5 degrees: the +-50 degree midline
# speakers are outside the HRIR recording grid. (0, 0) is never a target -- it is
# the pose the sensor is calibrated to at trial start, so it would be an
# instant hit.
REGIONS = {
    'dome':    dict(azimuth_range=(-52.5, 52.5), elevation_range=(-37.5, 37.5), min_dist=30),
    # midline: the task is purely vertical, so the window is narrowed on
    # elevation only (target_size stays the azimuth half-width), every hit is
    # worth one point, and the game ends without the high-score / buzzer sound.
    'midline': dict(azimuth_range=(0, 0),        elevation_range=(-37.5, 37.5), min_dist=25,
                    target_size_el=1, double_score=False, game_over_sounds=False,
                    ignore_azimuth=True),
}

# Outside the target window the pulse train never goes continuous: with a
# narrowed elevation window the head can be within `target_size` of the target
# while still outside the window, and the 'ar' map would otherwise play the
# "on target" sound there without a score following it.
MIN_OUTSIDE_INTERVAL = 50   # ms

DEFAULT_SETTINGS = dict(
    target_size=4,          # deg, radius of the target window
    target_size_el=None,    # deg, elevation half-height of the window; None ->
                            # circular window of radius target_size. When set,
                            # the window is a box: |d_az| <= target_size and
                            # |d_el| <= target_size_el
    target_time=0.5,        # s the pose must stay inside the window to score
    ignore_azimuth=False,   # True -> the sensor's azimuth is ignored: distance,
                            # pulse rate and window use elevation only
    n_repeats=2,            # presentations of every speaker per game (random order);
                            # no trial or game time limit -- a trial runs until
                            # the target is found or Esc skips it
    score_time=3,           # s below which a hit is worth 2 points instead of 1
    double_score=True,      # False -> every hit is worth 1 point
    game_over_sounds=True,  # False -> no high-score / buzzer sound at game end
    min_dist=None,          # deg between consecutive targets (None -> region default)
    # distance law -- see training_helpers.pulse
    pulse_map='ar',         # 'ar' (same mapping as Training_AR) | 'legacy'
    max_pulse_interval=None,  # ms at the far end (None -> mapping default)
    min_pulse_interval=None,  # ms closest to the target ('ar' mapping only)
    # No whole-dome equalization measured at the moment, so the pulse train goes
    # out uncalibrated, exactly as in the old script. Set True once a dome
    # calibration exists: per-speaker level differences are otherwise a
    # non-spatial cue to the target.
    equalize=False,
    stim_level=None,        # dB; None -> level of the raw pinknoise, as in the old script
    # 'noise' | 'ripple'. 'ripple' re-colours each trial's noise token by a new
    # random smooth spectral shape (the localization ripple draw), so every
    # pulse of a trial shares one source spectrum and the next trial gets a new
    # one -- the same once-per-trial variation as Training_AR. Logged per trial
    # as trial['stim_params'].
    stim='noise',
    stim_settings=None,     # e.g. {'rms_tilt': 3}; rms_tilt defaults to 3
    verbose=True,           # live head-pose readout in the console
)


def angular_distance(pose, target):
    """Distance in degrees between two (azimuth, elevation) pairs, azimuth circular."""
    d_az = (float(pose[0]) - float(target[0]) + 180.0) % 360.0 - 180.0
    d_el = float(pose[1]) - float(target[1])
    return float(numpy.hypot(d_az, d_el))


class TrainingDome:
    """Sound localization training in the dome, with real loudspeakers.

    A pulse train plays from the target speaker; the interval shortens as the
    subject turns towards it and goes continuous inside the target window.
    Holding the pose there for `target_time` scores a coin (two coins if it took
    less than `score_time`). There is no time limit: a game presents every
    speaker of the region `n_repeats` times in random order, and each trial
    lasts until the target is found (Esc skips it). Several games make a
    session.

    Parameters
    ----------
    subject : Subject
    region : str
        Key of `REGIONS`: 'dome' (all speakers) or 'midline' (the az 0 column).
    settings : dict, optional
        Overrides for `DEFAULT_SETTINGS` (target_size, target_time, n_repeats,
        score_time, min_dist, pulse_map, equalize, ...).
    """

    def __init__(self, subject, region=REGION, settings=None):
        if region not in REGIONS:
            raise ValueError(f"region must be one of {list(REGIONS)}, got {region!r}")
        self.subject = subject
        self.region = region
        self.session_id = datetime.datetime.now().strftime('%d.%m_%H.%M')

        area = REGIONS[region]
        self.settings = dict(DEFAULT_SETTINGS, **area, **(settings or {}))
        if self.settings['min_dist'] is None:
            self.settings['min_dist'] = area['min_dist']
        # aliases the shared target helpers expect
        self.settings['az_range'] = self.settings['azimuth_range']
        self.settings['ele_range'] = self.settings['elevation_range']
        self.settings['region'] = region

        # see SAMPLERATE -- must happen before any stimulus is synthesised
        slab.set_default_samplerate(SAMPLERATE)
        self.stim_duration = STIM_DURATION

        self.target = [0.0, 0.0]        # (az, el) of the current target
        self.motion_sensor = None
        self._interval_written = None
        self._sounds = {}
        self._stim_params = None        # ripple draw of the armed trial

        self.speakers = self._select_speakers()
        self._check_min_dist()
        logging.info('Dome training | region %r | %d target speakers | az=%s el=%s',
                     region, len(self.speakers), self.settings['az_range'],
                     self.settings['ele_range'])

    # ------------------------------------------------------------ setup
    def _select_speakers(self):
        """Speakers of the dome table inside the region, minus (0, 0).

        Reads the table directly (rather than freefield.SPEAKERS) so the target
        set is known before the processors are initialized. Playback always goes
        through `speaker.index`, so the equalization loaded into the global
        speaker list on initialize() is the one that gets applied.
        """
        previous_setup = freefield_core.SETUP
        freefield_core.SETUP = 'dome'     # read_speaker_table() reads the global
        try:
            table = freefield_core.read_speaker_table()
        finally:
            freefield_core.SETUP = previous_setup
        az_lo, az_hi = sorted(self.settings['azimuth_range'])
        el_lo, el_hi = sorted(self.settings['elevation_range'])
        speakers = [s for s in table
                    if az_lo <= s.azimuth <= az_hi and el_lo <= s.elevation <= el_hi
                    and not (s.azimuth == 0 and s.elevation == 0)]
        if not speakers:
            raise ValueError(f'No dome speakers in region {self.region!r}.')
        return speakers

    def _check_min_dist(self):
        """Fail fast if a speaker has no partner far enough away.

        A min_dist that no pair of speakers satisfies makes every schedule
        impossible, so say so here rather than at the start of a game.
        """
        min_dist = self.settings['min_dist']
        positions = [(s.azimuth, s.elevation) for s in self.speakers]
        for p in positions:
            if not any(angular_distance(p, q) >= min_dist for q in positions):
                raise ValueError(
                    f'min_dist={min_dist} deg is too large for region {self.region!r}: '
                    f'speaker at {p} has no target that far away. Lower min_dist.')

    @staticmethod
    def _pulse_circuit():
        """Path of the pulse-train circuit: training/rcx first, then the freefield package."""
        candidates = [RCX_DIR / RCX_PULSE,
                      Path(freefield.DIR) / 'data' / 'rcx' / RCX_PULSE]
        for candidate in candidates:
            if candidate.exists():
                return str(candidate)
        raise FileNotFoundError(
            f'Could not find the pulse-train circuit {RCX_PULSE}. Looked in: '
            + ', '.join(str(c) for c in candidates))

    def _init_processors(self):
        if freefield.PROCESSORS.mode != PROCESSOR_MODE:
            circuit = self._pulse_circuit()
            freefield.initialize('dome', device=[['RX81', 'RX8', circuit],
                                                 ['RX82', 'RX8', circuit]],
                                 sensor_tracking=False)
            freefield.PROCESSORS.mode = PROCESSOR_MODE

    def _load_sounds(self):
        """Coin / double coin / buzzer / high score, played from the goal buffer.

        The goal tag is a single mono buffer, so stereo files have to be mixed
        down before they are written -- freefield flattens a 2-D array, which
        would send an interleaved stream to the processor.
        """
        levels = {'coin': 70, 'coins': 70, 'buzzer': 75, 'hi_score': 70}
        for name, level in levels.items():
            sound = slab.Sound(paths.SOUNDS_DIR / f'{name}.wav')
            if sound.n_channels > 1:
                sound = slab.Sound(sound.data.mean(axis=1), samplerate=sound.samplerate)
            if sound.samplerate != SAMPLERATE:
                sound = sound.resample(SAMPLERATE)
            sound.level = level
            self._sounds[name] = sound

    @staticmethod
    def _init_sensor():
        device = meta_motion.get_device()
        state = meta_motion.State(device)
        return meta_motion.Sensor(state)

    # ------------------------------------------------------------ session
    def run(self, n_games=None):
        """Play games until Esc at the play-again prompt (or `n_games` are done)."""
        self._init_processors()
        self._load_sounds()
        self.motion_sensor = self._init_sensor()
        games_played = 0
        try:
            while n_games is None or games_played < n_games:
                games_played += 1
                print(f'\n=== {self.subject.id} | {self.region} | game {games_played} ===')
                # Start prompt for the first game only; afterwards the
                # play-again press below already starts the next game.
                if games_played == 1:
                    print(f"{get_pad().label('START')}: start   |   Esc: quit")
                    if self.wait_for_key('START') == 'esc':
                        games_played -= 1
                        break
                self.play_game(games_played)
                if n_games is not None and games_played >= n_games:
                    break
                print(f"\n{get_pad().label('START')}: play again   |   Esc: end session")
                if self.wait_for_key('START') == 'esc':
                    break
        except KeyboardInterrupt:
            print('\nInterrupted -- ending session.')
        finally:
            self._silence()
            try:
                self.motion_sensor.halt()
            except Exception:
                logging.exception('Could not disconnect the motion sensor')
            logging.info('Dome training session ended after %d game(s).', games_played)

    def play_game(self, game_idx):
        """One game: every speaker `n_repeats` times, in random order. Returns the total score."""
        schedule = self.make_schedule()
        n_trials = len(schedule)
        game_timer, total = 0.0, 0
        game_start_wall = time.time()
        for trial_in_game, target in enumerate(schedule, start=1):
            self.target = [float(target[0]), float(target[1])]
            logging.info('Target: azimuth %.1f, elevation %.1f', *self.target)
            # arm the speaker before the prompt: writing the stimulus takes a
            # moment, and it must not sit between calibration and playback
            speaker = self.speaker_at(self.target)
            self._arm_speaker(speaker)
            print(f"\nTrial {trial_in_game}/{n_trials}"
                  f" | look at the center speaker and press {get_pad().label('A')} (Esc: end game)")
            if self.wait_for_key('A') == 'esc':
                break
            self.motion_sensor.calibrate()
            game_timer, score = self.play_trial(
                speaker=speaker, trial_idx=len(self.subject.trials), game_idx=game_idx,
                trial_in_game=trial_in_game, game_start_wall=game_start_wall,
                game_timer=game_timer)
            total += score
        self._game_over(game_idx, total)
        return total

    def _game_over(self, game_idx, total):
        highscore = int(getattr(self.subject, 'highscore_dome', 0))
        if total > highscore:
            self.subject.highscore_dome = int(total)
            self.subject.write()
            print(f'\nGame {game_idx} over | {total} points -- new high score!')
            if self.settings['game_over_sounds']:
                self._play_goal_sound('hi_score')
        else:
            print(f'\nGame {game_idx} over | {total} points (high score {highscore})')
            if self.settings['game_over_sounds']:
                self._play_goal_sound('buzzer')

    # ------------------------------------------------------------ trial
    def make_schedule(self, max_attempts=1000):
        """Target order of one game: every speaker `n_repeats` times, shuffled.

        Consecutive targets are at least `min_dist` apart. The order is built
        greedily -- each step draws among the speakers far enough from the last
        one, weighted by how many presentations they have left, so the end of
        the list does not jam -- and restarted if it runs into a dead end. If no
        such order turns up, it falls back to a plain shuffle with only direct
        repeats of a speaker avoided, and says so.
        """
        n_repeats = int(self.settings['n_repeats'])
        min_dist = self.settings['min_dist']
        positions = [(float(s.azimuth), float(s.elevation)) for s in self.speakers]
        for _ in range(max_attempts):
            remaining = {p: n_repeats for p in positions}
            order, previous = [], None
            while remaining:
                candidates = [p for p in remaining
                              if previous is None or angular_distance(p, previous) >= min_dist]
                if not candidates:
                    break
                weights = numpy.array([remaining[p] for p in candidates], dtype=float)
                previous = candidates[numpy.random.choice(len(candidates), p=weights / weights.sum())]
                order.append(previous)
                remaining[previous] -= 1
                if not remaining[previous]:
                    del remaining[previous]
            else:
                return order
        logging.warning('No order with min_dist=%s deg found in %d attempts -- '
                        'shuffling with only direct repeats avoided.', min_dist, max_attempts)
        order = positions * n_repeats
        for _ in range(max_attempts):
            numpy.random.shuffle(order)
            if all(a != b for a, b in zip(order, order[1:])):
                break
        return order

    def play_trial(self, speaker, trial_idx, game_idx, trial_in_game, game_start_wall, game_timer):
        """One target presentation, on the speaker armed by `_arm_speaker`.

        No time limit: the trial ends when the target is found, or when Esc is
        pressed (skipped, scores 0). Returns (game_timer, score).
        """
        trace, score, count_down, on_target_since = [], 0, False, 0.0
        skip = {}

        def on_press(key):
            if key == keyboard.Key.esc:
                skip['esc'] = True
                return False

        skip_listener = keyboard.Listener(on_press=on_press)
        skip_listener.start()
        self._write_interval(self.motion_sensor.get_pose())
        freefield.play(kind='zBusA', proc='all')     # start the pulse train

        t0 = time.time()
        while True:
            now = time.time()
            trial_timer = now - t0
            pose = self.motion_sensor.get_pose()
            trace.append((now, float(pose[0]), float(pose[1])))
            distance = self._distance(pose)
            self._write_interval(pose)
            if self.settings['verbose']:
                print(f'head pose: azimuth {pose[0]:6.1f}, elevation {pose[1]:6.1f}'
                      f' | distance {distance:5.1f}', end='\r', flush=True)

            if self.in_window(pose):
                if not count_down:
                    on_target_since, count_down = now, True
            else:
                count_down = False

            if count_down and now - on_target_since >= self.settings['target_time']:
                score = (2 if self.settings['double_score']
                         and trial_timer <= self.settings['score_time'] else 1)
                print(f'\nScore! {score}')
                self._play_goal_sound('coins' if score == 2 else 'coin')
                break
            if skip.get('esc'):
                print('\nSkipped.')
                freefield.play(kind='zBusB', proc='all')   # interrupt the pulse train
                break
            time.sleep(0.02)

        skip_listener.stop()
        t1 = time.time()
        game_timer += t1 - t0
        # float32 (t - pose_t0, yaw, pitch); read back with utils.pose_trace.get_trace
        pose, pose_t0 = pack_trace(trace)
        self._store_trial(dict(
            trial_idx=int(trial_idx),
            game_idx=int(game_idx),
            trial_in_game=int(trial_in_game),
            game_start_time=float(game_start_wall),
            session_id=self.session_id,
            t_start=float(t0),
            t_end=float(t1),
            trial_duration=float(t1 - t0),
            game_clock=float(game_timer),
            duration=float(game_timer),          # legacy alias (== game_clock)
            target=(float(self.target[0]), float(self.target[1])),
            pose_trace=pose,
            pose_t0=pose_t0,
            score=int(score),
            reached_target=bool(score > 0),
            skipped=bool(skip.get('esc')),
            # dome specific
            condition='dome',
            region=self.region,
            speaker=int(speaker.index),
            stim=self.settings['stim'],
            stim_params=self._stim_params,
            settings=dict(self.settings),
            # this trial's tracker zero, see meta_motion.Sensor.calibrate
            calibration=dict(getattr(self.motion_sensor, 'last_calibration', None) or {}) or None,
        ))
        return game_timer, score

    def _store_trial(self, trial):
        if 0 <= trial['trial_idx'] < len(self.subject.trials):
            self.subject.trials[trial['trial_idx']] = trial     # resumed run
        else:
            self.subject.trials.append(trial)
        self.subject.write()

    # ------------------------------------------------------------ processors
    def speaker_at(self, target):
        """Speaker of the region closest to (az, el); the target is one of them."""
        distances = [angular_distance(target, (s.azimuth, s.elevation)) for s in self.speakers]
        nearest = int(numpy.argmin(distances))
        if distances[nearest] > 0.1:
            raise ValueError(f'No dome speaker at {tuple(target)}.')
        return self.speakers[nearest]

    def _make_stim(self):
        stim = slab.Sound.pinknoise(duration=self.stim_duration)
        self._stim_params = None
        if self.settings['stim'] == 'ripple':
            ss = self.settings['stim_settings'] or {}
            coeffs, self._stim_params = draw_ripple_shape(
                rms_tilt=float(ss.get('rms_tilt', 3.0)), rms_cue=float(ss.get('rms_cue', 0.0)))
            stim = apply_spectral_shape(stim, coeffs)
        elif self.settings['stim'] != 'noise':
            raise ValueError(f"stim must be 'noise' or 'ripple', got {self.settings['stim']!r}")
        if self.settings['stim_level'] is not None:
            stim.level = self.settings['stim_level']
        return stim

    def _arm_speaker(self, speaker):
        """Load a fresh pulse-train stimulus and route it to the target speaker.

        A new noise token every trial, so the subject cannot learn a speaker by
        its token. set_signal_and_speaker writes data/playbuflen/chan exactly as
        every other dome experiment does; only `source` is specific to the pulse
        circuit. With `equalize=True` it raises if the speakers carry no
        equalization, rather than playing something uncalibrated unnoticed.
        """
        freefield.set_signal_and_speaker(signal=self._make_stim(), speaker=speaker.index,
                                        equalize=self.settings['equalize'])
        freefield.write(tag='source', value=1, processors=['RX81', 'RX82'])
        self._interval_written = None

    def _distance(self, pose):
        """Pose-to-target distance; elevation only with `ignore_azimuth`."""
        if self.settings.get('ignore_azimuth'):
            return abs(float(pose[1]) - self.target[1])
        return angular_distance(pose, self.target)

    def in_window(self, pose):
        """True if `pose` is inside the target window (see `target_size_el`)."""
        el_size = self.settings.get('target_size_el')
        if self.settings.get('ignore_azimuth'):
            return self._distance(pose) <= (el_size if el_size is not None
                                            else self.settings['target_size'])
        if el_size is None:
            return angular_distance(pose, self.target) <= self.settings['target_size']
        d_az = (float(pose[0]) - self.target[0] + 180.0) % 360.0 - 180.0
        d_el = float(pose[1]) - self.target[1]
        return abs(d_az) <= self.settings['target_size'] and abs(d_el) <= el_size

    def _write_interval(self, pose):
        """Update the inter-pulse interval on the processors (ms), if it changed.

        0 (continuous) exactly when the pose is inside the scoring window, so
        the cue cannot say "on target" where no score can follow.
        """
        if self.in_window(pose):
            interval = 0.0
        else:
            distance = self._distance(pose)
            # with a narrowed elevation window, start the ramp at ITS edge, or
            # the pulse sits flat between target_size_el and target_size
            ramp = self.settings
            if self.settings.get('target_size_el') is not None:
                ramp = dict(self.settings, target_size=self.settings['target_size_el'])
            interval = max(distance_to_interval(distance, ramp), MIN_OUTSIDE_INTERVAL)
        if self._interval_written is None or abs(interval - self._interval_written) >= 1:
            freefield.write(tag='interval', value=interval, processors=['RX81', 'RX82'])
            self._interval_written = interval

    def _play_goal_sound(self, name, timeout=5.0):
        sound = self._sounds[name]
        freefield.write(tag='goal_data', value=sound.data, processors=['RX81', 'RX82'])
        freefield.write(tag='goal_len', value=sound.n_samples, processors=['RX81', 'RX82'])
        freefield.write(tag='source', value=0, processors=['RX81', 'RX82'])
        freefield.play(kind='zBusB', proc='all')
        deadline = time.time() + timeout
        while freefield.read('goal_playback', processor='RX81', n_samples=1):
            if time.time() > deadline:
                logging.warning('Goal sound %r did not finish within %.1f s.', name, timeout)
                break
            time.sleep(0.05)

    def _silence(self):
        """Stop the pulse train and leave the buffer switched to the goal sound."""
        try:
            freefield.write(tag='source', value=0, processors=['RX81', 'RX82'])
            freefield.play(kind='zBusB', proc='all')
        except Exception:
            logging.debug('Could not silence the processors.', exc_info=True)

    # ------------------------------------------------------------ input
    @staticmethod
    def wait_for_key(button='A', keys=('enter', 'esc')):
        """Block until the participant responds or Esc; returns 'enter' or 'esc'.

        With the gamepad connected, `button` (A or START) is the response and
        Enter is ignored; without one (the freefield PC) Enter is, as before.
        Esc is always the keyboard (global listener, unchanged)."""
        pad = get_pad()
        pressed = {}

        def on_press(key):
            if key == keyboard.Key.enter and 'enter' in keys and not pad.available:
                pressed['key'] = 'enter'
                return False
            if key == keyboard.Key.esc and 'esc' in keys:
                pressed['key'] = 'esc'
                return False

        with keyboard.Listener(on_press=on_press) as listener:
            def on_button():
                pressed.setdefault('key', 'enter')
                listener.stop()

            if pad.available:
                pad.on_press(button, on_button)
            try:
                listener.join()
            finally:
                if pad.available:
                    pad.remove(button, on_button)
        return pressed.get('key', 'enter')


# ==================== main ====================
if __name__ == '__main__':
    logging.getLogger().setLevel('INFO')
    TrainingDome(Subject(SUBJECT_ID), region=REGION, settings=SETTINGS).run()
