"""
Full-dome loudspeaker localization: every dome speaker as a target, each
presented `targets_per_speaker` times (default 2).

Thin subclass of LocalizationDome -- identical stimulus, response, saving and
plotting; only the target grid differs (all speakers instead of the midline).
Run cell by cell.
"""
# %% imports + class
import numpy
import freefield
# initialize() rebinds the speaker list inside the core module; the package-level
# freefield.SPEAKERS is a stale import-time binding and stays empty.
from freefield import freefield as freefield_core
import hrtf_relearning as hr
from hrtf_relearning.experiment.localization.Localization_dome import LocalizationDome
from hrtf_relearning.experiment.localization.localization_helpers.make_sequence import make_sequence
from hrtf_relearning.experiment.analysis.localization.localization_analysis import (
    plot_localization, plot_elevation_response)
from hrtf_relearning.utils import paths

class LocalizationDomeFull(LocalizationDome):
    """LocalizationDome, but over every dome speaker instead of the midline."""

    def _new_block(self):
        super()._new_block()                      # filename, labels, stim_params
        grid = numpy.array([[s.azimuth, s.elevation] for s in freefield_core.SPEAKERS],
                           dtype=float)
        seq = make_sequence({'kind': 'standard', **self.loc_settings}, grid)
        seq.name, seq.label = self.filename, 'dome_full'
        seq.stim, seq.stim_settings, seq.stim_params = self.stim_type, self.stim_settings, []
        self.sequence = seq


# %% settings
SUBJECT_ID = 'Maria_Free_Ears'
LOC_SETTINGS = {
    'targets_per_speaker': 2,
    'min_distance': 15,
    'stim': 'noise',
    'stim_settings': {'rms_tilt': 3},
    # 'elevation_range': (-37.5, 37.5),   # uncomment to drop the +-50 deg midline speakers
}

# %% run
# the speaker table has to be loaded before the first block is built
freefield.initialize('dome', default='play_rec', sensor_tracking=False)
subject = hr.Subject(SUBJECT_ID)
loc = LocalizationDomeFull(subject, LOC_SETTINGS)
loc.run(n_runs=1)

# %% plot -- run() only reports elevation stats; re-plot with azimuth too
plot_dir = paths.subject_plot_dir(SUBJECT_ID)
plot_localization(loc.sequence, report_stats=['elevation', 'azimuth'], filepath=plot_dir)
plot_elevation_response(loc.sequence, filepath=plot_dir)
