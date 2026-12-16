"""One-off backfill of country of birth for participants recorded before
place of birth was collected (2026-11-30). Countries recalled by Paul on
2026-12-03.

Only fills fields that are MISSING: an existing birth_country / birth_city is
never overwritten. birth_city is set to 'not stated' (same convention as
collect_demographics) so later protocol runs don't re-ask for it.
Run once from the repo venv:  python -m hrtf_relearning.experiment.misc.backfill_birth_country
"""
import datetime
from hrtf_relearning.experiment.misc.Subject import Subject

BIRTH_COUNTRY = {
    'FS': 'germany', 'IR': 'chile', 'LS': 'germany', 'NR': 'germany',
    'LGL': 'germany', 'PA': 'germany', 'TE': 'germany', 'AB': 'india',
    'IK': 'germany', 'SK': 'germany', 'AM': 'germany', 'CO': 'germany',
    'MM': 'india', 'KH': 'poland', 'JO': 'ghana', 'PT': 'ghana',
    'ABO': 'germany', 'DG': 'chile', 'ME': 'argentina', 'ABI': 'kenya',
    'AS': 'germany', 'SH': 'india', 'SHE': 'germany', 'GM': 'iran',
}

DRY_RUN = False  # applied 2026-12-03

if __name__ == '__main__':
    now = datetime.datetime.now().isoformat(timespec='seconds')
    for sid, country in BIRTH_COUNTRY.items():
        subject = Subject(sid)
        demo = dict(getattr(subject, 'demographics', None) or {})
        new = {}
        if 'birth_country' not in demo:
            new['birth_country'] = country
        if 'birth_city' not in demo:
            new['birth_city'] = 'not stated'
        if not new:
            print(f"{sid}: already has {demo.get('birth_country')} — skipped")
            continue
        new['updated'] = now
        print(f"{sid}: + {new}")
        if not DRY_RUN:
            subject.demographics = {**demo, **new}
            subject.write()
    if DRY_RUN:
        print("\nDRY RUN — nothing written. Set DRY_RUN = False to apply.")
