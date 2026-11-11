"""Generate only session-rate and six-condition PNGs for the five study mice.

Run: /home/dabin/miniconda3/bin/python plot_all_animals.py
Waveform classification is computed once per mouse and reused by both plots.
"""
import gc

import plot_single_units as units
from plot_session_rates import plot_session_rates
from plot_six_conditions import plot_six_conditions

ANIMAL_IDS = ['M150605_ICTP1', 'M150609_ICTP1', 'M150609_ICTP2',
              'M151020_ICTP1', 'M150823_ICTP2']
SESSION = 1


def plot_all_animals():
    for animal_id in ANIMAL_IDS:
        print(f'=== {animal_id} ===',flush=True)
        classified = units.classify_clusters(animal_id, SESSION)
        plot_session_rates(animal_id, SESSION, classified=classified)
        plot_six_conditions(animal_id, SESSION, classified=classified)
        del classified
        gc.collect()
        print(f'COMPLETE {animal_id}: both PNGs saved',flush=True)


if __name__ == '__main__':
    plot_all_animals()
