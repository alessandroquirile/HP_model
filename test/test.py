"""
@author: Tommaso Giacometti
"""

import copy
import os
import random
import sys

import pytest

from math import isclose, sqrt

# Use insert(0, ...) so src/ is resolved before any other path entry,
# preventing standard-library or installed packages from shadowing local
# modules with the same name.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

import protein as p

from config import Configuration
from geometry import get_distance, generate_linear_fold
from validation import is_valid_fold, is_valid_sequence
from transforms import tail_fold, diagonal_move
from utils import convert_to_hp

from fold_sampler import FoldSampler
from metropolis import metropolis_rule
from simulation import Simulation
from tracker import SimulationTracker

config_path = os.path.join(os.path.dirname(__file__), 'config_test.yaml')
config = Configuration(config_path)

correct_structure = [(0, 0), (0, 1), (1, 1), (1, 2), (1, 3), (2, 3), (2, 2), (2, 1), (2, 0), (2, -1), (1, -1), (0, -1),
                     (-1, -1)]

seq = 'HPPHHPHPHPHHP'
seq1 = 'HHHPHPHPPPPPHPHPHPHHPHHPHPHHPHPPH'
seq2 = 'VFCNKASIRIPWTKLKTHPICLSLDKVIMEMSTCEEPRSPFAEK'
seq3 = 'VVEGISVSVNSIVIRIGAKAFNASFELSQLRIYSVNAHWEHGDLRFTRIQDPQRGEV'
seq4 = 'DLMSVVVFKITGVNGEIDIRGEDTEICLQVNQVTPDQLGNISLRHYLCNRPVGSDQKAVATVMPMKIQVSNTKINLKDDSPRSSTVSLEPAPVTVHIDHLVVERSDDGSFHIRDSHMLNTGNDLKENVKSDSV'
seq5 = 'LTSGKYDLKKQRSVTQATQTSPGVPWPSQSANFPEFSFDFTREQLMEENESLKQELAKAKMALAEAHLEKDALLHHIKKMTVE'

seq_invalid = 'ASDHLKGFDKJHDCVNB'

wrong_str_double_point = [(0, 0), (0, 0), (0, 1), (0, 2), (0, 3), (1, 3)]
wrong_str_skip_step_square = [(0, 0), (1, 1), (1, 2), (1, 3), (2, 3)]
wrong_str_skip_step_linear = [(0, 0), (1, 0), (3, 0), (2, 1), (2, 2), (2, 3)]
wrong_str_return_point = [(0, 0), (-1, 0), (-1, 1), (-1, 2), (-1, 1), (0, 1)]


def test_is_valid_struct_when_correct():
    assert is_valid_fold(correct_structure)


def test_is_valid_struct_when_wrong_double_point():
    assert not is_valid_fold(wrong_str_double_point)


def test_is_valid_struct_when_wrong_step_square():
    assert not is_valid_fold(wrong_str_skip_step_square)


def test_is_valid_struct_when_wrong_step_linear():
    assert not is_valid_fold(wrong_str_skip_step_linear)


def test_is_valid_struct_when_wrong_return_point():
    assert not is_valid_fold(wrong_str_return_point)


def test_is_valid_sequence_when_correct_only_H():
    assert is_valid_sequence('HHHHHHHHHHHHH')


def test_is_valid_sequence_when_correct_only_P():
    assert is_valid_sequence('PPPPPPPPP')


def test_is_valid_sequence_when_correct_both_HP():
    assert is_valid_sequence('PHPHPPPPHHHPHPHPH')


def test_is_valid_sequence_when_wrong_small_case_h():
    assert not is_valid_sequence('HHHhHH')


def test_is_valid_sequence_when_wrong_small_case_p():
    assert not is_valid_sequence('PPPpPPPPP')


def test_is_valid_sequence_when_wrong_not_HP_upper():
    assert not is_valid_sequence('PHPAPPPPHHHPHPHPH')
    assert not is_valid_sequence('HPHPLHHP')


def test_is_valid_sequence_when_wrong_not_HP_lower():
    assert not is_valid_sequence('PHPaPPPPHHHPHPHPH')
    assert not is_valid_sequence('HPHPlHHP')


def test_is_valid_sequence_when_wrong_too_short_2():
    assert not is_valid_sequence('HP')


def test_is_valid_sequence_when_wrong_too_short_1():
    assert not is_valid_sequence('P')


def test_get_dist_0():
    assert isclose(get_distance((1, 1), (1, 1)), 0)


def test_get_dist_1():
    assert isclose(get_distance((1, 1), (2, 1)), 1)


def test_get_dist_2():
    assert isclose(get_distance((1, 1), (3, 1)), 2)


def test_get_dist_sqrt_2():
    assert isclose(get_distance((0, 0), (1, 1)), sqrt(2))


def test_get_dist_2_sqrt_2():
    assert isclose(get_distance((-1, 1), (1, 3)), 2 * sqrt(2))


def test_energy_computation():
    prot1 = p.Protein(config)
    prot1.sequence = seq
    prot1.fold = correct_structure
    assert isclose(prot1.get_energy(), -2.)


def test_get_neig_linear():
    prot = p.Protein(config)
    prot.sequence = 'HPHPHPHPPPPHHHHPPP'
    prot.fold = generate_linear_fold(prot.sequence)

    for i in range(len(prot.sequence)):
        assert prot.get_neighbors(i) == ''


def test_get_neig_composite():
    prot = p.Protein(config)
    prot.sequence = seq
    prot.fold = correct_structure

    neig = ['H', '', 'P', 'H', '', '', 'H', 'P', '', '', '', 'H', '']

    for i in range(len(prot.sequence)):
        assert prot.get_neighbors(i) == neig[i]


def test_random_fold_valid_struc_linear():
    random.seed(4326748)

    prot = p.Protein(config)
    prot.sequence = 'HPHPHPHPHPHHHHHPPHPHPHPPHHPPPPHHPP'
    prot.fold = generate_linear_fold(prot.sequence)

    sampler = FoldSampler()

    for _ in range(1000):
        prot.fold = sampler.sample(prot)
        assert is_valid_fold(prot.fold)


def test_random_fold_valid_struc_composite():
    random.seed(7694)

    prot = p.Protein(config)
    prot.sequence = seq
    prot.fold = correct_structure

    sampler = FoldSampler()

    for _ in range(1000):
        prot.fold = sampler.sample(prot)
        assert is_valid_fold(prot.fold)


def test_tail_fold_valid():
    tail = list(correct_structure[1:])
    x, y = tail[0]

    for i, mon in enumerate(tail):
        tail[i] = (mon[0] - x, mon[1] - y)

    previous = correct_structure[0]
    previous = (previous[0] - x, previous[1] - y)

    for method in range(1, 8):
        assert is_valid_fold(tail_fold(tail, method, previous))


def test_tail_fold_correct_length():
    l = len(correct_structure)

    for method in range(1, 8):
        l_new = len(tail_fold(correct_structure, method, (0, 0)))
        assert l == l_new


def test_diagonal_move_length():
    tail = correct_structure[1:]
    previous = correct_structure[0]

    assert len(tail) == len(diagonal_move(tail, previous))


def test_diagonal_move_equal_struct():
    new_struct = diagonal_move(correct_structure, (0, 0))
    assert new_struct[1:] == correct_structure[1:]


def test_diagonal_move_does_not_mutate_input():
    struct_copy = list(correct_structure)
    original_first = struct_copy[0]
    new_struct = diagonal_move(struct_copy, (0, 0))
    assert struct_copy[0] == original_first
    assert new_struct is not struct_copy


def test_hp_sequence_transform_letters_correct():
    assert set(convert_to_hp(seq2)) == {'H', 'P'}


def test_hp_sequence_transform_length_correct():
    assert len(convert_to_hp(seq2)) == len(seq2)


def test_hp_sequence_transform_invalid_amino_acid():
    with pytest.raises(ValueError, match="Amino acid 'J' not recognized"):
        convert_to_hp(seq_invalid)


def test_metropolis_rule_acceptance_cases():
    # Downhill move (lower energy): always accepted
    assert metropolis_rule(current_energy=0.0, new_energy=-1.0, temperature=1.0)
    assert metropolis_rule(current_energy=0.0, new_energy=-1.0, temperature=0.0)

    # Neutral move (equal energy): always accepted (prob = exp(0) = 1)
    assert metropolis_rule(current_energy=-2.0, new_energy=-2.0, temperature=1.0)
    assert metropolis_rule(current_energy=-2.0, new_energy=-2.0, temperature=0.0)

    # Uphill move (higher energy) at T <= 0: always rejected
    assert not metropolis_rule(current_energy=-2.0, new_energy=-1.0, temperature=0.0)
    assert not metropolis_rule(current_energy=-2.0, new_energy=-1.0, temperature=-1.0)


def test_protein_sequence_update_reflects_in_energy():
    prot = p.Protein(config)
    prot.sequence = 'HPPH'
    prot.fold = [(0, 0), (1, 0), (1, 1), (0, 1)]
    assert prot.sequence == 'HPPH'
    assert isclose(prot.get_energy(), -1.0)


def test_protein_short_sequence_raises():
    short_cfg = copy.copy(config)
    short_cfg.sequence = 'HP'
    with pytest.raises(ValueError, match="at least 3 monomers"):
        p.Protein(short_cfg)


def test_simulation_tracker_metrics():
    fold = [(0, 0), (1, 0), (1, 1)]
    tracker = SimulationTracker(
        initial_fold=fold,
        initial_energy=0.0,
        initial_compactness=0,
        initial_temperature=1.0,
        do_gif=True,
    )
    assert tracker.energy_evolution == [0.0]
    assert tracker.compactness_evolution == [0]

    tracker.record(
        step=0,
        fold=fold,
        energy=-1.0,
        compactness=1,
        temperature=0.9,
        n_steps=10,
    )
    assert tracker.min_energy == -1.0
    assert tracker.max_compactness == 1
    assert len(tracker.gif_struct) == 1


def test_evolution_minimize_energy():
    random.seed(config.seed)
    prot = p.Protein(config)
    prot.sequence = seq
    prot.fold = generate_linear_fold(seq)

    en1 = prot.get_energy()

    sim_config = copy.copy(config)
    sim_config.n_steps = 500

    sim = Simulation(prot, sim_config)
    sim.run()

    assert prot.get_energy() <= en1


def test_evolution_maximize_compactness():
    random.seed(config.seed)
    prot = p.Protein(config)
    prot.sequence = seq
    prot.fold = generate_linear_fold(seq)

    comp = prot.get_compactness()

    sim_config = copy.copy(config)
    sim_config.n_steps = 500

    sim = Simulation(prot, sim_config)
    sim.run()

    assert prot.get_compactness() >= comp


def test_protein_fold_uses_tuples_linear():
    prot = p.Protein(config)
    assert all(isinstance(coord, tuple) and len(coord) == 2 for coord in prot.fold)


def test_protein_fold_normalizes_list_coords_from_config(tmp_path):
    yaml_file = tmp_path / "custom_config.yaml"
    yaml_file.write_text(
        "sequence: HPHPH\n"
        "structure:\n"
        "  use_structure: true\n"
        "  coordinates: [[0, 0], [1, 0], [1, 1], [2, 1], [2, 2]]\n"
    )
    cfg = Configuration(str(yaml_file))
    assert cfg.fold == [(0, 0), (1, 0), (1, 1), (2, 1), (2, 2)]

    prot = p.Protein(cfg)
    assert prot.fold == [(0, 0), (1, 0), (1, 1), (2, 1), (2, 2)]
    assert all(isinstance(coord, tuple) for coord in prot.fold)

    manual_cfg = copy.copy(config)
    manual_cfg.sequence = "HPHPH"
    manual_cfg.use_struct = True
    manual_cfg.fold = [[0, 0], [1, 0], [1, 1], [2, 1], [2, 2]]
    prot_manual = p.Protein(manual_cfg)
    assert prot_manual.fold == [(0, 0), (1, 0), (1, 1), (2, 1), (2, 2)]


def test_simulation_preserves_tuple_coordinates():
    random.seed(config.seed)
    prot = p.Protein(config)
    prot.sequence = seq
    prot.fold = generate_linear_fold(seq)

    sim_config = copy.copy(config)
    sim_config.n_steps = 100
    sim_config.do_gif = True

    sim = Simulation(prot, sim_config)
    sim.run()

    assert all(isinstance(coord, tuple) for coord in prot.fold)
    assert all(isinstance(coord, tuple) for coord in sim.tracker.min_energy_fold)
    assert all(isinstance(coord, tuple) for coord in sim.tracker.max_compactness_fold)
    assert all(
        isinstance(coord, tuple)
        for frame in sim.tracker.gif_struct
        for coord in frame
    )


def test_energy_and_compactness_reflect_fold_updates():
    prot = p.Protein(config)
    prot.sequence = "HPPH"
    prot.fold = [(0, 0), (1, 0), (2, 0), (3, 0)]
    assert isclose(prot.get_energy(), 0.0)
    assert prot.get_compactness() == 0

    # Fold into a U-shape bringing H(0) and H(3) adjacent
    prot.fold = [(0, 0), (1, 0), (1, 1), (0, 1)]
    assert isclose(prot.get_energy(), -1.0)
    assert prot.get_compactness() == 1

    # In-place list mutation remains consistent because fold is stored directly
    prot.fold[3] = (2, 1)
    assert isclose(prot.get_energy(), 0.0)
    assert prot.get_compactness() == 0


class StubSampler:
    def __init__(self, fold):
        self.fold = fold

    def sample(self, protein):
        return list(self.fold)


def test_metropolis_step_accepts_downhill_move():
    prot = p.Protein(config)
    prot.sequence = "HPPH"
    prot.fold = [(0, 0), (1, 0), (2, 0), (3, 0)]  # energy = 0.0

    folded = [(0, 0), (1, 0), (1, 1), (0, 1)]     # energy = -1.0
    sim = Simulation(prot, copy.copy(config), sampler=StubSampler(folded))

    result = sim.metropolis_step(temperature=0.0)
    assert result is prot
    assert prot.fold == folded


def test_metropolis_step_reverts_rejected_move():
    prot = p.Protein(config)
    prot.sequence = "HPPH"
    original_fold = [(0, 0), (1, 0), (1, 1), (0, 1)]  # energy = -1.0
    prot.fold = list(original_fold)

    unfolded = [(0, 0), (1, 0), (2, 0), (3, 0)]       # energy = 0.0
    sim = Simulation(prot, copy.copy(config), sampler=StubSampler(unfolded))

    result = sim.metropolis_step(temperature=0.0)
    assert result is prot
    assert prot.fold == original_fold


def test_plots_save_non_blank_when_show_clears_figures(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image
    import plots

    monkeypatch.chdir(tmp_path)
    # Simulate interactive backends (e.g. PyCharm SciView) that close/clear figures on show()
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: plt.close("all"))

    prot = p.Protein(config)
    prot.sequence = "HPPH"
    prot.fold = [(0, 0), (1, 0), (2, 0), (3, 0)]

    sim_cfg = copy.copy(config)
    sim_cfg.n_steps = 10
    sim_cfg.do_gif = False

    sim = Simulation(prot, sim_cfg)
    sim.run()
    plots.generate_plots(prot, sim.tracker, sim_cfg)

    expected_pngs = [
        "final.png",
        "min_energy.png",
        "max_compactness.png",
        "energy_evolution.png",
        "compactness_evolution.png",
    ]
    for name in expected_pngs:
        img_path = tmp_path / "output" / name
        assert img_path.exists()
        arr = np.array(Image.open(img_path))
        assert (arr[:, :, :3] < 255).any(), f"{name} was saved as a blank white image"
