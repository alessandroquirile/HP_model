"""
Simulation: orchestrates the protein folding Metropolis evolution.
@author: Tommaso Giacometti, Alessandro Quirile
"""
from tqdm.auto import tqdm

from config import Configuration
from fold_sampler import FoldSampler
from metropolis import metropolis_rule
from protein import Protein
from tracker import SimulationTracker


class Simulation:
    """
    Orchestrates the Metropolis-based protein folding simulation with optional annealing.

    Single Responsibility: run the simulation loop.
    Delegates fold generation to FoldSampler (Dependency Inversion — depends on the
    abstraction of a sampler, not on fold geometry) and record-keeping to SimulationTracker.

    Parameters
    ----------
    protein : Protein
        The protein to fold.
    config : Configuration
        Simulation configuration (steps, annealing, temperature, GIF).
    sampler : FoldSampler, optional
        Fold generation strategy. Defaults to FoldSampler().
        Can be replaced with any object implementing `.sample(protein)` for extensibility.
    """

    def __init__(self, protein: Protein, config: Configuration, sampler: FoldSampler = None) -> None:
        self.protein = protein
        self.n_steps = config.n_steps
        self.do_annealing = config.do_annealing
        self.starting_temperature = config.temperature

        self._sampler = sampler if sampler is not None else FoldSampler()

        self.tracker = SimulationTracker(
            initial_fold=protein.fold,
            initial_energy=protein.get_energy(),
            initial_compactness=protein.get_compactness(),
            initial_temperature=config.temperature,
            do_gif=config.do_gif,
        )

    def run(self) -> None:
        """Run the full simulation for n_steps Metropolis steps."""
        temperature = self.starting_temperature

        for step in tqdm(range(self.n_steps), desc="Evolution"):
            temperature = self._update_temperature(temperature, step)
            protein = self._metropolis_step(temperature)

            self.tracker.record(
                step=step,
                fold=protein.fold,
                energy=protein.get_energy(),
                compactness=protein.get_compactness(),
                temperature=temperature,
                n_steps=self.n_steps,
            )

    def _update_temperature(self, temperature: float, step: int) -> float:
        """Apply linear annealing schedule if enabled, clamped to 0.002 floor."""
        if self.do_annealing:
            schedule_temp = self.starting_temperature * (1 - step / self.n_steps)
            return max(schedule_temp, 0.002)
        return temperature

    def _metropolis_step(self, temperature: float) -> Protein:
        """
        Attempt a fold move and apply the Metropolis acceptance criterion.

        Returns
        -------
        Protein
            The protein after the step (updated fold if accepted, reverted otherwise).
        """
        current_energy = self.protein.get_energy()
        current_fold = list(self.protein.fold)

        new_fold = self._sampler.sample(self.protein)
        self.protein.fold = new_fold
        new_energy = self.protein.get_energy()

        if metropolis_rule(current_energy, new_energy, temperature):
            return self.protein

        self.protein.fold = current_fold
        return self.protein
