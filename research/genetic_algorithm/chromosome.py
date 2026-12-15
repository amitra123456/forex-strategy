"""
Chromosome Representation & Genetic Operators (ANT_FOREX Research)
Encodes strategy parameters into genetic chromosomes with BLX-alpha crossover and bounded Gaussian mutation.
"""

import copy
import random
from typing import Dict, Any, Tuple, Optional

# Definition of the Parameter Search Space (Gene Bounds)
GENE_BOUNDS = {
    "sl_atr_mult": {"min": 1.0, "max": 4.0, "type": float, "decimals": 2},
    "tp_atr_mult": {"min": 1.5, "max": 6.0, "type": float, "decimals": 2},
    "max_hold_bars": {"min": 6, "max": 28, "type": int},
    "long_thresh": {"min": 0.52, "max": 0.65, "type": float, "decimals": 3},
    "short_thresh": {"min": 0.35, "max": 0.48, "type": float, "decimals": 3},
    "meta_threshold": {"min": 0.05, "max": 0.60, "type": float, "decimals": 3},
    "model3_threshold": {"min": 0.40, "max": 0.60, "type": float, "decimals": 3},
    "breakeven_trigger_pips": {"min": 2.0, "max": 20.0, "type": float, "decimals": 1},
    "enable_breakeven": {"values": [True, False], "type": bool}
}


class Chromosome:
    """Represents an individual trading strategy parameter configuration."""

    def __init__(self, genes: Optional[Dict[str, Any]] = None):
        self.genes: Dict[str, Any] = genes or {}
        self.fitness: float = -999999.0
        self.metrics: Dict[str, Any] = {}

    @classmethod
    def random(cls) -> "Chromosome":
        """Generates a random chromosome strictly within defined gene boundaries."""
        genes = {}
        for gene_name, spec in GENE_BOUNDS.items():
            if spec["type"] is bool:
                genes[gene_name] = random.choice(spec["values"])
            elif spec["type"] is int:
                genes[gene_name] = random.randint(spec["min"], spec["max"])
            elif spec["type"] is float:
                val = random.uniform(spec["min"], spec["max"])
                genes[gene_name] = round(val, spec.get("decimals", 2))
        return cls(genes=genes)

    def clamp(self):
        """Ensures all genes respect strict operational boundaries and types."""
        for gene_name, spec in GENE_BOUNDS.items():
            if spec["type"] is bool:
                if not isinstance(self.genes[gene_name], bool):
                    self.genes[gene_name] = bool(self.genes[gene_name])
            elif spec["type"] is int:
                self.genes[gene_name] = int(round(max(spec["min"], min(spec["max"], self.genes[gene_name]))))
            elif spec["type"] is float:
                val = max(spec["min"], min(spec["max"], self.genes[gene_name]))
                self.genes[gene_name] = round(float(val), spec.get("decimals", 2))

    def crossover(self, partner: "Chromosome", alpha: float = 0.2) -> Tuple["Chromosome", "Chromosome"]:
        """
        Blend Crossover (BLX-alpha) for continuous and integer parameters;
        Uniform crossover for boolean flags.
        """
        child1_genes = {}
        child2_genes = {}

        for gene_name, spec in GENE_BOUNDS.items():
            p1_val = self.genes[gene_name]
            p2_val = partner.genes[gene_name]

            if spec["type"] is bool:
                child1_genes[gene_name] = p1_val if random.random() < 0.5 else p2_val
                child2_genes[gene_name] = p2_val if random.random() < 0.5 else p1_val
            elif spec["type"] in (float, int):
                # BLX-alpha exploration range
                min_v = min(p1_val, p2_val)
                max_v = max(p1_val, p2_val)
                diff = max_v - min_v
                lower_bound = min_v - alpha * diff
                upper_bound = max_v + alpha * diff

                c1 = random.uniform(lower_bound, upper_bound)
                c2 = random.uniform(lower_bound, upper_bound)

                if spec["type"] is int:
                    child1_genes[gene_name] = int(round(c1))
                    child2_genes[gene_name] = int(round(c2))
                else:
                    child1_genes[gene_name] = round(c1, spec.get("decimals", 2))
                    child2_genes[gene_name] = round(c2, spec.get("decimals", 2))

        c1 = Chromosome(child1_genes)
        c2 = Chromosome(child2_genes)
        c1.clamp()
        c2.clamp()
        return c1, c2

    def mutate(self, mutation_rate: float = 0.15, mutation_scale: float = 0.15) -> "Chromosome":
        """
        Applies bounded Gaussian perturbation to continuous genes
        and bit-flip to boolean flags.
        """
        new_genes = copy.deepcopy(self.genes)

        for gene_name, spec in GENE_BOUNDS.items():
            if random.random() < mutation_rate:
                if spec["type"] is bool:
                    new_genes[gene_name] = not new_genes[gene_name]
                elif spec["type"] is int:
                    step = max(1, int(round((spec["max"] - spec["min"]) * mutation_scale)))
                    delta = random.randint(-step, step)
                    new_genes[gene_name] = new_genes[gene_name] + delta
                elif spec["type"] is float:
                    span = spec["max"] - spec["min"]
                    sigma = span * mutation_scale
                    delta = random.gauss(0, sigma)
                    new_genes[gene_name] = new_genes[gene_name] + delta

        mutant = Chromosome(new_genes)
        mutant.clamp()
        return mutant

    def to_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self.genes)

    def __repr__(self) -> str:
        items = ", ".join(f"{k}={v}" for k, v in self.genes.items())
        return f"Chromosome({items} | Fitness: {self.fitness:.2f})"
