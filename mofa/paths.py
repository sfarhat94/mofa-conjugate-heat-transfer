from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class RunPaths:
    """Keep each research run's results in its own directory."""
    root: Path = Path("outputs")

    def __post_init__(self):
        object.__setattr__(self, "root", Path(self.root).resolve())
        self.root.mkdir(parents=True, exist_ok=True)
        self.figures.mkdir(parents=True, exist_ok=True)

    @property
    def geometry(self): return self.root / "01_porous_geometry.npz"
    @property
    def flow(self): return self.root / "01_flow_solution.npz"
    @property
    def mofa(self): return self.root / "02_mofa.npz"
    @property
    def dns(self): return self.root / "03_dns.npz"
    @property
    def figures(self): return self.root / "figures"
