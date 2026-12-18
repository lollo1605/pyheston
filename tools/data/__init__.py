from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TestCase:
    name: str
    source: str
    kappa: float
    theta: float
    sigma: float
    rho: float
    v0: float
    t: float
    k: float
    x0: float
    r: float

    _df: pd.DataFrame | None = None

    @classmethod
    def get_test(cls, index: int):
        """Get test case by index from CSV file."""
        df = cls._load_test_data()
        row = df.iloc[index]
        return cls(**row.to_dict())

    @classmethod
    def _load_test_data(cls) -> pd.DataFrame:
        """Load test data from CSV file with caching."""
        if cls._df is None:
            file_path = Path(__file__).parent / "test_cases.csv"
            cls._df = pd.read_csv(file_path)
        return cls._df

    @property
    def dict_price(self) -> dict[str, float]:
        """Market parameters for pricing calculations."""
        return {
            "t": self.t,
            "k": self.k,
            "x0": self.x0,
            "r": self.r,
        }

    @property
    def dict_surf(self) -> dict[str, float]:
        """Heston model parameters."""
        return {
            "kappa": self.kappa,
            "theta": self.theta,
            "sigma": self.sigma,
            "rho": self.rho,
            "v0": self.v0,
        }

    @property
    def params(self) -> np.ndarray:
        return np.array([self.kappa, self.theta, self.sigma, self.rho])

    def __str__(self) -> str:
        return f"TestCase(name='{self.name}', source='{self.source}')"


__all__ = ["TestCase"]
