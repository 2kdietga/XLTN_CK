from dataclasses import dataclass, asdict

@dataclass(frozen=True)
class Config:
    n_features: int = 13
    n_states: int = 3
    n_mixes: int = 1
    frame_ms: float = 25.0
    hop_ms: float = 10.0
    n_fft: int = 512
    n_mels: int = 40
    delta_width: int = 5
    n_iter: int = 100
    tol: float = 1e-3
    min_covar: float = 1e-3
    random_state: int = 42

    def __post_init__(self):
        if self.n_features not in (13, 26, 39):
            raise ValueError('n_features must be 13, 26 or 39')
        if self.n_states < 1 or self.n_mixes < 1:
            raise ValueError('states and mixes must be positive')
        if self.delta_width < 3 or self.delta_width % 2 == 0:
            raise ValueError('delta_width must be odd >= 3')
