from dataclasses import dataclass, asdict
import math

@dataclass(frozen=True)
class Config:
    topology: str = 'left-right'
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
        if self.topology not in ('left-right', 'ergodic'):
            raise ValueError('topology must be left-right or ergodic')
        if self.n_features not in (13, 26, 39):
            raise ValueError('n_features must be 13, 26 or 39')
        if self.n_states < 1 or self.n_mixes < 1:
            raise ValueError('states and mixes must be positive')
        if self.delta_width < 3 or self.delta_width % 2 == 0:
            raise ValueError('delta_width must be odd >= 3')
        if self.frame_ms <= 0 or self.hop_ms <= 0 or self.n_fft < round(16 * self.frame_ms):
            raise ValueError('Invalid frame, hop or FFT size for 16 kHz audio')
        if self.n_mels < 13 or self.n_iter < 1:
            raise ValueError('Invalid Mel bands or iteration count')
        if not all(math.isfinite(x) and x > 0 for x in (self.tol, self.min_covar)):
            raise ValueError('tol and min_covar must be positive and finite')
