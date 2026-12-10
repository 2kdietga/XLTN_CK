from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class B4Config:
    """B4 search configuration; FFT/window/hop/MFCC dimensions are fixed initially."""
    n_features: int = 39
    n_states: int = 4
    n_mixes: int = 1
    n_fft: int = 512
    frame_ms: float = 25.0
    hop_ms: float = 10.0
    n_mels: int = 40
    delta_width: int = 5
    covariance_type: str = 'diag'
    n_iter: int = 100
    tol: float = 1e-3
    min_covar: float = 1e-3
    random_state: int = 42
    topology: str = 'left-right'
    ablation_mode: str = 'none'
    alpha: float = 1.0
    skip_ratio: float = 0.0
    force_end_state: bool = True
    tune_covariance: bool = False
    use_scaler: bool = False
    drop_c0: bool = False
    pre_emphasis: float = 0.0

    @classmethod
    def from_b3(cls, config):
        return cls(**{k: v for k, v in asdict(config).items() if k in cls.__dataclass_fields__})

    def to_b3(self):
        from B3.config import Config
        return Config(**{k: v for k, v in asdict(self).items()
                         if k in Config.__dataclass_fields__})

    def to_dict(self):
        return asdict(self)
