from dataclasses import dataclass, asdict
import math

@dataclass(frozen=True)
class Config:
    topology: str = 'left-right'
    ablation_mode: str = 'none'
    alpha: float = 1.0
    skip_ratio: float = 0.0
    force_end_state: bool = True
    covariance_type: str = 'diag'
    tune_covariance: bool = False
    use_scaler: bool = False
    drop_c0: bool = False
    pre_emphasis: float = 0.0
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
        if self.ablation_mode not in ('none', 'bakis_tempered'):
            raise ValueError('ablation_mode must be none or bakis_tempered')
        if not math.isfinite(self.alpha) or not 0 < self.alpha <= 1:
            raise ValueError('alpha must be in (0, 1]')
        if not math.isfinite(self.skip_ratio) or not 0 <= self.skip_ratio <= 0.3:
            raise ValueError('skip_ratio must be in [0, 0.3]')
        if not isinstance(self.force_end_state, bool):
            raise ValueError('force_end_state must be bool')
        if self.topology not in ('left-right', 'ergodic'):
            raise ValueError('topology must be left-right or ergodic')
        if self.covariance_type not in ('diag', 'tied', 'full'):
            raise ValueError('covariance_type must be diag, tied or full')
        if not isinstance(self.tune_covariance, bool):
            raise ValueError('tune_covariance must be bool')
        if not isinstance(self.use_scaler, bool) or not isinstance(self.drop_c0, bool):
            raise ValueError('use_scaler and drop_c0 must be bool')
        if not math.isfinite(self.pre_emphasis) or not 0 <= self.pre_emphasis < 1:
            raise ValueError('pre_emphasis must be in [0, 1)')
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
        if self.covariance_type == 'full' and self.min_covar < 1e-3:
            raise ValueError('full covariance requires min_covar >= 1e-3')

    @property
    def feature_dimension(self):
        return self.n_features - (self.n_features // 13 if self.drop_c0 else 0)
