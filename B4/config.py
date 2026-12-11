"""Configuration owned by the standalone B4 word recognizer."""

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class Config:
    n_features: int = 39
    n_states: int = 5
    n_mixes: int = 2
    n_fft: int = 512
    frame_ms: float = 25.0
    hop_ms: float = 10.0
    n_mels: int = 40
    fmax: float | None = None
    delta_width: int = 5
    covariance_type: str = 'diag'
    n_iter: int = 30
    tol: float = 1e-3
    min_covar: float = 1e-3
    covariance_shrinkage: float = 0.0
    voice_branches: bool = False
    pooled_covariance: bool = False
    random_state: int = 42
    topology: str = 'left-right'
    ablation_mode: str = 'bakis_tempered'
    alpha: float = 1.0
    skip_ratio: float = 0.0
    force_end_state: bool = True
    use_scaler: bool = False
    drop_c0: bool = False
    pre_emphasis: float = 0.0
    normalization: str = 'none'
    vtln: bool = False
    warp_augmentation: bool = False
    vtln_factor: float = 1.0
    cmn_strength: float = 1.0
    score_mode: str = 'viterbi'
    vad_threshold: float = 0.20
    vad_pad_ms: float = 40.0
    vad_region: str = 'all'
    denoise_strength: float = 0.0

    def __post_init__(self):
        if self.fmax is not None and (not math.isfinite(self.fmax) or not 0 < self.fmax <= 8000):
            raise ValueError('fmax must be in (0, 8000] for 16 kHz audio')
        if not math.isfinite(self.denoise_strength) or not 0 <= self.denoise_strength <= 2:
            raise ValueError('denoise_strength must be in [0, 2]')
        if self.voice_branches and self.ablation_mode != 'bakis_tempered':
            raise ValueError('Voice branches currently require bakis_tempered')
        if not 0 <= self.covariance_shrinkage <= 1:
            raise ValueError('covariance_shrinkage must be in [0, 1]')
        if not 0.8 <= self.vtln_factor <= 1.2:
            raise ValueError('vtln_factor must be in [0.8, 1.2]')
        if self.normalization not in ('none', 'cmn', 'cmvn', 'c0'):
            raise ValueError('Unknown cepstral normalization')
        if not 0 <= self.cmn_strength <= 1:
            raise ValueError('cmn_strength must be in [0, 1]')
        if self.score_mode not in ('viterbi', 'forward'):
            raise ValueError('score_mode must be viterbi or forward')
        if not 0.15 < self.vad_threshold < 1 or self.vad_pad_ms < 0:
            raise ValueError('Invalid VAD threshold/padding')
        if self.vad_region not in ('all', 'primary'):
            raise ValueError('vad_region must be all or primary')
        if self.n_features not in (13, 26, 39):
            raise ValueError('n_features must be 13, 26 or 39')
        if self.n_states < 1 or self.n_mixes < 1 or self.n_iter < 1:
            raise ValueError('n_states, n_mixes and n_iter must be positive')
        if self.covariance_type not in ('diag', 'tied', 'full'):
            raise ValueError('covariance_type must be diag, tied or full')
        if self.topology not in ('left-right', 'ergodic'):
            raise ValueError('topology must be left-right or ergodic')
        if self.ablation_mode not in ('none', 'bakis_tempered'):
            raise ValueError('ablation_mode must be none or bakis_tempered')
        if self.frame_ms <= 0 or self.hop_ms <= 0 or self.n_fft < round(16 * self.frame_ms):
            raise ValueError('Invalid frame, hop or FFT size for 16 kHz audio')
        if self.n_mels < 13 or self.delta_width < 3 or self.delta_width % 2 == 0:
            raise ValueError('n_mels must be >= 13 and delta_width odd >= 3')
        if not all(math.isfinite(x) and x > 0 for x in (self.tol, self.min_covar)):
            raise ValueError('tol and min_covar must be positive and finite')
        if not math.isfinite(self.pre_emphasis) or not 0 <= self.pre_emphasis < 1:
            raise ValueError('pre_emphasis must be in [0, 1)')
        if not 0 < self.alpha <= 1 or not 0 <= self.skip_ratio <= 0.3:
            raise ValueError('alpha must be in (0, 1] and skip_ratio in [0, 0.3]')

    @property
    def feature_dimension(self):
        return self.n_features - (self.n_features // 13 if self.drop_c0 else 0)

    def to_dict(self):
        return asdict(self)


# Kept as an alias for the existing B4 CLI and saved configuration files.
B4Config = Config
