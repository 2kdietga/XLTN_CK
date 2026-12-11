from .gmm_hmm import WordHMM
from .ablation_bakis_hmm import AblationWordHMM


def model_class(config):
    if config.ensemble:
        from .ensemble import EnsembleWordHMM
        return EnsembleWordHMM
    if config.voice_branches:
        from .voice_branches import VoiceBranchWordHMM
        return VoiceBranchWordHMM
    if config.ablation_mode == 'bakis_tempered':
        return AblationWordHMM
    return WordHMM


__all__ = ['WordHMM', 'AblationWordHMM', 'model_class']
