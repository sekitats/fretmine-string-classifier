from dataclasses import dataclass
from typing import Literal

SmoothMode = Literal["median3", "ema"]
HarmonicMode = Literal["harm1", "harm2", "harm3"]


@dataclass(frozen=True)
class AuxConfig:
    """Configuration for auxiliary feature extraction.

    Attributes:
        harmonic_mode: Selects the compact harmonic descriptor set.  One of
            ``"harm1"``, ``"harm2"`` or ``"harm3"``.
        smooth: Temporal smoothing method applied to the feature series.
            ``"median3"`` applies a 3-point median filter while ``"ema"`` uses
            an exponential moving average.
        ema_alpha: EMA coefficient used when ``smooth="ema"``.
        rolloff_percent: Percentile used for spectral rolloff computation.
        use_zscore: If ``True`` apply z-score normalisation where statistics are
            provided.
    """

    harmonic_mode: HarmonicMode = "harm3"
    smooth: SmoothMode = "median3"
    ema_alpha: float = 0.6
    rolloff_percent: float = 0.85
    use_zscore: bool = True


@dataclass(frozen=True)
class EqConfig:
    use_f0_locked: bool = True
    clarity_threshold: float = 0.7
    eps: float = 1e-6
    fallback_edges_hz: tuple[tuple[float, float], ...] = (
        (60, 180), (180, 350), (350, 700), (700, 1500), (1500, 6000)
    )
