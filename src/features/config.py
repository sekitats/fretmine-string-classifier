from dataclasses import dataclass

@dataclass(frozen=True)
class EqConfig:
    use_f0_locked: bool = True
    clarity_threshold: float = 0.7
    eps: float = 1e-6
    fallback_edges_hz: tuple[tuple[float,float], ...] = (
        (60,180), (180,350), (350,700), (700,1500), (1500,6000)
    )
