from dataclasses import dataclass


@dataclass(slots=True)
class SamplingParams:
    temperature: float = 0.6
    max_tokens: int = 10
    ignore_eos: bool = False

    def __post_init__(self):
        assert self.temperature > 1e-10, "greedy sampling is not permitted"
