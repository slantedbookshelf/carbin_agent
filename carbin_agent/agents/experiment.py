"""The optional navigation stages in one experimental group."""

from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class ExperimentConfig:
    name: str = "baseline"
    worker: bool = True
    security: bool = True
    critic: bool = True
    skill_mode: str = "fixed"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("experiment.name 需要是非空字符串")
        for role in ("worker", "security", "critic"):
            if type(getattr(self, role)) is not bool:
                raise ValueError(f"experiment.{role} 需要是 true 或 false")
        if self.skill_mode not in ("fixed", "evolving"):
            raise ValueError("experiment.skill_mode 需要是 fixed 或 evolving")
        if self.skill_mode == "evolving" and not self.critic:
            raise ValueError("当前只有导航 Critic 支持 Skill 自进化，请启用 Critic")

    @classmethod
    def from_dict(cls, value: dict) -> "ExperimentConfig":
        if not isinstance(value, dict) or value.keys() - {field.name for field in fields(cls)}:
            raise ValueError("[experiment] 只接受 name、worker、security、critic 和 skill_mode")
        return cls(**value)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def review_roles(self) -> tuple[str, ...]:
        return tuple(role for role in ("security", "critic") if getattr(self, role))
