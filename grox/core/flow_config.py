from functools import cache
from typing import ClassVar, Self

from pydantic import BaseModel, ConfigDict, ValidationError

from grox.config.config import grox_config

_REGISTRY: dict[str, type["FlowConfig"]] = {}


class FlowConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    KEY: ClassVar[str] = ""

    @classmethod
    @cache
    def get(cls) -> Self:
        if not cls.KEY:
            raise ValueError(f"{cls.__name__} must set a non-empty KEY")
        return cls.model_validate(grox_config.flows.get(cls.KEY, {}))


def register_flow_config[T: type[FlowConfig]](cls: T) -> T:
    if not (
        isinstance(cls, type) and issubclass(cls, FlowConfig) and cls is not FlowConfig
    ):
        raise TypeError(
            f"register_flow_config expects a concrete FlowConfig subclass, got {cls!r}"
        )
    if not isinstance(cls.KEY, str) or not cls.KEY:
        raise ValueError(
            f"{cls.__name__} must set a non-empty string KEY to be registered"
        )
    existing = _REGISTRY.get(cls.KEY)
    if existing is not None and existing is not cls:
        raise ValueError(
            f"Duplicate FlowConfig registration for {cls.KEY!r}: {existing.__name__} vs {cls.__name__}"
        )
    _REGISTRY[cls.KEY] = cls
    return cls


def validate_flow_configs() -> None:
    unknown = set(grox_config.flows) - set(_REGISTRY)
    if unknown:
        raise ValueError(
            f"Config declares unregistered flow config keys: {sorted(unknown)}. Registered: {sorted(_REGISTRY)}"
        )
    for key, flow_cls in sorted(_REGISTRY.items()):
        try:
            flow_cls.get()
        except ValidationError as exc:
            raise ValueError(
                f"Invalid configuration for flows.{key} ({flow_cls.__name__}): {exc}"
            ) from exc
