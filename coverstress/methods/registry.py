"""Registry for conformal method adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class MethodAdapter(Protocol):
    name: str


@dataclass(frozen=True)
class MethodSpec:
    name: str
    factory: type[MethodAdapter]


_METHODS: dict[str, MethodSpec] = {}


def register_method(name: str):
    def decorator(factory: type[MethodAdapter]) -> type[MethodAdapter]:
        if name in _METHODS:
            raise ValueError(f"method already registered: {name}")
        _METHODS[name] = MethodSpec(name=name, factory=factory)
        return factory

    return decorator


def get_method(name: str, **kwargs) -> MethodAdapter:
    try:
        spec = _METHODS[name]
    except KeyError as exc:
        known = ", ".join(sorted(_METHODS))
        raise KeyError(f"unknown method '{name}'. Known: {known}") from exc
    return spec.factory(**kwargs)


def list_methods() -> list[str]:
    return sorted(_METHODS)
