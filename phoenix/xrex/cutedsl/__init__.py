# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 X.AI Corp.
import contextlib
import importlib.metadata
import shlex

_TARGET: tuple[int, str] | None = None
_FAMILIES = {8: 80, 9: 90, 10: 100, 11: 100}


def cutlass_dsl_version() -> str:
    return importlib.metadata.version("nvidia-cutlass-dsl")


def cutlass_dsl_is_current() -> bool:
    return tuple(int(x) for x in cutlass_dsl_version().split(".")[:2]) >= (4, 7)


def _family(major: int) -> int:
    if major not in _FAMILIES:
        raise NotImplementedError(
            f"cutedsl ranker attention: unsupported compute capability {major}.x"
        )
    return _FAMILIES[major]


@contextlib.contextmanager
def cutedsl_target(arch: str, host_target: str | None = None):
    from cutlass.base_dsl import BaseDSL
    from cutlass.base_dsl.compiler import HostTarget
    from cutlass.base_dsl.enums import Arch

    try:
        family = _family(Arch.from_string(arch).major)
    except KeyError:
        raise ValueError(f"invalid GPU arch: {arch!r}") from None
    options = f"--gpu-arch {arch}"
    if host_target:
        HostTarget(host_target)
        options = f"{options} --host-target {shlex.quote(host_target)}"
    global _TARGET
    envar = BaseDSL._get_dsl().envar
    prev = _TARGET, envar.arch
    _TARGET, envar.arch = (family, options), arch
    try:
        yield
    finally:
        _TARGET, envar.arch = prev


def cutedsl_compile_options() -> str | None:
    return _TARGET[1] if _TARGET else None


def cutedsl_arch() -> int:
    if _TARGET:
        return _TARGET[0]
    import jax

    return _family(int(str(jax.devices()[0].compute_capability).split(".")[0]))


def cutedsl_call(*args, **kwargs):
    from cutlass.jax import cutlass_call

    kwargs.setdefault("compile_options", cutedsl_compile_options())
    return cutlass_call(*args, **kwargs)
