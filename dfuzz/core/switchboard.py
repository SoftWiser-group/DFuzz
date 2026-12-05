"""Role-based selection of implementations at operator-optimization sites.

An optimization library typically switches an operator on by overwriting a
global attribute, e.g. Liger Kernel assigns ``torch.nn.functional.cross_entropy``
or ``modeling_llama.apply_rotary_pos_emb``, and Unsloth rewrites ~240
attributes and registry entries (``LOSS_MAPPING["ForCausalLM"]`` ...).  After
such a patch every model in the process would use the optimized code, so the
optimized (ON) and reference (OFF) runs could no longer share a process.

The switchboard records each globally patched attribute (or registry entry) as
a *site* with its reference and optimized implementation.  ``activate(b)``
*installs*, at every site, the implementation chosen by behaviour ``b`` (the
real function object - no wrapper), and restores the previous selection on exit.
Because the genuine objects are installed, identity checks (``fn is sdpa_mask``)
and introspection (``fn.__name__``) inside the libraries behave exactly as in an
unpatched (OFF) or a fully patched (ON) process.  Outside any ``activate``
block the reference implementations are installed.

The active behaviour is a plain module global: autograd runs backward passes on
a separate device thread, and recomputation during backward (activation
checkpointing) must observe the replica that ran the forward pass.  Replicas
are therefore executed strictly one at a time, each inside ``activate``.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any, Iterator, Optional


@dataclass
class Site:
    """One globally patched attribute (or registry-dict entry)."""

    site_id: str
    owner: Any
    attr: Any
    off_impl: Any
    on_impl: Any

    @property
    def qualname(self) -> str:
        if isinstance(self.owner, dict):
            return f"dict@{id(self.owner):x}[{self.attr!r}]"
        owner = getattr(self.owner, "__name__", type(self.owner).__name__)
        return f"{owner}.{self.attr}"


class Behaviour:
    """Decides which implementation a replica uses at each site (default: reference)."""

    label = "off"

    def resolve(self, site: Site) -> Any:
        return site.off_impl


class OnBehaviour(Behaviour):
    label = "on"

    def resolve(self, site: Site) -> Any:
        return site.on_impl


_DEFAULT = Behaviour()
_ACTIVE: Behaviour = _DEFAULT


def active_behaviour() -> Behaviour:
    return _ACTIVE


def _get(owner: Any, attr: Any) -> Any:
    if isinstance(owner, dict):
        return dict.get(owner, attr)  # bypass subclass lookups (ACT2FN instantiates on __getitem__)
    if isinstance(owner, type):
        return vars(owner).get(attr)
    return getattr(owner, attr, None)


def _set(owner: Any, attr: Any, value: Any) -> None:
    """Attribute assignment, or item assignment for registry dicts."""
    if isinstance(owner, dict):
        dict.__setitem__(owner, attr, value)
    else:
        setattr(owner, attr, value)


class Switchboard:
    """Registry of sites (one per process)."""

    def __init__(self) -> None:
        self.sites: dict[str, Site] = {}
        self._by_attr: dict[tuple[int, Any], Site] = {}

    def site_for(self, owner: Any, attr: Any) -> Optional[Site]:
        return self._by_attr.get((id(owner), attr))

    def install(self, owner: Any, attr: Any, off_impl: Any, on_impl: Any, site_id: str,
                allow_new_on: bool = False) -> Site:
        """Register ``owner.attr`` as a site; the currently selected implementation is installed.

        Re-registering an existing site requires the same reference
        implementation; a different optimized object is accepted only with
        ``allow_new_on`` (libraries that rebuild their patched functions on every
        call, e.g. Unsloth's exec-based patching).
        """
        existing = self.site_for(owner, attr)
        if existing is not None:
            if off_impl is not existing.off_impl and off_impl is not existing.on_impl:
                raise RuntimeError(f"site {existing.qualname}: reference implementation changed")
            if on_impl is not existing.on_impl:
                if not allow_new_on:
                    raise RuntimeError(f"site {existing.qualname}: optimized implementation changed")
                existing.on_impl = on_impl
            _set(owner, attr, _ACTIVE.resolve(existing))
            return existing
        if site_id in self.sites:
            raise RuntimeError(f"duplicate site id {site_id!r}")
        site = Site(site_id=site_id, owner=owner, attr=attr, off_impl=off_impl, on_impl=on_impl)
        self.sites[site_id] = site
        self._by_attr[(id(owner), attr)] = site
        _set(owner, attr, _ACTIVE.resolve(site))
        return site

    def apply(self, behaviour: Behaviour) -> None:
        for site in self.sites.values():
            impl = behaviour.resolve(site)
            if _get(site.owner, site.attr) is not impl:
                _set(site.owner, site.attr, impl)

    def uninstall_all(self) -> None:
        for site in self.sites.values():
            _set(site.owner, site.attr, site.off_impl)
        self.sites.clear()
        self._by_attr.clear()


SWITCHBOARD = Switchboard()


@contextlib.contextmanager
def activate(behaviour: Behaviour) -> Iterator[None]:
    """Install ``behaviour``'s implementation at every site for the duration of the block."""
    global _ACTIVE
    previous = _ACTIVE
    _ACTIVE = behaviour
    SWITCHBOARD.apply(behaviour)
    try:
        yield
    finally:
        _ACTIVE = previous
        SWITCHBOARD.apply(previous)
