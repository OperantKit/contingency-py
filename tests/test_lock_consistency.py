"""``requirements.lock`` pins the third-party dependencies of ``.[test,gym]``.

The lock is a pip constraints file: one ``name==version`` line per package
that pip takes from PyPI. OperantKit packages are not in it, because they are
installed from GitHub, and neither are paths of the machine that wrote it.
"""

from __future__ import annotations

import re
import tomllib
from importlib import metadata
from pathlib import Path
from typing import Any

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parent.parent
LOCK = ROOT / "requirements.lock"

#: Extras the lock is made from, the same ones CI installs.
EXTRAS = ("test", "gym")
#: OperantKit packages, which are installed from GitHub or from a built wheel.
UNLOCKED = frozenset(
    {"operantkit-contingency-py", "operantkit-contingency-dsl-py", "operantkit-contingency-core"}
)
#: Environment markers are evaluated for this platform, whatever runs the test.
MARKER_ENV = {
    "python_version": "3.11",
    "python_full_version": "3.11.0",
    "implementation_name": "cpython",
    "platform_python_implementation": "CPython",
    "sys_platform": "linux",
    "platform_system": "Linux",
    "platform_machine": "x86_64",
    "os_name": "posix",
}

PIN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*==[0-9][A-Za-z0-9.!+]*")


def lock_lines() -> list[str]:
    """Lines of the lock without comments and blank lines."""
    assert LOCK.is_file(), f"{LOCK.name} is missing"
    lines = LOCK.read_text(encoding="utf-8").splitlines()
    return [line for line in lines if line.strip() and not line.startswith("#")]


def locked() -> dict[str, str]:
    """Canonical name to version, for every well-formed line."""
    pairs = [line.split("==", 1) for line in lock_lines() if PIN.fullmatch(line)]
    return {str(canonicalize_name(name)): version for name, version in pairs}


def direct_requirements() -> list[Requirement]:
    """Requirements of the package and of ``EXTRAS`` that apply on ``MARKER_ENV``."""
    project: dict[str, Any] = tomllib.loads(
        (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )["project"]
    texts = list(project["dependencies"])
    for extra in EXTRAS:
        texts += project["optional-dependencies"][extra]
    requirements = [Requirement(text) for text in texts]
    return [r for r in requirements if applies(r, set())]


def applies(requirement: Requirement, extras: set[str]) -> bool:
    """Whether the requirement is needed when its package is asked for ``extras``."""
    marker = requirement.marker
    if marker is None:
        return True
    return any(marker.evaluate({**MARKER_ENV, "extra": extra}) for extra in ("", *extras))


def installed_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def installed_closure() -> set[str]:
    """Third-party names reached from the direct requirements.

    Dependencies are read from the installed metadata, those of the OperantKit
    packages included. A package that is not installed is listed without its
    own dependencies.
    """
    queue = [(r.name, set(r.extras)) for r in direct_requirements()]
    seen: set[tuple[str, frozenset[str]]] = set()
    while queue:
        name, extras = queue.pop()
        key = (str(canonicalize_name(name)), frozenset(extras))
        if key in seen:
            continue
        seen.add(key)
        if installed_version(name) is None:
            continue
        for text in metadata.requires(name) or []:
            requirement = Requirement(text)
            if applies(requirement, extras):
                queue.append((requirement.name, set(requirement.extras)))
    return {name for name, _ in seen} - UNLOCKED


def test_every_line_is_an_exact_pin() -> None:
    """No editable line, URL, path or version range."""
    lines = lock_lines()
    assert lines
    assert [line for line in lines if not PIN.fullmatch(line)] == []


def test_no_package_is_pinned_twice() -> None:
    assert len(locked()) == len(lock_lines())


def test_text_has_no_path() -> None:
    """Comments included: the lock must make sense in any clone."""
    text = LOCK.read_text(encoding="utf-8") if LOCK.is_file() else pytest.fail("no lock")
    assert [word for word in ("file:", "git+", "-e git", "/", "\\") if word in text] == []


def test_operantkit_packages_are_not_pinned() -> None:
    assert UNLOCKED & locked().keys() == set()


def test_direct_requirements_are_pinned_to_versions_they_allow() -> None:
    pins = locked()
    direct = [r for r in direct_requirements() if canonicalize_name(r.name) not in UNLOCKED]
    assert [r.name for r in direct if canonicalize_name(r.name) not in pins] == []
    outside = [
        f"{r} does not allow {pins[canonicalize_name(r.name)]}"
        for r in direct
        if not r.specifier.contains(pins[canonicalize_name(r.name)], prereleases=True)
    ]
    assert outside == []


def test_lock_is_the_full_dependency_closure() -> None:
    """In an environment installed from the lock, nothing is missing or left over."""
    pins = locked()
    closure = installed_closure()
    # Other versions may have other dependencies, so only the locked ones are compared.
    differing = [name for name in closure & pins.keys() if installed_version(name) != pins[name]]
    if differing:
        pytest.skip(f"not installed at the locked versions: {sorted(differing)}")
    assert closure == set(pins)
