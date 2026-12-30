"""from_dsl and to_spec refuse ``@components``, which they do not pass on to the schedule.

Without the annotation the components change after each reinforcer. Running
the schedule that way would not be what the program declares.
"""

from __future__ import annotations

import pytest

pytest.importorskip("contingency_dsl")

from contingency_dsl import parse  # noqa: E402
from contingency_dsl.ast import AnnotatedSchedule, Annotation, Program  # noqa: E402

from contingency.bridge import from_dsl, to_spec  # noqa: E402
from contingency.errors import ScheduleConfigError  # noqa: E402

COMPONENTS = Annotation(keyword="components", params={"order": "random"})


def _programs() -> dict[str, object]:
    mult = parse("Mult(FR2, FR3)").schedule
    annotated = AnnotatedSchedule(expr=mult, annotations=(COMPONENTS,))
    return {
        "on the schedule": annotated,
        "on the schedule of a program": Program(schedule=annotated),
        "on the program": Program(schedule=mult, program_annotations=(COMPONENTS,)),
    }


@pytest.mark.unit
@pytest.mark.parametrize("build", [from_dsl, to_spec])
@pytest.mark.parametrize("where", list(_programs()))
def test_components_are_refused(build, where: str) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ScheduleConfigError, match="@components"):
        build(_programs()[where])
