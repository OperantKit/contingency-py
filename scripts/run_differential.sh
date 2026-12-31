#!/usr/bin/env bash
# Run the differential tests with the Python implementation of the commit in
# tests/differential_reference.txt, and fail if a test is skipped or fewer
# cases run than asked for.
#
#   scripts/run_differential.sh [REFERENCE_VENV] [pytest arguments...]
#
# PYTHON (default: python) runs the tests; it needs contingency,
# contingency_core, pytest and hypothesis. REFERENCE_VENV (default:
# tmp/differential-reference) is made on the first run, from GitHub.
# DIFFERENTIAL_EXAMPLES (default: 1000) is the number of cases per test: a
# changeover delay that is 10% too long is found with 1000, not with 200.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON="${PYTHON:-python}"
venv="${1:-tmp/differential-reference}"
[ $# -gt 0 ] && shift
export DIFFERENTIAL_EXAMPLES="${DIFFERENTIAL_EXAMPLES:-1000}"

# The copy of the requirement is written last: it marks a complete install.
stamp="$venv/differential_reference.txt"
if ! cmp -s tests/differential_reference.txt "$stamp"; then
  "$PYTHON" -m venv --clear "$venv"
  "$venv/bin/python" -m pip install --quiet --disable-pip-version-check \
    --no-deps -r tests/differential_reference.txt
  cp tests/differential_reference.txt "$stamp"
fi
export DIFFERENTIAL_REFERENCE_PYTHON="$venv/bin/python"

report="$(mktemp)"
trap 'rm -f "$report"' EXIT
"$PYTHON" -m pytest tests/test_differential_rs.py tests/test_differential_reference.py \
  -q -rs -o junit_family=xunit1 --junitxml="$report" "$@"

"$PYTHON" - "$report" <<'PY'
import os
import sys
import xml.etree.ElementTree as ET

asked = int(os.environ["DIFFERENTIAL_EXAMPLES"])
cases = {"test_differential_rs": 0, "test_differential_reference": 0}
skipped = 0
for case in ET.parse(sys.argv[1]).getroot().iter("testcase"):
    skipped += case.find("skipped") is not None
    for prop in case.iter("property"):
        if prop.get("name") == "cases":
            cases[case.get("classname").rpartition(".")[2]] += int(prop.get("value"))
for name, n in cases.items():
    print(f"{name}: {n} cases")
if skipped:
    sys.exit(f"error: {skipped} differential tests were skipped")
if min(cases.values()) < asked:
    sys.exit(f"error: fewer than {asked} cases")
PY
