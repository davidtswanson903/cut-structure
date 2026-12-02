"""Write tables/conformance.tex from records/ and the computed readings; refuse while a record is malformed."""
import sys

from compute import ROOT
from compute.conformance import all_verdicts, problems, table_tex


def main() -> int:
    found = problems()
    for line in found:
        print(line)
    if found:
        return 1
    rows = all_verdicts()
    (ROOT / "tables" / "conformance.tex").write_text(table_tex(), encoding="utf-8", newline="\n")
    print(f"wrote tables/conformance.tex: {len(rows)} rows of records, forms and readings")
    return 0


if __name__ == "__main__":
    sys.exit(main())
