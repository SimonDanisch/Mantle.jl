"""Compare shared assertions and report explicitly unavailable device capabilities."""

import os
from collections import Counter
from pathlib import Path


def read_inventory(directory):
    directory = Path(directory)
    if not (directory / "suite.tsv").stat().st_size:
        raise ValueError(f"Empty test inventory in {directory}")
    rows = []
    for file in sorted(directory.glob("*.tsv")):
        rows.extend(line.split("\t", 3) for line in file.read_text().splitlines())
    return rows


def assertions(rows, peer_rows):
    peer_unavailable = {row[1] for row in peer_rows if row[0] == "unavailable"}
    return Counter(
        site
        for status, scope, site, *_ in rows
        if status in ("ran", "known")
        and not any(scope == gated or scope.startswith(gated + " / ") for gated in peer_unavailable)
    )


def main():
    inventories = {
        label: read_inventory(f"mantle-tests-{backend}")
        for label, backend in (("Lavapipe", "vulkan"), ("Metal", "metal"))
    }
    lavapipe, metal = inventories.values()
    v = assertions(lavapipe, metal)
    m = assertions(metal, lavapipe)
    for name, difference in (("missing-on-metal", v - m), ("extra-on-metal", m - v)):
        Path(f"{name}.tsv").write_text(
            "".join(f"{count}\t{site}\n" for site, count in sorted(difference.items()))
        )

    lines = ["## Shared Mantle suite", ""]
    for label, rows in inventories.items():
        exceptions = Counter(tuple(row[1:]) for row in rows if row[0] != "ran")
        lines.extend((f"### {label}", ""))
        if not exceptions:
            lines.extend(("All test capabilities available.", ""))
        for exception, count in sorted(exceptions.items()):
            scope, *site, reason = exception
            location = f" at `{site[0]}`" if site else ""
            repetitions = f" ({count} assertions)" if count > 1 else ""
            lines.append(f"- Broken{location}{repetitions} · {scope} · {reason}")
        lines.append("")
    lines.append(f"Assertion differences outside unavailable scopes · {sum((v - m).values())} missing, {sum((m - v).values())} extra on Metal.")
    report = "\n".join(lines) + "\n"
    print(report)
    Path("capability-report.md").write_text(report)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as output:
            output.write(report)
    if v != m:
        raise SystemExit("Metal and Lavapipe ran different assertions outside declared capability scopes")


if __name__ == "__main__":
    main()
