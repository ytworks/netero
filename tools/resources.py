"""Join offline ptxas spill counts to SM120 cuobjdump resources by kernel symbol."""

import argparse
import json
from pathlib import Path
import re
import subprocess


def _name(value):
    return value.strip().strip(":").strip().strip("'\"")


def _compiler(log):
    properties = {}
    entries = set()
    symbol = None
    for line in log.splitlines():
        entry = re.search(r"Compiling entry function ['\"](.+)['\"] for ['\"]sm_120['\"]", line)
        if entry:
            symbol = _name(entry[1])
            entries.add(symbol)
            continue
        function = re.search(r"Function properties for (.+)", line)
        if function:
            symbol = _name(function[1])
            continue
        if symbol:
            for size, operation in re.findall(r"(\d+) bytes spill (stores|loads)", line):
                properties.setdefault(symbol, {})[operation] = int(size)
    if not entries:
        raise ValueError("Missing ptxas SM120 entry functions. Enable verbose ptxas and wheel logs.")
    return entries, properties


def _cubin(text):
    functions = {}
    # offline.sh selects sm_120 explicitly. The single-cubin output can
    # start at "Resource usage:" without a fatbin architecture header.
    arch, symbol = "sm_120", None
    for line in text.splitlines():
        header = re.match(r"\s*arch\s*=\s*(\S+)", line)
        if header:
            arch, symbol = header[1], None
        if arch != "sm_120":
            continue
        function = re.match(r"\s*Function\s+(.+)", line)
        if function:
            symbol = _name(function[1])
            functions[symbol] = {}
        elif symbol:
            for field, size in re.findall(r"\b(REG|SHARED|STACK|LOCAL):\s*(\d+)", line):
                functions[symbol][field] = int(size)
    return functions


def inspect_kernels(log, dump):
    """Only entry functions are kernels. Separate device functions may appear too."""
    entries, properties = _compiler(log)
    functions = _cubin(dump)
    rows = []
    for name in sorted(entries):
        resources = functions.get(name, {})
        spills = properties.get(name, {})
        if not {"REG", "SHARED", "STACK", "LOCAL"} <= resources.keys():
            raise ValueError(f"Incomplete cuobjdump SM120 resource usage for {name}")
        if not {"stores", "loads"} <= spills.keys():
            raise ValueError(f"Incomplete ptxas SM120 spill counts for {name}")
        # Local memory and a nonempty stack alone are not evidence of spilling.
        rows.append(dict(symbol=name, registers=resources["REG"], shared_bytes=resources["SHARED"],
                         stack_bytes=resources["STACK"], local_bytes=resources["LOCAL"],
                         spill_store_bytes=spills["stores"], spill_load_bytes=spills["loads"],
                         spills=bool(spills["stores"] or spills["loads"])))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    rows = inspect_kernels((root / "compiler.log").read_text(), (root / "resources.txt").read_text())
    symbols = "".join(r["symbol"] + "\n" for r in rows)
    names = subprocess.check_output(["c++filt"], input=symbols, text=True).splitlines()
    if len(names) != len(rows):
        raise ValueError("Unexpected c++filt output")
    for name, row in zip(names, rows):
        row["name"] = name
    count = sum(r["spills"] for r in rows)
    report = dict(arch="sm_120", kernel_count=len(rows), kernels_with_spills=count, kernels=rows)
    (root / "resources.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"SM120 static resources for {len(rows)} kernels, {count} with spills")
    print("registers shared_B stack_B local_B spill_stores_B spill_loads_B kernel")
    for r in rows:
        print(r["registers"], r["shared_bytes"], r["stack_bytes"], r["local_bytes"],
              r["spill_store_bytes"], r["spill_load_bytes"], r["name"])


if __name__ == "__main__":
    main()
