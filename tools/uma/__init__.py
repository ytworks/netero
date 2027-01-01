"""Pinned FAIR-Chem source for the converter, reference and comparison path A."""

from pathlib import Path

SOURCE = "c08e91316ec1cf4ded774442c5518e7fa7635506"


def reference_table_hashes(entries):
    """NETUMA02 provenance keys are basenames, even for tables in different folders."""
    tables = {}
    for path, checksum in entries:
        name = Path(path).name
        if name in tables:
            raise ValueError("Reference tables must have distinct filenames")
        tables[name] = checksum
    return tables
