"""Pinned FAIR-Chem source for the converter, reference and comparison path A."""

from pathlib import Path

SOURCE = "c08e91316ec1cf4ded774442c5518e7fa7635506"


def reference_table_roles(atom_refs, form_refs):
    """Retain the argument associated with each basename in the legacy hash map."""
    paths = {"atom_refs": atom_refs, "form_refs": form_refs}
    roles = {key: Path(path).name for key, path in paths.items() if path}
    if len(set(roles.values())) != len(roles):
        raise ValueError("Reference tables must have distinct filenames")
    return roles


def check_reference_roles(provenance, roles):
    """Older NETUMA02 sidecars and CPU references only recorded file hashes."""
    if roles is not None and "reference_roles" in provenance and roles != provenance["reference_roles"]:
        raise ValueError("Reference table roles differ from conversion")
