from __future__ import annotations

import glob
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath

import pyarrow as pa
import pyarrow.parquet as pq
import yaml


class CardError(ValueError):
    """The local dataset card is outside the supported format."""


@dataclass(frozen=True)
class Shard:
    path: str
    rows: int
    fields: dict[str, str]


@dataclass(frozen=True)
class Diagnostic:
    severity: str
    code: str
    config: str
    split: str
    detail: str


@dataclass
class Split:
    config: str
    name: str
    patterns: list[str]
    files: list[Shard] = field(default_factory=list)

    @property
    def rows(self) -> int:
        return sum(shard.rows for shard in self.files)


@dataclass
class Inventory:
    splits: list[Split] = field(default_factory=list)
    diagnostics: list[Diagnostic] = field(default_factory=list)

    def issue(self, severity: str, code: str, split: Split, detail: str) -> None:
        self.diagnostics.append(Diagnostic(severity, code, split.config, split.name, detail))

    @property
    def invalid(self) -> bool:
        return any(item.severity == "error" for item in self.diagnostics)


def read_card(root: Path) -> dict:
    if not root.is_dir():
        raise CardError(f"Expected a dataset directory: {root}")
    path = root / "README.md"
    if not path.resolve().is_relative_to(root):
        raise CardError("README.md resolves outside the dataset directory.")
    with path.open(encoding="utf-8-sig") as stream:
        if stream.readline().strip() != "---":
            raise CardError("README.md must start with a YAML metadata block.")
        lines = []
        for line in stream:
            if line.strip() in {"---", "..."}:
                break
            lines.append(line)
        else:
            raise CardError("README.md has an unterminated YAML metadata block.")
    card = yaml.safe_load("".join(lines))
    if not isinstance(card, dict):
        raise CardError("README.md YAML metadata must be a mapping.")
    return card


def as_patterns(value: object) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not value or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise CardError("Expected a local path string or a nonempty list of path strings.")
    return list(dict.fromkeys(value))


def read_splits(card: dict) -> list[Split]:
    configs = card.get("configs")
    if not isinstance(configs, list) or not configs:
        raise CardError("Add an explicit configs list with data_files in README.md.")
    result = []
    config_names = set()
    for config in configs:
        if not isinstance(config, dict):
            raise CardError("Each configs entry must be a mapping.")
        name = config.get("config_name")
        if not isinstance(name, str) or not name.strip() or name in config_names:
            raise CardError(f"Expected a nonempty, unique config_name, got {name!r}.")
        config_names.add(name)
        if config.get("data_dir"):
            raise CardError(f"{name}: use README-relative paths without data_dir.")
        data_files = config.get("data_files")
        if isinstance(data_files, str) or (
            isinstance(data_files, list) and all(isinstance(item, str) for item in data_files)
        ):
            result.append(Split(name, "train", as_patterns(data_files)))
            continue
        if not isinstance(data_files, list) or not data_files:
            raise CardError(f"{name}: expected explicit data_files with split and path.")
        split_names = set()
        for entry in data_files:
            if not isinstance(entry, dict):
                raise CardError(f"{name}: each data_files entry needs split and path.")
            label = entry.get("split")
            if not isinstance(label, str) or not label.strip() or label in split_names:
                raise CardError(f"{name}: expected a nonempty, unique split, got {label!r}.")
            split_names.add(label)
            result.append(Split(name, label, as_patterns(entry.get("path"))))
    return result


def card_fields(card: dict, config_names: set[str]) -> dict[str, set[str]]:
    info = card.get("dataset_info", [])
    if isinstance(info, dict):
        info = [info]
    if not isinstance(info, list):
        raise CardError("dataset_info must be a mapping or a list of mappings.")
    result = {}
    for item in info:
        if not isinstance(item, dict):
            raise CardError("Each dataset_info entry must be a mapping.")
        name = item.get("config_name")
        if name is None and len(config_names) == 1:
            name = next(iter(config_names))
        if not isinstance(name, str) or name not in config_names:
            raise CardError(f"Unrecognized dataset_info config_name: {name!r}.")
        features = item.get("features")
        if features is None:
            continue
        if not isinstance(features, list) or not all(
            isinstance(feature, dict) and isinstance(feature.get("name"), str)
            for feature in features
        ):
            raise CardError(f"{name}: expected dataset_info.features as a list of named fields.")
        names = {feature["name"] for feature in features}
        if name in result or len(names) != len(features):
            raise CardError(f"{name}: duplicate dataset_info entry or feature name.")
        result[name] = names
    return result


def expand(root: Path, pattern: str) -> list[Path]:
    posix_path = PurePosixPath(pattern)
    windows_path = PureWindowsPath(pattern)
    if (
        posix_path.is_absolute()
        or windows_path.anchor
        or ".." in posix_path.parts
        or "\\" in pattern
        or ":" in pattern
    ):
        raise CardError(f"Expected a repository-relative path, got {pattern!r}.")
    matches = []
    for path in sorted(root.glob(pattern, case_sensitive=True)):
        if not path.resolve().is_relative_to(root):
            raise CardError(f"Matched path resolves outside this directory: {path.relative_to(root)}")
        if path.is_file():
            matches.append(path)
    return matches


def incompatible(types: list[pa.DataType]) -> bool:
    """Recognize definite scalar/container mismatches; leave coercions open."""
    kinds = set()
    for dtype in types:
        if pa.types.is_null(dtype) or isinstance(dtype, pa.BaseExtensionType):
            continue
        if (
            pa.types.is_list(dtype)
            or pa.types.is_large_list(dtype)
            or pa.types.is_fixed_size_list(dtype)
            or getattr(pa.types, "is_list_view", lambda _: False)(dtype)
            or getattr(pa.types, "is_large_list_view", lambda _: False)(dtype)
        ):
            kinds.add("list")
        elif pa.types.is_struct(dtype):
            kinds.add("struct")
        elif not (pa.types.is_map(dtype) or pa.types.is_union(dtype)):
            kinds.add("scalar")
    return len(kinds) > 1


def inspect_split(
    root: Path, split: Split, declared: set[str] | None, inventory: Inventory
) -> None:
    selected = set()
    for pattern in split.patterns:
        try:
            matches = expand(root, pattern)
        except (CardError, OSError, RuntimeError, ValueError) as exc:
            inventory.issue("error", "invalid-path", split, str(exc))
            continue
        if not matches:
            severity = "warning" if glob.has_magic(pattern) else "error"
            inventory.issue(severity, "no-matches", split, repr(pattern))
        selected.update(matches)
    if not selected:
        inventory.issue("error", "empty-split", split, "No selected files.")
        return

    by_column: dict[str, dict[pa.DataType, list[str]]] = defaultdict(lambda: defaultdict(list))
    for path in sorted(selected):
        relative = path.relative_to(root).as_posix()
        if path.suffix.lower() != ".parquet":
            inventory.issue("error", "unsupported-file", split, relative)
            continue
        try:
            with path.open("rb") as stream:
                parquet = pq.ParquetFile(stream)
                schema = parquet.schema_arrow
                rows = parquet.metadata.num_rows
        except (OSError, pa.ArrowException, ValueError) as exc:
            inventory.issue("error", "unreadable-parquet", split, f"{relative}: {exc}")
            continue
        if len(set(schema.names)) != len(schema.names):
            inventory.issue("error", "duplicate-column", split, relative)
            continue
        split.files.append(Shard(relative, rows, {col.name: str(col.type) for col in schema}))
        for col in schema:
            by_column[col.name][col.type].append(relative)

        if declared is not None:
            extras = set(schema.names) - declared
            omitted = declared - set(schema.names)
            if extras:
                inventory.issue(
                    "error", "undeclared-columns", split, f"{relative}: {', '.join(sorted(extras))}"
                )
            if omitted:
                inventory.issue(
                    "warning", "absent-declared-columns", split,
                    f"{relative}: {', '.join(sorted(omitted))}",
                )

    for column, versions in sorted(by_column.items()):
        if len(versions) > 1:
            kind = "error" if incompatible(list(versions)) else "warning"
            variants = "; ".join(f"{dtype} in {', '.join(paths)}" for dtype, paths in versions.items())
            inventory.issue(kind, "column-type-difference", split, f"{column}: {variants}")
        if declared is None and sum(map(len, versions.values())) < len(split.files):
            present = {name for paths in versions.values() for name in paths}
            missing = [shard.path for shard in split.files if shard.path not in present]
            inventory.issue(
                "warning", "column-coverage-difference", split,
                f"{column} missing from {', '.join(missing)}",
            )


def inspect(root: Path) -> Inventory:
    root = root.resolve()
    card = read_card(root)
    splits = read_splits(card)
    declared = card_fields(card, {split.config for split in splits})
    inventory = Inventory(splits)
    for split in splits:
        inspect_split(root, split, declared.get(split.config), inventory)
    return inventory


def differences(baseline: Inventory, current: Inventory) -> list[dict]:
    previous = {(split.config, split.name): split for split in baseline.splits}
    present = {(split.config, split.name): split for split in current.splits}
    result = []
    for key in sorted(previous.keys() | present.keys()):
        old, new = previous.get(key), present.get(key)
        before = {file.path: file for file in old.files} if old else {}
        after = {file.path: file for file in new.files} if new else {}
        added = sorted(after.keys() - before.keys())
        removed = sorted(before.keys() - after.keys())
        changed = [
            {"path": path, "rows_before": before[path].rows, "rows_after": after[path].rows,
             "fields_before": before[path].fields, "fields_after": after[path].fields}
            for path in sorted(before.keys() & after.keys())
            if before[path] != after[path]
        ]
        if not (added or removed or changed) and old and new and old.patterns == new.patterns:
            continue
        result.append({
            "config": key[0], "split": key[1],
            "patterns_before": old.patterns if old else [], "patterns_after": new.patterns if new else [],
            "rows_before": old.rows if old else None, "rows_after": new.rows if new else None,
            "added_files": added, "removed_files": removed, "changed_files": changed,
        })
    return result
