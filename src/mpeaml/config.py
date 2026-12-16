"""Config loading with `extends`, validation and task selection."""

from __future__ import annotations

import copy
import datetime as dt
import difflib
import math
import re
from collections.abc import Hashable, Iterable, Mapping
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import yaml
from yaml.constructor import ConstructorError

from . import SPEC_VERSION
from .paths import ROOT

DEFAULT_CONFIG = "configs/default.yaml"

# Fixed vocabularies; config values must come from these.
STANDARD_COLUMNS = (
    "ref_id", "formula", "microstructure", "processing", "phase_class", "grain_size_um",
    "density_exp", "density_calc_src", "hv", "test_type", "test_temperature", "ys", "uts",
    "elongation", "elongation_plastic", "e_exp", "e_calc_src", "o_wppm", "n_wppm", "c_wppm",
    "doi", "year", "title",
)
TARGET_COLUMNS = ("hv", "ys", "uts", "elongation", "e_exp")
CONDITION_COLUMNS = ("test_type", "test_temperature")
TEMPERATURE_SELECTORS = ("rt", "non_rt")
BASE_RULES = ("reference_rt", "physics_rom_e")
MODES = ("direct", "delta", "ratio")
HYPOTHESIS_VERSIONS = ("engineered", "grouped")
ELEMENT_CATEGORIES = ("tm_3d", "tm_4d5d", "sp_metal", "metalloid_nonmetal", "lanthanide")
DESCRIPTORS = ("d_smix", "d_delta", "d_vec", "d_dchi", "d_tm", "d_e_rom")
REFERENCE_KEYS = ("doi", "comp_key", "processing", "test_type")
GROUP_KEYS = ("comp_key", "doi")
DATE_COLUMNS = ("year",)
HOLDOUT_MODES = ("shared", "per_task")   # split.holdout: one test list for every task (2.3) / one draw per task (2.2)
MONOTONE_COLUMNS = (
    "test_temperature", "d_homologous_t", *DESCRIPTORS, *(f"xcat_{c}" for c in ELEMENT_CATEGORIES),
)
FEATURE_VERSIONS = ("original", "grouped", "engineered")
BO_STRATEGIES = ("random", "gp_mean", "gp_qlognei", "rule_al", "rule_low_vec", "et_mean")   # "random" is the baseline
BO_AGGREGATES = ("median",)
BO_FIXED_KEYS = ("processing", "test_type")               # categorical inputs a pool can be fixed on
EXTERNAL_PROTOCOLS = ("ev1",)                            # external validation protocols (docs/design_decisions.md)
EXTERNAL_HARDNESS_UNITS = ("GPa", "HV")                  # GPa is converted to HV (x 1000 / 9.80665)
LGBM_FIXED_REQUIRED = {"n_jobs": 1, "deterministic": True, "force_row_wise": True}
RESERVED_MODEL_PARAMS = ("n_jobs", "random_state")
MAX_SEED = 2**32 - 1

_IDENT = r"[a-z][a-z0-9_]*"
_ELEMENT = r"[A-Z][a-z]?"
_RECORD_ID = r"r\d{5,}"
_UNDOTTED_EXP = re.compile(r"[-+]?\d+[eE][-+]?\d+")


class ConfigError(ValueError):
    """Invalid configuration; `errors` lists every problem found."""

    def __init__(self, errors: Iterable[str], name: str | None = None):
        self.errors = list(errors)
        where = f" {name!r}" if name else ""
        lines = "\n".join(f"  - {e}" for e in self.errors)
        super().__init__(f"invalid config{where} ({len(self.errors)} problem(s)):\n{lines}")


# ---------------------------------------------------------------- loading


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate mapping keys."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                continue
            key = self.construct_object(key_node, deep=True)
            if isinstance(key, Hashable):
                if key in seen:
                    raise ConstructorError(None, None, f"duplicate key {key!r}", key_node.start_mark)
                seen.add(key)
        return super().construct_mapping(node, deep=deep)


def _read_yaml(path: Path) -> dict:
    try:
        data = yaml.load(path.read_text(encoding="utf-8-sig"), Loader=_UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise ConfigError([f"{path.name}: invalid YAML: {exc}"]) from exc
    if not isinstance(data, dict):
        raise ConfigError([f"{path.name}: top level must be a mapping"])
    return data


def deep_merge(base: Mapping, override: Mapping) -> dict:
    """Copy of `base` updated by `override`: dicts merge recursively, lists and scalars are replaced."""
    merged = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def find_config(path: str | Path | None = None) -> Path:
    """Locate a config: absolute, else relative to CWD, else relative to ROOT."""
    if path is None:
        candidates = [ROOT / DEFAULT_CONFIG]
    else:
        given = Path(path)
        candidates = [given] if given.is_absolute() else [Path.cwd() / given, ROOT / given]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise ConfigError([f"config file not found: {path if path is not None else DEFAULT_CONFIG}"])


def load_config(path: str | Path | None = None) -> dict:
    """Read a config file and apply `extends` recursively (no validation)."""
    return _load(find_config(path), ())


def _load(path: Path, chain: tuple[Path, ...]) -> dict:
    path = path.resolve()
    if path in chain:
        raise ConfigError([f"extends cycle: {' -> '.join(p.name for p in (*chain, path))}"])
    if not path.is_file():
        source = f" (extends in {chain[-1].name})" if chain else ""
        raise ConfigError([f"config file not found: {path.name}{source}"])
    data = _read_yaml(path)
    parent = data.pop("extends", None)
    if parent is None:
        return data
    if not isinstance(parent, str) or not parent.strip():
        raise ConfigError([f"{path.name}: extends must be a file path"])
    return deep_merge(_load(path.parent / parent, (*chain, path)), data)


# ------------------------------------------------------------ validators
# Each node checks a value, appends "<path>: <problem>" to `errors`, and
# returns the normalized value (ints become floats where a float is expected).


def _join(path: str, key: Any) -> str:
    return f"{path}.{key}" if path else str(key)


def _show(value: Any) -> str:
    if value is None:
        return "null"
    text = repr(value)
    return f"{type(value).__name__} {text if len(text) <= 60 else text[:57] + '...'}"


def _unknown(kind: str, value: Any, choices: Iterable[Any]) -> str:
    names = [str(c) for c in choices]
    hint = difflib.get_close_matches(str(value), names, n=1)
    tail = f" (did you mean {hint[0]!r}?)" if hint else ""
    return f"unknown {kind} {value!r}; expected one of: {', '.join(names)}{tail}"


def _range(lo, hi, lo_open=False, hi_open=False) -> str:
    lt_lo, lt_hi = ("<" if lo_open else "<="), ("<" if hi_open else "<=")
    if lo is not None and hi is not None:
        return f"{lo} {lt_lo} x {lt_hi} {hi}"
    if lo is not None:
        return f"x {'>' if lo_open else '>='} {lo}"
    return f"x {lt_hi} {hi}"


class _Str:
    def __init__(self, choices=None, pattern=None):
        self.choices, self.pattern = choices, pattern

    def __call__(self, value, path, errors, kind="value"):
        if not isinstance(value, str):
            errors.append(f"{path}: expected a string, got {_show(value)}")
        elif self.choices is not None and value not in self.choices:
            errors.append(f"{path}: {_unknown(kind, value, self.choices)}")
        elif self.pattern is not None and not re.fullmatch(self.pattern, value):
            errors.append(f"{path}: {kind} {value!r} does not match {self.pattern}")
        elif not value.strip():
            errors.append(f"{path}: empty string")
        return value


class _Int:
    def __init__(self, lo=None, hi=None):
        self.lo, self.hi = lo, hi

    def __call__(self, value, path, errors):
        if isinstance(value, bool) or not isinstance(value, int):
            errors.append(f"{path}: expected an integer, got {_show(value)}")
        elif (self.lo is not None and value < self.lo) or (self.hi is not None and value > self.hi):
            errors.append(f"{path}: {value} is out of range {_range(self.lo, self.hi)}")
        return value


class _Float:
    def __init__(self, lo=None, hi=None, lo_open=False, hi_open=False):
        self.lo, self.hi, self.lo_open, self.hi_open = lo, hi, lo_open, hi_open

    def __call__(self, value, path, errors):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            hint = ""
            if isinstance(value, str) and _UNDOTTED_EXP.fullmatch(value):
                hint = " (YAML reads 1e-3 as a string; write 1.0e-3)"
            errors.append(f"{path}: expected a number, got {_show(value)}{hint}")
            return value
        number = float(value)
        if not math.isfinite(number):
            errors.append(f"{path}: must be finite, got {value}")
            return value
        low = self.lo is not None and (number <= self.lo if self.lo_open else number < self.lo)
        high = self.hi is not None and (number >= self.hi if self.hi_open else number > self.hi)
        if low or high:
            errors.append(f"{path}: {value} is out of range {_range(self.lo, self.hi, self.lo_open, self.hi_open)}")
        return number


class _Bool:
    def __call__(self, value, path, errors):
        if not isinstance(value, bool):
            errors.append(f"{path}: expected true or false, got {_show(value)}")
        return value


class _Sign:
    def __call__(self, value, path, errors):
        if isinstance(value, bool) or not isinstance(value, int) or value not in (-1, 1):
            errors.append(f"{path}: expected +1 or -1, got {_show(value)}")
        return value


class _Scalar:
    """Free-form model parameter: string, finite number, bool or null."""

    def __call__(self, value, path, errors):
        ok = value is None or isinstance(value, (str, bool, int))
        if not ok and not (isinstance(value, float) and math.isfinite(value)):
            errors.append(f"{path}: expected a scalar (string, number, bool or null), got {_show(value)}")
        return value


class _Date:
    """Calendar date: a YAML date (2026-12-05) or the string 'YYYY-MM-DD'; normalized to the string."""

    def __call__(self, value, path, errors):
        if isinstance(value, dt.date) and not isinstance(value, dt.datetime):
            return value.isoformat()
        if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            try:
                return dt.date.fromisoformat(value).isoformat()
            except ValueError:
                pass
        errors.append(f"{path}: expected a date YYYY-MM-DD, got {_show(value)}")
        return value


class _Nullable:
    def __init__(self, node):
        self.node = node

    def __call__(self, value, path, errors):
        return None if value is None else self.node(value, path, errors)


class _RelPath:
    def __call__(self, value, path, errors):
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{path}: expected a relative path, got {_show(value)}")
            return value
        posix = PurePosixPath(value.replace("\\", "/"))
        if posix.is_absolute() or PureWindowsPath(value).drive or ".." in posix.parts:
            errors.append(f"{path}: must be relative to ROOT without '..' (no machine-specific paths), got {value!r}")
        return value


class _Interval:
    """[low, high] with low < high."""

    def __init__(self, positive=False):
        self.bound = _Float(lo=0, lo_open=True) if positive else _Float()

    def __call__(self, value, path, errors):
        if not isinstance(value, list) or len(value) != 2:
            errors.append(f"{path}: expected [low, high], got {_show(value)}")
            return value
        low, high = (self.bound(v, f"{path}[{i}]", errors) for i, v in enumerate(value))
        if type(low) is float and type(high) is float and not low < high:
            errors.append(f"{path}: low must be below high, got [{low}, {high}]")
        return [low, high]


class _List:
    def __init__(self, item, min_len=0, unique=True):
        self.item, self.min_len, self.unique = item, min_len, unique

    def __call__(self, value, path, errors):
        if not isinstance(value, list):
            errors.append(f"{path}: expected a list, got {_show(value)}")
            return value
        out = [self.item(v, f"{path}[{i}]", errors) for i, v in enumerate(value)]
        if len(value) < self.min_len:
            errors.append(f"{path}: needs at least {self.min_len} item(s)")
        if self.unique:
            dups = []
            for i, v in enumerate(value):
                if v in value[:i] and v not in dups:
                    dups.append(v)
            if dups:
                errors.append(f"{path}: duplicate items {', '.join(map(repr, dups))}")
        return out


class _Map:
    """Mapping with free keys (optionally validated) and uniform values."""

    def __init__(self, value, keys=None, min_len=0):
        self.value, self.keys, self.min_len = value, keys, min_len

    def __call__(self, value, path, errors):
        if not isinstance(value, dict):
            errors.append(f"{path}: expected a mapping, got {_show(value)}")
            return value
        if len(value) < self.min_len:
            errors.append(f"{path}: needs at least {self.min_len} entry")
        out = {}
        for key, item in value.items():
            where = _join(path, key)
            if not isinstance(key, str):
                errors.append(f"{where}: key must be a string, got {_show(key)}")
            elif self.keys is not None:
                self.keys(key, where, errors, kind="key")
            out[key] = self.value(item, where, errors)
        return out


class _Struct:
    """Mapping with a fixed set of required keys; unknown keys are errors."""

    def __init__(self, **fields):
        self.fields = fields

    def __call__(self, value, path, errors):
        if not isinstance(value, dict):
            errors.append(f"{path or 'config'}: expected a mapping, got {_show(value)}")
            return value
        out = {}
        for key, node in self.fields.items():
            if key in value:
                out[key] = node(value[key], _join(path, key), errors)
            else:
                errors.append(f"{_join(path, key)}: missing key")
        for key in value:
            if key not in self.fields:
                hint = difflib.get_close_matches(str(key), list(self.fields), n=1)
                errors.append(f"{_join(path, key)}: unknown key" + (f" (did you mean {hint[0]!r}?)" if hint else ""))
        return out


_TASK = _Struct(
    target=_Str(choices=TARGET_COLUMNS),
    unit=_Str(),
    select=_Map(_Str(), keys=_Str(choices=CONDITION_COLUMNS)),
    condition_inputs=_List(_Str(choices=CONDITION_COLUMNS)),
    base=_Nullable(_Str(choices=BASE_RULES)),
)
_MODEL_PARAMS = _Map(_Scalar(), keys=_Str(pattern=r"[A-Za-z_][A-Za-z0-9_]*"))
_SEED = _Int(0, MAX_SEED)

_SCHEMA = _Struct(
    spec_version=_Str(choices=(SPEC_VERSION,)),
    data=_Struct(
        commit=_Str(pattern=r"[0-9a-f]{40}"),
        url_template=_Str(pattern=r"https://\S*\{commit\}\S*"),
        sha256=_Str(pattern=r"[0-9a-f]{64}"),
        raw_file=_RelPath(),
        column_map=_Map(_Str(choices=STANDARD_COLUMNS)),
        rt_range=_Interval(),
        processing_vocab=_List(_Str(pattern=r"[A-Z][A-Z0-9_]*"), min_len=1),
        test_type_vocab=_List(_Str(pattern=r"[A-Z][A-Z0-9_]*"), min_len=1),
    ),
    tasks=_Map(_TASK, keys=_Str(pattern=_IDENT), min_len=1),
    positive_targets=_List(_Str(choices=TARGET_COLUMNS)),
    missing_temperature_as_rt=_Map(_Bool()),
    reference=_Struct(
        keys=_List(_Str(choices=REFERENCE_KEYS), min_len=1),
        by_record=_Map(_Str(pattern=_RECORD_ID), keys=_Str(pattern=_RECORD_ID)),
    ),
    elements=_Struct(
        extra=_List(_Str(pattern=_ELEMENT)),
        categories=_List(_Str(choices=ELEMENT_CATEGORIES)),
    ),
    descriptors=_List(_Str(choices=DESCRIPTORS)),
    split=_Struct(
        group_keys=_List(_Str(choices=GROUP_KEYS), min_len=1),
        holdout=_Str(choices=HOLDOUT_MODES),
        max_test_group_share=_Float(0, 1, lo_open=True),
        date_col=_Nullable(_Str(choices=DATE_COLUMNS)),
        test_size=_Float(0, 1, lo_open=True, hi_open=True),
        random_state=_SEED,
        test_group_ids=_List(_Int(0)),
        max_folds=_Int(2),
        cv_repeats=_Int(1),
        min_element_groups=_Int(1),
    ),
    modeling=_Struct(
        repeats=_Int(1),
        modes_with_base=_List(_Str(choices=MODES), min_len=1),
        modes_no_base=_List(_Str(choices=("direct",)), min_len=1),
        feature_hypothesis=_Map(_Nullable(_Str()), keys=_Str(choices=HYPOTHESIS_VERSIONS)),
        simple_tie_pct=_Float(0, 100, hi_open=True),
        stable_std_ratio=_Float(1),
        assessment_weights=_Struct(accuracy=_Float(0), floor_gain=_Float(0), stability=_Float(0)),
        optuna=_Struct(trials=_Int(1), seed=_SEED, inner_max_folds=_Int(2), one_se_rule=_Bool()),
        learning_curve=_Struct(enabled=_Bool(), repeats=_Int(1)),
        bound_tol=_Float(0, 0.5, hi_open=True),
        param_stable_spread=_Float(0, 1),
        split_sensitivity=_Bool(),
        dev_check=_Struct(min_effect_pct=_Float(0, 100, lo_open=True),                # development verdict (2.3)
                          bootstrap=_Struct(n=_Int(100), seed=_SEED, level=_Float(0, 1, lo_open=True, hi_open=True))),
        rf_params=_MODEL_PARAMS,
        et_params=_MODEL_PARAMS,
        lgbm_untuned=_MODEL_PARAMS,
        lgbm_fixed=_MODEL_PARAMS,
        ridge_alphas=_Struct(log10_min=_Float(), log10_max=_Float(), num=_Int(1)),
        gp=_Struct(
            nu=_Float(0, lo_open=True),
            n_restarts_optimizer=_Int(0),
            noise_init=_Float(0, lo_open=True),
            bounds=_Struct(
                constant=_Interval(positive=True),
                length_scale=_Interval(positive=True),
                noise=_Interval(positive=True),
            ),
        ),
        monotone_rules=_Map(_Map(_Sign(), keys=_Str(choices=MONOTONE_COLUMNS))),
        monotone_by_element=_Map(_Map(_Sign(), keys=_Str(pattern=_ELEMENT))),
        monotone_base_y=_Bool(),
        monotone_hypothesis=_Map(_Str()),
        monotone_confirmed=_Map(_Bool()),
    ),
    evaluation=_Struct(
        strong_min_flags=_Int(2, 4),
        shap_kernel_background=_Int(1),
        independent_check_samples=_Int(1),
        importance=_Struct(n_repeats=_Int(1), top_n=_Int(1), ale_bins=_Int(2)),   # descriptive only
    ),
    report=_Struct(tasks_per_page=_Int(1), highlight_systems=_Int(1),
                   reference_only_below_pct=_Float(0, 100),                      # descriptive only
                   external_spec=_Str(pattern=r"\d+\.\d+")),                    # spec_version of the external validation
    bo=_Struct(
        task=_Str(pattern=_IDENT),
        fixed=_Map(_Str(), keys=_Str(choices=BO_FIXED_KEYS)),
        feature_version=_Str(choices=FEATURE_VERSIONS),
        aggregate=_Str(choices=BO_AGGREGATES),
        top_pct=_Float(0, 100, lo_open=True, hi_open=True),
        n_init=_Int(1),
        budget=_Int(2),
        n_seeds=_Int(1),
        seed=_SEED,
        strategies=_List(_Str(choices=BO_STRATEGIES), min_len=1),
        acq_mc_samples=_Int(1),
        report_at=_List(_Int(1)),
        change_log=_List(_Struct(date=_Date(), change=_Str(), reason=_Str(), seen_results=_Bool()), unique=False),
    ),
    external=_Struct(                                                  # external validation (EV1)
        enabled=_Bool(),
        protocol=_Str(choices=EXTERNAL_PROTOCOLS),
        task=_Str(pattern=_IDENT),
        source=_Struct(
            doi=_Str(),
            url=_Str(pattern=r"https://\S+"),
            file_name=_Str(),
            md5=_Str(pattern=r"[0-9a-f]{32}"),
            sha256=_Nullable(_Str(pattern=r"[0-9a-f]{64}")),
            raw_file=_RelPath(),
        ),
        columns=_Struct(elements=_Map(_Str(), keys=_Str(pattern=_ELEMENT)), hardness=_Nullable(_Str())),
        hardness_unit=_Str(choices=EXTERNAL_HARDNESS_UNITS),
        assume=_Struct(processing=_Str(), test_temperature=_Float()),
        family_elements=_List(_Str(pattern=_ELEMENT), min_len=1),
        match_tol=_Float(0, 1),
        min_primary=_Int(1),
        min_group=_Int(2),
        min_effect_pct=_Float(0, 100),
        bootstrap=_Struct(n=_Int(100), seed=_SEED, level=_Float(0, 1, lo_open=True, hi_open=True)),
        change_log=_List(_Struct(date=_Date(), change=_Str(), reason=_Str(), seen_results=_Bool()), unique=False),
    ),
    joint=_Struct(                                                     # joint evaluation (descriptive only)
        pairs=_Map(_Struct(tasks=_List(_Str(pattern=_IDENT), min_len=2), ordered=_Bool()),
                   keys=_Str(pattern=_IDENT), min_len=1),
        min_groups=_Int(2),
        bootstrap=_Struct(n=_Int(100), seed=_SEED, level=_Float(0, 1, lo_open=True, hi_open=True)),
        change_log=_List(_Struct(date=_Date(), change=_Str(), reason=_Str(), seen_results=_Bool()), unique=False),
    ),
)


# ------------------------------------------------------- cross-key checks


def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _cross_check(cfg: dict, errors: list[str]) -> None:
    """Rules spanning several keys; values that already failed are skipped."""
    data, split, modeling = (_dict(cfg.get(k)) for k in ("data", "split", "modeling"))
    tasks = _dict(cfg.get("tasks"))
    vocab = data.get("test_type_vocab") if isinstance(data.get("test_type_vocab"), list) else []

    for task_id, task in tasks.items():
        if not isinstance(task, dict):
            continue
        where = f"tasks.{task_id}"
        select = _dict(task.get("select"))
        test_type, temperature = select.get("test_type"), select.get("test_temperature")
        if isinstance(test_type, str) and test_type not in vocab:
            errors.append(f"{where}.select.test_type: {_unknown('value', test_type, vocab)}")
        if isinstance(temperature, str) and temperature not in TEMPERATURE_SELECTORS:
            errors.append(f"{where}.select.test_temperature: {_unknown('value', temperature, TEMPERATURE_SELECTORS)}")
        base, target = task.get("base"), task.get("target")
        if base == "reference_rt" and (target != "ys" or temperature != "non_rt"):
            errors.append(f"{where}.base: reference_rt needs target ys and select test_temperature: non_rt")
        if base == "physics_rom_e" and target != "e_exp":
            errors.append(f"{where}.base: physics_rom_e needs target e_exp")

    for where, mapping in (
        ("missing_temperature_as_rt", cfg.get("missing_temperature_as_rt")),
        ("modeling.monotone_rules", modeling.get("monotone_rules")),
        ("modeling.monotone_by_element", modeling.get("monotone_by_element")),
        ("modeling.monotone_confirmed", modeling.get("monotone_confirmed")),
    ):
        for key in _dict(mapping):
            if key not in tasks:
                errors.append(f"{where}.{key}: {_unknown('task', key, tasks)}")

    if isinstance(data.get("column_map"), dict):
        names = [v for v in data["column_map"].values() if isinstance(v, str)]
        dups = sorted({v for v in names if names.count(v) > 1})
        missing = [c for c in STANDARD_COLUMNS if c not in names]
        if dups:
            errors.append(f"data.column_map: several source columns map to {', '.join(dups)}")
        if missing:
            errors.append(f"data.column_map: no source column for {', '.join(missing)}")

    for where, values, why in (
        ("reference.keys", _dict(cfg.get("reference")).get("keys"), "reference and target must share a group"),
        ("split.group_keys", split.get("group_keys"), "one composition must belong to one group"),
    ):
        if isinstance(values, list) and "comp_key" not in values:
            errors.append(f"{where}: must include comp_key ({why})")

    categories = _dict(cfg.get("elements")).get("categories")
    if isinstance(categories, list):
        missing = [c for c in ELEMENT_CATEGORIES if c not in categories]
        if missing:
            errors.append(f"elements.categories: missing {', '.join(missing)} (categories are fixed by rule)")

    if split.get("holdout") == "shared":
        if split.get("date_col") in DATE_COLUMNS:          # an invalid value is already reported
            errors.append("split.date_col: must be null with split.holdout: shared (per_task only)")
        if isinstance(split.get("test_group_ids"), list) and any(_is_int(g) for g in split["test_group_ids"]):
            errors.append("split.test_group_ids: must be empty with split.holdout: shared (per_task only)")
        size = split.get("test_size")
        if type(size) is float and 0 < size < 1 and abs(1 / size - round(1 / size)) >= 1e-9:
            errors.append(f"split.test_size: 1 / test_size must be a whole number with split.holdout: shared "
                          f"(one group in 1 / test_size), got {size}")

    repeats, cv_repeats = modeling.get("repeats"), split.get("cv_repeats")
    if _is_int(repeats) and _is_int(cv_repeats) and repeats > cv_repeats:
        errors.append(f"modeling.repeats: {repeats} exceeds split.cv_repeats ({cv_repeats})")

    fixed = modeling.get("lgbm_fixed")
    if isinstance(fixed, dict):
        for key, want in LGBM_FIXED_REQUIRED.items():
            got = fixed.get(key)
            if type(got) is not type(want) or got != want:
                literal = "true" if want is True else want
                errors.append(f"modeling.lgbm_fixed.{key}: must be {literal} for reproducible single-thread runs")
    for name in ("rf_params", "et_params", "lgbm_untuned"):
        reserved = set(RESERVED_MODEL_PARAMS) | (set(_dict(fixed)) if name == "lgbm_untuned" else set())
        for key in _dict(modeling.get(name)):
            if key in reserved:
                errors.append(f"modeling.{name}.{key}: reserved (n_jobs, random_state and lgbm_fixed keys are set by the code)")

    ridge = _dict(modeling.get("ridge_alphas"))
    low, high, num = ridge.get("log10_min"), ridge.get("log10_max"), ridge.get("num")
    if type(low) is float and type(high) is float and _is_int(num) and (low > high or (low == high and num > 1)):
        errors.append("modeling.ridge_alphas: log10_min must be below log10_max (equal only when num is 1)")

    gp = _dict(modeling.get("gp"))
    noise, init = _dict(gp.get("bounds")).get("noise"), gp.get("noise_init")
    if (
        type(init) is float and isinstance(noise, list) and len(noise) == 2
        and all(type(v) is float for v in noise) and not noise[0] <= init <= noise[1]
    ):
        errors.append(f"modeling.gp.noise_init: {init} is outside bounds.noise [{noise[0]}, {noise[1]}]")

    weights = _dict(modeling.get("assessment_weights"))
    if weights and all(type(v) is float for v in weights.values()) and sum(weights.values()) <= 0:
        errors.append("modeling.assessment_weights: at least one weight must be positive")

    _check_bo(_dict(cfg.get("bo")), tasks, data, errors)
    _check_external(_dict(cfg.get("external")), tasks, data, errors)
    _check_joint(_dict(cfg.get("joint")), tasks, errors)


def _check_joint(joint: dict, tasks: dict, errors: list[str]) -> None:
    """Cross-key rules of the joint block: each pair names two different configured tasks, and an
    ordered pair (the first can never exceed the second) needs the same unit for both."""
    for name, pair in _dict(joint.get("pairs")).items():
        if not isinstance(pair, dict) or not isinstance(pair.get("tasks"), list):
            continue
        where = f"joint.pairs.{name}.tasks"
        ids = pair["tasks"]
        if len(ids) != 2:
            errors.append(f"{where}: needs exactly two tasks, got {len(ids)}")
            continue
        unknown = [t for t in ids if isinstance(t, str) and t not in tasks]
        for task_id in unknown:
            errors.append(f"{where}: {_unknown('task', task_id, tasks)}")
        if unknown:
            continue
        if pair.get("ordered") is True:
            units = [_dict(tasks[t]).get("unit") for t in ids]
            if units[0] != units[1]:
                errors.append(f"joint.pairs.{name}.ordered: the two tasks have different units ({units[0]}, {units[1]}); "
                              "an order is only defined in one unit")


CATEGORICAL_CONDITIONS = ("test_type",)


def external_task_problems(task: Mapping) -> list[str]:
    """Why a task cannot be the locked model of the external validation; empty when it can. The external
    data give composition and hardness only, so the task must need no base value, no condition input and
    no selection other than room temperature (currently only hv)."""
    problems = []
    if task.get("base") is not None:
        problems.append(f"has the base rule {task['base']}")
    if task.get("condition_inputs"):
        problems.append(f"has condition input(s) {', '.join(map(str, task['condition_inputs']))}")
    if task.get("select") != {"test_temperature": "rt"}:
        problems.append(f"selects {task.get('select')!r}, not room temperature only")
    return problems


def _check_external(ext: dict, tasks: dict, data: dict, errors: list[str]) -> None:
    """Cross-key rules of the external block (external validation EV1)."""
    if not ext:
        return
    from .elements import is_element_symbol     # no pymatgen import: the symbol table only

    task_id = ext.get("task")
    if isinstance(task_id, str):
        if task_id not in tasks:
            errors.append(f"external.task: {_unknown('task', task_id, tasks)}")
        elif isinstance(tasks[task_id], dict):
            for problem in external_task_problems(tasks[task_id]):
                errors.append(f"external.task: task {task_id!r} {problem} (the external data give composition and "
                              "hardness only)")
    assume = _dict(ext.get("assume"))
    vocab = data.get("processing_vocab")
    if isinstance(assume.get("processing"), str) and isinstance(vocab, list) and assume["processing"] not in vocab:
        errors.append(f"external.assume.processing: {_unknown('value', assume['processing'], vocab)}")
    rt, temperature = data.get("rt_range"), assume.get("test_temperature")
    if (type(temperature) is float and isinstance(rt, list) and len(rt) == 2 and all(type(v) is float for v in rt)
            and not rt[0] <= temperature <= rt[1]):
        errors.append(f"external.assume.test_temperature: {temperature} is outside data.rt_range [{rt[0]}, {rt[1]}]")
    family = ext.get("family_elements")
    family = family if isinstance(family, list) else []
    for i, symbol in enumerate(family):
        if isinstance(symbol, str) and not is_element_symbol(symbol):
            errors.append(f"external.family_elements[{i}]: {symbol!r} is not an element symbol")
    columns = _dict(ext.get("columns"))
    elements = _dict(columns.get("elements"))
    for symbol in elements:
        if isinstance(symbol, str) and not is_element_symbol(symbol):
            errors.append(f"external.columns.elements.{symbol}: not an element symbol")
    if elements and set(elements) != {s for s in family if isinstance(s, str)}:
        errors.append("external.columns.elements: the element columns must be those of family_elements "
                      f"({', '.join(map(str, family))})")
    names = [v for v in elements.values() if isinstance(v, str)]
    if isinstance(columns.get("hardness"), str):
        names.append(columns["hardness"])
    dups = sorted({n for n in names if names.count(n) > 1})
    if dups:
        errors.append(f"external.columns: column name(s) used twice: {', '.join(dups)}")


def bo_task_problems(task: Mapping, fixed: Mapping) -> list[str]:
    """Why a task cannot be the target of the retrospective BO simulation; empty
    when it can. The candidates' value must not depend on a base value or on a numeric test
    condition, and every categorical condition input must be fixed."""
    problems = []
    if task.get("base") is not None:
        problems.append(f"has the base rule {task['base']} (the candidates' value must not depend on a base value)")
    inputs = [c for c in task.get("condition_inputs", []) if isinstance(c, str)]
    numeric = [c for c in inputs if c not in CATEGORICAL_CONDITIONS]
    if numeric:
        problems.append(f"has the numeric condition input(s) {', '.join(numeric)} (only categorical inputs fixed in "
                        "bo.fixed are allowed)")
    unfixed = [c for c in inputs if c in CATEGORICAL_CONDITIONS and c not in fixed]
    if unfixed:
        problems.append(f"categorical condition input(s) {', '.join(unfixed)} must be fixed in bo.fixed")
    return problems


def _check_bo(bo: dict, tasks: dict, data: dict, errors: list[str]) -> None:
    """Cross-key rules of the bo block. Readiness of the task and budget <= N are
    checked by `mpeaml.bo` at run time."""
    if not bo:
        return
    fixed = _dict(bo.get("fixed"))
    task_id = bo.get("task")
    if isinstance(task_id, str):
        if task_id not in tasks:
            errors.append(f"bo.task: {_unknown('task', task_id, tasks)}")
        elif isinstance(tasks[task_id], dict):
            for problem in bo_task_problems(tasks[task_id], fixed):
                errors.append(f"bo.task: task {task_id!r} {problem} (no other task is substituted)")
            inputs = tasks[task_id].get("condition_inputs") or []
            for key in fixed:
                if key in BO_FIXED_KEYS and key != "processing" and key not in inputs:
                    errors.append(f"bo.fixed.{key}: task {task_id!r} has no {key} input")
    if isinstance(bo.get("fixed"), dict) and "processing" not in fixed:
        errors.append("bo.fixed.processing: missing (candidates are compared within one processing route)")
    vocabs = {"processing": data.get("processing_vocab"), "test_type": data.get("test_type_vocab")}
    for key, value in fixed.items():
        vocab = vocabs.get(key)
        if isinstance(value, str) and isinstance(vocab, list) and value not in vocab:
            errors.append(f"bo.fixed.{key}: {_unknown('value', value, vocab)}")
    n_init, budget = bo.get("n_init"), bo.get("budget")
    if _is_int(n_init) and _is_int(budget) and not n_init < budget:
        errors.append(f"bo.n_init: {n_init} must be below bo.budget ({budget})")
    strategies = bo.get("strategies")
    if isinstance(strategies, list) and "random" not in strategies:
        errors.append("bo.strategies: must include random (the baseline)")


# ------------------------------------------------------------- public API


def resolve_config(source: str | Path | Mapping | None = None) -> dict:
    """Validated config with `config_name` (file stem) first; raises ConfigError listing all problems.

    `source` is a config path (default configs/default.yaml) or an already loaded mapping.
    """
    errors: list[str] = []
    if isinstance(source, Mapping):
        raw = copy.deepcopy(dict(source))
        name = raw.pop("config_name", "inline")
        if raw.pop("extends", None) is not None:
            errors.append("extends: only allowed in config files")
        if not isinstance(name, str) or not name.strip():
            errors.append(f"config_name: expected a non-empty string, got {_show(name)}")
            name = "inline"
    else:
        path = find_config(source)
        raw = load_config(path)
        name = path.stem
        if raw.pop("config_name", None) is not None:
            errors.append("config_name: reserved (taken from the file name)")
    cfg = _SCHEMA(raw, "", errors)
    _cross_check(cfg, errors)
    if errors:
        raise ConfigError(errors, name)
    return {"config_name": name, **cfg}


def task_config(cfg: Mapping, task_id: str) -> dict:
    """The resolved config restricted to one task (other tasks' entries removed)."""
    out = copy.deepcopy(dict(cfg))
    out["tasks"] = {task_id: out["tasks"][task_id]}
    out["missing_temperature_as_rt"] = {k: v for k, v in out["missing_temperature_as_rt"].items() if k == task_id}
    for key in ("monotone_rules", "monotone_by_element", "monotone_confirmed"):
        out["modeling"][key] = {k: v for k, v in out["modeling"][key].items() if k == task_id}
    return out


def select_tasks(cfg: Mapping, names: Iterable[str] | None = None) -> list[str]:
    """Task ids to run in config order; `names` (e.g. from --tasks, comma lists allowed) filters them."""
    available = list(cfg["tasks"])
    wanted = [n.strip() for item in (names or ()) for n in item.split(",") if n.strip()]
    if not wanted:
        return available
    unknown = [n for n in wanted if n not in cfg["tasks"]]
    if unknown:
        raise ConfigError([f"--tasks: {_unknown('task', n, available)}" for n in unknown])
    return [t for t in available if t in wanted]
