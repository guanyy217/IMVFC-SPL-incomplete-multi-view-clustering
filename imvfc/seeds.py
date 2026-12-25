"""Project-wide seed policy for new execution, not historical provenance."""

from dataclasses import asdict, is_dataclass
from numbers import Integral

VERSION = "standard-seeds-20261029-v1"
DEFAULT_SEED = 0
REPEAT_SEEDS = (0, 1, 2, 3, 4)
FORBIDDEN_SEEDS = frozenset({42})


def validate_seed(value, name="seed"):
    """Reject forbidden seeds; never silently relabel or remap an experiment."""
    if isinstance(value, str):
        try:
            value = int(value)
        except ValueError as error:
            raise ValueError(f"{name} must be a nonnegative integer") from error
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    if int(value) in FORBIDDEN_SEEDS:
        raise ValueError(
            f"{name}=42 is forbidden by {VERSION}; use 0, 1, 2, ... in a new run"
        )
    return int(value)


def validate_seed_fields(payload, prefix="config"):
    """Validate named seed fields, without interpreting unrelated numeric 42s."""
    if is_dataclass(payload) and not isinstance(payload, type):
        payload = asdict(payload)
    if isinstance(payload, dict):
        for key, value in payload.items():
            path = f"{prefix}.{key}"
            key = str(key).lower()
            if key in ("forbidden_seeds", "prohibited_seeds"):
                continue
            seed_field = "seed" in key or key == "random_state"
            if seed_field and isinstance(value, (str, Integral)):
                if isinstance(value, str) and not value.strip().lstrip("+").isdigit():
                    continue
                validate_seed(value, path)
            elif seed_field and isinstance(value, (list, tuple)):
                for index, item in enumerate(value):
                    if isinstance(item, (str, Integral)):
                        validate_seed(item, f"{path}[{index}]")
                    else:
                        validate_seed_fields(item, f"{path}[{index}]")
            else:
                validate_seed_fields(value, path)
    elif isinstance(payload, (list, tuple)):
        for index, value in enumerate(payload):
            validate_seed_fields(value, f"{prefix}[{index}]")
