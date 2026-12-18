"""Small value coercion/validation helpers shared by the API modules."""

from __future__ import annotations

from typing import Any, Iterable

_TRUE = {"1", "true", "yes", "y", "on", "да"}
_FALSE = {"0", "false", "no", "n", "off", "нет", ""}


class SettingsError(ValueError):
    """A user-facing settings validation error (HTTP 400)."""


def to_bool(value: Any, label: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y", "on", "да"}:
            return True
        if lowered in {"0", "false", "no", "n", "off", "нет", ""}:
            return False
    raise SettingsError(f"поле «{label}» должно быть логическим (true/false)")


def to_int(
    value: Any,
    label: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
    nullable: bool = False,
) -> int | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        if nullable:
            return None
        raise SettingsError(f"поле «{label}» обязательно")
    if isinstance(value, bool):
        raise SettingsError(f"поле «{label}» должно быть целым числом")
    if isinstance(value, int):
        number = value
    elif isinstance(value, float):
        if not value.is_integer():
            raise SettingsError(f"поле «{label}» должно быть целым числом")
        number = int(value)
    elif isinstance(value, str):
        try:
            number = int(value.strip())
        except ValueError as exc:
            raise SettingsError(f"поле «{label}» должно быть целым числом") from exc
    else:
        raise SettingsError(f"поле «{label}» должно быть целым числом")
    if minimum is not None and number < minimum:
        raise SettingsError(f"поле «{label}» должно быть >= {minimum}")
    if maximum is not None and number > maximum:
        raise SettingsError(f"поле «{label}» должно быть <= {maximum}")
    return number


def to_float(
    value: Any,
    label: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    nullable: bool = False,
) -> float | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        if nullable:
            return None
        raise SettingsError(f"поле «{label}» обязательно")
    if isinstance(value, bool):
        raise SettingsError(f"поле «{label}» должно быть числом")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise SettingsError(f"поле «{label}» должно быть числом") from exc
    if number != number or number in (float("inf"), float("-inf")):
        raise SettingsError(f"поле «{label}» должно быть конечным числом")
    if minimum is not None and number < minimum:
        raise SettingsError(f"поле «{label}» должно быть >= {minimum:g}")
    if maximum is not None and number > maximum:
        raise SettingsError(f"поле «{label}» должно быть <= {maximum:g}")
    return number


def to_text(value: Any, label: str, *, allow_empty: bool = True) -> str:
    if value is None:
        text = ""
    elif isinstance(value, (str, int, float)):
        text = str(value).strip()
    else:
        raise SettingsError(f"поле «{label}» должно быть строкой")
    if not allow_empty and not text:
        raise SettingsError(f"поле «{label}» не может быть пустым")
    return text


def to_list(value: Any, label: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        raw_items = value.splitlines()
    elif isinstance(value, (list, tuple)):
        raw_items = []
        for item in value:
            if isinstance(item, str):
                raw_items.extend(item.splitlines())
            else:
                raw_items.append(str(item))
    else:
        raise SettingsError(f"поле «{label}» должно быть списком строк")
    result: list[str] = []
    seen: set[str] = set()
    for raw in raw_items:
        text = str(raw).strip()
        if text and text not in seen:
            seen.add(text)
            result.append(text)
    return result


def to_choice(value: Any, label: str, options: Iterable[str]) -> str:
    text = to_text(value, label, allow_empty=False)
    allowed = tuple(str(option) for option in options)
    if text not in allowed:
        raise SettingsError(
            f"поле «{label}» должно быть одним из: {', '.join(allowed)}"
        )
    return text
