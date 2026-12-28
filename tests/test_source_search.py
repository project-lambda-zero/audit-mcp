"""Tests for safe source-level constant evaluation."""

from __future__ import annotations

from pathlib import Path

import pytest

from audit_mcp.source_search import SourceSearcher


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("1 + 2 * 3", 7),
        ("(1 + 2) * 3", 9),
        ("9 - 4 - 2", 3),
        ("5 / 2", 2),
        ("-5 / 2", -2),
        ("7 // 2", 3),
        ("7 % 4", 3),
        ("2 ** 8", 256),
        ("1 << 4 | 3", 19),
        ("32 >> 2", 8),
        ("0x70 & 0x30 ^ 0x10", 32),
        ("~5", -6),
        ("+6 - -2", 8),
        ("1_000 + 23", 1023),
        ("1'000 + 2.9", 1002),
        ("0x70'10", 28688),
        ("42u", 42),
        ("2.5f", 2),
        ("2.5 + 0x10UL", 18),
    ],
)
def test_eval_constant_supports_arithmetic(expression: str, expected: int) -> None:
    assert SourceSearcher._eval_constant(expression) == expected


def test_eval_constant_does_not_execute_payload(tmp_path: Path) -> None:
    sentinel = tmp_path / "payload-executed"
    payload = f"__import__('pathlib').Path({str(sentinel)!r}).touch()"

    assert SourceSearcher._eval_constant(payload) is None
    assert not sentinel.exists()


@pytest.mark.parametrize(
    "expression",
    [
        "True",
        "False",
        "1j",
        "'1'",
        '"1"',
        "b'1'",
        "name",
        "abs(1)",
        "(1).real",
        "[1][0]",
        "[1]",
        "(1,)",
        "{1}",
        '{"key": 1}',
        "lambda: 1",
        "1 if True else 2",
        "1 == 1",
        "1 < 2",
        "1 and 2",
        "not 1",
        'f"{1}"',
        "(-2) ** 0.5",
    ],
)
def test_eval_constant_rejects_unsupported_expressions(expression: str) -> None:
    assert SourceSearcher._eval_constant(expression) is None


@pytest.mark.parametrize("expression", ["1 / 0", "1 // 0", "1 % 0"])
def test_eval_constant_returns_none_for_zero_division(expression: str) -> None:
    assert SourceSearcher._eval_constant(expression) is None


@pytest.mark.parametrize(
    "expression",
    [
        "1" + " " * 256,
        "+".join(["1"] * 70),
        "-" * 33 + "1",
        "2 ** 1025",
        "2 ** -1025",
        "1 << 4097",
        "1 << -1",
        "1 << 4096",
        "1e309",
    ],
)
def test_eval_constant_enforces_resource_bounds(expression: str) -> None:
    assert SourceSearcher._eval_constant(expression) is None


def test_eval_constant_accepts_integer_bit_length_boundary() -> None:
    value = SourceSearcher._eval_constant("1 << 4095")

    assert isinstance(value, int)
    assert value.bit_length() == 4096


def test_search_constants_uses_safe_evaluator(tmp_path: Path) -> None:
    sentinel = tmp_path / "search-payload-executed"
    payload = f"__import__('pathlib').Path({str(sentinel)!r}).touch()"
    source = tmp_path / "constants.c"
    source.write_text(
        "\n".join(
            [
                "constexpr int kArithmetic = (4 + 2) * 3;",
                "static const unsigned long kShifted = (1 << 8) | 0x10UL;",
                "constexpr int kSeparated = 1'000 + 24u;",
                "static const double kFloat = 7.9 / 2;",
                f"constexpr int kUnsafe = {payload};",
                "constexpr int kBool = True;",
            ]
        ),
        encoding="utf-8",
    )

    matches = SourceSearcher(str(tmp_path)).search_constants("k")
    by_name = {match.name: match for match in matches}

    assert by_name["kArithmetic"].numeric_value == 18
    assert by_name["kShifted"].numeric_value == 272
    assert by_name["kSeparated"].numeric_value == 1024
    assert by_name["kSeparated"].value == "1'000 + 24u"
    assert by_name["kFloat"].numeric_value == 3
    assert by_name["kUnsafe"].numeric_value is None
    assert by_name["kBool"].numeric_value is None
    assert not sentinel.exists()
