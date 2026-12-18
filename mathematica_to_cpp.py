
#!/usr/bin/env python3
"""
Convert Mathematica symbolic expressions into optimized C++ assignments.

Usage:
    # Three flux Jacobians: A[direction][row][column]
    python mathematica_to_cpp.py MHD_Jacobians_optimized.txt MHD_Jacobians.hpp

    # One summed spatial derivative matrix: B[row][column]
    python mathematica_to_cpp.py MHD_dJacobians_optimized.txt MHD_dxA.hpp

    # Explicit layout selection
    python mathematica_to_cpp.py input.txt output.hpp --layout derivative
    python mathematica_to_cpp.py input.txt output.hpp --layout jacobian --directions 3

Accepted input:
    {expr1, expr2, ...}
    OptimizeExpression[{expr1, expr2, ...}]

Layouts:
    auto       Infer from expression count (default)
    jacobian   One or more 11x11 Jacobians, direction-major
    derivative One summed 11x11 matrix assigned to B[row][column]

Requires:
    Python 3.8 or newer and SymPy 1.11 or newer:
    pip install "sympy>=1.11"
"""

import argparse
import re
import sys
from pathlib import Path

import sympy as sp
from sympy.parsing.mathematica import parse_mathematica
from sympy.printing.c import C99CodePrinter


NVAR = 11
MATRIX_SIZE = NVAR * NVAR


class CppPrinter(C99CodePrinter):
    """C++-compatible printer with project-specific symbol names."""

    def _print_Symbol(self, expr):
        # Avoid Mathematica's special treatment of gamma as a pattern.
        if expr.name == "mhdGammaVar":
            return "GAMMA"
        return super()._print_Symbol(expr)

    def _print_Pow(self, expr):
        base, exponent = expr.as_base_exp()
        base_code = self._print(base)

        if exponent == -1:
            return f"(1.0 / ({base_code}))"

        if exponent == 2:
            return f"(({base_code}) * ({base_code}))"

        if exponent == 3:
            return (
                f"(({base_code}) * ({base_code}) * ({base_code}))"
            )

        return super()._print_Pow(expr)


def strip_mathematica_wrapper(text: str) -> str:
    """Remove an optional OptimizeExpression wrapper and final semicolon."""
    text = text.strip().rstrip(";").strip()

    prefix = "OptimizeExpression["
    if text.startswith(prefix) and text.endswith("]"):
        text = text[len(prefix):-1].strip()

    return text


def normalize_symbols(text: str) -> str:
    """
    Rename gamma before parsing.

    Mathematica uses underscores for pattern syntax, so a name such as
    gamma_mhd must not be used as a temporary symbol.
    """
    return re.sub(r"\bgamma\b", "mhdGammaVar", text)


def parse_flat_list(text: str):
    """Parse the exported Mathematica list into SymPy expressions."""
    text = normalize_symbols(strip_mathematica_wrapper(text))

    try:
        parsed = parse_mathematica(text)
    except Exception as exc:
        raise ValueError(
            "Could not parse the Mathematica expression. Check that the "
            "file contains the complete exported list."
        ) from exc

    if not isinstance(parsed, (sp.Tuple, sp.MatrixBase, list)):
        raise ValueError(
            "Input did not parse as a list. Export the complete Mathematica "
            "list expression, including its outer braces."
        )

    expressions = list(parsed)

    if not expressions:
        raise ValueError("Input list is empty.")

    return [sp.sympify(expr) for expr in expressions]


def determine_layout(layout: str, count: int, directions: int) -> str:
    """Determine the output layout and validate the expression count."""
    if layout == "auto":
        if count == MATRIX_SIZE:
            # A single 11x11 matrix is interpreted as summed derivatives.
            return "derivative"

        if count % MATRIX_SIZE == 0:
            inferred_directions = count // MATRIX_SIZE
            if inferred_directions in (1, 2, 3):
                return "jacobian"

        raise ValueError(
            f"Cannot infer layout from {count} expressions. Expected "
            f"121 for a summed derivative matrix, or 121, 242, or "
            f"363 for one, two, or three Jacobian matrices. Use "
            f"--layout to specify the intended output."
        )

    if layout == "derivative":
        if count != MATRIX_SIZE:
            raise ValueError(
                f"Derivative layout requires {MATRIX_SIZE} expressions "
                f"for one {NVAR}x{NVAR} matrix; got {count}."
            )
        return layout

    if layout == "jacobian":
        expected = directions * MATRIX_SIZE
        if count != expected:
            raise ValueError(
                f"Jacobian layout with {directions} direction(s) requires "
                f"{expected} expressions; got {count}."
            )
        return layout

    raise ValueError(f"Unsupported layout: {layout}")


def emit_assignments(expressions, printer, layout: str, directions: int):
    """Emit C++ matrix assignments, preserving the flattened row order."""
    lines = []

    if layout == "derivative":
        lines.append(
            "// Summed spatial derivative: B[row][column]"
        )

        for index, expr in enumerate(expressions):
            row, col = divmod(index, NVAR)
            lines.append(
                f"B[{row}][{col}] = {printer.doprint(expr)};"
            )

    else:
        for direction in range(directions):
            lines.append(
                f"// Flux Jacobian direction {direction}: "
                f"A[{direction}][row][column]"
            )

            offset = direction * MATRIX_SIZE

            for index in range(MATRIX_SIZE):
                row, col = divmod(index, NVAR)
                expr = expressions[offset + index]
                lines.append(
                    f"A[{direction}][{row}][{col}] = "
                    f"{printer.doprint(expr)};"
                )

    return lines


def main():
    parser = argparse.ArgumentParser(
        description="Convert Mathematica expressions into optimized C++."
    )
    parser.add_argument("input", type=Path, help="Mathematica TXT input")
    parser.add_argument("output", type=Path, help="Generated C++ header")
    parser.add_argument(
        "--layout",
        choices=("auto", "jacobian", "derivative"),
        default="auto",
        help="Output layout (default: infer from expression count)",
    )
    parser.add_argument(
        "--directions",
        type=int,
        choices=(1, 2, 3),
        default=3,
        help="Number of Jacobian directions when --layout jacobian "
             "(default: 3)",
    )
    args = parser.parse_args()

    try:
        text = args.input.read_text(encoding="utf-8")
        expressions = parse_flat_list(text)

        print(f"Parsed {len(expressions)} expressions.")
        print("Checking expression types...")

        for i, expr in enumerate(expressions):
            try:
                sp.count_ops(expr)
            except Exception as exc:
                print(f"Invalid expression at index {i}:")
                print(repr(expr))
                raise RuntimeError(
                    f"SymPy cannot process expression {i}"
                ) from exc

        print("All expressions passed count_ops().")

        # Reject malformed Mathematica Part/function expressions before CSE.
        malformed = [
            (i, str(expr))
            for i, expr in enumerate(expressions)
            if any(
                isinstance(node, sp.Function)
                for node in sp.preorder_traversal(expr)
            )
        ]

        if malformed:
            print(
                "ERROR: Function-like expressions found in the input. "
                "The Mathematica export may contain malformed indexing.",
                file=sys.stderr,
            )
            for i, expr in malformed[:5]:
                print(f"  expression {i}: {expr}", file=sys.stderr)
            raise ValueError("Malformed expressions; regenerate the Mathematica output.")

        layout = determine_layout(
            args.layout, len(expressions), args.directions
        )

        if layout == "derivative":
            matrix_description = "one summed 11x11 derivative matrix B"
        else:
            actual_directions = len(expressions) // MATRIX_SIZE
            matrix_description = (
                f"{actual_directions} Jacobian matrix/matrices A"
            )

        print(f"Output layout: {layout} ({matrix_description}).")
        print("Running global CSE without canonical ordering...")

        replacements, reduced = sp.cse(
            expressions,
            symbols=sp.numbered_symbols("tmp"),
            order="none",
        )

        printer = CppPrinter()

        lines = [
            "#pragma once",
            "#include <cmath>",
            "",
            "// Generated automatically from Mathematica.",
            f"// Layout: {layout}",
            "// Common subexpressions are shared across all expressions.",
            "// Insert this code inside the appropriate MHDequations",
            "// function, where the required variables and matrices exist.",
            "// Mathematica symbol gamma is printed as C++ GAMMA.",
            "",
        ]

        for symbol, expression in replacements:
            lines.append(
                f"const double {symbol} = "
                f"{printer.doprint(expression)};"
            )

        if replacements:
            lines.append("")

        lines.extend(
            emit_assignments(
                reduced, printer, layout, args.directions
            )
        )

        lines.append("")

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("\n".join(lines), encoding="utf-8")

        print(f"Extracted {len(replacements)} common subexpressions.")
        print(f"Wrote: {args.output.resolve()}")

    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
