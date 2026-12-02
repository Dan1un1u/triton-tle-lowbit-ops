"""Expand CPU-validated prefill fixtures for longer projection benchmarks."""

from dataclasses import replace

import numpy as np


def repeat_case_rows(case, rows):
    """Repeat the source prefill rows and their independent CPU goldens in order."""
    fixture = case.fixture
    source_rows = fixture.residual.shape[0]
    if source_rows <= 1 or rows < source_rows or rows % source_rows:
        raise ValueError(f"Prefill rows must be a multiple of the {source_rows}-row prefill case")
    if rows == source_rows:
        return case

    copies = rows // source_rows

    def repeat(values):
        return np.concatenate([values] * copies, axis=0)

    return replace(
        case,
        fixture=replace(
            fixture,
            residual=repeat(fixture.residual),
            shadow=repeat(fixture.shadow),
            square_sum=repeat(fixture.square_sum),
        ),
        signed_input=repeat(case.signed_input),
        raw_dot=repeat(case.raw_dot),
        centered_dot=repeat(case.centered_dot),
        row_coefficient=repeat(case.row_coefficient),
        float_reference=repeat(case.float_reference),
        integer_projection=repeat(case.integer_projection),
        expected_u8=repeat(case.expected_u8),
        float_expected_u8=repeat(case.float_expected_u8),
        reciprocal_q16=repeat(case.reciprocal_q16),
        fixed_expected_u8=repeat(case.fixed_expected_u8),
    )
