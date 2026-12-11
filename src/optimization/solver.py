
"""Solve the maritime service and cargo MILP using SciPy HiGHS."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np
from scipy.optimize import milp

from src.optimization.model_builder import (
    OptimizationModel,
    OptimizationModelError,
)


@dataclass(frozen=True)
class SelectedService:
    """A service alternative selected by the optimizer."""

    alternative_id: str
    route_code: str
    vessel_type: str
    speed_kn: float
    frequency_round_trips_per_week: int
    vessels_required: int


@dataclass(frozen=True)
class OptimizedCargoFlow:
    """Optimized weekly cargo allocation on a path."""

    path_id: str
    origin: str
    destination: str
    flow_teu_per_week: float
    route_codes: tuple[str, ...]
    port_sequence: tuple[str, ...]
    margin_million_idr_per_teu: float


@dataclass(frozen=True)
class OptimizedFleetAllocation:
    """Optimized fleet allocation for one vessel type."""

    vessel_type: str
    owned_active: int
    chartered: int
    owned_laid_up: int

    @property
    def total_required(self) -> int:
        return self.owned_active + self.chartered


@dataclass(frozen=True)
class OptimizationSolution:
    """Structured result returned by the MILP solver."""

    status: int
    status_label: str
    success: bool
    feasible: bool
    message: str

    objective_value: float
    maximum_annual_contribution: float

    objective_breakdown: Mapping[str, float]

    selected_alternatives: tuple[SelectedService, ...]
    cargo_flows: tuple[OptimizedCargoFlow, ...]
    fleet_allocations: tuple[OptimizedFleetAllocation, ...]

    total_cargo_teu_per_week: float

    mip_gap: float | None
    mip_node_count: int | None

    variable_values: np.ndarray


class OptimizationSolverError(RuntimeError):
    """Raised when the MILP solver cannot produce a valid solution."""


def _validate_solver_inputs(
    model: OptimizationModel,
    time_limit_seconds: float | None,
    mip_relative_gap: float,
) -> None:
    if len(model.objective) == 0:
        raise OptimizationSolverError(
            "Optimization model contains no decision variables."
        )

    if model.integrality.shape != model.objective.shape:
        raise OptimizationSolverError(
            "Objective and integrality dimensions do not match."
        )

    if model.bounds.lb.shape != model.objective.shape:
        raise OptimizationSolverError(
            "Objective and lower-bound dimensions do not match."
        )

    if model.bounds.ub.shape != model.objective.shape:
        raise OptimizationSolverError(
            "Objective and upper-bound dimensions do not match."
        )

    if model.constraint_matrix.shape[1] != len(model.objective):
        raise OptimizationSolverError(
            "Constraint matrix and objective dimensions do not match."
        )

    if model.constraint_matrix.shape[0] != len(model.constraint_names):
        raise OptimizationSolverError(
            "Constraint matrix and constraint-name dimensions do not match."
        )

    if not np.all(np.isfinite(model.objective)):
        raise OptimizationSolverError(
            "Objective contains non-finite coefficients."
        )

    if not math.isfinite(mip_relative_gap) or mip_relative_gap < 0:
        raise OptimizationSolverError(
            "MIP relative gap must be finite and non-negative."
        )

    if time_limit_seconds is not None:
        if (
            not math.isfinite(time_limit_seconds)
            or time_limit_seconds <= 0
        ):
            raise OptimizationSolverError(
                "Time limit must be positive and finite."
            )


def _validate_solution_vector(
    model: OptimizationModel,
    values: np.ndarray,
    tolerance: float = 1e-6,
) -> None:
    """Check variable bounds, integrality, and linear constraints."""

    if values.shape != model.objective.shape:
        raise OptimizationSolverError(
            "Solver returned an unexpected solution-vector dimension."
        )

    if not np.all(np.isfinite(values)):
        raise OptimizationSolverError(
            "Solver returned non-finite decision-variable values."
        )

    lower_bounds = np.asarray(model.bounds.lb, dtype=float)
    upper_bounds = np.asarray(model.bounds.ub, dtype=float)

    if np.any(values < lower_bounds - tolerance):
        raise OptimizationSolverError(
            "Solver solution violates variable lower bounds."
        )

    if np.any(values > upper_bounds + tolerance):
        raise OptimizationSolverError(
            "Solver solution violates variable upper bounds."
        )

    integer_mask = np.asarray(model.integrality) != 0

    if np.any(integer_mask):
        integer_values = values[integer_mask]

        if np.any(
            np.abs(integer_values - np.rint(integer_values))
            > tolerance
        ):
            raise OptimizationSolverError(
                "Solver solution violates integer-variable requirements."
            )

    activity = np.asarray(
        model.constraint_matrix @ values,
        dtype=float,
    ).ravel()

    constraint_lower = np.asarray(
        model.constraints.lb,
        dtype=float,
    )

    constraint_upper = np.asarray(
        model.constraints.ub,
        dtype=float,
    )

    if np.any(activity < constraint_lower - tolerance):
        raise OptimizationSolverError(
            "Solver solution violates one or more constraint lower bounds."
        )

    if np.any(activity > constraint_upper + tolerance):
        violated = np.where(
            activity > constraint_upper + tolerance
        )[0]

        first_violation = int(violated[0])

        raise OptimizationSolverError(
            "Solver solution violates constraint "
            f"{model.constraint_names[first_violation]!r}."
        )


def _build_objective_breakdown(
    model: OptimizationModel,
    values: np.ndarray,
) -> dict[str, float]:
    """Calculate the annual contribution and cost breakdown."""

    breakdown: dict[str, float] = {}

    for component_name, coefficients in (
        model.objective_components.items()
    ):
        component_value = sum(
            coefficient * values[index]
            for index, coefficient in coefficients.items()
        )

        breakdown[component_name] = float(component_value)

    # Cargo contribution is stored as a negative coefficient because
    # scipy.optimize.milp solves a minimization problem.
    cargo_contribution = -breakdown.get(
        "cargo_contribution",
        0.0,
    )

    total_cost = sum(
        breakdown.get(name, 0.0)
        for name in (
            "fuel_cost",
            "port_call_cost",
            "owned_fleet_cost",
            "charter_fleet_cost",
            "layup_fleet_cost",
        )
    )

    breakdown["gross_cargo_contribution"] = float(
        cargo_contribution
    )

    breakdown["total_operating_cost"] = float(total_cost)

    breakdown["net_annual_contribution"] = float(
        cargo_contribution - total_cost
    )

    return breakdown


def _extract_selected_alternatives(
    model: OptimizationModel,
    values: np.ndarray,
    tolerance: float,
) -> tuple[SelectedService, ...]:
    selected: list[SelectedService] = []

    for alternative in model.alternatives.alternatives:
        index = model.alternative_variables[
            alternative.alternative_id
        ]

        if values[index] > 0.5:
            selected.append(
                SelectedService(
                    alternative_id=alternative.alternative_id,
                    route_code=alternative.route.route_code,
                    vessel_type=alternative.vessel.vessel_type,
                    speed_kn=float(alternative.vessel.speed_kn),
                    frequency_round_trips_per_week=int(
                        alternative.frequency
                    ),
                    vessels_required=int(
                        alternative.vessels_required
                    ),
                )
            )

    return tuple(
        sorted(
            selected,
            key=lambda item: item.route_code,
        )
    )


def _extract_cargo_flows(
    model: OptimizationModel,
    values: np.ndarray,
    tolerance: float,
) -> tuple[OptimizedCargoFlow, ...]:
    flows: list[OptimizedCargoFlow] = []

    for path in model.cargo_paths.paths:
        index = model.cargo_variables[path.path_id]
        flow = float(values[index])

        if flow <= tolerance:
            continue

        flows.append(
            OptimizedCargoFlow(
                path_id=path.path_id,
                origin=path.origin,
                destination=path.destination,
                flow_teu_per_week=flow,
                route_codes=tuple(path.route_codes),
                port_sequence=tuple(path.port_sequence),
                margin_million_idr_per_teu=float(
                    path.margin_million_idr_per_teu
                ),
            )
        )

    return tuple(
        sorted(
            flows,
            key=lambda item: (
                item.origin,
                item.destination,
                item.path_id,
            ),
        )
    )


def _extract_fleet_allocations(
    model: OptimizationModel,
    values: np.ndarray,
) -> tuple[OptimizedFleetAllocation, ...]:
    allocations: list[OptimizedFleetAllocation] = []

    for vessel_type in sorted(model.owned_variables):
        owned = int(
            round(
                values[model.owned_variables[vessel_type]]
            )
        )

        chartered = int(
            round(
                values[model.charter_variables[vessel_type]]
            )
        )

        laid_up = int(
            round(
                values[model.layup_variables[vessel_type]]
            )
        )

        allocations.append(
            OptimizedFleetAllocation(
                vessel_type=vessel_type,
                owned_active=owned,
                chartered=chartered,
                owned_laid_up=laid_up,
            )
        )

    return tuple(allocations)


def solve_optimization_model(
    model: OptimizationModel,
    time_limit_seconds: float | None = 300.0,
    mip_relative_gap: float = 0.01,
    cargo_flow_tolerance: float = 1e-7,
) -> OptimizationSolution:
    """
    Solve the maritime MILP using scipy.optimize.milp.

    Parameters
    ----------
    model:
        Solver-ready model produced by build_optimization_model().

    time_limit_seconds:
        Maximum solver execution time. None means no time limit.

    mip_relative_gap:
        Relative optimality gap accepted by the MILP solver.
        A value of 0.01 represents 1%.

    cargo_flow_tolerance:
        Cargo flows at or below this threshold are omitted
        from the reported allocation.

    Returns
    -------
    OptimizationSolution
        Structured optimization results.

    Raises
    ------
    OptimizationSolverError
        If the solver fails to produce a feasible solution.
    """

    _validate_solver_inputs(
        model=model,
        time_limit_seconds=time_limit_seconds,
        mip_relative_gap=mip_relative_gap,
    )

    if (
        not math.isfinite(cargo_flow_tolerance)
        or cargo_flow_tolerance < 0
    ):
        raise OptimizationSolverError(
            "Cargo flow tolerance must be finite and non-negative."
        )

    options: dict[str, float | bool] = {
        "disp": False,
        "presolve": True,
        "mip_rel_gap": float(mip_relative_gap),
    }

    if time_limit_seconds is not None:
        options["time_limit"] = float(time_limit_seconds)

    try:
        result = milp(
            c=model.objective,
            integrality=model.integrality,
            bounds=model.bounds,
            constraints=model.constraints,
            options=options,
        )
    except Exception as error:
        raise OptimizationSolverError(
            f"MILP solver execution failed: {error}"
        ) from error

    status_labels = {
        0: "OPTIMAL",
        1: "LIMIT_REACHED",
        2: "INFEASIBLE",
        3: "UNBOUNDED",
        4: "SOLVER_ERROR",
    }

    status = int(result.status)
    status_label = status_labels.get(
        status,
        "UNKNOWN",
    )

    if result.x is None:
        raise OptimizationSolverError(
            "MILP solver did not return a feasible solution. "
            f"Status: {status_label}. "
            f"Message: {result.message}"
        )

    values = np.asarray(
        result.x,
        dtype=float,
    )

    _validate_solution_vector(
        model=model,
        values=values,
    )

    objective_value = float(
        np.dot(model.objective, values)
    )

    maximum_annual_contribution = -objective_value

    objective_breakdown = _build_objective_breakdown(
        model=model,
        values=values,
    )

    # Ensure the reported breakdown reconciles with the solver objective.
    breakdown_net = objective_breakdown[
        "net_annual_contribution"
    ]

    if not math.isclose(
        breakdown_net,
        maximum_annual_contribution,
        rel_tol=1e-7,
        abs_tol=1e-5,
    ):
        raise OptimizationSolverError(
            "Objective breakdown does not reconcile with "
            "the MILP objective value."
        )

    selected_alternatives = _extract_selected_alternatives(
        model=model,
        values=values,
        tolerance=cargo_flow_tolerance,
    )

    cargo_flows = _extract_cargo_flows(
        model=model,
        values=values,
        tolerance=cargo_flow_tolerance,
    )

    fleet_allocations = _extract_fleet_allocations(
        model=model,
        values=values,
    )

    total_cargo = sum(
        flow.flow_teu_per_week
        for flow in cargo_flows
    )

    mip_gap_value = getattr(
        result,
        "mip_gap",
        None,
    )

    mip_node_count_value = getattr(
        result,
        "mip_node_count",
        None,
    )

    mip_gap = (
        float(mip_gap_value)
        if mip_gap_value is not None
        and math.isfinite(float(mip_gap_value))
        else None
    )

    mip_node_count = (
        int(mip_node_count_value)
        if mip_node_count_value is not None
        else None
    )

    return OptimizationSolution(
        status=status,
        status_label=status_label,
        success=(status == 0),
        feasible=True,
        message=str(result.message),
        objective_value=objective_value,
        maximum_annual_contribution=maximum_annual_contribution,
        objective_breakdown=objective_breakdown,
        selected_alternatives=selected_alternatives,
        cargo_flows=cargo_flows,
        fleet_allocations=fleet_allocations,
        total_cargo_teu_per_week=float(total_cargo),
        mip_gap=mip_gap,
        mip_node_count=mip_node_count,
        variable_values=values.copy(),
    )
