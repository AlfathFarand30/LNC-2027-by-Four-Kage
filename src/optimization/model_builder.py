
"""Build a mixed-integer linear optimization model for maritime services and cargo."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Mapping

import numpy as np
from scipy.optimize import Bounds, LinearConstraint
from scipy.sparse import coo_matrix

from src.calculations.models import CalculationInputSnapshot
from src.optimization.alternatives import (
    AlternativeGenerationResult,
    ServiceAlternative,
    generate_service_alternatives,
)
from src.optimization.cargo_allocation import (
    CargoPathGenerationResult,
    CargoPathTemplate,
    generate_cargo_path_templates,
)


@dataclass(frozen=True)
class OptimizationModel:
    """Solver-ready MILP model and variable-index metadata."""

    objective: np.ndarray
    integrality: np.ndarray
    bounds: Bounds
    constraints: LinearConstraint
    constraint_matrix: object
    alternatives: AlternativeGenerationResult
    cargo_paths: CargoPathGenerationResult
    alternative_variables: Mapping[str, int]
    cargo_variables: Mapping[str, int]
    owned_variables: Mapping[str, int]
    charter_variables: Mapping[str, int]
    layup_variables: Mapping[str, int]
    variable_names: tuple[str, ...]
    constraint_names: tuple[str, ...]
    objective_components: Mapping[str, Mapping[int, float]]


class OptimizationModelError(ValueError):
    """Raised when the optimization model cannot be constructed."""


def _finite_number(value: object, description: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise OptimizationModelError(
            f"{description} must be numeric."
        ) from error

    if not math.isfinite(number):
        raise OptimizationModelError(
            f"{description} must be finite."
        )

    return number


def _nonnegative(value: object, description: str) -> float:
    number = _finite_number(value, description)

    if number < 0:
        raise OptimizationModelError(
            f"{description} must be non-negative."
        )

    return number


def _add_coefficient(
    coefficients: dict[int, float],
    variable_index: int,
    value: float,
) -> None:
    if abs(value) > 1e-12:
        coefficients[variable_index] = (
            coefficients.get(variable_index, 0.0) + value
        )


def build_optimization_model(
    snapshot: CalculationInputSnapshot,
    alternatives: AlternativeGenerationResult | None = None,
) -> OptimizationModel:
    """
    Construct a MILP that maximizes annual contribution.

    Decision variables:
        y[a] : binary selection of one service alternative
        x[p] : continuous weekly cargo flow on path p
        o[t] : integer owned vessels activated
        c[t] : integer chartered vessels
        l[t] : integer owned vessels laid up

    The model is represented as a minimization problem because
    scipy.optimize.milp minimizes its objective. Cargo contribution
    therefore enters with a negative coefficient.
    """

    alternative_result = (
        alternatives
        if alternatives is not None
        else generate_service_alternatives(snapshot)
    )

    service_alternatives = alternative_result.alternatives

    if not service_alternatives:
        raise OptimizationModelError(
            "No feasible service alternatives are available."
        )

    weeks = int(
        snapshot.operational_configuration.operating_weeks_per_year
    )
    days = int(
        snapshot.operational_configuration.operating_days_per_year
    )

    utilization = _finite_number(
        snapshot.operational_configuration.maximum_slot_utilization_fraction,
        "Maximum slot utilization",
    )

    fuel_price = _nonnegative(
        snapshot.financial_parameters.fuel_price.normalized_value,
        "Fuel price",
    )

    # Convert lay-up rate according to its source unit.
    layup_parameter = (
        snapshot.financial_parameters.owned_vessel_layup_rate
    )

    layup_rate_source = _finite_number(
        layup_parameter.normalized_value,
        "Owned vessel lay-up rate",
    )

    layup_unit = str(layup_parameter.unit).strip().lower()

    if (
        "%" in layup_unit
        or "persen" in layup_unit
        or "percent" in layup_unit
    ):
        layup_rate = layup_rate_source / 100.0
    else:
        layup_rate = layup_rate_source

    if weeks <= 0 or days <= 0:
        raise OptimizationModelError(
            "Operating weeks and days must be positive."
        )

    if not 0 < utilization <= 1:
        raise OptimizationModelError(
            "Maximum slot utilization must be in the interval (0, 1]."
        )

    if not 0 <= layup_rate <= 1:
        raise OptimizationModelError(
            "Owned vessel lay-up rate must be between 0 and 1 "
            "after unit conversion."
        )

    # Generate configuration-independent cargo paths.
    transshipment_surcharge = _nonnegative(
        snapshot.financial_parameters.transshipment_surcharge.normalized_value,
        "Transshipment surcharge",
    )

    cargo_result = generate_cargo_path_templates(
        snapshot=snapshot,
        alternatives=service_alternatives,
        transshipment_surcharge_million_idr_per_teu=transshipment_surcharge,
    )

    fleet_lookup = {
        item.vessel_type: item
        for item in snapshot.fleet_costs
    }

    port_lookup = {
        item.port_code: item
        for item in snapshot.ports
    }

    # ------------------------------------------------------------------
    # Validate identifiers and source records.
    # ------------------------------------------------------------------

    alternative_ids = [
        item.alternative_id
        for item in service_alternatives
    ]

    if len(alternative_ids) != len(set(alternative_ids)):
        raise OptimizationModelError(
            "Duplicate service alternative IDs were found."
        )

    route_codes = {
        item.route.route_code
        for item in service_alternatives
    }

    fleet_types = sorted(fleet_lookup)

    for alternative in service_alternatives:
        if alternative.vessel.vessel_type not in fleet_lookup:
            raise OptimizationModelError(
                f"Missing fleet-cost data for vessel type "
                f"{alternative.vessel.vessel_type!r}."
            )

        if alternative.frequency <= 0:
            raise OptimizationModelError(
                f"{alternative.alternative_id}: frequency must be positive."
            )

        if alternative.vessels_required <= 0:
            raise OptimizationModelError(
                f"{alternative.alternative_id}: vessel requirement "
                "must be positive."
            )

    path_ids = [
        path.path_id
        for path in cargo_result.paths
    ]

    if len(path_ids) != len(set(path_ids)):
        raise OptimizationModelError(
            "Duplicate cargo path IDs were generated."
        )

    for path in cargo_result.paths:
        unknown_routes = path.required_route_codes - route_codes

        if unknown_routes:
            raise OptimizationModelError(
                f"Path {path.path_id!r} references unavailable routes: "
                f"{sorted(unknown_routes)}."
            )

    # ------------------------------------------------------------------
    # Prepare port-level demand data.
    # ------------------------------------------------------------------

    # Total demand entering and leaving each port.
    # Each OD demand contributes once to its origin and once
    # to its destination.
    port_demand_totals: dict[str, float] = defaultdict(float)

    for demand in snapshot.demand_records:
        origin = demand.origin
        destination = demand.destination

        if origin not in port_lookup:
            raise OptimizationModelError(
                f"Demand references unknown origin port {origin!r}."
            )

        if destination not in port_lookup:
            raise OptimizationModelError(
                f"Demand references unknown destination port "
                f"{destination!r}."
            )

        demand_value = _nonnegative(
            demand.demand_teu_per_week,
            f"Demand for {(origin, destination)}",
        )

        port_demand_totals[origin] += demand_value
        port_demand_totals[destination] += demand_value

    # ------------------------------------------------------------------
    # Create decision variables.
    # ------------------------------------------------------------------

    objective_values: list[float] = []
    lower_bounds: list[float] = []
    upper_bounds: list[float] = []
    integrality_values: list[int] = []
    variable_names: list[str] = []

    alternative_variables: dict[str, int] = {}
    cargo_variables: dict[str, int] = {}
    owned_variables: dict[str, int] = {}
    charter_variables: dict[str, int] = {}
    layup_variables: dict[str, int] = {}

    objective_components: dict[str, dict[int, float]] = {
        "cargo_contribution": {},
        "fuel_cost": {},
        "port_call_cost": {},
        "owned_fleet_cost": {},
        "charter_fleet_cost": {},
        "layup_fleet_cost": {},
    }

    def add_variable(
        name: str,
        objective: float,
        lower: float,
        upper: float,
        integer: bool,
    ) -> int:
        index = len(objective_values)

        objective_values.append(float(objective))
        lower_bounds.append(float(lower))
        upper_bounds.append(float(upper))
        integrality_values.append(1 if integer else 0)
        variable_names.append(name)

        return index

    # Service alternative variables.
    for alternative in service_alternatives:
        alternative_variables[alternative.alternative_id] = add_variable(
            name=f"select[{alternative.alternative_id}]",
            objective=0.0,
            lower=0.0,
            upper=1.0,
            integer=True,
        )

    # Cargo path variables.
    demand_by_od = {
        (item.origin, item.destination): _nonnegative(
            item.demand_teu_per_week,
            f"Demand for {(item.origin, item.destination)}",
        )
        for item in cargo_result.od_path_sets
    }

    for path in cargo_result.paths:
        demand = demand_by_od.get(
            (path.origin, path.destination),
            0.0,
        )

        cargo_variables[path.path_id] = add_variable(
            name=f"cargo[{path.path_id}]",
            objective=0.0,
            lower=0.0,
            upper=demand,
            integer=False,
        )

    # Fleet variables.
    for vessel_type in fleet_types:
        fleet = fleet_lookup[vessel_type]

        owned_variables[vessel_type] = add_variable(
            name=f"owned_active[{vessel_type}]",
            objective=0.0,
            lower=0.0,
            upper=float(fleet.owned_fleet_count),
            integer=True,
        )

        charter_variables[vessel_type] = add_variable(
            name=f"chartered[{vessel_type}]",
            objective=0.0,
            lower=0.0,
            upper=float(fleet.maximum_charter_count),
            integer=True,
        )

        layup_variables[vessel_type] = add_variable(
            name=f"owned_laid_up[{vessel_type}]",
            objective=0.0,
            lower=0.0,
            upper=float(fleet.owned_fleet_count),
            integer=True,
        )

    # ------------------------------------------------------------------
    # Objective coefficients: annual contribution maximization.
    # ------------------------------------------------------------------

    for path in cargo_result.paths:
        index = cargo_variables[path.path_id]

        annual_margin = (
            _finite_number(
                path.margin_million_idr_per_teu,
                f"Margin for path {path.path_id}",
            )
            * weeks
        )

        coefficient = -annual_margin

        objective_values[index] += coefficient

        objective_components["cargo_contribution"][index] = (
            coefficient
        )

    for alternative in service_alternatives:
        index = alternative_variables[alternative.alternative_id]

        schedule = alternative.schedule
        vessel = alternative.vessel
        route = alternative.route
        frequency = alternative.frequency

        # Fuel cost follows the existing fuel calculator.
        sea_fuel_per_round_trip = (
            _nonnegative(
                schedule.round_trip_sailing_hours,
                f"{alternative.alternative_id} sailing hours",
            )
            / 24.0
            * _nonnegative(
                vessel.sea_fuel_ton_per_day,
                f"{alternative.alternative_id} sea fuel rate",
            )
        )

        berth_fuel_per_round_trip = (
            _nonnegative(
                schedule.round_trip_handling_hours,
                f"{alternative.alternative_id} handling hours",
            )
            / 24.0
            * _nonnegative(
                vessel.berth_fuel_ton_per_day,
                f"{alternative.alternative_id} berth fuel rate",
            )
        )

        annual_fuel_tons = (
            sea_fuel_per_round_trip
            + berth_fuel_per_round_trip
        ) * frequency * weeks

        annual_fuel_cost = annual_fuel_tons * fuel_price

        # Port-call cost follows the existing cost calculator.
        fleet_record = fleet_lookup[vessel.vessel_type]

        base_call_cost = _nonnegative(
            fleet_record.base_port_call_cost_million_idr,
            f"{vessel.vessel_type} base port-call cost",
        )

        annual_port_call_cost = 0.0

        for visit in route.port_visits:
            port = port_lookup.get(visit.port_code)

            if port is None:
                raise OptimizationModelError(
                    f"Missing port master record for {visit.port_code!r}."
                )

            annual_port_call_cost += (
                frequency
                * visit.visits_per_round_trip
                * base_call_cost
                * _nonnegative(
                    port.port_call_cost_factor,
                    f"{visit.port_code} port-call factor",
                )
                * weeks
            )

        objective_values[index] += (
            annual_fuel_cost + annual_port_call_cost
        )

        objective_components["fuel_cost"][index] = (
            annual_fuel_cost
        )

        objective_components["port_call_cost"][index] = (
            annual_port_call_cost
        )

    # Fleet annual cost variables.
    for vessel_type in fleet_types:
        fleet = fleet_lookup[vessel_type]

        owned_index = owned_variables[vessel_type]
        charter_index = charter_variables[vessel_type]
        layup_index = layup_variables[vessel_type]

        owned_cost = (
            _nonnegative(
                fleet.owned_fixed_cost_million_idr_per_day,
                f"{vessel_type} owned daily cost",
            )
            * days
        )

        charter_cost = (
            _nonnegative(
                fleet.charter_cost_million_idr_per_day,
                f"{vessel_type} charter daily cost",
            )
            * days
        )

        layup_cost = owned_cost * layup_rate

        objective_values[owned_index] += owned_cost
        objective_values[charter_index] += charter_cost
        objective_values[layup_index] += layup_cost

        objective_components["owned_fleet_cost"][owned_index] = (
            owned_cost
        )

        objective_components["charter_fleet_cost"][charter_index] = (
            charter_cost
        )

        objective_components["layup_fleet_cost"][layup_index] = (
            layup_cost
        )

    # ------------------------------------------------------------------
    # Build linear constraints.
    # ------------------------------------------------------------------

    constraint_rows: list[dict[int, float]] = []
    constraint_lower: list[float] = []
    constraint_upper: list[float] = []
    constraint_names: list[str] = []

    def add_constraint(
        coefficients: dict[int, float],
        lower: float,
        upper: float,
        name: str,
    ) -> None:
        cleaned = {
            index: value
            for index, value in coefficients.items()
            if abs(value) > 1e-12
        }

        constraint_rows.append(cleaned)
        constraint_lower.append(float(lower))
        constraint_upper.append(float(upper))
        constraint_names.append(name)

    # ------------------------------------------------------------------
    # Constraint 1: At most one service configuration per route.
    # ------------------------------------------------------------------

    alternatives_by_route: dict[
        str, list[ServiceAlternative]
    ] = defaultdict(list)

    for alternative in service_alternatives:
        alternatives_by_route[
            alternative.route.route_code
        ].append(alternative)

    for route_code, route_alternatives in alternatives_by_route.items():
        coefficients: dict[int, float] = {}

        for alternative in route_alternatives:
            _add_coefficient(
                coefficients,
                alternative_variables[alternative.alternative_id],
                1.0,
            )

        add_constraint(
            coefficients,
            lower=-np.inf,
            upper=1.0,
            name=f"one_alternative_per_route[{route_code}]",
        )

    # ------------------------------------------------------------------
    # Constraint 2: Minimum weekly port calls.
    # ------------------------------------------------------------------

    port_call_coefficients: dict[str, dict[int, float]] = {
        port_code: {}
        for port_code in port_lookup
    }

    for alternative in service_alternatives:
        alternative_index = alternative_variables[
            alternative.alternative_id
        ]

        frequency = _finite_number(
            alternative.frequency,
            f"{alternative.alternative_id} frequency",
        )

        for visit in alternative.route.port_visits:
            port_code = visit.port_code

            if port_code not in port_lookup:
                raise OptimizationModelError(
                    f"Route {alternative.route.route_code!r} "
                    f"visits unknown port {port_code!r}."
                )

            visits_per_round_trip = _nonnegative(
                visit.visits_per_round_trip,
                f"{alternative.route.route_code} visits at {port_code}",
            )

            _add_coefficient(
                port_call_coefficients[port_code],
                alternative_index,
                frequency * visits_per_round_trip,
            )

    for port_code, port in port_lookup.items():
        minimum_calls = _nonnegative(
            port.minimum_calls_per_week,
            f"{port_code} minimum calls per week",
        )

        add_constraint(
            port_call_coefficients[port_code],
            lower=minimum_calls,
            upper=np.inf,
            name=f"minimum_port_calls[{port_code}]",
        )

    # ------------------------------------------------------------------
    # Constraint 3: OD demand upper bound.
    # ------------------------------------------------------------------

    for od_set in cargo_result.od_path_sets:
        coefficients: dict[int, float] = {}

        for path in od_set.paths:
            _add_coefficient(
                coefficients,
                cargo_variables[path.path_id],
                1.0,
            )

        add_constraint(
            coefficients,
            lower=-np.inf,
            upper=od_set.demand_teu_per_week,
            name=f"od_demand[{od_set.origin},{od_set.destination}]",
        )

    # ------------------------------------------------------------------
    # Constraint 4: Minimum port-level demand fulfillment.
    # ------------------------------------------------------------------

    served_demand_by_port: dict[str, dict[int, float]] = {
        port_code: {}
        for port_code in port_lookup
    }

    for od_set in cargo_result.od_path_sets:
        origin = od_set.origin
        destination = od_set.destination

        for path in od_set.paths:
            cargo_index = cargo_variables[path.path_id]

            # Count cargo at its origin endpoint.
            _add_coefficient(
                served_demand_by_port[origin],
                cargo_index,
                1.0,
            )

            # Count the same cargo at its destination endpoint.
            _add_coefficient(
                served_demand_by_port[destination],
                cargo_index,
                1.0,
            )

    for port_code, port in port_lookup.items():
        total_port_demand = port_demand_totals[port_code]

        # No fulfillment constraint is necessary for a port
        # with no inbound or outbound demand.
        if total_port_demand <= 1e-12:
            continue

        target_fraction = 0.95 if port.is_3tp else 0.90

        required_served_demand = (
            target_fraction * total_port_demand
        )

        add_constraint(
            served_demand_by_port[port_code],
            lower=required_served_demand,
            upper=np.inf,
            name=f"minimum_port_demand_fulfillment[{port_code}]",
        )

    # ------------------------------------------------------------------
    # Constraint 5: Service-leg capacity.
    # ------------------------------------------------------------------

    paths_by_leg: dict[
        tuple[str, int],
        list[tuple[CargoPathTemplate, int]],
    ] = defaultdict(list)

    for path in cargo_result.paths:
        for leg_key, count in Counter(
            path.service_leg_keys
        ).items():
            paths_by_leg[leg_key].append((path, count))

    alternatives_by_leg: dict[
        tuple[str, int],
        list[ServiceAlternative],
    ] = defaultdict(list)

    for alternative in service_alternatives:
        route_code = alternative.route.route_code

        leg_count = (
            len(alternative.route.outbound_legs)
            + len(alternative.route.return_legs)
        )

        for sequence_number in range(1, leg_count + 1):
            alternatives_by_leg[
                (route_code, sequence_number)
            ].append(alternative)

    for leg_key, leg_paths in paths_by_leg.items():
        coefficients: dict[int, float] = {}

        for path, count in leg_paths:
            _add_coefficient(
                coefficients,
                cargo_variables[path.path_id],
                float(count),
            )

        matching_alternatives = alternatives_by_leg.get(
            leg_key,
            [],
        )

        if not matching_alternatives:
            raise OptimizationModelError(
                f"No service alternatives provide service leg {leg_key!r}."
            )

        for alternative in matching_alternatives:
            capacity = (
                _nonnegative(
                    alternative.vessel.capacity_teu,
                    f"{alternative.alternative_id} vessel capacity",
                )
                * alternative.frequency
                * utilization
            )

            _add_coefficient(
                coefficients,
                alternative_variables[alternative.alternative_id],
                -capacity,
            )

        add_constraint(
            coefficients,
            lower=-np.inf,
            upper=0.0,
            name=f"service_leg_capacity[{leg_key[0]},{leg_key[1]}]",
        )

    # ------------------------------------------------------------------
    # Constraint 6: Transshipment-yard capacity.
    # ------------------------------------------------------------------

    paths_by_transfer_port: dict[
        str,
        list[tuple[CargoPathTemplate, int]],
    ] = defaultdict(list)

    for path in cargo_result.paths:
        for port_code, count in Counter(
            path.transshipment_ports
        ).items():
            paths_by_transfer_port[port_code].append(
                (path, count)
            )

    for port_code, port_paths in paths_by_transfer_port.items():
        port = port_lookup.get(port_code)

        if port is None:
            raise OptimizationModelError(
                f"Missing port record for transfer port {port_code!r}."
            )

        if port.transshipment_capacity_teu_per_week is None:
            raise OptimizationModelError(
                f"Transfer capacity is undefined for {port_code!r}; "
                "cannot build a safe capacity constraint."
            )

        coefficients: dict[int, float] = {}

        for path, count in port_paths:
            _add_coefficient(
                coefficients,
                cargo_variables[path.path_id],
                float(count),
            )

        capacity = _nonnegative(
            port.transshipment_capacity_teu_per_week,
            f"{port_code} transshipment capacity",
        )

        add_constraint(
            coefficients,
            lower=-np.inf,
            upper=capacity,
            name=f"transshipment_capacity[{port_code}]",
        )

    # ------------------------------------------------------------------
    # Constraint 7: Fleet requirement and owned fleet availability.
    # ------------------------------------------------------------------

    for vessel_type in fleet_types:
        fleet = fleet_lookup[vessel_type]

        required_coefficients: dict[int, float] = {}

        for alternative in service_alternatives:
            if alternative.vessel.vessel_type == vessel_type:
                _add_coefficient(
                    required_coefficients,
                    alternative_variables[alternative.alternative_id],
                    float(alternative.vessels_required),
                )

        _add_coefficient(
            required_coefficients,
            owned_variables[vessel_type],
            -1.0,
        )

        _add_coefficient(
            required_coefficients,
            charter_variables[vessel_type],
            -1.0,
        )

        add_constraint(
            required_coefficients,
            lower=0.0,
            upper=0.0,
            name=f"fleet_requirement_balance[{vessel_type}]",
        )

        ownership_coefficients = {
            owned_variables[vessel_type]: 1.0,
            layup_variables[vessel_type]: 1.0,
        }

        add_constraint(
            ownership_coefficients,
            lower=float(fleet.owned_fleet_count),
            upper=float(fleet.owned_fleet_count),
            name=f"owned_fleet_balance[{vessel_type}]",
        )

        add_constraint(
            {charter_variables[vessel_type]: 1.0},
            lower=-np.inf,
            upper=float(fleet.maximum_charter_count),
            name=f"charter_availability[{vessel_type}]",
        )

    # ------------------------------------------------------------------
    # Convert sparse row dictionaries into SciPy matrix form.
    # ------------------------------------------------------------------

    row_indices: list[int] = []
    column_indices: list[int] = []
    matrix_values: list[float] = []

    for row_index, coefficients in enumerate(constraint_rows):
        for column_index, value in coefficients.items():
            row_indices.append(row_index)
            column_indices.append(column_index)
            matrix_values.append(value)

    matrix = coo_matrix(
        (
            matrix_values,
            (row_indices, column_indices),
        ),
        shape=(
            len(constraint_rows),
            len(objective_values),
        ),
        dtype=float,
    ).tocsr()

    return OptimizationModel(
        objective=np.asarray(objective_values, dtype=float),
        integrality=np.asarray(
            integrality_values,
            dtype=np.int32,
        ),
        bounds=Bounds(
            lb=np.asarray(lower_bounds, dtype=float),
            ub=np.asarray(upper_bounds, dtype=float),
        ),
        constraints=LinearConstraint(
            matrix,
            lb=np.asarray(constraint_lower, dtype=float),
            ub=np.asarray(constraint_upper, dtype=float),
        ),
        constraint_matrix=matrix,
        alternatives=alternative_result,
        cargo_paths=cargo_result,
        alternative_variables=alternative_variables,
        cargo_variables=cargo_variables,
        owned_variables=owned_variables,
        charter_variables=charter_variables,
        layup_variables=layup_variables,
        variable_names=tuple(variable_names),
        constraint_names=tuple(constraint_names),
        objective_components=objective_components,
    )
