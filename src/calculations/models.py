"""Typed records used by the Calculation Engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, NewType

from .units import (
    CO2Kilograms,
    CO2Tons,
    Days,
    FuelTons,
    Hours,
    Kilometers,
    Knots,
    NauticalMiles,
    RupiahMillion,
    TEU,
)


class DemandSourceStatus(str, Enum):
    """Source interpretation retained for each normalized demand cell."""

    NUMERIC_SOURCE = "numeric_source"
    NO_DEMAND_DASH = "no_demand_dash"


class TariffStatus(str, Enum):
    """A missing tariff is distinct from a numerical zero tariff."""

    DEFINED = "defined"
    UNDEFINED = "undefined"


class HandlingStatus(str, Enum):
    """A prohibited vessel-port call is distinct from zero handling time."""

    ALLOWED = "allowed"
    NOT_ALLOWED = "not_allowed"


class RouteLegPhase(str, Enum):
    OUTBOUND = "outbound"
    RETURN = "return"


class VesselOwnership(str, Enum):
    OWNED = "owned"
    CHARTERED = "chartered"


class TransshipmentSurchargeBasis(str, Enum):
    PER_SHIPMENT = "per_shipment"
    PER_EVENT = "per_event"


class CargoAllocationStatus(str, Enum):
    ZERO_DEMAND = "zero_demand"
    FULLY_SERVED = "fully_served"
    PARTIALLY_SERVED_CAPACITY = "partially_served_capacity"
    PARTIALLY_SERVED_MARGIN = "partially_served_margin"
    PARTIALLY_SERVED_MIXED = "partially_served_mixed"
    UNSERVED_NO_PATH = "unserved_no_path"
    UNSERVED_ROUTE_CONSTRAINT = "unserved_route_constraint"
    UNSERVED_NONPOSITIVE_MARGIN = "unserved_nonpositive_margin"
    UNSERVED_CAPACITY = "unserved_capacity"
    UNDEFINED_TARIFF = "undefined_tariff"


class CargoAllocationReason(str, Enum):
    NO_ACTIVE_PATH = "no_active_path"
    NONPOSITIVE_MARGIN = "nonpositive_margin"
    VESSEL_CAPACITY_LIMIT = "vessel_capacity_limit"
    TRANSFER_YARD_LIMIT = "transfer_yard_limit"
    ROUTE_CONSTRAINT = "route_constraint"
    TARIFF_UNDEFINED = "tariff_undefined"


class AllocationNetworkScope(str, Enum):
    BASELINE = "baseline"
    CANDIDATE = "candidate"
    CUSTOM = "custom"


class AllocationMethod(str, Enum):
    GREEDY_MARGIN_PER_TEU = "greedy_margin_per_teu"
    MILP_OPTIMIZED = "milp_optimized"


TEUKilometers = NewType("TEUKilometers", float)
CO2IntensityKgPerTEUKilometer = NewType(
    "CO2IntensityKgPerTEUKilometer", float
)


@dataclass(frozen=True)
class DemandRecord:
    origin: str
    destination: str
    demand_teu_per_week: TEU
    source_status: DemandSourceStatus


@dataclass(frozen=True)
class TariffRecord:
    origin: str
    destination: str
    amount_million_idr_per_teu: RupiahMillion | None
    status: TariffStatus


@dataclass(frozen=True)
class PortInfo:
    port_code: str
    name: str
    port_class: str
    is_3tp: bool
    productivity_teu_per_hour: float
    handling_cost_million_idr_per_teu_per_move: RupiahMillion
    transshipment_allowed: bool
    transshipment_capacity_teu_per_week: TEU | None
    transshipment_capacity_source_status: str
    port_call_cost_factor: float
    minimum_calls_per_week: float


@dataclass(frozen=True)
class PortHandlingTime:
    vessel_type: str
    port_code: str
    hours_per_call: Hours | None
    status: HandlingStatus


@dataclass(frozen=True)
class VesselSpecification:
    vessel_type: str
    vessel_label: str
    capacity_teu: TEU
    maximum_speed_kn: Knots
    speed_kn: Knots
    sea_fuel_ton_per_day: FuelTons
    berth_fuel_ton_per_day: FuelTons


@dataclass(frozen=True)
class FleetCost:
    vessel_type: str
    owned_fixed_cost_million_idr_per_day: RupiahMillion
    charter_cost_million_idr_per_day: RupiahMillion
    owned_fleet_count: int
    maximum_charter_count: int
    base_port_call_cost_million_idr: RupiahMillion


@dataclass(frozen=True)
class RouteDefinition:
    route_code: str
    route_name: str
    departure_order: tuple[str, ...]
    visit_sequence_before_return: tuple[str, ...]
    return_to_origin: str
    full_round_trip_sequence: tuple[str, ...]
    source_departure_text: str
    source_visit_text: str


@dataclass(frozen=True)
class PortDemandSummary:
    port_code: str
    demand_teu_per_week: TEU


@dataclass(frozen=True)
class DemandSummary:
    records: tuple[DemandRecord, ...]
    total_teu_per_week: TEU
    by_origin: tuple[PortDemandSummary, ...]
    by_destination: tuple[PortDemandSummary, ...]
    zero_demand_pairs: tuple[DemandRecord, ...]


@dataclass(frozen=True)
class RouteLeg:
    route_code: str
    sequence_number: int
    origin: str
    destination: str
    phase: RouteLegPhase
    distance_nm: NauticalMiles


@dataclass(frozen=True)
class PortVisitCount:
    port_code: str
    visits_per_round_trip: int


@dataclass(frozen=True)
class RouteAnalysis:
    route_code: str
    route_name: str
    departure_order: tuple[str, ...]
    service_stop_sequence: tuple[str, ...]
    full_round_trip_sequence: tuple[str, ...]
    outbound_legs: tuple[RouteLeg, ...]
    return_legs: tuple[RouteLeg, ...]
    outbound_distance_nm: NauticalMiles
    return_distance_nm: NauticalMiles
    round_trip_distance_nm: NauticalMiles
    port_visits: tuple[PortVisitCount, ...]


@dataclass(frozen=True)
class BaselineRouteConfiguration:
    route_code: str
    port_sequence: tuple[str, ...]
    vessel_type: str
    capacity_teu: TEU
    speed_kn: Knots
    frequency_round_trips_per_week: int
    round_trip_days: Days
    vessels_required: int
    one_way_transit_days: Days


@dataclass(frozen=True)
class ScheduleResult:
    route_code: str
    vessel_type: str
    speed_kn: Knots
    frequency_round_trips_per_week: int
    outbound_sailing_hours: Hours
    return_sailing_hours: Hours
    round_trip_sailing_hours: Hours
    one_way_handling_hours: Hours
    return_handling_hours: Hours
    round_trip_handling_hours: Hours
    one_way_transit_days: Days
    cycle_time_days: Days
    vessels_required: int


@dataclass(frozen=True)
class RouteFuelResult:
    route_code: str
    vessel_type: str
    speed_kn: Knots
    frequency_round_trips_per_week: int
    sea_fuel_tons_per_round_trip: FuelTons
    berth_fuel_tons_per_round_trip: FuelTons
    fuel_tons_per_round_trip: FuelTons
    weekly_fuel_tons: FuelTons
    annual_fuel_tons: FuelTons


@dataclass(frozen=True)
class FuelConsumptionReport:
    route_results: tuple[RouteFuelResult, ...]
    operating_weeks_per_year: int
    total_weekly_fuel_tons: FuelTons
    total_annual_fuel_tons: FuelTons


class EnvironmentalMetricStatus(str, Enum):
    DEFINED = "defined"
    NOT_APPLICABLE_ZERO_TRANSPORT_WORK = "not_applicable_zero_transport_work"


@dataclass(frozen=True)
class EnvironmentalPerformance:
    annual_fuel_tons: FuelTons
    annual_co2_tons: CO2Tons
    annual_co2_kg: CO2Kilograms

    # OD-based transport work
    annual_transport_work_teu_km: TEUKilometers
    co2_intensity_kg_per_teu_km: CO2IntensityKgPerTEUKilometer | None
    co2_intensity_status: EnvironmentalMetricStatus

    # Actual network-based transport work
    annual_network_transport_work_teu_km: TEUKilometers
    network_co2_intensity_kg_per_teu_km: (
        CO2IntensityKgPerTEUKilometer | None
    )
    network_co2_intensity_status: EnvironmentalMetricStatus


@dataclass(frozen=True)
class VesselRouteRequirement:
    route_code: str
    vessel_type: str
    vessels_required: int


@dataclass(frozen=True)
class VesselInstanceAssignment:
    vessel_id: str
    vessel_type: str
    ownership: VesselOwnership
    route_code: str


@dataclass(frozen=True)
class FleetTypeAllocation:
    vessel_type: str
    vessels_required: int
    owned_available: int
    charter_available: int
    owned_active: int
    chartered: int
    owned_laid_up: int
    marginal_owned_activation_million_idr_per_day: RupiahMillion
    charter_cost_million_idr_per_day: RupiahMillion


@dataclass(frozen=True)
class FleetPlan:
    allocations: tuple[FleetTypeAllocation, ...]
    assignments: tuple[VesselInstanceAssignment, ...]


@dataclass(frozen=True)
class ServiceLeg:
    service_id: str
    route_code: str
    sequence_number: int
    origin: str
    destination: str
    distance_nm: NauticalMiles
    nominal_capacity_teu: TEU
    frequency_round_trips_per_week: int


@dataclass(frozen=True)
class RouteService:
    service_id: str
    route_code: str
    vessel_type: str
    capacity_teu: TEU
    frequency_round_trips_per_week: int
    legs: tuple[ServiceLeg, ...]


@dataclass(frozen=True)
class CargoAllocationPolicy:
    transshipment_surcharge_basis: TransshipmentSurchargeBasis = (
        TransshipmentSurchargeBasis.PER_SHIPMENT
    )
    carry_zero_margin_cargo: bool = False
    maximum_one_way_transit_days: float | None = 14.5


@dataclass(frozen=True)
class CargoPath:
    port_sequence: tuple[str, ...]
    route_codes: tuple[str, ...]
    service_legs: tuple[ServiceLeg, ...]
    transshipment_ports: tuple[str, ...]
    distance_nm: NauticalMiles
    handling_moves: int
    handling_cost_million_idr_per_teu: RupiahMillion
    transshipment_surcharge_million_idr_per_teu: RupiahMillion
    margin_million_idr_per_teu: RupiahMillion

    @property
    def transshipment_events(self) -> int:
        return len(self.transshipment_ports)


@dataclass(frozen=True)
class ODPathFlow:
    path: CargoPath
    allocated_teu_per_week: TEU


@dataclass(frozen=True)
class ODCargoAllocation:
    origin: str
    destination: str
    original_demand_teu_per_week: TEU
    allocated_demand_teu_per_week: TEU
    unserved_demand_teu_per_week: TEU
    path_flows: tuple[ODPathFlow, ...]
    status: CargoAllocationStatus
    reason_codes: tuple[CargoAllocationReason, ...] = ()

    @property
    def selected_path(self) -> tuple[str, ...] | None:
        """Return the sole path when demand uses one path; otherwise None."""
        if len(self.path_flows) == 1:
            return self.path_flows[0].path.port_sequence
        return None


@dataclass(frozen=True)
class CargoAllocationReport:
    od_allocations: tuple[ODCargoAllocation, ...]
    services: tuple[RouteService, ...]
    transfer_ports: tuple[PortInfo, ...]
    total_demand_teu_per_week: TEU
    total_allocated_teu_per_week: TEU
    total_unserved_teu_per_week: TEU
    max_slot_utilization_fraction: float
    transshipment_surcharge_basis: TransshipmentSurchargeBasis
    network_scope: AllocationNetworkScope = AllocationNetworkScope.CUSTOM
    allocation_method: AllocationMethod = AllocationMethod.GREEDY_MARGIN_PER_TEU

    @property
    def active_service_ids(self) -> tuple[str, ...]:
        return tuple(service.service_id for service in self.services)

    @property
    def active_route_codes(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(service.route_code for service in self.services))


@dataclass(frozen=True)
class ServiceLegLoad:
    service_id: str
    route_code: str
    sequence_number: int
    origin: str
    destination: str
    load_teu_per_week: TEU
    nominal_capacity_teu_per_week: TEU
    allowable_capacity_teu_per_week: TEU
    utilization_of_nominal_capacity: float
    within_allowable_capacity: bool


@dataclass(frozen=True)
class DirectedLegLoad:
    origin: str
    destination: str
    load_teu_per_week: TEU
    nominal_capacity_teu_per_week: TEU
    allowable_capacity_teu_per_week: TEU
    utilization_of_nominal_capacity: float
    service_ids: tuple[str, ...]
    within_allowable_capacity: bool


@dataclass(frozen=True)
class TransferYardLoad:
    port_code: str
    transferred_teu_per_week: TEU
    capacity_teu_per_week: TEU
    within_capacity: bool


@dataclass(frozen=True)
class CapacityViolation:
    resource_type: str
    resource_id: str
    load_teu_per_week: TEU
    limit_teu_per_week: TEU
    excess_teu_per_week: TEU


@dataclass(frozen=True)
class CapacityReport:
    service_leg_loads: tuple[ServiceLegLoad, ...]
    directed_leg_loads: tuple[DirectedLegLoad, ...]
    transfer_yard_loads: tuple[TransferYardLoad, ...]
    violations: tuple[CapacityViolation, ...]
    total_demand_teu_per_week: TEU
    total_allocated_teu_per_week: TEU
    total_nominal_leg_capacity_teu_per_week: TEU
    total_allowable_leg_capacity_teu_per_week: TEU
    distance_weighted_load_teu_nm_per_week: float
    distance_weighted_nominal_capacity_teu_nm_per_week: float
    network_slot_utilization: float

    @property
    def within_capacity(self) -> bool:
        return not self.violations

    @property
    def highest_utilized_directed_leg(self) -> DirectedLegLoad | None:
        if not self.directed_leg_loads:
            return None
        return max(
            self.directed_leg_loads,
            key=lambda leg: leg.utilization_of_nominal_capacity,
        )

    @property
    def over_capacity_directed_legs(self) -> tuple[DirectedLegLoad, ...]:
        return tuple(
            leg for leg in self.directed_leg_loads if not leg.within_allowable_capacity
        )


@dataclass(frozen=True)
class FinancialParameter:
    raw_workbook_value: int | float
    normalized_value: int | float
    unit: str
    source: str
    normalization_note: str


@dataclass(frozen=True)
class FinancialParameters:
    fuel_price: FinancialParameter
    co2_emission_factor: FinancialParameter
    speed_fuel_exponent: FinancialParameter
    transshipment_surcharge: FinancialParameter
    maximum_slot_utilization: FinancialParameter
    owned_vessel_layup_rate: FinancialParameter
    operating_weeks_per_year: FinancialParameter
    operating_days_per_year: FinancialParameter
    distance_conversion_km_per_nm: FinancialParameter


@dataclass(frozen=True)
class OperationalConfiguration:
    """Operational values derived from the validated processed parameters."""

    maximum_slot_utilization_fraction: float
    operating_weeks_per_year: int
    operating_days_per_year: int


@dataclass(frozen=True)
class DistanceMatrix:
    port_codes: tuple[str, ...]
    nautical_miles: tuple[tuple[NauticalMiles, ...], ...]

    def distance_nm(self, origin: str, destination: str) -> NauticalMiles:
        """Return the source distance in nm for a known OD pair."""
        try:
            row = self.port_codes.index(origin)
            column = self.port_codes.index(destination)
        except ValueError as error:
            raise KeyError(f"Unknown port in distance lookup: {error}") from error
        return self.nautical_miles[row][column]

    def distance_km(self, origin: str, destination: str) -> Kilometers:
        """Return the pair distance converted with the documented factor."""
        from .units import nm_to_km

        return nm_to_km(self.distance_nm(origin, destination))


@dataclass(frozen=True)
class OperationalProvenanceRecord:
    parameter_name: str
    entity: str
    source_value: Any
    normalized_value: Any
    unit: str
    source_file: str
    worksheet: str
    source_cell: str
    normalization_note: str


@dataclass(frozen=True)
class SourceHash:
    source: str
    sha256: str


@dataclass(frozen=True)
class CalculationInputSnapshot:
    demand_records: tuple[DemandRecord, ...]
    tariff_records: tuple[TariffRecord, ...]
    ports: tuple[PortInfo, ...]
    port_handling_times: tuple[PortHandlingTime, ...]
    distance_matrix: DistanceMatrix
    vessel_specifications: tuple[VesselSpecification, ...]
    fleet_costs: tuple[FleetCost, ...]
    candidate_routes: tuple[RouteDefinition, ...]
    baseline_routes: tuple[BaselineRouteConfiguration, ...]
    financial_parameters: FinancialParameters
    operational_configuration: OperationalConfiguration
    operational_provenance: tuple[OperationalProvenanceRecord, ...]
    source_hashes: tuple[SourceHash, ...]
    data_quality_warnings: tuple[str, ...] = ()
    data_quality_report: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class RouteCalculationResult:
    """Result shape for later route calculations; no values are computed in Phase 1."""

    route_code: str
    one_way_distance_nm: NauticalMiles | None = None
    round_trip_distance_nm: NauticalMiles | None = None
    round_trip_handling_hours: Hours | None = None
    cycle_time_days: Days | None = None
    one_way_transit_days: Days | None = None
    vessels_required: int | None = None
    fuel_per_round_trip_tons: FuelTons | None = None


@dataclass(frozen=True)
class CalculationResult:
    """Extensible result container for a future calculation run."""

    status: str
    route_results: tuple[RouteCalculationResult, ...] = ()
    annual_revenue_million_idr: RupiahMillion | None = None
    annual_operating_cost_million_idr: RupiahMillion | None = None
    annual_contribution_million_idr: RupiahMillion | None = None
    annual_fuel_tons: FuelTons | None = None
    annual_co2_tons: CO2Tons | None = None
    annual_co2_kg: CO2Kilograms | None = None
    total_carried_teu_per_week: TEU | None = None
    diagnostics: tuple[str, ...] = ()
