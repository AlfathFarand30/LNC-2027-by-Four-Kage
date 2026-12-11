"""Load and validate Calculation Engine inputs from data/processed only."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable

from src.calculations.models import (
    BaselineRouteConfiguration,
    CalculationInputSnapshot,
    DemandRecord,
    DemandSourceStatus,
    DistanceMatrix,
    FinancialParameter,
    FinancialParameters,
    FleetCost,
    HandlingStatus,
    OperationalConfiguration,
    OperationalProvenanceRecord,
    PortHandlingTime,
    PortInfo,
    RouteDefinition,
    SourceHash,
    TariffRecord,
    TariffStatus,
    VesselSpecification,
)
from src.calculations.units import (
    CO2_TONS_PER_FUEL_TON,
    DAYS_PER_YEAR,
    KM_PER_NM,
    WEEKS_PER_YEAR,
)


PORT_CODES = ("TKU", "TSM", "BNR", "PGD", "LSJ", "TRB", "KRT", "TMT", "SRD")
FINANCIAL_PARAMETER_NAMES = (
    "fuel_price",
    "co2_emission_factor",
    "speed_fuel_exponent",
    "transshipment_surcharge",
    "maximum_slot_utilization",
    "owned_vessel_layup_rate",
    "operating_weeks_per_year",
    "operating_days_per_year",
    "distance_conversion_km_per_nm",
)

REQUIRED_FILES = (
    "demand_matrix_clean.csv",
    "demand_matrix_status.csv",
    "distance_matrix_clean.csv",
    "freight_tariff_clean.csv",
    "port_master_clean.csv",
    "port_handling_time_clean.csv",
    "vessel_specification_clean.csv",
    "fleet_cost_clean.csv",
    "candidate_routes_clean.json",
    "baseline_routes_clean.csv",
    "financial_parameters_clean.json",
    "operational_parameter_provenance.json",
    "data_quality_report.json",
)


class ProcessedDataError(ValueError):
    """Raised when a processed input is missing, malformed, or inconsistent."""


def _read_csv(directory: Path, filename: str) -> list[dict[str, str]]:
    path = directory / filename
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None:
                raise ProcessedDataError(f"{filename}: CSV has no header row.")
            return list(reader)
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise ProcessedDataError(f"Unable to read {filename}: {error}") from error


def _read_json(directory: Path, filename: str) -> Any:
    path = directory / filename
    try:
        with path.open("r", encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ProcessedDataError(f"Unable to read {filename}: {error}") from error


def _require_files(directory: Path) -> None:
    if not directory.is_dir():
        raise ProcessedDataError(f"Processed-data directory does not exist: {directory}")
    missing = [name for name in REQUIRED_FILES if not (directory / name).is_file()]
    if missing:
        raise ProcessedDataError(
            f"Missing required processed dataset(s) in {directory}: {', '.join(missing)}"
        )


def _require_columns(
    rows: list[dict[str, str]], required: Iterable[str], filename: str
) -> None:
    if not rows:
        raise ProcessedDataError(f"{filename}: dataset contains no data rows.")
    actual = set(rows[0])
    missing = set(required) - actual
    if missing:
        raise ProcessedDataError(
            f"{filename}: missing required column(s): {', '.join(sorted(missing))}"
        )


def _number(value: Any, context: str) -> float:
    if isinstance(value, bool):
        raise ProcessedDataError(f"{context}: boolean is not a valid numeric value.")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ProcessedDataError(f"{context}: expected a number, got {value!r}.") from error
    if not math.isfinite(result):
        raise ProcessedDataError(f"{context}: expected a finite number, got {value!r}.")
    return result


def _integer(value: Any, context: str) -> int:
    number = _number(value, context)
    if not number.is_integer():
        raise ProcessedDataError(f"{context}: expected an integer, got {value!r}.")
    return int(number)


def _boolean(value: str, context: str) -> bool:
    normalized = value.strip().casefold()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ProcessedDataError(f"{context}: expected True or False, got {value!r}.")


def _check_port_order(actual: tuple[str, ...], source_name: str) -> None:
    if actual != PORT_CODES:
        raise ProcessedDataError(
            f"{source_name}: port order/codes differ from the validated set "
            f"{PORT_CODES!r}; found {actual!r}."
        )


def _read_matrix(
    rows: list[dict[str, str]],
    filename: str,
    row_label: str,
) -> tuple[tuple[str, ...], tuple[tuple[float, ...], ...]]:
    _require_columns(rows, (row_label, *PORT_CODES), filename)
    origins = tuple(row[row_label].strip() for row in rows)
    _check_port_order(origins, filename)
    values = tuple(
        tuple(_number(row[code], f"{filename}, {row_label}={origin}, {code}") for code in PORT_CODES)
        for origin, row in zip(origins, rows)
    )
    return origins, values


def _load_demand(
    matrix_rows: list[dict[str, str]], status_rows: list[dict[str, str]]
) -> tuple[DemandRecord, ...]:
    filename = "demand_matrix_clean.csv"
    origins, values = _read_matrix(matrix_rows, filename, "Origin")
    _require_columns(
        status_rows,
        ("origin", "destination", "normalization_status", "source_value"),
        "demand_matrix_status.csv",
    )
    status_by_pair: dict[tuple[str, str], dict[str, str]] = {}
    for row in status_rows:
        pair = (row["origin"].strip(), row["destination"].strip())
        if pair in status_by_pair:
            raise ProcessedDataError(f"demand_matrix_status.csv: duplicate OD pair {pair}.")
        status_by_pair[pair] = row

    expected_pairs = {(origin, destination) for origin in origins for destination in PORT_CODES}
    if set(status_by_pair) != expected_pairs:
        missing = sorted(expected_pairs - set(status_by_pair))
        extra = sorted(set(status_by_pair) - expected_pairs)
        raise ProcessedDataError(
            "demand_matrix_status.csv: OD pairs do not match the matrix; "
            f"missing={missing!r}, extra={extra!r}."
        )

    records: list[DemandRecord] = []
    for row_index, origin in enumerate(origins):
        for column_index, destination in enumerate(PORT_CODES):
            context = f"demand_matrix_clean.csv[{origin},{destination}]"
            demand_value = _number(values[row_index][column_index], context)
            if demand_value < 0:
                raise ProcessedDataError(f"{context}: demand cannot be negative.")
            status_row = status_by_pair[(origin, destination)]
            status_value = status_row["normalization_status"].strip()
            try:
                status = DemandSourceStatus(status_value)
            except ValueError as error:
                raise ProcessedDataError(
                    f"demand_matrix_status.csv[{origin},{destination}]: "
                    f"unknown normalization_status {status_value!r}."
                ) from error
            if status is DemandSourceStatus.NO_DEMAND_DASH:
                if demand_value != 0:
                    raise ProcessedDataError(
                        f"{context}: no-demand source status must normalize to zero."
                    )
            elif status is DemandSourceStatus.NUMERIC_SOURCE:
                source_value = _number(
                    status_row["source_value"],
                    f"demand_matrix_status.csv[{origin},{destination}].source_value",
                )
                if source_value != demand_value:
                    raise ProcessedDataError(
                        f"{context}: processed value {demand_value} differs from "
                        f"numeric source value {source_value}."
                    )
            records.append(
                DemandRecord(origin, destination, demand_value, status)
            )
    return tuple(records)


def _load_tariffs(
    rows: list[dict[str, str]],
    origins: tuple[str, ...],
    demands: tuple[DemandRecord, ...],
) -> tuple[TariffRecord, ...]:
    filename = "freight_tariff_clean.csv"
    _require_columns(rows, ("Origin/Destination", *PORT_CODES), filename)
    tariff_origins = tuple(row["Origin/Destination"].strip() for row in rows)
    _check_port_order(tariff_origins, filename)
    if tariff_origins != origins:
        raise ProcessedDataError(f"{filename}: OD origin order differs from demand matrix.")
    demand_by_pair = {(record.origin, record.destination): record for record in demands}
    records: list[TariffRecord] = []
    for row_index, origin in enumerate(origins):
        for destination in PORT_CODES:
            source_value = rows[row_index][destination].strip()
            pair = (origin, destination)
            demand = demand_by_pair[pair]
            if source_value == "UNDEFINED":
                tariff = TariffRecord(origin, destination, None, TariffStatus.UNDEFINED)
                if demand.source_status is not DemandSourceStatus.NO_DEMAND_DASH:
                    raise ProcessedDataError(
                        f"{filename}[{origin},{destination}]: tariff is UNDEFINED "
                        "for a pair with numeric demand source."
                    )
            else:
                amount = _number(source_value, f"{filename}[{origin},{destination}]")
                tariff = TariffRecord(origin, destination, amount, TariffStatus.DEFINED)
                if demand.source_status is DemandSourceStatus.NO_DEMAND_DASH:
                    raise ProcessedDataError(
                        f"{filename}[{origin},{destination}]: numeric tariff exists "
                        "for a pair whose demand source has no demand."
                    )
                if demand.demand_teu_per_week > 0 and amount < 0:
                    raise ProcessedDataError(
                        f"{filename}[{origin},{destination}]: tariff cannot be negative."
                    )
            if demand.demand_teu_per_week > 0 and tariff.amount_million_idr_per_teu is None:
                raise ProcessedDataError(
                    f"{filename}[{origin},{destination}]: positive demand has no numeric tariff."
                )
            records.append(tariff)
    return tuple(records)


def _load_ports(rows: list[dict[str, str]]) -> tuple[PortInfo, ...]:
    filename = "port_master_clean.csv"
    required = (
        "port_code",
        "port_name",
        "port_class",
        "is_3tp",
        "productivity_teu_per_hour",
        "handling_cost_million_idr_per_teu_per_move",
        "transshipment_allowed",
        "transshipment_capacity_teu_per_week",
        "transshipment_capacity_source_status",
        "port_call_cost_factor",
        "minimum_calls_per_week",
    )
    _require_columns(rows, required, filename)
    codes = tuple(row["port_code"].strip() for row in rows)
    _check_port_order(codes, filename)
    ports: list[PortInfo] = []
    for row in rows:
        code = row["port_code"].strip()
        context = f"{filename}[{code}]"
        capacity_text = row["transshipment_capacity_teu_per_week"].strip()
        capacity_status = row["transshipment_capacity_source_status"].strip()
        capacity = (
            None
            if not capacity_text
            else _number(capacity_text, f"{context}.transshipment_capacity_teu_per_week")
        )
        if (capacity is None) != (capacity_status != "numeric_source"):
            raise ProcessedDataError(
                f"{context}: transshipment capacity value conflicts with its source status."
            )
        ports.append(
            PortInfo(
                port_code=code,
                name=row["port_name"].strip(),
                port_class=row["port_class"].strip(),
                is_3tp=_boolean(row["is_3tp"], f"{context}.is_3tp"),
                productivity_teu_per_hour=_number(
                    row["productivity_teu_per_hour"], f"{context}.productivity_teu_per_hour"
                ),
                handling_cost_million_idr_per_teu_per_move=_number(
                    row["handling_cost_million_idr_per_teu_per_move"],
                    f"{context}.handling_cost_million_idr_per_teu_per_move",
                ),
                transshipment_allowed=_boolean(
                    row["transshipment_allowed"], f"{context}.transshipment_allowed"
                ),
                transshipment_capacity_teu_per_week=capacity,
                transshipment_capacity_source_status=capacity_status,
                port_call_cost_factor=_number(
                    row["port_call_cost_factor"], f"{context}.port_call_cost_factor"
                ),
                minimum_calls_per_week=_number(
                    row["minimum_calls_per_week"], f"{context}.minimum_calls_per_week"
                ),
            )
        )
    return tuple(ports)


def _load_handling_times(
    rows: list[dict[str, str]],
) -> tuple[PortHandlingTime, ...]:
    filename = "port_handling_time_clean.csv"
    _require_columns(rows, ("vessel_type", *PORT_CODES), filename)
    vessel_types = tuple(row["vessel_type"].strip() for row in rows)
    if len(set(vessel_types)) != len(vessel_types) or set(vessel_types) != {"S", "M", "L"}:
        raise ProcessedDataError(
            f"{filename}: expected one row for each vessel class S, M, and L."
        )
    records: list[PortHandlingTime] = []
    for row in rows:
        vessel_type = row["vessel_type"].strip()
        for port_code in PORT_CODES:
            value = row[port_code].strip()
            context = f"{filename}[{vessel_type},{port_code}]"
            if value == "NOT_ALLOWED":
                if (vessel_type, port_code) != ("L", "TRB"):
                    raise ProcessedDataError(
                        f"{context}: unexpected NOT_ALLOWED combination."
                    )
                records.append(
                    PortHandlingTime(vessel_type, port_code, None, HandlingStatus.NOT_ALLOWED)
                )
            else:
                if (vessel_type, port_code) == ("L", "TRB"):
                    raise ProcessedDataError(
                        f"{context}: L/TRB must retain its NOT_ALLOWED status."
                    )
                records.append(
                    PortHandlingTime(
                        vessel_type,
                        port_code,
                        _number(value, context),
                        HandlingStatus.ALLOWED,
                    )
                )
    return tuple(records)


def _load_vessels(rows: list[dict[str, str]]) -> tuple[VesselSpecification, ...]:
    filename = "vessel_specification_clean.csv"
    required = (
        "vessel_type",
        "vessel_label",
        "capacity_teu",
        "maximum_speed_kn",
        "speed_kn",
        "sea_fuel_ton_per_day",
        "berth_fuel_ton_per_day",
    )
    _require_columns(rows, required, filename)
    specifications = tuple(
        VesselSpecification(
            vessel_type=row["vessel_type"].strip(),
            vessel_label=row["vessel_label"].strip(),
            capacity_teu=_number(row["capacity_teu"], f"{filename}.capacity_teu"),
            maximum_speed_kn=_number(row["maximum_speed_kn"], f"{filename}.maximum_speed_kn"),
            speed_kn=_number(row["speed_kn"], f"{filename}.speed_kn"),
            sea_fuel_ton_per_day=_number(
                row["sea_fuel_ton_per_day"], f"{filename}.sea_fuel_ton_per_day"
            ),
            berth_fuel_ton_per_day=_number(
                row["berth_fuel_ton_per_day"], f"{filename}.berth_fuel_ton_per_day"
            ),
        )
        for row in rows
    )
    keys = [(item.vessel_type, item.speed_kn) for item in specifications]
    if len(specifications) != 9 or len(set(keys)) != len(keys):
        raise ProcessedDataError(
            f"{filename}: expected 9 unique vessel-type/speed records."
        )
    if {item.vessel_type for item in specifications} != {"S", "M", "L"}:
        raise ProcessedDataError(f"{filename}: expected vessel classes S, M, and L.")
    return specifications


def _load_fleet_costs(rows: list[dict[str, str]]) -> tuple[FleetCost, ...]:
    filename = "fleet_cost_clean.csv"
    required = (
        "vessel_type",
        "owned_fixed_cost_million_idr_per_day",
        "charter_cost_million_idr_per_day",
        "owned_fleet_count",
        "maximum_charter_count",
        "base_port_call_cost_million_idr",
    )
    _require_columns(rows, required, filename)
    records = tuple(
        FleetCost(
            vessel_type=row["vessel_type"].strip(),
            owned_fixed_cost_million_idr_per_day=_number(
                row["owned_fixed_cost_million_idr_per_day"],
                f"{filename}.owned_fixed_cost_million_idr_per_day",
            ),
            charter_cost_million_idr_per_day=_number(
                row["charter_cost_million_idr_per_day"],
                f"{filename}.charter_cost_million_idr_per_day",
            ),
            owned_fleet_count=_integer(
                row["owned_fleet_count"], f"{filename}.owned_fleet_count"
            ),
            maximum_charter_count=_integer(
                row["maximum_charter_count"], f"{filename}.maximum_charter_count"
            ),
            base_port_call_cost_million_idr=_number(
                row["base_port_call_cost_million_idr"],
                f"{filename}.base_port_call_cost_million_idr",
            ),
        )
        for row in rows
    )
    if {record.vessel_type for record in records} != {"S", "M", "L"} or len(records) != 3:
        raise ProcessedDataError(f"{filename}: expected one row for each vessel class S, M, and L.")
    return records


def _load_candidate_routes(payload: Any) -> tuple[RouteDefinition, ...]:
    filename = "candidate_routes_clean.json"
    if not isinstance(payload, list):
        raise ProcessedDataError(f"{filename}: expected a JSON list.")
    records: list[RouteDefinition] = []
    known_ports = set(PORT_CODES)
    for index, row in enumerate(payload):
        context = f"{filename}[{index}]"
        if not isinstance(row, dict):
            raise ProcessedDataError(f"{context}: expected a JSON object.")
        required = (
            "route_code",
            "route_name",
            "departure_order",
            "visit_sequence_before_return",
            "return_to_origin",
            "full_round_trip_sequence",
            "source_departure_text",
            "source_visit_text",
        )
        missing = set(required) - set(row)
        if missing:
            raise ProcessedDataError(f"{context}: missing fields {sorted(missing)!r}.")
        departure = tuple(row["departure_order"])
        visit = tuple(row["visit_sequence_before_return"])
        full = tuple(row["full_round_trip_sequence"])
        return_to_origin = row["return_to_origin"]
        for name, sequence in (
            ("departure_order", departure),
            ("visit_sequence_before_return", visit),
            ("full_round_trip_sequence", full),
        ):
            unknown = set(sequence) - known_ports
            if not sequence or unknown:
                raise ProcessedDataError(f"{context}.{name}: invalid sequence/ports {unknown!r}.")
        if not departure or not visit or return_to_origin not in known_ports:
            raise ProcessedDataError(f"{context}: route has an empty or unknown endpoint.")
        if visit[0] != departure[0] or full != visit + (return_to_origin,):
            raise ProcessedDataError(
                f"{context}: route sequence does not agree with its departure and return fields."
            )
        records.append(
            RouteDefinition(
                route_code=str(row["route_code"]),
                route_name=str(row["route_name"]),
                departure_order=departure,
                visit_sequence_before_return=visit,
                return_to_origin=return_to_origin,
                full_round_trip_sequence=full,
                source_departure_text=str(row["source_departure_text"]),
                source_visit_text=str(row["source_visit_text"]),
            )
        )
    codes = tuple(record.route_code for record in records)
    if len(records) != 8 or codes != tuple(f"R{number}" for number in range(1, 9)):
        raise ProcessedDataError(f"{filename}: expected candidate routes R1 through R8 in order.")
    return tuple(records)


def _load_baseline_routes(rows: list[dict[str, str]]) -> tuple[BaselineRouteConfiguration, ...]:
    filename = "baseline_routes_clean.csv"
    required = (
        "route_code",
        "port_sequence_json",
        "vessel_type",
        "capacity_teu",
        "speed_kn",
        "frequency_round_trips_per_week",
        "round_trip_days",
        "vessels_required",
        "one_way_transit_days",
    )
    _require_columns(rows, required, filename)
    records: list[BaselineRouteConfiguration] = []
    for row in rows:
        code = row["route_code"].strip()
        try:
            sequence_data = json.loads(row["port_sequence_json"])
        except json.JSONDecodeError as error:
            raise ProcessedDataError(
                f"{filename}[{code}].port_sequence_json: invalid JSON: {error}"
            ) from error
        if not isinstance(sequence_data, list) or not sequence_data:
            raise ProcessedDataError(f"{filename}[{code}]: port sequence must be a non-empty list.")
        sequence = tuple(sequence_data)
        unknown = set(sequence) - set(PORT_CODES)
        if unknown:
            raise ProcessedDataError(f"{filename}[{code}]: unknown ports {sorted(unknown)!r}.")
        records.append(
            BaselineRouteConfiguration(
                route_code=code,
                port_sequence=sequence,
                vessel_type=row["vessel_type"].strip(),
                capacity_teu=_number(row["capacity_teu"], f"{filename}[{code}].capacity_teu"),
                speed_kn=_number(row["speed_kn"], f"{filename}[{code}].speed_kn"),
                frequency_round_trips_per_week=_integer(
                    row["frequency_round_trips_per_week"],
                    f"{filename}[{code}].frequency_round_trips_per_week",
                ),
                round_trip_days=_number(
                    row["round_trip_days"], f"{filename}[{code}].round_trip_days"
                ),
                vessels_required=_integer(
                    row["vessels_required"], f"{filename}[{code}].vessels_required"
                ),
                one_way_transit_days=_number(
                    row["one_way_transit_days"], f"{filename}[{code}].one_way_transit_days"
                ),
            )
        )
    if tuple(item.route_code for item in records) != ("R1", "R7"):
        raise ProcessedDataError(f"{filename}: expected baseline routes R1 and R7 in order.")
    return tuple(records)


def _load_financial_parameters(payload: Any) -> FinancialParameters:
    filename = "financial_parameters_clean.json"
    if not isinstance(payload, dict) or not isinstance(payload.get("parameters"), dict):
        raise ProcessedDataError(f"{filename}: expected an object with a parameters object.")
    raw_parameters = payload["parameters"]
    missing = set(FINANCIAL_PARAMETER_NAMES) - set(raw_parameters)
    if missing:
        raise ProcessedDataError(
            f"{filename}: missing parameter(s): {', '.join(sorted(missing))}."
        )
    parameters: dict[str, FinancialParameter] = {}
    for name in FINANCIAL_PARAMETER_NAMES:
        item = raw_parameters[name]
        context = f"{filename}.parameters.{name}"
        if not isinstance(item, dict):
            raise ProcessedDataError(f"{context}: expected an object.")
        required = (
            "raw_workbook_value",
            "normalized_value",
            "unit",
            "source",
            "normalization_note",
        )
        absent = set(required) - set(item)
        if absent:
            raise ProcessedDataError(f"{context}: missing fields {sorted(absent)!r}.")
        parameters[name] = FinancialParameter(
            raw_workbook_value=_number(item["raw_workbook_value"], f"{context}.raw_workbook_value"),
            normalized_value=_number(item["normalized_value"], f"{context}.normalized_value"),
            unit=str(item["unit"]),
            source=str(item["source"]),
            normalization_note=str(item["normalization_note"]),
        )
        if not parameters[name].source.strip() or not parameters[name].unit.strip():
            raise ProcessedDataError(f"{context}: unit and source must not be empty.")

    if parameters["distance_conversion_km_per_nm"].normalized_value != KM_PER_NM:
        raise ProcessedDataError(
            f"{filename}: normalized distance conversion must be {KM_PER_NM} km/nm."
        )
    if parameters["co2_emission_factor"].normalized_value != CO2_TONS_PER_FUEL_TON:
        raise ProcessedDataError(
            f"{filename}: normalized CO2 factor must be {CO2_TONS_PER_FUEL_TON} ton CO2/ton fuel."
        )
    if parameters["operating_weeks_per_year"].normalized_value != WEEKS_PER_YEAR:
        raise ProcessedDataError(f"{filename}: operating weeks/year must equal {WEEKS_PER_YEAR}.")
    if parameters["operating_days_per_year"].normalized_value != DAYS_PER_YEAR:
        raise ProcessedDataError(f"{filename}: operating days/year must equal {DAYS_PER_YEAR}.")
    utilization = parameters["maximum_slot_utilization"].normalized_value
    if not 0 <= utilization <= 100:
        raise ProcessedDataError(f"{filename}: maximum slot utilization must be in [0, 100]%.")

    return FinancialParameters(**parameters)


def _load_provenance(payload: Any) -> tuple[OperationalProvenanceRecord, ...]:
    filename = "operational_parameter_provenance.json"
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
        raise ProcessedDataError(f"{filename}: expected an object containing a records list.")
    required = (
        "parameter_name",
        "entity",
        "source_value",
        "normalized_value",
        "unit",
        "source_file",
        "worksheet",
        "source_cell",
        "normalization_note",
    )
    records: list[OperationalProvenanceRecord] = []
    for index, row in enumerate(payload["records"]):
        context = f"{filename}.records[{index}]"
        if not isinstance(row, dict):
            raise ProcessedDataError(f"{context}: expected a JSON object.")
        missing = set(required) - set(row)
        if missing:
            raise ProcessedDataError(f"{context}: missing fields {sorted(missing)!r}.")
        records.append(
            OperationalProvenanceRecord(
                parameter_name=str(row["parameter_name"]),
                entity=str(row["entity"]),
                source_value=row["source_value"],
                normalized_value=row["normalized_value"],
                unit=str(row["unit"]),
                source_file=str(row["source_file"]),
                worksheet=str(row["worksheet"]),
                source_cell=str(row["source_cell"]),
                normalization_note=str(row["normalization_note"]),
            )
        )
    expected_count = payload.get("record_count")
    if expected_count != len(records):
        raise ProcessedDataError(
            f"{filename}: record_count={expected_count!r}, but found {len(records)} records."
        )
    return tuple(records)


def _load_quality_report(payload: Any) -> tuple[tuple[SourceHash, ...], tuple[str, ...]]:
    filename = "data_quality_report.json"
    if not isinstance(payload, dict):
        raise ProcessedDataError(f"{filename}: expected a JSON object.")
    report_errors = payload.get("errors", [])
    if report_errors:
        raise ProcessedDataError(f"{filename}: report contains errors: {report_errors!r}.")
    hashes = payload.get("source_files_sha256")
    if not isinstance(hashes, dict) or not hashes:
        raise ProcessedDataError(f"{filename}: source_files_sha256 is missing or empty.")
    source_hashes: list[SourceHash] = []
    for source, digest in hashes.items():
        if not isinstance(digest, str) or len(digest) != 64:
            raise ProcessedDataError(f"{filename}: invalid SHA-256 digest for {source!r}.")
        try:
            int(digest, 16)
        except ValueError as error:
            raise ProcessedDataError(
                f"{filename}: non-hexadecimal SHA-256 digest for {source!r}."
            ) from error
        source_hashes.append(SourceHash(str(source), digest))
    warnings = payload.get("warnings", [])
    if not isinstance(warnings, list):
        raise ProcessedDataError(f"{filename}: warnings must be a list.")
    return tuple(source_hashes), tuple(str(warning) for warning in warnings)


def load_processed_data(
    processed_dir: str | Path | None = None,
) -> CalculationInputSnapshot:
    """Read the complete processed input snapshot without consulting raw workbooks."""
    directory = (
        Path(processed_dir)
        if processed_dir is not None
        else Path(__file__).resolve().parents[2] / "data" / "processed"
    )
    _require_files(directory)

    demand_matrix = _read_csv(directory, "demand_matrix_clean.csv")
    demand_status = _read_csv(directory, "demand_matrix_status.csv")
    distance_rows = _read_csv(directory, "distance_matrix_clean.csv")
    tariff_rows = _read_csv(directory, "freight_tariff_clean.csv")
    port_rows = _read_csv(directory, "port_master_clean.csv")
    handling_rows = _read_csv(directory, "port_handling_time_clean.csv")
    vessel_rows = _read_csv(directory, "vessel_specification_clean.csv")
    fleet_rows = _read_csv(directory, "fleet_cost_clean.csv")
    candidate_payload = _read_json(directory, "candidate_routes_clean.json")
    baseline_rows = _read_csv(directory, "baseline_routes_clean.csv")
    financial_payload = _read_json(directory, "financial_parameters_clean.json")
    provenance_payload = _read_json(directory, "operational_parameter_provenance.json")
    quality_report = _read_json(directory, "data_quality_report.json")

    demand_records = _load_demand(demand_matrix, demand_status)
    demand_origins = tuple(row["Origin"].strip() for row in demand_matrix)
    distance_origins, distance_values = _read_matrix(
        distance_rows, "distance_matrix_clean.csv", "From/To"
    )
    if distance_origins != demand_origins:
        raise ProcessedDataError("Distance matrix port order differs from the demand matrix.")
    for index, origin in enumerate(distance_origins):
        if distance_values[index][index] != 0:
            raise ProcessedDataError(
                f"distance_matrix_clean.csv[{origin},{origin}]: diagonal must be zero."
            )
        for column, destination in enumerate(distance_origins):
            if not math.isclose(
                distance_values[index][column],
                distance_values[column][index],
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                raise ProcessedDataError(
                    f"distance_matrix_clean.csv: asymmetric values for "
                    f"{origin}/{destination}."
                )
    distance_matrix = DistanceMatrix(
        distance_origins,
        tuple(tuple(value for value in row) for row in distance_values),
    )

    tariffs = _load_tariffs(tariff_rows, demand_origins, demand_records)
    ports = _load_ports(port_rows)
    handling_times = _load_handling_times(handling_rows)
    vessels = _load_vessels(vessel_rows)
    fleet_costs = _load_fleet_costs(fleet_rows)
    candidate_routes = _load_candidate_routes(candidate_payload)
    baseline_routes = _load_baseline_routes(baseline_rows)
    financial_parameters = _load_financial_parameters(financial_payload)
    provenance = _load_provenance(provenance_payload)
    source_hashes, warnings = _load_quality_report(quality_report)

    if sum(record.demand_teu_per_week for record in demand_records) != 828:
        raise ProcessedDataError("Demand matrix total differs from the validated 828 TEU/week.")
    row_totals = {
        origin: sum(
            record.demand_teu_per_week
            for record in demand_records
            if record.origin == origin
        )
        for origin in PORT_CODES
    }
    column_totals = {
        destination: sum(
            record.demand_teu_per_week
            for record in demand_records
            if record.destination == destination
        )
        for destination in PORT_CODES
    }
    if sum(row_totals.values()) != sum(column_totals.values()):
        raise ProcessedDataError("Demand row and column totals do not reconcile.")

    report_datasets = quality_report.get("datasets", {})
    demand_report = report_datasets.get("demand_matrix_clean.csv", {})
    if demand_report.get("total_teu_per_week") != 828:
        raise ProcessedDataError(
            "data_quality_report.json: reported demand total is not 828 TEU/week."
        )
    if len(ports) != 9 or len(tariffs) != 81 or len(demand_records) != 81:
        raise ProcessedDataError("Expected 9 ports and 81 demand/tariff OD records.")

    utilization_percent = financial_parameters.maximum_slot_utilization.normalized_value
    configuration = OperationalConfiguration(
        maximum_slot_utilization_fraction=utilization_percent / 100.0,
        operating_weeks_per_year=int(
            financial_parameters.operating_weeks_per_year.normalized_value
        ),
        operating_days_per_year=int(
            financial_parameters.operating_days_per_year.normalized_value
        ),
    )

    return CalculationInputSnapshot(
        demand_records=demand_records,
        tariff_records=tariffs,
        ports=ports,
        port_handling_times=handling_times,
        distance_matrix=distance_matrix,
        vessel_specifications=vessels,
        fleet_costs=fleet_costs,
        candidate_routes=candidate_routes,
        baseline_routes=baseline_routes,
        financial_parameters=financial_parameters,
        operational_configuration=configuration,
        operational_provenance=provenance,
        source_hashes=source_hashes,
        data_quality_warnings=warnings,
        data_quality_report=quality_report,
    )


def load_processed_snapshot(
    processed_dir: str | Path | None = None,
) -> CalculationInputSnapshot:
    """Alias emphasizing that the return value is one consistent input snapshot."""
    return load_processed_data(processed_dir)
