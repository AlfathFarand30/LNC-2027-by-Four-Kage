"""Normalize official KPNB workbooks into auditable CSV and JSON datasets."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable

from openpyxl.utils import get_column_letter

from .loader import read_sheet, workbook_worksheet_names
from .validator import (
    EN_DASH,
    NOT_ALLOWED,
    PORT_CODES,
    UNDEFINED_TARIFF,
    DataValidationError,
    assert_close,
    compute_r1_reference,
    validate_port_codes,
)


WORKBOOKS = {
    "demand_matrix.xlsx": ["Demand_OD"],
    "distance_matrix.xlsx": ["Distance_NM"],
    "financial_data.xlsx": [
        "Freight_Tariff",
        "Financial_Environmental_Paramet",
        "Baseline_KPI",
        "Baseline_Port_Performance",
        "KPI_Targets",
    ],
    "port_data.xlsx": ["Port_Master", "Port_Handling_Time"],
    "route_data.xlsx": ["Candidate_Routes", "Baseline_Routes"],
    "vessel_data.xlsx": ["Vessel_Specification", "Fleet_Cost"],
}
PDF_SOURCE = "study_case/STUDYCASE LNC 2027.pdf"
PDF_PARAMETER_SOURCE = f"{PDF_SOURCE}, Table D.8, physical page 17 (printed page 16)"


def _number(value: Any, context: str) -> int | float:
    """Convert numeric cells and strict decimal-point strings, rejecting guesses."""
    if isinstance(value, bool):
        raise DataValidationError(f"{context}: boolean is not a numeric parameter")
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise DataValidationError(f"{context}: non-finite numeric value {value!r}")
        return value
    if not isinstance(value, str) or not re.fullmatch(
        r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", value.strip()
    ):
        raise DataValidationError(f"{context}: expected number, received {value!r}")
    try:
        parsed = Decimal(value.strip())
    except InvalidOperation as error:
        raise DataValidationError(f"{context}: invalid number {value!r}") from error
    if not parsed.is_finite():
        raise DataValidationError(f"{context}: non-finite number {value!r}")
    return int(parsed) if parsed == parsed.to_integral_value() else float(parsed)


def _write_csv(path: Path, headers: list[str], rows: Iterable[Iterable[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(headers)
        writer.writerows(rows)


def _write_dict_csv(path: Path, headers: list[str], records: list[dict[str, Any]]) -> None:
    _write_csv(path, headers, ([record.get(key) for key in headers] for record in records))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _matrix(rows: list[list[Any]], label: str) -> tuple[list[str], list[list[Any]]]:
    if len(rows) < 2 or len(rows[0]) < 2:
        raise DataValidationError(f"{label}: expected a matrix with headers")
    columns = [str(value).strip() for value in rows[0][1:]]
    row_codes = [str(row[0]).strip() for row in rows[1:]]
    if columns != row_codes:
        raise DataValidationError(f"{label}: row/column port codes do not match")
    if any(len(row) != len(columns) + 1 for row in rows[1:]):
        raise DataValidationError(f"{label}: inconsistent row widths")
    return columns, [row[1:] for row in rows[1:]]


def _normalize_demand(raw_dir: Path, output_dir: Path) -> dict[str, Any]:
    rows = read_sheet(raw_dir / "demand_matrix.xlsx", "Demand_OD")
    if rows[0][0] != "Asal/Tujuan" or rows[0][-1] != "Total Keluar":
        raise DataValidationError("Demand_OD: unexpected header layout")
    ports = [str(value).strip() for value in rows[0][1:-1]]
    validate_port_codes(ports, "Demand_OD")
    if len(rows) != len(ports) + 2:
        raise DataValidationError("Demand_OD: expected nine port rows and one total row")

    demand: list[list[int | float]] = []
    statuses: list[list[Any]] = []
    row_totals: dict[str, int | float] = {}
    numeric_count = 0
    dash_count = 0
    for row_index, origin in enumerate(ports, start=1):
        source_row = rows[row_index]
        if str(source_row[0]).strip() != origin:
            raise DataValidationError(f"Demand_OD row code mismatch at {origin}")
        clean_row: list[int | float] = []
        for destination, source_value in zip(ports, source_row[1:-1]):
            if source_value == EN_DASH:
                clean_value = 0
                status = "no_demand_dash"
                dash_count += 1
            else:
                clean_value = _number(source_value, f"Demand_OD {origin}->{destination}")
                status = "numeric_source_zero" if clean_value == 0 else "numeric_source"
                numeric_count += 1
            clean_row.append(clean_value)
            statuses.append([origin, destination, status, source_value])
        row_total = sum(clean_row)
        assert_close(
            row_total,
            float(_number(source_row[-1], f"Demand_OD total {origin}")),
            f"Demand_OD row {origin}",
        )
        row_totals[origin] = row_total
        demand.append(clean_row)

    total_row = rows[-1]
    if str(total_row[0]).strip() != "Total Masuk":
        raise DataValidationError("Demand_OD: missing Total Masuk row")
    column_totals = {
        port: sum(demand[i][j] for i in range(len(ports)))
        for j, port in enumerate(ports)
    }
    for j, port in enumerate(ports, start=1):
        assert_close(
            column_totals[port],
            float(_number(total_row[j], f"Demand_OD total {port}")),
            f"Demand_OD column {port}",
        )
    grand_total = sum(row_totals.values())
    assert_close(
        grand_total,
        float(_number(total_row[-1], "Demand_OD grand total")),
        "Demand_OD grand total",
    )
    assert_close(grand_total, 828.0, "Demand_OD expected total")

    _write_csv(
        output_dir / "demand_matrix_clean.csv",
        ["Origin", *ports],
        ([port, *values] for port, values in zip(ports, demand)),
    )
    _write_csv(
        output_dir / "demand_matrix_status.csv",
        ["origin", "destination", "normalization_status", "source_value"],
        statuses,
    )
    return {
        "rows": len(ports),
        "columns": len(ports) + 1,
        "ports": ports,
        "total_teu_per_week": grand_total,
        "row_totals": row_totals,
        "column_totals": column_totals,
        "numeric_source_cells": numeric_count,
        "no_demand_dash_cells": dash_count,
    }


def _normalize_distance(raw_dir: Path, output_dir: Path) -> dict[str, Any]:
    ports, source_matrix = _matrix(
        read_sheet(raw_dir / "distance_matrix.xlsx", "Distance_NM"),
        "Distance_NM",
    )
    validate_port_codes(ports, "Distance_NM")
    matrix = [
        [_number(value, f"Distance_NM {ports[i]}->{ports[j]}") for j, value in enumerate(row)]
        for i, row in enumerate(source_matrix)
    ]
    for i, origin in enumerate(ports):
        assert_close(matrix[i][i], 0, f"Distance diagonal {origin}")
        for j, destination in enumerate(ports):
            assert_close(
                matrix[i][j],
                float(matrix[j][i]),
                f"Distance symmetry {origin}->{destination}",
            )
    _write_csv(
        output_dir / "distance_matrix_clean.csv",
        ["From/To", *ports],
        ([port, *values] for port, values in zip(ports, matrix)),
    )
    return {"rows": 9, "columns": 10, "ports": ports, "unit": "nm"}


def _normalize_tariff(raw_dir: Path, output_dir: Path) -> dict[str, Any]:
    ports, source_matrix = _matrix(
        read_sheet(raw_dir / "financial_data.xlsx", "Freight_Tariff"),
        "Freight_Tariff",
    )
    validate_port_codes(ports, "Freight_Tariff")
    matrix: list[list[Any]] = []
    numeric_count = 0
    undefined_count = 0
    for i, row in enumerate(source_matrix):
        clean_row: list[Any] = []
        for j, value in enumerate(row):
            if value == EN_DASH:
                clean_row.append(UNDEFINED_TARIFF)
                undefined_count += 1
            else:
                clean_row.append(_number(value, f"Tariff {ports[i]}->{ports[j]}"))
                numeric_count += 1
        matrix.append(clean_row)
    if numeric_count + undefined_count != 81:
        raise DataValidationError("Freight_Tariff: not all 81 OD cells were classified")
    _write_csv(
        output_dir / "freight_tariff_clean.csv",
        ["Origin/Destination", *ports],
        ([port, *values] for port, values in zip(ports, matrix)),
    )
    return {
        "rows": 9,
        "columns": 10,
        "od_cells": 81,
        "numeric_cells": numeric_count,
        "undefined_cells": undefined_count,
        "unit": "Rp juta/TEU",
    }


def _normalize_ports(raw_dir: Path, output_dir: Path) -> dict[str, Any]:
    rows = read_sheet(raw_dir / "port_data.xlsx", "Port_Master")
    expected_header = [
        "Kode",
        "Nama",
        "Kelas",
        "3TP",
        "Produktivitas (TEU/jam)",
        "Biaya Bongkar Muat (Rp juta/TEU/gerakan)",
        "Boleh Pindah Muatan",
        "Batas Lahan Pemindahan (TEU/minggu)",
        "Faktor Biaya Singgah",
        "Singgah Minimum (kali/minggu)",
    ]
    if rows[0] != expected_header or len(rows) != 10:
        raise DataValidationError("Port_Master: unexpected headers or number of rows")
    records: list[dict[str, Any]] = []
    for row in rows[1:]:
        code = str(row[0]).strip()
        if code not in PORT_CODES:
            raise DataValidationError(f"Port_Master: unknown port code {code!r}")
        is_3tp = str(row[3]).strip().lower()
        transshipment = str(row[6]).strip().lower()
        if is_3tp not in {"ya", "tidak"} or transshipment not in {"ya", "tidak"}:
            raise DataValidationError(f"Port_Master: invalid boolean field at {code}")
        capacity = None if row[7] == EN_DASH else _number(row[7], f"{code} yard capacity")
        records.append(
            {
                "port_code": code,
                "port_name": row[1],
                "port_class": row[2],
                "is_3tp": is_3tp == "ya",
                "productivity_teu_per_hour": _number(row[4], f"{code} productivity"),
                "handling_cost_million_idr_per_teu_per_move": _number(
                    row[5], f"{code} handling cost"
                ),
                "transshipment_allowed": transshipment == "ya",
                "transshipment_capacity_teu_per_week": capacity,
                "transshipment_capacity_source_status": (
                    "not_applicable_dash" if capacity is None else "numeric_source"
                ),
                "port_call_cost_factor": _number(row[8], f"{code} call factor"),
                "minimum_calls_per_week": _number(row[9], f"{code} minimum calls"),
            }
        )
    validate_port_codes([record["port_code"] for record in records], "Port_Master")
    _write_dict_csv(
        output_dir / "port_master_clean.csv",
        list(records[0]),
        records,
    )

    handling = read_sheet(raw_dir / "port_data.xlsx", "Port_Handling_Time")
    handling_ports = [str(value).strip() for value in handling[0][1:]]
    validate_port_codes(handling_ports, "Port_Handling_Time")
    if [row[0] for row in handling[1:]] != ["S", "M", "L"]:
        raise DataValidationError("Port_Handling_Time: expected rows S, M, L")
    clean_handling = []
    for row in handling[1:]:
        vessel = str(row[0]).strip()
        values = []
        for port, value in zip(handling_ports, row[1:]):
            if value == EN_DASH:
                if vessel != "L" or port != "TRB":
                    raise DataValidationError(f"Unexpected unavailable time for {vessel}/{port}")
                values.append(NOT_ALLOWED)
            else:
                values.append(_number(value, f"Handling time {vessel}/{port}"))
        clean_handling.append([vessel, *values])
    _write_csv(
        output_dir / "port_handling_time_clean.csv",
        ["vessel_type", *handling_ports],
        clean_handling,
    )
    return {
        "port_master": {
            "rows": len(records),
            "columns": len(records[0]),
            "ports": [record["port_code"] for record in records],
        },
        "port_handling_time": {
            "rows": len(clean_handling),
            "columns": len(handling_ports) + 1,
            "unavailable_combination": "L/TRB",
        },
    }


def _slash_values(value: Any, context: str) -> list[int | float]:
    if not isinstance(value, str):
        raise DataValidationError(f"{context}: expected slash-separated string")
    parts = [part.strip() for part in value.split("/")]
    if not parts or any(not part for part in parts):
        raise DataValidationError(f"{context}: malformed values {value!r}")
    return [_number(part, context) for part in parts]


def _normalize_vessels(raw_dir: Path, output_dir: Path) -> dict[str, Any]:
    rows = read_sheet(raw_dir / "vessel_data.xlsx", "Vessel_Specification")
    records = []
    for row in rows[1:]:
        label = str(row[0]).strip()
        vessel = label.split(" ", 1)[0]
        speeds = _slash_values(row[3], f"{vessel} speed options")
        fuel_options = _slash_values(row[4], f"{vessel} sea fuel options")
        if len(speeds) != len(fuel_options):
            raise DataValidationError(f"{vessel}: speed/fuel option counts differ")
        for speed, fuel in zip(speeds, fuel_options):
            records.append(
                {
                    "vessel_type": vessel,
                    "vessel_label": label,
                    "capacity_teu": _number(row[1], f"{vessel} capacity"),
                    "maximum_speed_kn": _number(row[2], f"{vessel} maximum speed"),
                    "speed_kn": speed,
                    "sea_fuel_ton_per_day": fuel,
                    "berth_fuel_ton_per_day": _number(row[5], f"{vessel} berth fuel"),
                }
            )
    if {record["vessel_type"] for record in records} != {"S", "M", "L"}:
        raise DataValidationError("Vessel_Specification must contain S, M, and L")
    _write_dict_csv(
        output_dir / "vessel_specification_clean.csv",
        list(records[0]),
        records,
    )

    fleet_rows = read_sheet(raw_dir / "vessel_data.xlsx", "Fleet_Cost")
    fleet = []
    for row in fleet_rows[1:]:
        vessel = str(row[0]).split(" ", 1)[0].strip()
        fleet.append(
            {
                "vessel_type": vessel,
                "owned_fixed_cost_million_idr_per_day": _number(row[1], f"{vessel} owned cost"),
                "charter_cost_million_idr_per_day": _number(row[2], f"{vessel} charter cost"),
                "owned_fleet_count": _number(row[3], f"{vessel} owned count"),
                "maximum_charter_count": _number(row[4], f"{vessel} charter limit"),
                "base_port_call_cost_million_idr": _number(row[5], f"{vessel} call cost"),
            }
        )
    if {record["vessel_type"] for record in fleet} != {"S", "M", "L"}:
        raise DataValidationError("Fleet_Cost must contain S, M, and L")
    _write_dict_csv(output_dir / "fleet_cost_clean.csv", list(fleet[0]), fleet)
    return {
        "vessel_specification": {"rows": len(records), "columns": len(records[0])},
        "fleet_cost": {"rows": len(fleet), "columns": len(fleet[0])},
        "records": records,
    }


def _parse_route_sequence(value: Any, context: str) -> list[str]:
    if not isinstance(value, str):
        raise DataValidationError(f"{context}: expected route sequence text")
    sequence = [item.strip() for item in value.split(EN_DASH)]
    if not sequence or any(not code for code in sequence):
        raise DataValidationError(f"{context}: malformed route sequence {value!r}")
    unknown = [code for code in sequence if code not in PORT_CODES]
    if unknown:
        raise DataValidationError(f"{context}: unknown port codes {unknown}")
    return sequence


def _normalize_routes(raw_dir: Path, output_dir: Path) -> dict[str, Any]:
    rows = read_sheet(raw_dir / "route_data.xlsx", "Candidate_Routes")
    candidates = []
    for row in rows[1:]:
        route = str(row[0]).strip()
        departure = _parse_route_sequence(row[2], f"{route} departure")
        marker = re.search(r"\(kembali ke\s+([A-Z]{3})\)\s*$", str(row[3]))
        if marker is None:
            raise DataValidationError(f"{route}: return-to-origin marker not found")
        visit_text = str(row[3])[: marker.start()]
        visit_text = re.sub(r"\s*\u2013\s*$", "", visit_text).strip()
        visits = _parse_route_sequence(visit_text, f"{route} visits")
        return_port = marker.group(1)
        if return_port not in PORT_CODES:
            raise DataValidationError(f"{route}: unknown return port {return_port}")
        if visits[: len(departure)] != departure:
            raise DataValidationError(f"{route}: visit sequence does not start with departure")
        candidates.append(
            {
                "route_code": route,
                "route_name": row[1],
                "departure_order": departure,
                "visit_sequence_before_return": visits,
                "return_to_origin": return_port,
                "full_round_trip_sequence": [*visits, return_port],
                "source_departure_text": row[2],
                "source_visit_text": row[3],
            }
        )
    if [route["route_code"] for route in candidates] != [f"R{i}" for i in range(1, 9)]:
        raise DataValidationError("Candidate_Routes must contain R1 through R8 in order")
    _write_json(output_dir / "candidate_routes_clean.json", candidates)

    baseline_rows = read_sheet(raw_dir / "route_data.xlsx", "Baseline_Routes")
    baseline = []
    for row in baseline_rows[1:]:
        route = str(row[0]).strip()
        vessel = re.fullmatch(r"\s*([SML])\s*\((\d+)\s*TEU\)\s*", str(row[2]))
        frequency = re.fullmatch(
            r"\s*(\d+)\s*x\s*/\s*Minggu\s*", str(row[4]), re.IGNORECASE
        )
        if vessel is None or frequency is None:
            raise DataValidationError(f"{route}: malformed baseline vessel or frequency")
        baseline.append(
            {
                "route_code": route,
                "port_sequence_json": json.dumps(
                    _parse_route_sequence(row[1], f"{route} baseline sequence"),
                    ensure_ascii=False,
                ),
                "vessel_type": vessel.group(1),
                "capacity_teu": int(vessel.group(2)),
                "speed_kn": _number(row[3], f"{route} baseline speed"),
                "frequency_round_trips_per_week": int(frequency.group(1)),
                "round_trip_days": _number(row[5], f"{route} round-trip days"),
                "vessels_required": _number(row[6], f"{route} vessel count"),
                "one_way_transit_days": _number(row[7], f"{route} transit days"),
            }
        )
    _write_dict_csv(output_dir / "baseline_routes_clean.csv", list(baseline[0]), baseline)
    return {
        "candidate_routes": {"rows": len(candidates), "columns": len(candidates[0])},
        "baseline_routes": {"rows": len(baseline), "columns": len(baseline[0])},
    }


def _parameter_key(label: str) -> str:
    text = label.lower()
    label_rules = (
        ("harga bahan bakar", "fuel_price"),
        ("faktor emisi", "co2_emission_factor"),
        ("eksponen hubungan", "speed_fuel_exponent"),
        ("surcharge transshipment", "transshipment_surcharge"),
        ("utilisasi slot maksimum", "maximum_slot_utilization"),
        ("lay-up", "owned_vessel_layup_rate"),
        ("jumlah minggu operasi", "operating_weeks_per_year"),
        ("jumlah hari operasi", "operating_days_per_year"),
        ("konversi jarak", "distance_conversion_km_per_nm"),
    )
    for phrase, key in label_rules:
        if phrase in text:
            return key
    raise DataValidationError(f"Unknown financial parameter: {label!r}")


def _normalize_parameters(raw_dir: Path, output_dir: Path) -> dict[str, Any]:
    rows = read_sheet(
        raw_dir / "financial_data.xlsx", "Financial_Environmental_Paramet"
    )
    if rows[0] != ["Parameter", "Nilai", "Satuan"]:
        raise DataValidationError("Financial_Environmental_Paramet: unexpected headers")
    parameters: dict[str, Any] = {}
    corrections = []
    for label, raw_value, unit in rows[1:]:
        key = _parameter_key(str(label))
        raw_number = _number(raw_value, f"Financial parameter {label}")
        normalized = raw_number
        source = "financial_data.xlsx/Financial_Environmental_Paramet"
        note = "Workbook value retained; no correction applied."
        if key == "co2_emission_factor":
            normalized = 3.114
            source = PDF_PARAMETER_SOURCE
            note = f"Workbook raw value {raw_number} conflicts with PDF; normalized to 3.114."
        elif key == "distance_conversion_km_per_nm":
            normalized = 1.852
            source = PDF_PARAMETER_SOURCE
            note = f"Workbook raw value {raw_number} conflicts with PDF; normalized to 1.852."
        parameters[key] = {
            "raw_workbook_value": raw_number,
            "normalized_value": normalized,
            "unit": str(unit),
            "source": source,
            "normalization_note": note,
        }
        if normalized != raw_number:
            corrections.append(
                {
                    "parameter": key,
                    "raw_workbook_value": raw_number,
                    "normalized_value": normalized,
                    "source": source,
                    "note": note,
                }
            )
    expected = {
        "fuel_price",
        "co2_emission_factor",
        "speed_fuel_exponent",
        "transshipment_surcharge",
        "maximum_slot_utilization",
        "owned_vessel_layup_rate",
        "operating_weeks_per_year",
        "operating_days_per_year",
        "distance_conversion_km_per_nm",
    }
    if set(parameters) != expected:
        raise DataValidationError(f"Financial parameter set mismatch: {set(parameters) ^ expected}")
    _write_json(
        output_dir / "financial_parameters_clean.json",
        {"parameters": parameters, "corrections": corrections},
    )
    return {"rows": len(parameters), "columns": 5, "corrections": corrections}


def _read_processed_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def _build_operational_provenance(
    raw_dir: Path, processed_dir: Path
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []

    def add(
        parameter_name: str,
        entity: str,
        source_value: Any,
        normalized_value: Any,
        unit: str,
        source_file: str,
        worksheet: str,
        source_cell: str,
        note: str,
    ) -> None:
        records.append(
            {
                "parameter_name": parameter_name,
                "entity": entity,
                "source_value": source_value,
                "normalized_value": normalized_value,
                "unit": unit,
                "source_file": source_file,
                "worksheet": worksheet,
                "source_cell": source_cell,
                "normalization_note": note,
            }
        )

    port_rows = read_sheet(raw_dir / "port_data.xlsx", "Port_Master")
    port_clean = _read_processed_csv(processed_dir / "port_master_clean.csv")
    port_clean_by_code = {row["port_code"]: row for row in port_clean}
    port_specs = [
        ("port_code", 1, "code", "text"),
        ("port_name", 2, "text", "text"),
        ("port_class", 3, "category", "text"),
        ("is_3tp", 4, "boolean", "source Ya/Tidak parsed to boolean"),
        ("productivity_teu_per_hour", 5, "TEU/hour", "numeric"),
        (
            "handling_cost_million_idr_per_teu_per_move",
            6,
            "Rp juta/TEU/gerakan",
            "numeric",
        ),
        (
            "transshipment_allowed",
            7,
            "boolean",
            "source Ya/Tidak parsed to boolean",
        ),
        (
            "transshipment_capacity_teu_per_week",
            8,
            "TEU/week",
            "numeric or not-applicable dash",
        ),
        ("port_call_cost_factor", 9, "factor", "numeric"),
        ("minimum_calls_per_week", 10, "calls/week", "numeric"),
    ]
    for row_index, source_row in enumerate(port_rows[1:], start=2):
        code = str(source_row[0]).strip()
        clean_row = port_clean_by_code[code]
        for field, column, unit, conversion in port_specs:
            source_value = source_row[column - 1]
            clean_value = clean_row[field]
            if field in {"is_3tp", "transshipment_allowed"}:
                normalized_value = clean_value.lower() == "true"
            elif field == "transshipment_capacity_teu_per_week":
                normalized_value = (
                    None if clean_value == "" else _number(clean_value, field)
                )
            elif field in {
                "productivity_teu_per_hour",
                "handling_cost_million_idr_per_teu_per_move",
                "port_call_cost_factor",
                "minimum_calls_per_week",
            }:
                normalized_value = _number(clean_value, field)
            else:
                normalized_value = clean_value
            if source_value == EN_DASH:
                note = (
                    "Source en dash retained as not applicable; normalized value is null."
                )
            elif conversion == "source Ya/Tidak parsed to boolean":
                note = "Source Ya/Tidak text parsed to a boolean."
            elif isinstance(source_value, str) and conversion == "numeric":
                note = "Numeric text parsed using strict decimal-point format."
            else:
                note = "Source value preserved; no value change."
            add(
                field,
                code,
                source_value,
                normalized_value,
                unit,
                "port_data.xlsx",
                "Port_Master",
                f"{get_column_letter(column)}{row_index}",
                note,
            )

    handling_rows = read_sheet(raw_dir / "port_data.xlsx", "Port_Handling_Time")
    handling_clean = _read_processed_csv(
        processed_dir / "port_handling_time_clean.csv"
    )
    handling_clean_by_type = {row["vessel_type"]: row for row in handling_clean}
    for row_index, source_row in enumerate(handling_rows[1:], start=2):
        vessel_type = str(source_row[0]).strip()
        clean_row = handling_clean_by_type[vessel_type]
        for column, (port, source_value) in enumerate(
            zip(handling_rows[0][1:], source_row[1:]), start=2
        ):
            clean_value = clean_row[str(port).strip()]
            if source_value == EN_DASH:
                normalized_value = NOT_ALLOWED
                note = "Source en dash means this vessel-port combination is prohibited."
            else:
                normalized_value = _number(clean_value, f"handling/{vessel_type}/{port}")
                note = "Source value preserved as numeric hours per port call."
            add(
                "handling_time_hours_per_call",
                f"{vessel_type}/{port}",
                source_value,
                normalized_value,
                "hours/call",
                "port_data.xlsx",
                "Port_Handling_Time",
                f"{get_column_letter(column)}{row_index}",
                note,
            )

    vessel_rows = read_sheet(raw_dir / "vessel_data.xlsx", "Vessel_Specification")
    vessel_clean = _read_processed_csv(
        processed_dir / "vessel_specification_clean.csv"
    )
    vessel_clean_by_choice = {
        (row["vessel_type"], float(row["speed_kn"])): row for row in vessel_clean
    }
    vessel_specs = [
        ("capacity_teu", 2, "TEU"),
        ("maximum_speed_kn", 3, "kn"),
        ("speed_kn", 4, "kn"),
        ("sea_fuel_ton_per_day", 5, "ton/day"),
        ("berth_fuel_ton_per_day", 6, "ton/day"),
    ]
    for row_index, source_row in enumerate(vessel_rows[1:], start=2):
        label = str(source_row[0]).strip()
        vessel_type = label.split(" ", 1)[0]
        speeds = _slash_values(source_row[3], f"{vessel_type} source speed options")
        for field, column, unit in vessel_specs:
            if field in {"speed_kn", "sea_fuel_ton_per_day"}:
                source_value = source_row[column - 1]
                for option_index, speed in enumerate(speeds):
                    clean_choice = vessel_clean_by_choice[(vessel_type, float(speed))]
                    normalized_value = _number(clean_choice[field], field)
                    add(
                        field,
                        f"{vessel_type}@{speed}kn",
                        source_value,
                        normalized_value,
                        unit,
                        "vessel_data.xlsx",
                        "Vessel_Specification",
                        f"{get_column_letter(column)}{row_index}",
                        "Slash-separated source options paired by index; value appears as a numeric choice row.",
                    )
            else:
                clean_choice = next(
                    row for row in vessel_clean if row["vessel_type"] == vessel_type
                )
                source_value = source_row[column - 1]
                normalized_value = _number(clean_choice[field], field)
                note = (
                    "Numeric text parsed using strict decimal-point format."
                    if isinstance(source_value, str)
                    else "Source numeric value preserved."
                )
                add(
                    field,
                    vessel_type,
                    source_value,
                    normalized_value,
                    unit,
                    "vessel_data.xlsx",
                    "Vessel_Specification",
                    f"{get_column_letter(column)}{row_index}",
                    note,
                )

    fleet_rows = read_sheet(raw_dir / "vessel_data.xlsx", "Fleet_Cost")
    fleet_clean = _read_processed_csv(processed_dir / "fleet_cost_clean.csv")
    fleet_by_type = {row["vessel_type"]: row for row in fleet_clean}
    fleet_specs = [
        ("owned_fixed_cost_million_idr_per_day", 2, "Rp juta/day"),
        ("charter_cost_million_idr_per_day", 3, "Rp juta/day"),
        ("owned_fleet_count", 4, "vessels"),
        ("maximum_charter_count", 5, "vessels"),
        ("base_port_call_cost_million_idr", 6, "Rp juta/call"),
    ]
    for row_index, source_row in enumerate(fleet_rows[1:], start=2):
        vessel_type = str(source_row[0]).split(" ", 1)[0].strip()
        clean_row = fleet_by_type[vessel_type]
        for field, column, unit in fleet_specs:
            source_value = source_row[column - 1]
            normalized_value = _number(clean_row[field], field)
            note = (
                "Numeric text parsed using strict decimal-point format."
                if isinstance(source_value, str)
                else "Source numeric value preserved."
            )
            add(
                field,
                vessel_type,
                source_value,
                normalized_value,
                unit,
                "vessel_data.xlsx",
                "Fleet_Cost",
                f"{get_column_letter(column)}{row_index}",
                note,
            )

    expected_count = 159
    if len(records) != expected_count:
        raise DataValidationError(
            f"Operational provenance expected {expected_count} records; got {len(records)}"
        )
    return {
        "schema_version": 1,
        "record_count": len(records),
        "records": records,
        "source_workbooks": ["port_data.xlsx", "vessel_data.xlsx"],
    }


def write_operational_provenance(
    raw_dir: Path | None = None, processed_dir: Path | None = None
) -> dict[str, Any]:
    """Write only operational provenance metadata; never rewrite cleaned datasets."""
    project_root = Path(__file__).resolve().parents[2]
    raw_dir = Path(raw_dir) if raw_dir is not None else project_root / "data" / "raw"
    processed_dir = (
        Path(processed_dir)
        if processed_dir is not None
        else project_root / "data" / "processed"
    )
    raw_dir, processed_dir = raw_dir.resolve(), processed_dir.resolve()
    report_path = processed_dir / "data_quality_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(
            f"Existing data quality report is required: {report_path}"
        )
    provenance = _build_operational_provenance(raw_dir, processed_dir)
    provenance_path = processed_dir / "operational_parameter_provenance.json"
    _write_json(provenance_path, provenance)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["datasets"]["operational_parameter_provenance.json"] = {
        "rows": provenance["record_count"],
        "columns": 9,
        "sources": provenance["source_workbooks"],
    }
    _write_json(report_path, report)
    return provenance


def normalize_project(
    raw_dir: Path | None = None, processed_dir: Path | None = None
) -> dict[str, Any]:
    """Normalize source workbooks, validate invariants, and write processed data."""
    project_root = Path(__file__).resolve().parents[2]
    raw_dir = Path(raw_dir) if raw_dir is not None else project_root / "data" / "raw"
    processed_dir = (
        Path(processed_dir)
        if processed_dir is not None
        else project_root / "data" / "processed"
    )
    raw_dir, processed_dir = raw_dir.resolve(), processed_dir.resolve()
    if raw_dir == processed_dir or raw_dir in processed_dir.parents:
        raise ValueError("processed_dir must not be inside or equal to raw_dir")
    for workbook, expected_sheets in WORKBOOKS.items():
        actual = workbook_worksheet_names(raw_dir / workbook)
        if actual != expected_sheets:
            raise DataValidationError(
                f"{workbook} worksheet mismatch: expected {expected_sheets}, got {actual}"
            )
    pdf_path = project_root / PDF_SOURCE
    if not pdf_path.is_file() or pdf_path.stat().st_size == 0:
        raise FileNotFoundError(f"Required study-case PDF is missing or empty: {pdf_path}")

    processed_dir.mkdir(parents=True, exist_ok=True)
    demand = _normalize_demand(raw_dir, processed_dir)
    distance = _normalize_distance(raw_dir, processed_dir)
    tariff = _normalize_tariff(raw_dir, processed_dir)
    ports = _normalize_ports(raw_dir, processed_dir)
    vessels = _normalize_vessels(raw_dir, processed_dir)
    routes = _normalize_routes(raw_dir, processed_dir)
    parameters = _normalize_parameters(raw_dir, processed_dir)

    distance_rows = read_sheet(raw_dir / "distance_matrix.xlsx", "Distance_NM")
    distance_by_pair = {
        (str(distance_rows[i][0]).strip(), str(distance_rows[0][j]).strip()):
        _number(distance_rows[i][j], "Distance_NM")
        for i in range(1, len(distance_rows))
        for j in range(1, len(distance_rows[0]))
    }
    handling_rows = read_sheet(raw_dir / "port_data.xlsx", "Port_Handling_Time")
    l_handling = {
        str(port).strip(): _number(value, f"Port_Handling_Time L/{port}")
        for port, value in zip(handling_rows[0][1:], handling_rows[3][1:])
        if value != EN_DASH
    }
    l_14 = next(
        record for record in vessels["records"]
        if record["vessel_type"] == "L" and record["speed_kn"] == 14
    )
    r1 = compute_r1_reference(
        distance_by_pair,
        l_handling,
        float(l_14["sea_fuel_ton_per_day"]),
        float(l_14["berth_fuel_ton_per_day"]),
    )
    assert_close(r1["one_way_distance_nm"], 2435, "R1 one-way distance")
    assert_close(r1["round_trip_distance_nm"], 4870, "R1 round-trip distance")
    assert_close(r1["round_trip_days"], 25.994, "R1 round-trip days", 0.0005)
    if r1["vessels_required"] != 4:
        raise DataValidationError(f"R1 vessel requirement expected 4, got {r1['vessels_required']}")
    assert_close(r1["one_way_transit_days"], 14.164, "R1 transit days", 0.0005)
    assert_close(r1["fuel_per_round_trip_tons"], 244.616, "R1 fuel", 0.0005)

    warning_by_parameter = {
        entry["parameter"]: entry for entry in parameters["corrections"]
    }
    warnings = []
    for key, message in (
        (
            "distance_conversion_km_per_nm",
            "Workbook distance conversion 1852 differs from PDF value 1.852.",
        ),
        (
            "co2_emission_factor",
            "Workbook CO2 factor 3114 differs from PDF value 3.114.",
        ),
    ):
        if key in warning_by_parameter:
            warnings.append(message)

    report = {
        "report_version": 1,
        "source_files_sha256": {
            **{name: _sha256(raw_dir / name) for name in WORKBOOKS},
            PDF_SOURCE: _sha256(pdf_path),
        },
        "source_pdf": PDF_SOURCE,
        "datasets": {
            "demand_matrix_clean.csv": demand,
            "demand_matrix_status.csv": {"rows": 81, "columns": 4},
            "distance_matrix_clean.csv": distance,
            "freight_tariff_clean.csv": tariff,
            "port_master_clean.csv": ports["port_master"],
            "port_handling_time_clean.csv": ports["port_handling_time"],
            "vessel_specification_clean.csv": vessels["vessel_specification"],
            "fleet_cost_clean.csv": vessels["fleet_cost"],
            "candidate_routes_clean.json": routes["candidate_routes"],
            "baseline_routes_clean.csv": routes["baseline_routes"],
            "financial_parameters_clean.json": parameters,
        },
        "validations": {
            "demand_total_teu_per_week": demand["total_teu_per_week"],
            "demand_row_sum_equals_column_sum": sum(demand["row_totals"].values())
            == sum(demand["column_totals"].values()),
            "port_count": len(PORT_CODES),
            "distance_symmetric": True,
            "distance_diagonal_zero": True,
            "distance_conversion_km_per_nm": 1.852,
            "co2_emission_factor_ton_per_ton": 3.114,
            "tariff_cells_accounted_for": tariff["od_cells"] == 81,
            "l_trb_allowed": False,
            "candidate_route_count": routes["candidate_routes"]["rows"],
            "r1_reference": r1,
        },
        "normalization_rules": [
            "Demand en dash is normalized to zero with the original cell state recorded in demand_matrix_status.csv.",
            "Tariff en dash is represented as UNDEFINED, never as zero.",
            "Only strict decimal-point numeric strings are converted.",
            "Distance matrix values remain in nautical miles; conversion uses 1.852 km/nm from PDF Table D.8.",
            "L/TRB handling is represented as NOT_ALLOWED, never as zero.",
            "Route visit order is preserved and the return-to-origin marker is stored separately.",
            "Raw workbook values for distance conversion and CO2 factor are retained alongside PDF-normalized values.",
        ],
        "warnings": warnings,
        "errors": [],
    }
    _write_json(processed_dir / "data_quality_report.json", report)
    write_operational_provenance(raw_dir, processed_dir)
    report = json.loads(
        (processed_dir / "data_quality_report.json").read_text(encoding="utf-8")
    )
    return report


if __name__ == "__main__":
    result = normalize_project()
    print(json.dumps(result["datasets"], ensure_ascii=False, indent=2))
