
import csv
import sqlite3
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "hr_mobility.db"
SCHEMA_PATH = BASE_DIR / "schema.sql"
DEFAULT_CSV = BASE_DIR / "data" / "HR_DATA_clean.csv"

EXPECTED_COLUMNS = [
    "employee_code", "tenure_days", "valid_month", "KN",
    "work_location", "PT", "SP", "CB", "NG", "HD", "CH",
    "target", "is_post_hire", "is_test"
]

def as_int(value, field, row_number, nullable=True):
    value = (value or "").strip()
    if value == "":
        if nullable:
            return None
        raise ValueError(f"Row {row_number}: {field} is required")
    try:
        return int(float(value))
    except ValueError as exc:
        raise ValueError(f"Row {row_number}: invalid integer in {field}: {value!r}") from exc

def as_float(value, field, row_number):
    value = (value or "").strip()
    if value == "":
        return None
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"Row {row_number}: invalid number in {field}: {value!r}") from exc

def main():
    csv_path = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_CSV
    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV not found: {csv_path}\n"
            "Place HR_DATA_clean.csv in the data folder or pass its path as an argument."
        )

    with SCHEMA_PATH.open("r", encoding="utf-8") as f:
        schema_sql = f.read()

    connection = sqlite3.connect(DB_PATH)
    connection.execute("PRAGMA foreign_keys = ON")

    try:
        connection.executescript(schema_sql)

        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != EXPECTED_COLUMNS:
                raise ValueError(
                    "CSV columns do not match the expected schema.\n"
                    f"Expected: {EXPECTED_COLUMNS}\n"
                    f"Found:    {reader.fieldnames}"
                )

            inserted = 0
            skipped = 0

            with connection:
                # Full refresh: avoid duplicating records when the importer is run again.
                connection.execute("DELETE FROM hr_records")
                connection.execute("DELETE FROM event_types")
                connection.execute("DELETE FROM employees")

                for row_number, row in enumerate(reader, start=2):
                    employee_code = (row.get("employee_code") or "").strip()
                    target_label = (row.get("target") or "").strip()

                    if not employee_code or not target_label:
                        skipped += 1
                        continue

                    connection.execute(
                        "INSERT OR IGNORE INTO employees(employee_code) VALUES (?)",
                        (employee_code,)
                    )
                    connection.execute(
                        "INSERT OR IGNORE INTO event_types(target_label) VALUES (?)",
                        (target_label,)
                    )
                    event_type_id = connection.execute(
                        "SELECT event_type_id FROM event_types WHERE target_label = ?",
                        (target_label,)
                    ).fetchone()[0]

                    values = (
                        employee_code,
                        as_int(row.get("tenure_days"), "tenure_days", row_number),
                        as_int(row.get("valid_month"), "valid_month", row_number),
                        as_float(row.get("KN"), "KN", row_number),
                        (row.get("work_location") or "").strip() or None,
                        (row.get("PT") or "").strip() or None,
                        (row.get("SP") or "").strip() or None,
                        (row.get("CB") or "").strip() or None,
                        (row.get("NG") or "").strip() or None,
                        (row.get("HD") or "").strip() or None,
                        as_int(row.get("CH"), "CH", row_number),
                        event_type_id,
                        as_int(row.get("is_post_hire"), "is_post_hire", row_number, nullable=False),
                        as_int(row.get("is_test"), "is_test", row_number, nullable=False),
                    )

                    connection.execute(
                        """
                        INSERT INTO hr_records (
                            employee_code, tenure_days, valid_month, KN,
                            work_location, PT, SP, CB, NG, HD, CH,
                            event_type_id, is_post_hire, is_test
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        values
                    )
                    inserted += 1

        employee_count = connection.execute(
            "SELECT COUNT(*) FROM employees"
        ).fetchone()[0]
        event_count = connection.execute(
            "SELECT COUNT(*) FROM event_types"
        ).fetchone()[0]
        record_count = connection.execute(
            "SELECT COUNT(*) FROM hr_records"
        ).fetchone()[0]

        print("Import completed.")
        print(f"CSV rows inserted this run: {inserted}")
        print(f"Rows skipped: {skipped}")
        print(f"Employees in database: {employee_count}")
        print(f"Event types in database: {event_count}")
        print(f"HR records in database: {record_count}")
        print(f"Database file: {DB_PATH}")

    finally:
        connection.close()

if __name__ == "__main__":
    main()
