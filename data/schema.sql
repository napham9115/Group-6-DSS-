
-- SQLite database schema

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS employees (
    employee_code TEXT PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS event_types (
    event_type_id INTEGER PRIMARY KEY AUTOINCREMENT,
    target_label TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS hr_records (
    record_id INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_code TEXT NOT NULL,
    tenure_days INTEGER,
    valid_month INTEGER,
    KN REAL,
    work_location TEXT,
    PT TEXT,
    SP TEXT,
    CB TEXT,
    NG TEXT,
    HD TEXT,
    CH INTEGER,
    event_type_id INTEGER NOT NULL,
    is_post_hire INTEGER NOT NULL DEFAULT 0 CHECK (is_post_hire IN (0, 1)),
    is_test INTEGER NOT NULL DEFAULT 0 CHECK (is_test IN (0, 1)),
    FOREIGN KEY (employee_code) REFERENCES employees(employee_code),
    FOREIGN KEY (event_type_id) REFERENCES event_types(event_type_id)
);

CREATE INDEX IF NOT EXISTS idx_hr_records_employee
    ON hr_records(employee_code);

CREATE INDEX IF NOT EXISTS idx_hr_records_event
    ON hr_records(event_type_id);

CREATE INDEX IF NOT EXISTS idx_hr_records_month
    ON hr_records(valid_month);
