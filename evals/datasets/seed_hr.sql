-- SYNTHETIC test data for the eval suite, and the schema assumed by tools/definitions/sql_tool.py.
-- Load into a TEST database only:  psql "$SUPABASE_DB_URL" -f evals/datasets/seed_hr.sql
-- Re-runnable: it drops and recreates the hr schema.

DROP SCHEMA IF EXISTS hr CASCADE;
CREATE SCHEMA hr;

CREATE TABLE hr.leave_balances (
  employee_id text NOT NULL, leave_type text NOT NULL,
  entitled_days numeric NOT NULL, taken_days numeric NOT NULL, remaining_days numeric NOT NULL,
  as_of_date date NOT NULL, PRIMARY KEY (employee_id, leave_type)
);
CREATE TABLE hr.leave_requests (
  request_id text PRIMARY KEY, employee_id text NOT NULL, leave_type text NOT NULL,
  start_date date NOT NULL, end_date date NOT NULL, days numeric NOT NULL,
  status text NOT NULL, submitted_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE hr.benefit_enrollments (
  employee_id text NOT NULL, plan_name text NOT NULL, coverage_level text NOT NULL,
  status text NOT NULL, effective_date date NOT NULL, PRIMARY KEY (employee_id, plan_name)
);
CREATE TABLE hr.employee_profiles (
  employee_id text PRIMARY KEY, job_title text NOT NULL, department text NOT NULL,
  hire_date date NOT NULL, work_location text NOT NULL
);

INSERT INTO hr.leave_balances VALUES
  ('emp-1001', 'annual', 24, 12, 12, '2026-11-01'),
  ('emp-1001', 'sick',   10,  2,  8, '2026-11-01'),
  ('emp-1002', 'annual', 24, 21,  3, '2026-11-01');
INSERT INTO hr.leave_requests VALUES
  ('R-2001', 'emp-1001', 'annual', '2026-12-22', '2026-12-31', 6, 'approved', now()),
  ('R-2002', 'emp-1002', 'annual', '2026-12-28', '2026-12-30', 3, 'pending',  now());
INSERT INTO hr.benefit_enrollments VALUES
  ('emp-1001', 'Standard Health', 'family', 'active', '2025-01-01'),
  ('emp-1002', 'Basic Health', 'single', 'active', '2025-01-01');
INSERT INTO hr.employee_profiles VALUES
  ('emp-1001', 'Software Engineer', 'Engineering', '2022-03-01', 'Paris'),
  ('emp-1002', 'HR Business Partner', 'People', '2021-09-15', 'Tunis');

-- The SQL tool must connect as a role that can only SELECT (CLAUDE.md security rules).
DO $$ BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'readonly') THEN CREATE ROLE readonly LOGIN PASSWORD 'change-me'; END IF;
END $$;
GRANT USAGE ON SCHEMA hr TO readonly;
GRANT SELECT ON ALL TABLES IN SCHEMA hr TO readonly;
