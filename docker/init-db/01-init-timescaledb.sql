-- Initialize TimescaleDB extension for time-series data
-- This script runs automatically when the PostgreSQL container starts

-- Enable TimescaleDB extension
CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE;

-- Convert zone_occupancy_logs to a hypertable for efficient time-series queries
-- This will be applied after the table is created by SQLAlchemy migrations
-- Note: The actual conversion happens in the application migration scripts

-- Create index on timestamp for faster time-range queries
-- (Already defined in SQLAlchemy models)

-- Optional: Create retention policies for automatic data cleanup
-- Example: Keep occupancy logs for 90 days
-- SELECT add_retention_policy('zone_occupancy_logs', INTERVAL '90 days');

-- Grant permissions (if needed)
-- GRANT ALL PRIVILEGES ON DATABASE surveillance_db TO postgres;