# Databricks notebook source
# Purpose:
#   Collect the latest real user access for every Databricks App,
#   then persist the result in a Delta governance table.
#
# Recommended execution:
#   Run as a Databricks Job every hour.
#   Configure the Job "Run as" identity to use a service principal.
#   Grant that service principal CAN_MANAGE on every governed app.
#
# Important:
#   Databricks App logs are not permanently retained after app compute stops.
#   This table preserves the latest access detected by each scheduled run.

import re
import requests
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

from databricks.sdk import WorkspaceClient
from delta.tables import DeltaTable
from pyspark.sql import Row
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    TimestampType,
    LongType
)


# =============================================================================
# CONFIGURATION
# =============================================================================

TARGET_TABLE = "onedata_governance_dev.experiments.databricks_app_last_access"

# Number of apps whose logs can be collected simultaneously.
# Keep this conservative to avoid excessive requests.
MAX_PARALLEL_APPS = 5

# Maximum time allowed for one app log request.
LOG_COMMAND_TIMEOUT_SECONDS = 120

# Governance inactivity threshold.
INACTIVE_DAYS = 30


# =============================================================================
# INITIALIZE DATABRICKS CLIENT
# =============================================================================

# In a Databricks Job, WorkspaceClient uses the identity configured
# in the Job's "Run as" setting.
w = WorkspaceClient()


# =============================================================================
# HTTP ACCESS LOG PARSER
# =============================================================================

# Example expected line:
#
# 1794998037 [HTTP] 146.71.177.166 - user@workspace
# [18/Nov/2026:10:33:56 +0000]
# "GET /api/data HTTP/1.1" 200 1234 "referer" "user-agent"
#
# A real usage event is defined as (Option B):
#   source       = HTTP
#   authenticated user is present (user field != "-")
#   any HTTP method, any path, any status code
#
# Any authenticated HTTP request counts as usage - not only "GET /".
# This covers API-driven apps (e.g. /api/* routes) as well as page opens.
#
# The following are intentionally excluded:
#   unauthenticated requests (user field = "-")
#   framework/static noise paths: /favicon*, /_stcore/*, /static/*, /.auth/*
#
# Platform-internal requests (auth callbacks, health checks) are already
# excluded by Databricks and never appear in the HTTP source.

USAGE_REQUEST_RE = re.compile(
    r'\[HTTP\]\s+'
    r'(?P<client_ip>\S+)\s+-\s+'
    r'(?P<user_id>\S+)\s+'
    r'\[(?P<request_time>[^\]]+)\]\s+'
    r'"(?P<method>\S+)\s+(?P<path>\S+)\s+HTTP/[^"]+"\s+'
    r'(?P<status>\d{3})\s+'
)

# Paths that indicate framework/browser noise, not end-user usage.
IGNORED_PATH_PREFIXES = (
    "/favicon",
    "/_stcore/",
    "/static/",
    "/.auth/",
)


def parse_latest_usage(raw_logs):
    """
    Parse the current buffered app logs (Option B).

    Usage = any authenticated HTTP request (any method, any path, any
    status), excluding framework/static noise paths.

    Returns:
        latest_access_time: latest authenticated request timestamp or None
        latest_user_id: user associated with the latest detected request
        matching_requests: number of usage events in this retrieval
        http_lines_found: True if any HTTP log lines exist at all
                          (used to separate "no HTTP logs" from
                          "HTTP logs exist but no usage")
    """

    latest_access_time = None
    latest_user_id = None
    matching_requests = 0
    http_lines_found = False

    for line in raw_logs.splitlines():
        match = USAGE_REQUEST_RE.search(line)

        if not match:
            continue

        http_lines_found = True

        user_id = match.group("user_id")

        # "-" represents an unauthenticated request.
        if not user_id or user_id == "-":
            continue

        path = match.group("path")

        # Ignore framework/static noise paths.
        if any(path.startswith(prefix) for prefix in IGNORED_PATH_PREFIXES):
            continue

        try:
            request_time = datetime.strptime(
                match.group("request_time"),
                "%d/%b/%Y:%H:%M:%S %z"
            ).astimezone(timezone.utc)
        except ValueError:
            continue

        matching_requests += 1

        if latest_access_time is None or request_time > latest_access_time:
            latest_access_time = request_time
            latest_user_id = user_id

    return latest_access_time, latest_user_id, matching_requests, http_lines_found


# =============================================================================
# APP LOG RETRIEVAL (HTTPS - no CLI)
#
# The Databricks CLI is blocked on notebook/job compute ("only supported for
# interactive use from the web terminal"), so logs are read directly from the
# app's /logz/batch endpoint:
#   1. Take the runtime token of the job's "Run as" identity.
#   2. Exchange it for an OAuth token whose audience is the app's own OAuth
#      client (app.oauth2_app_client_id). The app proxy only accepts tokens
#      scoped to that app.
#   3. GET <app_url>/logz/batch -> JSON list of
#      {source, timestamp, severity, message, deployment_id}
#      (all lines currently buffered, same data as the Logs page).
# Responses: 200 = logs, 401/403 = identity lacks CAN_MANAGE on the app,
#            503 = app compute is not running.
# =============================================================================

WORKSPACE_HOST = w.config.host.rstrip("/")


def get_app_scoped_token(app):
    runtime_token = w.config.authenticate()["Authorization"].split(" ", 1)[1]

    response = requests.post(
        f"{WORKSPACE_HOST}/oidc/v1/token",
        data={
            "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
            "subject_token": runtime_token,
            "subject_token_type": "urn:databricks:params:oauth:token-type:personal-access-token",
            "requested_token_type": "urn:ietf:params:oauth:token-type:access_token",
            "scope": "all-apis",
            "audience": app.oauth2_app_client_id
        },
        timeout=LOG_COMMAND_TIMEOUT_SECONDS
    )
    response.raise_for_status()
    return response.json()["access_token"]


def fetch_app_logs(app):
    """
    Retrieve currently buffered Databricks App logs over HTTPS.

    Returns:
        raw_logs       lines formatted as "<epoch> [SOURCE] <message>"
                       (same format as the CLI, so the parser is unchanged)
        fetch_status
        error_message
    """

    compute_state = enum_value(
        getattr(getattr(app, "compute_status", None), "state", None)
    )
    if compute_state != "ACTIVE":
        return "", "APP_NOT_RUNNING", f"Compute state is {compute_state}; no logs are buffered."

    try:
        token = get_app_scoped_token(app)

        response = requests.get(
            f"{app.url}/logz/batch",
            headers={"Authorization": f"Bearer {token}"},
            allow_redirects=False,
            timeout=LOG_COMMAND_TIMEOUT_SECONDS
        )

        if response.status_code == 200:
            raw_logs = "\n".join(
                f'{int(entry.get("timestamp", 0))} [{entry.get("source", "")}] {entry.get("message", "")}'
                for entry in response.json()
            )
            return raw_logs, "SUCCESS", None

        if response.status_code in (401, 403):
            return "", "PERMISSION_DENIED", f"HTTP {response.status_code}: run-as identity needs CAN_MANAGE on this app."

        if response.status_code == 503:
            return "", "APP_NOT_RUNNING", "HTTP 503: app compute is not available."

        return "", "LOG_API_ERROR", f"HTTP {response.status_code}: {response.text[:500]}"

    except requests.Timeout:
        return (
            "",
            "TIMEOUT",
            f"Log retrieval exceeded {LOG_COMMAND_TIMEOUT_SECONDS} seconds."
        )

    except Exception as exc:
        return "", "UNEXPECTED_ERROR", str(exc)[:2000]


# =============================================================================
# PROCESS ONE APP
# =============================================================================

def enum_value(value):
    """
    Convert SDK enum values such as ComputeState.ACTIVE into ACTIVE.
    """

    if value is None:
        return "UNKNOWN"

    if hasattr(value, "value"):
        return str(value.value)

    return str(value).split(".")[-1]


def process_app(app):
    """
    Retrieve and parse the logs for one Databricks App.
    """

    app_name = app.name
    app_url = getattr(app, "url", None)
    creator = getattr(app, "creator", None)

    compute_status = getattr(app, "compute_status", None)
    compute_state = enum_value(
        getattr(compute_status, "state", None)
    )

    raw_logs, fetch_status, error_message = fetch_app_logs(app)

    latest_access_time = None
    latest_user_id = None
    matching_requests = 0
    http_lines_found = False

    if fetch_status == "SUCCESS":
        (
            latest_access_time,
            latest_user_id,
            matching_requests,
            http_lines_found
        ) = parse_latest_usage(raw_logs)

        if latest_access_time is None:
            if http_lines_found:
                # HTTP logs exist, but none contain an authenticated request.
                fetch_status = "SUCCESS_NO_USAGE_EVIDENCE"
            else:
                # No HTTP log lines at all: this app type never records
                # HTTP logs (e.g. Genie App Builder) or the logs were lost
                # on a compute restart. Usage cannot be determined.
                fetch_status = "SUCCESS_NO_HTTP_LOGS"

    return Row(
        app_name=app_name,
        app_url=app_url,
        creator=creator,
        compute_state=compute_state,
        latest_access_from_current_run=latest_access_time,
        latest_user_from_current_run=latest_user_id,
        usage_events_in_current_logs=matching_requests,
        log_fetch_status=fetch_status,
        log_fetch_error=error_message,
        checked_at=datetime.now(timezone.utc)
    )


# =============================================================================
# LIST ALL APPS
# =============================================================================

apps = list(w.apps.list())

print(f"Number of Databricks Apps discovered: {len(apps)}")


# =============================================================================
# PROCESS APPS IN PARALLEL
# =============================================================================

collected_rows = []

with ThreadPoolExecutor(max_workers=MAX_PARALLEL_APPS) as executor:
    future_to_app = {
        executor.submit(process_app, app): app.name
        for app in apps
    }

    for future in as_completed(future_to_app):
        app_name = future_to_app[future]

        try:
            collected_rows.append(future.result())
        except Exception as exc:
            collected_rows.append(
                Row(
                    app_name=app_name,
                    app_url=None,
                    creator=None,
                    compute_state="UNKNOWN",
                    latest_access_from_current_run=None,
                    latest_user_from_current_run=None,
                    usage_events_in_current_logs=0,
                    log_fetch_status="PROCESSING_ERROR",
                    log_fetch_error=str(exc)[:2000],
                    checked_at=datetime.now(timezone.utc)
                )
            )


# =============================================================================
# CREATE CURRENT-RUN DATAFRAME
# =============================================================================

collection_schema = StructType([
    StructField("app_name", StringType(), False),
    StructField("app_url", StringType(), True),
    StructField("creator", StringType(), True),
    StructField("compute_state", StringType(), True),
    StructField("latest_access_from_current_run", TimestampType(), True),
    StructField("latest_user_from_current_run", StringType(), True),
    StructField("usage_events_in_current_logs", LongType(), False),
    StructField("log_fetch_status", StringType(), False),
    StructField("log_fetch_error", StringType(), True),
    StructField("checked_at", TimestampType(), False)
])

current_run_df = spark.createDataFrame(
    collected_rows,
    schema=collection_schema
)


# =============================================================================
# CREATE TARGET TABLE IF IT DOES NOT EXIST
# =============================================================================

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {TARGET_TABLE} (
    app_name STRING NOT NULL,
    app_url STRING,
    creator STRING,
    compute_state STRING,

    last_accessed_at TIMESTAMP,
    last_accessed_user_id STRING,

    first_tracking_time TIMESTAMP,
    last_successful_log_check TIMESTAMP,
    last_checked_at TIMESTAMP,

    usage_events_in_latest_collection BIGINT,
    log_fetch_status STRING,
    log_fetch_error STRING,

    days_since_last_access INT,
    governance_status STRING,
    updated_at TIMESTAMP
)
USING DELTA
""")


# =============================================================================
# MERGE THE CURRENT RESULTS
#
# Important behavior:
#
# 1. A detected access newer than the stored access replaces it.
# 2. If the current run has no logs, the previous access is preserved.
# 3. A permission failure never erases a previous valid timestamp.
# 4. One row is maintained per app.
# =============================================================================

target = DeltaTable.forName(spark, TARGET_TABLE)

(
    target.alias("target")
    .merge(
        current_run_df.alias("source"),
        "target.app_name = source.app_name"
    )
    .whenMatchedUpdate(
        set={
            "app_url":
                "coalesce(source.app_url, target.app_url)",

            "creator":
                "coalesce(source.creator, target.creator)",

            "compute_state":
                "source.compute_state",

            "last_accessed_at":
                """
                CASE
                    WHEN source.latest_access_from_current_run IS NULL
                        THEN target.last_accessed_at
                    WHEN target.last_accessed_at IS NULL
                        THEN source.latest_access_from_current_run
                    WHEN source.latest_access_from_current_run
                         > target.last_accessed_at
                        THEN source.latest_access_from_current_run
                    ELSE target.last_accessed_at
                END
                """,

            "last_accessed_user_id":
                """
                CASE
                    WHEN source.latest_access_from_current_run IS NULL
                        THEN target.last_accessed_user_id
                    WHEN target.last_accessed_at IS NULL
                        THEN source.latest_user_from_current_run
                    WHEN source.latest_access_from_current_run
                         > target.last_accessed_at
                        THEN source.latest_user_from_current_run
                    ELSE target.last_accessed_user_id
                END
                """,

            "last_successful_log_check":
                """
                CASE
                    WHEN source.log_fetch_status IN (
                        'SUCCESS',
                        'SUCCESS_NO_USAGE_EVIDENCE',
                        'SUCCESS_NO_HTTP_LOGS'
                    )
                    THEN source.checked_at
                    ELSE target.last_successful_log_check
                END
                """,

            "last_checked_at":
                "source.checked_at",

            "usage_events_in_latest_collection":
                "source.usage_events_in_current_logs",

            "log_fetch_status":
                "source.log_fetch_status",

            "log_fetch_error":
                "source.log_fetch_error",

            "updated_at":
                "current_timestamp()"
        }
    )
    .whenNotMatchedInsert(
        values={
            "app_name":
                "source.app_name",

            "app_url":
                "source.app_url",

            "creator":
                "source.creator",

            "compute_state":
                "source.compute_state",

            "last_accessed_at":
                "source.latest_access_from_current_run",

            "last_accessed_user_id":
                "source.latest_user_from_current_run",

            "first_tracking_time":
                "source.checked_at",

            "last_successful_log_check":
                """
                CASE
                    WHEN source.log_fetch_status IN (
                        'SUCCESS',
                        'SUCCESS_NO_USAGE_EVIDENCE',
                        'SUCCESS_NO_HTTP_LOGS'
                    )
                    THEN source.checked_at
                    ELSE NULL
                END
                """,

            "last_checked_at":
                "source.checked_at",

            "usage_events_in_latest_collection":
                "source.usage_events_in_current_logs",

            "log_fetch_status":
                "source.log_fetch_status",

            "log_fetch_error":
                "source.log_fetch_error",

            "days_since_last_access":
                "NULL",

            "governance_status":
                "'PENDING_CLASSIFICATION'",

            "updated_at":
                "current_timestamp()"
        }
    )
    .execute()
)


# =============================================================================
# CALCULATE GOVERNANCE STATUS
#
# Important:
# "No access detected yet" is not automatically classified as inactive.
# The job must collect continuously before absence can be trusted.
# =============================================================================

spark.sql(f"""
UPDATE {TARGET_TABLE}
SET
    days_since_last_access =
        CASE
            WHEN last_accessed_at IS NULL THEN NULL
            ELSE datediff(current_date(), to_date(last_accessed_at))
        END,

    governance_status =
        CASE
            WHEN log_fetch_status = 'PERMISSION_DENIED'
                THEN 'MONITORING_PERMISSION_MISSING'

            WHEN log_fetch_status IN (
                'CLI_ERROR',
                'CLI_NOT_FOUND',
                'LOG_API_ERROR',
                'TIMEOUT',
                'UNEXPECTED_ERROR',
                'PROCESSING_ERROR'
            )
                THEN 'MONITORING_ERROR'

            WHEN last_accessed_at IS NOT NULL
                 AND datediff(
                     current_date(),
                     to_date(last_accessed_at)
                 ) > {INACTIVE_DAYS}
                THEN 'INACTIVE_OVER_{INACTIVE_DAYS}_DAYS'

            WHEN log_fetch_status = 'APP_NOT_RUNNING'
                THEN 'APP_STOPPED'

            WHEN last_accessed_at IS NOT NULL
                THEN 'ACTIVE'

            WHEN log_fetch_status = 'SUCCESS_NO_HTTP_LOGS'
                THEN 'USAGE_UNKNOWN'

            WHEN datediff(
                    current_date(),
                    to_date(first_tracking_time)
                 ) > {INACTIVE_DAYS}
                 AND last_successful_log_check IS NOT NULL
                THEN 'NO_ACCESS_DETECTED_OVER_{INACTIVE_DAYS}_DAYS'

            ELSE 'INSUFFICIENT_MONITORING_HISTORY'
        END,

    updated_at = current_timestamp()
""")


# =============================================================================
# EXECUTION SUMMARY
# =============================================================================

summary_df = (
    spark.table(TARGET_TABLE)
    .groupBy("governance_status")
    .count()
    .orderBy("governance_status")
)

print(f"Completed collection for {len(apps)} apps.")
print(f"Results saved to: {TARGET_TABLE}")

display(summary_df)

from pyspark.sql import functions as F

result_df = (
    spark.table("onedata_governance_dev.experiments.databricks_app_last_access")
    .select(
        "app_name",
        "compute_state",
        "creator",
        "last_accessed_at",
        "last_accessed_user_id",
        "days_since_last_access",
        "governance_status",
        "log_fetch_status",
        "usage_events_in_latest_collection",
        "last_checked_at",
        "app_url"
    )
    .orderBy(
        F.when(
            F.col("governance_status") == "INACTIVE_OVER_30_DAYS",
            1
        ).when(
            F.col("governance_status") == "NO_ACCESS_DETECTED_OVER_30_DAYS",
            2
        ).when(
            F.col("governance_status") == "MONITORING_PERMISSION_MISSING",
            3
        ).when(
            F.col("governance_status") == "MONITORING_ERROR",
            4
        ).when(
            F.col("governance_status") == "INSUFFICIENT_MONITORING_HISTORY",
            5
        ).when(
            F.col("governance_status") == "USAGE_UNKNOWN",
            6
        ).when(
            F.col("governance_status") == "APP_STOPPED",
            7
        ).otherwise(8),
        F.col("days_since_last_access").desc_nulls_last(),
        "app_name"
    )
)

display(result_df)
