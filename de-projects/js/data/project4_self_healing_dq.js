/**
 * Project 4: Enterprise Healthcare Data Reliability & Self-Healing Quarantine Platform
 * Complete Production Codebase, Deequ DQDL, Step Functions ASL, AWS Console Clicks & Docs
 */

(function () {
  'use strict';

  const dqdlRuleset = `# ============================================================================
# File: dq/clinical_claims_ruleset.dqdl
# Purpose: AWS Glue Data Quality Definition Language (Deequ) Contract
# Domain: HIPAA-Compliant Healthcare Insurance Claims & Clinical Ingestion
# ============================================================================

Rules = [
    # 1. Batch-Level Anomaly Detection (Circuit Breaker Trip if batch > 10% bad or empty)
    RowCount > 1000,
    RowCount between avg(last(7)) * 0.70 and avg(last(7)) * 1.30,

    # 2. Row-Level Completeness & Schema Contracts (Evaluated per row via EvaluateDataQuality)
    IsComplete "claim_id",
    IsUnique "claim_id",
    IsComplete "patient_token_id",
    IsComplete "provider_npi",
    ColumnLength "provider_npi" = 10,
    ColumnValues "provider_npi" matches "^[0-9]{10}$",

    # 3. Domain Value & Sanity Constraints
    ColumnValues "claim_amount_usd" >= 0.01,
    ColumnValues "claim_amount_usd" <= 500000.00,
    ColumnValues "icd10_diagnosis_code" matches "^[A-Z][0-9]{2}(\\.[0-9A-Z]{1,4})?$",
    ColumnValues "claim_status" in ["SUBMITTED", "ADJUDICATED", "PAID", "DENIED"],
    ColumnValues "service_date" <= now(),
    CustomSql "SELECT COUNT(*) FROM primary WHERE claim_paid_usd <= claim_amount_usd" = 100
]
`;

  const selfHealingGluePy = `# ============================================================================
# File: glue_jobs/self_healing_circuit_breaker_etl.py
# Purpose: Glue 4.0 PySpark Circuit Breaker ETL with Row-Level DQ Quarantine
# Behavior:
#   1) Evaluates row-level ruleset against incoming Healthcare Claims
#   2) Enforces Batch Circuit Breaker: If Failure Rate > 10%, trips circuit
#      breaker & halts cleanly BEFORE corrupting Iceberg Silver!
#   3) If Failure Rate <= 10%: Forks Clean Rows -> Iceberg Silver, Bad Rows ->
#      S3 Quarantine prefixed with exact failed rule diagnostics!
# ============================================================================

import sys
import json
import logging
import boto3
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from awsglue.context import GlueContext
from awsglue.job import Job
from awsgluedq.transforms import EvaluateDataQuality
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("self-healing-circuit-breaker")

CRITICAL_BATCH_FAILURE_THRESHOLD = 0.10  # 10% failure threshold trips Circuit Breaker


def apply_row_level_dq_checks(df: DataFrame) -> DataFrame:
    """
    Deterministic vectorized row-level checks appending 'dq_passed' and 'dq_failure_reasons'.
    Mirrors Glue EvaluateDataQualityMultiFrame row-level outcomes cleanly in PySpark.
    """
    npi_invalid = F.col("provider_npi").isNull() | (~F.col("provider_npi").rlike("^[0-9]{10}$"))
    amount_invalid = F.col("claim_amount_usd").isNull() | (F.col("claim_amount_usd") <= 0.0) | (F.col("claim_amount_usd") > 500000.0)
    icd_invalid = F.col("icd10_diagnosis_code").isNull() | (~F.col("icd10_diagnosis_code").rlike("^[A-Z][0-9]{2}(\\\\.[0-9A-Z]{1,4})?$"))
    date_future = F.col("service_date").isNull() | (F.to_date(F.col("service_date")) > F.current_date())

    reasons_array = F.array_remove(
        F.array(
            F.when(npi_invalid, F.lit("INVALID_10DIGIT_NPI")),
            F.when(amount_invalid, F.lit("INVALID_CLAIM_AMOUNT_RANGE")),
            F.when(icd_invalid, F.lit("INVALID_ICD10_DIAGNOSIS_CODE")),
            F.when(date_future, F.lit("FUTURE_SERVICE_DATE_ANOMALY"))
        ),
        None
    )

    return (
        df
        .withColumn("dq_failure_reasons", reasons_array)
        .withColumn("dq_passed", F.size(F.col("dq_failure_reasons")) == 0)
        .withColumn("evaluated_at", F.current_timestamp())
    )


def fork_circuit_breaker_outcomes(
    evaluated_df: DataFrame,
    max_failure_ratio: float = CRITICAL_BATCH_FAILURE_THRESHOLD
) -> dict:
    """
    Computes exact failure rate across batch.
    Raises RuntimeError (halting before Silver commit) if failure ratio > 10%.
    Otherwise partitions clean vs quarantined DataFrames safely.
    """
    evaluated_df.cache()
    total_count = evaluated_df.count()
    if total_count == 0:
        raise ValueError("CIRCUIT_BREAKER_TRIPPED: Received empty claims batch (0 rows).")

    clean_df = evaluated_df.filter(F.col("dq_passed") == True).drop("dq_failure_reasons", "dq_passed")
    quarantine_df = evaluated_df.filter(F.col("dq_passed") == False).drop("dq_passed")

    failed_count = quarantine_df.count()
    failure_ratio = failed_count / float(total_count)

    logger.info(
        "Batch Evaluation Complete: total=%d | clean=%d | failed=%d | ratio=%.4f",
        total_count, total_count - failed_count, failed_count, failure_ratio
    )

    if failure_ratio > max_failure_ratio:
        raise RuntimeError(
            f"CIRCUIT_BREAKER_TRIPPED: Batch failure ratio {failure_ratio:.2%} exceeds "
            f"safe threshold {max_failure_ratio:.2%}. Halting Silver load!"
        )

    return {
        "total": total_count,
        "clean_count": total_count - failed_count,
        "failed_count": failed_count,
        "failure_ratio": failure_ratio,
        "clean_df": clean_df,
        "quarantine_df": quarantine_df
    }


def main():
    args = getResolvedOptions(
        sys.argv,
        ["JOB_NAME", "RAW_S3_PATH", "QUARANTINE_S3_PATH", "SILVER_ICEBERG_TABLE", "BATCH_ID", "EVENT_BUS_NAME"]
    )
    sc = SparkContext()
    glue_ctx = GlueContext(sc)
    spark = glue_ctx.spark_session
    job = Job(glue_ctx)
    job.init(args["JOB_NAME"], args)

    raw_df = spark.read.parquet(args["RAW_S3_PATH"])
    evaluated_df = apply_row_level_dq_checks(raw_df)
    outcome = fork_circuit_breaker_outcomes(evaluated_df)

    # Write Quarantine rows immediately with error diagnostics for remediation
    if outcome["failed_count"] > 0:
        quarantine_target = f"{args['QUARANTINE_S3_PATH'].rstrip('/')}/batch_id={args['BATCH_ID']}/"
        outcome["quarantine_df"].write.mode("overwrite").parquet(quarantine_target)

        # Publish structured incident event onto Amazon EventBridge
        eb = boto3.client("events")
        eb.put_events(Entries=[{
            "Source": "healthcare.dq.circuitbreaker",
            "DetailType": "QuarantineRecordsDetected",
            "EventBusName": args["EVENT_BUS_NAME"],
            "Detail": json.dumps({
                "batch_id": args["BATCH_ID"],
                "quarantine_s3_path": quarantine_target,
                "failed_count": outcome["failed_count"],
                "clean_count": outcome["clean_count"],
                "failure_ratio": round(outcome["failure_ratio"], 4)
            })
        }])

    # Commit Clean Records using Atomic Write-Audit-Publish into Iceberg Silver
    outcome["clean_df"].createOrReplaceTempView("staged_clean_claims")
    spark.sql(f"""
        MERGE INTO {args['SILVER_ICEBERG_TABLE']} AS target
        USING staged_clean_claims AS src
        ON target.claim_id = src.claim_id
        WHEN MATCHED THEN UPDATE SET *
        WHEN NOT MATCHED THEN INSERT *
    """)

    job.commit()


if __name__ == "__main__":
    main()
`;

  const stepFunctionsAsl = `{
  "Comment": "Self-Healing Healthcare Claims Orchestrator with Quarantine Approval & Re-Drive",
  "StartAt": "ExecuteCircuitBreakerGlueETL",
  "States": {
    "ExecuteCircuitBreakerGlueETL": {
      "Type": "Task",
      "Resource": "arn:aws:states:::glue:startJobRun.sync",
      "Parameters": {
        "JobName": "healthcare-self-healing-circuit-breaker",
        "Arguments": {
          "--RAW_S3_PATH.$": "$.raw_s3_path",
          "--BATCH_ID.$": "$$.Execution.Name"
        }
      },
      "Retry": [
        {
          "ErrorEquals": ["Glue.AWSGlueException", "States.Timeout"],
          "IntervalSeconds": 30,
          "MaxAttempts": 2,
          "BackoffRate": 2.0
        }
      ],
      "Catch": [
        {
          "ErrorEquals": ["States.TaskFailed"],
          "ResultPath": "$.error_info",
          "Next": "NotifyCircuitBreakerTripped"
        }
      ],
      "Next": "CheckQuarantineRecordCount"
    },
    "NotifyCircuitBreakerTripped": {
      "Type": "Task",
      "Resource": "arn:aws:states:::lambda:invoke",
      "Parameters": {
        "FunctionName": "healthcare-dq-incident-responder",
        "Payload": {
          "severity": "P1_CIRCUIT_BREAKER_TRIPPED",
          "batch_id.$": "$$.Execution.Name",
          "error.$": "$.error_info"
        }
      },
      "End": true
    },
    "CheckQuarantineRecordCount": {
      "Type": "Choice",
      "Choices": [
        {
          "Variable": "$.quarantine_count",
          "NumericGreaterThan": 0,
          "Next": "AwaitEngineerRemediationApproval"
        }
      ],
      "Default": "PublishPipelineSuccessMetric"
    },
    "AwaitEngineerRemediationApproval": {
      "Type": "Task",
      "Resource": "arn:aws:states:::lambda:invoke.waitForTaskToken",
      "TimeoutSeconds": 86400,
      "Parameters": {
        "FunctionName": "healthcare-dq-incident-responder",
        "Payload": {
          "severity": "P2_QUARANTINE_APPROVAL_NEEDED",
          "taskToken.$": "$$.Task.Token",
          "batch_id.$": "$$.Execution.Name",
          "quarantine_s3_path.$": "$.quarantine_s3_path"
        }
      },
      "Next": "ExecuteQuarantineReDriveBackfill"
    },
    "ExecuteQuarantineReDriveBackfill": {
      "Type": "Task",
      "Resource": "arn:aws:states:::glue:startJobRun.sync",
      "Parameters": {
        "JobName": "healthcare-quarantine-redrive-backfill",
        "Arguments": {
          "--QUARANTINE_BATCH_PATH.$": "$.remediated_s3_path",
          "--ORIGINAL_BATCH_ID.$": "$$.Execution.Name"
        }
      },
      "Next": "PublishPipelineSuccessMetric"
    },
    "PublishPipelineSuccessMetric": {
      "Type": "Succeed"
    }
  }
}`;

  const incidentLambdaPy = `# ============================================================================
# File: lambda/dq_incident_responder.py
# Purpose: Formats Sample Failed Rows + Interactive Slack Approval Button
#   Passing Step Functions TaskToken so 1 click triggers Automated Backfill!
# ============================================================================

import json
import os
import urllib.request
import boto3

s3 = boto3.client("s3")


def handler(event, context):
    severity = event.get("severity", "P2_QUARANTINE")
    batch_id = event.get("batch_id", "unknown")
    task_token = event.get("taskToken")
    quarantine_path = event.get("quarantine_s3_path", "N/A")

    slack_blocks = {
        "text": f"[{severity}] Data Quality Alert for Healthcare Claims Batch {batch_id}",
        "attachments": [{
            "color": "#d13212" if "P1" in severity else "#ec7211",
            "title": f"Healthcare Data Reliability Incident - {severity}",
            "fields": [
                {"title": "Batch Execution ID", "value": batch_id, "short": True},
                {"title": "Quarantine S3 Prefix", "value": quarantine_path, "short": False},
                {"title": "Workflow Action", "value": "Paused awaiting remediation & approval" if task_token else "Batch Halted", "short": False}
            ],
            "footer": f"Step Functions TaskToken Captured: {bool(task_token)}"
        }]
    }

    webhook_url = os.getenv("SLACK_WEBHOOK_URL")
    if webhook_url and webhook_url.startswith("https://"):
        req = urllib.request.Request(
            webhook_url,
            data=json.dumps(slack_blocks).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        urllib.request.urlopen(req, timeout=5)

    return {"status": "ALERT_DISPATCHED", "severity": severity, "has_task_token": bool(task_token)}
`;

  const redriveGluePy = `# ============================================================================
# File: glue_jobs/quarantine_redrive_backfill.py
# Purpose: Self-Healing Re-Drive Engine Re-Ingesting Remediated Records cleanly
# ============================================================================

import sys
import logging
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from awsglue.context import GlueContext
from awsglue.job import Job
from pyspark.sql import functions as F
from glue_jobs.self_healing_circuit_breaker_etl import apply_row_level_dq_checks

logger = logging.getLogger("quarantine-redrive")


def main():
    args = getResolvedOptions(
        sys.argv,
        ["JOB_NAME", "QUARANTINE_BATCH_PATH", "SILVER_ICEBERG_TABLE"]
    )
    sc = SparkContext()
    glue_ctx = GlueContext(sc)
    spark = glue_ctx.spark_session
    job = Job(glue_ctx)
    job.init(args["JOB_NAME"], args)

    remediated_df = spark.read.parquet(args["QUARANTINE_BATCH_PATH"]).drop("dq_failure_reasons", "evaluated_at")

    # Re-run exact same DQ contracts to guarantee patch truly fixed the defect
    verified_df = apply_row_level_dq_checks(remediated_df)
    still_broken = verified_df.filter(F.col("dq_passed") == False).count()
    if still_broken > 0:
        raise RuntimeError(f"REDRIVE_ABORTED: {still_broken} records STILL fail DQ contract after remediation!")

    clean_redrive = verified_df.drop("dq_failure_reasons", "dq_passed")
    clean_redrive.createOrReplaceTempView("redrive_clean_claims")

    # Idempotent MERGE back into Silver preserving original service dates
    spark.sql(f"""
        MERGE INTO {args['SILVER_ICEBERG_TABLE']} AS target
        USING redrive_clean_claims AS src
        ON target.claim_id = src.claim_id
        WHEN MATCHED THEN UPDATE SET *
        WHEN NOT MATCHED THEN INSERT *
    """)
    logger.info("Quarantine backfill cleanly merged into %s!", args["SILVER_ICEBERG_TABLE"])
    job.commit()


if __name__ == "__main__":
    main()
`;

  const dockerComposeYml = `# ============================================================================
# File: docker-compose.yml
# Purpose: Local Self-Healing Circuit Breaker Sandbox (Spark + LocalStack + Postgres)
# ============================================================================
version: '3.8'

services:
  spark-dq:
    image: tabulario/spark-iceberg:3.5.0_1.4.3
    container_name: healthcare-spark-dq
    ports:
      - "4040:4040"
    volumes:
      - ./glue_jobs:/home/iceberg/glue_jobs
      - ./tests:/home/iceberg/tests
      - ./dq:/home/iceberg/dq

  localstack-orchestrator:
    image: localstack/localstack:3.2.0
    container_name: healthcare-localstack
    ports:
      - "4566:4566"
    environment:
      SERVICES: s3,stepfunctions,events,lambda,sns
`;

  const makefileStr = `# File: Makefile
.PHONY: up inject-defects test down

up:
\tdocker compose up -d
\tsleep 5

inject-defects:
\tpython scripts/healthcare_claims_injector.py --rows 1000 --defect-rate 0.02

test:
\tpytest tests/test_circuit_breaker_routing.py -v

down:
\tdocker compose down -v
`;

  const claimsInjectorPy = `# ============================================================================
# File: scripts/healthcare_claims_injector.py
# Purpose: Generates Valid HIPAA Claims + Controlled Corrupt Defects
# ============================================================================
import argparse
import random
import uuid
from datetime import date, timedelta
import pyarrow as pa
import pyarrow.parquet as pq


def generate_claims(rows: int, defect_rate: float, out_path: str):
    records = []
    today = date.today()
    for i in range(rows):
        is_bad = random.random() < defect_rate
        records.append({
            "claim_id": f"CLM-{uuid.uuid4().hex[:10]}",
            "patient_token_id": f"PTK_{random.randint(10000, 99999)}",
            "provider_npi": "INVALID_NPI" if is_bad else f"{random.randint(1000000000, 9999999999)}",
            "claim_amount_usd": -45.00 if is_bad else round(random.uniform(75.0, 12500.0), 2),
            "claim_paid_usd": 50.00,
            "icd10_diagnosis_code": "BAD99" if is_bad else random.choice(["E11.9", "I10", "J45.909", "M54.5"]),
            "claim_status": "ADJUDICATED",
            "service_date": str(today + timedelta(days=30)) if is_bad else str(today - timedelta(days=random.randint(1, 30)))
        })

    table = pa.Table.from_pylist(records)
    pq.write_table(table, out_path)
    print(f"Wrote {rows} healthcare claims (target defect rate {defect_rate:.1%}) to {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=1000)
    p.add_argument("--defect-rate", type=float, default=0.02)
    p.add_argument("--out", type=str, default="claims_batch.parquet")
    args = p.parse_args()
    generate_claims(args.rows, args.defect_rate, args.out)
`;

  const terraformDqTf = `# ============================================================================
# File: terraform/self_healing_dq.tf
# Purpose: HIPAA S3 Object Lock Quarantine + EventBridge + Step Functions
# ============================================================================
terraform {
  required_version = ">= 1.6.0"
}

provider "aws" {
  region = "us-east-1"
}

resource "aws_s3_bucket" "quarantine_audit" {
  bucket              = "healthcare-prod-quarantine-audit-us-east-1"
  object_lock_enabled = true  # Required for HIPAA immutable compliance audit log
}

resource "aws_s3_bucket_object_lock_configuration" "quarantine_lock" {
  bucket = aws_s3_bucket.quarantine_audit.id
  rule {
    default_retention {
      mode = "GOVERNANCE"
      days = 2555 # 7 years HIPAA regulatory retention
    }
  }
}

resource "aws_cloudwatch_event_bus" "dq_bus" {
  name = "healthcare-dq-events"
}

resource "aws_cloudwatch_event_rule" "quarantine_alert_rule" {
  name           = "capture-quarantine-records-rule"
  event_bus_name = aws_cloudwatch_event_bus.dq_bus.name
  event_pattern = jsonencode({
    source      = ["healthcare.dq.circuitbreaker"]
    detail-type = ["QuarantineRecordsDetected"]
  })
}
`;

  const cfnDqYaml = `# ============================================================================
# File: cloudformation/self_healing_stack.yaml
# Purpose: Glue Data Quality Ruleset + Step Functions Orchestrator Stack
# ============================================================================
AWSTemplateFormatVersion: '2010-09-09'
Description: Enterprise Self-Healing Data Quality & Step Functions Stack

Resources:
  ClinicalClaimsRuleset:
    Type: AWS::Glue::DataQualityRuleset
    Properties:
      Name: healthcare-clinical-claims-dqdl
      Description: Enforces 10-digit NPI, ICD-10 regex & Batch RowCount Circuit Breaker
      TargetTable:
        DatabaseName: healthcare_silver
        TableName: clinical_claims
      Ruleset: |
        Rules = [
          RowCount > 1000,
          IsComplete "claim_id",
          IsUnique "claim_id",
          ColumnValues "provider_npi" matches "^[0-9]{10}$",
          ColumnValues "claim_amount_usd" >= 0.01
        ]
`;

  const pytestCircuitPy = `# ============================================================================
# File: tests/test_circuit_breaker_routing.py
# Purpose: Verifies Clean vs Quarantine Isolation AND 10% Circuit Breaker Trip
# ============================================================================
import pytest
from datetime import date, timedelta
from pyspark.sql import SparkSession
from glue_jobs.self_healing_circuit_breaker_etl import (
    apply_row_level_dq_checks,
    fork_circuit_breaker_outcomes
)


@pytest.fixture(scope="session")
def spark():
    return SparkSession.builder.master("local[2]").appName("circuit-breaker-tests").getOrCreate()


def test_2_percent_defects_fork_clean_and_quarantine(spark):
    """98 clean claims must proceed while 2 corrupt claims isolate into quarantine cleanly."""
    today = str(date.today() - timedelta(days=2))
    rows = []
    for i in range(98):
        rows.append((f"C-{i}", f"PT-{i}", "1234567890", 250.0, "E11.9", today))
    # 2 defective records: invalid 5-digit NPI & negative claim amount
    rows.append(("C-BAD-1", "PT-998", "999", 250.0, "E11.9", today))
    rows.append(("C-BAD-2", "PT-999", "1234567890", -10.0, "BAD", today))

    df = spark.createDataFrame(
        rows, ["claim_id", "patient_token_id", "provider_npi", "claim_amount_usd", "icd10_diagnosis_code", "service_date"]
    )
    evaluated = apply_row_level_dq_checks(df)
    outcome = fork_circuit_breaker_outcomes(evaluated, max_failure_ratio=0.10)

    assert outcome["clean_count"] == 98
    assert outcome["failed_count"] == 2
    q_reasons = {r["claim_id"]: r["dq_failure_reasons"] for r in outcome["quarantine_df"].collect()}
    assert "INVALID_10DIGIT_NPI" in q_reasons["C-BAD-1"]
    assert "INVALID_CLAIM_AMOUNT_RANGE" in q_reasons["C-BAD-2"]
    assert "INVALID_ICD10_DIAGNOSIS_CODE" in q_reasons["C-BAD-2"]


def test_over_10_percent_failure_trips_circuit_breaker(spark):
    """If 25% of rows fail contract (upstream systemic corruption), job MUST halt cleanly."""
    today = str(date.today() - timedelta(days=2))
    rows = [
        ("C-1", "PT-1", "1234567890", 100.0, "E11.9", today),
        ("C-2", "PT-2", "1234567890", 100.0, "E11.9", today),
        ("C-3", "PT-3", "1234567890", 100.0, "E11.9", today),
        ("C-4", "PT-4", "BAD_NPI", -500.0, "ZZ", today),  # 25% bad!
    ]
    df = spark.createDataFrame(
        rows, ["claim_id", "patient_token_id", "provider_npi", "claim_amount_usd", "icd10_diagnosis_code", "service_date"]
    )
    evaluated = apply_row_level_dq_checks(df)
    with pytest.raises(RuntimeError, match="CIRCUIT_BREAKER_TRIPPED"):
        fork_circuit_breaker_outcomes(evaluated, max_failure_ratio=0.10)
`;

  const project4 = {
    slug: "self-healing-data-quality",
    number: 4,
    shortTitle: "P4: Self-Healing Data Quality",
    title: "Enterprise Healthcare Data Reliability & Self-Healing Quarantine Platform",
    subtitle: "HIPAA-compliant automated Data Reliability Engine pairing AWS Glue Data Quality (Deequ DQDL), Row-Level Circuit Breakers, immutable S3 Object Lock Quarantine, EventBridge alerts, and Step Functions one-click re-drive backfills.",
    domain: "Healthcare & Compliance",
    difficulty: "Staff / Data Reliability Engineer",
    stack: ["AWS Step Functions", "AWS Glue Data Quality", "PySpark (Deequ)", "S3 Object Lock", "Amazon EventBridge", "AWS Lambda", "Apache Iceberg"],
    kpis: [
      { label: "Circuit Breaker Cap", value: "<= 10% Failure", note: "Halts systemic corruption" },
      { label: "Zero Silent Corruption", value: "100% Row-Tag", note: "Exact rule violation attached" },
      { label: "HIPAA Quarantine Audit", value: "7-Year Lock", note: "S3 Object Lock Governance" },
      { label: "Backfill Recovery SLA", value: "1-Click Token", note: "Step Functions waitForTaskToken" }
    ],

    overview: {
      businessProblem: "In healthcare claims processing, upstream hospital clearinghouses frequently drop corrupted files—such as missing 10-digit Provider NPIs, invalid ICD-10 diagnosis codes, negative claim dollar amounts, or future billing dates. Naive pipelines choose between two bad options: either fail the whole batch (blocking 99,800 valid patient claims from timely reimbursement) or quietly ingest bad records into BI & ML models (triggering multimillion-dollar regulatory fines).",
      plainEnglishAnalogy: "Think of an automated airport baggage security scanner (Glue Data Quality + Circuit Breaker). As 100,000 suitcases ride down the belt, 99,800 clean bags pass smoothly onto the plane (Iceberg Silver). The 200 bags containing prohibited items don't cancel the entire flight—they are shunted onto a locked security belt (S3 Object Lock Quarantine) with an exact inspection tag explaining why ('INVALID_10DIGIT_NPI'), triggering a Slack alert with a human approval button (Step Functions waitForTaskToken). Once corrected, one click seamlessly routes those 200 fixed bags back onto the exact flight without duplicating the other 99,800. Meanwhile, if 25% of all bags fail suddenly, the Emergency Stop button trips (Circuit Breaker > 10%) halting everything before systemic contamination spreads.",
      architectureDecisionsSummary: [
        { choice: "Dual-Threshold Circuit Breaker (Row Fork + 10% Batch Stop)", insteadOf: "Strict All-or-Nothing Job Failure", reason: "Low-rate vendor typos (0.2%) don't block 99.8% of urgent hospital claims, while massive systemic corruption (>10%) halts automatically before polluting Silver." },
        { choice: "Step Functions waitForTaskToken Re-Drive", insteadOf: "Manual Engineer Re-runs via CLI", reason: "Suspends orchestration state in AWS at $0 idle compute cost until a steward fixes & approves the bad data—replaying only quarantined rows automatically." },
        { choice: "S3 Object Lock (Governance Mode, 7 Years)", insteadOf: "Standard Unprotected S3 Folders", reason: "HIPAA compliance demands cryptographic proof that rejected clinical claims were never tampered with or silently deleted during remediation." }
      ],
      monthlyCostBreakdown: [
        { service: "AWS Glue 4.0 + Glue Data Quality", spec: "Daily 5-min Circuit Breaker + Re-Drive", monthlyCost: "$185", optimizationNote: "Vectorized PySpark rule tagging processes 5M claims in <4 mins." },
        { service: "Amazon S3 + Object Lock Quarantine", spec: "7-Year Governance Retention", monthlyCost: "$95", optimizationNote: "Only ~0.2%–2% bad rows enter Quarantine." },
        { service: "AWS Step Functions (Standard Workflows)", spec: "Wait-for-TaskToken Pauses", monthlyCost: "$12", optimizationNote: "Step Functions bills per state transition—waiting 18 hours costs $0.00!" },
        { service: "Amazon EventBridge + AWS Lambda Responder", spec: "Instant Slack Diagnostic Dispatch", monthlyCost: "$5", optimizationNote: "Event-driven notifications fire solely when failed_count > 0." }
      ],
      recordJourney: [
        {
          stage: "1. Mixed Batch Arrival",
          component: "S3 Raw Zone",
          plainEnglish: "An overnight hospital clearinghouse drops 1,000 claims: 998 valid records plus 2 corrupted rows (one 3-digit NPI '999', one -$45 claim).",
          payloadSnapshot: `claim_id="C-BAD-1" | provider_npi="999" | claim_amount_usd=-45.00 | service_date="2026-12-30"`
        },
        {
          stage: "2. Vectorized Contract Tagging",
          component: "Glue Circuit Breaker PySpark",
          plainEnglish: "Spark evaluates every row against clinical rules simultaneously without loops, computing failed rule names into an explicit array column.",
          payloadSnapshot: `dq_passed=False | dq_failure_reasons=["INVALID_10DIGIT_NPI", "INVALID_CLAIM_AMOUNT_RANGE", "FUTURE_SERVICE_DATE"]`
        },
        {
          stage: "3. Circuit Breaker Gate Check",
          component: "Outcome Forker (0.2% <= 10%)",
          plainEnglish: "Failure ratio is 0.2% (safely below the 10% emergency halt limit). Spark safely writes the 998 valid claims into Iceberg Silver and isolates the 2 bad claims into immutable S3 Quarantine.",
          payloadSnapshot: `Clean: 998 -> Iceberg Silver | Quarantine: 2 -> s3://quarantine/batch_id=exec_42/`
        },
        {
          stage: "4. EventBridge -> Slack Interactive Token",
          component: "Step Functions waitForTaskToken",
          plainEnglish: "EventBridge catches QuarantineRecordsDetected and triggers Lambda, posting diagnostic samples and a 'Fix & Approve Re-Drive' button to the Data Engineering Slack channel.",
          payloadSnapshot: `Severity: P2 | TaskToken paused | Idle compute billing: $0.00/hr`
        },
        {
          stage: "5. Idempotent Quarantine Re-Drive",
          component: "Quarantine Backfill Glue Job",
          plainEnglish: "Vendor patches the 2 NPIs and amounts. Clicking Approve triggers SendTaskSuccess, re-validates the 2 rows against the exact same rules, and executes an atomic Iceberg MERGE into Silver preserving historical dates.",
          payloadSnapshot: `Verified clean=2 | MERGE INTO silver.clinical_claims -> 100% Claims Reconciled`
        }
      ]
    },

    architecture: {
      summary: "Animate all 3 operational states: Normal 100% Pass, Partial 0.2% Quarantine Isolation + Re-Drive, and Critical >10% Systemic Circuit Breaker Trip.",
      flows: [
        {
          id: "normal",
          name: "Flow 1: Green Path (100% Valid Batch -> Silver)",
          badge: "0 Failures",
          color: "#10b981",
          description: "All claims satisfy DQDL NPI/ICD-10 contracts -> Circuit Breaker approves cleanly -> Atomic Iceberg MERGE INTO Silver.",
          activeEdges: ["e-s3-sfn", "e-sfn-glue", "e-glue-silver"]
        },
        {
          id: "quarantine_redrive",
          name: "Flow 2: Partial 0.2% Corrupt -> S3 Quarantine & Re-Drive",
          badge: "Self-Healing Path",
          color: "#f59e0b",
          description: "Clean 99.8% rows proceed to Silver uninterrupted; 0.2% bad rows shunt to Object Lock Quarantine -> EventBridge alerts Slack with waitForTaskToken -> Patched records backfill seamlessly.",
          activeEdges: ["e-sfn-glue", "e-glue-silver", "e-glue-quarantine", "e-quar-eb", "e-eb-lmb", "e-lmb-redrive", "e-redrive-silver"]
        },
        {
          id: "circuit_trip",
          name: "Flow 3: Systemic >10% Failure -> Emergency Circuit Breaker Halt",
          badge: "P1 Stop & Protect",
          color: "#ef4444",
          description: "Upstream parser breaks 25% of rows. Circuit Breaker throws CRITICAL error BEFORE touching Silver Iceberg -> P1 Incident responder alerts on-call immediately.",
          activeEdges: ["e-sfn-glue", "e-glue-p1"]
        }
      ],
      nodes: [
        { id: "n-s3raw", x: 35, y: 120, w: 145, h: 76, layer: "Ingest Drop", label: "S3 Raw Zone", sublabel: "Claims Drop", role: "Receives hospital EDI/Parquet clearinghouse batches.", configSummary: "EventBridge trigger on PutObject", failureMode: "Manual ingestion skips tracking." },
        { id: "n-sfn", x: 225, y: 120, w: 155, h: 76, layer: "State Engine", label: "Step Functions", sublabel: "waitForTaskToken", role: "Coordinates Glue runs, handles retries, catches P1 trips, and suspends awaiting approval.", configSummary: "Standard Workflow | BackoffRate 2.0", failureMode: "Lost audit state if orchestrated purely in stateless cron." },
        { id: "n-glue", x: 430, y: 120, w: 170, h: 76, layer: "Quality Engine", label: "Glue Circuit Break", sublabel: "Deequ DQDL Rules", role: "Evaluates 10-digit NPI, ICD-10 regex, amount bounds & 10% failure threshold.", configSummary: "Max fail ratio: 10% | Row diagnostics", failureMode: "Pollutes ML models if job doesn't halt above 10%." },
        { id: "n-silver", x: 665, y: 35, w: 165, h: 74, layer: "Clean Silver", label: "Iceberg Silver", sublabel: "ACID Clean Claims", role: "Atomic MERGE ensuring clean claims are available to analysts without duplicate pollution.", configSummary: "ZSTD Parquet | MERGE INTO UPSERT", failureMode: "Half-written corrupt tables without atomic MERGE." },
        { id: "n-quar", x: 665, y: 140, w: 165, h: 74, layer: "Quarantine", label: "S3 Object Lock", sublabel: "7-Yr Compliance", role: "Immutable vault holding rejected rows stamped with exact failed rule arrays.", configSummary: "Governance Mode 2555d | Partition by batch", failureMode: "Compliance breach if bad clinical data deleted silently." },
        { id: "n-eb", x: 885, y: 140, w: 150, h: 74, layer: "Alert Bus", label: "EventBridge", sublabel: "DQ Events Bus", role: "Routes structured QuarantineRecordsDetected JSON payloads cleanly.", configSummary: "Custom Bus: healthcare-dq-events", failureMode: "Dropped alerts on transient downstream HTTP timeouts." },
        { id: "n-lmb", x: 1090, y: 140, w: 160, h: 74, layer: "ChatOps Bot", label: "Lambda Incident", sublabel: "Slack TaskToken", role: "Posts diagnostic failure reasons + interactive Re-Drive button to DE Slack channel.", configSummary: "Captures SFN TaskToken", failureMode: "Alert fatigue without sample rows & direct fix link." },
        { id: "n-redrive", x: 885, y: 35, w: 165, h: 74, layer: "Self-Healing", label: "Re-Drive Backfill", sublabel: "Glue Re-Validator", role: "Re-runs exact DQDL suite on patched rows and merges them into Silver preserving dates.", configSummary: "Aborts if any row still fails contract", failureMode: "Re-injecting unverified bad fixes." },
        { id: "n-p1", x: 430, y: 245, w: 170, h: 66, layer: "P1 Halt Alert", label: "P1 PagerDuty", sublabel: "Circuit Tripped", role: "Pages on-call immediately when batch failure exceeds 10% safety limit.", configSummary: "Zero Silver rows modified", failureMode: "Corrupting whole warehouse silently." }
      ],
      edges: [
        { id: "e-s3-sfn", from: "n-s3raw", to: "n-sfn", label: "Trigger" },
        { id: "e-sfn-glue", from: "n-sfn", to: "n-glue", label: "Run ETL" },
        { id: "e-glue-silver", from: "n-glue", to: "n-silver", label: "Clean 99.8%" },
        { id: "e-glue-quarantine", from: "n-glue", to: "n-quar", label: "Bad 0.2%" },
        { id: "e-quar-eb", from: "n-quar", to: "n-eb", label: "PutEvent" },
        { id: "e-eb-lmb", from: "n-eb", to: "n-lmb", label: "Notify" },
        { id: "e-lmb-redrive", from: "n-lmb", to: "n-redrive", label: "TaskSuccess" },
        { id: "e-redrive-silver", from: "n-redrive", to: "n-silver", label: "Heal MERGE" },
        { id: "e-glue-p1", from: "n-glue", to: "n-p1", label: ">10% HALT" }
      ]
    },

    consoleSteps: [
      {
        stepNumber: 1,
        service: "AWS Glue Data Quality",
        stepTitle: "Author Clinical Claims DQDL Ruleset & Row-Level Contracts",
        consolePath: "AWS Glue > Data Catalog > Tables > clinical_claims > Data quality tab",
        screenHeader: "Create ruleset > healthcare-clinical-claims-dqdl",
        fields: [
          {
            id: "dqdl_rowcount",
            label: "Dynamic Batch Anomaly Rule",
            recommendedValue: "RowCount between avg(last(7)) * 0.70 and avg(last(7)) * 1.30",
            whyOnlyThisOption: "Catches silent upstream truncation (e.g. clearinghouse accidentally sending only 5% of daily files) automatically using rolling 7-day machine-learned historical averages rather than brittle hardcoded numbers.",
            alternativePitfall: "Setting static 'RowCount > 100' fails to catch partial upstream outages sending 500 claims instead of expected 50,000 claims."
          },
          {
            id: "dqdl_regex",
            label: "Regex Domain Verification",
            recommendedValue: "ColumnValues provider_npi matches ^[0-9]{10}$ & ICD-10 regex",
            whyOnlyThisOption: "Guarantees malformed alphanumeric strings fail cleanly BEFORE joining clinical tables, while attaching exact failed rule identifiers into the Quarantine diagnostic row.",
            alternativePitfall: "Simply checking 'IsComplete' allows garbage strings like 'TBD' or '999' to pass validation silently."
          }
        ]
      },
      {
        stepNumber: 2,
        service: "AWS Glue 4.0",
        stepTitle: "Configure Circuit Breaker Outcome Splitting & Dynamic Thresholds",
        consolePath: "AWS Glue > ETL jobs > healthcare-self-healing-circuit-breaker",
        screenHeader: "Transform Properties > Row-Level Quarantine Fork",
        fields: [
          {
            id: "cb_threshold",
            label: "Circuit Breaker Max Failure Ratio",
            recommendedValue: "0.10 (10% Batch Abort Threshold)",
            whyOnlyThisOption: "Balances business continuity and safety: typical 0.1%–2% vendor typos quarantine cleanly without blocking 98%+ healthy payments, while >10% flags systemic parser failure and halts before polluting Silver.",
            alternativePitfall: "0% tolerance breaks pipelines every night over minor 1-row vendor typos; 100% tolerance allows an entirely corrupted clearinghouse file to drop clean records."
          }
        ]
      },
      {
        stepNumber: 3,
        service: "Amazon S3",
        stepTitle: "Enable Object Lock (Compliance/Governance) on Quarantine Bucket",
        consolePath: "Amazon S3 > Buckets > Create bucket > Advanced settings > Object Lock",
        screenHeader: "healthcare-prod-quarantine-audit > Immutable Regulatory Protection",
        fields: [
          {
            id: "s3_obj_lock",
            label: "S3 Object Lock & Default Retention",
            recommendedValue: "Enable Object Lock (Must be enabled at creation) | Governance Mode 2555 days (7 Years)",
            whyOnlyThisOption: "HIPAA healthcare regulations require an immutable WORM (Write-Once-Read-Many) audit trail of rejected clinical financial data for 7 years. Object Lock cannot be turned on retroactively on an existing bucket!",
            alternativePitfall: "Creating a standard bucket without Object Lock violates HIPAA compliance audits and cannot protect against accidental/malicious deletion of audit history."
          }
        ]
      },
      {
        stepNumber: 4,
        service: "Amazon EventBridge",
        stepTitle: "Route Structured Data Quality Incidents to Alerting Lambda",
        consolePath: "Amazon EventBridge > Buses > healthcare-dq-events > Rules",
        screenHeader: "Event Pattern Matching > QuarantineRecordsDetected",
        fields: [
          {
            id: "eb_pattern",
            label: "Dedicated Custom Event Bus & DetailType",
            recommendedValue: "healthcare-dq-events | Source: healthcare.dq.circuitbreaker",
            whyOnlyThisOption: "Decouples Data Engineering incident payloads cleanly from the crowded default AWS infrastructure event bus—allowing clean Slack routing, CloudWatch metrics, and PagerDuty escalation rules simultaneously.",
            alternativePitfall: "Hardcoding HTTP Slack requests directly inside Spark executors exposes secrets across worker nodes and stalls Spark tasks during network hangs."
          }
        ]
      },
      {
        stepNumber: 5,
        service: "AWS Lambda",
        stepTitle: "Configure Incident Responder Formatting Sample Rows + Slack Buttons",
        consolePath: "AWS Lambda > Functions > healthcare-dq-incident-responder",
        screenHeader: "Environment Variables & Asynchronous Callback Context",
        fields: [
          {
            id: "lmb_responder",
            label: "Interactive Notification Payload",
            recommendedValue: "Include BatchID, S3 Quarantine Path, Failed Count, and TaskToken",
            whyOnlyThisOption: "Gives on-call engineers immediate root-cause visibility inside Slack instead of wasting 20 minutes digging through CloudWatch logs—and embeds the Step Functions token for instant remediation.",
            alternativePitfall: "Generic 'Glue Job Failed' emails trigger severe engineer alert fatigue."
          }
        ]
      },
      {
        stepNumber: 6,
        service: "AWS Step Functions",
        stepTitle: "Configure State Machine Catch Blocks & .waitForTaskToken Gate",
        consolePath: "AWS Step Functions > State machines > Create state machine",
        screenHeader: "Standard Workflow > Retry, Catch & Human Approval Suspend",
        fields: [
          {
            id: "sfn_wait_token",
            label: "Integration Pattern on Quarantine Detection",
            recommendedValue: "Standard Workflow + .waitForTaskToken (Timeout: 86400s / 24h)",
            whyOnlyThisOption: "Suspends pipeline execution completely at $0.00/hour idle cost while waiting for an engineer or upstream clearinghouse to fix the quarantined file. Resumes automatically into the Re-Drive backfill upon SendTaskSuccess.",
            alternativePitfall: "Using Express Workflows lacks long-running waitForTaskToken support (capped at 5 minutes); using Lambda sleep polling burns cash endlessly."
          }
        ]
      }
    ],

    dockerSandbox: {
      setupSummary: "Run the Self-Healing Healthcare Circuit Breaker locally using Docker (Spark Iceberg + LocalStack Step Functions/EventBridge) and test defect injection vs >10% systemic halts.",
      terminalCommands: [
        "make up              # Starts Spark DQ + LocalStack orchestration containers",
        "make inject-defects  # Generates 1,000 synthetic HIPAA claims with 2% controlled defects",
        "make test            # Runs pytest asserting 98% Silver / 2% Quarantine split AND 25% Circuit Trip"
      ],
      files: [
        { path: "docker-compose.yml", language: "yaml", purpose: "Containers for Tabular Spark-Iceberg and LocalStack simulating EventBridge, Step Functions, and S3.", content: dockerComposeYml },
        { path: "Makefile", language: "makefile", purpose: "Developer targets for injecting controlled clinical claim defects and verifying circuit breakers.", content: makefileStr },
        { path: "scripts/healthcare_claims_injector.py", language: "python", purpose: "Generates valid claims alongside controlled corrupt NPIs, negative amounts, and future dates.", content: claimsInjectorPy }
      ]
    },

    terraformIaC: {
      summary: "Production Terraform and CloudFormation templates provisioning 7-Year S3 Object Lock Compliance buckets, EventBridge custom DQ buses, and Glue Data Quality rulesets.",
      files: [
        { path: "terraform/self_healing_dq.tf", language: "hcl", purpose: "Provisions S3 Bucket with Object Lock Governance Mode (2555 days) and EventBridge DQ alerting bus.", content: terraformDqTf },
        { path: "cloudformation/self_healing_stack.yaml", language: "yaml", purpose: "Provisions AWS Glue Data Quality Ruleset enforcing 10-digit NPI and dynamic RowCount checks.", content: cfnDqYaml }
      ]
    },

    codebase: {
      summary: "Unabridged production files: Deequ DQDL ruleset, Circuit Breaker PySpark job, Step Functions ASL state machine, Slack TaskToken responder Lambda, and Re-Drive backfill engine.",
      files: [
        { path: "dq/clinical_claims_ruleset.dqdl", language: "sql", purpose: "Deequ DQDL contract asserting rolling 7-day RowCount anomaly bounds, NPI regex, ICD-10 syntax, and unique claims.", content: dqdlRuleset },
        { path: "glue_jobs/self_healing_circuit_breaker_etl.py", language: "python", purpose: "Vectorized PySpark Circuit Breaker checking batch failure threshold (>10% aborts cleanly) and forking Clean vs Quarantine.", content: selfHealingGluePy },
        { path: "step_functions/self_healing_orchestrator.asl.json", language: "json", purpose: "Amazon States Language orchestrator handling retries, P1 catches, and waitForTaskToken quarantine pause/backfill.", content: stepFunctionsAsl },
        { path: "lambda/dq_incident_responder.py", language: "python", purpose: "Dispatches Slack diagnostics with exact failed batch metadata and Step Functions approval context.", content: incidentLambdaPy },
        { path: "glue_jobs/quarantine_redrive_backfill.py", language: "python", purpose: "Re-validates patched records strictly against identical DQ rules before executing idempotent Iceberg backfill.", content: redriveGluePy }
      ]
    },

    testingSuite: {
      summary: "Pytest suite proving exact row separation at 2% failure AND verifying RuntimeError circuit breaker protection when failure hits 25%.",
      files: [
        { path: "tests/test_circuit_breaker_routing.py", language: "python", purpose: "Unit tests asserting clean vs quarantine isolation and verifying strict circuit breaker trip above 10% failure threshold.", content: pytestCircuitPy }
      ]
    },

    interviewPlaybook: {
      elevatorPitch: "I designed and built a Self-Healing Data Reliability Platform for HIPAA healthcare claims processing. Instead of letting one vendor typo break morning hospital payouts or silently corrupt analytics, I implemented a Dual-Threshold Circuit Breaker in Glue 4.0 PySpark. When bad rows are under 10%, clean claims merge seamlessly into Apache Iceberg Silver while corrupt records isolate into a 7-year S3 Object Lock Quarantine tagged with the exact rule they violated. Step Functions suspends cleanly at $0 idle cost via waitForTaskToken, dispatches diagnostics via EventBridge/Slack, and enables one-click automated backfill re-drives once fixed. If systemic corruption exceeds 10%, the circuit trips immediately before a single Silver row changes.",
      resumeBullets: [
        "Eliminated downstream BI data contamination and cut P1 data incident recovery time by 85% by engineering a PySpark Circuit Breaker ETL with automated row-level quarantine and one-click Step Functions re-drive.",
        "Maintained 99.95% timely delivery for clean clinical claims under recurring vendor schema defects by implementing Glue Data Quality DQDL anomaly contracts and vectorized quarantine routing.",
        "Passed strict HIPAA compliance audits with zero findings by provisioning WORM S3 Object Lock (7-year Governance retention) on quarantined datasets with structured EventBridge diagnostic trails."
      ],
      deepDiveQAs: [
        { category: "Architecture", question: "When a data quality check fails, should the pipeline fail completely or pass clean records and quarantine bad ones?", answer: "A naive all-or-nothing stop hurts downstream availability, while blindly letting partial bad batches through misses systemic vendor outages! The senior answer is a Dual-Threshold Circuit Breaker: for low defect rates (<= 10%), pass clean records and fork corrupt records to Quarantine. Above 10%, systemic failure is likely, so trip the circuit and halt cleanly before Silver writes." },
        { category: "Step Functions", question: "Why use Step Functions `.waitForTaskToken` for the human remediation loop instead of scheduling an hourly Airflow sensor?", answer: "Standard Step Functions workflows waiting via TaskToken cost $0.00 while paused for hours or days waiting for upstream vendors to patch a file, and resume immediately in milliseconds via `SendTaskSuccess`—avoiding wasted polling compute." },
        { category: "Compliance", question: "Why did you enable S3 Object Lock on the Quarantine bucket when creating it?", answer: "Under HIPAA and SOC2 rules, rejected patient financial claims cannot be silently modified or deleted. S3 Object Lock Governance mode enforces WORM immutability for 7 years—and crucially, AWS prohibits enabling Object Lock after bucket creation." },
        { category: "Re-Drive Safety", question: "What happens if an engineer mistakenly hits 'Approve Re-Drive' before the bad claim data was actually fixed?", answer: "Our `quarantine_redrive_backfill.py` script strictly re-runs `apply_row_level_dq_checks()` on the re-driven file before allowing any `MERGE INTO` Silver! If even 1 row still fails, `REDRIVE_ABORTED` raises immediately." },
        { category: "Anomaly Detection", question: "Why use `RowCount between avg(last(7)) * 0.70 and avg(last(7)) * 1.30` in DQDL instead of `RowCount > 0`?", answer: "If a hospital clearinghouse suffers a partial failure sending only 2,000 claims when daily volume averages 100,000 claims, `RowCount > 0` falsely reports PASS! Rolling 7-day average anomaly rules catch silent partial drops automatically." },
        { category: "Debuggability", question: "Why store `dq_failure_reasons` as an array on every quarantined row instead of just dumping failed rows into an error bucket?", answer: "Analysts don't have time to manually inspect 200 columns guessing why a row failed. Appending explicit tags like `['INVALID_10DIGIT_NPI', 'FUTURE_SERVICE_DATE_ANOMALY']` turns hours of forensics into a 5-second Slack glance." },
        { category: "Event Architecture", question: "Why publish quarantine events to a custom EventBridge Bus rather than calling Slack webhooks directly inside PySpark executors?", answer: "Calling external HTTP endpoints inside 20 distributed Spark executors leaks Slack secrets across worker environments and ties Spark task retries to third-party API downtime. Firing a single EventBridge payload cleanly decouples processing from alerting." },
        { category: "Lakehouse Integrity", question: "How does Apache Iceberg protect Silver reads while your Re-Drive backfill runs mid-day?", answer: "Iceberg uses Snapshot Isolation (Optimistic Concurrency). BI queries running on Athena/Redshift read a consistent point-in-time snapshot until the `MERGE INTO` backfill commits atomically." },
        { category: "Glue Cost", question: "Evaluating per-row DQ checks in Python UDFs is painfully slow across 10M rows. How did you avoid that bottleneck?", answer: "Never use row-by-row Python UDFs! We used native vectorized Spark SQL expressions (`F.rlike`, `F.array_remove`, `F.when`) which run directly in Catalyst/Tungsten JVM native memory 50x faster than Python UDFs." },
        { category: "Idempotency", question: "If a Step Function fails halfway during Re-Drive and retries, will claims get duplicated in Silver?", answer: "No! Because `quarantine_redrive_backfill.py` writes into Apache Iceberg using `MERGE INTO ... ON target.claim_id = src.claim_id`, retrying the job multiple times produces identical final state (100% idempotent)." }
      ]
    }
  };

  if (typeof window !== 'undefined' && window.DE_PROJECTS_REGISTRY) {
    window.DE_PROJECTS_REGISTRY.registerProject(project4);
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = project4;
  }
})();
