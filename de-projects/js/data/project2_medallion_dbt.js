/**
 * Project 2: Enterprise Multi-Vendor E-Commerce Medallion Lakehouse
 * Complete Production Codebase, dbt Models, SCD2 Snapshots, Airflow DAG & Documentation
 */

(function () {
  'use strict';

  const glueBronzeToSilverPy = `# ============================================================================
# File: glue_jobs/bronze_to_silver_iceberg.py
# Purpose: AWS Glue 4.0 PySpark Job (Raw Vendor JSON/CSV -> Iceberg Silver)
# Features:
#   - Schema normalization across heterogeneous vendor webhook formats
#   - Deterministic SHA-256 PII masking for GDPR/CCPA compliance
#   - Intra-batch deduplication & Atomic Iceberg MERGE INTO
# ============================================================================

import sys
import logging
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from awsglue.context import GlueContext
from awsglue.job import Job
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("medallion-bronze-to-silver")


def normalize_vendor_orders(raw_df: DataFrame, pii_salt: str) -> tuple[DataFrame, DataFrame]:
    """
    Standardizes heterogeneous vendor order payloads into unified Silver schema.
    Splits invalid/corrupt records into a quarantine DataFrame.
    """
    standardized = raw_df.select(
        F.coalesce(F.col("order_id"), F.col("vendor_tx_ref")).cast("string").alias("order_id"),
        F.coalesce(F.col("customer_email"), F.col("buyer_mail")).cast("string").alias("raw_email"),
        F.col("customer_id").cast("long").alias("customer_id"),
        F.col("vendor_code").cast("string").alias("vendor_code"),
        F.coalesce(F.col("product_sku"), F.col("item_code")).cast("string").alias("product_sku"),
        F.col("quantity").cast("int").alias("quantity"),
        F.round(F.col("unit_price").cast("double"), 2).alias("unit_price_usd"),
        F.upper(F.trim(F.col("currency"))).alias("currency"),
        F.upper(F.trim(F.col("order_status"))).alias("order_status"),
        F.col("shipping_city").cast("string").alias("shipping_city"),
        F.col("shipping_country").cast("string").alias("shipping_country"),
        F.to_timestamp(F.col("event_timestamp")).alias("event_ts"),
        F.to_timestamp(F.col("updated_at")).alias("updated_ts"),
        F.current_timestamp().alias("ingested_at")
    )

    is_clean = (
        F.col("order_id").isNotNull() &
        F.col("customer_id").isNotNull() &
        (F.col("quantity") > 0) &
        (F.col("unit_price_usd") >= 0.0) &
        F.col("event_ts").isNotNull()
    )

    clean_df = (
        standardized.filter(is_clean)
        .withColumn("email_sha256", F.sha2(F.concat(F.lower(F.trim(F.col("raw_email"))), F.lit(pii_salt)), 256))
        .withColumn("gross_order_usd", F.round(F.col("quantity") * F.col("unit_price_usd"), 2))
        .withColumn("order_date", F.to_date(F.col("event_ts")))
        .drop("raw_email")
    )

    quarantine_df = standardized.filter(~is_clean).withColumn(
        "rejection_reason",
        F.when(F.col("order_id").isNull(), "MISSING_ORDER_ID")
        .when(F.col("quantity") <= 0, "NON_POSITIVE_QUANTITY")
        .when(F.col("unit_price_usd") < 0, "NEGATIVE_UNIT_PRICE")
        .otherwise("SCHEMA_CONTRACT_FAILURE")
    )

    # Deduplicate keeping newest updated_ts per order_id
    win_spec = Window.partitionBy("order_id").orderBy(F.col("updated_ts").desc_nulls_last(), F.col("ingested_at").desc())
    dedup_clean_df = clean_df.withColumn("_rn", F.row_number().over(win_spec)).filter(F.col("_rn") == 1).drop("_rn")

    return dedup_clean_df, quarantine_df


def merge_into_silver_iceberg(spark, silver_df: DataFrame, target_table: str) -> None:
    if silver_df.isEmpty():
        logger.info("No valid rows in current batch; skipping Iceberg MERGE.")
        return

    silver_df.createOrReplaceTempView("staged_silver_orders")
    spark.sql(f"""
        MERGE INTO {target_table} AS target
        USING staged_silver_orders AS src
        ON target.order_id = src.order_id
        WHEN MATCHED AND src.updated_ts >= target.updated_ts THEN
            UPDATE SET
                target.quantity        = src.quantity,
                target.unit_price_usd  = src.unit_price_usd,
                target.gross_order_usd = src.gross_order_usd,
                target.order_status    = src.order_status,
                target.shipping_city   = src.shipping_city,
                target.updated_ts      = src.updated_ts,
                target.ingested_at     = src.ingested_at
        WHEN NOT MATCHED THEN
            INSERT *
    """)
    logger.info("Successfully executed ACID MERGE INTO %s", target_table)


def main():
    args = getResolvedOptions(
        sys.argv,
        ["JOB_NAME", "BRONZE_PATH", "QUARANTINE_PATH", "SILVER_ICEBERG_TABLE", "PII_SALT"]
    )
    sc = SparkContext()
    glue_ctx = GlueContext(sc)
    spark = glue_ctx.spark_session
    job = Job(glue_ctx)
    job.init(args["JOB_NAME"], args)

    # Read via Glue DynamicFrame so AWS Glue Job Bookmarks track processed S3 files automatically
    bronze_dyf = glue_ctx.create_dynamic_frame.from_options(
        connection_type="s3",
        connection_options={"paths": [args["BRONZE_PATH"]], "recurse": True},
        format="json",
        transformation_ctx="bronze_orders_bookmark_ctx"
    )
    raw_df = bronze_dyf.toDF()

    if not raw_df.isEmpty():
        silver_df, quarantine_df = normalize_vendor_orders(raw_df, args["PII_SALT"])

        if not quarantine_df.isEmpty():
            quarantine_df.write.mode("append").parquet(args["QUARANTINE_PATH"])
            logger.warning("Routed malformed rows to %s", args["QUARANTINE_PATH"])

        merge_into_silver_iceberg(spark, silver_df, args["SILVER_ICEBERG_TABLE"])

    job.commit()


if __name__ == "__main__":
    main()
`;

  const dbtProjectYml = `# ============================================================================
# File: dbt_project/dbt_project.yml
# Purpose: Enterprise dbt Core Medallion Transformation Configuration
# ============================================================================
name: 'ecommerce_medallion_lakehouse'
version: '1.4.0'
config-version: 2

profile: 'ecommerce_athena_iceberg'

model-paths: ["models"]
analysis-paths: ["analyses"]
test-paths: ["tests"]
seed-paths: ["seeds"]
macro-paths: ["macros"]
snapshot-paths: ["snapshots"]

clean-targets:
  - "target"
  - "dbt_packages"

models:
  ecommerce_medallion_lakehouse:
    staging:
      +materialized: view
      +schema: silver_views
    marts:
      +materialized: table
      +table_type: iceberg
      +format: parquet
      +write_compression: zstd
      +schema: gold_analytics
`;

  const dbtProfilesYml = `# ============================================================================
# File: dbt_project/profiles.yml
# Purpose: dbt-athena Adapter Profile with Iceberg Workgroup Cost Caps
# ============================================================================
ecommerce_athena_iceberg:
  target: prod
  outputs:
    prod:
      type: athena
      s3_staging_dir: "s3://ecom-prod-athena-staging-us-east-1/dbt-results/"
      s3_data_dir: "s3://ecom-prod-lakehouse-us-east-1/gold/"
      region_name: "us-east-1"
      database: "awsdatacatalog"
      schema: "gold_analytics"
      work_group: "ecom-dbt-transform-wg"
      threads: 8
      num_retries: 3
      poll_interval: 1.0
`;

  const dbtScd2SnapshotSql = `-- ============================================================================
-- File: dbt_project/snapshots/scd2_dim_customers.sql
-- Purpose: Slow Changing Dimension Type 2 Tracking Full Address & Tier History
-- ============================================================================
{% snapshot scd2_dim_customers %}

{{
    config(
      target_schema='gold_analytics',
      unique_key='customer_id',
      strategy='check',
      check_cols=['shipping_city', 'shipping_country', 'loyalty_tier', 'email_sha256'],
      invalidate_hard_deletes=True
    )
}}

SELECT
    customer_id,
    email_sha256,
    loyalty_tier,
    shipping_city,
    shipping_country,
    updated_ts
FROM {{ source('silver_iceberg', 'silver_customers') }}

{% endsnapshot %}
`;

  const dbtStagingSql = `-- ============================================================================
-- File: dbt_project/models/staging/stg_orders.sql
-- Purpose: Clean staging view standardizing types & filtering cancelled noise
-- ============================================================================
{{ config(materialized='view') }}

SELECT
    order_id,
    customer_id,
    vendor_code,
    product_sku,
    quantity,
    unit_price_usd,
    gross_order_usd,
    currency,
    order_status,
    shipping_city,
    shipping_country,
    event_ts,
    updated_ts,
    order_date,
    -- Generate deterministic surrogate key for star schema joins
    {{ dbt_utils.generate_surrogate_key(['order_id', 'product_sku']) }} AS order_line_sk
FROM {{ source('silver_iceberg', 'silver_orders') }}
WHERE order_status != 'TEST_INTERNAL'
`;

  const dbtFactOrdersSql = `-- ============================================================================
-- File: dbt_project/models/marts/fct_sales_orders.sql
-- Purpose: Gold Kimball Fact Table using Iceberg Incremental MERGE Strategy
--   and Point-in-Time SCD Type 2 Customer Lookup
-- ============================================================================
{{
    config(
        materialized='incremental',
        incremental_strategy='merge',
        unique_key='order_line_sk',
        table_type='iceberg',
        partitioned_by=['month(order_date)'],
        on_schema_change='sync_all_columns'
    )
}}

WITH orders AS (
    SELECT * FROM {{ ref('stg_orders') }}
    {% if is_incremental() %}
      -- Look back 3 days to capture late vendor settlements idempotently
      WHERE updated_ts >= DATE_ADD('day', -3, CURRENT_TIMESTAMP)
    {% endif %}
),

customer_scd2 AS (
    SELECT
        dbt_scd_id       AS customer_version_sk,
        customer_id,
        loyalty_tier     AS customer_tier_at_order_time,
        shipping_country AS customer_country_at_order_time,
        dbt_valid_from,
        COALESCE(dbt_valid_to, TIMESTAMP '9999-12-31 23:59:59') AS dbt_valid_to
    FROM {{ ref('scd2_dim_customers') }}
)

SELECT
    o.order_line_sk,
    o.order_id,
    o.customer_id,
    c.customer_version_sk,
    o.vendor_code,
    o.product_sku,
    o.order_date,
    o.quantity,
    o.unit_price_usd,
    o.gross_order_usd,
    o.order_status,
    COALESCE(c.customer_tier_at_order_time, 'STANDARD') AS loyalty_tier_snapshot,
    o.event_ts,
    o.updated_ts
FROM orders o
LEFT JOIN customer_scd2 c
    ON o.customer_id = c.customer_id
   AND o.event_ts >= c.dbt_valid_from
   AND o.event_ts < c.dbt_valid_to
`;

  const dbtSchemaYml = `# ============================================================================
# File: dbt_project/models/marts/schema.yml
# Purpose: Automated Data Contract Tests Enforced on Every Gold Deployment
# ============================================================================
version: 2

sources:
  - name: silver_iceberg
    database: awsdatacatalog
    schema: silver_db
    tables:
      - name: silver_orders
      - name: silver_customers

models:
  - name: fct_sales_orders
    description: "Gold Kimball Fact table joining orders with point-in-time SCD2 customer snapshots."
    columns:
      - name: order_line_sk
        tests:
          - unique
          - not_null
      - name: order_id
        tests:
          - not_null
      - name: customer_id
        tests:
          - not_null
      - name: gross_order_usd
        tests:
          - not_null
      - name: order_status
        tests:
          - accepted_values:
              values: ['PLACED', 'PAID', 'SHIPPED', 'DELIVERED', 'RETURNED', 'CANCELLED']
`;

  const airflowMedallionDagPy = `# ============================================================================
# File: airflow/dags/ecommerce_medallion_dag.py
# Purpose: Amazon MWAA Airflow DAG Orchestrating Glue 4.0 + dbt + Quality Gates
# ============================================================================

from datetime import datetime, timedelta
from airflow import DAG
from airflow.providers.amazon.aws.operators.glue import GlueJobOperator
from airflow.operators.bash import BashOperator

DEFAULT_ARGS = {
    "owner": "analytics-engineering",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "sla": timedelta(minutes=45)
}

with DAG(
    dag_id="ecommerce_medallion_daily_pipeline",
    default_args=DEFAULT_ARGS,
    schedule_interval="0 */2 * * *",  # Every 2 hours
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["medallion", "glue", "dbt", "iceberg", "scd2"],
) as dag:

    bronze_to_silver_orders = GlueJobOperator(
        task_id="glue_bronze_to_silver_orders",
        job_name="ecom-bronze-to-silver-iceberg",
        script_args={
            "--BRONZE_PATH": "s3://ecom-prod-lakehouse-us-east-1/bronze/orders/",
            "--QUARANTINE_PATH": "s3://ecom-prod-lakehouse-us-east-1/quarantine/orders/",
            "--SILVER_ICEBERG_TABLE": "glue_catalog.silver_db.silver_orders",
            "--PII_SALT": "{{ var.value.GDPR_HASH_SALT }}"
        },
        wait_for_completion=True,
    )

    run_dbt_snapshots = BashOperator(
        task_id="dbt_snapshot_scd2_customers",
        bash_command="cd /usr/local/airflow/dags/dbt_project && dbt snapshot --target prod"
    )

    run_dbt_gold_marts = BashOperator(
        task_id="dbt_build_gold_kimball_marts",
        bash_command="cd /usr/local/airflow/dags/dbt_project && dbt run --select marts --target prod"
    )

    run_dbt_data_contracts = BashOperator(
        task_id="dbt_test_gold_contracts",
        bash_command="cd /usr/local/airflow/dags/dbt_project && dbt test --target prod"
    )

    bronze_to_silver_orders >> run_dbt_snapshots >> run_dbt_gold_marts >> run_dbt_data_contracts
`;

  const dockerComposeYml = `# ============================================================================
# File: docker-compose.yml
# Purpose: Local Medallion Lakehouse Sandbox (MinIO S3 + Spark Iceberg + Postgres + dbt)
# ============================================================================
version: '3.8'

services:
  minio-lakehouse:
    image: minio/minio:RELEASE.2024-01-16T16-07-38Z
    container_name: ecom-minio
    command: server /data --console-address ":9001"
    environment:
      MINIO_ROOT_USER: admin
      MINIO_ROOT_PASSWORD: password123
    ports:
      - "9000:9000"
      - "9001:9001"

  spark-iceberg:
    image: tabulario/spark-iceberg:3.5.0_1.4.3
    container_name: ecom-spark-iceberg
    environment:
      AWS_ACCESS_KEY_ID: admin
      AWS_SECRET_ACCESS_KEY: password123
      AWS_REGION: us-east-1
    ports:
      - "8888:8888"
      - "4040:4040"
    volumes:
      - ./glue_jobs:/home/iceberg/glue_jobs
      - ./tests:/home/iceberg/tests
    depends_on:
      - minio-lakehouse

  postgres-warehouse:
    image: postgres:15-alpine
    container_name: ecom-postgres-dwh
    environment:
      POSTGRES_USER: dbt_user
      POSTGRES_PASSWORD: dbt_password
      POSTGRES_DB: ecommerce_dwh
    ports:
      - "5433:5432"

  dbt-runner:
    image: ghcr.io/dbt-labs/dbt-postgres:1.7.4
    container_name: ecom-dbt-runner
    volumes:
      - ./dbt_project:/usr/app/dbt
    working_dir: /usr/app/dbt
    entrypoint: ["tail", "-f", "/dev/null"]
    depends_on:
      - postgres-warehouse
`;

  const makefileStr = `# File: Makefile
.PHONY: up seed glue-run dbt-build test down

up:
\tdocker compose up -d
\t@echo "Local Lakehouse MinIO + Spark Iceberg + dbt started!"

seed:
\tpython scripts/ecommerce_vendor_generator.py --records 5000

glue-run:
\tdocker exec ecom-spark-iceberg spark-submit /home/iceberg/glue_jobs/bronze_to_silver_iceberg.py

dbt-build:
\tdocker exec ecom-dbt-runner dbt snapshot
\tdocker exec ecom-dbt-runner dbt build

test:
\tpytest tests/test_silver_transforms.py -v

down:
\tdocker compose down -v
`;

  const vendorGeneratorPy = `# ============================================================================
# File: scripts/ecommerce_vendor_generator.py
# Purpose: Multi-Vendor E-Commerce Synthetic Generator (Including Schema Drift)
# ============================================================================
import argparse
import json
import random
import uuid
from datetime import datetime, timezone
import boto3

VENDORS = ["SHOPIFY_EU", "MAGENTO_US", "CUSTOM_ERP_APAC"]
STATUSES = ["PLACED", "PAID", "SHIPPED", "DELIVERED", "RETURNED"]


def generate_batch(num_records: int, output_path: str):
    records = []
    for i in range(num_records):
        vendor = random.choice(VENDORS)
        now = datetime.now(timezone.utc).isoformat()
        # Vendor 3 emits legacy field names ("vendor_tx_ref", "buyer_mail", "item_code")
        if vendor == "CUSTOM_ERP_APAC":
            rec = {
                "vendor_tx_ref": f"ORD-{100000 + i}",
                "buyer_mail": f"customer_{random.randint(1, 500)}@example.com",
                "customer_id": random.randint(1, 500),
                "vendor_code": vendor,
                "item_code": f"SKU-{random.randint(100, 999)}",
                "quantity": random.randint(1, 5) if i % 90 != 0 else -2,  # Inject negative qty defect
                "unit_price": round(random.uniform(15.0, 450.0), 2),
                "currency": "usd",
                "order_status": random.choice(STATUSES),
                "shipping_city": random.choice(["Tokyo", "Singapore", "Mumbai"]),
                "shipping_country": random.choice(["JP", "SG", "IN"]),
                "event_timestamp": now,
                "updated_at": now
            }
        else:
            rec = {
                "order_id": f"ORD-{100000 + i}",
                "customer_email": f"customer_{random.randint(1, 500)}@example.com",
                "customer_id": random.randint(1, 500),
                "vendor_code": vendor,
                "product_sku": f"SKU-{random.randint(100, 999)}",
                "quantity": random.randint(1, 5),
                "unit_price": round(random.uniform(15.0, 450.0), 2),
                "currency": "USD",
                "order_status": random.choice(STATUSES),
                "shipping_city": random.choice(["New York", "London", "Berlin"]),
                "shipping_country": random.choice(["US", "GB", "DE"]),
                "event_timestamp": now,
                "updated_at": now
            }
        records.append(json.dumps(rec))

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\\n".join(records))
    print(f"Generated {num_records} heterogeneous vendor orders at {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=int, default=2000)
    parser.add_argument("--out", type=str, default="bronze_vendor_orders.jsonl")
    args = parser.parse_args()
    generate_batch(args.records, args.out)
`;

  const terraformMedallionTf = `# ============================================================================
# File: terraform/medallion_lakehouse.tf
# Purpose: Production AWS Infrastructure for Medallion Lakehouse + Lake Formation + MWAA
# ============================================================================
terraform {
  required_version = ">= 1.6.0"
}

provider "aws" {
  region = "us-east-1"
}

resource "aws_s3_bucket" "medallion_lakehouse" {
  bucket = "ecom-prod-lakehouse-us-east-1"
}

resource "aws_s3_bucket_lifecycle_configuration" "bronze_lifecycle" {
  bucket = aws_s3_bucket.medallion_lakehouse.id

  rule {
    id     = "bronze-glacier-and-abort-multipart"
    status = "Enabled"
    filter {
      prefix = "bronze/"
    }
    abort_incomplete_multipart_upload {
      days_after_initiation = 3
    }
    transition {
      days          = 90
      storage_class = "GLACIER_IR"
    }
  }
}

resource "aws_glue_catalog_database" "silver_db" {
  name = "silver_db"
}

resource "aws_glue_catalog_database" "gold_db" {
  name = "gold_analytics"
}

resource "aws_athena_workgroup" "dbt_wg" {
  name = "ecom-dbt-transform-wg"
  configuration {
    enforce_workgroup_configuration    = true
    bytes_scanned_cutoff_per_query     = 107374182400 # 100 GB guardrail
    engine_version {
      selected_engine_version = "Athena engine version 3"
    }
    result_configuration {
      output_location = "s3://ecom-prod-athena-staging-us-east-1/dbt-results/"
      encryption_configuration {
        encryption_option = "SSE_S3"
      }
    }
  }
}
`;

  const cfnMedallionYaml = `# ============================================================================
# File: cloudformation/medallion_stack.yaml
# Purpose: AWS Glue 4.0 ETL Job + Data Catalog + Athena Workgroup v3
# ============================================================================
AWSTemplateFormatVersion: '2010-09-09'
Description: Enterprise Medallion Lakehouse Glue 4.0 & Athena Stack

Resources:
  GlueServiceRole:
    Type: AWS::IAM::Role
    Properties:
      RoleName: EcomMedallionGlueRole
      AssumeRolePolicyDocument:
        Version: '2012-10-17'
        Statement:
          - Effect: Allow
            Principal:
              Service: glue.amazonaws.com
            Action: sts:AssumeRole
      ManagedPolicyArns:
        - arn:aws:iam::aws:policy/service-role/AWSGlueServiceRole

  BronzeToSilverGlueJob:
    Type: AWS::Glue::Job
    Properties:
      Name: ecom-bronze-to-silver-iceberg
      Role: !GetAtt GlueServiceRole.Arn
      GlueVersion: '4.0'
      WorkerType: G.1X
      NumberOfWorkers: 10
      Command:
        Name: glueetl
        ScriptLocation: s3://ecom-prod-artifacts/glue_jobs/bronze_to_silver_iceberg.py
        PythonVersion: '3'
      DefaultArguments:
        '--job-bookmark-option': 'job-bookmark-enable'
        '--datalake-formats': 'iceberg'
        '--enable-metrics': 'true'
`;

  const pytestSilverPy = `# ============================================================================
# File: tests/test_silver_transforms.py
# Purpose: PySpark Unit Tests Verifying Multi-Vendor Mapping, PII Hashing & Quarantine
# ============================================================================
import pytest
from datetime import datetime, timezone
from pyspark.sql import SparkSession
from glue_jobs.bronze_to_silver_iceberg import normalize_vendor_orders


@pytest.fixture(scope="session")
def spark():
    return SparkSession.builder.master("local[2]").appName("medallion-tests").getOrCreate()


def test_heterogeneous_vendor_mapping_and_pii_hashing(spark):
    now_iso = "2026-11-14T08:00:00Z"
    rows = [
        # Standard vendor record
        ("ORD-1", None, "alice@test.com", None, 101, "SHOPIFY", "SKU-A", None, 2, 50.0, "usd", "paid", "NYC", "US", now_iso, now_iso),
        # Legacy vendor alias fields + negative quantity (should quarantine)
        (None, "ORD-2", None, "bob@test.com", 102, "LEGACY_ERP", None, "SKU-B", -1, 25.0, "eur", "placed", "Berlin", "DE", now_iso, now_iso),
    ]
    cols = [
        "order_id", "vendor_tx_ref", "customer_email", "buyer_mail", "customer_id",
        "vendor_code", "product_sku", "item_code", "quantity", "unit_price",
        "currency", "order_status", "shipping_city", "shipping_country", "event_timestamp", "updated_at"
    ]
    df = spark.createDataFrame(rows, cols)
    clean_df, quarantine_df = normalize_vendor_orders(df, pii_salt="salt_prod_99")

    assert clean_df.count() == 1
    assert quarantine_df.count() == 1
    clean_row = clean_df.collect()[0]
    assert clean_row["gross_order_usd"] == 100.0
    assert clean_row["currency"] == "USD"
    assert "raw_email" not in clean_df.columns  # Plaintext email must NEVER hit Silver
    assert len(clean_row["email_sha256"]) == 64
    assert quarantine_df.collect()[0]["rejection_reason"] == "NON_POSITIVE_QUANTITY"
`;

  const dbtSingularTestSql = `-- ============================================================================
-- File: dbt_project/tests/assert_revenue_reconciliation.sql
-- Purpose: Singular dbt Test Failing Deployment if Silver vs Gold Revenue Differs
-- ============================================================================
WITH silver_total AS (
    SELECT SUM(gross_order_usd) AS total_usd
    FROM {{ source('silver_iceberg', 'silver_orders') }}
    WHERE order_status != 'TEST_INTERNAL'
),
gold_total AS (
    SELECT SUM(gross_order_usd) AS total_usd
    FROM {{ ref('fct_sales_orders') }}
)
SELECT
    s.total_usd AS silver_usd,
    g.total_usd AS gold_usd,
    ABS(s.total_usd - g.total_usd) AS variance_usd
FROM silver_total s
CROSS JOIN gold_total g
WHERE ABS(COALESCE(s.total_usd, 0) - COALESCE(g.total_usd, 0)) > 0.01
`;

  const geConfigYml = `# ============================================================================
# File: tests/great_expectations_gold_checkpoint.yml
# Purpose: Automated Distribution & Uniqueness Verification on Gold Star Schema
# ============================================================================
name: gold_fct_sales_orders_checkpoint
config_version: 1.0
validations:
  - batch_request:
      datasource_name: athena_gold_ds
      data_asset_name: fct_sales_orders
    expectation_suite_name: ecom_gold_contract_suite
    expectations:
      - expectation_type: expect_column_values_to_be_unique
        kwargs:
          column: order_line_sk
      - expectation_type: expect_column_values_to_be_between
        kwargs:
          column: gross_order_usd
          min_value: 0
          max_value: 250000
`;

  const project2 = {
    slug: "medallion-lakehouse-dbt",
    number: 2,
    shortTitle: "P2: Medallion Lakehouse + dbt",
    title: "Enterprise Multi-Vendor E-Commerce Medallion Lakehouse",
    subtitle: "Multi-vendor schema harmonization, GDPR PII SHA-256 tokenization, SCD Type 2 customer snapshots, and Kimball Star Schema marts built with AWS Glue 4.0, Apache Iceberg, and dbt Core.",
    domain: "E-Commerce & Retail",
    difficulty: "Senior Data / Analytics Engineer",
    stack: ["Amazon S3 Medallion", "AWS Glue 4.0", "Apache Iceberg", "AWS Lake Formation", "dbt Core (Athena)", "SCD Type 2", "Amazon MWAA (Airflow)", "Great Expectations"],
    kpis: [
      { label: "Daily Order Volume", value: "12M Rows/Day", note: "45 TB Total Lakehouse" },
      { label: "Vendor Schema Normalization", value: "3 -> 1 Unified", note: "Shopify, Magento, ERP" },
      { label: "PII Privacy Standard", value: "GDPR SHA-256", note: "Salted hash + Lake Formation" },
      { label: "Historical Auditing", value: "SCD Type 2", note: "Point-in-time joins" }
    ],

    overview: {
      businessProblem: "After acquiring three regional e-commerce subsidiaries, executives could not answer basic questions like 'What was our total global revenue yesterday?' Each vendor dropped files using conflicting column names ('order_id' vs 'vendor_tx_ref'), lowercase currencies, unmasked plaintext customer emails (violating GDPR), and overwritten customer shipping addresses—erasing where high-value customers lived at the exact moment they placed past orders.",
      plainEnglishAnalogy: "Think of a museum curator receiving shipments from three countries packed inside messy crates (Bronze Layer). The curator opens each crate in a cleanroom (AWS Glue Silver Job), strips away sensitive ID cards (hashing plaintext emails into SHA-256), rejects broken shipments into a side repair bin (S3 Quarantine), and files every restored artifact into an indexed vault where changes never overwrite history (Apache Iceberg). Finally, an interior designer (dbt Core) builds pristine exhibition rooms (Kimball Gold Fact & SCD Type 2 Dimension tables) so analysts can inspect what a customer's loyalty tier was *exact to the second* they bought an item six months ago.",
      architectureDecisionsSummary: [
        { choice: "Apache Iceberg Incremental MERGE (dbt)", insteadOf: "Full Table Overwrite Every Run (DROP/CREATE)", reason: "Full rebuilds scan 45 TB every 2 hours ($225/run). Incremental lookback MERGE scans only 3 days of partitions ($0.85/run)." },
        { choice: "dbt Snapshots (SCD Type 2) + Point-In-Time Join", insteadOf: "SCD Type 1 (Overwrite Customer City/Tier)", reason: "If a customer moves from India to Germany today, SCD Type 1 corrupts all historical regional revenue attribution." },
        { choice: "Glue 4.0 Job Bookmarks", insteadOf: "Listing Millions of S3 Keys in Python Every Run", reason: "Automatically tracks processed S3 file prefixes in DynamoDB/Glue state, reducing ingestion startup latency from 12 mins to 10 secs." }
      ],
      monthlyCostBreakdown: [
        { service: "Amazon S3 Storage (45 TB Bronze + Silver + Gold)", spec: "Lifecycle Bronze -> Glacier IR at 90d", monthlyCost: "$640", optimizationNote: "Abort incomplete multipart uploads after 3 days eliminates zombie storage." },
        { service: "AWS Glue 4.0 (G.1X, 10 Workers, Job Bookmarks)", spec: "Runs every 2 hrs (~18 mins/run)", monthlyCost: "$390", optimizationNote: "Auto-scaling drops idle workers between Spark shuffle stages." },
        { service: "Amazon Athena v3 (dbt Core Engine)", spec: "Incremental Lookback + ZSTD Parquet", monthlyCost: "$145", optimizationNote: "100 GB workgroup cutoff prevents accidental SELECT * scans." },
        { service: "Amazon MWAA (mw1.small Environment)", spec: "Managed Apache Airflow Orchestration", monthlyCost: "$350", optimizationNote: "Triggers Glue + dbt build + revenue reconciliation tests automatically." }
      ],
      recordJourney: [
        {
          stage: "1. Raw Vendor Webhook Drop (Bronze)",
          component: "Amazon S3 /bronze/",
          plainEnglish: "An APAC ERP vendor drops a messy JSONL file using non-standard keys ('vendor_tx_ref', 'buyer_mail') and lowercase currency.",
          payloadSnapshot: `{"vendor_tx_ref": "ORD-991", "buyer_mail": "Priya@Mail.com", "vendor_code": "CUSTOM_ERP_APAC", "quantity": 2, "unit_price": 120.5, "currency": "usd"}`
        },
        {
          stage: "2. Cleanroom Normalization & PII Masking (Silver)",
          component: "AWS Glue 4.0 PySpark",
          plainEnglish: "Glue reads only new files via Job Bookmarks, maps alias keys to standard names, upper-cases 'USD', computes gross revenue, and replaces plaintext email with a salted 64-char SHA-256 hash.",
          payloadSnapshot: `order_id="ORD-991" | email_sha256="a3f89b...21c" | gross_order_usd=241.00 | currency="USD" (Plaintext email dropped!)`
        },
        {
          stage: "3. SCD Type 2 Historical Split",
          component: "dbt Snapshot (gold_analytics)",
          plainEnglish: "Customer #101 upgrades from 'SILVER' to 'PLATINUM' loyalty tier. Instead of overwriting 'SILVER', dbt closes the old record with dbt_valid_to = NOW() and inserts a brand new active row.",
          payloadSnapshot: `Row 1: tier=SILVER | valid_to=2026-11-14 08:00  ||  Row 2: tier=PLATINUM | valid_from=2026-11-14 08:00 | valid_to=NULL`
        },
        {
          stage: "4. Gold Kimball Fact Enrichment",
          component: "dbt Incremental MERGE (Iceberg)",
          plainEnglish: "The Gold Fact table joins Order #991 to Customer #101 using exact timestamp boundaries (event_ts BETWEEN valid_from AND valid_to) ensuring accurate historical tier attribution.",
          payloadSnapshot: `order_line_sk="99b8c7..." | customer_version_sk="scd_v2_88" | loyalty_tier_snapshot="PLATINUM" | gross_order_usd=241.00`
        }
      ]
    },

    architecture: {
      summary: "Toggle flows below to inspect normal Bronze->Silver->Gold Medallion promotion, SCD Type 2 historical snapshot splitting, and malformed record quarantine.",
      flows: [
        {
          id: "normal",
          name: "Flow 1: Standard Medallion Promotion (Bronze -> Silver -> Gold)",
          badge: "Every 2 Hours",
          color: "#10b981",
          description: "MWAA triggers Glue 4.0 (via Job Bookmarks) -> Normalizes & merges valid orders into Iceberg Silver -> dbt updates SCD2 customer snapshots and incremental Kimball Gold Fact table.",
          activeEdges: ["e-s3-glue", "e-glue-silver", "e-silver-dbt", "e-dbt-gold", "e-gold-lf"]
        },
        {
          id: "scd2_split",
          name: "Flow 2: Customer Loyalty Upgrade (SCD Type 2 Version Split)",
          badge: "Historical Fidelity",
          color: "#3b82f6",
          description: "dbt Snapshot compares 'check_cols' on Silver Customers, expires old state row with dbt_valid_to timestamp, and preserves point-in-time historical integrity in Gold Marts.",
          activeEdges: ["e-silver-dbt", "e-dbt-scd2", "e-scd2-gold"]
        },
        {
          id: "quarantine",
          name: "Flow 3: Schema Drift / Negative Quantity -> Quarantine",
          badge: "Isolation Protection",
          color: "#ef4444",
          description: "Vendor ERP drops a row with quantity = -2. PySpark normalizer isolates the row into s3://quarantine/orders/ tagged with rejection_reason without poisoning Gold revenue tables.",
          activeEdges: ["e-s3-glue", "e-glue-quarantine"]
        }
      ],
      nodes: [
        { id: "n-s3bronze", x: 35, y: 120, w: 155, h: 76, layer: "Bronze Raw", label: "S3 Raw Zone", sublabel: "3 Vendor Schemas", role: "Stores immutable JSON/CSV drops from Shopify, Magento, and APAC ERP.", configSummary: "Lifecycle -> Glacier IR 90d | Versioning Enabled", failureMode: "Listing entire prefix times out without Glue Bookmarks." },
        { id: "n-glue", x: 245, y: 120, w: 165, h: 76, layer: "Cleanroom ETL", label: "AWS Glue 4.0", sublabel: "G.1X + Bookmarks", role: "Standardizes column aliases, hashes GDPR PII via SHA-256, and deduplicates.", configSummary: "job-bookmark-enable | Iceberg 1.4 | G.1X (10 workers)", failureMode: "Duplicate records on rerun without Window dedup + Iceberg MERGE." },
        { id: "n-quarantine", x: 245, y: 245, w: 165, h: 66, layer: "Isolation Bin", label: "S3 Quarantine", sublabel: "Bad Record Audit", role: "Captures rows failing NOT NULL or positive quantity contracts with rejection_reason.", configSummary: "Parquet + Rejection Reason column", failureMode: "Silent data corruption if malformed rows pass into Gold." },
        { id: "n-silver", x: 470, y: 120, w: 165, h: 76, layer: "Silver Curated", label: "Iceberg Silver", sublabel: "ACID Clean Tables", role: "Single source of truth cleansed order & customer Iceberg tables partitioned by day.", configSummary: "ZSTD Parquet | MERGE INTO UPSERT | GDPR masked", failureMode: "PII exposure if raw_email column is not dropped prior to Silver write." },
        { id: "n-dbt", x: 695, y: 120, w: 160, h: 76, layer: "Analytics Eng", label: "dbt Core (Athena)", sublabel: "Incremental MERGE", role: "Orchestrates SQL transformations, surrogate keys, and schema contract assertions.", configSummary: "Athena v3 | 8 Threads | Lookback 3 days", failureMode: "Massive scan bills ($225/run) if table rewrite replaces incremental merge." },
        { id: "n-scd2", x: 695, y: 245, w: 160, h: 66, layer: "History Vault", label: "dbt SCD2 Snapshot", sublabel: "dim_customers_scd2", role: "Tracks valid_from / valid_to timelines whenever customer city or tier mutates.", configSummary: "strategy='check' | invalidate_hard_deletes=True", failureMode: "Historical metrics warp if Type 1 overwrites past addresses." },
        { id: "n-gold", x: 920, y: 120, w: 165, h: 76, layer: "Gold BI Mart", label: "Kimball Star Gold", sublabel: "fct_sales_orders", role: "Analytics-ready Star Schema partitioned by month(order_date) with point-in-time keys.", configSummary: "format=parquet | zstd | month(order_date)", failureMode: "Fan-out join explosion if customer timestamp intervals overlap." },
        { id: "n-lf", x: 1135, y: 120, w: 140, h: 76, layer: "Zero-Trust Gov", label: "Lake Formation", sublabel: "LF-Tags & Masking", role: "Restricts Gold columns (customer_id, loyalty) by analyst IAM role.", configSummary: "LF-TBAC | Cross-account RAM permissions", failureMode: "Unauthorized PII exports if raw S3 bucket policies bypass LF." }
      ],
      edges: [
        { id: "e-s3-glue", from: "n-s3bronze", to: "n-glue", label: "Bookmark Read" },
        { id: "e-glue-quarantine", from: "n-glue", to: "n-quarantine", label: "Failed Rows" },
        { id: "e-glue-silver", from: "n-glue", to: "n-silver", label: "ACID MERGE" },
        { id: "e-silver-dbt", from: "n-silver", to: "n-dbt", label: "Staging Ref" },
        { id: "e-dbt-scd2", from: "n-dbt", to: "n-scd2", label: "Check Diffs" },
        { id: "e-scd2-gold", from: "n-scd2", to: "n-gold", label: "Between Dates" },
        { id: "e-dbt-gold", from: "n-dbt", to: "n-gold", label: "Incremental" },
        { id: "e-gold-lf", from: "n-gold", to: "n-lf", label: "Column Mask" }
      ]
    },

    consoleSteps: [
      {
        stepNumber: 1,
        service: "Amazon S3",
        stepTitle: "Configure Bronze Lifecycle Transitions & Incomplete Multipart Cleanup",
        consolePath: "Amazon S3 > Buckets > ecom-prod-lakehouse > Management > Lifecycle rules",
        screenHeader: "Create lifecycle rule > bronze/ raw prefix cost optimization",
        fields: [
          {
            id: "s3_lifecycle_glacier",
            label: "Transition current versions to Glacier Instant Retrieval",
            recommendedValue: "After 90 days (Prefix: bronze/)",
            whyOnlyThisOption: "Compliance requires keeping raw Bronze JSONs for 7 years, but analysts rarely inspect files older than 90 days. Glacier Instant Retrieval drops storage cost by 68% while maintaining millisecond access if emergency backfill is needed.",
            alternativePitfall: "Leaving 45 TB in S3 Standard wastes ~$1,000/month; moving to Glacier Deep Archive makes urgent 1-hour backfills wait 12–48 hours for restore."
          },
          {
            id: "s3_abort_multipart",
            label: "Abort incomplete multipart uploads",
            recommendedValue: "Enabled — 3 days after initiation",
            whyOnlyThisOption: "When large Spark/Glue jobs are killed mid-write, hidden multi-part upload chunks stay orphaned on S3 costing full storage rates invisibly. Auto-abort sweeps those zombie fragments cleanly.",
            alternativePitfall: "Leaving disabled causes silent S3 bill creep over months from failed container retries."
          }
        ]
      },
      {
        stepNumber: 2,
        service: "AWS Lake Formation",
        stepTitle: "Enforce Zero-Trust LF-Tags & Column-Level Masking on Gold Marts",
        consolePath: "AWS Lake Formation > Permissions > LF-Tags & Data permissions",
        screenHeader: "Assign LF-Tag 'PII=Confidential' -> Restrict IAM Role Access",
        fields: [
          {
            id: "lf_hybrid",
            label: "Data Catalog Settings > Hybrid Access Mode vs Pure LF",
            recommendedValue: "Pure Lake Formation Governance (Uncheck 'Use only IAM access control')",
            whyOnlyThisOption: "Enforces fine-grained column masking (hiding 'email_sha256' and 'shipping_city' from junior marketing analysts) universally across Athena, Redshift Spectrum, and EMR without managing 200 duplicate S3 IAM policy blocks.",
            alternativePitfall: "Leaving 'Use only IAM access control' checked bypasses all Lake Formation column/row security rules completely!"
          },
          {
            id: "lf_tags",
            label: "Permission Method",
            recommendedValue: "Lake Formation Tags (LF-TBAC)",
            whyOnlyThisOption: "When dbt creates 15 new Gold tables next quarter, tagging them 'Tier=Gold' automatically inherits access rules for all BI dashboards instead of forcing manual per-table IAM permission tickets.",
            alternativePitfall: "Using Named Resource grants creates an unmanageable bottleneck exceeding IAM policy character limits as tables scale past 500+."
          }
        ]
      },
      {
        stepNumber: 3,
        service: "AWS Glue 4.0",
        stepTitle: "Configure Glue ETL Job with Job Bookmarks & Native Iceberg Format",
        consolePath: "AWS Glue > ETL jobs > ecom-bronze-to-silver-iceberg > Job details",
        screenHeader: "Job Details > Bookmarks, Workers & Data Lake Formats",
        fields: [
          {
            id: "glue_bookmarks",
            label: "Job bookmark",
            recommendedValue: "Enable (--job-bookmark-option job-bookmark-enable)",
            whyOnlyThisOption: "Glue tracks exact S3 object modification timestamps processed per run. Next execution reads ONLY newly dropped vendor files in seconds, completely eliminating expensive full-prefix S3 scans.",
            alternativePitfall: "Setting to Disable causes Glue to re-read 3 years of raw Bronze files every 2 hours—ballooning job runtime from 4 mins to 4 hours."
          },
          {
            id: "glue_datalake_fmt",
            label: "Job parameter: --datalake-formats",
            recommendedValue: "iceberg",
            whyOnlyThisOption: "Instructs AWS Glue 4.0 to inject native Apache Iceberg SparkExtensions and IcebergCatalog libraries automatically at startup without fragile manual JAR uploads.",
            alternativePitfall: "Omitting this parameter crashes Spark SQL MERGE INTO with 'AnalysisException: Table does not support MERGE'."
          },
          {
            id: "glue_worker",
            label: "Worker type & Auto-scaling",
            recommendedValue: "G.1X (16 GB RAM) | Auto-scale Max: 10 Workers",
            whyOnlyThisOption: "JSON flattening + SHA-256 hashing is CPU/IO bound rather than giant graph-memory bound, making G.1X optimal per DPU. Auto-scaling gracefully scales down executors during final light commit stages.",
            alternativePitfall: "Provisioning static 20x G.2X workers burns 40 DPUs even when finishing writing the last single S3 file."
          }
        ]
      },
      {
        stepNumber: 4,
        service: "Amazon Athena",
        stepTitle: "Configure Athena Engine v3 Workgroup for dbt Core",
        consolePath: "Amazon Athena > Administration > Workgroups > Create workgroup",
        screenHeader: "ecom-dbt-transform-wg > Engine & Cost Guardrails",
        fields: [
          {
            id: "athena_engine",
            label: "Analytics engine",
            recommendedValue: "Athena engine version 3",
            whyOnlyThisOption: "Provides native read/write support for Apache Iceberg MERGE INTO statements required by dbt incremental models, along with ~30% faster Trino vectorized Parquet scanning.",
            alternativePitfall: "Engine v2 lacks native Iceberg DML MERGE capabilities, breaking dbt incremental builds."
          },
          {
            id: "athena_limit",
            label: "Per-query data usage control",
            recommendedValue: "100 GB per query cutoff (Override client-side settings: ON)",
            whyOnlyThisOption: "If an analyst or buggy dbt model triggers a Cartesian cross join scanning 45 TB, Athena immediately cancels the query at 100 GB ($0.50 cost) instead of billing $225 for a single mistake.",
            alternativePitfall: "Unchecked limits routinely cause $500–$2,000 surprise query bills in multi-tenant BI teams."
          }
        ]
      },
      {
        stepNumber: 5,
        service: "Amazon MWAA (Airflow)",
        stepTitle: "Size Managed Airflow Environment & Secrets Backend",
        consolePath: "Amazon MWAA > Environments > Create environment",
        screenHeader: "ecom-medallion-orchestrator > Class, Scaling & Security",
        fields: [
          {
            id: "mwaa_class",
            label: "Environment class & Worker Scaling",
            recommendedValue: "mw1.small | Min workers: 1 | Max workers: 5",
            whyOnlyThisOption: "Because heavy Spark transformation is offloaded to AWS Glue and SQL compute is offloaded to Athena, Airflow stays lightweight orchestrating control flow—saving ~$450/mo over oversized mw1.large.",
            alternativePitfall: "Running Pandas transformations inside Airflow workers on mw1.small crashes the Airflow scheduler with OOM."
          },
          {
            id: "mwaa_secrets",
            label: "Airflow secrets backend",
            recommendedValue: "AWS Secrets Manager (Airflow SecretsBackend)",
            whyOnlyThisOption: "Stores sensitive parameters like 'GDPR_HASH_SALT' encrypted in Secrets Manager rather than plaintext Airflow Admin Variables UI.",
            alternativePitfall: "Storing PII salts inside unencrypted Airflow variables exposes GDPR reversibility risks to UI viewers."
          }
        ]
      },
      {
        stepNumber: 6,
        service: "AWS Glue Data Catalog",
        stepTitle: "Set Default Iceberg Table Optimization Parameters",
        consolePath: "AWS Glue > Data Catalog > Catalog settings",
        screenHeader: "Automated Table Optimization & Storage Optimizer",
        fields: [
          {
            id: "glue_optimizer",
            label: "Managed Apache Iceberg Compaction & Snapshot Cleanup",
            recommendedValue: "Enable Compaction + Snapshot Retention (7 days)",
            whyOnlyThisOption: "Glue continuously monitors Iceberg metadata tables in the background and compacts fragmented files from incremental dbt runs into clean 128 MB Parquet blocks without needing a custom Spark job.",
            alternativePitfall: "Disabling compaction degrades Athena query latency over 90 days as Iceberg metadata scans thousands of tiny incremental delta files."
          }
        ]
      }
    ],

    dockerSandbox: {
      setupSummary: "Launch the full Medallion Lakehouse stack locally (MinIO S3 + Tabular Spark Iceberg + Postgres DWH + dbt Core CLI) to test multi-vendor schema normalization and SCD2 locally.",
      terminalCommands: [
        "make up          # Starts MinIO S3, Spark Iceberg, Postgres, dbt-runner",
        "make seed        # Generates 5,000 multi-vendor orders (including schema aliases & defects)",
        "make glue-run    # Executes Spark Bronze -> Silver normalizer + PII SHA-256 + Quarantine",
        "make dbt-build   # Executes SCD2 customer snapshots, Gold Fact incremental MERGE & schema tests",
        "make test        # Runs pytest/chispa verification"
      ],
      files: [
        { path: "docker-compose.yml", language: "yaml", purpose: "Containerizes MinIO S3, Tabular Spark-Iceberg 3.5, Postgres DWH, and dbt Core CLI.", content: dockerComposeYml },
        { path: "Makefile", language: "makefile", purpose: "Simple targets for spinning up the medallion sandbox, generating vendor JSONs, and running dbt.", content: makefileStr },
        { path: "scripts/ecommerce_vendor_generator.py", language: "python", purpose: "Emits realistic orders across Shopify, Magento, and legacy ERP formats with intentional negative quantity defects.", content: vendorGeneratorPy }
      ]
    },

    terraformIaC: {
      summary: "Complete Terraform and CloudFormation templates provisioning S3 Medallion Lifecycle rules, Glue Databases, Athena Engine v3 100GB cost-capped Workgroups, and Glue 4.0 Job specs.",
      files: [
        { path: "terraform/medallion_lakehouse.tf", language: "hcl", purpose: "Defines S3 lifecycle Glacier IR transitions, incomplete multipart abort, Glue DBs, and Athena v3 workgroup guardrails.", content: terraformMedallionTf },
        { path: "cloudformation/medallion_stack.yaml", language: "yaml", purpose: "Provisions Glue IAM roles and Glue 4.0 PySpark job configured with native Iceberg extensions and Bookmarks.", content: cfnMedallionYaml }
      ]
    },

    codebase: {
      summary: "All production files from Glue 4.0 PySpark ingestion to dbt project YAML, SCD Type 2 snapshots, incremental Star Schema facts, data contracts, and Airflow orchestration.",
      files: [
        { path: "glue_jobs/bronze_to_silver_iceberg.py", language: "python", purpose: "Glue 4.0 PySpark script harmonizing 3 vendor schemas, hashing GDPR emails, routing bad rows to quarantine, and running Iceberg MERGE.", content: glueBronzeToSilverPy },
        { path: "dbt_project/dbt_project.yml", language: "yaml", purpose: "Global dbt configuration defining Apache Iceberg ZSTD Parquet materializations for Gold marts.", content: dbtProjectYml },
        { path: "dbt_project/profiles.yml", language: "yaml", purpose: "dbt-athena adapter profile locking execution to the 100 GB cost-capped Workgroup.", content: dbtProfilesYml },
        { path: "dbt_project/snapshots/scd2_dim_customers.sql", language: "sql", purpose: "dbt SCD Type 2 snapshot capturing historical city, country, and loyalty tier mutations cleanly.", content: dbtScd2SnapshotSql },
        { path: "dbt_project/models/staging/stg_orders.sql", language: "sql", purpose: "Staging SQL view filtering test traffic and generating deterministic surrogate keys.", content: dbtStagingSql },
        { path: "dbt_project/models/marts/fct_sales_orders.sql", language: "sql", purpose: "Incremental Kimball Gold Fact table with 3-day idempotent lookback + Point-in-Time SCD2 date-interval join.", content: dbtFactOrdersSql },
        { path: "dbt_project/models/marts/schema.yml", language: "yaml", purpose: "YAML data contracts asserting surrogate key uniqueness, non-null guarantees, and allowed order statuses.", content: dbtSchemaYml },
        { path: "airflow/dags/ecommerce_medallion_dag.py", language: "python", purpose: "MWAA Airflow DAG orchestrating Glue ETL -> dbt Snapshots -> dbt Incremental Marts -> Contract Tests.", content: airflowMedallionDagPy }
      ]
    },

    testingSuite: {
      summary: "Automated pytest/chispa validation of PII scrubbing and quarantine isolation, singular dbt revenue reconciliation SQL check, and Great Expectations checkpoint.",
      files: [
        { path: "tests/test_silver_transforms.py", language: "python", purpose: "Asserts legacy field normalization, zero plaintext PII leakage into Silver, and negative quantity quarantine routing.", content: pytestSilverPy },
        { path: "dbt_project/tests/assert_revenue_reconciliation.sql", language: "sql", purpose: "Singular dbt test halting production promotion if Gold total revenue diverges from Silver by > $0.01.", content: dbtSingularTestSql },
        { path: "tests/great_expectations_gold_checkpoint.yml", language: "yaml", purpose: "Great Expectations automated validation checking Gold surrogate uniqueness and revenue bounds.", content: geConfigYml }
      ]
    },

    interviewPlaybook: {
      elevatorPitch: "I led the architecture of our unified Multi-Vendor E-Commerce Medallion Lakehouse processing 12M orders daily across 45 TB in S3. After M&A left us with 3 incompatible vendor schemas and plaintext GDPR exposures, I built a Glue 4.0 PySpark ingestion tier using Job Bookmarks to normalize aliases, SHA-256 hash customer PII, quarantine malformed orders, and commit clean rows into Apache Iceberg. On top of Silver, I modeled a Kimball Star Schema in dbt Core using Athena v3 with SCD Type 2 snapshots—reducing transformation run costs by 99% from $225/run down to $0.85/run while guaranteeing 100% point-in-time historical accuracy.",
      resumeBullets: [
        "Unified 3 incompatible e-commerce vendor feeds (Shopify, Magento, ERP) into a single GDPR-compliant Apache Iceberg Medallion Lakehouse processing 12M daily orders with zero plaintext PII exposure in Silver/Gold tiers.",
        "Slashed bi-hourly transformation costs by 99% ($225 to $0.85 per run) by replacing full-table scans with Apache Iceberg incremental MERGE models in dbt Core + Athena Engine v3 with 100 GB workgroup cost caps.",
        "Eliminated historical regional revenue attribution bugs by implementing dbt SCD Type 2 customer snapshots joined via exact event timestamp intervals, backed by automated dbt singular revenue reconciliation tests."
      ],
      deepDiveQAs: [
        { category: "Data Modeling", question: "Why did you implement SCD Type 2 instead of overwriting customer city/loyalty tier (SCD Type 1)?", answer: "If a high-value customer lived in New York in January and moved to Berlin in November, SCD Type 1 overwrites January's historical context—making finance reports falsely credit Germany for Q1 US sales. SCD Type 2 closes old rows with dbt_valid_to and joins Facts on (event_ts >= valid_from AND event_ts < valid_to) for audit accuracy." },
        { category: "Lakehouse Economics", question: "How do Glue Job Bookmarks work under the hood and when can they fail?", answer: "Glue stores hashes/timestamps of read S3 file keys internally. Subsequent runs skip already seen files. It fails if upstream systems overwrite an existing S3 file key in-place without changing the filename (fixed by always appending immutable timestamped filenames in Bronze)." },
        { category: "dbt Optimization", question: "In your fct_sales_orders.sql incremental model, why add 'WHERE updated_ts >= DATE_ADD(day, -3, CURRENT_TIMESTAMP)'?", answer: "A strict 'WHERE updated_ts > MAX(updated_ts)' skips late-arriving vendor settlement files that carry yesterday's order date. A 3-day rolling lookback combined with Iceberg 'MERGE INTO' guarantees late corrections update cleanly while maintaining idempotency." },
        { category: "Privacy & Security", question: "How did you enforce GDPR compliance across both Glue ETL and Analyst SQL queries?", answer: "Two layers: First, Glue hashed plaintext emails using a Secrets-Manager-backed SHA-256 salt and immediately dropped 'raw_email' before writing Silver. Second, AWS Lake Formation LF-Tags restrict PII-adjacent columns (like email_sha256 or customer_id) purely to authorized compliance roles." },
        { category: "Data Contracts", question: "How do you guarantee Silver and Gold dollar revenues match to the penny?", answer: "We enforce a singular dbt test ('assert_revenue_reconciliation.sql') inside our MWAA Airflow DAG right after 'dbt run'. If SUM(Silver) - SUM(Gold) > $0.01, the pipeline halts and pages on-call before BI executive dashboards refresh." },
        { category: "Storage Format", question: "Why pick Apache Iceberg over plain Hive-style Parquet on Athena?", answer: "Hive Parquet requires expensive MSCK REPAIR TABLE / Glue Crawler partition scans and has no atomic updates—if a Glue job crashes midway, downstream queries read half-written duplicate data. Iceberg offers atomic Snapshot Isolation and built-in row-level MERGE INTO." },
        { category: "AWS Cost Control", question: "How did you prevent an analyst from accidentally scanning the entire 45 TB lakehouse in Athena?", answer: "Configured 'bytes_scanned_cutoff_per_query = 100 GB' inside the Athena Workgroup with 'enforce_workgroup_configuration = true', paired with monthly Iceberg hidden partitioning so standard queries scan under 2 GB." },
        { category: "Quarantine Pattern", question: "When vendor ERP sent negative quantities, why route to S3 Quarantine instead of failing the Glue job?", answer: "Failing the whole batch blocks clean Shopify and Magento orders from reaching executive morning dashboards because of 1 vendor bug. Forking defective rows to Quarantine with a diagnostic 'rejection_reason' isolates blast radius cleanly." },
        { category: "Orchestration", question: "Why use Amazon MWAA (mw1.small) for orchestration rather than Step Functions?", answer: "dbt Core projects require rich DAG lineage dependencies, backfill CLI flags, and native Python bash runners that fit Apache Airflow ecosystems seamlessly. Using mw1.small kept costs low because heavy Spark/SQL execution was delegated to Glue and Athena." },
        { category: "Partitioning Strategy", question: "Why did Gold fct_sales_orders use 'partitioned_by = [month(order_date)]' instead of partitioning by day or hour?", answer: "At 12M orders/day across 365 days, hourly partitioning generates 8,760 folders/year with undersized 1–2 MB files. Iceberg's 'month(order_date)' keeps individual Parquet files healthy (~250 MB) while hidden min/max ZSTD file statistics still prune single-day queries instantaneously." }
      ]
    }
  };

  if (typeof window !== 'undefined' && window.DE_PROJECTS_REGISTRY) {
    window.DE_PROJECTS_REGISTRY.registerProject(project2);
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = project2;
  }
})();
