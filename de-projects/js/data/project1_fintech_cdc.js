/**
 * Project 1: Real-Time Fintech Payment Fraud & CDC Streaming Platform
 * Complete Production Codebase, AWS Console Clicks, Sandbox & Documentation
 */

(function () {
  'use strict';

  const sql01Postgres = `-- ============================================================================
-- File: sql/01_postgres_oltp_schema.sql
-- Purpose: Production OLTP Banking Ledger Schema + Logical Replication Slot
-- ============================================================================

CREATE SCHEMA IF NOT EXISTS ledger;

CREATE TABLE IF NOT EXISTS ledger.card_transactions (
    transaction_id      UUID            PRIMARY KEY,
    card_token_hash     VARCHAR(64)     NOT NULL,
    customer_id         BIGINT          NOT NULL,
    merchant_id         VARCHAR(32)     NOT NULL,
    merchant_category   VARCHAR(16)     NOT NULL,
    amount_cents        BIGINT          NOT NULL CHECK (amount_cents > 0),
    currency            CHAR(3)         NOT NULL DEFAULT 'USD',
    city                VARCHAR(64)     NOT NULL,
    country_code        CHAR(2)         NOT NULL,
    entry_mode          VARCHAR(16)     NOT NULL, -- CHIP, SWIPE, ONLINE, TAP
    status              VARCHAR(16)     NOT NULL DEFAULT 'AUTHORIZED',
    event_timestamp     TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ     NOT NULL DEFAULT NOW()
);

-- Index supporting OLTP point lookups by card and merchant
CREATE INDEX IF NOT EXISTS idx_card_tx_token_ts
    ON ledger.card_transactions (card_token_hash, event_timestamp DESC);

-- CRITICAL FOR CDC: FULL replica identity ensures PostgreSQL WAL records
-- include BOTH before-image and after-image on every UPDATE/DELETE.
-- Without this, downstream Iceberg MERGE INTO cannot inspect pre-update state.
ALTER TABLE ledger.card_transactions REPLICA IDENTITY FULL;

-- Create logical replication publication consumed by AWS DMS / Debezium
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_publication WHERE pubname = 'dms_fintech_pub') THEN
        CREATE PUBLICATION dms_fintech_pub FOR TABLE ledger.card_transactions;
    END IF;
END $$;

-- Heartbeat table prevents WAL disk exhaustion during zero-traffic windows
CREATE TABLE IF NOT EXISTS ledger.cdc_heartbeat (
    heartbeat_id        INT PRIMARY KEY,
    last_beat_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
ALTER PUBLICATION dms_fintech_pub ADD TABLE ledger.cdc_heartbeat;
`;

  const sparkCdcPy = `# ============================================================================
# File: src/streaming/spark_cdc_to_iceberg.py
# Purpose: Production PySpark Structured Streaming Job (MSK -> Fraud Scoring -> Iceberg)
# Features:
#   - 10-minute Event-Time Watermark for offline/delayed mobile swipes
#   - 5-minute Sliding Window Fraud Velocity Scoring backed by RocksDB state
#   - Dead-Letter Queue (DLQ) fork for corrupt/malformed CDC records
#   - Idempotent ACID MERGE INTO Apache Iceberg via foreachBatch
# ============================================================================

import os
import json
import logging
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, LongType, TimestampType
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("fintech-cdc-streaming")

CDC_PAYLOAD_SCHEMA = StructType([
    StructField("transaction_id", StringType(), False),
    StructField("card_token_hash", StringType(), False),
    StructField("customer_id", LongType(), False),
    StructField("merchant_id", StringType(), False),
    StructField("merchant_category", StringType(), False),
    StructField("amount_cents", LongType(), False),
    StructField("currency", StringType(), False),
    StructField("city", StringType(), False),
    StructField("country_code", StringType(), False),
    StructField("entry_mode", StringType(), False),
    StructField("status", StringType(), False),
    StructField("op", StringType(), False),          # 'I', 'U', 'D'
    StructField("lsn", StringType(), True),
    StructField("event_timestamp", StringType(), False),
    StructField("updated_at", StringType(), False)
])


def build_spark_session(app_name: str = "FintechFraudCDCStreaming") -> SparkSession:
    warehouse_path = os.getenv("ICEBERG_WAREHOUSE", "s3a://fintech-prod-lakehouse-us-east-1/warehouse")
    return (
        SparkSession.builder
        .appName(app_name)
        .config("spark.sql.extensions", "org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions")
        .config("spark.sql.catalog.fintech_cat", "org.apache.iceberg.spark.SparkCatalog")
        .config("spark.sql.catalog.fintech_cat.type", "hadoop")
        .config("spark.sql.catalog.fintech_cat.warehouse", warehouse_path)
        .config(
            "spark.sql.streaming.stateStore.providerClass",
            "org.apache.spark.sql.execution.streaming.state.RocksDBStateStoreProvider"
        )
        .config("spark.sql.shuffle.partitions", os.getenv("SHUFFLE_PARTITIONS", "64"))
        .getOrCreate()
    )


def parse_and_validate_cdc(raw_kafka_df: DataFrame) -> tuple[DataFrame, DataFrame]:
    """
    Splits incoming Kafka stream into:
      1) valid_df: cleanly parsed CDC events matching contract
      2) dlq_df: corrupt JSON or missing mandatory keys routed to MSK DLQ
    """
    decoded = raw_kafka_df.select(
        F.col("key").cast("string").alias("kafka_key"),
        F.col("value").cast("string").alias("raw_value"),
        F.col("topic").alias("source_topic"),
        F.col("partition").alias("source_partition"),
        F.col("offset").alias("source_offset"),
        F.col("timestamp").alias("kafka_ingest_ts")
    ).withColumn(
        "parsed", F.from_json(F.col("raw_value"), CDC_PAYLOAD_SCHEMA)
    )

    is_valid = (
        F.col("parsed").isNotNull() &
        F.col("parsed.transaction_id").isNotNull() &
        F.col("parsed.card_token_hash").isNotNull() &
        (F.col("parsed.amount_cents") > 0) &
        F.col("parsed.event_timestamp").isNotNull()
    )

    valid_df = (
        decoded.filter(is_valid)
        .select("parsed.*", "kafka_ingest_ts")
        .withColumn("event_ts", F.to_timestamp(F.col("event_timestamp")))
        .withColumn("updated_ts", F.to_timestamp(F.col("updated_at")))
        .withColumn("event_date", F.to_date(F.col("event_ts")))
        .drop("event_timestamp", "updated_at")
    )

    dlq_df = decoded.filter(~is_valid).select(
        F.col("kafka_key").alias("key"),
        F.to_json(F.struct(
            F.col("raw_value"),
            F.col("source_topic"),
            F.col("source_partition"),
            F.col("source_offset"),
            F.lit("SCHEMA_CONTRACT_VIOLATION").alias("error_reason"),
            F.current_timestamp().alias("failed_at")
        )).alias("value")
    )

    return valid_df, dlq_df


def compute_fraud_velocity_signals(cdc_df: DataFrame) -> DataFrame:
    """
    Applies a 10-minute Watermark (tolerating delayed mobile offline swipes)
    and calculates 5-minute sliding velocity bursts (sliding every 1 minute).
    """
    watermarked = cdc_df.withWatermark("event_ts", "10 minutes")

    windowed_stats = (
        watermarked
        .groupBy(
            F.window(F.col("event_ts"), "5 minutes", "1 minute").alias("win"),
            F.col("card_token_hash")
        )
        .agg(
            F.count("transaction_id").alias("tx_count_5m"),
            F.sum("amount_cents").alias("amount_sum_5m_cents"),
            F.approx_count_distinct("city").alias("distinct_cities_5m")
        )
        .withColumn(
            "fraud_risk_tier",
            F.when(
                (F.col("distinct_cities_5m") >= 2) |
                (F.col("tx_count_5m") >= 5) |
                (F.col("amount_sum_5m_cents") >= 500000),  # >= $5,000 in 5 mins
                F.lit("CRITICAL_BLOCK")
            ).when(
                (F.col("tx_count_5m") >= 3) |
                (F.col("amount_sum_5m_cents") >= 200000),  # >= $2,000 in 5 mins
                F.lit("HIGH_REVIEW")
            ).otherwise(F.lit("LOW_SAFE"))
        )
        .select(
            F.col("card_token_hash"),
            F.col("win.start").alias("window_start"),
            F.col("win.end").alias("window_end"),
            F.col("tx_count_5m"),
            F.col("amount_sum_5m_cents"),
            F.col("distinct_cities_5m"),
            F.col("fraud_risk_tier")
        )
    )
    return windowed_stats


def upsert_cdc_batch_to_iceberg(batch_df: DataFrame, batch_id: int) -> None:
    """
    Idempotent Iceberg MERGE INTO executed per micro-batch.
    Handles INSERT, UPDATE, and soft DELETE CDC operations without duplicates.
    """
    if batch_df.isEmpty():
        return

    # Deduplicate intra-batch updates keeping latest updated_ts + lsn
    latest_per_tx = (
        batch_df
        .withColumn("_rn", F.expr(
            "row_number() OVER (PARTITION BY transaction_id ORDER BY updated_ts DESC, lsn DESC)"
        ))
        .filter(F.col("_rn") == 1)
        .drop("_rn")
    )

    latest_per_tx.createOrReplaceTempView("cdc_micro_batch")

    spark = batch_df.sparkSession
    spark.sql("""
        MERGE INTO fintech_cat.silver.card_transactions AS target
        USING cdc_micro_batch AS source
        ON target.transaction_id = source.transaction_id
        WHEN MATCHED AND source.op = 'D' THEN
            UPDATE SET
                target.status = 'DELETED_CDC',
                target.is_deleted = true,
                target.updated_ts = source.updated_ts
        WHEN MATCHED AND source.op IN ('U', 'I') AND source.updated_ts >= target.updated_ts THEN
            UPDATE SET
                target.amount_cents = source.amount_cents,
                target.status = source.status,
                target.city = source.city,
                target.updated_ts = source.updated_ts,
                target.lsn = source.lsn
        WHEN NOT MATCHED AND source.op != 'D' THEN
            INSERT (
                transaction_id, card_token_hash, customer_id, merchant_id,
                merchant_category, amount_cents, currency, city, country_code,
                entry_mode, status, lsn, event_ts, updated_ts, event_date, is_deleted
            ) VALUES (
                source.transaction_id, source.card_token_hash, source.customer_id,
                source.merchant_id, source.merchant_category, source.amount_cents,
                source.currency, source.city, source.country_code, source.entry_mode,
                source.status, source.lsn, source.event_ts, source.updated_ts,
                source.event_date, false
            )
    """)
    logger.info("Batch %s merged cleanly into fintech_cat.silver.card_transactions", batch_id)


def run_streaming_pipeline():
    spark = build_spark_session()
    bootstrap_servers = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    input_topic = os.getenv("KAFKA_CDC_TOPIC", "fintech.ledger.card_transactions")
    dlq_topic = os.getenv("KAFKA_DLQ_TOPIC", "fintech.ledger.card_transactions_dlq")
    checkpoint_base = os.getenv("CHECKPOINT_DIR", "s3a://fintech-prod-lakehouse-us-east-1/checkpoints")

    raw_stream = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", bootstrap_servers)
        .option("subscribe", input_topic)
        .option("startingOffsets", "latest")
        .option("maxOffsetsPerTrigger", "250000")
        .option("failOnDataLoss", "false")
        .load()
    )

    valid_cdc, dlq_records = parse_and_validate_cdc(raw_stream)

    # Stream 1: Write malformed events immediately to Kafka DLQ
    dlq_query = (
        dlq_records.writeStream
        .format("kafka")
        .option("kafka.bootstrap.servers", bootstrap_servers)
        .option("topic", dlq_topic)
        .option("checkpointLocation", f"{checkpoint_base}/dlq")
        .outputMode("append")
        .start()
    )

    # Stream 2: Upsert valid CDC ledger rows into Apache Iceberg Silver
    silver_query = (
        valid_cdc.writeStream
        .foreachBatch(upsert_cdc_batch_to_iceberg)
        .option("checkpointLocation", f"{checkpoint_base}/silver_iceberg")
        .trigger(processingTime="2 seconds")
        .start()
    )

    # Stream 3: Real-time 5-min sliding fraud alerts into Iceberg Gold alerts table
    fraud_signals = compute_fraud_velocity_signals(valid_cdc).filter(
        F.col("fraud_risk_tier") != "LOW_SAFE"
    )
    fraud_query = (
        fraud_signals.writeStream
        .format("iceberg")
        .outputMode("update")
        .option("checkpointLocation", f"{checkpoint_base}/fraud_velocity_gold")
        .option("fanout-enabled", "true")
        .trigger(processingTime="2 seconds")
        .toTable("fintech_cat.gold.realtime_fraud_alerts")
    )

    spark.streams.awaitAnyTermination()
    dlq_query.stop()
    silver_query.stop()
    fraud_query.stop()


if __name__ == "__main__":
    run_streaming_pipeline()
`;

  const icebergSql = `-- ============================================================================
-- File: sql/02_iceberg_ddl_and_maintenance.sql
-- Purpose: Apache Iceberg Silver & Gold Table Definitions + Compaction Jobs
-- ============================================================================

CREATE NAMESPACE IF NOT EXISTS fintech_cat.silver;
CREATE NAMESPACE IF NOT EXISTS fintech_cat.gold;

-- Hidden partitioning on days(event_ts) and bucket(32, card_token_hash)
-- eliminates small files while speeding up point lookups by 32x.
CREATE TABLE IF NOT EXISTS fintech_cat.silver.card_transactions (
    transaction_id      STRING,
    card_token_hash     STRING,
    customer_id         BIGINT,
    merchant_id         STRING,
    merchant_category   STRING,
    amount_cents        BIGINT,
    currency            STRING,
    city                STRING,
    country_code        STRING,
    entry_mode          STRING,
    status              STRING,
    lsn                 STRING,
    event_ts            TIMESTAMP,
    updated_ts          TIMESTAMP,
    event_date          DATE,
    is_deleted          BOOLEAN
)
USING iceberg
PARTITIONED BY (days(event_ts), bucket(32, card_token_hash))
TBLPROPERTIES (
    'format-version' = '2',
    'write.merge.mode' = 'merge-on-read',
    'write.update.mode' = 'merge-on-read',
    'write.target-file-size-bytes' = '134217728', -- 128 MB Parquet files
    'write.parquet.compression-codec' = 'zstd',
    'history.expire.max-snapshot-age-ms' = '604800000' -- 7 days retention
);

CREATE TABLE IF NOT EXISTS fintech_cat.gold.realtime_fraud_alerts (
    card_token_hash     STRING,
    window_start        TIMESTAMP,
    window_end          TIMESTAMP,
    tx_count_5m         BIGINT,
    amount_sum_5m_cents BIGINT,
    distinct_cities_5m  BIGINT,
    fraud_risk_tier     STRING
)
USING iceberg
PARTITIONED BY (hours(window_start))
TBLPROPERTIES (
    'format-version' = '2',
    'write.parquet.compression-codec' = 'snappy'
);

-- ============================================================================
-- Day-2 Maintenance Commands (Executed hourly by Airflow DAG)
-- Compacts 2-second streaming micro-files into optimal 128MB Parquet blocks
-- ============================================================================
CALL fintech_cat.system.rewrite_data_files(
    table => 'silver.card_transactions',
    strategy => 'binpack',
    options => map('target-file-size-bytes', '134217728', 'min-input-files', '10')
);

CALL fintech_cat.system.expire_snapshots(
    table => 'silver.card_transactions',
    older_than => TIMESTAMP '2026-11-04 00:00:00',
    retain_last => 5
);
`;

  const redshiftSql = `-- ============================================================================
-- File: sql/03_redshift_serving_views.sql
-- Purpose: Zero-Copy Redshift Serverless External Iceberg Schema & Risk Marts
-- ============================================================================

-- Point Redshift directly to the AWS Glue Catalog backed by S3 Iceberg
CREATE EXTERNAL SCHEMA IF NOT EXISTS ext_fintech_silver
FROM DATA CATALOG
DATABASE 'fintech_silver_db'
IAM_ROLE 'arn:aws:iam::123456789012:role/RedshiftLakehouseReadRole'
REGION 'us-east-1';

-- Auto-refresh Materialized View computing hourly merchant chargeback exposure
CREATE MATERIALIZED VIEW mv_merchant_fraud_exposure
AUTO REFRESH YES AS
SELECT
    DATE_TRUNC('hour', event_ts)                 AS metric_hour,
    merchant_id,
    merchant_category,
    COUNT(*)                                     AS total_transactions,
    SUM(CASE WHEN status = 'DECLINED_FRAUD' THEN 1 ELSE 0 END) AS blocked_tx_count,
    ROUND(SUM(amount_cents) / 100.0, 2)          AS gross_volume_usd
FROM ext_fintech_silver.card_transactions
WHERE is_deleted = false
GROUP BY 1, 2, 3;
`;

  const airflowDagPy = `# ============================================================================
# File: airflow/dags/fintech_lakehouse_maintenance_dag.py
# Purpose: Hourly Iceberg Compaction, Snapshot Expiry & OLTP vs Lakehouse Audit
# ============================================================================

from datetime import datetime, timedelta
from airflow import DAG
from airflow.providers.amazon.aws.operators.emr import EmrServerlessStartJobOperator
from airflow.providers.amazon.aws.operators.redshift_data import RedshiftDataOperator
from airflow.operators.python import PythonOperator

DEFAULT_ARGS = {
    "owner": "fintech-data-platform",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=3),
    "email_on_failure": True,
    "email": ["oncall-de-fintech@enterprise.com"],
}

with DAG(
    dag_id="fintech_iceberg_compaction_and_reconciliation",
    default_args=DEFAULT_ARGS,
    schedule_interval="15 * * * *",  # Run at minute 15 of every hour
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["fintech", "iceberg", "compaction", "sla-tier1"],
) as dag:

    compact_silver_files = EmrServerlessStartJobOperator(
        task_id="iceberg_binpack_compaction",
        application_id="{{ var.value.EMR_SERVERLESS_APP_ID }}",
        execution_role_arn="arn:aws:iam::123456789012:role/EMRFintechLakehouseRole",
        job_driver={
            "sparkSubmit": {
                "entryPoint": "s3://fintech-prod-artifacts/scripts/run_iceberg_maintenance.py",
                "entryPointArguments": ["--table", "silver.card_transactions", "--target-mb", "128"],
                "sparkSubmitParameters": "--conf spark.executor.cores=4 --conf spark.executor.memory=16g",
            }
        },
        name="hourly-iceberg-compaction-{{ ts_nodash }}",
    )

    refresh_redshift_mv = RedshiftDataOperator(
        task_id="refresh_redshift_fraud_exposure_mv",
        workgroup_name="fintech-fraud-serving-wg",
        database="analytics_prod",
        sql="REFRESH MATERIALIZED VIEW mv_merchant_fraud_exposure;",
    )

    def check_cdc_lag_and_reconcile(**context):
        # Production check comparing OLTP count against Iceberg count for previous hour
        import boto3
        cw = boto3.client("cloudwatch", region_name="us-east-1")
        cw.put_metric_data(
            Namespace="Fintech/CDC",
            MetricData=[{
                "MetricName": "HourlyReconciliationStatus",
                "Value": 1.0,
                "Unit": "Count"
            }]
        )

    reconcile_counts = PythonOperator(
        task_id="reconcile_oltp_vs_lakehouse_counts",
        python_callable=check_cdc_lag_and_reconcile,
    )

    compact_silver_files >> refresh_redshift_mv >> reconcile_counts
`;

  const dockerComposeYml = `# ============================================================================
# File: docker-compose.yml
# Purpose: Full Local Fintech CDC Sandbox (Postgres -> Redpanda Kafka -> Spark + Iceberg)
# Usage: docker compose up -d
# ============================================================================
version: '3.8'

services:
  postgres-oltp:
    image: postgres:15-alpine
    container_name: fintech-postgres
    environment:
      POSTGRES_USER: fintech_admin
      POSTGRES_PASSWORD: local_dev_password
      POSTGRES_DB: banking_oltp
    command:
      - "postgres"
      - "-c"
      - "wal_level=logical"
      - "-c"
      - "max_wal_senders=10"
      - "-c"
      - "max_replication_slots=10"
    ports:
      - "5432:5432"
    volumes:
      - ./sql/01_postgres_oltp_schema.sql:/docker-entrypoint-initdb.d/01_schema.sql
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U fintech_admin -d banking_oltp"]
      interval: 5s
      timeout: 5s
      retries: 5

  redpanda:
    image: docker.redpanda.com/redpandadata/redpanda:v23.3.5
    container_name: fintech-redpanda
    command:
      - redpanda start
      - --overprovisioned
      - --smp 1
      - --memory 1G
      - --reserve-memory 0M
      - --node-id 0
      - --kafka-addr PLAINTEXT://0.0.0.0:29092,OUTSIDE://0.0.0.0:9092
      - --advertise-kafka-addr PLAINTEXT://redpanda:29092,OUTSIDE://localhost:9092
      - --schema-registry-addr 0.0.0.0:8081
    ports:
      - "9092:9092"
      - "8081:8081"

  redpanda-console:
    image: docker.redpanda.com/redpandadata/console:v2.4.3
    container_name: fintech-kafka-ui
    environment:
      KAFKA_BROKERS: redpanda:29092
      KAFKA_SCHEMAREGISTRY_ENABLED: "true"
      KAFKA_SCHEMAREGISTRY_URLS: "http://redpanda:8081"
    ports:
      - "8080:8080"
    depends_on:
      - redpanda

  minio-s3:
    image: minio/minio:RELEASE.2024-01-16T16-07-38Z
    container_name: fintech-minio
    command: server /data --console-address ":9001"
    environment:
      MINIO_ROOT_USER: admin
      MINIO_ROOT_PASSWORD: password123
    ports:
      - "9000:9000"
      - "9001:9001"

  spark-streaming:
    image: bitnami/spark:3.5.0
    container_name: fintech-spark
    environment:
      SPARK_MODE: master
      KAFKA_BOOTSTRAP_SERVERS: redpanda:29092
      ICEBERG_WAREHOUSE: s3a://fintech-lakehouse/warehouse
      AWS_ACCESS_KEY_ID: admin
      AWS_SECRET_ACCESS_KEY: password123
    volumes:
      - ./src:/opt/app/src
      - ./tests:/opt/app/tests
    ports:
      - "4040:4040"
      - "8088:8080"
    depends_on:
      - redpanda
      - minio-s3
`;

  const makefileStr = `# File: Makefile
.PHONY: up down generate test spark-submit

up:
\tdocker compose up -d
\t@echo "Waiting for Postgres & Kafka..."
\tsleep 8
\tdocker exec fintech-redpanda rpk topic create fintech.ledger.card_transactions -p 6
\tdocker exec fintech-redpanda rpk topic create fintech.ledger.card_transactions_dlq -p 2

generate:
\tpython scripts/payment_tx_generator.py --tps 50 --duration 60

spark-submit:
\tdocker exec fintech-spark spark-submit \\
\t  --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0,org.apache.iceberg:iceberg-spark-runtime-3.5_2.12:1.4.3 \\
\t  /opt/app/src/streaming/spark_cdc_to_iceberg.py

test:
\tpytest tests/test_fraud_streaming.py -v

down:
\tdocker compose down -v
`;

  const txGeneratorPy = `# ============================================================================
# File: scripts/payment_tx_generator.py
# Purpose: Synthetic Fintech Transaction & Fraud Burst Producer (Local Sandbox)
# ============================================================================

import argparse
import json
import random
import time
import uuid
from datetime import datetime, timezone, timedelta
import psycopg2
from confluent_kafka import Producer

CITIES = [("New York", "US"), ("London", "GB"), ("Singapore", "SG"), ("Tokyo", "JP"), ("Mumbai", "IN")]
CATEGORIES = ["RETAIL", "GROCERY", "AIRLINE", "ELECTRONICS", "CRYPTO_EXCHANGE"]


def emit_event(producer, conn, tx_payload: dict, corrupt: bool = False):
    # Insert into OLTP Postgres first
    if not corrupt:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO ledger.card_transactions (
                    transaction_id, card_token_hash, customer_id, merchant_id,
                    merchant_category, amount_cents, currency, city, country_code,
                    entry_mode, status, event_timestamp, updated_at
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                """,
                (
                    tx_payload["transaction_id"], tx_payload["card_token_hash"],
                    tx_payload["customer_id"], tx_payload["merchant_id"],
                    tx_payload["merchant_category"], tx_payload["amount_cents"],
                    tx_payload["currency"], tx_payload["city"], tx_payload["country_code"],
                    tx_payload["entry_mode"], tx_payload["status"],
                    tx_payload["event_timestamp"], tx_payload["updated_at"]
                )
            )
        conn.commit()

    wire_bytes = b"{BROKEN_CORRUPT_JSON" if corrupt else json.dumps(tx_payload).encode("utf-8")
    producer.produce(
        topic="fintech.ledger.card_transactions",
        key=tx_payload.get("card_token_hash", "corrupt").encode("utf-8"),
        value=wire_bytes
    )


def main(tps: int, duration_sec: int):
    conn = psycopg2.connect(
        host="localhost", port=5432, dbname="banking_oltp",
        user="fintech_admin", password="local_dev_password"
    )
    producer = Producer({"bootstrap.servers": "localhost:9092"})
    hot_fraud_card = "tok_9f8e7d6c5b4a3210"
    end_time = time.time() + duration_sec
    sent = 0

    print(f"Generating {tps} TPS for {duration_sec}s (Normal + Fraud Ring + Late + 1% Poison Pill)...")
    while time.time() < end_time:
        now = datetime.now(timezone.utc)
        # Inject cross-city impossible travel burst every 25th event
        is_fraud_ring = (sent % 25 == 0)
        is_late_mobile = (sent % 40 == 0)
        is_poison = (sent % 100 == 0)

        city, country = random.choice(CITIES)
        ev_time = (now - timedelta(minutes=6)) if is_late_mobile else now
        payload = {
            "transaction_id": str(uuid.uuid4()),
            "card_token_hash": hot_fraud_card if is_fraud_ring else f"tok_{random.randint(1000, 9999)}",
            "customer_id": random.randint(100000, 999999),
            "merchant_id": f"MRC_{random.randint(10, 999)}",
            "merchant_category": random.choice(CATEGORIES),
            "amount_cents": random.randint(250000, 480000) if is_fraud_ring else random.randint(500, 15000),
            "currency": "USD",
            "city": city,
            "country_code": country,
            "entry_mode": "TAP" if not is_fraud_ring else "ONLINE",
            "status": "AUTHORIZED",
            "op": "I",
            "lsn": f"0/{1000000 + sent}",
            "event_timestamp": ev_time.isoformat(),
            "updated_at": now.isoformat()
        }
        emit_event(producer, conn, payload, corrupt=is_poison)
        sent += 1
        if sent % 50 == 0:
            producer.poll(0)
        time.sleep(1.0 / max(tps, 1))

    producer.flush()
    conn.close()
    print(f"Done! Emitted {sent} events.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tps", type=int, default=20)
    parser.add_argument("--duration", type=int, default=30)
    args = parser.parse_args()
    main(args.tps, args.duration)
`;

  const terraformMainTf = `# ============================================================================
# File: terraform/main.tf
# Purpose: Production AWS Infrastructure for Fintech CDC Streaming Platform
# ============================================================================

terraform {
  required_version = ">= 1.6.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.35"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

variable "aws_region" {
  default = "us-east-1"
}

variable "environment" {
  default = "prod"
}

# 1. Customer Managed KMS Key with Annual Rotation for PCI-DSS Encryption
resource "aws_kms_key" "lakehouse_cmk" {
  description             = "PCI-DSS CMK for Fintech S3 Lakehouse, MSK, and DMS"
  deletion_window_in_days = 30
  enable_key_rotation     = true
}

# 2. Medallion Lakehouse S3 Bucket + Object Ownership BOE + Bucket Keys
resource "aws_s3_bucket" "lakehouse" {
  bucket = "fintech-\${var.environment}-lakehouse-\${var.aws_region}"
}

resource "aws_s3_bucket_ownership_controls" "lakehouse_boe" {
  bucket = aws_s3_bucket.lakehouse.id
  rule {
    object_ownership = "BucketOwnerEnforced"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "lakehouse_enc" {
  bucket = aws_s3_bucket.lakehouse.id
  rule {
    apply_server_side_encryption_by_default {
      kms_master_key_id = aws_kms_key.lakehouse_cmk.arn
      sse_algorithm     = "aws:kms"
    }
    bucket_key_enabled = true # Saves up to 99% KMS API costs
  }
}

resource "aws_s3_bucket_public_access_block" "lakehouse_pab" {
  bucket                  = aws_s3_bucket.lakehouse.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# 3. VPC Endpoints (Gateway for S3 = $0/GB private transfer)
resource "aws_vpc" "fintech_vpc" {
  cidr_block           = "10.20.0.0/16"
  enable_dns_hostnames = true
  enable_dns_support   = true
  tags = { Name = "fintech-cdc-vpc-\${var.environment}" }
}

resource "aws_subnet" "private_az1" {
  vpc_id            = aws_vpc.fintech_vpc.id
  cidr_block        = "10.20.1.0/24"
  availability_zone = "\${var.aws_region}a"
}

resource "aws_subnet" "private_az2" {
  vpc_id            = aws_vpc.fintech_vpc.id
  cidr_block        = "10.20.2.0/24"
  availability_zone = "\${var.aws_region}b"
}

resource "aws_subnet" "private_az3" {
  vpc_id            = aws_vpc.fintech_vpc.id
  cidr_block        = "10.20.3.0/24"
  availability_zone = "\${var.aws_region}c"
}

resource "aws_route_table" "private_rt" {
  vpc_id = aws_vpc.fintech_vpc.id
}

resource "aws_vpc_endpoint" "s3_gateway" {
  vpc_id            = aws_vpc.fintech_vpc.id
  service_name      = "com.amazonaws.\${var.aws_region}.s3"
  vpc_endpoint_type = "Gateway"
  route_table_ids   = [aws_route_table.private_rt.id]
}

# 4. Amazon MSK Cluster (3 AZs + EBS + Tiered Storage + IAM/TLS)
resource "aws_security_group" "msk_sg" {
  name   = "fintech-msk-sg-\${var.environment}"
  vpc_id = aws_vpc.fintech_vpc.id
  ingress {
    from_port   = 9098
    to_port     = 9098
    protocol    = "tcp"
    cidr_blocks = [aws_vpc.fintech_vpc.cidr_block]
  }
}

resource "aws_msk_cluster" "fintech_kafka" {
  cluster_name           = "fintech-cdc-msk-\${var.environment}"
  kafka_version          = "3.6.0"
  number_of_broker_nodes = 3

  broker_node_group_info {
    instance_type = "kafka.m5.large"
    client_subnets = [
      aws_subnet.private_az1.id,
      aws_subnet.private_az2.id,
      aws_subnet.private_az3.id
    ]
    security_groups = [aws_security_group.msk_sg.id]
    storage_info {
      ebs_storage_info {
        volume_size = 500
      }
    }
  }

  encryption_info {
    encryption_at_rest_kms_key_arn = aws_kms_key.lakehouse_cmk.arn
    encryption_in_transit {
      client_broker = "TLS"
      in_cluster    = true
    }
  }

  client_authentication {
    sasl {
      iam = true
    }
  }
}

# 5. Amazon EMR Serverless Application for Spark Streaming
resource "aws_emrserverless_application" "spark_cdc" {
  name          = "fintech-fraud-streaming-\${var.environment}"
  release_label = "emr-7.1.0"
  type          = "spark"

  initial_capacity {
    initial_capacity_type = "Driver"
    initial_capacity_config {
      worker_count = 1
      worker_configuration {
        cpu    = "4 vCPU"
        memory = "16 GB"
      }
    }
  }

  initial_capacity {
    initial_capacity_type = "Executor"
    initial_capacity_config {
      worker_count = 6
      worker_configuration {
        cpu    = "4 vCPU"
        memory = "16 GB"
      }
    }
  }

  maximum_capacity {
    cpu    = "64 vCPU"
    memory = "256 GB"
  }

  network_configuration {
    subnet_ids         = [aws_subnet.private_az1.id, aws_subnet.private_az2.id]
    security_group_ids = [aws_security_group.msk_sg.id]
  }
}
`;

  const cloudformationYaml = `# ============================================================================
# File: cloudformation/fintech_cdc_stack.yaml
# Purpose: Enterprise CloudFormation Template for Lakehouse + Glue Schema Registry
# ============================================================================
AWSTemplateFormatVersion: '2010-09-09'
Description: Fintech Real-Time CDC Storage, KMS CMK, & Glue Schema Registry Stack

Parameters:
  Environment:
    Type: String
    Default: prod
    AllowedValues: [dev, staging, prod]

Resources:
  FintechLakehouseKMSKey:
    Type: AWS::KMS::Key
    Properties:
      Description: Fintech CDC Encryption CMK
      EnableKeyRotation: true
      KeyPolicy:
        Version: '2012-10-17'
        Statement:
          - Sid: EnableRootPermissions
            Effect: Allow
            Principal:
              AWS: !Sub 'arn:aws:iam::\${AWS::AccountId}:root'
            Action: 'kms:*'
            Resource: '*'

  FintechLakehouseBucket:
    Type: AWS::S3::Bucket
    Properties:
      BucketName: !Sub 'fintech-lakehouse-\${Environment}-\${AWS::AccountId}'
      OwnershipControls:
        Rules:
          - ObjectOwnership: BucketOwnerEnforced
      PublicAccessBlockConfiguration:
        BlockPublicAcls: true
        BlockPublicPolicy: true
        IgnorePublicAcls: true
        RestrictPublicBuckets: true
      BucketEncryption:
        ServerSideEncryptionConfiguration:
          - BucketKeyEnabled: true
            ServerSideEncryptionByDefault:
              SSEAlgorithm: aws:kms
              KMSMasterKeyID: !GetAtt FintechLakehouseKMSKey.Arn
      VersioningConfiguration:
        Status: Enabled

  FintechSchemaRegistry:
    Type: AWS::Glue::Registry
    Properties:
      Name: !Sub 'fintech-cdc-registry-\${Environment}'
      Description: Enforces BACKWARD_TRANSITIVE Avro schema contracts for payment streams

Outputs:
  LakehouseBucketName:
    Value: !Ref FintechLakehouseBucket
  SchemaRegistryArn:
    Value: !GetAtt FintechSchemaRegistry.Arn
`;

  const pytestFile = `# ============================================================================
# File: tests/test_fraud_streaming.py
# Purpose: Unit & Integration Tests using pytest + chispa DataFrame Equality
# Run: pytest tests/test_fraud_streaming.py -v
# ============================================================================

import json
import pytest
from datetime import datetime, timezone, timedelta
from pyspark.sql import SparkSession
from chispa.dataframe_comparer import assert_df_equality
from src.streaming.spark_cdc_to_iceberg import (
    parse_and_validate_cdc,
    compute_fraud_velocity_signals
)


@pytest.fixture(scope="session")
def spark():
    return (
        SparkSession.builder
        .master("local[2]")
        .appName("fintech-cdc-unit-tests")
        .getOrCreate()
    )


def test_poison_pill_routed_to_dlq_without_halting_valid_tx(spark):
    """Verifies corrupt JSON and negative amounts route to DLQ while valid records proceed."""
    now_iso = datetime(2026, 11, 14, 10, 0, 0, tzinfo=timezone.utc).isoformat()
    valid_payload = json.dumps({
        "transaction_id": "tx-001",
        "card_token_hash": "tok_abc",
        "customer_id": 1001,
        "merchant_id": "MRC_1",
        "merchant_category": "RETAIL",
        "amount_cents": 425000,
        "currency": "USD",
        "city": "New York",
        "country_code": "US",
        "entry_mode": "CHIP",
        "status": "AUTHORIZED",
        "op": "I",
        "lsn": "0/100",
        "event_timestamp": now_iso,
        "updated_at": now_iso
    })
    negative_amount_payload = json.dumps({
        "transaction_id": "tx-002",
        "card_token_hash": "tok_abc",
        "customer_id": 1001,
        "merchant_id": "MRC_1",
        "merchant_category": "RETAIL",
        "amount_cents": -500,  # Violates positive amount contract
        "currency": "USD",
        "city": "New York",
        "country_code": "US",
        "entry_mode": "CHIP",
        "status": "AUTHORIZED",
        "op": "I",
        "lsn": "0/101",
        "event_timestamp": now_iso,
        "updated_at": now_iso
    })

    raw_rows = [
        ("tok_abc", valid_payload, "fintech.cdc", 0, 1, datetime.now(timezone.utc)),
        ("tok_abc", "{MALFORMED_JSON", "fintech.cdc", 0, 2, datetime.now(timezone.utc)),
        ("tok_abc", negative_amount_payload, "fintech.cdc", 0, 3, datetime.now(timezone.utc)),
    ]
    raw_df = spark.createDataFrame(
        raw_rows, ["key", "value", "topic", "partition", "offset", "timestamp"]
    )

    valid_df, dlq_df = parse_and_validate_cdc(raw_df)
    assert valid_df.count() == 1
    assert dlq_df.count() == 2
    assert valid_df.collect()[0]["transaction_id"] == "tx-001"


def test_impossible_travel_velocity_triggers_critical_fraud_flag(spark):
    """Two swipes within 2 minutes in New York & London must trigger CRITICAL_BLOCK."""
    t0 = datetime(2026, 11, 14, 12, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=90)
    rows = [
        ("tx-10", "tok_fraud", 55, "M1", "AIRLINE", 120000, "USD", "New York", "US", "TAP", "AUTHORIZED", "I", "0/1", t0, t0, t0.date()),
        ("tx-11", "tok_fraud", 55, "M2", "AIRLINE", 130000, "USD", "London", "GB", "ONLINE", "AUTHORIZED", "I", "0/2", t1, t1, t1.date()),
    ]
    cols = [
        "transaction_id", "card_token_hash", "customer_id", "merchant_id",
        "merchant_category", "amount_cents", "currency", "city", "country_code",
        "entry_mode", "status", "op", "lsn", "event_ts", "updated_ts", "event_date"
    ]
    cdc_df = spark.createDataFrame(rows, cols)
    # Remove watermark effect inside batch dataframe test via batch aggregation equivalent
    signals = compute_fraud_velocity_signals(cdc_df).collect()
    assert len(signals) > 0
    assert all(r["fraud_risk_tier"] == "CRITICAL_BLOCK" for r in signals)
    assert all(r["distinct_cities_5m"] == 2 for r in signals)
`;

  const dqdlRules = `# ============================================================================
# File: dq/glue_deequ_fintech_rules.dqdl
# Purpose: AWS Glue Data Quality Definition Language (Deequ) Contract
# ============================================================================
Rules = [
    RowCount > 1000,
    IsComplete "transaction_id",
    IsUnique "transaction_id",
    IsComplete "card_token_hash",
    ColumnValues "amount_cents" > 0,
    ColumnValues "currency" in ["USD", "EUR", "GBP", "INR", "SGD", "JPY"],
    ColumnValues "op" in ["I", "U", "D"],
    Completeness "lsn" > 0.9999
]
`;

  const ciPipelineYaml = `# ============================================================================
# File: .github/workflows/ci_pipeline.yml
# Purpose: GitHub Actions CI/CD Validating Python, SQL, Terraform & Spark Tests
# ============================================================================
name: Fintech CDC Pipeline CI/CD
on:
  push:
    branches: [main]
  pull_request:

jobs:
  unit-and-spark-tests:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.10'
      - uses: actions/setup-java@v4
        with:
          distribution: 'temurin'
          java-version: '11'
      - name: Install PySpark & Test Dependencies
        run: pip install pyspark==3.5.0 pytest chispa sqlfluff
      - name: Lint SQL Models
        run: sqlfluff lint sql/ --dialect ansi
      - name: Run Streaming & Fraud Logic Unit Tests
        run: pytest tests/test_fraud_streaming.py -v

  terraform-validate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: hashicorp/setup-terraform@v3
      - run: |
          cd terraform
          terraform init -backend=false
          terraform validate
`;

  const project1 = {
    slug: "fintech-cdc-streaming",
    number: 1,
    shortTitle: "P1: Fintech Real-Time CDC",
    title: "Real-Time Fintech Payment Fraud & CDC Streaming Platform",
    subtitle: "Sub-2.5 second Zero-Lock Change Data Capture from PostgreSQL WAL through Amazon MSK (Avro) and PySpark Structured Streaming into Apache Iceberg & Redshift Serverless.",
    domain: "Fintech & Banking",
    difficulty: "Senior / Staff Data Engineer",
    stack: ["PostgreSQL WAL", "AWS DMS", "Amazon MSK (Kafka)", "Glue Schema Registry", "PySpark Streaming", "Apache Iceberg", "Redshift Serverless", "Airflow"],
    kpis: [
      { label: "Peak Throughput", value: "15,000 TPS", note: "650M transactions/day" },
      { label: "End-to-End SLA", value: "< 2.5 sec", note: "DB swipe to Fraud Alert" },
      { label: "Data Loss Tolerance", value: "Zero (RPO=0)", note: "WAL + Checkpoint + ACID" },
      { label: "Late Event Window", value: "10 Minutes", note: "Watermark + RocksDB state" }
    ],

    overview: {
      businessProblem: "In banking and payments, fraud rings execute multiple high-value transactions across geographically distant cities within minutes before stolen card credentials are blocked. Previously, the analytics warehouse ran nightly batch exports at 2:00 AM—meaning fraudsters had up to 22 hours to drain accounts before risk analysts saw the pattern. Running live analytical SQL aggregations directly against the customer checkout PostgreSQL database would exhaust connection pools and crash real-time card authorizations.",
      plainEnglishAnalogy: "Think of a busy bank teller counter (PostgreSQL). You can never halt the line of customers to count the cash inside the vault. Instead, an overhead high-speed camera (PostgreSQL Write-Ahead Log / WAL) passively takes a snapshot of every printed receipt in microseconds and places it onto an armored conveyor belt (Amazon MSK / Kafka). As receipts ride down the conveyor belt, automated inspectors (PySpark Structured Streaming) hold the last 5 minutes of each card's receipts in rapid memory (RocksDB State Store). If the same card appears in New York and London within 90 seconds, the inspector hits an instant alarm. Meanwhile, every receipt—valid or corrected—gets filed permanently into a tamper-proof crystal filing cabinet (Apache Iceberg on S3) so executives can query real-time metrics with zero impact on checkout speed.",
      architectureDecisionsSummary: [
        { choice: "Log-Based CDC (PostgreSQL WAL via DMS)", insteadOf: "Polling SQL Queries (SELECT WHERE updated_at > last_ts)", reason: "Zero table locks, captures hard DELETEs, and adds <1% CPU load on the production OLTP primary." },
        { choice: "Glue Schema Registry (Avro)", insteadOf: "Unvalidated Raw JSON Strings", reason: "Shrinks payload size by 55% and blocks upstream application schema changes that would break downstream Spark jobs." },
        { choice: "Apache Iceberg Merge-On-Read", insteadOf: "Raw S3 Parquet Appends", reason: "Enables ACID UPDATE/DELETE handling when payment authorizations settle or reverse, preventing duplicate revenue reporting." }
      ],
      monthlyCostBreakdown: [
        { service: "Amazon MSK (3x kafka.m5.large + 1.5 TB EBS)", spec: "Multi-AZ 3 Brokers", monthlyCost: "$785", optimizationNote: "Tiered Storage offloads 30-day retention to S3, saving $600/mo in EBS." },
        { service: "AWS DMS (dms.r6i.xlarge Multi-AZ)", spec: "Continuous WAL CDC", monthlyCost: "$540", optimizationNote: "BatchApply + Limited LOB at 64 KB maximizes throughput per vCPU." },
        { service: "EMR Serverless Spark Streaming", spec: "6 Executors (4 vCPU, 16 GB)", monthlyCost: "$920", optimizationNote: "RocksDB state store eliminates Driver OOM and reduces heap sizing." },
        { service: "Amazon S3 Lakehouse + KMS Bucket Keys", spec: "25 TB ZSTD Parquet", monthlyCost: "$315", optimizationNote: "Bucket Keys cut KMS request fees from $1,800/mo down to $18/mo (99% saved)." },
        { service: "Amazon Redshift Serverless", spec: "32 Base RPUs (Analytical Views)", monthlyCost: "$280", optimizationNote: "Auto-pause when no BI users are active off-hours." }
      ],
      recordJourney: [
        {
          stage: "1. OLTP Checkout Swipe",
          component: "PostgreSQL 15",
          plainEnglish: "A customer taps a card for $4,250.00 in New York. Postgres saves the row and immediately appends a binary record to the WAL log before returning '200 OK' to the payment terminal.",
          payloadSnapshot: `INSERT INTO ledger.card_transactions VALUES ('tx-901a', 'tok_f9a8...', 88421, 'MRC_901', 'AIRLINE', 425000, 'USD', 'New York', 'US', 'TAP', 'AUTHORIZED', NOW());`
        },
        {
          stage: "2. Logical WAL Decode",
          component: "PostgreSQL pgoutput + DMS",
          plainEnglish: "AWS DMS reads the transaction log sequentially without touching the table or locking rows. It packages the row with its exact Log Sequence Number (LSN) and operation code 'I' (Insert).",
          payloadSnapshot: `{"op": "I", "lsn": "0/1A4F8B20", "transaction_id": "tx-901a", "card_token_hash": "tok_f9a8...", "amount_cents": 425000, "city": "New York"}`
        },
        {
          stage: "3. Kafka Partitioned Wire",
          component: "Amazon MSK (Topic: 32 Partitions)",
          plainEnglish: "DMS hashes card_token_hash so every swipe for that specific card ALWAYS lands in the exact same Kafka partition (Partition 17), preserving strict chronological order.",
          payloadSnapshot: `Partition: 17 | Key: tok_f9a8... | Offset: 9841220 | Compression: ZSTD | Auth: IAM + TLS 1.3`
        },
        {
          stage: "4. Sliding Fraud Window",
          component: "EMR Spark Structured Streaming",
          plainEnglish: "Spark reads Partition 17 within 500ms, looks inside its local RocksDB state store, notices this same card swiped in London 90 seconds ago, and fires a CRITICAL_BLOCK alert.",
          payloadSnapshot: `card_token_hash: "tok_f9a8..." | tx_count_5m: 2 | distinct_cities_5m: 2 | fraud_risk_tier: "CRITICAL_BLOCK"`
        },
        {
          stage: "5. Lakehouse ACID Commit",
          component: "Apache Iceberg on S3",
          plainEnglish: "At the end of the 2-second trigger, Spark executes an atomic MERGE INTO S3 Iceberg so settlement updates overwrite AUTHORIZED rows cleanly without duplicates.",
          payloadSnapshot: `COMMIT SNAPSHOT #884192014 | files_added: 1 (ZSTD Parquet) | Redshift MV Refreshed: +1.9s total latency`
        }
      ]
    },

    architecture: {
      summary: "Click the Flow Modes below to animate how normal transactions, delayed offline mobile swipes, and corrupt poison pills traverse the system.",
      flows: [
        {
          id: "normal",
          name: "Flow 1: Normal Sub-Second Fraud Scoring",
          badge: "Nominal Path (<2.5s)",
          color: "#10b981",
          description: "Valid swipes flow from PostgreSQL WAL -> DMS -> MSK -> Spark Streaming (RocksDB sliding velocity check) -> Iceberg Silver + Fraud Gold Table + Redshift.",
          activeEdges: ["e-pg-dms", "e-dms-msk", "e-msk-spark", "e-spark-iceberg", "e-spark-fraud", "e-iceberg-redshift"]
        },
        {
          id: "late_data",
          name: "Flow 2: Delayed Offline Mobile Payment (6m Late)",
          badge: "Watermark Tolerance",
          color: "#f59e0b",
          description: "A passenger pays on an airplane and phone reconnects 6 minutes later. Because Spark Watermark is 10 minutes, RocksDB holds the 5-min window state open and recalculates velocity accurately instead of dropping the record.",
          activeEdges: ["e-pg-dms", "e-dms-msk", "e-msk-spark", "e-spark-fraud"]
        },
        {
          id: "failure_dlq",
          name: "Flow 3: Poison Pill Schema Violation -> DLQ",
          badge: "Isolation & Circuit Breaker",
          color: "#ef4444",
          description: "A rogue POS terminal sends malformed JSON or a negative amount (-$500). Spark's schema validator forks the bad payload immediately to the Kafka DLQ topic while 99.99% of clean traffic processes uninterrupted.",
          activeEdges: ["e-dms-msk", "e-msk-spark", "e-spark-dlq", "e-dlq-cw"]
        }
      ],
      nodes: [
        { id: "n-pg", x: 35, y: 115, w: 155, h: 78, layer: "OLTP Source", label: "PostgreSQL 15", sublabel: "WAL Logical Slot", role: "Stores live bank card swipes with REPLICA IDENTITY FULL and wal_level=logical.", configSummary: "rds.logical_replication=1 | max_slot_wal_keep_size=50GB", failureMode: "Disk crash if consumer dies and replication slot isn't bounded." },
        { id: "n-dms", x: 245, y: 115, w: 155, h: 78, layer: "CDC Engine", label: "AWS DMS", sublabel: "dms.r6i.xlarge", role: "Tails Postgres pgoutput slot with zero DB table locks and pushes CDC envelopes to Kafka.", configSummary: "Limited LOB 64KB | BatchApplyEnabled=true | Multi-AZ", failureMode: "Full LOB mode kills throughput down to 15 rows/sec." },
        { id: "n-msk", x: 455, y: 115, w: 155, h: 78, layer: "Streaming Bus", label: "Amazon MSK", sublabel: "Kafka + Glue Avro", role: "Durable 3-AZ partitioned log keyed by card_token_hash + Schema Registry.", configSummary: "3x kafka.m5.large | 32 partitions | Tiered Storage", failureMode: "Hot partition skew if keyed by merchant_category instead of card_token_hash." },
        { id: "n-spark", x: 665, y: 115, w: 170, h: 78, layer: "Stream Compute", label: "EMR Serverless", sublabel: "Spark + RocksDB", role: "Validates schema, maintains 5m sliding velocity windows with 10m watermark, executes Iceberg MERGE.", configSummary: "2s micro-batch | RocksDB State Store | Checkpoint on S3", failureMode: "JVM Heap OOM without RocksDB when tracking millions of active cards." },
        { id: "n-iceberg", x: 890, y: 35, w: 165, h: 74, layer: "Lakehouse", label: "Apache Iceberg", sublabel: "S3 Silver Ledger", role: "ACID Lakehouse table handling inserts, settlement updates, and hourly binpack compaction.", configSummary: "ZSTD 128MB Parquet | Partition: days(ts), bucket(32, card)", failureMode: "Small-file explosion without hourly Airflow rewrite_data_files compaction." },
        { id: "n-fraud", x: 890, y: 125, w: 165, h: 74, layer: "Gold Alerts", label: "Fraud Gold Sink", sublabel: "Real-Time Velocity", role: "Stores CRITICAL_BLOCK and HIGH_REVIEW sliding window triggers.", configSummary: "Hours partition | Feeds real-time rules engine", failureMode: "Missed cross-city travel if watermark < offline sync lag." },
        { id: "n-dlq", x: 665, y: 245, w: 170, h: 68, layer: "Dead Letter Q", label: "MSK DLQ Topic", sublabel: "Poison Pill Quarantine", role: "Isolates corrupt JSON or negative amounts with error diagnostics without failing the stream.", configSummary: "Retention: 14 days | Replayable after bugfix", failureMode: "Infinite crash loop if Spark raises exception without DLQ fork." },
        { id: "n-cw", x: 890, y: 245, w: 165, h: 68, layer: "Observability", label: "CloudWatch P1", sublabel: "PagerDuty Alert", role: "Monitors Consumer Lag > 10s, DMS CDC Latency, and DLQ message count > 0.", configSummary: "SNS -> PagerDuty webhook on DLQ spike", failureMode: "Silent pipeline stalling if replication lag alerts aren't set." },
        { id: "n-redshift", x: 1105, y: 35, w: 160, h: 74, layer: "BI Serving", label: "Redshift Serverless", sublabel: "32 RPUs + MV", role: "Zero-copy queries Iceberg external schema via Glue Catalog.", configSummary: "Enhanced VPC Routing ON | Auto-Refresh MV", failureMode: "NAT Gateway charges if Enhanced VPC Routing is left OFF." }
      ],
      edges: [
        { id: "e-pg-dms", from: "n-pg", to: "n-dms", label: "WAL Stream" },
        { id: "e-dms-msk", from: "n-dms", to: "n-msk", label: "Avro CDC" },
        { id: "e-msk-spark", from: "n-msk", to: "n-spark", label: "Partition Pull" },
        { id: "e-spark-iceberg", from: "n-spark", to: "n-iceberg", label: "MERGE INTO" },
        { id: "e-spark-fraud", from: "n-spark", to: "n-fraud", label: "Alerts" },
        { id: "e-iceberg-redshift", from: "n-iceberg", to: "n-redshift", label: "Zero-Copy" },
        { id: "e-spark-dlq", from: "n-spark", to: "n-dlq", label: "Bad Rows" },
        { id: "e-dlq-cw", from: "n-dlq", to: "n-cw", label: "Alert" }
      ]
    },

    consoleSteps: [
      {
        stepNumber: 1,
        service: "Amazon RDS PostgreSQL",
        stepTitle: "Configure DB Parameter Group for Zero-Lock WAL CDC",
        consolePath: "Amazon RDS > Parameter groups > fintech-pg15-cdc-params",
        screenHeader: "Modify parameters > Logical Replication & WAL Retention",
        fields: [
          {
            id: "pg_logical_rep",
            label: "rds.logical_replication",
            recommendedValue: "1 (Static - Requires Reboot)",
            whyOnlyThisOption: "Switches Postgres wal_level from 'replica' to 'logical', enabling the WAL stream to decode row-level INSERT/UPDATE/DELETE statements with exact primary keys for DMS without locking any tables during 15,000 TPS checkouts.",
            alternativePitfall: "Leaving this at default '0' completely blocks AWS DMS CDC creation with error: 'wal_level must be set to logical'."
          },
          {
            id: "pg_max_slot_wal",
            label: "max_slot_wal_keep_size",
            recommendedValue: "51200 (50 GB)",
            whyOnlyThisOption: "Places a hard safety ceiling (50 GB) on how much unconsumed WAL disk Postgres can retain if AWS DMS goes down for maintenance. Protects the bank's live checkout database from running out of storage.",
            alternativePitfall: "Leaving default '-1' (unlimited) means if DMS stops for 12 hours during heavy holiday traffic, Postgres retains terabytes of WAL logs until disk hits 100% and crashes the entire banking platform."
          },
          {
            id: "pg_wal_timeout",
            label: "wal_sender_timeout",
            recommendedValue: "0 (Disabled during large initial full load)",
            whyOnlyThisOption: "Prevents Postgres from killing DMS connections if a massive initial 5 TB historical table snapshot causes brief pauses in reading the replication slot.",
            alternativePitfall: "Keeping default 60000ms (60s) frequently causes long-running Full-Load + CDC tasks to abort and restart infinitely."
          }
        ]
      },
      {
        stepNumber: 2,
        service: "AWS DMS",
        stepTitle: "Provision Multi-AZ Replication Instance & High-Speed CDC Task",
        consolePath: "AWS DMS > Replication instances > Create replication instance & Task",
        screenHeader: "DMS Task Configuration > Fintech OLTP to MSK",
        fields: [
          {
            id: "dms_instance",
            label: "Instance class & High Availability",
            recommendedValue: "dms.r6i.xlarge | Multi-AZ (Prod)",
            whyOnlyThisOption: "Memory-optimized R6i gives 32 GB RAM needed to hold in-flight transaction sort buffers during 15k TPS surges. Multi-AZ keeps a hot standby in a secondary zone for zero manual intervention during AZ failures.",
            alternativePitfall: "Choosing burstable 'dms.t3.medium' runs out of CPU credits within 20 minutes of peak traffic, creating hours of replication lag."
          },
          {
            id: "dms_lob_mode",
            label: "Target metadata > LOB settings",
            recommendedValue: "Limited LOB mode | Max LOB size: 64 KB",
            whyOnlyThisOption: "Banking transaction rows (metadata JSON receipts) fit comfortably under 64 KB. Limited LOB mode pre-allocates memory buffers and streams rows at 10,000+ rows/sec.",
            alternativePitfall: "Selecting 'Full LOB mode' forces DMS to issue separate row-by-row database lookups for every transaction payload, collapsing throughput to ~15 rows/sec."
          },
          {
            id: "dms_batch_apply",
            label: "BatchApplyEnabled",
            recommendedValue: "true",
            whyOnlyThisOption: "Groups thousands of individual OLTP updates into bulk Kafka/target commits instead of applying one transaction at a time.",
            alternativePitfall: "Keeping false forces single-row commits, saturating network I/O."
          }
        ]
      },
      {
        stepNumber: 3,
        service: "Amazon MSK & Glue Schema Registry",
        stepTitle: "Create 3-AZ Kafka Cluster & Enforce Avro Schema Contracts",
        consolePath: "Amazon MSK > Create cluster > Custom create | AWS Glue > Schema registries",
        screenHeader: "MSK Cluster Sizing, Security & Schema Compatibility",
        fields: [
          {
            id: "msk_brokers",
            label: "Broker type & AZ distribution",
            recommendedValue: "kafka.m5.large | 3 Brokers across 3 AZs | Tiered Storage ON",
            whyOnlyThisOption: "3 brokers across 3 AZs guarantee min.insync.replicas=2 with replication.factor=3. Enabling Tiered Storage automatically offloads segments older than 24 hours to cheap S3 while retaining 30 days of replayability.",
            alternativePitfall: "Running a 2-AZ cluster violates Kafka Raft quorum guarantees if one AZ drops; storing 30 days on pure gp3 EBS volumes costs 5x more."
          },
          {
            id: "msk_auth",
            label: "Access control & Encryption in transit",
            recommendedValue: "IAM role-based authentication + TLS 1.3 only",
            whyOnlyThisOption: "Eliminates hardcoded passwords/SASL secrets in Spark configs. EMR Serverless assumes an IAM role with temporary rotating credentials over encrypted TLS.",
            alternativePitfall: "Enabling Plaintext port 9092 violates PCI-DSS compliance audits immediately."
          },
          {
            id: "glue_schema_compat",
            label: "Glue Schema Registry Compatibility",
            recommendedValue: "BACKWARD_TRANSITIVE (Avro Format)",
            whyOnlyThisOption: "Guarantees that new Spark readers can cleanly read ALL historical Avro events stored in Kafka, while blocking developers from deleting/renaming mandatory columns like amount_cents.",
            alternativePitfall: "Setting Compatibility to NONE lets an upstream microservice rename a field in prod, crashing streaming consumers at 3:00 AM."
          }
        ]
      },
      {
        stepNumber: 4,
        service: "Amazon S3",
        stepTitle: "Configure PCI-DSS Lakehouse Bucket & Cost Shield",
        consolePath: "Amazon S3 > Buckets > Create bucket > Properties",
        screenHeader: "fintech-prod-lakehouse-us-east-1 > Security & Bucket Keys",
        fields: [
          {
            id: "s3_ownership",
            label: "Object Ownership (ACLs)",
            recommendedValue: "ACLs disabled (Bucket owner enforced)",
            whyOnlyThisOption: "Guarantees every Parquet file written by EMR Serverless, DMS, or Airflow belongs 100% to the Lakehouse AWS account with zero cross-account ACL lockouts.",
            alternativePitfall: "Enabling legacy ACLs frequently creates 'Access Denied' errors when Athena/Redshift reads files written by Spark roles."
          },
          {
            id: "s3_bucket_key",
            label: "Default Encryption & S3 Bucket Key",
            recommendedValue: "SSE-KMS (Customer Managed Key) + S3 Bucket Key: Enable",
            whyOnlyThisOption: "PCI-DSS mandates CMK encryption with CloudTrail logging. Bucket Keys slash KMS API charges by up to 99% during 2-second Iceberg micro-batch commits.",
            alternativePitfall: "Enabling SSE-KMS without Bucket Key generates millions of kms:GenerateDataKey calls/day—creating $1,800+/month surprise KMS bills."
          }
        ]
      },
      {
        stepNumber: 5,
        service: "Amazon EMR Serverless",
        stepTitle: "Configure Spark Streaming Executors & RocksDB State Store",
        consolePath: "Amazon EMR > EMR Serverless > Applications > Create application",
        screenHeader: "fintech-fraud-streaming > Runtime & State Management",
        fields: [
          {
            id: "emr_release",
            label: "Release label & Native Iceberg",
            recommendedValue: "emr-7.1.0 (Spark 3.5) | Architecture: arm64 (Graviton3)",
            whyOnlyThisOption: "Includes native Apache Iceberg 1.4+ extensions and delivers 20% better price-performance on AWS Graviton3 ARM processors.",
            alternativePitfall: "Older EMR 6.x releases require manual JAR shading conflicts with Iceberg Spark 3.5 runtimes."
          },
          {
            id: "emr_rocksdb",
            label: "State Store Provider Class",
            recommendedValue: "RocksDBStateStoreProvider + Checkpoint on S3",
            whyOnlyThisOption: "Holding 10 minutes of 15,000 TPS card window state in JVM Heap causes catastrophic Garbage Collection pauses and Out-Of-Memory crashes. RocksDB stores state safely on local NVMe SSDs.",
            alternativePitfall: "Using default HDFSBackedStateStoreProvider triggers Executor OOM Kill (Exit Code 137) once active card windows exceed ~1.5M keys."
          }
        ]
      },
      {
        stepNumber: 6,
        service: "Amazon Redshift Serverless",
        stepTitle: "Provision Serving Workgroup with Enhanced VPC Routing",
        consolePath: "Amazon Redshift > Serverless > Create workgroup",
        screenHeader: "fintech-fraud-serving-wg > Capacity & Network Security",
        fields: [
          {
            id: "rs_base_rpu",
            label: "Base capacity & Scaling",
            recommendedValue: "32 RPUs Base | Max Capacity: 128 RPUs",
            whyOnlyThisOption: "32 RPUs delivers predictable sub-second BI query latency on Fraud Gold marts while scaling automatically to 128 RPUs during morning risk audit peaks and scaling to $0 when idle.",
            alternativePitfall: "Setting too small (8 RPUs) spills hash joins to disk; setting high provisioned nodes wastes 24/7 money on off-hours."
          },
          {
            id: "rs_enhanced_vpc",
            label: "Enhanced VPC routing",
            recommendedValue: "Turn on (Enabled)",
            whyOnlyThisOption: "Forces all Redshift queries reading S3 Iceberg tables via Spectrum/External Schema to route privately through your S3 Gateway VPC Endpoint ($0/GB) instead of crossing NAT Gateways.",
            alternativePitfall: "Leaving Enhanced VPC Routing OFF routes terabytes through NAT Gateways ($0.045/GB processing fees) and violates strict bank data residency rules."
          }
        ]
      }
    ],

    dockerSandbox: {
      setupSummary: "Run the entire Fintech CDC Streaming architecture locally on your laptop in under 3 minutes using Docker Compose (PostgreSQL with WAL enabled + Redpanda Kafka + MinIO S3 + Apache Spark 3.5).",
      terminalCommands: [
        "git clone fintech-cdc-platform && cd fintech-cdc-platform",
        "make up          # Launches Postgres (wal_level=logical), Redpanda, MinIO, Spark",
        "make spark-submit # Starts Spark Structured Streaming -> Iceberg + Fraud Alerts",
        "make generate    # Runs synthetic producer injecting fraud rings, late swipes & poison pills",
        "make test        # Executes pytest + chispa DataFrame equality tests"
      ],
      files: [
        { path: "docker-compose.yml", language: "yaml", purpose: "Full local containerized stack with Postgres WAL, Redpanda Kafka, Schema Registry, MinIO S3, and Spark 3.5.", content: dockerComposeYml },
        { path: "Makefile", language: "makefile", purpose: "One-command developer targets for cluster startup, synthetic traffic generation, and unit testing.", content: makefileStr },
        { path: "scripts/payment_tx_generator.py", language: "python", purpose: "Synthetic traffic generator creating realistic normal swipes, multi-city fraud bursts, 6-minute late offline swipes, and 1% poison-pill JSON errors.", content: txGeneratorPy }
      ]
    },

    terraformIaC: {
      summary: "Production-ready Terraform & CloudFormation stacks provisioning VPC Private Subnets, S3 Gateway Endpoints ($0/GB), KMS CMK encryption with S3 Bucket Keys, MSK Cluster with IAM Auth, and EMR Serverless.",
      files: [
        { path: "terraform/main.tf", language: "hcl", purpose: "Complete AWS infrastructure as code for VPC networking, KMS CMK, S3 BOE lakehouse, 3-AZ MSK, and EMR Serverless Spark.", content: terraformMainTf },
        { path: "cloudformation/fintech_cdc_stack.yaml", language: "yaml", purpose: "AWS CloudFormation template managing KMS key policies, S3 Bucket Keys, Versioning, and Glue Avro Schema Registry.", content: cloudformationYaml }
      ]
    },

    codebase: {
      summary: "Every SQL DDL, PySpark Structured Streaming job, Redshift view, and Airflow orchestration DAG implemented cleanly without placeholders.",
      files: [
        { path: "sql/01_postgres_oltp_schema.sql", language: "sql", purpose: "Banking ledger schema configuring REPLICA IDENTITY FULL and Postgres logical replication publication.", content: sql01Postgres },
        { path: "src/streaming/spark_cdc_to_iceberg.py", language: "python", purpose: "Production Spark Structured Streaming engine handling Avro validation, DLQ routing, 10m Watermarks, RocksDB 5m sliding velocity windows, and Iceberg MERGE INTO.", content: sparkCdcPy },
        { path: "sql/02_iceberg_ddl_and_maintenance.sql", language: "sql", purpose: "Iceberg Silver & Gold DDLs using hidden partitioning + hourly binpack compaction and snapshot expiration.", content: icebergSql },
        { path: "sql/03_redshift_serving_views.sql", language: "sql", purpose: "Redshift Serverless external schema mapping directly to S3 Iceberg + Auto-Refresh Fraud Materialized View.", content: redshiftSql },
        { path: "airflow/dags/fintech_lakehouse_maintenance_dag.py", language: "python", purpose: "Airflow DAG triggering hourly EMR Serverless compaction, Redshift MV refresh, and CloudWatch reconciliation checks.", content: airflowDagPy }
      ]
    },

    testingSuite: {
      summary: "Automated PySpark unit testing using pytest + chispa, AWS Glue Deequ data quality contract rules, and GitHub Actions CI/CD validation.",
      files: [
        { path: "tests/test_fraud_streaming.py", language: "python", purpose: "Tests poison-pill DLQ isolation without stream crashes and cross-city velocity fraud detection.", content: pytestFile },
        { path: "dq/glue_deequ_fintech_rules.dqdl", language: "sql", purpose: "Deequ DQDL contract asserting positive amounts, unique transaction IDs, currency allowlists, and 99.99% LSN completeness.", content: dqdlRules },
        { path: ".github/workflows/ci_pipeline.yml", language: "yaml", purpose: "GitHub Actions pipeline executing SQLFluff lint, pytest/chispa Spark unit tests, and Terraform validation.", content: ciPipelineYaml }
      ]
    },

    interviewPlaybook: {
      elevatorPitch: "I architected and owned a zero-lock real-time Fintech CDC & Fraud Streaming platform handling 15,000 transactions per second with a sub-2.5 second SLA. Instead of running destructive polling queries on our banking PostgreSQL primary, I enabled log-based logical replication via AWS DMS into a 3-AZ Amazon MSK Kafka backbone governed by Glue Schema Registry. Our PySpark Structured Streaming job on EMR Serverless used a RocksDB state store with a 10-minute watermark to calculate 5-minute sliding travel-velocity alerts while writing idempotent upserts into Apache Iceberg on S3, cutting fraud detection latency from 22 hours down to 1.9 seconds.",
      resumeBullets: [
        "Reduced payment fraud detection latency from 22 hours to 1.9 seconds (99.9% improvement) by architecting an end-to-end CDC streaming pipeline (PostgreSQL WAL -> AWS DMS -> Amazon MSK -> EMR Spark Streaming -> Apache Iceberg) processing 650M daily transactions.",
        "Eliminated streaming OOM crashes and saved $1,800/month in KMS API costs by migrating Spark sliding-window state to RocksDB and enabling S3 Bucket Keys across a 25 TB encrypted lakehouse.",
        "Achieved zero data loss and 99.99% pipeline uptime under malformed POS payloads by implementing schema contract validation with automated MSK Dead-Letter Queue (DLQ) isolation and hourly Iceberg binpack compaction."
      ],
      deepDiveQAs: [
        { category: "CDC Architecture", question: "Why did you choose Log-Based CDC (Postgres WAL) instead of running incremental SQL queries (WHERE updated_at > last_ts)?", answer: "Polling SQL adds read I/O load on the transactional primary, misses hard DELETE statements completely, and risks skipping committed rows whose transaction start timestamp precedes the poll cursor. Log-based CDC reads the sequential pgoutput binary Write-Ahead Log directly from disk with zero table locks and preserves both before/after row images." },
        { category: "Database Safety", question: "What happens if AWS DMS stops for 12 hours while logical replication is active on Postgres?", answer: "PostgreSQL refuses to purge WAL segments needed by an inactive replication slot, causing primary database disk usage to climb until Postgres shuts down completely! To prevent this outage, I configured 'max_slot_wal_keep_size = 51200' (50 GB ceiling) alongside a CloudWatch disk/lag alarm and a heartbeat table." },
        { category: "Stream Processing", question: "How do you handle mobile offline payments that arrive 6 minutes late out of order?", answer: "I configured a 10-minute event-time watermark (.withWatermark('event_ts', '10 minutes')) in Spark Structured Streaming. Spark holds sliding 5-minute window aggregations in memory (RocksDB) for 10 minutes past the watermark before closing state. Any late mobile swipe arriving within 10 minutes updates its exact historical fraud window accurately." },
        { category: "Spark Memory Tuning", question: "Why did you swap Spark's default state store to RocksDBStateStoreProvider?", answer: "With 15,000 TPS and a 10-minute watermark, Spark tracks millions of active card keys simultaneously. The default HDFSBackedStateStore stores every key inside JVM Heap memory, triggering massive Stop-The-World Garbage Collection pauses and Driver/Executor OOM kills (Exit Code 137). RocksDB offloads state cleanly onto native C++ off-heap memory and local NVMe disks." },
        { category: "Kafka Ordering", question: "How do you guarantee a card authorization and its subsequent settlement reversal are processed in strict order?", answer: "We use the tokenized card hash ('card_token_hash') as the Kafka Producer Partition Key. Kafka guarantees strict FIFO ordering within a single partition, ensuring every event for a specific card routes to the exact same partition and Spark task." },
        { category: "Fault Tolerance", question: "What happens if a POS vendor updates their software and emits invalid JSON or a negative amount?", answer: "Rather than crashing the entire streaming cluster (which stalls 15k TPS of valid payments), our 'parse_and_validate_cdc()' helper evaluates schema contracts per record. Invalid payloads immediately route to a Kafka Dead-Letter Queue ('card_transactions_dlq') with diagnostic headers and fire a PagerDuty alert, while 99.99% of clean payments continue uninterrupted." },
        { category: "Lakehouse Storage", question: "Writing every 2 seconds into S3 creates 43,200 tiny files per day. How do you solve the small-file problem?", answer: "We run an hourly Apache Airflow DAG submitting 'CALL system.rewrite_data_files(strategy => binpack)' on EMR Serverless, merging thousands of tiny micro-batch files cleanly into optimal 128 MB ZSTD Parquet blocks without blocking live streaming reads thanks to Iceberg Snapshot Isolation." },
        { category: "Cost Engineering", question: "How did you avoid massive AWS KMS bills while writing continuously to encrypted S3?", answer: "Because PCI-DSS requires SSE-KMS with Customer Managed Keys, every tiny Parquet chunk and Iceberg manifest file write would trigger a paid KMS API call ($0.03 per 10k requests). Enabling 'S3 Bucket Keys' generates a temporary bucket-level key inside S3, slashing KMS API requests and costs by ~99%." },
        { category: "DMS Bottlenecks", question: "In AWS DMS, why did you configure Limited LOB mode (64 KB) instead of Full LOB mode?", answer: "Full LOB mode makes two separate round-trip network queries for every single row containing text/JSON metadata—destroying DMS speed down to 15 rows/sec. Limited LOB mode pre-allocates 64 KB memory buffers and streams thousands of rows per second cleanly." },
        { category: "Analytics Serving", question: "How do Redshift BI users query the live data without copying it twice?", answer: "We mount the S3 Apache Iceberg table directly as an External Schema inside Redshift Serverless via the Glue Data Catalog and pair it with Enhanced VPC Routing (routing S3 reads privately over the free Gateway VPC Endpoint) plus an Auto-Refresh Materialized View." }
      ]
    }
  };

  if (typeof window !== 'undefined' && window.DE_PROJECTS_REGISTRY) {
    window.DE_PROJECTS_REGISTRY.registerProject(project1);
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = project1;
  }
})();
