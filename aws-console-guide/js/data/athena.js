/**
 * AWS Data Engineering Console Walkthrough: Amazon Athena
 * Covers Engine v3 (Trino), Workgroup governance, S3 result encryption, partition projection, and Spark notebooks.
 */
(function () {
  'use strict';

  const serviceData = {
    id: "athena",
    title: "Amazon Athena",
    fullTitle: "Amazon Athena (Serverless SQL & Spark Engine v3)",
    category: "Query & Analytics",
    categoryId: "query",
    icon: "athena-icon",
    summary: "Serverless interactive query engine using standard ANSI SQL and Trino against Amazon S3 data lakes with workgroup cost boundaries, partition projection, and query result caching.",
    consolePath: "Amazon Athena > Workgroups > Create workgroup",
    steps: [
      {
        stepNumber: 1,
        stepTitle: "Workgroup Details & Cost Governance",
        screenHeader: "Athena > Workgroups > Create workgroup",
        breadcrumbs: ["Amazon Athena", "Workgroups", "Create workgroup"],
        stepDescription: "Establish dedicated security and financial boundaries for analytics workloads, preventing runaway scans and separating team environments.",
        infoAlert: {
          type: "info",
          title: "Multi-Tenant Workgroup Isolation",
          content: "Always assign distinct workgroups for automated scheduled ETL, ad-hoc BI analysts, and data science notebooks to prevent noisy-neighbor contention and enforce strict per-query data limits."
        },
        sections: [
          {
            sectionTitle: "Workgroup settings",
            description: "Configure query result locations, encryption, and data scanned limits.",
            fields: [
              {
                id: "workgroup_name",
                label: "Workgroup name",
                awsParam: "WorkGroup.Name",
                type: "text",
                recommendedValue: "de-production-analytics-wg",
                options: [],
                whyOption: "Workgroups act as security and billing boundaries. Dedicated workgroups per environment (dev/stage/prod) or domain prevent ad-hoc developer queries from competing with production ETL or exhausting service quotas.",
                alternatives: "Using the default 'primary' workgroup for all users mixes development and production query billing, making per-team cost attribution impossible.",
                samplePayload: "de-production-analytics-wg",
                costPerfImpact: "Enables granular AWS Cost Allocation Tagging and CloudWatch billing alarms per team or pipeline."
              },
              {
                id: "workgroup_description",
                label: "Description",
                awsParam: "WorkGroup.Description",
                type: "text",
                recommendedValue: "Production workgroup for daily ETL and BI dashboards with strict cost ceilings and KMS encryption.",
                options: [],
                whyOption: "Essential for governance and compliance auditing, clarifying ownership and purpose across federated data teams.",
                alternatives: "Leaving description blank obscures team ownership and complicates administrative audits in enterprise environments.",
                samplePayload: null
              },
              {
                id: "data_scanned_limit",
                label: "Per-query data usage control",
                awsParam: "WorkGroupConfiguration.BytesScannedCutoffPerQuery",
                type: "text",
                recommendedValue: "100 GB",
                options: [],
                whyOption: "Enforces a hard financial circuit breaker against runaway full-table unpartitioned scans (e.g. an accidental 'SELECT *' across a 10 TB lake that would cost $50 per single execution).",
                alternatives: "Omitting the cutoff leaves the account vulnerable to multi-thousand-dollar accidental query bills caused by missing WHERE clauses or bad joins.",
                samplePayload: "107374182400",
                costPerfImpact: "Guarantees that no single query can exceed $0.50 (Athena charges $5.00 per TB scanned)."
              },
              {
                id: "publish_metrics",
                label: "Publish query metrics to Amazon CloudWatch",
                awsParam: "WorkGroupConfiguration.PublishCloudWatchMetricsEnabled",
                type: "toggle",
                recommendedValue: "Enabled",
                options: [],
                whyOption: "Emits critical execution metrics (DataScannedInBytes, QueryPlanningTime, QueryExecutionTime, EngineExecutionTime) to CloudWatch namespace AWS/Athena for telemetry dashboards and PagerDuty alerts.",
                alternatives: "Disabling metrics blinds platform engineers to query degradation, scan volume trends, and SLA breaches.",
                samplePayload: null
              }
            ]
          }
        ]
      },
      {
        stepNumber: 2,
        stepTitle: "Engine Version 3 & Query Result Reuse",
        screenHeader: "Athena > Workgroups > Query engine",
        breadcrumbs: ["Amazon Athena", "Workgroups", "Edit workgroup", "Query engine"],
        stepDescription: "Configure modern Trino engine runtime enhancements and sub-second query result caching.",
        sections: [
          {
            sectionTitle: "Query engine version",
            description: "Upgrade Trino runtime and configure query caching.",
            fields: [
              {
                id: "engine_version",
                label: "Athena engine version",
                awsParam: "WorkGroupConfiguration.EngineVersion.SelectedEngineVersion",
                type: "radio",
                recommendedValue: "Athena engine version 3",
                options: [
                  {
                    value: "Athena engine version 3",
                    label: "Athena engine version 3 (recommended)",
                    recommended: true,
                    description: "Built on Trino 430+ with vectorized parquet reader, dynamic filtering, and native Iceberg/Delta lake support."
                  },
                  {
                    value: "Athena engine version 2",
                    label: "Athena engine version 2",
                    recommended: false,
                    description: "Legacy Presto 0.217 runtime without modern Lakehouse optimizations or vectorized scanning."
                  }
                ],
                whyOption: "Provides 3-5x faster analytical scan execution, support for Iceberg v2 row-level deletes, vectorized reader optimizations, and dynamic partition pruning for complex joins.",
                alternatives: "Engine v2 (legacy Presto 0.217) lacks modern lakehouse optimizations, suffers slow window aggregations, and is slated for eventual AWS deprecation.",
                samplePayload: null,
                costPerfImpact: "Cuts query runtimes by up to 60%, reducing compute wait time and downstream dashboard loading lag."
              },
              {
                id: "upgrade_mode",
                label: "Query engine upgrade type",
                awsParam: "WorkGroupConfiguration.EngineVersion.EffectiveEngineVersion",
                type: "radio",
                recommendedValue: "Automatic",
                options: [
                  {
                    value: "Automatic",
                    label: "Automatic (recommended)",
                    recommended: true,
                    description: "AWS automatically upgrades to minor patch versions containing bug fixes and performance improvements."
                  },
                  {
                    value: "Manual",
                    label: "Manual",
                    recommended: false,
                    description: "Pins engine to a specific version; requires manual validation and upgrades."
                  }
                ],
                whyOption: "Ensures the workgroup automatically receives backward-compatible performance patches, security updates, and connector enhancements without operational overhead.",
                alternatives: "Manual pinning risks running on unpatched runtimes with known security vulnerabilities and missing performance patches.",
                samplePayload: null
              },
              {
                id: "enable_result_reuse",
                label: "Enable query result reuse",
                awsParam: "WorkGroupConfiguration.ResultConfiguration.QueryResultsReuseConfiguration.EnableQueryResultsReuse",
                type: "toggle",
                recommendedValue: "Enabled",
                options: [],
                whyOption: "Massive cost and latency optimization: When multiple users or BI dashboards execute the identical query within the TTL window, Athena returns the cached S3 result in <200ms without rescanning data, dropping scan costs to $0.00.",
                alternatives: "Disabling result reuse forces Athena to rescan underlying S3 tables repeatedly for every page refresh or dashboard viewer, multiplying query costs.",
                samplePayload: null,
                costPerfImpact: "Reduces scan costs to $0.00 for cache hits while delivering sub-second response times for dashboard viewers."
              },
              {
                id: "max_cache_age",
                label: "Maximum cache age",
                awsParam: "WorkGroupConfiguration.ResultConfiguration.QueryResultsReuseConfiguration.MaxQueryResultsReuseAgeInMinutes",
                type: "number",
                recommendedValue: "60 minutes",
                options: [],
                whyOption: "60 minutes matches standard hourly ETL batch refreshes. Guarantees BI users see lightning-fast consistent aggregations while avoiding stale data reads after batch ingestion completes.",
                alternatives: "Setting cache age to days can serve stale numbers after underlying tables update; setting it to 1 minute eliminates caching benefits for recurring reports.",
                samplePayload: "60"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 3,
        stepTitle: "Query Result Storage & KMS Encryption",
        screenHeader: "Athena > Workgroups > Manage workgroup > Query result settings",
        breadcrumbs: ["Amazon Athena", "Workgroups", "Query result configuration"],
        stepDescription: "Configure dedicated S3 output locations, enforce encryption at rest, and prevent data exfiltration.",
        sections: [
          {
            sectionTitle: "S3 query result bucket & security",
            description: "Define query output locations, KMS key wrapping, and client override policies.",
            fields: [
              {
                id: "query_result_location",
                label: "Location of query result",
                awsParam: "ResultConfiguration.OutputLocation",
                type: "text",
                recommendedValue: "s3://de-analytics-query-results-prod-us-east-1/athena-results/",
                options: [],
                whyOption: "Athena persists every query result as a CSV and metadata file. Isolating outputs to a dedicated bucket with an S3 Lifecycle rule (e.g. 7-day expiration) avoids mixing ephemeral logs with core lake assets.",
                alternatives: "Directing results to the primary data lake bucket pollutes raw/gold prefixes and creates hundreds of thousands of orphaned small CSV files.",
                samplePayload: "s3://de-analytics-query-results-prod-us-east-1/athena-results/",
                costPerfImpact: "Pairing this bucket with an S3 Lifecycle rule (expire objects after 7 days) prevents runaway storage costs from historical query logs."
              },
              {
                id: "expected_bucket_owner",
                label: "Expected bucket owner",
                awsParam: "ResultConfiguration.ExpectedBucketOwner",
                type: "text",
                recommendedValue: "123456789012",
                options: [],
                whyOption: "Critical security control: Prevents S3 bucket spoofing or malicious bucket recreation attacks if an output bucket is accidentally deleted and re-registered in an external account. Athena validates account ID before writing.",
                alternatives: "Omitting expected bucket owner creates a security vulnerability where queries could write sensitive outputs to an external attacker's bucket.",
                samplePayload: "123456789012"
              },
              {
                id: "encrypt_query_results",
                label: "Encrypt query results",
                awsParam: "ResultConfiguration.EncryptionConfiguration.EncryptionOption",
                type: "radio",
                recommendedValue: "SSE-KMS",
                options: [
                  {
                    value: "SSE-KMS",
                    label: "SSE-KMS (AWS Key Management Service)",
                    recommended: true,
                    description: "Enforces customer-controlled encryption with CloudTrail audit logging on every result decryption."
                  },
                  {
                    value: "SSE-S3",
                    label: "SSE-S3 (Amazon S3-managed keys)",
                    recommended: false,
                    description: "Transparent encryption without fine-grained IAM key policies or decrypt audit trails."
                  },
                  {
                    value: "CSE-KMS",
                    label: "CSE-KMS (Client-side encryption)",
                    recommended: false,
                    description: "Requires client-side SDK integration; rarely supported by standard BI tools."
                  }
                ],
                whyOption: "Enforces enterprise cryptographic protection at rest for temporary query outputs containing sensitive PII or financial metrics. Emits CloudTrail logs for every decrypt access.",
                alternatives: "SSE-S3 does not provide auditable decrypt logging or cross-account access boundaries via KMS key policies.",
                samplePayload: null
              },
              {
                id: "kms_key",
                label: "KMS key",
                awsParam: "ResultConfiguration.EncryptionConfiguration.KmsKey",
                type: "text",
                recommendedValue: "arn:aws:kms:us-east-1:123456789012:key/de-athena-results-key",
                options: [],
                whyOption: "Customer Managed Keys (CMKs) enable cross-account access, automated annual rotation, and strict separation of duties between platform admins and database users.",
                alternatives: "Using the default 'aws/athena' managed key prevents cross-account query sharing and custom key policies required by SOC2/HIPAA.",
                samplePayload: "arn:aws:kms:us-east-1:123456789012:key/de-athena-results-key"
              },
              {
                id: "override_client_settings",
                label: "Override client-side settings",
                awsParam: "WorkGroupConfiguration.EnforceWorkGroupConfiguration",
                type: "toggle",
                recommendedValue: "Enabled",
                options: [],
                whyOption: "Paramount data engineering governance: When enabled, Athena ignores client-specified S3 paths (from JDBC/ODBC, boto3, Superset, or Tableau) and forces all queries into the designated workgroup S3 bucket and encryption key, preventing data exfiltration.",
                alternatives: "Leaving unchecked permits any developer script or third-party tool to override output buckets, leaking unencrypted data to unapproved locations.",
                samplePayload: null
              }
            ]
          }
        ]
      },
      {
        stepNumber: 4,
        stepTitle: "Partition Projection & Glue DDL Configuration",
        screenHeader: "Athena > Query editor > Table DDL & Partition Projection",
        breadcrumbs: ["Amazon Athena", "Query editor", "Partition projection DDL"],
        stepDescription: "Configure in-memory partition projection to bypass AWS Glue GetPartitions API bottlenecks for high-cardinality partitioned datasets.",
        infoAlert: {
          type: "info",
          title: "Bypassing the Glue Partition Bottleneck",
          content: "Tables with hundreds of thousands of partitions encounter multi-second latency or API throttling during Glue GetPartitions calls. Partition Projection calculates partition locations in-memory via deterministic DDL templates in sub-millisecond time."
        },
        sections: [
          {
            sectionTitle: "Partition projection table properties",
            description: "Define deterministic partition ranges and storage location templates directly in Hive DDL.",
            fields: [
              {
                id: "projection_enabled",
                label: "Enable partition projection",
                awsParam: "Table.Parameters['projection.enabled']",
                type: "toggle",
                recommendedValue: "true",
                options: [],
                whyOption: "Bypasses the AWS Glue GetPartitions API completely. Athena computes partition paths directly in memory using mathematical and date ranges, reducing query planning time from seconds to milliseconds.",
                alternatives: "Standard Glue partition crawling requires running crawlers or 'MSCK REPAIR TABLE' after every ingestion batch, which fails or times out on large lakes with millions of files.",
                samplePayload: "'projection.enabled' = 'true'",
                costPerfImpact: "100% free; eliminates Glue Catalog API request charges and speeds up query planning by up to 95%."
              },
              {
                id: "projection_storage_template",
                label: "Storage location template",
                awsParam: "Table.Parameters['storage.location.template']",
                type: "code",
                recommendedValue: "s3://company-de-lake-prod-us-east-1/telemetry/year=${year}/month=${month}/day=${day}/",
                options: [],
                whyOption: "Specifies the parameterized path structure for partition pruning. Athena dynamically substitutes query filter values directly into the template to pinpoint the exact S3 prefix to scan.",
                alternatives: "Without an explicit location template, Athena must fall back to standard hierarchical directory crawling.",
                samplePayload: "CREATE EXTERNAL TABLE IF NOT EXISTS lakehouse_silver.telemetry_events (\n    device_id STRING,\n    metric_name STRING,\n    metric_value DOUBLE,\n    recorded_at TIMESTAMP\n)\nPARTITIONED BY (\n    year INT,\n    month INT,\n    day INT\n)\nROW FORMAT SERDE 'org.apache.hadoop.hive.ql.io.parquet.serde.ParquetHiveSerDe'\nSTORED AS INPUTFORMAT 'org.apache.hadoop.hive.ql.io.parquet.MapredParquetInputFormat'\nOUTPUTFORMAT 'org.apache.hadoop.hive.ql.io.parquet.MapredParquetOutputFormat'\nLOCATION 's3://company-de-lake-prod-us-east-1/telemetry/'\nTBLPROPERTIES (\n    'projection.enabled' = 'true',\n    'projection.year.type' = 'integer',\n    'projection.year.range' = '2024,2030',\n    'projection.month.type' = 'integer',\n    'projection.month.range' = '1,12',\n    'projection.month.digits' = '2',\n    'projection.day.type' = 'integer',\n    'projection.day.range' = '1,31',\n    'projection.day.digits' = '2',\n    'storage.location.template' = 's3://company-de-lake-prod-us-east-1/telemetry/year=${year}/month=${month}/day=${day}/'\n);"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 5,
        stepTitle: "Athena Federated Queries & Apache Iceberg ACID Operations",
        screenHeader: "Amazon Athena > Data sources & Iceberg > Federated Queries & Table Maintenance",
        breadcrumbs: ["Amazon Athena", "Data sources", "Federated query", "Apache Iceberg"],
        stepDescription: "Connect Athena to relational, NoSQL, and custom data sources using Lambda connectors, and govern transactional Apache Iceberg lakehouse tables with ACID updates, bin-pack compaction, and snapshot expiration.",
        infoAlert: {
          type: "info",
          title: "Bridging Multi-Engine Lakes & Federated Stores",
          content: "Athena Engine v3 natively integrates Apache Iceberg tables with snapshot isolation and provides serverless federated querying across DynamoDB, PostgreSQL, and CloudWatch metrics via pre-built Lambda connectors with S3 spillover support."
        },
        sections: [
          {
            sectionTitle: "Federated data source configuration",
            description: "Register external non-S3 data sources into Athena query catalog using AWS Serverless Application Repository (SAR) Lambda connectors.",
            fields: [
              {
                id: "federated_connector_type",
                label: "Data source connector type",
                awsParam: "DataCatalog.Type",
                type: "select",
                defaultValue: "Amazon DynamoDB",
                recommendedValue: "Amazon DynamoDB",
                options: [
                  {
                    value: "Amazon DynamoDB",
                    label: "Amazon DynamoDB (recommended for NoSQL operational state)",
                    recommended: true,
                    description: "Direct SQL queries across DynamoDB tables without building custom ETL."
                  },
                  {
                    value: "Amazon DocumentDB",
                    label: "Amazon DocumentDB",
                    recommended: false,
                    description: "Query MongoDB-compatible document stores."
                  },
                  {
                    value: "PostgreSQL / MySQL JDBC",
                    label: "PostgreSQL / MySQL JDBC",
                    recommended: false,
                    description: "Relational JDBC connector via VPC Lambda ENI."
                  },
                  {
                    value: "Amazon CloudWatch Metrics",
                    label: "Amazon CloudWatch Metrics",
                    recommended: false,
                    description: "Query metric alarms, statistics, and log groups."
                  },
                  {
                    value: "Google BigQuery",
                    label: "Google BigQuery",
                    recommended: false,
                    description: "Cross-cloud federated connector."
                  }
                ],
                whyOption: "Allows querying operational NoSQL state tables directly alongside historical S3 Parquet lakes in a single ANSI SQL join without building brittle ETL extraction pipelines.",
                alternatives: [
                  {
                    choice: "Batch ETL via Glue Jobs",
                    consequence: "Introduces 15-60 minute pipeline latency and requires managing dedicated Spark worker infrastructure.",
                    verdict: "Unnecessary complexity for low-to-medium ad-hoc query volumes"
                  },
                  {
                    choice: "Direct application read APIs",
                    consequence: "Requires custom microservices and prevents cross-store joins with analytical data lakes.",
                    verdict: "Anti-pattern for unified analytics"
                  }
                ],
                costPerfImpact: "Free connector framework; you pay standard Lambda execution duration plus $5.00/TB scanned via Athena.",
                samplePayload: "aws athena create-data-catalog --name dynamodb_orders_catalog --type LAMBDA --parameters function=arn:aws:lambda:us-east-1:123456789012:function:athena-dynamodb-connector,spill_bucket=de-analytics-spill-prod-us-east-1"
              },
              {
                id: "connector_lambda_arn",
                label: "Lambda connector function ARN",
                awsParam: "DataCatalog.Parameters['function']",
                type: "text",
                defaultValue: "arn:aws:lambda:us-east-1:123456789012:function:athena-dynamodb-connector",
                recommendedValue: "arn:aws:lambda:us-east-1:123456789012:function:athena-dynamodb-connector",
                options: [],
                whyOption: "Directs Athena coordinator to invoke the pre-built, high-throughput connector Lambda function deployed from the AWS Serverless Application Repository with VPC ENI access to target stores.",
                alternatives: "Custom home-grown connectors require maintaining complex Trino SPI serialization and deserialization code.",
                samplePayload: "arn:aws:lambda:us-east-1:123456789012:function:athena-dynamodb-connector"
              },
              {
                id: "spill_s3_bucket",
                label: "Spillover S3 bucket location",
                awsParam: "DataCatalog.Parameters['spill_bucket']",
                type: "text",
                defaultValue: "s3://de-analytics-spill-prod-us-east-1/athena-spill/",
                recommendedValue: "s3://de-analytics-spill-prod-us-east-1/athena-spill/",
                options: [],
                whyOption: "Mandatory safeguard: When federated query result sets exceed Lambda's 10 GB ephemeral /tmp disk or RAM limit, the connector automatically streams chunked Arrow/Parquet pages to this S3 spill bucket, preventing query aborts.",
                alternatives: "Omitting the spill bucket causes large federated queries to crash immediately with Lambda Out-Of-Memory exceptions.",
                costPerfImpact: "Apply a 1-day S3 Lifecycle expiration rule to this spill prefix to eliminate storage costs.",
                samplePayload: "s3://de-analytics-spill-prod-us-east-1/athena-spill/"
              }
            ]
          },
          {
            sectionTitle: "Apache Iceberg table definition & maintenance",
            description: "Configure modern open table format with transactional deletes, bin-pack file compaction, and snapshot cleanup.",
            fields: [
              {
                id: "iceberg_table_ddl",
                label: "Iceberg table DDL (SQL Editor)",
                awsParam: "Athena.QueryExecution.QueryString",
                type: "code",
                defaultValue: "-- Iceberg DDL definition",
                recommendedValue: "CREATE TABLE lakehouse_silver.customer_transactions (\n    transaction_id STRING,\n    customer_id STRING,\n    order_total DECIMAL(12, 2),\n    status STRING,\n    created_at TIMESTAMP\n)\nPARTITIONED BY (day(created_at))\nLOCATION 's3://company-de-lake-prod-us-east-1/silver/customer_transactions/'\nTBLPROPERTIES (\n    'table_type' = 'ICEBERG',\n    'format' = 'PARQUET',\n    'write_compression' = 'SNAPPY',\n    'history.expire.max-snapshot-age-ms' = '604800000'\n);",
                options: [],
                whyOption: "Iceberg format v2 provides full ACID transactions, atomic UPSERTs/DELETEs, partition evolution without rewriting data, and schema evolution without breaking historical queries.",
                alternatives: "Traditional Hive external tables require rewriting entire partitions for a single row delete and rely on slow Glue GetPartitions API calls.",
                samplePayload: "CREATE TABLE lakehouse_silver.customer_transactions (\n    transaction_id STRING,\n    customer_id STRING,\n    order_total DECIMAL(12, 2),\n    status STRING,\n    created_at TIMESTAMP\n)\nPARTITIONED BY (day(created_at))\nLOCATION 's3://company-de-lake-prod-us-east-1/silver/customer_transactions/'\nTBLPROPERTIES (\n    'table_type' = 'ICEBERG',\n    'format' = 'PARQUET',\n    'write_compression' = 'SNAPPY'\n);"
              },
              {
                id: "iceberg_optimize_compaction",
                label: "OPTIMIZE file compaction strategy",
                awsParam: "Athena.Iceberg.OptimizeAction",
                type: "code",
                defaultValue: "OPTIMIZE lakehouse_silver.customer_transactions REWRITE DATA USING BIN_PACK;",
                recommendedValue: "OPTIMIZE lakehouse_silver.customer_transactions REWRITE DATA USING BIN_PACK WHERE created_at >= CURRENT_DATE - INTERVAL '30' DAY;",
                options: [],
                whyOption: "Solves the critical 'small file problem' common in streaming ingestion: rewrites fragmented micro-batch Parquet files into optimal 128 MB or 512 MB columnar chunks, accelerating query scan speeds by 5x-10x.",
                alternatives: "Without OPTIMIZE, thousands of 50 KB streaming files degrade Athena query execution time by 800% due to excessive S3 GET requests and metadata parsing.",
                costPerfImpact: "Reduces downstream query scan costs and execution times; schedule nightly via Step Functions or EventBridge.",
                samplePayload: "OPTIMIZE lakehouse_silver.customer_transactions REWRITE DATA USING BIN_PACK;"
              },
              {
                id: "iceberg_vacuum_snapshot",
                label: "VACUUM snapshot expiration & orphan file purge",
                awsParam: "Athena.Iceberg.VacuumAction",
                type: "code",
                defaultValue: "VACUUM lakehouse_silver.customer_transactions;",
                recommendedValue: "ALTER TABLE lakehouse_silver.customer_transactions EXECUTE expire_snapshots(retention_threshold => '7d');",
                options: [],
                whyOption: "Deletes historical snapshot metadata, unreferenced data files, and positional delete vectors older than 7 days, freeing gigabytes of orphaned S3 storage while preserving 7-day time travel query capabilities.",
                alternatives: "Never running VACUUM causes S3 storage to grow indefinitely as deleted rows and obsolete metadata snapshots accumulate forever.",
                costPerfImpact: "Reclaims up to 40% of lakehouse S3 storage costs on high-churn streaming tables.",
                samplePayload: "ALTER TABLE lakehouse_silver.customer_transactions EXECUTE expire_snapshots(retention_threshold => '7d');"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 6,
        stepTitle: "Athena Prepared Statements & Query Execution Plans",
        screenHeader: "Amazon Athena > Query editor > Prepared Statements & Execution Plans",
        breadcrumbs: ["Amazon Athena", "Query editor", "Prepared Statements & Query Plans"],
        stepDescription: "Author pre-compiled parameterized SQL queries to bypass query compilation latency and inspect distributed physical execution graphs with EXPLAIN ANALYZE for cost and partition pruning optimization.",
        infoAlert: {
          type: "info",
          title: "Performance Tuning via AST Pre-compilation & Stage Graphs",
          content: "Prepared statements save up to 500ms of query planning time per execution and protect against SQL injection. EXPLAIN ANALYZE provides granular visibility into stage-level CPU wall time, scanned bytes, and partition pruning efficiency."
        },
        sections: [
          {
            sectionTitle: "Prepared statement definition & parameterization",
            description: "Pre-compile parameterized SQL templates at the workgroup level for fast, secure execution.",
            fields: [
              {
                id: "prepared_statement_name",
                label: "Statement name",
                awsParam: "PreparedStatement.StatementName",
                type: "text",
                defaultValue: "get_daily_active_users_by_region",
                recommendedValue: "get_daily_active_users_by_region",
                options: [],
                whyOption: "Establishes a reusable pre-compiled statement handle in the workgroup namespace, enabling API clients, web dashboards, and Lambda handlers to execute queries by name without passing raw SQL strings.",
                alternatives: "Passing raw dynamic SQL strings on every call risks SQL injection vulnerabilities and incurs query parsing latency.",
                samplePayload: "get_daily_active_users_by_region"
              },
              {
                id: "prepared_sql_query",
                label: "Parameterized SQL statement template",
                awsParam: "PreparedStatement.QueryStatement",
                type: "code",
                defaultValue: "PREPARE get_daily_active_users_by_region FROM\nSELECT country_code, count(DISTINCT user_id) as dau\nFROM lakehouse_silver.user_activity_events\nWHERE event_date = ? AND region = ?\nGROUP BY country_code;",
                recommendedValue: "PREPARE get_daily_active_users_by_region FROM\nSELECT country_code, count(DISTINCT user_id) as dau, sum(revenue) as total_rev\nFROM lakehouse_silver.user_activity_events\nWHERE event_date = CAST(? AS DATE) AND region = ?\nGROUP BY country_code;",
                options: [],
                whyOption: "Parameters are designated with '?' placeholders. The Athena Trino coordinator compiles the Abstract Syntax Tree (AST) once, verifying table schemas and permissions ahead of execution.",
                alternatives: "String-concatenated SQL queries force Athena to parse, analyze, and optimize the query syntax tree from scratch on every single invocation.",
                samplePayload: "PREPARE get_daily_active_users_by_region FROM\nSELECT country_code, count(DISTINCT user_id) as dau\nFROM lakehouse_silver.user_activity_events\nWHERE event_date = ? AND region = ?\nGROUP BY country_code;"
              },
              {
                id: "execute_statement_syntax",
                label: "Execution statement syntax",
                awsParam: "Athena.QueryExecution.ExecuteCommand",
                type: "code",
                defaultValue: "EXECUTE get_daily_active_users_by_region USING '2026-11-10', 'us-east-1';",
                recommendedValue: "EXECUTE get_daily_active_users_by_region USING '2026-11-10', 'us-east-1';",
                options: [],
                whyOption: "Executes the statement by supplying positional parameter values via the USING clause, eliminating SQL injection and reducing execution initialization overhead.",
                alternatives: "Manual query assembly in application code requires complex client-side escaping logic.",
                samplePayload: "EXECUTE get_daily_active_users_by_region USING '2026-11-10', 'us-east-1';"
              }
            ]
          },
          {
            sectionTitle: "EXPLAIN & EXPLAIN ANALYZE execution profiling",
            description: "Inspect distributed stage plans, verify partition pruning, and diagnose costly query bottlenecks.",
            fields: [
              {
                id: "explain_plan_mode",
                label: "Query plan explanation type",
                awsParam: "Athena.Explain.Mode",
                type: "radio",
                defaultValue: "EXPLAIN ANALYZE",
                recommendedValue: "EXPLAIN ANALYZE (Physical execution profiling)",
                options: [
                  {
                    value: "EXPLAIN ANALYZE",
                    label: "EXPLAIN ANALYZE (Physical execution profiling)",
                    recommended: true,
                    description: "Executes query and displays actual CPU wall time, memory usage, rows scanned, and operator tree."
                  },
                  {
                    value: "EXPLAIN (TYPE DISTRIBUTED)",
                    label: "EXPLAIN (TYPE DISTRIBUTED)",
                    recommended: false,
                    description: "Shows logical distributed execution stages across coordinator and workers without running query."
                  },
                  {
                    value: "EXPLAIN (TYPE IO)",
                    label: "EXPLAIN (TYPE IO)",
                    recommended: false,
                    description: "Outputs list of underlying S3 table files and partitions that will be read."
                  }
                ],
                whyOption: "EXPLAIN ANALYZE actually executes the query and generates a detailed stage graph with true runtime metrics: wall time per stage, input row counts vs output row counts, and memory consumed per worker.",
                alternatives: "Standard EXPLAIN only provides static compiler estimates without showing where actual query time is spent in memory or network shuffle.",
                costPerfImpact: "Essential performance diagnostics: pinpoint whether slowness is caused by unpruned partitions, join data skew, or non-vectorized readers.",
                samplePayload: "EXPLAIN ANALYZE\nSELECT c.customer_tier, count(o.order_id)\nFROM lakehouse_silver.orders o\nJOIN lakehouse_silver.customers c ON o.customer_id = c.customer_id\nWHERE o.order_date >= DATE '2026-11-01'\nGROUP BY c.customer_tier;"
              },
              {
                id: "partition_pruning_verification",
                label: "Partition pruning verification indicator",
                awsParam: "Athena.Explain.PartitionPruningCheck",
                type: "toggle",
                defaultValue: "Enabled",
                recommendedValue: "Enabled (Verify ScanFilterProject stage drops irrelevant S3 prefixes)",
                options: [],
                whyOption: "Ensures that query WHERE predicates are pushed down to the storage layer, verifying that Athena reads only the specific S3 partition directories required rather than performing a full table scan across the entire lake.",
                alternatives: "Without pruning verification, data engineers remain blind to missing partition projection or functions on partition columns that disable pruning (e.g. 'WHERE substr(date_col, 1, 4) = 2026').",
                costPerfImpact: "Guarantees S3 scan costs remain under $0.05 per query instead of hundreds of dollars on petabyte tables.",
                samplePayload: "Plan Output: TableScan[table = lakehouse_silver:orders, originalConstraint = (order_date >= 2026-11-01)] -> Partition Pruned: 30 / 1825 partitions scanned."
              }
            ]
          }
        ]
      }
    ]
  };

  if (typeof window !== 'undefined' && window.AWS_DE_REGISTRY) {
    window.AWS_DE_REGISTRY.registerService(serviceData);
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = serviceData;
  }
})();
