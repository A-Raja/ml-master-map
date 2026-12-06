/**
 * AWS Glue - Interactive Console Walkthrough Dataset
 * Authoritative Serverless Data Integration, Catalog, Crawlers, and Spark ETL Specification
 * Source: AWS Management Console & spec_miner_1 architectural report
 */

(function () {
  'use strict';

  const serviceData = {
    id: "glue",
    title: "AWS Glue",
    fullTitle: "AWS Glue (Catalog, Crawlers & Spark ETL)",
    category: "Catalog & ETL",
    categoryId: "etl",
    icon: "glue",
    summary: "Exhaustive click-by-click console guide for serverless data integration: Glue Data Catalog, automated schema discovery crawlers, Partition Projection, PySpark G.1X/G.2X worker sizing, job bookmarks state tracking, continuous CloudWatch logging, VPC network connections, and event-driven triggers.",
    consolePath: "AWS Glue > ETL jobs > Script editor / Visual ETL",
    steps: [
      {
        stepNumber: 1,
        stepTitle: "Data Catalog & Crawlers",
        screenHeader: "AWS Glue > Crawlers > Create crawler",
        breadcrumbs: ["AWS Glue", "Data Catalog", "Crawlers", "Create crawler"],
        infoAlert: {
          type: "info",
          title: "Automated Schema Discovery & Governance",
          content: "Configures automated partition crawling with incremental execution, deprecation handling, and catalog namespace mapping."
        },
        sections: [
          {
            sectionTitle: "Crawler configuration",
            description: "Configure automatic schema discovery and partition inference.",
            fields: [
              {
                id: "crawler_name",
                label: "Crawler name",
                awsParam: "Name",
                type: "text",
                recommendedValue: "raw-orders-crawler",
                whyOption: "Identifies source dataset and processing layer. Clear naming indicates business domain and lifecycle tier for operational tracking.",
                alternatives: "Generic names obscure crawler ownership and schedule purpose during cross-team pipeline reviews.",
                costPerfImpact: "Improves observability and pipeline lineage tracking.",
                samplePayload: "raw-orders-crawler"
              },
              {
                id: "crawler_source_path",
                label: "Data sources (S3 path)",
                awsParam: "Targets:S3Targets:Path",
                type: "text",
                recommendedValue: "s3://company-lakehouse-bronze-prod-us-east-1/telemetry/events/",
                whyOption: "Direct S3 URI path pointing to raw partitioned files. Partition folders adhering to Hive format (e.g., year=2026/month=11/) are parsed automatically.",
                alternatives: "Pointing to bucket root triggers crawler to scan every bucket prefix, causing massive DPU hour overages and hours of crawl latency.",
                costPerfImpact: "Scopes crawl radius to exact target partition prefix.",
                samplePayload: "s3://company-lakehouse-bronze-prod-us-east-1/telemetry/events/"
              },
              {
                id: "subsequent_crawler_runs",
                label: "Subsequent crawler runs",
                awsParam: "RecrawlPolicy",
                type: "radio",
                recommendedValue: "Crawl new sub-folders only (Incremental crawl)",
                options: [
                  {
                    value: "Crawl new sub-folders only",
                    label: "Crawl new sub-folders only (Incremental crawl)",
                    recommended: true,
                    description: "Processes only newly added partition directories since the previous crawl run."
                  },
                  {
                    value: "Crawl all sub-folders",
                    label: "Crawl all sub-folders",
                    recommended: false,
                    description: "Rescans the entire S3 directory tree on every run."
                  }
                ],
                whyOption: "Full crawls list every single S3 prefix repeatedly, taking hours on TB/PB-scale lakes and costing unnecessary DPU hours ($0.44/DPU-hour). Incremental crawling uses S3 event notifications and metadata caches to process only newly landed partition directories.",
                alternatives: "Crawl all sub-folders inflates crawler runtimes from minutes to hours on large lakes, wasting hundreds of dollars in DPU charges.",
                costPerfImpact: "Cuts crawler DPU consumption by 80-95% on partitioned lakes.",
                samplePayload: "CRAWL_NEW_FOLDERS_ONLY"
              },
              {
                id: "crawler_iam_role",
                label: "IAM role",
                awsParam: "Role",
                type: "select",
                recommendedValue: "arn:aws:iam::012345678901:role/AWSGlueServiceRole-TelemetryCrawler",
                whyOption: "Scoped IAM execution role granting least-privilege s3:GetObject on the raw bucket, glue:*Table* on the target database, and kms:Decrypt on the KMS key.",
                alternatives: "Reusing overly broad administrative roles grants unnecessary write access to curated production databases.",
                costPerfImpact: "Guarantees least-privilege security boundaries.",
                samplePayload: "arn:aws:iam::012345678901:role/AWSGlueServiceRole-TelemetryCrawler"
              },
              {
                id: "crawler_output_db",
                label: "Target database",
                awsParam: "DatabaseName",
                type: "select",
                recommendedValue: "raw_data_lake",
                whyOption: "Groups partitioned schemas logically in the Glue Data Catalog. Isolates raw uncurated schemas from curated gold layers.",
                alternatives: "Writing to default database causes table namespace pollution and schema collisions.",
                costPerfImpact: "Provides clean domain and lifecycle isolation in the catalog.",
                samplePayload: "raw_data_lake"
              },
              {
                id: "crawler_table_prefix",
                label: "Table name prefix",
                awsParam: "TablePrefix",
                type: "text",
                recommendedValue: "raw_",
                whyOption: "Distinct prefix prevents crawlers from overwriting or colliding with curated tables residing in the same target database.",
                alternatives: "Empty prefix risks colliding with manually authored views or transformed table definitions.",
                costPerfImpact: "Prevents accidental metadata overwrites.",
                samplePayload: "raw_"
              },
              {
                id: "schema_change_policy",
                label: "When the crawler detects schema changes in the data store",
                awsParam: "SchemaChangePolicy:UpdateBehavior",
                type: "radio",
                recommendedValue: "Update the table definition in the data catalog",
                options: [
                  {
                    value: "Update table definition",
                    label: "Update the table definition in the data catalog",
                    recommended: true,
                    description: "Automatically appends newly discovered columns to the catalog table schema."
                  },
                  {
                    value: "Ignore change",
                    label: "Ignore the change and don't update the table in the data catalog",
                    recommended: false,
                    description: "Disregards schema evolution, retaining previous column definitions."
                  }
                ],
                whyOption: "When upstream ingestion schemas evolve (e.g., new columns added), updating the table automatically appends the new fields to the Parquet schema without manual DDL changes.",
                alternatives: "Ignoring changes causes downstream Athena and EMR queries to return NULL or error out when reading newly added columns.",
                costPerfImpact: "Enables hands-free schema evolution for analytics teams.",
                samplePayload: "UPDATE_IN_DATABASE"
              },
              {
                id: "deleted_object_policy",
                label: "How should the crawler handle deleted objects",
                awsParam: "SchemaChangePolicy:DeleteBehavior",
                type: "radio",
                recommendedValue: "Mark the table as deprecated in the data catalog",
                options: [
                  {
                    value: "Mark as deprecated",
                    label: "Mark the table as deprecated in the data catalog",
                    recommended: true,
                    description: "Flags table with a deprecation tag without dropping metadata."
                  },
                  {
                    value: "Delete tables and partitions",
                    label: "Delete tables and partitions from the data catalog",
                    recommended: false,
                    description: "Instantly drops table definitions if S3 data files are missing or moved."
                  }
                ],
                whyOption: "Critical Safety Setting: If S3 data files are temporarily moved, reorganized, or experience S3 eventual consistency hiccups, selecting 'Delete tables and partitions' instantly drops production catalog tables, breaking downstream Athena and EMR queries. Deprecation flags the table without destroying metadata.",
                alternatives: "Selecting 'Delete tables and partitions' causes catastrophic outages if an ingestion partition is temporarily unmounted or reorganized.",
                costPerfImpact: "Prevents pipeline downtime and emergency metadata recovery incidents.",
                samplePayload: "DEPRECATE_IN_DATABASE"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 2,
        stepTitle: "ETL Jobs & Worker Sizing",
        screenHeader: "AWS Glue > Jobs > Job details",
        breadcrumbs: ["AWS Glue", "ETL jobs", "Job details"],
        infoAlert: {
          type: "warning",
          title: "Distributed Compute Capacity Sizing",
          content: "Configures serverless Spark DPUs (G.1X / G.2X), enables dynamic auto-scaling, sets aggressive safety timeouts, and activates Job Bookmarks for incremental processing."
        },
        sections: [
          {
            sectionTitle: "Job properties",
            description: "Worker types, DPU allocation, and job bookmark states.",
            fields: [
              {
                id: "glue_job_name",
                label: "Name",
                awsParam: "JobName",
                type: "text",
                recommendedValue: "process-telemetry-silver-to-gold-etl",
                whyOption: "Descriptive name indicating data domain, source layer, and target tier for unified observability in CloudWatch.",
                alternatives: "Generic names make debugging failed DAG pipelines difficult.",
                costPerfImpact: "Improves operational observability.",
                samplePayload: "process-telemetry-silver-to-gold-etl"
              },
              {
                id: "glue_job_type",
                label: "Type",
                awsParam: "Command:Name",
                type: "radio",
                recommendedValue: "Spark",
                options: [
                  { value: "Spark", label: "Spark (Apache Spark)", recommended: true },
                  { value: "Spark Streaming", label: "Spark Streaming", recommended: false },
                  { value: "Python Shell", label: "Python Shell", recommended: false },
                  { value: "Ray", label: "Ray", recommended: false }
                ],
                whyOption: "Spark handles distributed dataframes across multiple executors. Python Shell is single-node (1 DPU max) for lightweight orchestration. Ray is specialized for distributed ML/Python object graphs. For TB-scale ETL, Spark is standard.",
                alternatives: "Python Shell runs out of memory on datasets >5 GB. Ray lacks native SQL dataframe optimization for tabular data.",
                costPerfImpact: "Optimized for high-throughput distributed data transformations.",
                samplePayload: "glueetl"
              },
              {
                id: "glue_version",
                label: "Glue version",
                awsParam: "GlueVersion",
                type: "select",
                recommendedValue: "Glue 4.0 - Supports spark 3.3.0, Scala 2.12, Python 3.10",
                options: [
                  { value: "Glue 4.0", label: "Glue 4.0 - Supports spark 3.3.0, Scala 2.12, Python 3.10", recommended: true },
                  { value: "Glue 5.0", label: "Glue 5.0 - Supports spark 3.5.0, Scala 2.12, Python 3.11", recommended: false },
                  { value: "Glue 3.0", label: "Glue 3.0 (Legacy)", recommended: false }
                ],
                whyOption: "Latest Glue versions provide Apache Spark 3.3+/3.5+ with Adaptive Query Execution (AQE), dynamic partition pruning, and Python 3.10/3.11 runtime support.",
                alternatives: "Legacy Glue versions (2.0/3.0) lack AQE skew join handling and run on outdated Python versions.",
                costPerfImpact: "Delivers 25-35% faster Spark execution throughput.",
                samplePayload: "4.0"
              },
              {
                id: "glue_worker_type",
                label: "Worker type",
                awsParam: "WorkerType",
                type: "select",
                recommendedValue: "G.1X (4 vCPU, 16 GB)",
                options: [
                  {
                    value: "G.1X",
                    label: "G.1X (4 vCPU, 16 GB, 1 DPU, 1 executor)",
                    recommended: true,
                    description: "Standard balanced memory-to-CPU ratio for standard PySpark transformation tasks."
                  },
                  {
                    value: "G.2X",
                    label: "G.2X (8 vCPU, 32 GB, 2 DPU, 1 executor)",
                    recommended: false,
                    description: "Double compute/memory for heavy broadcast joins, large ML transforms, and Snappy Parquet compression."
                  },
                  {
                    value: "G.4X",
                    label: "G.4X (16 vCPU, 64 GB, 4 DPU)",
                    recommended: false,
                    description: "High-memory DPU for multi-terabyte shuffles and severe data skew."
                  }
                ],
                whyOption: "Optimized for standard memory-to-CPU ratio in PySpark transformation tasks. G.1X allocates 1 DPU (4 vCPU, 16 GB RAM) per worker. G.2X doubles memory and cost; use only for large broadcast joins or heavy ML.",
                alternatives: "Over-provisioning to G.4X or G.8X on simple filter/map jobs doubles or quadruples DPU costs without performance improvement.",
                costPerfImpact: "$0.44 per DPU-hour: G.1X costs $0.44/hr per worker; G.2X costs $0.88/hr per worker.",
                samplePayload: "G.1X"
              },
              {
                id: "auto_scaling_enabled",
                label: "Automatically scale the number of workers",
                awsParam: "AutoScaling:Enabled",
                type: "toggle",
                recommendedValue: "Enabled (Min: 2, Max: 50 workers)",
                whyOption: "Dynamically allocates and de-allocates worker DPUs between min and max bounds based on Spark stage shuffle queue lengths. Slashes cloud costs by 30-50% on variable batch loads compared to fixed provisioning.",
                alternatives: "Fixed worker provisioning continuously bills for idle workers during single-threaded driver phases or light partition loads.",
                costPerfImpact: "Saves 30-50% on monthly Glue DPU bills.",
                samplePayload: "true"
              },
              {
                id: "job_bookmark",
                label: "Job bookmark",
                awsParam: "JobBookmarkOption",
                type: "radio",
                recommendedValue: "Enable",
                options: [
                  {
                    value: "Enable",
                    label: "Enable (job-bookmark-enable)",
                    recommended: true,
                    description: "Tracks processed S3 files and commit state to process only newly arrived data."
                  },
                  {
                    value: "Pause",
                    label: "Pause (job-bookmark-pause)",
                    recommended: false,
                    description: "Retains previous state but processes all files from last run onwards."
                  },
                  {
                    value: "Disable",
                    label: "Disable (job-bookmark-disable)",
                    recommended: false,
                    description: "Rescans and reprocesses the entire S3 source dataset on every scheduled run."
                  }
                ],
                whyOption: "Maintains state across scheduled runs to prevent re-processing previously ingested objects. Tracks processed S3 object keys and commit timestamps, eliminating duplicate records and saving massive compute hours without custom state databases.",
                alternatives: "Disabling bookmarks re-scans entire S3 prefixes on every scheduled batch run, causing duplicate writes and exponentially increasing compute costs as the lake grows.",
                costPerfImpact: "Eliminates redundant processing of historical data files.",
                samplePayload: "job-bookmark-enable"
              },
              {
                id: "job_timeout",
                label: "Job timeout (minutes)",
                awsParam: "Timeout",
                type: "number",
                recommendedValue: "120 minutes",
                whyOption: "Default 48-hour (2,880 min) timeout is dangerous. A hung Spark shuffle or deadlock will run for two days, draining thousands of dollars in DPU charges. Always set an aggressive timeout slightly above the 99th percentile execution time.",
                alternatives: "Default 48-hour timeout risks runaway billing if a Spark deadlock occurs over a weekend.",
                costPerfImpact: "Caps maximum financial exposure per failed job run.",
                samplePayload: "120"
              },
              {
                id: "number_of_retries",
                label: "Number of retries",
                awsParam: "MaxRetries",
                type: "number",
                recommendedValue: "1",
                whyOption: "Guards against transient Spot instance reclamation or temporary network timeouts without causing duplicate cascading retries on persistent bugs.",
                alternatives: "0 retries fails immediately on transient AWS glitches; setting >2 wastes DPUs repeatedly attempting to rerun broken code.",
                costPerfImpact: "Prevents retry storms while absorbing transient cloud errors.",
                samplePayload: "1"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 3,
        stepTitle: "Data Catalog Tables & Partition Projection",
        screenHeader: "Glue Data Catalog > Tables > Add table / Table properties",
        breadcrumbs: ["AWS Glue", "Data Catalog", "Tables", "Table properties"],
        infoAlert: {
          type: "info",
          title: "Eliminating GetPartitions Bottlenecks",
          content: "Configures Hive SerDe properties and activates Partition Projection, bypassing catalog metadata lookups for sub-second query planning across 50,000+ S3 partitions."
        },
        sections: [
          {
            sectionTitle: "StorageDescriptor & SerDe Settings",
            description: "Define canonical table storage format and Hive serialization libraries.",
            fields: [
              {
                id: "table_name",
                label: "Table name",
                awsParam: "TableInput:Name",
                type: "text",
                recommendedValue: "orders_fact",
                whyOption: "Standard canonical fact table name matching enterprise dimensional data model.",
                alternatives: "Ambiguous table names confuse analysts during ad-hoc SQL querying.",
                costPerfImpact: "Improves data governance consistency.",
                samplePayload: "orders_fact"
              },
              {
                id: "table_classification",
                label: "Classification (Serialization Library)",
                awsParam: "Parameters:classification",
                type: "select",
                recommendedValue: "parquet",
                options: [
                  { value: "parquet", label: "parquet (ParquetHiveSerDe)", recommended: true },
                  { value: "orc", label: "orc (OrcSerde)", recommended: false },
                  { value: "csv", label: "csv (OpenCSVSerde)", recommended: false },
                  { value: "json", label: "json (JsonSerDe)", recommended: false }
                ],
                whyOption: "Parquet columnar storage with Snappy compression delivers up to 80% compression ratios and enables columnar projection and predicate pushdown in Athena and Spark.",
                alternatives: "CSV or JSON formats require scanning the entire file, increasing query duration by 10x and Athena scanning costs by 5x to 10x.",
                costPerfImpact: "Saves up to 80% on Athena query scan costs ($5.00 per TB scanned).",
                samplePayload: "parquet"
              },
              {
                id: "serde_library",
                label: "Serialization library",
                awsParam: "StorageDescriptor:SerdeInfo:SerializationLibrary",
                type: "text",
                recommendedValue: "org.apache.hadoop.hive.ql.io.parquet.serde.ParquetHiveSerDe",
                whyOption: "Official Apache Hive Parquet SerDe library supporting vectorized reading in Athena Engine v3 and Spark.",
                alternatives: "Custom or non-standard SerDes break compatibility with Presto, Trino, and Redshift Spectrum.",
                costPerfImpact: "Enforces cross-engine query compatibility.",
                samplePayload: "org.apache.hadoop.hive.ql.io.parquet.serde.ParquetHiveSerDe"
              }
            ]
          },
          {
            sectionTitle: "Partition Projection Configuration",
            description: "Table parameters calculating partition locations mathematically without catalog calls.",
            fields: [
              {
                id: "projection_enabled",
                label: "Partition projection enabled",
                awsParam: "TableParameters:projection.enabled",
                type: "toggle",
                recommendedValue: "true (projection.enabled = true)",
                whyOption: "When tables scale to 50,000+ S3 partitions, standard Athena and Spark queries choke during the planning phase (GetPartitions API calls take minutes). Partition Projection calculates partition locations mathematically using static rules ($O(1)$ calculation vs $O(N)$ S3 List latency).",
                alternatives: "Without partition projection, Athena queries frequently time out with 'Query planning exceeded timeout' on multi-year partitioned datasets.",
                costPerfImpact: "Reduces Athena query planning latency from 45 seconds to under 1 second.",
                samplePayload: "true"
              },
              {
                id: "projection_template",
                label: "Storage location template",
                awsParam: "TableParameters:storage.location.template",
                type: "text",
                recommendedValue: "s3://company-lakehouse-bronze-prod-us-east-1/curated/orders_fact/year=${year}/month=${month}/day=${day}/",
                whyOption: "Defines the physical S3 path template where projected partition keys are mapped. Matches Hive partition directory structure.",
                alternatives: "Mistyped URI templates cause queries to silently return zero rows because Athena looks in non-existent S3 directories.",
                costPerfImpact: "Eliminates catalog metadata synchronization jobs (MSCK REPAIR TABLE).",
                samplePayload: "s3://company-lakehouse-bronze-prod-us-east-1/curated/orders_fact/year=${year}/month=${month}/day=${day}/"
              },
              {
                id: "projection_ranges",
                label: "Projection ranges definition",
                awsParam: "TableParameters:projection.year.range",
                type: "code",
                recommendedValue: "projection.year.range = 2020,2030; projection.month.range = 1,12; projection.day.range = 1,31",
                whyOption: "Configures integer bounded ranges for date partition columns with zero-padding (digits=2) to match standard date formatting.",
                alternatives: "Omitting range parameters causes projection parser errors during query compilation.",
                costPerfImpact: "Prunes non-existent partition paths automatically.",
                samplePayload: {
                  "projection.enabled": "true",
                  "projection.year.type": "integer",
                  "projection.year.range": "2020,2030",
                  "projection.month.type": "integer",
                  "projection.month.range": "1,12",
                  "projection.month.digits": "2",
                  "projection.day.type": "integer",
                  "projection.day.range": "1,31",
                  "projection.day.digits": "2"
                }
              }
            ]
          }
        ]
      },
      {
        stepNumber: 4,
        stepTitle: "Observability & Spark Performance Tuning",
        screenHeader: "AWS Glue > Jobs > Advanced properties & Job parameters",
        breadcrumbs: ["AWS Glue", "ETL jobs", "Job parameters"],
        infoAlert: {
          type: "info",
          title: "Real-Time Observability & Spark Optimization",
          content: "Enables continuous CloudWatch log streaming to prevent log loss upon task crashes, serializes Spark UI logs to S3, and injects Adaptive Query Execution (AQE) flags."
        },
        sections: [
          {
            sectionTitle: "Monitoring & Logging",
            description: "Continuous real-time log flushing and execution diagnostics.",
            fields: [
              {
                id: "enable_continuous_cloudwatch_log",
                label: "Continuous CloudWatch log emission",
                awsParam: "--enable-continuous-cloudwatch-log",
                type: "toggle",
                recommendedValue: "true",
                whyOption: "Default Glue logging flushes logs only after the job finishes. If the job runs out of memory (OOM) or crashes midway, logs are lost. Continuous logging streams stdout and stderr in near real-time to CloudWatch Logs.",
                alternatives: "Standard logging leaves data engineers completely blind when an executor crashes with an OOM error.",
                costPerfImpact: "Immediate debugging visibility during pipeline execution.",
                samplePayload: "true"
              },
              {
                id: "enable_spark_ui",
                label: "Enable Spark UI logs",
                awsParam: "--enable-spark-ui",
                type: "toggle",
                recommendedValue: "true (s3://company-lakehouse-artifacts-prod/spark-ui-logs/)",
                whyOption: "Directs Spark to serialize execution event logs to S3. Enables post-run analysis in the Glue Studio Spark UI viewer to inspect stage timelines, DAG graphs, shuffle spill to disk, and data skew bottlenecks.",
                alternatives: "Disabled leaves no visibility into Spark executor performance, memory spill, or stage bottlenecks.",
                costPerfImpact: "Accelerates root cause analysis for slow or hanging ETL jobs.",
                samplePayload: "true"
              },
              {
                id: "enable_metrics",
                label: "Enable CloudWatch job metrics",
                awsParam: "--enable-metrics",
                type: "toggle",
                recommendedValue: "true",
                whyOption: "Emits Glue execution metrics (glue.driver.aggregate.bytesRead, glue.driver.aggregate.recordsWritten, memoryUtilization) directly to CloudWatch.",
                alternatives: "Disabled prevents automated CloudWatch alarm triggers on memory exhaustion or executor failures.",
                costPerfImpact: "Enables proactive alerting before pipeline SLA breaches.",
                samplePayload: "true"
              }
            ]
          },
          {
            sectionTitle: "Spark Engine Parameters (--conf)",
            description: "Low-level Spark tuning flags and intermediate directory locations.",
            fields: [
              {
                id: "spark_aqe_enabled",
                label: "Spark Adaptive Query Execution (AQE)",
                awsParam: "--conf spark.sql.adaptive.enabled",
                type: "code",
                recommendedValue: "--conf spark.sql.adaptive.enabled=true --conf spark.sql.adaptive.coalescePartitions.enabled=true --conf spark.sql.adaptive.skewJoin.enabled=true",
                whyOption: "Adaptive Query Execution (AQE) dynamically coalesces shuffle partitions, converts sort-merge joins to broadcast joins at runtime, and mitigates data skew by splitting skewed partitions.",
                alternatives: "Disabled AQE forces static partition sizing; skewed data partitions cause single executor bottlenecks and OutOfMemory errors.",
                costPerfImpact: "Slashes job runtimes by 20-40% on irregular data distributions.",
                samplePayload: "--conf spark.sql.adaptive.enabled=true --conf spark.sql.adaptive.coalescePartitions.enabled=true --conf spark.sql.adaptive.skewJoin.enabled=true"
              },
              {
                id: "spark_serializer",
                label: "Kryo Serializer configuration",
                awsParam: "--conf spark.serializer",
                type: "code",
                recommendedValue: "--conf spark.serializer=org.apache.spark.serializer.KryoSerializer",
                whyOption: "Kryo serialization is significantly faster and more compact than standard Java serialization, reducing CPU overhead during shuffle exchanges.",
                alternatives: "Standard Java serialization consumes 2-4x more memory and CPU during heavy shuffles.",
                costPerfImpact: "Reduces executor CPU utilization during wide transformations.",
                samplePayload: "--conf spark.serializer=org.apache.spark.serializer.KryoSerializer"
              },
              {
                id: "temp_dir",
                label: "Temporary directory (--TempDir)",
                awsParam: "--TempDir",
                type: "text",
                recommendedValue: "s3://company-lakehouse-artifacts-prod/temp/",
                whyOption: "Designated scratchpad S3 prefix used for intermediate shuffle files and temporary writes during Glue execution.",
                alternatives: "Writing scratch files to the source bucket pollutes data lake directories.",
                costPerfImpact: "Maintains clean directory separation for temporary data.",
                samplePayload: "s3://company-lakehouse-artifacts-prod/temp/"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 5,
        stepTitle: "Private VPC Network Connections",
        screenHeader: "AWS Glue > Connections > Create connection",
        breadcrumbs: ["AWS Glue", "Connections", "Create connection"],
        infoAlert: {
          type: "warning",
          title: "VPC Data Subnet Isolation",
          content: "Configures private VPC routing for reading transactional databases (RDS, Redshift) and mandates an S3 Gateway Endpoint to eliminate NAT Gateway egress costs."
        },
        sections: [
          {
            sectionTitle: "Network routing parameters",
            description: "Attach Glue serverless workers to private enterprise subnets.",
            fields: [
              {
                id: "connection_type",
                label: "Connection type",
                awsParam: "ConnectionType",
                type: "radio",
                recommendedValue: "Network (VPC)",
                options: [
                  { value: "Network (VPC)", label: "Network (VPC)", recommended: true },
                  { value: "JDBC", label: "JDBC", recommended: false },
                  { value: "Kafka", label: "Kafka", recommended: false }
                ],
                whyOption: "Network (VPC) connection provisions Elastic Network Interfaces (ENIs) in private subnets, enabling Glue jobs to query internal PostgreSQL, MySQL, and Redshift clusters without exposing database endpoints publicly.",
                alternatives: "Publicly accessible database endpoints present severe security vulnerabilities and violate enterprise networking standards.",
                costPerfImpact: "Enforces enterprise private network isolation.",
                samplePayload: "NETWORK"
              },
              {
                id: "vpc_id",
                label: "Virtual Private Cloud (VPC)",
                awsParam: "PhysicalConnectionRequirements:VpcId",
                type: "select",
                recommendedValue: "vpc-0123456789abcdef0 (Data Lake VPC)",
                whyOption: "Dedicated enterprise analytics VPC where operational databases and data warehouse clusters reside.",
                alternatives: "Default VPC lacks custom security controls and private subnet segregation.",
                costPerfImpact: "Aligns with enterprise VPC architecture.",
                samplePayload: "vpc-0123456789abcdef0"
              },
              {
                id: "subnet_id",
                label: "Subnet",
                awsParam: "PhysicalConnectionRequirements:SubnetId",
                type: "select",
                recommendedValue: "subnet-0123456789abcdef0 (Private Data Subnet)",
                whyOption: "Private subnet with zero internet gateways. Crucial Rule: The route table for this subnet MUST include an S3 Gateway VPC Endpoint; otherwise, S3 data traffic routes out through NAT Gateways at $0.045/GB.",
                alternatives: "Routing S3 big data traffic through NAT Gateways costs $45.00/TB and can quickly trigger tens of thousands of dollars in surprise bandwidth fees.",
                costPerfImpact: "Avoids $45.00 per TB in NAT Gateway bandwidth charges.",
                samplePayload: "subnet-0123456789abcdef0"
              },
              {
                id: "security_groups",
                label: "Security groups",
                awsParam: "PhysicalConnectionRequirements:SecurityGroupIdList",
                type: "select",
                recommendedValue: "sg-glue-data-lake-access",
                whyOption: "Self-referencing security group permitting all internal egress and required internal database communication on ports 5432 (Postgres), 3306 (MySQL), or 5439 (Redshift).",
                alternatives: "Overly restrictive security groups block Glue worker ENIs from establishing master-to-worker Spark shuffle communication.",
                costPerfImpact: "Prevents connection timeout errors during job startup.",
                samplePayload: "sg-glue-data-lake-access"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 6,
        stepTitle: "Glue Triggers & Workflow Orchestration",
        screenHeader: "AWS Glue > Orchestration > Triggers > Add trigger",
        breadcrumbs: ["AWS Glue", "Orchestration", "Triggers", "Add trigger"],
        infoAlert: {
          type: "info",
          title: "Event-Driven Pipeline Dependency Chains",
          content: "Chains dependent jobs and crawlers, automatically kicking off downstream curation stages as soon as upstream bronze extraction succeeds."
        },
        sections: [
          {
            sectionTitle: "Trigger properties & downstream actions",
            description: "Define trigger condition and select the target downstream job.",
            fields: [
              {
                id: "trigger_name",
                label: "Trigger name",
                awsParam: "Name",
                type: "text",
                recommendedValue: "trigger-silver-to-gold-pipeline",
                whyOption: "Clear declarative name indicating the transition boundary between processing stages in the Lakehouse DAG.",
                alternatives: "Ambiguous trigger names make troubleshooting hung workflows difficult.",
                costPerfImpact: "Simplifies orchestration visibility.",
                samplePayload: "trigger-silver-to-gold-pipeline"
              },
              {
                id: "trigger_type",
                label: "Trigger type",
                awsParam: "Type",
                type: "radio",
                recommendedValue: "Conditional / Job events (Watches upstream job status)",
                options: [
                  {
                    value: "Conditional",
                    label: "Conditional / Job events (Watches upstream job status)",
                    recommended: true,
                    description: "Fires immediately when upstream parent job completes with SUCCEEDED status."
                  },
                  {
                    value: "Schedule",
                    label: "Schedule (cron-based)",
                    recommended: false,
                    description: "Fires at fixed clock intervals regardless of parent job completion."
                  },
                  {
                    value: "On-demand",
                    label: "On-demand",
                    recommended: false,
                    description: "Triggered manually or via external Lambda/EventBridge API call."
                  }
                ],
                whyOption: "Event-driven conditional triggers eliminate artificial cron latency and prevent race conditions where downstream jobs run before upstream ingestion finishes writing data.",
                alternatives: "Fixed cron schedules introduce idle latency between pipeline stages or crash if upstream jobs run longer than expected.",
                costPerfImpact: "Ensures pipeline executes with minimum end-to-end latency.",
                samplePayload: "CONDITIONAL"
              },
              {
                id: "trigger_parent_job",
                label: "Upstream parent job to watch",
                awsParam: "Predicate:Conditions:JobName",
                type: "select",
                recommendedValue: "process-telemetry-bronze-to-silver-etl",
                whyOption: "Watches the bronze-to-silver staging job. Trigger fires only when this parent achieves SUCCEEDED status.",
                alternatives: "Watching an incorrect stage results in processing incomplete or unvalidated data.",
                costPerfImpact: "Prevents cascading pipeline failures.",
                samplePayload: "process-telemetry-bronze-to-silver-etl"
              },
              {
                id: "trigger_target_action",
                label: "Target job to execute",
                awsParam: "Actions:JobName",
                type: "select",
                recommendedValue: "process-telemetry-silver-to-gold-etl",
                whyOption: "Initiates downstream gold aggregation and dimensional modeling job with incremental partition parameters.",
                alternatives: "Manually triggering jobs requires external scheduling infrastructure.",
                costPerfImpact: "Zero-cost native orchestration within AWS Glue.",
                samplePayload: "process-telemetry-silver-to-gold-etl"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 7,
        stepTitle: "AWS Glue Data Quality (Deequ DQDL)",
        screenHeader: "AWS Glue > Data Quality > Rulesets > Create data quality ruleset",
        breadcrumbs: ["AWS Glue", "Data Quality", "Rulesets", "Create ruleset"],
        infoAlert: {
          type: "info",
          title: "Automated Data Quality & Schema Governance",
          content: "Implements declarative Data Quality Definition Language (DQDL) powered by open-source AWS Deequ, evaluates data integrity in ETL jobs or Catalog tables, publishes CloudWatch metrics, and enforces Glue Schema Registry evolution guardrails."
        },
        sections: [
          {
            sectionTitle: "Data Quality Definition Language (DQDL) Ruleset Creation",
            description: "Define declarative data contracts and statistical constraints for lakehouse tables.",
            fields: [
              {
                id: "glue_dq_ruleset_name",
                label: "Ruleset name",
                awsParam: "DataQualityRuleset:Name",
                type: "text",
                recommendedValue: "ruleset-telemetry-bronze-validation",
                whyOption: "Declarative name for the data quality ruleset applied to raw ingestion tables or Spark DataFrames before data promotes to the silver layer. Provides centralized auditing across crawlers and ETL pipelines.",
                alternatives: "Ad-hoc validation scripts embedded inside PySpark jobs are difficult to audit, lack version control, and cannot be reused across crawlers and jobs.",
                costPerfImpact: "Centralizes data contract enforcement across domain teams.",
                samplePayload: "ruleset-telemetry-bronze-validation"
              },
              {
                id: "glue_dq_target_table",
                label: "Target data source (Catalog table or Spark DataFrame)",
                awsParam: "DataQualityRuleset:TargetTable",
                type: "select",
                recommendedValue: "company_lakehouse_bronze.device_telemetry_raw",
                whyOption: "Links the ruleset directly to the Glue Data Catalog database and table, allowing automatic execution post-crawl or inline within Glue Visual/Code ETL jobs via EvaluateDataQuality.",
                alternatives: "Validating files without catalog linkage prevents tracking historical quality scores in the AWS Glue Data Quality dashboard.",
                costPerfImpact: "Enables zero-code quality profiling directly on cataloged lake assets.",
                samplePayload: {
                  "DatabaseName": "company_lakehouse_bronze",
                  "TableName": "device_telemetry_raw"
                }
              },
              {
                id: "glue_dq_dqdl_rules",
                label: "DQDL rules editor",
                awsParam: "DataQualityRuleset:Ruleset",
                type: "code",
                recommendedValue: "Rules = [ RowCount > 1000, IsComplete \"device_id\", IsUnique \"transaction_uuid\", ColumnValues \"battery_level\" between 0 and 100, StandardDeviation \"temperature_celsius\" < 25, Completeness \"payload\" > 0.99, CustomSql \"SELECT COUNT(*) FROM primary WHERE event_timestamp > NOW() - INTERVAL '1' DAY\" > 0 ]",
                whyOption: "Expresses declarative data contracts using AWS Glue DQDL syntax. Deequ executes these rules as single-pass Spark aggregations without scanning the dataset multiple times, verifying row counts, missing values, column range constraints, uniqueness, statistical outliers, and custom Spark SQL assertions.",
                alternatives: "Hand-crafting custom Python/Pandas validation scripts requires multiple full scans of the dataset, exploding Spark execution times and compute DPU costs.",
                costPerfImpact: "Single-pass Deequ engine reduces validation compute time by up to 80% compared to custom Spark filter operations.",
                samplePayload: "Rules = [\n  RowCount > 1000,\n  IsComplete \"device_id\",\n  IsUnique \"transaction_uuid\",\n  ColumnValues \"battery_level\" between 0 and 100,\n  Completeness \"payload\" > 0.99\n]"
              }
            ]
          },
          {
            sectionTitle: "Evaluation Modes, Actions & CloudWatch Alarms",
            description: "Configure pipeline behavior when data contracts are violated.",
            fields: [
              {
                id: "glue_dq_evaluation_mode",
                label: "Evaluation execution mode & Failure action",
                awsParam: "DataQualityEvaluation:EvaluationAction",
                type: "radio",
                recommendedValue: "Fail job on rule failure & Quarantine bad records",
                options: [
                  {
                    value: "FAIL_AND_QUARANTINE",
                    label: "Fail job on rule failure & Quarantine bad records",
                    recommended: true,
                    description: "Halts ETL pipeline immediately or routes bad rows to quarantine bucket."
                  },
                  {
                    value: "WARN_ONLY",
                    label: "Warn only (Publish CloudWatch metrics and continue pipeline)",
                    recommended: false,
                    description: "Logs warning and continues pipeline execution."
                  },
                  {
                    value: "SPLIT_RECORDS",
                    label: "Filter / Split records (Pass good records downstream, write failed rows to S3 dead-letter queue)",
                    recommended: false,
                    description: "Splits DataFrame into ruleOutcomes."
                  }
                ],
                whyOption: "Production Lakehouse Guardrail: Failing the pipeline or splitting invalid records prevents corrupted, null, or out-of-range sensor readings from polluting downstream silver and gold analytical layers. Splits output into ruleOutcomes DataFrame for immediate quarantining.",
                alternatives: "Continuing on rule failure (Warn only) allows corrupt data to contaminate reporting dashboards and machine learning feature stores, leading to costly post-hoc cleanups.",
                costPerfImpact: "Prevents garbage-in, garbage-out data pollution across enterprise lakehouses.",
                samplePayload: "FAIL_AND_QUARANTINE"
              },
              {
                id: "glue_dq_cloudwatch_metrics",
                label: "Publish metrics to Amazon CloudWatch & SNS alerts",
                awsParam: "DataQualityEvaluation:CloudWatchMetricsEnabled",
                type: "toggle",
                recommendedValue: "Enabled (Metric: GlueDataQualityRuleScore & FailedRules)",
                whyOption: "Emits GlueDataQualityRuleScore (0-100%) and individual rule pass/fail booleans to CloudWatch under namespace GlueDataQuality. Enables setting CloudWatch Alarms that fire PagerDuty / SNS notifications when data quality scores drop below 95%.",
                alternatives: "Without CloudWatch metrics, quality degradation goes unnoticed until business stakeholders complain about bad metrics in Executive QuickSight dashboards.",
                costPerfImpact: "CloudWatch standard metric charges ($0.30/metric/month).",
                samplePayload: "true"
              }
            ]
          },
          {
            sectionTitle: "Glue Schema Registry & Schema Evolution Governance",
            description: "Contract-first streaming schema validation and schema evolution compatibility rules.",
            fields: [
              {
                id: "glue_schema_registry_format",
                label: "Schema format & Data serialization",
                awsParam: "SchemaRegistry:DataFormat",
                type: "select",
                recommendedValue: "Apache Avro (High-throughput binary serialization)",
                options: [
                  {
                    value: "AVRO",
                    label: "Apache Avro (High-throughput binary serialization)",
                    recommended: true,
                    description: "Compact binary format with embedded schema IDs."
                  },
                  {
                    value: "JSON",
                    label: "JSON Schema (Flexible document contract)",
                    recommended: false,
                    description: "Standard JSON Schema syntax."
                  },
                  {
                    value: "PROTOBUF",
                    label: "Protocol Buffers / Protobuf (gRPC & low-latency microservices)",
                    recommended: false,
                    description: "Google Protocol Buffers binary format."
                  }
                ],
                whyOption: "Avro provides compact binary serialization with fast schema-based parsing. Glue Schema Registry validates schemas in flight at the producer (Kafka/Kinesis), embedding a 16-byte schema ID in the message header rather than serializing verbose field names into every single record.",
                alternatives: "Raw uncompressed JSON transmits repetitive schema keys for every record, consuming 5-10x more network bandwidth and storage.",
                costPerfImpact: "Reduces streaming payload sizes by 60-80%, directly cutting Kinesis shard and MSK network transfer costs.",
                samplePayload: "AVRO"
              },
              {
                id: "glue_schema_registry_compatibility",
                label: "Compatibility mode (Schema evolution guardrail)",
                awsParam: "SchemaRegistry:Compatibility",
                type: "select",
                recommendedValue: "BACKWARD (Consumers read data written by new schema using previous schema)",
                options: [
                  {
                    value: "BACKWARD",
                    label: "BACKWARD (Consumers read data written by new schema using previous schema)",
                    recommended: true,
                    description: "Allows adding optional fields with defaults; forbids deleting mandatory fields."
                  },
                  {
                    value: "FORWARD",
                    label: "FORWARD (Consumers read data written by old schema using latest schema)",
                    recommended: false,
                    description: "Allows removing optional fields."
                  },
                  {
                    value: "FULL",
                    label: "FULL (Both backward and forward compatible; bidirectional safe)",
                    recommended: false,
                    description: "Strict bidirectional compatibility."
                  },
                  {
                    value: "NONE",
                    label: "NONE (No evolution checks; allows breaking changes)",
                    recommended: false,
                    description: "Disabled compatibility enforcement."
                  }
                ],
                whyOption: "BACKWARD compatibility guarantees that newly deployed producer schemas can be read by existing downstream Glue Spark consumers without crashing. For example, adding optional fields with default values is permitted, while deleting mandatory fields is blocked by the registry API.",
                alternatives: "Setting compatibility to NONE allows upstream microservices to unilaterally drop required columns, instantly breaking production Spark streaming jobs and Athena queries with deserialization exceptions.",
                costPerfImpact: "Prevents pipeline outages caused by unannounced producer schema changes.",
                samplePayload: "BACKWARD"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 8,
        stepTitle: "Glue Streaming ETL & Interactive Sessions",
        screenHeader: "AWS Glue > ETL jobs > Create job > Streaming ETL & Interactive Sessions",
        breadcrumbs: ["AWS Glue", "ETL jobs", "Streaming ETL & Notebooks"],
        infoAlert: {
          type: "info",
          title: "Real-Time Streaming Ingestion & Serverless Prototyping",
          content: "Configures continuous serverless micro-batch streaming from Amazon Kinesis and Apache Kafka, robust S3 checkpointing for exactly-once processing, windowed watermarking, and rapid serverless prototyping via AWS Glue Interactive Sessions."
        },
        sections: [
          {
            sectionTitle: "Glue Streaming ETL Configuration & Windowing",
            description: "High-throughput continuous stream processing with stateful late-arriving event tolerance.",
            fields: [
              {
                id: "glue_streaming_engine",
                label: "Job type & Runtime engine",
                awsParam: "Job:Command:Name",
                type: "select",
                recommendedValue: "Spark Streaming (Glue 4.0, Spark 3.3, Python 3.10)",
                options: [
                  {
                    value: "gluestreaming",
                    label: "Spark Streaming (Glue 4.0, Spark 3.3, Python 3.10)",
                    recommended: true,
                    description: "Serverless Spark Structured Streaming engine."
                  },
                  {
                    value: "glueray",
                    label: "Ray (Glue 4.0 Ray 2.4 Distributed compute)",
                    recommended: false,
                    description: "Distributed Python execution."
                  },
                  {
                    value: "pythonshell",
                    label: "Python Shell (Lightweight non-Spark)",
                    recommended: false,
                    description: "Single-node Python script."
                  }
                ],
                whyOption: "Spark Structured Streaming engine runs continuously or on micro-batch triggers, processing events from Amazon Kinesis Data Streams or Amazon MSK with micro-second latency, schema validation, and columnar Parquet writing.",
                alternatives: "Periodic batch polling (cron jobs) introduces minutes of latency, causes small-file proliferation, and cannot perform continuous tumbling/sliding window aggregations.",
                costPerfImpact: "Incurs continuous Glue DPU billing; offset by auto-scaling and G.1X/G.2X worker rightsizing.",
                samplePayload: "gluestreaming"
              },
              {
                id: "glue_streaming_window_watermark",
                label: "Windowing & Watermarking (Late-arriving data tolerance)",
                awsParam: "StructuredStreaming:WatermarkDelay",
                type: "text",
                recommendedValue: "Watermark: 10 minutes | Tumbling window: 5 minutes",
                whyOption: "In event streams (e.g. mobile apps or IoT sensors with intermittent network drops), records arrive out-of-order. A 10-minute watermark instructs Spark to maintain state in memory for late records up to 10 minutes past their event timestamp, then purge state to prevent memory exhaustion (OOM).",
                alternatives: "Omitting watermarks causes unbounded state growth in Spark streaming state stores, resulting in JVM OutOfMemory errors and executor crashes within hours.",
                costPerfImpact: "Keeps Spark executor memory bounded, allowing long-running streaming jobs to operate indefinitely without memory leaks.",
                samplePayload: ".withWatermark(\"event_time\", \"10 minutes\").groupBy(window(\"event_time\", \"5 minutes\"), col(\"device_id\"))"
              }
            ]
          },
          {
            sectionTitle: "Fault Tolerance, Checkpointing & S3 Sinks",
            description: "Guarantee zero data loss and exactly-once processing across executor restarts.",
            fields: [
              {
                id: "glue_streaming_checkpoint_location",
                label: "S3 Checkpoint location (Fault tolerance & exactly-once state)",
                awsParam: "StructuredStreaming:CheckpointLocation",
                type: "text",
                recommendedValue: "s3://company-lakehouse-bronze-prod-us-east-1/checkpoints/streaming_telemetry_job/",
                whyOption: "Mandatory for Spark Structured Streaming fault tolerance. Persists WAL (Write-Ahead Logs), commit offsets, and state metadata to S3. If an executor or node crashes, Glue restarts the job and resumes exactly from the last committed offset, guaranteeing no data loss and exactly-once processing when writing to transactional formats (Apache Iceberg, Delta Lake).",
                alternatives: "Missing or ephemeral checkpointing forces streaming jobs to reprocess from stream horizon (causing massive duplicates) or stream tip (causing permanent data loss) upon restart.",
                costPerfImpact: "Minimal S3 PUT cost provides rock-solid zero-data-loss durability.",
                samplePayload: "s3://company-lakehouse-bronze-prod-us-east-1/checkpoints/streaming_telemetry_job/"
              },
              {
                id: "glue_streaming_trigger_interval",
                label: "Trigger interval (Micro-batch execution)",
                awsParam: "StructuredStreaming:TriggerInterval",
                type: "select",
                recommendedValue: "ProcessingTime: 60 seconds (Anti-small-file batch aggregation)",
                options: [
                  {
                    value: "60 seconds",
                    label: "ProcessingTime: 60 seconds (Anti-small-file batch aggregation)",
                    recommended: true,
                    description: "Buffers 1 minute of streaming events into clean 64-128MB Parquet files."
                  },
                  {
                    value: "AvailableNow",
                    label: "AvailableNow: true (Run once / Serverless Micro-batch)",
                    recommended: false,
                    description: "Processes all available data then terminates."
                  },
                  {
                    value: "1 second",
                    label: "Continuous: 1 second (Ultra low latency)",
                    recommended: false,
                    description: "Flushes records every second (creates small files)."
                  }
                ],
                whyOption: "A 60-second micro-batch interval strikes the optimal balance between near-real-time ingestion freshness (1 min) and avoiding the 'small file problem' in S3. It buffers records into healthy 32MB-128MB Parquet files rather than writing tiny 5KB files every second.",
                alternatives: "Triggering every second generates millions of tiny S3 objects per day, destroying Athena and EMR query performance and inflating S3 PUT costs.",
                costPerfImpact: "Prevents spending thousands of dollars on S3 PUT API requests and future compaction jobs.",
                samplePayload: "trigger(processingTime='60 seconds')"
              }
            ]
          },
          {
            sectionTitle: "AWS Glue Interactive Sessions (Serverless Jupyter Notebooks)",
            description: "Serverless REPL prototyping for data engineers with automatic idle shutdown.",
            fields: [
              {
                id: "glue_interactive_session_kernel",
                label: "Interactive session kernel & Magic commands",
                awsParam: "InteractiveSessions:Kernel",
                type: "select",
                recommendedValue: "Glue PySpark Kernel (Sub-second serverless execution)",
                options: [
                  {
                    value: "pyspark",
                    label: "Glue PySpark Kernel (Sub-second serverless execution)",
                    recommended: true,
                    description: "Dedicated serverless Spark runtime managed via % magic commands."
                  },
                  {
                    value: "spark",
                    label: "Glue Spark Scala Kernel",
                    recommended: false,
                    description: "Scala interactive session."
                  },
                  {
                    value: "ray",
                    label: "Glue Ray Kernel",
                    recommended: false,
                    description: "Ray distributed Python session."
                  }
                ],
                whyOption: "AWS Glue Interactive Sessions spin up serverless, dedicated Spark environments in seconds for interactive notebook exploration (JupyterLab, SageMaker Studio, VS Code) without requiring long-lived EC2 clusters.",
                alternatives: "Provisioning dedicated EMR or EC2 clusters for notebook development incurs $200-$1000/month in idle compute costs when data scientists step away from their desks.",
                costPerfImpact: "Pay-as-you-go per second with 1-minute minimum; automatically pauses during idle time.",
                samplePayload: "%glue_version 4.0\n%idle_timeout 15\n%number_of_workers 2\n%worker_type G.1X"
              },
              {
                id: "glue_interactive_session_idle_timeout",
                label: "Session idle timeout & Cost protection",
                awsParam: "InteractiveSessions:IdleTimeout",
                type: "number",
                recommendedValue: "15 minutes",
                whyOption: "Automatically shuts down the remote Spark kernel and releases worker DPUs if no notebook cells are executed for 15 minutes. Prevents engineers from leaving notebooks running over weekends.",
                alternatives: "Default 2880-minute (48-hour) timeouts lead to massive runaway cloud bills for forgotten notebook sessions.",
                costPerfImpact: "Eliminates 90% of development compute waste across engineering teams.",
                samplePayload: "%idle_timeout 15"
              }
            ]
          }
        ]
      }
    ]
  };

  // Dual Registration: Browser Registry and Node.js CommonJS
  if (typeof window !== 'undefined' && window.AWS_DE_REGISTRY) {
    window.AWS_DE_REGISTRY.registerService(serviceData);
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = serviceData;
  }
})();
