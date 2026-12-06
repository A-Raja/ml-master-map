/**
 * AWS Data Engineering Console Walkthrough: AWS Database Migration Service (DMS)
 * Covers Multi-AZ replication instances, PostgreSQL source logical decoding, S3 target Parquet formatting, CDC ongoing replication, and Inline LOB mode.
 */
(function () {
  'use strict';

  const serviceData = {
    id: "dms",
    title: "AWS DMS",
    fullTitle: "AWS Database Migration Service (DMS)",
    category: "Streaming & Ingestion",
    categoryId: "streaming",
    icon: "dms-icon",
    summary: "Continuous database logical replication and ongoing Change Data Capture (CDC) from relational databases (PostgreSQL, Oracle, MySQL) into Amazon S3 data lakes and Redshift with zero downtime.",
    consolePath: "AWS DMS > Database migration tasks > Create task",
    steps: [
      {
        stepNumber: 1,
        stepTitle: "Replication Instance Sizing & Multi-AZ",
        screenHeader: "AWS DMS > Replication instances > Create replication instance",
        breadcrumbs: ["AWS DMS", "Replication instances", "Create replication instance"],
        stepDescription: "Configure dedicated replication hardware, instance class compute sizing, and synchronous Multi-AZ standby deployment.",
        infoAlert: {
          type: "info",
          title: "CDC CPU & Memory Demands",
          content: "Ongoing Change Data Capture (CDC) requires significant CPU resources to continuously parse binary write-ahead logs (WAL) and sort transactions. Compute-optimized dms.c5 instances prevent replication lag."
        },
        sections: [
          {
            sectionTitle: "Instance configuration",
            description: "Compute and memory allocation for replication workers.",
            fields: [
              {
                id: "instance_name",
                label: "Name",
                awsParam: "ReplicationInstanceIdentifier",
                type: "text",
                recommendedValue: "dms-cdc-prod-instance",
                options: [],
                whyOption: "Uniquely identifies the replication host across CloudWatch metrics, subnet groups, and task execution logs.",
                alternatives: "Generic instance identifiers obscure which department or pipeline is responsible for replication resource costs.",
                samplePayload: "dms-cdc-prod-instance"
              },
              {
                id: "instance_class",
                label: "Replication instance class",
                awsParam: "ReplicationInstanceClass",
                type: "select",
                recommendedValue: "dms.c5.2xlarge",
                options: [
                  {
                    value: "dms.c5.2xlarge",
                    label: "dms.c5.2xlarge (8 vCPU, 16 GB RAM - Compute Optimized)",
                    recommended: true,
                    description: "High CPU power prevents replication lag during peak transaction write periods."
                  },
                  {
                    value: "dms.r5.xlarge",
                    label: "dms.r5.xlarge (4 vCPU, 32 GB RAM - Memory Optimized)",
                    recommended: false,
                    description: "Recommended when replicating large unbounded LOBs or high transaction buffer pools."
                  },
                  {
                    value: "dms.t3.medium",
                    label: "dms.t3.medium (Burstable)",
                    recommended: false,
                    description: "Exhausts CPU credits rapidly under sustained CDC, leading to replication freezing."
                  }
                ],
                whyOption: "Compute-optimized CPU prevents replication lag during continuous CDC log decoding. Logical decoding of database WAL files (PostgreSQL test_decoding / pglogical) is CPU intensive; c5 instances guarantee consistent processing speed.",
                alternatives: "dms.t3 classes suffer memory starvation and CPU throttle during sustained peak loads, causing CDC tasks to fall hours behind.",
                samplePayload: "dms.c5.2xlarge",
                costPerfImpact: "c5.2xlarge ensures near-zero replication lag (<2 seconds) during high OLTP commit volumes."
              },
              {
                id: "multi_az",
                label: "Multi-AZ",
                awsParam: "MultiAZ",
                type: "radio",
                recommendedValue: "Production (Multi-AZ)",
                options: [
                  {
                    value: "Production (Multi-AZ)",
                    label: "Production (Multi-AZ)",
                    recommended: true,
                    description: "Provisions synchronous standby replica in a second Availability Zone for seamless automated failover."
                  },
                  {
                    value: "Dev / Test (Single-AZ)",
                    label: "Dev / Test (Single-AZ)",
                    recommended: false,
                    description: "Runs on a single host; encounters downtime during hardware degradation."
                  }
                ],
                whyOption: "Provides automatic failover to a synchronous standby instance without task data loss or WAL disconnects. If the primary host suffers an outage, DMS fails over transparently and resumes CDC without restarting the full load.",
                alternatives: "Single-AZ halts production replication during hardware failure or AZ maintenance, risking WAL disk explosion on the source database.",
                samplePayload: null
              },
              {
                id: "engine_version",
                label: "Engine version",
                awsParam: "EngineVersion",
                type: "select",
                recommendedValue: "3.5.2",
                options: [
                  {
                    value: "3.5.2",
                    label: "3.5.2 (recommended)",
                    recommended: true,
                    description: "Latest stable engine with resolved CDC memory leaks and enhanced S3 Parquet serialization."
                  }
                ],
                whyOption: "Modern DMS engine releases resolve CDC transaction memory leak bugs and support advanced S3 target Parquet optimizations including timestamp preservation and custom CDC columns.",
                alternatives: "Older 3.4.x engines contain known memory leak issues when parsing long-running uncommitted transactions.",
                samplePayload: "3.5.2"
              },
              {
                id: "allocated_storage",
                label: "Allocated storage (GiB)",
                awsParam: "AllocatedStorage",
                type: "number",
                recommendedValue: "500 GiB (GP3)",
                options: [],
                whyOption: "DMS caches uncommitted in-flight transactions and large LOB chunks to local disk during transaction sorting. 500 GiB ensures the disk does not fill during large batch transactions or maintenance windows on the target.",
                alternatives: "Insufficient disk storage causes DMS tasks to crash with 'Disk Full' errors during bulk source database updates.",
                samplePayload: "500"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 2,
        stepTitle: "CDC Task & LOB Configuration",
        screenHeader: "AWS DMS > Database migration tasks > Create task",
        breadcrumbs: ["AWS DMS", "Database migration tasks", "Create task"],
        stepDescription: "Configure ongoing Change Data Capture (CDC), migration modes, and Large Object (LOB) handling.",
        infoAlert: {
          type: "info",
          title: "Inline LOB Mode vs Limited / Full LOB Modes",
          content: "Limited LOB mode silently truncates text and binary columns longer than the configured size. Full LOB mode reads LOB chunks individually, which destroys CDC throughput. Inline LOB mode processes small/medium LOBs inline at high wire speed while safely accommodating larger sizes."
        },
        sections: [
          {
            sectionTitle: "Task settings",
            description: "Migration type and Large Object (LOB) handling.",
            fields: [
              {
                id: "task_identifier",
                label: "Task identifier",
                awsParam: "ReplicationTaskIdentifier",
                type: "text",
                recommendedValue: "task-pg-orders-to-s3-lake",
                options: [],
                whyOption: "Identifies the specific CDC replication stream across monitoring dashboards, error logs, and automated restart scripts.",
                alternatives: "Generic task names hinder troubleshooting when managing dozens of concurrent table replication tasks.",
                samplePayload: "task-pg-orders-to-s3-lake"
              },
              {
                id: "migration_type",
                label: "Migration type",
                awsParam: "MigrationType",
                type: "select",
                recommendedValue: "Migrate existing data and replicate ongoing changes",
                options: [
                  {
                    value: "Migrate existing data and replicate ongoing changes",
                    label: "Migrate existing data and replicate ongoing changes (Full load + CDC)",
                    recommended: true,
                    description: "Performs historical snapshot and seamlessly transitions to continuous CDC stream."
                  },
                  {
                    value: "Migrate existing data",
                    label: "Migrate existing data (Full load only)",
                    recommended: false,
                    description: "One-time snapshot; does not capture subsequent INSERTs/UPDATEs/DELETEs."
                  },
                  {
                    value: "Replicate data changes only",
                    label: "Replicate data changes only (CDC only)",
                    recommended: false,
                    description: "Requires manually pre-seeding target tables."
                  }
                ],
                whyOption: "Combines initial snapshot load with continuous CDC transaction synchronization. DMS captures the full historical dataset and captures all transactional changes occurring during the load without database lockups.",
                alternatives: "Replicate changes only requires pre-seeding target tables manually, creating potential data synchronization gaps.",
                samplePayload: "full-load-and-cdc"
              },
              {
                id: "table_prep_mode",
                label: "Target table preparation mode",
                awsParam: "TargetTablePrepMode",
                type: "radio",
                recommendedValue: "Do nothing",
                options: [
                  {
                    value: "Do nothing",
                    label: "Do nothing (recommended for S3 data lake)",
                    recommended: true,
                    description: "Preserves existing S3 objects and metadata; appends incremental CDC files safely."
                  },
                  {
                    value: "Drop tables on target",
                    label: "Drop tables on target",
                    recommended: false,
                    description: "Destructive; deletes existing target tables and all historical lake data."
                  },
                  {
                    value: "Truncate",
                    label: "Truncate",
                    recommended: false,
                    description: "Empties target table rows before starting snapshot."
                  }
                ],
                whyOption: "Preserves existing target files and table metadata in Amazon S3. In a data lake, dropping or truncating tables risks catastrophic historical data destruction.",
                alternatives: "Drop tables on target deletes existing target tables and all historical partitions, causing catastrophic data loss in lake environments.",
                samplePayload: "DO_NOTHING"
              },
              {
                id: "lob_settings",
                label: "Include LOB columns in replication",
                awsParam: "InlineLobMaxSize",
                type: "radio",
                recommendedValue: "Inline LOB mode",
                options: [
                  {
                    value: "Inline LOB mode",
                    label: "Inline LOB mode (recommended - replication at wire speed)",
                    recommended: true,
                    description: "Replicates small and medium LOBs inline up to configured buffer (64KB), eliminating chunked queries."
                  },
                  {
                    value: "Limited LOB mode",
                    label: "Limited LOB mode",
                    recommended: false,
                    description: "Silently truncates LOB data exceeding maximum chunk size without raising errors."
                  },
                  {
                    value: "Full LOB mode",
                    label: "Full LOB mode",
                    recommended: false,
                    description: "Queries LOBs in individual round-trips; severely degrades replication speed."
                  }
                ],
                whyOption: "Replicates small/medium LOBs inline, boosting performance while retaining up to 64KB payloads without silent truncation. Combines the speed of Limited LOB mode with the fidelity of Full LOB mode.",
                alternatives: "Limited LOB silently truncates text fields longer than configured max chunk size without throwing an error; Full LOB mode degrades replication speed by up to 90%.",
                samplePayload: null
              },
              {
                id: "enable_validation",
                label: "Enable validation",
                awsParam: "ReplicationTaskSettings.ValidationSettings.EnableValidation",
                type: "toggle",
                recommendedValue: "Enabled",
                options: [],
                whyOption: "Runs a background validation worker comparing source and target row checksums, logging discrepancies directly into awsdms_validation_failures_v1 to guarantee 100% replication accuracy.",
                alternatives: "Disabling validation leaves silent data corruption, missing rows, and datatype conversion truncation undetected until discovered in production reporting.",
                samplePayload: null
              }
            ]
          }
        ]
      },
      {
        stepNumber: 3,
        stepTitle: "Source & Target Endpoints (PostgreSQL to S3)",
        screenHeader: "AWS DMS > Endpoints > Create endpoint",
        breadcrumbs: ["AWS DMS", "Endpoints", "Create endpoint"],
        stepDescription: "Configure source database connection parameters and S3 lake target endpoint settings.",
        sections: [
          {
            sectionTitle: "Endpoint definition & ECA",
            description: "Configure source logical decoding and target Parquet file formatting.",
            fields: [
              {
                id: "source_engine",
                label: "Source engine",
                awsParam: "SourceEndpoint.EngineName",
                type: "select",
                recommendedValue: "PostgreSQL (Aurora RDS)",
                options: [
                  {
                    value: "PostgreSQL (Aurora RDS)",
                    label: "PostgreSQL / Aurora PostgreSQL",
                    recommended: true
                  }
                ],
                whyOption: "PostgreSQL supports continuous logical decoding via pglogical or test_decoding plugins, extracting row-level inserts, updates, and deletes directly from the WAL stream.",
                alternatives: "Trigger-based replication imposes massive write overhead on source database OLTP tables.",
                samplePayload: "aurora-postgresql"
              },
              {
                id: "source_extra_connection_attributes",
                label: "Source Extra Connection Attributes (ECA)",
                awsParam: "SourceEndpoint.ExtraConnectionAttributes",
                type: "code",
                recommendedValue: "PluginName=pglogical;heartbeatFrequency=1;heartbeatSchema=dms_heartbeat;cdcTimeout=60;",
                options: [],
                whyOption: "heartbeatFrequency forces dummy updates that advance the PostgreSQL WAL position even during low-traffic periods, preventing source database disk explosion caused by retained unpurged WAL files.",
                alternatives: "Omitting heartbeatFrequency on low-write databases causes WAL slots to hold logs indefinitely, filling the source RDS storage to 100% and crashing the database.",
                samplePayload: "PluginName=pglogical;heartbeatFrequency=1;heartbeatSchema=dms_heartbeat;cdcTimeout=60;"
              },
              {
                id: "target_engine",
                label: "Target engine",
                awsParam: "TargetEndpoint.EngineName",
                type: "select",
                recommendedValue: "Amazon S3",
                options: [
                  {
                    value: "Amazon S3",
                    label: "Amazon S3",
                    recommended: true
                  }
                ],
                whyOption: "Amazon S3 serves as the durable raw change data landing zone. Emitting micro-batch CDC delta files in Parquet format allows lakehouse engines (Apache Iceberg, Delta Lake) to upsert changes seamlessly.",
                alternatives: "Replicating directly to a data warehouse can saturate warehouse write concurrency with frequent row-by-row updates.",
                samplePayload: "s3"
              },
              {
                id: "target_endpoint_settings",
                label: "S3 Target endpoint settings (JSON)",
                awsParam: "TargetEndpoint.S3Settings",
                type: "code",
                recommendedValue: "Parquet 2.0 with GZIP compression and Op indicator columns",
                options: [],
                whyOption: "Adding IncludeOpIndicator emits a metadata column ('I'=Insert, 'U'=Update, 'D'=Delete) alongside extraction timestamps, enabling downstream lakehouse merge jobs to reconstruct historical change logs.",
                alternatives: "Writing raw CSV targets without Op indicators makes it impossible to distinguish between an update and an insert in downstream lakehouse tables.",
                samplePayload: "{\n  \"DataFormat\": \"parquet\",\n  \"ParquetVersion\": \"parquet-2-0\",\n  \"CompressionType\": \"GZIP\",\n  \"DatePartitionedEnabled\": true,\n  \"DatePartitionSequence\": \"YYYYMMDDHH\",\n  \"IncludeOpIndicator\": true,\n  \"TimestampColumnName\": \"dms_extracted_timestamp\",\n  \"AddColumnName\": true,\n  \"CdcPath\": \"cdc_changes/\"\n}"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 4,
        stepTitle: "Table Mappings & Transformation Rules",
        screenHeader: "AWS DMS > Database migration tasks > Table mappings",
        breadcrumbs: ["AWS DMS", "Tasks", "Table mapping rules"],
        stepDescription: "Define schema selection criteria and column-level transformations using structured JSON rules.",
        sections: [
          {
            sectionTitle: "Selection and transformation JSON",
            description: "Specify schemas, tables, and target table prefixes.",
            fields: [
              {
                id: "mapping_rules_type",
                label: "Table mapping rules",
                awsParam: "TableMappings",
                type: "code",
                recommendedValue: "Structured JSON selection & table rename transformation",
                options: [],
                whyOption: "Defines explicit schema and table inclusion filters. Transformation rules automatically append 'cdc_raw_' prefixes to target files to prevent namespace collisions in S3 data lake folders.",
                alternatives: "Using visual mapping tools limits expression flexibility and cannot be version-controlled in Git repositories.",
                samplePayload: "{\n  \"rules\": [\n    {\n      \"rule-type\": \"selection\",\n      \"rule-id\": \"1\",\n      \"rule-name\": \"include-sales-tables\",\n      \"object-locator\": {\n        \"schema-name\": \"public\",\n        \"table-name\": \"%\"\n      },\n      \"rule-action\": \"include\",\n      \"filters\": []\n    },\n    {\n      \"rule-type\": \"transformation\",\n      \"rule-id\": \"2\",\n      \"rule-name\": \"add-cdc-prefix\",\n      \"rule-action\": \"add-prefix\",\n      \"rule-target\": \"table\",\n      \"object-locator\": {\n        \"schema-name\": \"public\",\n        \"table-name\": \"%\"\n      },\n      \"value\": \"cdc_raw_\"\n    }\n  ]\n}"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 5,
        stepTitle: "Error Handling & CloudWatch Task Monitoring",
        screenHeader: "AWS DMS > Database migration tasks > Task monitoring",
        breadcrumbs: ["AWS DMS", "Tasks", "Monitoring"],
        stepDescription: "Configure operational telemetry, error thresholds, and CDC replication lag alarms.",
        sections: [
          {
            sectionTitle: "Operational monitoring",
            description: "Configure CloudWatch metrics and latency thresholds.",
            fields: [
              {
                id: "cloudwatch_logs",
                label: "Enable CloudWatch logs",
                awsParam: "LoggingConfiguration.EnableLogging",
                type: "toggle",
                recommendedValue: "Enabled (INFO level)",
                options: [],
                whyOption: "Emits task execution state, table migration progress, and schema validation errors to CloudWatch Log Group 'dms-tasks-[task-id]' for fast root-cause investigation.",
                alternatives: "Disabling task logs makes diagnosing CDC replication failures or schema translation errors virtually impossible.",
                samplePayload: null
              },
              {
                id: "cdc_latency_alarm",
                label: "CDC latency alarm threshold",
                awsParam: "CloudWatch.Alarm.CDCLatencySource",
                type: "text",
                recommendedValue: "CDCLatencySource > 60 seconds",
                options: [],
                whyOption: "CDCLatencySource measures the gap between transaction commit time on the source database and processing time in DMS. An alarm at 60 seconds notifies data engineers of replication lag before downstream SLA breaches occur.",
                alternatives: "Without latency alerting, replication lag can silently climb to hours or days until downstream consumers report stale data.",
                samplePayload: "Alarm: CDCLatencySource > 60 seconds for 3 consecutive evaluation periods"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 6,
        stepTitle: "Premigration Assessment & Built-in Data Validation",
        screenHeader: "AWS DMS > Tasks > Premigration assessments & Validation settings",
        breadcrumbs: ["AWS DMS", "Database migration tasks", "Premigration assessment & Data validation"],
        stepDescription: "Run automated pre-flight checks against source and target databases to catch schema and datatype incompatibilities before execution, and configure row-level checksum data validation to verify zero CDC drift.",
        infoAlert: {
          type: "info",
          title: "Pre-Flight Migration Auditing & Cryptographic Integrity",
          content: "Premigration assessments analyze source database schemas, primary keys, and transaction log settings to surface blockers before launching tasks. Built-in Data Validation compares source and target data row-by-row and emits detailed divergence telemetry."
        },
        sections: [
          {
            sectionTitle: "Pre-flight migration assessment checks",
            description: "Run automated compatibility pre-checks to verify database permissions, primary keys, and data types.",
            fields: [
              {
                id: "enable_premigration_assessment",
                label: "Enable premigration assessment run",
                awsParam: "ReplicationTask.AssessmentSettings.Enabled",
                type: "toggle",
                defaultValue: "true",
                recommendedValue: "true (Mandatory pre-flight execution)",
                options: [],
                whyOption: "Saves days of wasted effort: DMS scans source schemas and identifies unsupported data types (e.g. geometric, spatial, or nested user-defined types) and missing primary keys BEFORE you start copying terabytes of data.",
                alternatives: "Launching migration tasks without assessments causes tasks to fail 10 hours in with obscure datatype errors, requiring complete table drops and restarts.",
                costPerfImpact: "Free assessment execution; prevents expensive multi-day replication failures.",
                samplePayload: "aws dms start-replication-task-assessment-run --replication-task-arn arn:aws:dms:us-east-1:123456789012:task:DMS12345 --service-access-role-arn arn:aws:iam::123456789012:role/dms-assessment-role --result-location-bucket de-dms-assessments-prod-us-east-1"
              },
              {
                id: "assessment_s3_bucket",
                label: "Assessment report S3 bucket location",
                awsParam: "ReplicationTask.AssessmentSettings.BucketName",
                type: "text",
                defaultValue: "de-dms-assessments-prod-us-east-1",
                recommendedValue: "de-dms-assessments-prod-us-east-1",
                options: [],
                whyOption: "Stores comprehensive JSON and PDF assessment audit reports detailing every table's readiness score, warning category, and specific DDL remediation steps required.",
                alternatives: "Omitting designated assessment buckets prevents automated CI/CD pipeline verification gates.",
                samplePayload: "de-dms-assessments-prod-us-east-1"
              },
              {
                id: "assessment_checks_selection",
                label: "Assessment check rule selection",
                awsParam: "ReplicationTask.AssessmentSettings.IndividualAssessmentCheck",
                type: "select",
                defaultValue: "All pre-migration checks",
                recommendedValue: "All pre-migration checks (Primary keys, LOBs, WAL level, Datatypes)",
                options: [
                  {
                    value: "All pre-migration checks",
                    label: "All pre-migration checks (recommended)",
                    recommended: true,
                    description: "Comprehensive scan of primary keys, unsupported LOBs, and replication prerequisites."
                  },
                  {
                    value: "Data types check only",
                    label: "Data types check only",
                    recommended: false,
                    description: "Checks only column data types without evaluating primary keys or logging levels."
                  },
                  {
                    value: "Primary keys check only",
                    label: "Primary keys check only",
                    recommended: false,
                    description: "Verifies primary keys and unique indices for CDC replication."
                  },
                  {
                    value: "CDC logging level check only",
                    label: "CDC logging level check only",
                    recommended: false,
                    description: "Verifies WAL/binlog replication logging configuration on source database."
                  }
                ],
                whyOption: "Runs the full battery of AWS-recommended validation rules: verifies logical decoding parameters (e.g. rds.logical_replication=1), confirms WAL retention hours, and verifies table primary keys.",
                alternatives: "Skipping primary key checks leads to CDC replication failures because DMS requires unique keys to apply UPDATE and DELETE events accurately.",
                samplePayload: "All pre-migration checks"
              }
            ]
          },
          {
            sectionTitle: "Data validation & row-by-row consistency checking",
            description: "Perform live row-by-row checksum comparisons between source and target databases during replication.",
            fields: [
              {
                id: "enable_data_validation",
                label: "Enable built-in data validation",
                awsParam: "ReplicationTask.ValidationSettings.EnableValidation",
                type: "toggle",
                defaultValue: "true",
                recommendedValue: "true (Continuous live verification)",
                options: [],
                whyOption: "Enterprise compliance requirement: DMS compares every row on the source with the target table, calculating cryptographic checksums to prove 100% data fidelity between source OLTP and analytical target.",
                alternatives: "Without built-in validation, subtle CDC dropped packets, truncation errors, or timezone offsets remain undetected until business analytics reports mismatch.",
                costPerfImpact: "Increases CPU utilization on replication instance by ~15-20%; ensure instance is sized to c5.2xlarge.",
                samplePayload: "{\"TargetTablePrepMode\": \"DO_NOTHING\", \"ValidationSettings\": {\"EnableValidation\": true, \"ValidationMode\": \"ROW_LEVEL\"}}"
              },
              {
                id: "validation_thread_count",
                label: "Validation worker thread count",
                awsParam: "ReplicationTask.ValidationSettings.ThreadCount",
                type: "number",
                defaultValue: "5 threads",
                recommendedValue: "5 threads (Balanced source DB query rate)",
                options: [],
                whyOption: "5 parallel threads per table provide rapid validation throughput without generating excessive read IOPS or connection contention on the production source OLTP database.",
                alternatives: "Setting thread count to >20 can saturate source database connection pools and cause CPU throttling during peak business hours.",
                samplePayload: "5"
              },
              {
                id: "validation_failure_handling",
                label: "Validation failure action",
                awsParam: "ReplicationTask.ValidationSettings.FailureAction",
                type: "radio",
                defaultValue: "Record mismatch and continue task",
                recommendedValue: "Record mismatch and continue task (Log to awsdms_validation_failures_v1)",
                options: [
                  {
                    value: "Record mismatch and continue task",
                    label: "Record mismatch and continue task (recommended)",
                    recommended: true,
                    description: "Logs mismatched primary keys to diagnostic table while allowing CDC task to proceed."
                  },
                  {
                    value: "Suspend task on mismatch",
                    label: "Suspend task on mismatch",
                    recommended: false,
                    description: "Immediately halts entire replication task on any single row mismatch."
                  }
                ],
                whyOption: "Logs mismatched primary keys and column hashes into the 'awsdms_validation_failures_v1' table in target store, allowing data engineers to investigate isolated rows without halting the entire enterprise pipeline.",
                alternatives: "Suspending the task causes pipeline outages whenever transient CDC lag creates a temporary row mismatch before update commits.",
                samplePayload: "SELECT * FROM public.awsdms_validation_failures_v1;"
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
