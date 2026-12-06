/**
 * AWS Data Engineering Console Walkthrough: Amazon Data Firehose
 * Covers S3 lake delivery, inline Lambda transforms, Apache Parquet conversion via Glue, 128MB/300s buffer hints, and dynamic partitioning.
 */
(function () {
  'use strict';

  const serviceData = {
    id: "kinesis_firehose",
    title: "Amazon Data Firehose",
    fullTitle: "Amazon Data Firehose (formerly Kinesis Firehose)",
    category: "Streaming & Ingestion",
    categoryId: "streaming",
    icon: "firehose-icon",
    summary: "Reliable, serverless streaming delivery into Amazon S3, Redshift, and OpenSearch with inline Lambda pre-processing, columnar Apache Parquet conversion, dynamic partitioning, and small-file mitigation.",
    consolePath: "Amazon Data Firehose > Delivery streams > Create delivery stream",
    steps: [
      {
        stepNumber: 1,
        stepTitle: "Destination & Record Transformation",
        screenHeader: "Amazon Data Firehose > Create stream",
        breadcrumbs: ["Amazon Data Firehose", "Create stream"],
        stepDescription: "Configure upstream ingestion source, data lake target, and serverless Lambda record transformation.",
        infoAlert: {
          type: "info",
          title: "Serverless Streaming Ingestion Standard",
          content: "Amazon Data Firehose is the standard serverless micro-batch delivery engine for modern data lakes. It automatically handles ingestion scaling, buffering, inline transformation, format conversion, and multi-tenant partitioning without managing servers."
        },
        sections: [
          {
            sectionTitle: "Destination settings",
            description: "Configure Amazon S3 delivery target and Lambda pre-processing.",
            fields: [
              {
                id: "source",
                label: "Source",
                awsParam: "DeliveryStreamType",
                type: "radio",
                recommendedValue: "Amazon Kinesis Data Streams",
                options: [
                  {
                    value: "Amazon Kinesis Data Streams",
                    label: "Amazon Kinesis Data Streams (recommended)",
                    recommended: true,
                    description: "Reads from an upstream stream; decouples real-time alerting from long-term lake delivery."
                  },
                  {
                    value: "Direct PUT",
                    label: "Direct PUT",
                    recommended: false,
                    description: "Applications write records directly to Firehose via PutRecord API."
                  }
                ],
                whyOption: "Decouples ingestion from delivery: Reading from an upstream Kinesis Data Stream allows multiple consumer applications (e.g. real-time fraud alerts via Flink + historical lake delivery via Firehose) to read the same raw stream independently.",
                alternatives: "Direct PUT couples client producers directly to Firehose; if records need real-time consumer fan-out later, applications must be rewritten to dual-write.",
                samplePayload: null
              },
              {
                id: "destination",
                label: "Destination",
                awsParam: "DestinationDescription",
                type: "select",
                recommendedValue: "Amazon S3",
                options: [
                  {
                    value: "Amazon S3",
                    label: "Amazon S3 (Primary Data Lake Landing)",
                    recommended: true,
                    description: "Delivers partitioned Parquet files directly to S3 bronze/silver prefixes."
                  },
                  {
                    value: "Amazon Redshift",
                    label: "Amazon Redshift",
                    recommended: false,
                    description: "Uses intermediate S3 staging bucket and COPY command into Redshift."
                  },
                  {
                    value: "Amazon OpenSearch Service",
                    label: "Amazon OpenSearch Service",
                    recommended: false,
                    description: "Indexes logs and search documents directly."
                  },
                  {
                    value: "Snowflake",
                    label: "Snowflake",
                    recommended: false,
                    description: "Direct streaming pipe to Snowflake stages."
                  }
                ],
                whyOption: "Amazon S3 is the foundational landing zone for modern lakehouse architectures. Ingesting to S3 enables polyglot downstream querying by Athena, EMR Spark, and Redshift Spectrum while minimizing storage costs.",
                alternatives: "Direct delivery to Redshift is an older pattern that still requires an intermediate S3 staging bucket and locks data into proprietary warehouse tables.",
                samplePayload: null
              },
              {
                id: "delivery_stream_name",
                label: "Delivery stream name",
                awsParam: "DeliveryStreamName",
                type: "text",
                recommendedValue: "firehose-telemetry-to-s3-parquet",
                options: [],
                whyOption: "Naming must reflect source domain, destination format, and environment to maintain clear observability in CloudWatch metrics and IAM delivery policies.",
                alternatives: "Ambiguous stream names cause pipeline ownership confusion and prevent targeted IAM policy scoping.",
                samplePayload: "firehose-telemetry-to-s3-parquet"
              },
              {
                id: "transform_records",
                label: "Transform source records with AWS Lambda",
                awsParam: "ExtendedS3DestinationConfiguration.ProcessingConfiguration.Enabled",
                type: "toggle",
                recommendedValue: "Enabled",
                options: [],
                whyOption: "Enables inline data cleansing, PII redaction, IP-to-geo enrichment, and schema validation before streaming records hit the data lake, preventing bad records from polluting analytical tables.",
                alternatives: "Disabling transformation writes raw unvalidated records directly into S3, propagating dirty data, unmasked PII, and malformed JSON into downstream tables.",
                samplePayload: null
              },
              {
                id: "lambda_function",
                label: "Lambda function",
                awsParam: "ExtendedS3DestinationConfiguration.ProcessingConfiguration.Processors[0].Parameters[0].ParameterValue",
                type: "text",
                recommendedValue: "arn:aws:lambda:us-east-1:123456789012:function:de-firehose-enricher:PROD",
                options: [],
                whyOption: "Points to an enriched Lambda function with an alias (e.g. :PROD). The function receives micro-batches of base64 payloads and returns records tagged with 'Ok', 'Dropped', or 'ProcessingFailed'.",
                alternatives: "Pointing to the '$LATEST' unversioned Lambda function risks breaking production streaming pipelines when developers commit experimental changes.",
                samplePayload: "arn:aws:lambda:us-east-1:123456789012:function:de-firehose-enricher:PROD"
              },
              {
                id: "buffer_size_lambda",
                label: "Buffer size for Lambda (MB)",
                awsParam: "ProcessingConfiguration.Parameters['BufferSizeInMBs']",
                type: "number",
                recommendedValue: "3 MB",
                options: [],
                whyOption: "Aggregates larger record batches per Lambda invocation (up to 3 MB), dramatically reducing total Lambda invocations, concurrent execution pressure, and AWS Lambda billing costs.",
                alternatives: "Setting buffer to minimum 0.2 MB triggers frequent Lambda executions, increasing invocation charges and hitting concurrency throttling.",
                samplePayload: "3"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 2,
        stepTitle: "Format Conversion & S3 Buffering",
        screenHeader: "Firehose > Destination settings > Convert record format",
        breadcrumbs: ["Amazon Data Firehose", "Create stream", "Convert record format"],
        stepDescription: "Configure serverless conversion of streaming JSON records into columnar Apache Parquet using AWS Glue Data Catalog schemas.",
        infoAlert: {
          type: "info",
          title: "Anti-Small-Files Optimization",
          content: "Setting S3 buffer size to 128 MB and interval to 300 seconds (5 minutes) ensures that output Parquet files are large enough for efficient columnar row group reads, eliminating the chronic 'Small Files Problem' in Amazon Athena."
        },
        sections: [
          {
            sectionTitle: "Convert record format",
            description: "Inline conversion from JSON to columnar Apache Parquet.",
            fields: [
              {
                id: "output_format",
                label: "Output format",
                awsParam: "DataFormatConversionConfiguration.OutputFormatConfiguration.Serializer",
                type: "radio",
                recommendedValue: "Apache Parquet",
                options: [
                  {
                    value: "Apache Parquet",
                    label: "Apache Parquet (recommended)",
                    recommended: true,
                    description: "Industry-standard columnar format with Snappy compression; optimizes Athena and Spark query performance."
                  },
                  {
                    value: "Apache ORC",
                    label: "Apache ORC",
                    recommended: false,
                    description: "Optimized row columnar format; primarily used in legacy Hive workloads."
                  }
                ],
                whyOption: "Columnar format cuts downstream S3 storage costs by ~75% and accelerates Athena/Presto queries by up to 10x through column projection and dictionary encoding. Firehose handles Parquet conversion natively without running Spark jobs.",
                alternatives: "Writing raw JSON creates the dreaded 'small file problem' and multiplies Athena scanning charges by 5x-10x due to uncompressed, row-oriented text scanning.",
                samplePayload: null,
                costPerfImpact: "Reduces S3 storage costs by 75% and slashes Athena query scan costs by up to 90%."
              },
              {
                id: "glue_database",
                label: "AWS Glue Data Catalog database",
                awsParam: "DataFormatConversionConfiguration.SchemaConfiguration.DatabaseName",
                type: "select",
                recommendedValue: "lakehouse_silver",
                options: [
                  {
                    value: "lakehouse_silver",
                    label: "lakehouse_silver",
                    recommended: true
                  }
                ],
                whyOption: "Specifies the Glue Data Catalog database containing the authoritative schema definition used by Firehose to validate JSON keys and serialize Parquet data types.",
                alternatives: "Omitting Glue catalog schema binding prevents Firehose from serializing records into columnar Parquet.",
                samplePayload: "lakehouse_silver"
              },
              {
                id: "glue_table",
                label: "AWS Glue Data Catalog table",
                awsParam: "DataFormatConversionConfiguration.SchemaConfiguration.TableName",
                type: "select",
                recommendedValue: "telemetry_events",
                options: [
                  {
                    value: "telemetry_events",
                    label: "telemetry_events",
                    recommended: true
                  }
                ],
                whyOption: "Firehose maps incoming JSON field keys directly to the table columns defined in this Glue table schema. Unmatched fields or schema mismatches are gracefully routed to the error prefix.",
                alternatives: "Mismatched table schemas cause record conversion failures, routing incoming records to the error prefix.",
                samplePayload: "telemetry_events"
              },
              {
                id: "buffer_size",
                label: "Buffer size (MB)",
                awsParam: "BufferingHints.SizeInMBs",
                type: "number",
                recommendedValue: "128 MB",
                options: [],
                whyOption: "Parquet files smaller than 64-128 MB severely degrade query engine scan performance. 128 MB aligns with HDFS block sizes and provides optimal Parquet row groups for Athena vectorized readers.",
                alternatives: "Setting buffer size to 1-5 MB creates hundreds of thousands of tiny files per day, severely degrading Athena query performance and increasing S3 PUT request costs.",
                samplePayload: "128",
                costPerfImpact: "Consolidates files to 128 MB chunks, reducing S3 PUT requests from 86,400/day to 288/day (saving ~99% on PUT costs)."
              },
              {
                id: "buffer_interval",
                label: "Buffer interval",
                awsParam: "BufferingHints.IntervalInSeconds",
                type: "number",
                recommendedValue: "300 seconds",
                options: [],
                whyOption: "Whichever threshold (128 MB or 300 seconds) is reached first triggers a flush to S3. 300 seconds (5 minutes) strikes an ideal balance between micro-batch data freshness and optimal Parquet file sizing.",
                alternatives: "A 60-second buffer interval creates tens of thousands of sub-megabyte files during off-peak periods, worsening the small-file anti-pattern.",
                samplePayload: "300"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 3,
        stepTitle: "Dynamic Partitioning & S3 Prefixes",
        screenHeader: "Firehose > Destination settings > Dynamic partitioning",
        breadcrumbs: ["Amazon Data Firehose", "Create stream", "Dynamic partitioning"],
        stepDescription: "Configure inline JQ parsing to dynamically route records into partitioned Hive-style S3 folder structures.",
        sections: [
          {
            sectionTitle: "Dynamic S3 prefix extraction",
            description: "Extract partition keys from streaming payloads and format S3 paths.",
            fields: [
              {
                id: "dynamic_partitioning",
                label: "Dynamic partitioning",
                awsParam: "DynamicPartitioningConfiguration.Enabled",
                type: "toggle",
                recommendedValue: "Enabled",
                options: [],
                whyOption: "Parses record attributes on the fly and writes files directly into partitioned folder structures (e.g. /country=US/year=2026/month=11/), completely eliminating downstream batch re-partitioning Spark jobs.",
                alternatives: "Disabling dynamic partitioning dumps all files into a single flat S3 directory, forcing engineering teams to write separate Spark jobs to repartition data.",
                samplePayload: null
              },
              {
                id: "inline_parsing_jq",
                label: "Inline parsing (JQ expressions)",
                awsParam: "ProcessingConfiguration.Processors['MetadataExtraction']",
                type: "code",
                recommendedValue: "country = .device.country, year = .timestamp[0:4], month = .timestamp[5:7]",
                options: [],
                whyOption: "Extracts target partition directory values directly from the JSON body using serverless JQ evaluation without requiring an external Lambda function.",
                alternatives: "Using Lambda solely for partition extraction adds unnecessary invocation cost and execution latency.",
                samplePayload: "{\n  \"country\": \".device.country\",\n  \"year\": \".timestamp[0:4]\",\n  \"month\": \".timestamp[5:7]\"\n}"
              },
              {
                id: "s3_bucket_prefix",
                label: "S3 bucket prefix",
                awsParam: "ExtendedS3DestinationConfiguration.Prefix",
                type: "text",
                recommendedValue: "silver/telemetry/country=!{partitionKeyFromQuery:country}/year=!{partitionKeyFromQuery:year}/month=!{partitionKeyFromQuery:month}/",
                options: [],
                whyOption: "Formats exact Hive-compatible partition directories that Athena, Glue Crawlers, and EMR recognize automatically for partition pruning.",
                alternatives: "Non-standard partition directory schemes (e.g. without 'key=value/' formatting) require custom partition mappings in query engines.",
                samplePayload: "silver/telemetry/country=!{partitionKeyFromQuery:country}/year=!{partitionKeyFromQuery:year}/month=!{partitionKeyFromQuery:month}/"
              },
              {
                id: "s3_error_prefix",
                label: "S3 bucket error output prefix",
                awsParam: "ExtendedS3DestinationConfiguration.ErrorOutputPrefix",
                type: "text",
                recommendedValue: "silver/telemetry_errors/!{firehose:error-output-type}/year=!{timestamp:yyyy}/month=!{timestamp:MM}/",
                options: [],
                whyOption: "Isolates records that failed schema conversion, JSON parsing, or Lambda transformation into distinct error prefixes for automated alerting and dead-letter reprocessing.",
                alternatives: "Mixing error records into the main data prefix causes schema corruption and downstream pipeline failures.",
                samplePayload: "silver/telemetry_errors/!{firehose:error-output-type}/year=!{timestamp:yyyy}/month=!{timestamp:MM}/"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 4,
        stepTitle: "Backup Settings & Data Protection",
        screenHeader: "Firehose > Destination settings > Backup settings",
        breadcrumbs: ["Amazon Data Firehose", "Create stream", "Backup settings"],
        stepDescription: "Configure source JSON backup for disaster recovery and KMS server-side encryption.",
        sections: [
          {
            sectionTitle: "Source record backup & compression",
            description: "Archive raw source records and enforce encryption at rest.",
            fields: [
              {
                id: "source_backup",
                label: "Source record backup in Amazon S3",
                awsParam: "S3BackupMode",
                type: "radio",
                recommendedValue: "Backup all source records in S3",
                options: [
                  {
                    value: "Backup all source records in S3",
                    label: "Backup all source records in S3 (recommended for compliance)",
                    recommended: true,
                    description: "Preserves immutable raw JSON records in a dedicated bronze backup prefix."
                  },
                  {
                    value: "Failed records only",
                    label: "Failed records only",
                    recommended: false,
                    description: "Only backs up records that failed transformation or format conversion."
                  }
                ],
                whyOption: "Zero data loss insurance: Storing raw uncompressed source JSON records in a separate backup S3 prefix allows complete disaster recovery and schema reprocessing if Glue schema conversion rules are misconfigured.",
                alternatives: "Backing up failed records only leaves no historical raw audit trail if an undetected schema drift silently drops columns during Parquet serialization.",
                samplePayload: "s3://company-de-lake-prod-us-east-1/raw/telemetry_source_backup/"
              },
              {
                id: "encryption_at_rest",
                label: "Encryption at rest",
                awsParam: "EncryptionConfiguration.KMSEncryptionConfig",
                type: "radio",
                recommendedValue: "AWS KMS key (Customer Managed Key)",
                options: [
                  {
                    value: "AWS KMS key (Customer Managed Key)",
                    label: "AWS KMS key (Customer Managed Key - CMK)",
                    recommended: true
                  },
                  {
                    value: "AWS managed key",
                    label: "AWS managed key (aws/s3)",
                    recommended: false
                  }
                ],
                whyOption: "Ensures delivered S3 lake files are encrypted using the central enterprise KMS CMK, allowing unified access governance and CloudTrail decrypt auditing across the data lake.",
                alternatives: "Default encryption lacks cross-account key policies and does not provide individual decrypt audit logs in CloudTrail.",
                samplePayload: "arn:aws:kms:us-east-1:123456789012:key/lakehouse-master-key"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 5,
        stepTitle: "Direct Streaming to Amazon Redshift & Third-Party Sinks",
        screenHeader: "Amazon Data Firehose > Create delivery stream > Destination configurations",
        breadcrumbs: ["Amazon Data Firehose", "Delivery streams", "Redshift & Third-Party Sinks"],
        stepDescription: "Configure direct serverless micro-batch delivery into Amazon Redshift data warehouses via automated S3 intermediate staging and COPY commands, or stream directly to Snowflake, Splunk, Datadog, and OpenSearch.",
        infoAlert: {
          type: "info",
          title: "Automated Redshift Ingestion & Third-Party Webhooks",
          content: "Firehose simplifies streaming ingestion into Redshift by continuously batching records in an intermediate S3 staging bucket, issuing automated COPY commands, and handling transient cluster locks with retry backoff. It also natively routes logs and events to Snowflake Snowpipe, Splunk HEC, Datadog, and OpenSearch."
        },
        sections: [
          {
            sectionTitle: "Amazon Redshift destination settings",
            description: "Deliver continuous streaming events into Redshift tables via intermediate S3 staging and automated COPY executions.",
            fields: [
              {
                id: "redshift_destination_type",
                label: "Redshift destination environment",
                awsParam: "RedshiftDestinationConfiguration.ClusterJDBCURL",
                type: "radio",
                defaultValue: "Amazon Redshift Serverless",
                recommendedValue: "Amazon Redshift Serverless (Workgroup endpoint)",
                options: [
                  {
                    value: "Amazon Redshift Serverless",
                    label: "Amazon Redshift Serverless (recommended)",
                    recommended: true,
                    description: "Connects to serverless workgroup endpoint with auto-scaling compute."
                  },
                  {
                    value: "Amazon Redshift Provisioned",
                    label: "Amazon Redshift Provisioned Cluster",
                    recommended: false,
                    description: "Connects to provisioned RA3/DC2 cluster JDBC endpoint."
                  }
                ],
                whyOption: "Allows Firehose to load data into Serverless Redshift namespaces without managing provisioned node clusters, auto-scaling RPUs as streaming volume fluctuates.",
                alternatives: "Provisioned clusters require fixed hourly spend even when streaming volume drops to near zero.",
                samplePayload: "jdbc:redshift://de-lakehouse-prod-workgroup.123456789012.us-east-1.redshift-serverless.amazonaws.com:5439/dw_analytics_prod"
              },
              {
                id: "redshift_target_table",
                label: "Target database & table name",
                awsParam: "RedshiftDestinationConfiguration.DataTableName",
                type: "text",
                defaultValue: "public.streaming_events",
                recommendedValue: "dw_analytics_prod.public.streaming_events",
                options: [],
                whyOption: "Specifies the destination database and table. Firehose requires the target table to pre-exist with column data types matching the incoming JSON or Parquet schema.",
                alternatives: "Omitting full schema qualification causes Redshift to default to the user's public schema, risking table collisions.",
                samplePayload: "dw_analytics_prod.public.streaming_events"
              },
              {
                id: "redshift_s3_staging_bucket",
                label: "Intermediate S3 staging bucket",
                awsParam: "RedshiftDestinationConfiguration.S3Configuration.BucketARN",
                type: "text",
                defaultValue: "arn:aws:s3:::de-firehose-redshift-staging-prod-us-east-1",
                recommendedValue: "arn:aws:s3:::de-firehose-redshift-staging-prod-us-east-1",
                options: [],
                whyOption: "Architectural requirement: Redshift does not support direct streaming socket writes; Firehose buffers streaming records into this S3 staging bucket, then executes an authenticated COPY command into Redshift.",
                alternatives: "Using the main production lake bucket as a staging bucket pollutes core datasets with temporary micro-batch files.",
                costPerfImpact: "Configure a 2-day S3 Lifecycle expiration rule on this staging bucket to automatically purge staged files after successful COPY.",
                samplePayload: "arn:aws:s3:::de-firehose-redshift-staging-prod-us-east-1"
              },
              {
                id: "redshift_copy_options",
                label: "COPY command options",
                awsParam: "RedshiftDestinationConfiguration.CopyCommand.CopyOptions",
                type: "code",
                defaultValue: "GZIP",
                recommendedValue: "FORMAT AS JSON 'auto'\nTIMEFORMAT 'auto'\nTRUNCATECOLUMNS\nACCEPTANYDATE\nSTATUPDATE ON;",
                options: [],
                whyOption: "Ensures robust, non-failing ingestion: 'JSON auto' maps JSON attributes directly to table column names; TRUNCATECOLUMNS prevents job aborts on oversized strings; STATUPDATE maintains query planner statistics.",
                alternatives: "Omitting TRUNCATECOLUMNS causes the entire micro-batch COPY to fail if a single string field exceeds VARCHAR limits, halting the pipeline.",
                samplePayload: "FORMAT AS JSON 'auto' TIMEFORMAT 'auto' TRUNCATECOLUMNS ACCEPTANYDATE;"
              },
              {
                id: "redshift_retry_duration",
                label: "Retry duration on cluster error (seconds)",
                awsParam: "RedshiftDestinationConfiguration.RetryOptions.DurationInSeconds",
                type: "number",
                defaultValue: "3600 seconds",
                recommendedValue: "3600 seconds (1 hour)",
                options: [],
                whyOption: "If Redshift is rebooting, scaling RPUs, or undergoing schema maintenance, Firehose continues buffering in S3 and retries COPY for up to 3600 seconds before routing failed batches to the S3 error prefix, guaranteeing zero data loss.",
                alternatives: "Setting retry duration to 0 seconds routes data to error logs upon the slightest temporary table lock contention.",
                samplePayload: "3600"
              }
            ]
          },
          {
            sectionTitle: "Enterprise SaaS & observability destinations",
            description: "Direct streaming delivery into third-party analytics and logging platforms without intermediate server infrastructure.",
            fields: [
              {
                id: "third_party_destination_type",
                label: "Destination SaaS platform",
                awsParam: "DeliveryStream.DestinationType",
                type: "select",
                defaultValue: "Snowflake",
                recommendedValue: "Snowflake (Snowpipe Streaming)",
                options: [
                  {
                    value: "Snowflake (Snowpipe Streaming)",
                    label: "Snowflake (Snowpipe Streaming)",
                    recommended: true,
                    description: "Direct streaming into Snowflake tables via Snowpipe Streaming API."
                  },
                  {
                    value: "Splunk (HTTP Event Collector HEC)",
                    label: "Splunk (HTTP Event Collector HEC)",
                    recommended: false,
                    description: "Streams raw and transformed event logs to Splunk HEC endpoints."
                  },
                  {
                    value: "Datadog (Logs Intake)",
                    label: "Datadog (Logs Intake)",
                    recommended: false,
                    description: "Direct log forwarding to Datadog intake APIs."
                  },
                  {
                    value: "Amazon OpenSearch Service",
                    label: "Amazon OpenSearch Service",
                    recommended: false,
                    description: "Indexes streaming JSON directly into managed OpenSearch indices."
                  }
                ],
                whyOption: "Natively connects AWS streaming ingestion to external enterprise platforms over authenticated HTTPS APIs with automated batching, gzip compression, and S3 error backup.",
                alternatives: "Deploying self-hosted forwarder EC2 instances or Lambda relay functions adds compute costs, patch management, and failure points.",
                costPerfImpact: "Eliminates self-hosted forwarder compute fleets, reducing streaming pipeline maintenance costs.",
                samplePayload: "Snowflake"
              },
              {
                id: "partner_endpoint_url",
                label: "Partner ingestion endpoint URL",
                awsParam: "HttpEndpointConfiguration.Url",
                type: "text",
                defaultValue: "https://my-account.snowflakecomputing.com/v1/streaming",
                recommendedValue: "https://my-account.snowflakecomputing.com/v1/streaming",
                options: [],
                whyOption: "Configures the target HTTPS endpoint where Firehose POSTs micro-batches with TLS 1.3 encryption.",
                alternatives: "Incorrect URL paths cause Firehose to receive HTTP 404/405 errors and spill data to backup S3 buckets.",
                samplePayload: "https://my-account.snowflakecomputing.com/v1/streaming"
              },
              {
                id: "third_party_backup_mode",
                label: "S3 backup mode for third-party deliveries",
                awsParam: "HttpEndpointConfiguration.S3BackupMode",
                type: "radio",
                defaultValue: "FailedDataOnly",
                recommendedValue: "FailedDataOnly (Preserves failed records with HTTP error responses in S3)",
                options: [
                  {
                    value: "FailedDataOnly",
                    label: "FailedDataOnly (recommended)",
                    recommended: true,
                    description: "Saves S3 storage by writing only records that failed delivery after retry timeouts."
                  },
                  {
                    value: "AllData",
                    label: "AllData",
                    recommended: false,
                    description: "Writes 100% of records to S3 bronze bucket as disaster recovery audit archive."
                  }
                ],
                whyOption: "FailedDataOnly captures records rejected by the third-party partner (e.g. rate limit HTTP 429 or auth HTTP 401) with full response payload headers in an S3 error bucket for automated replay.",
                alternatives: "Disabling backup results in irrecoverable data loss whenever the third-party endpoint encounters an API outage.",
                samplePayload: "FailedDataOnly"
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
