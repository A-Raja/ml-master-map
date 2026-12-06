/**
 * AWS Data Engineering Console Walkthrough: Amazon Kinesis Data Streams
 * Covers Capacity modes (On-Demand vs Provisioned), Shard calculation math, 7-day retention, EFO HTTP/2 push, and KMS encryption.
 */
(function () {
  'use strict';

  const serviceData = {
    id: "kinesis_streams",
    title: "Amazon Kinesis Data Streams",
    fullTitle: "Amazon Kinesis Data Streams (Real-Time Ingestion)",
    category: "Streaming & Ingestion",
    categoryId: "streaming",
    icon: "kinesis-icon",
    summary: "Real-time streaming data ingestion at massive scale with sub-second propagation, on-demand elasticity, 365-day retention windows, and Enhanced Fan-Out (EFO) HTTP/2 consumers.",
    consolePath: "Amazon Kinesis > Data streams > Create data stream",
    steps: [
      {
        stepNumber: 1,
        stepTitle: "Stream Capacity Mode & Retention",
        screenHeader: "Kinesis > Data streams > Create data stream",
        breadcrumbs: ["Amazon Kinesis", "Data streams", "Create data stream"],
        stepDescription: "Configure stream naming, capacity scaling models, and buffer retention duration.",
        infoAlert: {
          type: "info",
          title: "On-Demand vs Provisioned Shard Architecture",
          content: "On-demand mode eliminates capacity planning by automatically scaling write throughput up to 200 MB/s and read throughput up to 400 MB/s. Choose Provisioned mode when traffic is predictable to save ~50% on steady-state ingestion costs."
        },
        sections: [
          {
            sectionTitle: "Capacity mode",
            description: "Choose elasticity model and data retention window.",
            fields: [
              {
                id: "stream_name",
                label: "Data stream name",
                awsParam: "StreamName",
                type: "text",
                recommendedValue: "kinesis-telemetry-ingest-prod",
                options: [],
                whyOption: "Must clearly designate the domain, data tier, and environment to ensure accurate CloudWatch metric routing and IAM policy scoping.",
                alternatives: "Generic names like 'stream1' make IAM permission boundaries and cross-environment monitoring difficult.",
                samplePayload: "kinesis-telemetry-ingest-prod"
              },
              {
                id: "capacity_mode",
                label: "Capacity mode",
                awsParam: "StreamModeDetails.StreamMode",
                type: "radio",
                recommendedValue: "On-demand",
                options: [
                  {
                    value: "On-demand",
                    label: "On-demand (recommended for variable workloads)",
                    recommended: true,
                    description: "Automatically scales up and down to accommodate spiky traffic without manual shard calculations."
                  },
                  {
                    value: "Provisioned",
                    label: "Provisioned (recommended for steady-state high volume)",
                    recommended: false,
                    description: "Requires manual shard count sizing; provides ~50% cost savings for predictable 24/7 ingestion."
                  }
                ],
                whyOption: "Automatically scales read and write throughput without capacity planning or shard management. Absorbs unexpected traffic spikes up to 200 MB/s write without throwing ProvisionedThroughputExceededException.",
                alternatives: "Provisioned mode requires manual shard math and risks 400 ProvisionedThroughputExceeded throttles if traffic unexpectedly exceeds 1 MB/s or 1,000 records/s per shard.",
                samplePayload: null,
                costPerfImpact: "On-demand charges per stream-hour ($0.04) plus per-GB ingested ($0.08/GB); eliminates operational engineering time spent auto-scaling shards."
              },
              {
                id: "provisioned_shards",
                label: "Provisioned shards (if Provisioned mode selected)",
                awsParam: "OpenShardCount",
                type: "number",
                recommendedValue: "10 shards",
                options: [],
                whyOption: "Calculated via the standard shard sizing formula: Max(ceil(Peak Ingress MB/s / 1), ceil(Peak Records/s / 1000), ceil(Peak Egress MB/s / 2)). Sizing 10 shards provides 10 MB/s write, 10,000 records/s ingress, and 20 MB/s egress bandwidth.",
                alternatives: "Under-provisioning shards causes producer buffering timeouts, dropped IoT records, and consumer lag.",
                samplePayload: "# Kinesis Shard Sizing Calculation:\n# Peak Ingress: 8 MB/s\n# Peak Records: 6,000 records/sec\n# Number of Standard Consumers: 2 (16 MB/s total egress)\n# Math:\n#   Write Shards = ceil(8 / 1) = 8\n#   Record Shards = ceil(6000 / 1000) = 6\n#   Read Shards = ceil(16 / 2) = 8\n# Base Shards needed = Max(8, 6, 8) = 8\n# Recommended Headroom (+25%) = 10 shards",
                costPerfImpact: "Each provisioned shard costs $0.015 per hour ($10.80/month) plus $0.014 per 1M PUT units."
              },
              {
                id: "data_retention",
                label: "Data retention period",
                awsParam: "RetentionPeriodHours",
                type: "number",
                recommendedValue: "7 days (168 hours)",
                options: [],
                whyOption: "Provides a safety buffer window for pipeline recovery or consumer replay during downstream outages. If downstream Spark Streaming, Flink, or Redshift loaders crash over a weekend, a 7-day buffer ensures zero data loss and permits full replay.",
                alternatives: "The 24-hour default retention is hazardous for production data engineering: if a downstream consumer failure goes unaddressed over a weekend, unread records are permanently lost.",
                samplePayload: "168",
                costPerfImpact: "First 24 hours included free; extended retention (24h to 7d) costs $0.02 per shard-hour."
              }
            ]
          }
        ]
      },
      {
        stepNumber: 2,
        stepTitle: "Enhanced Fan-Out (EFO) Consumers",
        screenHeader: "Kinesis > Data streams > Enhanced fan-out",
        breadcrumbs: ["Amazon Kinesis", "Data streams", "Enhanced fan-out"],
        stepDescription: "Configure dedicated 2 MB/s per shard HTTP/2 read channels for low-latency, contention-free consumer applications.",
        infoAlert: {
          type: "info",
          title: "Standard Shared Read vs Enhanced Fan-Out (EFO)",
          content: "Standard consumers share a single 2 MB/s read limit per shard and poll via HTTP GET (GetRecords) every 200ms. EFO provisions dedicated 2 MB/s pipes delivered via HTTP/2 push (SubscribeToShard), dropping latency to ~65ms with zero consumer contention."
        },
        sections: [
          {
            sectionTitle: "Consumer registration",
            description: "Configure dedicated 2MB/s HTTP/2 read channels.",
            fields: [
              {
                id: "efo_consumer",
                label: "Consumer name",
                awsParam: "ConsumerName",
                type: "text",
                recommendedValue: "spark-streaming-efo-consumer",
                options: [],
                whyOption: "Eliminates read contention between concurrent analytics consumers over HTTP/2 push. Guarantees dedicated 2 MB/s read bandwidth per shard directly into Apache Spark Streaming or AWS Lambda without competing with batch Firehose pipelines.",
                alternatives: "Standard shared consumers compete for a single 2 MB/s pipe per shard; adding a second or third reader immediately induces consumer lag and read throttling (ReadProvisionedThroughputExceeded).",
                samplePayload: "spark-streaming-efo-consumer",
                costPerfImpact: "EFO charges $0.015 per consumer shard-hour plus $0.013 per GB retrieved."
              },
              {
                id: "consumer_protocol",
                label: "Consumer delivery mechanism",
                awsParam: "SubscribeToShard.Protocol",
                type: "radio",
                recommendedValue: "HTTP/2 push (SubscribeToShard)",
                options: [
                  {
                    value: "HTTP/2 push (SubscribeToShard)",
                    label: "HTTP/2 push (SubscribeToShard) - Enhanced Fan-Out",
                    recommended: true,
                    description: "Pushes records from Kinesis to consumer in ~65ms over long-lived HTTP/2 streams."
                  },
                  {
                    value: "HTTP/1.1 pull (GetRecords)",
                    label: "HTTP/1.1 pull (GetRecords) - Standard Polling",
                    recommended: false,
                    description: "Consumer polls stream every 200-1000ms; higher latency and shared shard bandwidth."
                  }
                ],
                whyOption: "HTTP/2 push reduces end-to-end record propagation latency from ~200-500ms down to ~65ms, essential for real-time fraud detection and real-time dashboard updates.",
                alternatives: "Polling with GetRecords introduces 200ms-1000ms polling latency and consumes HTTP request overhead.",
                samplePayload: null
              }
            ]
          }
        ]
      },
      {
        stepNumber: 3,
        stepTitle: "Encryption & Key Management",
        screenHeader: "Kinesis > Data streams > Stream settings > Encryption",
        breadcrumbs: ["Amazon Kinesis", "Data streams", "Encryption configuration"],
        stepDescription: "Enforce cryptographic protection for streaming records at rest and in transit.",
        sections: [
          {
            sectionTitle: "Data at rest encryption",
            description: "Configure AWS KMS customer managed keys for streaming records.",
            fields: [
              {
                id: "server_side_encryption",
                label: "Server-side encryption",
                awsParam: "EncryptionType",
                type: "toggle",
                recommendedValue: "Enabled",
                options: [],
                whyOption: "Protects sensitive streaming payloads (PII, financial transactions, IoT device logs) before they are written to the underlying storage layer, fulfilling SOC2, HIPAA, and PCI-DSS compliance mandates.",
                alternatives: "Disabling encryption stores raw payloads unencrypted at rest, creating severe compliance exposure.",
                samplePayload: null
              },
              {
                id: "encryption_key_type",
                label: "Encryption key type",
                awsParam: "KeyId",
                type: "radio",
                recommendedValue: "AWS KMS key (Customer Managed Key)",
                options: [
                  {
                    value: "AWS KMS key (Customer Managed Key)",
                    label: "AWS KMS key (Customer Managed Key - CMK)",
                    recommended: true,
                    description: "Granular KMS key policy controlling exactly which producer and consumer IAM roles can encrypt/decrypt."
                  },
                  {
                    value: "AWS managed key",
                    label: "AWS managed key (aws/kinesis)",
                    recommended: false,
                    description: "Default account-wide managed key without cross-account or custom key policy controls."
                  }
                ],
                whyOption: "CMKs allow administrators to attach fine-grained KMS key policies that permit specific producer roles (e.g. IoT Core, API Gateway) to encrypt and designated consumer roles (Lambda, Spark) to decrypt.",
                alternatives: "Using 'aws/kinesis' allows any IAM identity with kinesis:GetRecords in the account to decrypt payloads without a separate KMS policy check.",
                samplePayload: "arn:aws:kms:us-east-1:123456789012:key/kinesis-stream-key"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 4,
        stepTitle: "Enhanced Monitoring & Hot Shard Detection",
        screenHeader: "Kinesis > Data streams > Enhanced metrics",
        breadcrumbs: ["Amazon Kinesis", "Data streams", "Monitoring settings"],
        stepDescription: "Enable granular shard-level telemetry to detect partition skew and hot shards before they impact consumers.",
        sections: [
          {
            sectionTitle: "Shard-level CloudWatch metrics",
            description: "Emit individual shard telemetry to identify unbalanced partition keys.",
            fields: [
              {
                id: "shard_level_metrics",
                label: "Enhanced (shard-level) metrics",
                awsParam: "EnhancedMonitoring.ShardLevelMetrics",
                type: "checkbox",
                recommendedValue: "Enable All 7 Enhanced Shard Metrics",
                options: [
                  {
                    value: "IncomingBytes",
                    label: "IncomingBytes (Ingress volume per shard)",
                    recommended: true
                  },
                  {
                    value: "IncomingRecords",
                    label: "IncomingRecords (Record rate per shard)",
                    recommended: true
                  },
                  {
                    value: "OutgoingBytes",
                    label: "OutgoingBytes (Egress volume per shard)",
                    recommended: true
                  },
                  {
                    value: "OutgoingRecords",
                    label: "OutgoingRecords (Egress rate per shard)",
                    recommended: true
                  },
                  {
                    value: "WriteProvisionedThroughputExceeded",
                    label: "WriteProvisionedThroughputExceeded (Hot shard write throttles)",
                    recommended: true
                  },
                  {
                    value: "ReadProvisionedThroughputExceeded",
                    label: "ReadProvisionedThroughputExceeded (Consumer read throttles)",
                    recommended: true
                  },
                  {
                    value: "IteratorAgeMilliseconds",
                    label: "IteratorAgeMilliseconds (Processing lag per shard)",
                    recommended: true
                  }
                ],
                whyOption: "Emits 7 metrics per shard at 1-minute intervals. Without shard-level metrics, identifying 'hot shards' caused by poorly distributed partition keys is impossible from aggregate stream metrics alone.",
                alternatives: "Relying on basic stream-level metrics hides the fact that one shard is 100% saturated while other shards sit idle.",
                samplePayload: "[\"IncomingBytes\", \"IncomingRecords\", \"OutgoingBytes\", \"OutgoingRecords\", \"WriteProvisionedThroughputExceeded\", \"ReadProvisionedThroughputExceeded\", \"IteratorAgeMilliseconds\"]",
                costPerfImpact: "Each enabled shard-level metric costs $0.50 per shard per month in CloudWatch metric charges."
              },
              {
                id: "iterator_age_alarm",
                label: "Consumer lag alarm threshold",
                awsParam: "CloudWatch.Alarm.IteratorAgeMilliseconds",
                type: "text",
                recommendedValue: "IteratorAgeMilliseconds > 30000ms (30s lag)",
                options: [],
                whyOption: "IteratorAge measures the age in milliseconds of the oldest unread record in the shard. An increasing IteratorAge indicates that the consumer is falling behind or crashing, requiring immediate alerting.",
                alternatives: "Without IteratorAge alerting, consumer lag grows silently until records hit the retention limit and expire.",
                samplePayload: "Threshold: IteratorAgeMilliseconds > 30000 for 2 consecutive 1-minute periods"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 5,
        stepTitle: "Shard Management (Splitting & Merging) & KPL/KCL Internals",
        screenHeader: "Amazon Kinesis > Data streams > Manage shards & KPL/KCL",
        breadcrumbs: ["Amazon Kinesis", "Data streams", "Shard management & Producer/Consumer internals"],
        stepDescription: "Dynamically re-shard streams to bisect hot partitions or coalesce cold shards, configure Kinesis Producer Library (KPL) batch aggregation, and govern Kinesis Client Library (KCL) DynamoDB lease checkpointing.",
        infoAlert: {
          type: "info",
          title: "High-Throughput Partition Tuning & Client Protocols",
          content: "Shard splitting doubles throughput for congested hash key ranges, while shard merging cuts idle capacity costs. KPL aggregation packs up to 1,000 sub-records into single 1 MB units, and KCL uses distributed DynamoDB leases to coordinate multi-worker consumption without data loss."
        },
        sections: [
          {
            sectionTitle: "Dynamic shard topology modification",
            description: "Resolve hot shard throttles by splitting hash ranges or merge under-utilized shards to reduce hourly costs.",
            fields: [
              {
                id: "shard_operation_type",
                label: "Shard operation action",
                awsParam: "Kinesis.ShardAction",
                type: "radio",
                defaultValue: "Split shard",
                recommendedValue: "Split shard (Bisect hot shard hash range)",
                options: [
                  {
                    value: "Split shard",
                    label: "Split shard (Bisect hot shard hash range)",
                    recommended: true,
                    description: "Divides a congested shard into two child shards, doubling ingress capacity to 2 MB/s."
                  },
                  {
                    value: "Merge shards",
                    label: "Merge shards (Coalesce adjacent cold shards)",
                    recommended: false,
                    description: "Combines two adjacent under-utilized shards into one child shard to reduce baseline costs."
                  }
                ],
                whyOption: "When enhanced CloudWatch metrics reveal a single shard throwing WriteProvisionedThroughputExceeded (a hot shard), splitting that shard divides its 128-bit MD5 hash range in half, instantly restoring throughput.",
                alternatives: "Switching the entire stream to On-demand mode scales everything uniformly but costs ~50% more than precisely splitting targeted hot shards in Provisioned mode.",
                costPerfImpact: "Each shard split adds $0.015/hour; shard merging saves $0.015/hour per retired shard.",
                samplePayload: "aws kinesis split-shard --stream-name kinesis-telemetry-ingest-prod --shard-to-split shardId-000000000002 --new-starting-hash-key 170141183460469231731687303715884105728"
              },
              {
                id: "target_shard_id",
                label: "Target shard identifier",
                awsParam: "SplitShard.ShardToSplit",
                type: "text",
                defaultValue: "shardId-000000000002",
                recommendedValue: "shardId-000000000002",
                options: [],
                whyOption: "Specifies the exact active shard identified from CloudWatch shard-level metrics as having sustained ingress over 1 MB/s or 1,000 records/sec.",
                alternatives: "Splitting random shards fails to resolve the specific hot partition key congestion.",
                samplePayload: "shardId-000000000002"
              },
              {
                id: "new_starting_hash_key",
                label: "New starting hash key (Midpoint calculation)",
                awsParam: "SplitShard.NewStartingHashKey",
                type: "text",
                defaultValue: "170141183460469231731687303715884105728",
                recommendedValue: "170141183460469231731687303715884105728",
                options: [],
                whyOption: "Calculated as the exact mathematical midpoint between the parent shard's StartingHashKey and EndingHashKey: floor((Starting + Ending) / 2). Guarantees an even 50/50 division of the incoming MD5 hash key distribution.",
                alternatives: "Arbitrary hash keys create skewed child shards where one child immediately experiences hot shard throttles while the other sits empty.",
                samplePayload: "170141183460469231731687303715884105728"
              },
              {
                id: "parent_shard_drain_lifecycle",
                label: "Parent shard retirement policy",
                awsParam: "Kinesis.ParentShardDrainPolicy",
                type: "toggle",
                defaultValue: "Enabled",
                recommendedValue: "Enabled (Parent state set to CLOSED; consumers drain to EOF before child reading)",
                options: [],
                whyOption: "When a shard is split or merged, Kinesis sets the parent shard to CLOSED. Consumers MUST read parent records until receiving a null shard iterator before processing child shards to guarantee strict in-order message delivery.",
                alternatives: "Reading child shards concurrently with un-drained parents causes out-of-order data processing and race conditions in downstream stateful applications.",
                samplePayload: "{\"parentStatus\": \"CLOSED\", \"drainMandatory\": true}"
              }
            ]
          },
          {
            sectionTitle: "KPL high-density producer aggregation",
            description: "Pack small IoT or clickstream sub-records into dense 1 MB Kinesis records to slash PUT costs.",
            fields: [
              {
                id: "kpl_aggregation_enabled",
                label: "KPL record aggregation",
                awsParam: "KPL.Configuration.AggregationEnabled",
                type: "toggle",
                defaultValue: "true",
                recommendedValue: "true (Pack multiple sub-records per Kinesis PUT unit)",
                options: [],
                whyOption: "Massive cost saver: AWS charges per 25 KB PUT payload unit. If your events are 500 bytes, sending individual records wastes 98% of each billable unit. KPL aggregates up to 1,000 sub-records into a single 1 MB record, cutting ingestion costs by up to 90%.",
                alternatives: "Standard PutRecord API sends individual payloads, inflating API costs 10x-50x on small-payload pipelines.",
                costPerfImpact: "Reduces AWS Kinesis PUT payload unit charges by up to 90%.",
                samplePayload: "KinesisProducerConfiguration config = new KinesisProducerConfiguration().setAggregationEnabled(true);"
              },
              {
                id: "kpl_record_max_buffered_time",
                label: "Maximum buffered time (RecordMaxBufferedTime)",
                awsParam: "KPL.Configuration.RecordMaxBufferedTime",
                type: "number",
                defaultValue: "100 ms",
                recommendedValue: "100 ms (Balances sub-second latency with high batch density)",
                options: [],
                whyOption: "Controls maximum dwell time in the local producer buffer before flushing to Kinesis. 100 ms provides ideal micro-batching density while keeping streaming latency well under 250 milliseconds end-to-end.",
                alternatives: "Setting to 0 ms disables batching benefits; setting to >2000 ms introduces unacceptable lag for real-time alerting.",
                samplePayload: "config.setRecordMaxBufferedTime(100);"
              }
            ]
          },
          {
            sectionTitle: "KCL consumer coordination & checkpoint governance",
            description: "Govern distributed worker shard leasing and checkpoint persistence via Amazon DynamoDB.",
            fields: [
              {
                id: "kcl_lease_table_name",
                label: "DynamoDB lease coordination table name",
                awsParam: "KCL.Configs.TableName",
                type: "text",
                defaultValue: "kcl-telemetry-consumer-leases",
                recommendedValue: "kcl-telemetry-consumer-leases",
                options: [],
                whyOption: "KCL automatically provisions a dedicated DynamoDB table to track worker heartbeats, shard leases, and checkpoint sequence numbers across autoscaling worker fleets (e.g. ECS/EKS pods), preventing duplicate consumption.",
                alternatives: "Building custom lease management in Redis or ZooKeeper introduces external infrastructure failure domains.",
                samplePayload: "kcl-telemetry-consumer-leases"
              },
              {
                id: "kcl_checkpoint_interval_seconds",
                label: "Checkpoint commit interval",
                awsParam: "KCL.Configs.CheckpointIntervalSeconds",
                type: "number",
                defaultValue: "30 seconds",
                recommendedValue: "30 seconds (or 1,000 processed records)",
                options: [],
                whyOption: "Persists consumer sequence numbers to DynamoDB every 30 seconds. If an EC2 or EKS consumer pod crashes, the replacement worker resumes reading from the checkpoint, limiting duplicate reprocessing window to at most 30 seconds.",
                alternatives: "Checkpointing on every single record saturates DynamoDB write capacity with thousands of WCU/sec; checkpointing once an hour causes massive duplicate reprocessing on worker restarts.",
                costPerfImpact: "Keeps DynamoDB lease table WCU consumption under 5 WCU, costing <$3.00/month.",
                samplePayload: "checkpointer.checkpoint();"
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
