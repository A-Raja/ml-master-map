/**
 * AWS Data Engineering Console Walkthrough: Amazon MSK (Managed Streaming for Apache Kafka)
 * Covers Provisioned vs Serverless, 3-AZ broker distribution, IAM authentication, EBS storage auto-scaling, tiered storage to S3, and MSK Connect.
 */
(function () {
  'use strict';

  const serviceData = {
    id: "msk",
    title: "Amazon MSK",
    fullTitle: "Amazon Managed Streaming for Apache Kafka (MSK)",
    category: "Streaming & Ingestion",
    categoryId: "streaming",
    icon: "msk-icon",
    summary: "Fully managed Apache Kafka service with enterprise security, multi-AZ broker distribution, automated EBS storage auto-scaling, tiered storage to Amazon S3, and serverless MSK Connect integration.",
    consolePath: "Amazon MSK > Clusters > Create cluster",
    steps: [
      {
        stepNumber: 1,
        stepTitle: "Cluster Type & Broker Architecture",
        screenHeader: "Amazon MSK > Clusters > Create cluster",
        breadcrumbs: ["Amazon MSK", "Clusters", "Create cluster"],
        stepDescription: "Configure creation methodology, Kafka broker instance sizing, and high-availability multi-AZ deployment.",
        infoAlert: {
          type: "info",
          title: "MSK Provisioned vs Serverless",
          content: "MSK Serverless is convenient for lightweight or variable workloads, but enterprise data engineering pipelines requiring tiered storage to S3, custom Kafka plugins, predictable partition throughput (>200 MB/s), and fine-tuned broker memory require Provisioned clusters."
        },
        sections: [
          {
            sectionTitle: "Cluster creation method",
            description: "Select Provisioned or Serverless architecture.",
            fields: [
              {
                id: "cluster_creation_method",
                label: "Cluster creation method",
                awsParam: "ClusterCreationMethod",
                type: "radio",
                recommendedValue: "Custom create",
                options: [
                  {
                    value: "Custom create",
                    label: "Custom create (recommended for production)",
                    recommended: true,
                    description: "Enables granular VPC subnets, IAM SASL authentication, CMK encryption, and storage auto-scaling."
                  },
                  {
                    value: "Quick create",
                    label: "Quick create",
                    recommended: false,
                    description: "Deploys with defaults unsuitable for production (unauthenticated plaintext access, single-AZ)."
                  }
                ],
                whyOption: "Quick create uses default settings that are insecure and unsuitable for production DE (e.g. unauthenticated plaintext access, single-AZ, non-CMK encryption). Custom create is mandatory for enterprise security and VPC governance.",
                alternatives: "Quick create creates unauthenticated clusters that fail security and compliance audits.",
                samplePayload: null
              },
              {
                id: "cluster_type",
                label: "Cluster type",
                awsParam: "ClusterType",
                type: "radio",
                recommendedValue: "Provisioned",
                options: [
                  {
                    value: "Provisioned",
                    label: "Provisioned (recommended for enterprise throughput)",
                    recommended: true,
                    description: "Dedicated EC2 brokers with full Kafka configuration control, tiered storage, and Graviton instance types."
                  },
                  {
                    value: "Serverless",
                    label: "Serverless",
                    recommended: false,
                    description: "Simplified management but has partition caps and lacks tiered storage support."
                  }
                ],
                whyOption: "Provides custom broker sizing, tiered storage, and custom Kafka configurations. Provisioned clusters support heavy partition loads (>200 MB/s), custom Kafka Connect plugins, and direct broker RAM tuning.",
                alternatives: "Serverless simplifies ops but has partition and throughput caps for high-volume pipelines, and does not support S3 tiered storage.",
                samplePayload: null,
                costPerfImpact: "Provisioned brokers give predictable hourly pricing and support Reserved Instance savings up to 45%."
              },
              {
                id: "cluster_name",
                label: "Cluster name",
                awsParam: "ClusterName",
                type: "text",
                recommendedValue: "msk-core-pipeline-prod",
                options: [],
                whyOption: "Designates cluster role and environment for IAM topic authorization policies and CloudWatch metrics.",
                alternatives: "Ambiguous cluster names make IAM access policies hard to manage across accounts.",
                samplePayload: "msk-core-pipeline-prod"
              },
              {
                id: "kafka_version",
                label: "Apache Kafka version",
                awsParam: "KafkaVersion",
                type: "select",
                recommendedValue: "3.6.0",
                options: [
                  {
                    value: "3.6.0",
                    label: "3.6.0 (recommended)",
                    recommended: true,
                    description: "Features KRaft metadata improvements, default producer idempotence, and memory optimizations."
                  },
                  {
                    value: "2.8.1",
                    label: "2.8.1 (legacy)",
                    recommended: false,
                    description: "Older release lacking tiered storage and modern producer stability."
                  }
                ],
                whyOption: "Kafka 3.x includes KRaft metadata optimizations, superior producer idempotence defaults, and memory efficiency improvements.",
                alternatives: "Running older 2.x releases misses tiered storage capabilities and critical security patches.",
                samplePayload: "3.6.0"
              },
              {
                id: "broker_type",
                label: "Broker instance type",
                awsParam: "BrokerNodeGroupInfo.InstanceType",
                type: "select",
                recommendedValue: "kafka.m5.xlarge",
                options: [
                  {
                    value: "kafka.m5.xlarge",
                    label: "kafka.m5.xlarge (4 vCPU, 16 GB RAM)",
                    recommended: true,
                    description: "Balanced compute and memory for high-throughput write IOPS and network buffering."
                  },
                  {
                    value: "kafka.m5.large",
                    label: "kafka.m5.large (2 vCPU, 8 GB RAM)",
                    recommended: false,
                    description: "Baseline production broker for smaller partition counts."
                  },
                  {
                    value: "kafka.t3.small",
                    label: "kafka.t3.small (Burstable)",
                    recommended: false,
                    description: "Severely throttles CPU credits; anti-pattern for production."
                  }
                ],
                whyOption: "Provides 4 vCPUs and 16GB RAM for high write IOPS and network bandwidth. Ample memory provides large OS page caches, allowing Kafka to serve consumer reads directly from RAM without disk I/O.",
                alternatives: "kafka.t3.small lacks dedicated network throughput and suffers CPU credit exhaustion, causing brokers to disconnect and desynchronize replicas.",
                samplePayload: "kafka.m5.xlarge"
              },
              {
                id: "number_of_azs",
                label: "Number of Availability Zones",
                awsParam: "BrokerNodeGroupInfo.ClientSubnets",
                type: "radio",
                recommendedValue: "3 AZs",
                options: [
                  {
                    value: "3 AZs",
                    label: "3 AZs (recommended for high availability)",
                    recommended: true,
                    description: "Enables replication factor of 3 with min.insync.replicas=2 for zero-data-loss durability."
                  },
                  {
                    value: "2 AZs",
                    label: "2 AZs",
                    recommended: false,
                    description: "Lower fault tolerance; an AZ outage risks partition write halts."
                  }
                ],
                whyOption: "3 AZs allows setting topic replication factor to 3 and min.insync.replicas to 2. If an entire AWS AZ goes offline, the Kafka cluster continues servicing read and write traffic without data loss or downtime.",
                alternatives: "2-AZ deployments cannot survive an AZ outage if one broker is in maintenance, risking partition offline errors.",
                samplePayload: "3 AZs"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 2,
        stepTitle: "Security & Client Authentication",
        screenHeader: "Amazon MSK > Clusters > Security configuration",
        breadcrumbs: ["Amazon MSK", "Clusters", "Create cluster", "Security"],
        stepDescription: "Configure transit encryption, VPC security groups, and IAM role-based client authentication.",
        infoAlert: {
          type: "info",
          title: "IAM Role-Based Kafka Authentication",
          content: "AWS MSK IAM authentication allows producers and consumers to authenticate using short-lived AWS STS tokens and IAM policies, completely eliminating static Kafka credentials, password rotation overhead, and secret leakage."
        },
        sections: [
          {
            sectionTitle: "Authentication methods",
            description: "Control access to Kafka topics without plaintext credentials.",
            fields: [
              {
                id: "auth_method",
                label: "Access control methods",
                awsParam: "ClientAuthentication.Sasl.Iam.Enabled",
                type: "checkbox",
                recommendedValue: "IAM role-based authentication",
                options: [
                  {
                    value: "IAM role-based authentication",
                    label: "IAM role-based authentication (recommended)",
                    recommended: true,
                    description: "Producers/consumers authenticate via AWS IAM credentials on port 9098."
                  },
                  {
                    value: "SASL/SCRAM",
                    label: "SASL/SCRAM (Username/Password via Secrets Manager)",
                    recommended: false,
                    description: "Standard Kafka SCRAM authentication using AWS Secrets Manager."
                  },
                  {
                    value: "Mutual TLS (mTLS)",
                    label: "Mutual TLS (mTLS) with AWS Private CA",
                    recommended: false,
                    description: "X.509 client certificate authentication."
                  },
                  {
                    value: "Unauthenticated",
                    label: "Unauthenticated access",
                    recommended: false,
                    description: "Allows any connection without credentials; severe security risk."
                  }
                ],
                whyOption: "Eliminates credentials management using short-lived AWS STS tokens and IAM policies. Producers and consumers authenticate via the aws-msk-iam-auth library, supporting fine-grained IAM action policies for specific topic ARNs.",
                alternatives: "Unauthenticated access exposes streaming data to unauthorized network interceptors; static passwords require complex rotation management.",
                samplePayload: "{\n  \"Version\": \"2012-10-17\",\n  \"Statement\": [\n    {\n      \"Effect\": \"Allow\",\n      \"Action\": [\n        \"kafka-cluster:Connect\",\n        \"kafka-cluster:DescribeCluster\"\n      ],\n      \"Resource\": \"arn:aws:kafka:us-east-1:123456789012:cluster/msk-core-pipeline-prod/*\"\n    },\n    {\n      \"Effect\": \"Allow\",\n      \"Action\": [\n        \"kafka-cluster:WriteData\",\n        \"kafka-cluster:DescribeTopic\"\n      ],\n      \"Resource\": \"arn:aws:kafka:us-east-1:123456789012:topic/msk-core-pipeline-prod/*/telemetry-*\"\n    }\n  ]\n}"
              },
              {
                id: "encryption_in_transit",
                label: "Encryption in transit",
                awsParam: "EncryptionInfo.EncryptionInTransit.ClientBroker",
                type: "radio",
                recommendedValue: "TLS only (Client-to-broker & Broker-to-broker)",
                options: [
                  {
                    value: "TLS only (Client-to-broker & Broker-to-broker)",
                    label: "TLS only (Client-to-broker & Broker-to-broker)",
                    recommended: true,
                    description: "Enforces TLS 1.3 encryption across all client and inter-broker connections."
                  },
                  {
                    value: "Plaintext and TLS",
                    label: "Plaintext and TLS",
                    recommended: false,
                    description: "Allows unencrypted traffic on port 9092; compliance violation."
                  }
                ],
                whyOption: "Rejects unencrypted plaintext connections across all network boundaries, enforcing strict in-flight cryptographic protection required by financial and enterprise data regulations.",
                alternatives: "Allowing plaintext opens network traffic to packet sniffing and violates PCI-DSS/HIPAA standards.",
                samplePayload: null
              },
              {
                id: "kms_encryption",
                label: "Data encryption at rest",
                awsParam: "EncryptionInfo.EncryptionAtRest.DataVolumeKMSKeyId",
                type: "text",
                recommendedValue: "arn:aws:kms:us-east-1:123456789012:key/msk-cluster-key",
                options: [],
                whyOption: "Customer Managed Keys (CMKs) allow controlling key rotation and revocation schedules, ensuring broker EBS volumes are protected by organization-managed cryptography.",
                alternatives: "Default AWS managed key (aws/kafka) cannot be managed with custom key policies or cross-account access rules.",
                samplePayload: "arn:aws:kms:us-east-1:123456789012:key/msk-cluster-key"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 3,
        stepTitle: "Broker Storage & Tiered Storage to S3",
        screenHeader: "Amazon MSK > Clusters > Storage settings",
        breadcrumbs: ["Amazon MSK", "Clusters", "Storage configuration"],
        stepDescription: "Configure high-performance EBS GP3 storage, automated volume expansion, and remote tiering to Amazon S3.",
        sections: [
          {
            sectionTitle: "Storage scaling & tiering",
            description: "Manage local broker disk sizing and remote cold log tiering.",
            fields: [
              {
                id: "storage_per_broker",
                label: "Storage per broker (GiB)",
                awsParam: "BrokerNodeGroupInfo.StorageInfo.EbsStorageInfo.VolumeSize",
                type: "number",
                recommendedValue: "1,000 GiB (EBS GP3)",
                options: [],
                whyOption: "GP3 volumes deliver 3,000 baseline IOPS and 125 MB/s throughput independently of storage capacity. 1,000 GiB provides ample local space to store active hot log segments.",
                alternatives: "Legacy GP2 volumes tie IOPS to volume size, forcing you to over-provision disk space simply to gain disk throughput.",
                samplePayload: "1000"
              },
              {
                id: "auto_storage_expansion",
                label: "Automatic broker storage scaling",
                awsParam: "StorageModeDetails.AutoScaling",
                type: "toggle",
                recommendedValue: "Enabled (Target 85%, Max 4,000 GiB)",
                options: [],
                whyOption: "Prevents catastrophic cluster outages: If topic partitions spike and local disk reaches 100%, Kafka brokers stop accepting writes and enter an unrecoverable offline state. Automatic scaling expands EBS volumes dynamically with zero downtime when disk usage hits 85%.",
                alternatives: "Static storage without auto-expansion leads to production outages when sudden traffic bursts fill broker disks unexpectedly.",
                samplePayload: null,
                costPerfImpact: "Eliminates the catastrophic downtime and manual recovery engineering hours caused by full broker disks."
              },
              {
                id: "tiered_storage",
                label: "Tiered storage",
                awsParam: "StorageMode",
                type: "toggle",
                recommendedValue: "Enabled (Remote tiering to Amazon S3)",
                options: [],
                whyOption: "Game-changing cost optimization: Automatically offloads older, cold log segments from expensive local EBS volumes to low-cost Amazon S3 storage while keeping data seamlessly readable by consumers via standard Kafka offsets. Enables virtually infinite topic retention at S3 pricing.",
                alternatives: "Keeping months of data on expensive local EBS volumes inflates storage costs by 5x-10x.",
                samplePayload: null,
                costPerfImpact: "S3 storage costs ~$0.023/GB compared to EBS GP3 at ~$0.08/GB (cutting long-term retention costs by over 70%)."
              }
            ]
          }
        ]
      },
      {
        stepNumber: 4,
        stepTitle: "MSK Connect & Kafka Connect Sinks",
        screenHeader: "Amazon MSK > MSK Connect > Create connector",
        breadcrumbs: ["Amazon MSK", "MSK Connect", "Create connector"],
        stepDescription: "Deploy fully managed serverless Kafka Connect connectors to stream topic records directly into downstream data lakes.",
        sections: [
          {
            sectionTitle: "Managed connector deployment",
            description: "Configure autoscaled Micro-Worker Compute Units and S3 sink plugins.",
            fields: [
              {
                id: "connector_capacity",
                label: "Capacity mode",
                awsParam: "Capacity.AutoScaling",
                type: "radio",
                recommendedValue: "Autoscaled (Min: 2, Max: 8 MCU)",
                options: [
                  {
                    value: "Autoscaled (Min: 2, Max: 8 MCU)",
                    label: "Autoscaled (Min: 2, Max: 8 MCU)",
                    recommended: true,
                    description: "Dynamically scales worker units (1 MCU = 1 vCPU, 4 GB RAM) based on CPU utilization."
                  },
                  {
                    value: "Provisioned",
                    label: "Provisioned",
                    recommended: false,
                    description: "Fixed number of worker units regardless of ingestion traffic."
                  }
                ],
                whyOption: "Autoscaling scales MCU compute units dynamically based on CPU utilization (scales up when CPU > 70%, scales down when CPU < 30%). Handles unexpected ingestion spikes without overpaying during off-peak hours.",
                alternatives: "Provisioned MCU capacity either under-provisions during traffic surges or wastes budget running idle compute at night.",
                samplePayload: null
              },
              {
                id: "custom_plugin",
                label: "Custom plugin configuration",
                awsParam: "Plugins[0].CustomPlugin",
                type: "code",
                recommendedValue: "s3-sink-telemetry-connector (Confluent S3 Sink)",
                options: [],
                whyOption: "Points to an S3 ZIP archive containing the connector JAR. Automatically flushes micro-batches into partitioned Parquet files directly in the data lake.",
                alternatives: "Running self-managed Kafka Connect on EC2 requires managing patching, auto-scaling groups, and JVM monitoring manually.",
                samplePayload: "connector.class=io.confluent.connect.s3.S3SinkConnector\ntasks.max=6\ntopics=telemetry-events-prod\ns3.region=us-east-1\ns3.bucket.name=company-de-lake-prod-us-east-1\ntopics.dir=bronze/kafka_raw\nflush.size=10000\nrotate.interval.ms=300000\nstorage.class=io.confluent.connect.s3.storage.S3Storage\nformat.class=io.confluent.connect.s3.format.parquet.ParquetFormat\npartitioner.class=io.confluent.connect.storage.partitioner.TimeBasedPartitioner\npath.format='year'=YYYY/'month'=MM/'day'=dd/'hour'=HH\ntimezone=UTC"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 5,
        stepTitle: "Monitoring & Logging",
        screenHeader: "Amazon MSK > Clusters > Monitoring",
        breadcrumbs: ["Amazon MSK", "Clusters", "Monitoring settings"],
        stepDescription: "Configure granular topic-level telemetry and broker log shipping to CloudWatch.",
        sections: [
          {
            sectionTitle: "Enhanced monitoring & logs",
            description: "Configure CloudWatch metrics and broker state change logging.",
            fields: [
              {
                id: "monitoring_level",
                label: "Monitoring level",
                awsParam: "EnhancedMonitoring",
                type: "radio",
                recommendedValue: "Enhanced monitoring per broker and per topic",
                options: [
                  {
                    value: "Enhanced monitoring per broker and per topic",
                    label: "PER_TOPIC_PER_BROKER (recommended)",
                    recommended: true,
                    description: "Emits BytesInPerSec, BytesOutPerSec, and UnderReplicatedPartitions at the topic partition level."
                  },
                  {
                    value: "PER_BROKER",
                    label: "PER_BROKER",
                    recommended: false,
                    description: "Emits broker-aggregate metrics only."
                  },
                  {
                    value: "DEFAULT",
                    label: "DEFAULT",
                    recommended: false,
                    description: "Basic cluster-level metrics."
                  }
                ],
                whyOption: "PER_TOPIC_PER_BROKER emits BytesInPerSec, BytesOutPerSec, and UnderReplicatedPartitions per individual topic partition. Critical for detecting partition bottlenecks and noisy-neighbor topics before they trigger broker-wide degradation.",
                alternatives: "DEFAULT monitoring hides partition-level skew; an un-replicated or hot partition will remain invisible until data is lost.",
                samplePayload: "PER_TOPIC_PER_BROKER"
              },
              {
                id: "broker_log_delivery",
                label: "Broker log delivery",
                awsParam: "LoggingInfo.BrokerLogs.CloudWatchLogs.Enabled",
                type: "toggle",
                recommendedValue: "Deliver to Amazon CloudWatch Logs (/aws/msk/core-pipeline-prod)",
                options: [],
                whyOption: "Routes Kafka server.log, state-change.log, and controller.log into CloudWatch Logs for instant log search, query insights, and automated metric extraction.",
                alternatives: "Without centralized broker log delivery, debugging broker disconnections or leader re-elections requires opening AWS support tickets.",
                samplePayload: "/aws/msk/core-pipeline-prod"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 6,
        stepTitle: "MSK Replicator & Broker Storage Auto-Expansion",
        screenHeader: "Amazon MSK > Replicators & Storage > Cross-Region Replication & Dynamic Expansion",
        breadcrumbs: ["Amazon MSK", "Replicators & Storage Operations", "Create replicator & Auto-expansion"],
        stepDescription: "Configure MSK Replicator for active-active or active-passive cross-region Kafka streaming with automated consumer offset synchronization, and establish non-disruptive EBS storage auto-expansion policies.",
        infoAlert: {
          type: "info",
          title: "Disaster Recovery Resilience & Disk Saturation Mitigation",
          content: "MSK Replicator delivers managed cross-region Kafka replication with automated topic schema and consumer group offset replication for seamless multi-region failover. Dynamic broker storage expansion automatically adds EBS GP3 capacity before broker disks fill up, preventing fatal cluster offline crashes."
        },
        sections: [
          {
            sectionTitle: "MSK Replicator configuration",
            description: "Replicate streaming topics, consumer offsets, and topic configurations across AWS regions.",
            fields: [
              {
                id: "replicator_name",
                label: "Replicator name",
                awsParam: "CreateReplicator.ReplicatorName",
                type: "text",
                defaultValue: "msk-dr-cross-region-replicator",
                recommendedValue: "msk-dr-cross-region-replicator",
                options: [],
                whyOption: "Identifies the fully managed Kafka replication engine provisioned across source and target clusters, appearing in CloudWatch metrics for latency and replication lag tracking.",
                alternatives: "Running self-hosted MirrorMaker 2 (MM2) on EC2 or ECS requires managing JVM instances, tuning worker heap memory, and patching open-source connectors.",
                costPerfImpact: "Replicator costs $0.10 per Replicator-hour plus standard cross-region data transfer fees ($0.02/GB); eliminates MM2 server maintenance.",
                samplePayload: "msk-dr-cross-region-replicator"
              },
              {
                id: "target_cluster_arn",
                label: "Target MSK cluster ARN (DR Region)",
                awsParam: "KafkaClusterSummary.KafkaClusterArn",
                type: "text",
                defaultValue: "arn:aws:kafka:us-west-2:123456789012:cluster/msk-core-pipeline-dr/87654321-4321-4321-4321-876543210987",
                recommendedValue: "arn:aws:kafka:us-west-2:123456789012:cluster/msk-core-pipeline-dr/87654321-4321-4321-4321-876543210987",
                options: [],
                whyOption: "Designates the destination MSK cluster in the secondary AWS disaster recovery region (e.g. us-west-2) to receive replicated partition records.",
                alternatives: "Targeting a cluster in the same AZ provides no protection against regional AWS outages.",
                samplePayload: "arn:aws:kafka:us-west-2:123456789012:cluster/msk-core-pipeline-dr/87654321-4321-4321-4321-876543210987"
              },
              {
                id: "replicated_topics_pattern",
                label: "Topic replication regex pattern",
                awsParam: "TopicReplication.TopicsToReplicate",
                type: "text",
                defaultValue: "telemetry-.*,orders-.*",
                recommendedValue: "telemetry-.*,orders-.*,payments-.*",
                options: [],
                whyOption: "POSIX regex filtering: ensures critical transactional and telemetry topics are continuously replicated while excluding transient testing or dead-letter topics to conserve cross-region bandwidth.",
                alternatives: "Replicating '.*' indiscriminately copies test topics, debug logs, and local test partitions, doubling cross-region bandwidth egress costs.",
                samplePayload: "telemetry-.*,orders-.*,payments-.*"
              },
              {
                id: "consumer_offset_sync",
                label: "Synchronize consumer group offsets",
                awsParam: "ConsumerGroupReplication.SynchroniseConsumerGroupOffsets",
                type: "toggle",
                defaultValue: "true",
                recommendedValue: "true (Enables seamless failover and failback without duplicate reprocessing)",
                options: [],
                whyOption: "Crucial DR capability: Translates and commits committed consumer offsets to target cluster consumer groups. When applications fail over to us-west-2, consumers resume from the exact message sequence rather than re-reading from the beginning of time.",
                alternatives: "Without offset sync, failover consumers start from either earliest offset (causing massive duplicate processing) or latest offset (causing data loss).",
                samplePayload: "{\"syncOffsets\": true, \"syncIntervalMs\": 10000}"
              }
            ]
          },
          {
            sectionTitle: "EBS volume dynamic auto-expansion policies",
            description: "Automatically increase broker disk capacity on-the-fly before storage exhaustion halts cluster writes.",
            fields: [
              {
                id: "auto_expansion_enabled",
                label: "Broker storage auto-expansion",
                awsParam: "StorageInfo.EbsStorageInfo.ProvisionedStorageAutoScaling.Enabled",
                type: "toggle",
                defaultValue: "true",
                recommendedValue: "true (Managed dynamic volume expansion)",
                options: [],
                whyOption: "Prevents fatal cluster offline halts: When a broker's local EBS volume reaches 100% capacity, Kafka stops accepting write requests, partitions go offline, and recovering requires painful manual intervention. Auto-expansion automatically adds disk space online with zero cluster downtime.",
                alternatives: "Static storage requires constant manual monitoring and emergency manual volume resize operations during off-hours.",
                costPerfImpact: "Eliminates production cluster outages and SLA breach penalties.",
                samplePayload: "{\"autoScalingEnabled\": true}"
              },
              {
                id: "storage_trigger_threshold",
                label: "Auto-expansion trigger threshold (%)",
                awsParam: "AutoScaling.TargetTrackingScalingPolicyConfiguration.TargetValue",
                type: "number",
                defaultValue: "85%",
                recommendedValue: "85% disk utilization",
                options: [],
                whyOption: "85% provides sufficient buffer headroom for EBS volume expansion to complete (which can take 15-30 minutes for large volumes) before streaming traffic can fill the remaining 15% disk space.",
                alternatives: "Triggering at 95% is too late on high-velocity streaming clusters; disks will hit 100% full before AWS EBS volume modification completes.",
                samplePayload: "85"
              },
              {
                id: "maximum_storage_per_broker",
                label: "Maximum storage cap per broker (GiB)",
                awsParam: "StorageInfo.EbsStorageInfo.ProvisionedStorageAutoScaling.MaximumStorage",
                type: "number",
                defaultValue: "8,000 GiB",
                recommendedValue: "8,000 GiB (EBS GP3)",
                options: [],
                whyOption: "Establishes a firm financial ceiling to prevent accidental runaway data loops from expanding EBS volumes to the 16,384 GiB AWS hard limit on every broker, protecting the organizational budget.",
                alternatives: "Leaving maximum storage unbounded allows bugs in producer log generation to inflate monthly EBS billing by thousands of dollars.",
                costPerfImpact: "EBS GP3 costs $0.08 per GB-month; an 8,000 GiB broker cap limits max storage spend to $640/broker-month.",
                samplePayload: "8000"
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
