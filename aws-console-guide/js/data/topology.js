/**
 * AWS Data Engineering Architecture Topology Graph Dataset
 * Visual and structural data model representing the 15-Service Modern Data Lakehouse.
 *
 * Interconnects:
 * - Ingestion: DMS, DataSync, Kinesis Streams, MSK
 * - Buffer & Delivery: Kinesis Firehose
 * - Core Storage & Governance: Amazon S3, AWS Lake Formation
 * - Catalog & ETL Processing: AWS Glue (Catalog, Crawlers, Jobs), Amazon EMR
 * - Serving & Analytics: Amazon Athena, Amazon Redshift
 * - Orchestration & Micro-ETL: AWS Step Functions, AWS Lambda
 * - Foundational Security & Networking: AWS IAM, AWS KMS, VPC Endpoints & PrivateLink
 */

(function () {
  'use strict';

  const topologyData = {
    title: "Modern AWS Data Platform Architecture Topology",
    description: "End-to-end data platform flow connecting real-time ingestion, lakehouse storage, automated cataloging, distributed processing, analytical serving, and foundational security.",
    
    // Lifecycle Filter Phases (for UI tabs)
    phases: [
      { id: "all", name: "Full Architecture", description: "All 15 integrated services across the modern AWS data platform." },
      { id: "ingestion", name: "Streaming & Ingestion", description: "Real-time CDC, hybrid file transfers, and Kafka event streaming." },
      { id: "storage", name: "Lakehouse Storage", description: "Centralized object lake storage, partitioning, and Lake Formation security." },
      { id: "etl", name: "Catalog & Processing", description: "Unified metadata cataloging and distributed PySpark / Ray ETL execution." },
      { id: "analytics", name: "Serving & Analytics", description: "Serverless ad-hoc SQL lake exploration and cloud data warehousing." },
      { id: "security", name: "Security & Orchestration", description: "Serverless DAG orchestration, envelope encryption, IAM roles, and private VPC networking." }
    ],

    // Sequential Pipeline Stage Columns (rendered in TopologyMap UI)
    stages: [
      {
        id: "stage_ingestion",
        name: "1. Ingestion Sources & CDC",
        phase: "ingestion",
        services: ["dms", "datasync", "kinesis_streams", "msk"],
        description: "Continuous database CDC, on-premises storage sync, and high-throughput event streaming."
      },
      {
        id: "stage_buffer",
        name: "2. Streaming Buffer & Delivery",
        phase: "ingestion",
        services: ["kinesis_firehose"],
        description: "Zero-ops buffering, micro-batch Parquet transformation, and automated S3 delivery."
      },
      {
        id: "stage_storage",
        name: "3. Lakehouse Storage & Governance",
        phase: "storage",
        services: ["s3", "lakeformation"],
        description: "Centralized object storage lakehouse with fine-grained column/cell Lake Formation governance."
      },
      {
        id: "stage_etl",
        name: "4. Catalog & Processing",
        phase: "etl",
        services: ["glue", "emr"],
        description: "Central Glue Data Catalog, automated crawlers, and large-scale Spark / Trino execution."
      },
      {
        id: "stage_serving",
        name: "5. Serving & Cloud Warehouse",
        phase: "analytics",
        services: ["athena", "redshift"],
        description: "Serverless Presto/Trino SQL lake queries and petabyte-scale cloud data warehousing."
      }
    ],

    // Foundational Security & Orchestration Layer (underlay grid)
    foundationalSecurity: [
      { id: "iam", name: "AWS IAM", role: "Service Principals & Least-Privilege Policies", category: "security" },
      { id: "kms", name: "AWS KMS", role: "Symmetric Envelope Encryption & Key Policy", category: "security" },
      { id: "vpc_endpoints", name: "VPC Endpoints", role: "$0 S3 Gateway + PrivateLink ENIs", category: "security" },
      { id: "lambda", name: "AWS Lambda", role: "Micro-ETL, Event Triggers & Catalog Sync", category: "security" },
      { id: "stepfunctions", name: "AWS Step Functions", role: "DAG Orchestration, Retries & Distributed Map", category: "security" }
    ],

    // Graph Nodes
    nodes: [
      { id: "dms", name: "AWS DMS", tier: "ingestion", role: "CDC from On-Premises RDBMS", summary: "Multi-AZ continuous CDC replication to S3 lake" },
      { id: "datasync", name: "AWS DataSync", tier: "ingestion", role: "Hybrid Storage Transfer", summary: "PrivateLink agent transferring NFS/SMB to S3" },
      { id: "kinesis_streams", name: "Amazon Kinesis Data Streams", tier: "ingestion", role: "Real-Time Event Streams", summary: "Sub-second streaming ingestion with on-demand scaling" },
      { id: "msk", name: "Amazon MSK", tier: "ingestion", role: "Managed Apache Kafka", summary: "Enterprise Kafka clusters with IAM authentication" },
      { id: "kinesis_firehose", name: "Amazon Data Firehose", tier: "buffer", role: "Streaming Delivery Buffer", summary: "128MB / 300s buffer converting to Apache Parquet" },
      { id: "s3", name: "Amazon S3", tier: "storage", role: "Object Storage Lakehouse", summary: "Bronze/Silver/Gold partitioned data lake with SSE-KMS" },
      { id: "lakeformation", name: "AWS Lake Formation", tier: "storage", role: "Granular Data Governance", summary: "LF-Tags and column/cell level security policies" },
      { id: "glue", name: "AWS Glue", tier: "etl", role: "Catalog & Serverless Spark", summary: "Central schema catalog, crawlers, and Spark jobs" },
      { id: "emr", name: "Amazon EMR", tier: "etl", role: "Big Data Compute Fleets", summary: "EC2 Graviton Spot fleets running Spark and Iceberg" },
      { id: "athena", name: "Amazon Athena", tier: "analytics", role: "Serverless SQL Lake Query", summary: "Trino engine v3 querying S3 Parquet tables directly" },
      { id: "redshift", name: "Amazon Redshift", tier: "analytics", role: "Cloud Data Warehouse", summary: "RA3 managed storage and Redshift Spectrum lake queries" },
      { id: "stepfunctions", name: "AWS Step Functions", tier: "orchestration", role: "Pipeline DAG Orchestration", summary: "Visual state machine coordinating Glue, Athena, and SNS" },
      { id: "lambda", name: "AWS Lambda", tier: "orchestration", role: "Serverless Micro-ETL", summary: "Event-driven file validation, /tmp buffering, and awswrangler" },
      { id: "iam", name: "AWS IAM", tier: "security", role: "Identity & Trust Perimeter", summary: "Service principals, customer managed policies, and condition keys" },
      { id: "kms", name: "AWS KMS", tier: "security", role: "Envelope Key Management", summary: "Customer managed symmetric keys with annual rotation" },
      { id: "vpc_endpoints", name: "VPC Endpoints & PrivateLink", tier: "security", role: "Private Network Backbone", summary: "$0/GB S3 Gateway routes and Interface PrivateLink ENIs" }
    ],

    // Graph Edges / Connections
    connections: [
      { from: "dms", to: "s3", label: "CDC Records", protocol: "S3 API", description: "DMS target endpoint writes continuous Change Data Capture parquet records to raw lake." },
      { from: "datasync", to: "s3", label: "Bulk Files", protocol: "S3 API", description: "DataSync task synchronizes on-prem NFS/SMB directory trees to raw S3 data lake." },
      { from: "kinesis_streams", to: "kinesis_firehose", label: "Streaming Records", protocol: "Direct Ingestion", description: "Firehose consumes directly from Kinesis Data Streams without custom consumer code." },
      { from: "kinesis_firehose", to: "s3", label: "Snappy Parquet", protocol: "S3 API", description: "Firehose converts streaming JSON to Snappy Parquet and writes buffered chunks to S3." },
      { from: "s3", to: "lakeformation", label: "Permissions & Registration", protocol: "Lake Formation API", description: "S3 bucket locations are registered as Lake Formation managed lake paths." },
      { from: "s3", to: "glue", label: "Crawlers & Schema Catalog", protocol: "Glue Catalog API", description: "Glue Crawlers infer schema from S3 and populate Glue Data Catalog tables." },
      { from: "glue", to: "emr", label: "Shared Catalog Metadata", protocol: "Hive Metastore API", description: "EMR Spark and Presto clusters reference AWS Glue Data Catalog as external metastore." },
      { from: "s3", to: "athena", label: "Serverless SQL Queries", protocol: "Athena Engine v3", description: "Athena queries partitioned Parquet tables in S3 directly using Glue Catalog metadata." },
      { from: "s3", to: "redshift", label: "Spectrum & COPY Commands", protocol: "Redshift Spectrum", description: "Redshift queries external S3 lakehouse tables without loading via Spectrum." },
      { from: "stepfunctions", to: "glue", label: "StartJobRun.sync", protocol: "Step Functions Task", description: "Step Functions triggers Glue ETL jobs synchronously and captures execution status." },
      { from: "stepfunctions", to: "lambda", label: "Micro-ETL Trigger", protocol: "Lambda Invoke", description: "Step Functions invokes Lambda for pre-processing, partition registration, or alert routing." },
      { from: "iam", to: "glue", label: "Service Trust & Least Privilege", protocol: "STS AssumeRole", description: "Glue assumes de-glue-etl-role granting scoped S3, KMS, and Catalog permissions." },
      { from: "kms", to: "s3", label: "Envelope Encryption (SSE-KMS)", protocol: "KMS Decrypt/GenerateDataKey", description: "KMS provides transparent envelope encryption across all S3 data lake buckets." },
      { from: "vpc_endpoints", to: "s3", label: "$0/GB Private Route", protocol: "VPC Prefix List", description: "S3 Gateway endpoint routes private subnet compute traffic across AWS internal backbone for $0/GB." }
    ]
  };

  // Register in AWS DE Global Registry & Global Context
  if (typeof window !== 'undefined') {
    window.AWS_DE_TOPOLOGY = topologyData;
    if (window.AWS_DE_REGISTRY) {
      window.AWS_DE_REGISTRY.topology = topologyData;
      // Also enrich getTopologyData if appropriate
      window.AWS_DE_REGISTRY.getTopologyData = function () {
        return topologyData;
      };
    }
  }

  // Export for CommonJS / Node test runners
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = topologyData;
  }
})();
