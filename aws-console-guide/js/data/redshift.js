/**
 * AWS Data Engineering Console Walkthrough: Amazon Redshift
 * Covers Serverless workgroups/namespaces, Base RPUs, Redshift Spectrum, Enhanced VPC Routing, and Provisioned RA3 clusters.
 */
(function () {
  'use strict';

  const serviceData = {
    id: "redshift",
    title: "Amazon Redshift",
    fullTitle: "Amazon Redshift (Serverless & Provisioned RA3)",
    category: "Query & Analytics",
    categoryId: "query",
    icon: "redshift-icon",
    summary: "Petabyte-scale cloud data warehousing with Serverless workgroups, decoupled Redshift Managed Storage (RMS), Spectrum external tables for direct S3 querying, and private Enhanced VPC Routing.",
    consolePath: "Amazon Redshift > Serverless dashboard > Create workgroup and namespace",
    steps: [
      {
        stepNumber: 1,
        stepTitle: "Serverless Namespace & Workgroup",
        screenHeader: "Amazon Redshift > Serverless dashboard > Create workgroup",
        breadcrumbs: ["Amazon Redshift", "Serverless", "Create workgroup and namespace"],
        stepDescription: "Configure decoupled compute capacity (Workgroup) and storage/security metadata (Namespace) for serverless data warehousing.",
        infoAlert: {
          type: "info",
          title: "Serverless Compute vs Namespace Separation",
          content: "In Redshift Serverless, Namespaces encapsulate database objects, users, schemas, KMS keys, and IAM roles, while Workgroups define the compute resources (RPUs), VPC network interfaces, and scaling bounds."
        },
        sections: [
          {
            sectionTitle: "Capacity settings",
            description: "Configure Base Redshift Processing Units (RPUs) and autoscaling bounds.",
            fields: [
              {
                id: "base_rpu",
                label: "Base capacity (RPUs)",
                awsParam: "Workgroup.BaseCapacity",
                type: "number",
                recommendedValue: "128 RPUs",
                options: [],
                whyOption: "1 RPU provides 16 GB memory and 2 vCPUs. For heavy analytical queries, multi-table joins, and high-volume batch COPY loads, 128 RPUs (2,048 GB RAM) provides ample memory to execute queries in-memory without spilling temporary blocks to S3.",
                alternatives: "Setting base capacity to 8-32 RPUs saves idle costs on toy workloads but severely starves concurrent complex analytical pipelines, causing massive temporary block disk spills and slow runtimes.",
                samplePayload: "128",
                costPerfImpact: "128 RPUs allows processing large fact-dimension joins entirely in-memory, avoiding the 10x query penalty of S3 disk spilling."
              },
              {
                id: "namespace_name",
                label: "Namespace name",
                awsParam: "Namespace.NamespaceName",
                type: "text",
                recommendedValue: "de-lakehouse-prod-namespace",
                options: [],
                whyOption: "A namespace isolates production warehouse objects, IAM authorizations, and encryption boundaries from staging or exploratory development workspaces.",
                alternatives: "Mixing dev and prod tables in a shared namespace risks accidental data overwrites and prevents applying strict IAM deletion guards.",
                samplePayload: "de-lakehouse-prod-namespace"
              },
              {
                id: "database_name",
                label: "Database name",
                awsParam: "Namespace.DbName",
                type: "text",
                recommendedValue: "dw_analytics_prod",
                options: [],
                whyOption: "Creating an explicit domain-specific database name avoids standard default 'dev' database confusion and ensures schema governance across automated deployment pipelines.",
                alternatives: "Relying on the default 'dev' database name causes naming collisions across CI/CD scripts and violates enterprise naming conventions.",
                samplePayload: "dw_analytics_prod"
              },
              {
                id: "admin_credentials",
                label: "Admin user credentials",
                awsParam: "Namespace.AdminUserCredentials",
                type: "radio",
                recommendedValue: "Manage in AWS Secrets Manager",
                options: [
                  {
                    value: "Manage in AWS Secrets Manager",
                    label: "Manage in AWS Secrets Manager (recommended)",
                    recommended: true,
                    description: "Automatically generates, encrypts, and rotates admin passwords on a scheduled cycle."
                  },
                  {
                    value: "Customize admin credentials",
                    label: "Customize admin credentials (manual password)",
                    recommended: false,
                    description: "Requires manual password entry and manual rotation management."
                  }
                ],
                whyOption: "Enterprise security standard: Automates root database password generation, storage, and 30-day credential rotation inside AWS Secrets Manager, eliminating hardcoded database passwords in Airflow DAGs or Lambda pipelines.",
                alternatives: "Static manual passwords frequently get hardcoded in code repositories, shared over Slack, or forgotten, leading to security compliance failures.",
                samplePayload: null
              },
              {
                id: "kms_key",
                label: "KMS key",
                awsParam: "Namespace.KmsKeyId",
                type: "radio",
                recommendedValue: "Customer managed key (CMK)",
                options: [
                  {
                    value: "Customer managed key (CMK)",
                    label: "Customer managed key (CMK)",
                    recommended: true,
                    description: "Enables custom KMS key policies, cross-account access, and annual key rotation."
                  },
                  {
                    value: "AWS managed key",
                    label: "AWS managed key (aws/redshift)",
                    recommended: false,
                    description: "Standard AWS-owned key; cannot be audited via custom KMS policy or shared across accounts."
                  }
                ],
                whyOption: "Customer Managed Keys (CMKs) grant complete ownership over key revocation, key rotation schedules, and cross-account access policies required by SOC2, ISO27001, and HIPAA compliance frameworks.",
                alternatives: "AWS managed keys (aws/redshift) cannot be shared across AWS accounts or granted custom IAM key condition policies.",
                samplePayload: "arn:aws:kms:us-east-1:123456789012:key/redshift-dw-key"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 2,
        stepTitle: "Redshift Spectrum & External Schemas",
        screenHeader: "Redshift Query Editor v2 > External schemas",
        breadcrumbs: ["Amazon Redshift", "Query Editor v2", "Create external schema"],
        stepDescription: "Establish high-speed zero-ETL querying against Amazon S3 data lake files registered in the AWS Glue Data Catalog.",
        infoAlert: {
          type: "info",
          title: "Decoupled Lakehouse Querying with Redshift Spectrum",
          content: "Redshift Spectrum executes SQL queries directly against exabytes of Parquet, ORC, and JSON files in Amazon S3 using a dynamic fleet of thousands of AWS-managed workers without consuming local warehouse disk space."
        },
        sections: [
          {
            sectionTitle: "Spectrum configuration",
            description: "Link Redshift queries directly to S3 data lake via AWS Glue Data Catalog.",
            fields: [
              {
                id: "spectrum_glue_db",
                label: "Glue Data Catalog database",
                awsParam: "EXTERNAL_SCHEMA.DATABASE",
                type: "select",
                recommendedValue: "curated_lakehouse",
                options: [
                  {
                    value: "curated_lakehouse",
                    label: "curated_lakehouse (Production Gold Lake)",
                    recommended: true,
                    description: "Contains validated, partition-projected Parquet tables in S3."
                  },
                  {
                    value: "raw_data_lake",
                    label: "raw_data_lake (Bronze Staging)",
                    recommended: false,
                    description: "Unfiltered raw JSON data; higher scan costs."
                  }
                ],
                whyOption: "Enables zero-ETL querying across local warehouse tables and S3 parquet lake files. The Redshift leader node pushes projection and predicate filtering down into thousands of Spectrum workers, scanning only necessary S3 bytes.",
                alternatives: "Ingesting all external data directly into local Redshift storage exponentially increases warehouse storage costs and adds brittle COPY pipeline maintenance.",
                samplePayload: "curated_lakehouse",
                costPerfImpact: "Redshift Spectrum charges $5.00 per TB scanned; querying Snappy-compressed Parquet cuts scanned bytes by 80%."
              },
              {
                id: "spectrum_schema_name",
                label: "External schema name",
                awsParam: "EXTERNAL_SCHEMA.SCHEMA_NAME",
                type: "text",
                recommendedValue: "spectrum_gold",
                options: [],
                whyOption: "Prefixing external lakehouse schemas (e.g. 'spectrum_gold') makes it instantly obvious to analysts and BI tools which tables reside in S3 versus local SSD storage.",
                alternatives: "Conflating local and external schemas confuses analysts about query latency expectations and S3 scan billing.",
                samplePayload: "spectrum_gold"
              },
              {
                id: "spectrum_iam_role",
                label: "IAM role for Spectrum",
                awsParam: "EXTERNAL_SCHEMA.IAM_ROLE",
                type: "text",
                recommendedValue: "arn:aws:iam::123456789012:role/RedshiftSpectrumLakeRole",
                options: [],
                whyOption: "Role must trust 'redshift.amazonaws.com' and have scoped read permissions on the destination S3 lake buckets along with 'glue:GetDatabase' and 'glue:GetTable' on the Data Catalog.",
                alternatives: "Attaching AdministratorAccess violates least privilege; missing Glue permissions causes 'Access Denied on Glue Catalog' errors.",
                samplePayload: "-- SQL Script to initialize Redshift Spectrum schema:\nCREATE EXTERNAL SCHEMA IF NOT EXISTS spectrum_gold\nFROM DATA CATALOG\nDATABASE 'curated_lakehouse'\nIAM_ROLE 'arn:aws:iam::123456789012:role/RedshiftSpectrumLakeRole'\nCREATE EXTERNAL DATABASE IF NOT EXISTS;\n\n-- Direct SQL Join between local warehouse table and S3 Data Lake:\nSELECT \n    f.store_id,\n    c.country,\n    c.loyalty_tier,\n    SUM(f.sale_amount) AS total_revenue\nFROM dw_analytics_prod.public.fact_daily_sales f\nJOIN spectrum_gold.dim_customers c\n  ON f.customer_id = c.customer_id\nWHERE f.sale_date >= '2026-11-01'\nGROUP BY 1, 2, 3\nORDER BY total_revenue DESC;"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 3,
        stepTitle: "Network Isolation & Enhanced VPC Routing",
        screenHeader: "Amazon Redshift > Serverless workgroup > Network and security",
        breadcrumbs: ["Amazon Redshift", "Workgroup", "Network settings"],
        stepDescription: "Isolate the data warehouse inside private subnets and enforce private S3 traffic via Enhanced VPC Routing.",
        sections: [
          {
            sectionTitle: "VPC networking & security",
            description: "Configure subnets, security groups, and private S3 network routing.",
            fields: [
              {
                id: "vpc_id",
                label: "Virtual Private Cloud (VPC)",
                awsParam: "Workgroup.VpcId",
                type: "select",
                recommendedValue: "vpc-0a1b2c3d4e5f6g7h8 (Production VPC)",
                options: [
                  {
                    value: "vpc-0a1b2c3d4e5f6g7h8 (Production VPC)",
                    label: "vpc-0a1b2c3d4e5f6g7h8 (Production VPC)",
                    recommended: true,
                    description: "Primary enterprise private network containing S3 Gateway Endpoints and Airflow workers."
                  }
                ],
                whyOption: "Must be placed in the enterprise VPC containing managed data lake endpoints, AWS DMS instances, and Airflow workers to allow private, low-latency communication.",
                alternatives: "Placing Redshift in the default VPC exposes it to unsegmented network traffic and violates corporate security guidelines.",
                samplePayload: "vpc-0a1b2c3d4e5f6g7h8"
              },
              {
                id: "subnets",
                label: "Subnet selection",
                awsParam: "Workgroup.SubnetIds",
                type: "select",
                recommendedValue: "3 subnets across 3 distinct Availability Zones",
                options: [
                  {
                    value: "3 subnets across 3 distinct Availability Zones",
                    label: "3 subnets across 3 distinct Availability Zones (recommended)",
                    recommended: true,
                    description: "Enables seamless multi-AZ failover and dynamic compute rescheduling."
                  }
                ],
                whyOption: "Redshift Serverless requires at least 3 subnets in 3 distinct Availability Zones to provide high availability, automated failover, and dynamic compute rescheduling during an AZ outage.",
                alternatives: "Selecting 1 or 2 subnets fails validation or causes serverless cluster provisioning errors during regional AZ capacity shortages.",
                samplePayload: "[\"subnet-0123456789abcdef0\", \"subnet-0123456789abcdef1\", \"subnet-0123456789abcdef2\"]"
              },
              {
                id: "publicly_accessible",
                label: "Publicly accessible",
                awsParam: "Workgroup.PubliclyAccessible",
                type: "toggle",
                recommendedValue: "Disabled",
                options: [],
                whyOption: "Mandatory enterprise security rule: Production data warehouses must never have public IP addresses. BI tools (Tableau, QuickSight) and ETL workers connect privately via VPC peering, Transit Gateway, or AWS Client VPN.",
                alternatives: "Enabling public access exposes the cluster port (5439) to brute-force attacks and port scanning from the public internet.",
                samplePayload: null
              },
              {
                id: "enhanced_vpc_routing",
                label: "Enhanced VPC routing",
                awsParam: "Workgroup.EnhancedVpcRouting",
                type: "toggle",
                recommendedValue: "Enabled",
                options: [],
                whyOption: "Forces all COPY and UNLOAD traffic between Redshift and Amazon S3 to flow strictly through the private AWS network (via S3 VPC Gateway Endpoint) rather than the public internet. Guarantees $0 egress bandwidth charges and VPC endpoint policy enforcement.",
                alternatives: "Disabling Enhanced VPC Routing routes all S3 data transfer over public AWS IP space, generating expensive internet gateway data egress charges.",
                samplePayload: null,
                costPerfImpact: "Saves 100% of data egress costs for large COPY/UNLOAD operations by routing through free S3 Gateway Endpoints."
              }
            ]
          }
        ]
      },
      {
        stepNumber: 4,
        stepTitle: "Usage Limits, Cost Caps & Concurrency Scaling",
        screenHeader: "Amazon Redshift > Workgroups > Limits",
        breadcrumbs: ["Amazon Redshift", "Workgroup", "Usage limits"],
        stepDescription: "Configure compute consumption ceilings to eliminate unexpected billing spikes from runaway queries.",
        sections: [
          {
            sectionTitle: "Usage limits & cost caps",
            description: "Define daily/monthly RPU-hour caps and automated mitigation actions.",
            fields: [
              {
                id: "usage_limit_type",
                label: "Usage limit type",
                awsParam: "UsageLimit.FeatureType",
                type: "radio",
                recommendedValue: "RPU-hours",
                options: [
                  {
                    value: "RPU-hours",
                    label: "RPU-hours (Compute usage)",
                    recommended: true,
                    description: "Tracks total serverless compute units consumed per day, week, or month."
                  },
                  {
                    value: "Cross-region data sharing",
                    label: "Cross-region data sharing",
                    recommended: false,
                    description: "Tracks data egress bytes transferred to consumer clusters in other AWS regions."
                  }
                ],
                whyOption: "Controls total serverless compute consumption across all users and pipelines, ensuring budgets are not exceeded.",
                alternatives: "Operating without compute usage limits leaves the organization vulnerable to rogue analytical queries running up tens of thousands in compute charges.",
                samplePayload: null
              },
              {
                id: "limit_threshold",
                label: "Limit threshold (RPU-hours)",
                awsParam: "UsageLimit.Amount",
                type: "number",
                recommendedValue: "500 RPU-hours per day",
                options: [],
                whyOption: "Prevents runaway billing if an unindexed Cartesian product query or runaway dashboard loop keeps RPUs scaled to max capacity 24/7. 500 RPU-hours allows substantial daily throughput while capping daily spend.",
                alternatives: "Setting threshold too low (<50 RPU-hours) halts business-critical morning reporting pipelines; having no cap risks large unbudgeted invoices.",
                samplePayload: "500"
              },
              {
                id: "limit_action",
                label: "Action taken when limit reached",
                awsParam: "UsageLimit.BreachAction",
                type: "select",
                recommendedValue: "Log to system table and alert via CloudWatch",
                options: [
                  {
                    value: "Log to system table and alert via CloudWatch",
                    label: "Log to system table and alert via CloudWatch (recommended)",
                    recommended: true,
                    description: "Emits CloudWatch alarm to alert on-call data engineers before taking destructive action."
                  },
                  {
                    value: "Turn off user queries",
                    label: "Turn off user queries",
                    recommended: false,
                    description: "Immediately aborts subsequent queries; causes pipeline failures."
                  }
                ],
                whyOption: "Allows data engineers to immediately inspect running sessions and scale back non-critical queries before abruptly terminating production ETL pipelines.",
                alternatives: "Turning off queries immediately aborts running financial ETL jobs and breaks executive dashboards without warning.",
                samplePayload: null
              },
              {
                id: "max_capacity",
                label: "Maximum capacity (RPUs)",
                awsParam: "Workgroup.MaxCapacity",
                type: "number",
                recommendedValue: "256 RPUs",
                options: [],
                whyOption: "Caps the auto-scaling ceiling during concurrency spikes, preventing the cluster from scaling up to 512 RPUs during end-of-month reporting bursts.",
                alternatives: "Leaving max capacity at default 512 RPUs can quadruple hourly run rates during transient concurrency spikes.",
                samplePayload: "256"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 5,
        stepTitle: "Provisioned RA3 Cluster Architecture",
        screenHeader: "Amazon Redshift > Clusters > Create cluster",
        breadcrumbs: ["Amazon Redshift", "Clusters", "Create cluster"],
        stepDescription: "Configure dedicated RA3 cluster nodes with Redshift Managed Storage (RMS) for predictable 24/7 high-scale workloads.",
        infoAlert: {
          type: "info",
          title: "When to choose Provisioned RA3 over Serverless",
          content: "Choose Provisioned RA3 clusters when analytical workloads run 24/7 at predictable high volume, when reserved instance discounts (up to 60%) apply, or when advanced concurrency scaling with cluster data sharing is required."
        },
        sections: [
          {
            sectionTitle: "Provisioned node sizing & RMS",
            description: "Configure RA3 instances, managed storage caching, and Concurrency Scaling.",
            fields: [
              {
                id: "node_type",
                label: "Node type",
                awsParam: "Cluster.NodeType",
                type: "select",
                recommendedValue: "ra3.4xlarge",
                options: [
                  {
                    value: "ra3.4xlarge",
                    label: "ra3.4xlarge (12 vCPU, 96 GB RAM, 128 TB RMS)",
                    recommended: true,
                    description: "Standard enterprise workhorse with high NVMe SSD cache and decoupled S3 storage."
                  },
                  {
                    value: "ra3.xlplus",
                    label: "ra3.xlplus (4 vCPU, 32 GB RAM, 32 TB RMS)",
                    recommended: false,
                    description: "Entry-level decoupled storage node for smaller workloads."
                  },
                  {
                    value: "dc2.large",
                    label: "dc2.large (Legacy Dense Compute)",
                    recommended: false,
                    description: "Coupled storage anti-pattern; scaling disk requires purchasing unwanted compute."
                  }
                ],
                whyOption: "RA3 decouples compute from storage using Redshift Managed Storage (RMS) backed by Amazon S3, with high-speed local NVMe SSDs acting as a tier-1 cache. You pay for compute and storage independently.",
                alternatives: "Legacy DC2 nodes tie compute and storage together; when disk fills up, you are forced to add compute nodes you do not need, inflating bills.",
                samplePayload: "ra3.4xlarge"
              },
              {
                id: "node_count",
                label: "Number of nodes",
                awsParam: "Cluster.NumberOfNodes",
                type: "number",
                recommendedValue: "4 nodes",
                options: [],
                whyOption: "4 nodes provide 48 vCPUs, 384 GB aggregate RAM, and 512 TB addressable managed storage, perfectly sized for enterprise data marts with high query parallelism.",
                alternatives: "Single-node clusters lack a dedicated leader node, do not support high availability, and cannot participate in Concurrency Scaling.",
                samplePayload: "4"
              },
              {
                id: "concurrency_scaling",
                label: "Concurrency Scaling mode",
                awsParam: "WlmConfiguration.ConcurrencyScalingMode",
                type: "radio",
                recommendedValue: "Auto",
                options: [
                  {
                    value: "Auto",
                    label: "Auto (automatically adds transient query capacity)",
                    recommended: true,
                    description: "Automatically bursts capacity to handle spikes with accrued free credits."
                  },
                  {
                    value: "Off",
                    label: "Off",
                    recommended: false,
                    description: "Queries queue behind one another during high traffic periods."
                  }
                ],
                whyOption: "Automatically adds transient cluster compute capacity behind the scenes during query concurrency bursts (e.g. 9 AM dashboard rushes). Active clusters accrue 1 hour of free Concurrency Scaling credit every 24 hours.",
                alternatives: "Turning concurrency scaling off causes analytical queries to queue up during peak dashboard hours, causing timeouts.",
                samplePayload: null
              },
              {
                id: "maintenance_window",
                label: "Maintenance window",
                awsParam: "Cluster.PreferredMaintenanceWindow",
                type: "text",
                recommendedValue: "Sun:03:00-Sun:03:30 UTC",
                options: [],
                whyOption: "Restricts AWS engine patching and cluster reboots to off-peak maintenance windows, preventing pipeline interruptions during nightly ETL ingestion runs.",
                alternatives: "Leaving maintenance window to 'No preference' allows AWS to restart the cluster during peak production ETL, causing pipeline failures.",
                samplePayload: "Sun:03:00-Sun:03:30"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 6,
        stepTitle: "Redshift Data Sharing & Aurora Zero-ETL",
        screenHeader: "Amazon Redshift > Datashares & Zero-ETL > Create datashare & Zero-ETL integration",
        breadcrumbs: ["Amazon Redshift", "Datashares", "Zero-ETL integrations"],
        stepDescription: "Share live warehouse data across Redshift clusters, workgroups, and external AWS accounts with zero data copying via AWS RAM, and ingest operational database transactions in near-real-time via Aurora Zero-ETL.",
        infoAlert: {
          type: "info",
          title: "Zero-Copy Lakehouse Collaboration & Near-Instant CDC",
          content: "Redshift Data Sharing provides instant, secure read access to live Redshift Managed Storage (RMS) data across independent compute environments without unloading or reloading files. Aurora Zero-ETL continuously streams transactional tables directly into Redshift within seconds."
        },
        sections: [
          {
            sectionTitle: "Datashare creation & authorization",
            description: "Publish managed database schemas, tables, and views to consumer clusters or cross-account AWS organizations.",
            fields: [
              {
                id: "datashare_name",
                label: "Datashare name",
                awsParam: "CreateDataShare.DataShareName",
                type: "text",
                defaultValue: "sales_lakehouse_prod_share",
                recommendedValue: "sales_lakehouse_prod_share",
                options: [],
                whyOption: "Identifies the shared data catalog entity across producer and consumer namespaces, enabling data mesh decentralization where producer domain teams govern specific shared data assets.",
                alternatives: "Legacy data sharing requires writing periodic UNLOAD scripts to S3 followed by COPY jobs in consumer clusters, introducing hours of lag and double storage costs.",
                samplePayload: "sales_lakehouse_prod_share"
              },
              {
                id: "datashare_objects",
                label: "Database objects to share",
                awsParam: "DataShare.Objects",
                type: "code",
                defaultValue: "CREATE DATASHARE sales_lakehouse_prod_share;\nALTER DATASHARE sales_lakehouse_prod_share ADD SCHEMA public;\nALTER DATASHARE sales_lakehouse_prod_share ADD ALL TABLES IN SCHEMA public;",
                recommendedValue: "CREATE DATASHARE sales_lakehouse_prod_share;\nALTER DATASHARE sales_lakehouse_prod_share ADD SCHEMA analytics_gold;\nALTER DATASHARE sales_lakehouse_prod_share ADD ALL TABLES IN SCHEMA analytics_gold;\nALTER DATASHARE sales_lakehouse_prod_share ADD ALL VIEWS IN SCHEMA analytics_gold;",
                options: [],
                whyOption: "Allows fine-grained object selection: expose curated analytics_gold reporting marts while keeping staging, raw, and PII-sensitive schemas completely concealed from consumer clusters.",
                alternatives: "Sharing the entire database exposes sensitive internal staging structures and violates least-privilege security standards.",
                samplePayload: "ALTER DATASHARE sales_lakehouse_prod_share ADD ALL TABLES IN SCHEMA analytics_gold;"
              },
              {
                id: "consumer_identifier",
                label: "Consumer identifier (Namespace or AWS RAM ARN)",
                awsParam: "DataShare.Consumers",
                type: "text",
                defaultValue: "arn:aws:redshift:us-east-1:123456789012:namespace:b78a9c21-43ef-4890-a234-56789abcdef0",
                recommendedValue: "arn:aws:redshift:us-east-1:123456789012:namespace:b78a9c21-43ef-4890-a234-56789abcdef0",
                options: [],
                whyOption: "Specifies the recipient compute namespace (Serverless workgroup or provisioned cluster) or AWS Resource Access Manager (RAM) share for cross-account enterprise sharing.",
                alternatives: "Leaving shares open to entire AWS accounts without namespace scoping complicates auditing and credential isolation.",
                samplePayload: "GRANT USAGE ON DATASHARE sales_lakehouse_prod_share TO NAMESPACE 'b78a9c21-43ef-4890-a234-56789abcdef0';"
              },
              {
                id: "publicly_accessible_sharing",
                label: "Allow public network sharing",
                awsParam: "DataShare.PubliclyAccessible",
                type: "radio",
                defaultValue: "Disabled",
                recommendedValue: "Disabled (Private AWS network backbone only)",
                options: [
                  {
                    value: "Disabled",
                    label: "Disabled (Private AWS network backbone only - recommended)",
                    recommended: true,
                    description: "All datashare traffic stays strictly on AWS private backbone network."
                  },
                  {
                    value: "Enabled",
                    label: "Enabled",
                    recommended: false,
                    description: "Allows cross-region connections over public transit; compliance anti-pattern."
                  }
                ],
                whyOption: "Guarantees that inter-cluster and cross-account datashare read queries travel exclusively over the private AWS global network backbone, satisfying enterprise data privacy standards.",
                alternatives: "Enabling public transit violates SOC2/HIPAA compliance requirements regarding unencrypted network boundaries.",
                costPerfImpact: "Zero cross-cluster egress charges within the same AWS availability region; consumer pays only for its own local query compute.",
                samplePayload: "aws redshift-serverless update-workgroup --workgroup-name analytics-consumer-wg --enhanced-vpc-routing"
              }
            ]
          },
          {
            sectionTitle: "Aurora Zero-ETL integration setup",
            description: "Stream transactional OLTP changes directly from Amazon Aurora into Redshift without custom Glue or DMS pipelines.",
            fields: [
              {
                id: "zero_etl_source_arn",
                label: "Source Aurora DB cluster ARN",
                awsParam: "ZeroETL.SourceArn",
                type: "text",
                defaultValue: "arn:aws:rds:us-east-1:123456789012:cluster:aurora-pg-ecommerce-prod",
                recommendedValue: "arn:aws:rds:us-east-1:123456789012:cluster:aurora-pg-ecommerce-prod",
                options: [],
                whyOption: "Identifies the source transactional database cluster. Aurora automatically replicates storage commit logs directly into Redshift with sub-minute latency without impacting OLTP compute performance.",
                alternatives: "Custom batch pipelines using Glue or Python scripts introduce 30-minute lag, high maintenance overhead, and risk OLTP CPU contention during full table scans.",
                samplePayload: "arn:aws:rds:us-east-1:123456789012:cluster:aurora-pg-ecommerce-prod"
              },
              {
                id: "zero_etl_target_database",
                label: "Target Redshift database integration name",
                awsParam: "ZeroETL.TargetDatabaseName",
                type: "code",
                defaultValue: "CREATE DATABASE aurora_ecommerce_dw FROM INTEGRATION 'c58f912e-4b2a-4819-bf91-9876543210ab';",
                recommendedValue: "CREATE DATABASE aurora_ecommerce_dw FROM INTEGRATION 'c58f912e-4b2a-4819-bf91-9876543210ab';",
                options: [],
                whyOption: "Creates a dedicated live read-only database in Redshift mapped directly to the Zero-ETL integration ID, making transactional tables immediately queryable alongside warehouse fact tables.",
                alternatives: "Loading Aurora data into raw tables requires maintaining manual DDL schemas, primary key sync scripts, and vacuum operations.",
                samplePayload: "CREATE DATABASE aurora_ecommerce_dw FROM INTEGRATION 'c58f912e-4b2a-4819-bf91-9876543210ab';"
              },
              {
                id: "zero_etl_monitoring_view",
                label: "Zero-ETL lag monitoring view",
                awsParam: "ZeroETL.MonitoringView",
                type: "code",
                defaultValue: "SELECT * FROM SVV_ZERO_ETL_INTEGRATION;",
                recommendedValue: "SELECT integration_id, source_type, status, error_code, error_message\nFROM SVV_ZERO_ETL_INTEGRATION;\n\nSELECT table_name, status, last_commit_timestamp, error_message\nFROM SVV_ZERO_ETL_TABLE_STATUS\nWHERE status != 'SYNCED';",
                options: [],
                whyOption: "Monitors integration health, CDC replication lag, and unsupported table schemas (e.g. tables lacking primary keys) directly via Redshift system catalog views.",
                alternatives: "Without querying SVV views, schema synchronization errors or paused replication states remain undetected until business analysts report missing data.",
                costPerfImpact: "Zero-ETL data processing is free; you pay only for Redshift Serverless compute used to query the replicated tables.",
                samplePayload: "SELECT * FROM SVV_ZERO_ETL_TABLE_STATUS WHERE status != 'SYNCED';"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 7,
        stepTitle: "Workload Management (WLM) & Query Monitoring Rules (QMR)",
        screenHeader: "Amazon Redshift > Workload management > Parameter groups & QMR",
        breadcrumbs: ["Amazon Redshift", "Configurations", "Workload Management (WLM)"],
        stepDescription: "Configure Workload Management (WLM) queues, memory allocation percentages, Concurrency Scaling, and Query Monitoring Rules (QMR) to abort rogue queries and protect production SLAs.",
        infoAlert: {
          type: "info",
          title: "Preventing Noisy-Neighbor Query Starvation",
          content: "Unregulated data warehouses frequently experience pipeline failures when an un-optimized ad-hoc analyst query monopolizes 95% of cluster memory and CPU. WLM queues and QMR circuit breakers isolate resources and guarantee production SLA execution."
        },
        sections: [
          {
            sectionTitle: "WLM routing strategy & queue memory assignment",
            description: "Establish multi-queue isolation for ETL pipelines, BI executive dashboards, and ad-hoc analysts.",
            fields: [
              {
                id: "wlm_routing_mode",
                label: "WLM operating mode",
                awsParam: "WlmConfiguration.Mode",
                type: "radio",
                defaultValue: "Auto WLM",
                recommendedValue: "Auto WLM (Machine Learning Query Routing)",
                options: [
                  {
                    value: "Auto WLM",
                    label: "Auto WLM (recommended for modern clusters)",
                    recommended: true,
                    description: "Uses machine learning to dynamically allocate memory and concurrency based on query complexity."
                  },
                  {
                    value: "Manual WLM",
                    label: "Manual WLM",
                    recommended: false,
                    description: "Requires static slot counts and fixed memory percentages per service class queue."
                  }
                ],
                whyOption: "Auto WLM uses machine learning models trained on cluster history to predict query memory requirements, dynamically allocating slots and memory without manual tuning.",
                alternatives: "Manual WLM requires guessing static memory percentages and slot counts; sudden data volume spikes cause out-of-memory disk spills or queued backlogs.",
                costPerfImpact: "Maximizes cluster hardware utilization and prevents idle reserved memory slots from going to waste.",
                samplePayload: "{\"mode\": \"auto\"}"
              },
              {
                id: "wlm_queues_definition",
                label: "WLM queue priority and memory allocation",
                awsParam: "WlmConfiguration.QueueConfigurations",
                type: "code",
                defaultValue: "[{\"name\": \"default\", \"memory_percent\": 100}]",
                recommendedValue: "[\n  {\n    \"name\": \"Production_ETL_Queue\",\n    \"priority\": \"HIGH\",\n    \"concurrency_scaling\": \"AUTO\",\n    \"user_groups\": [\"etl_service_users\", \"airflow_runner\"],\n    \"query_group\": [\"nightly_batch\", \"cdc_stream\"]\n  },\n  {\n    \"name\": \"BI_Dashboards_Queue\",\n    \"priority\": \"CRITICAL\",\n    \"concurrency_scaling\": \"AUTO\",\n    \"user_groups\": [\"tableau_users\", \"superset_users\", \"looker_reader\"]\n  },\n  {\n    \"name\": \"AdHoc_DataScience_Queue\",\n    \"priority\": \"LOW\",\n    \"concurrency_scaling\": \"OFF\",\n    \"user_groups\": [\"analysts\", \"data_scientists\"]\n  }\n]",
                options: [],
                whyOption: "Separates critical BI executive dashboards and nightly ETL pipelines into isolated queues with HIGH/CRITICAL priority, guaranteeing that long-running ad-hoc data science queries cannot starve business reports.",
                alternatives: "A single shared default queue allows a single runaway cross-join query to block scheduled ETL pipelines for hours.",
                samplePayload: "[{\"name\": \"Production_ETL_Queue\", \"priority\": \"HIGH\"}, {\"name\": \"BI_Dashboards_Queue\", \"priority\": \"CRITICAL\"}, {\"name\": \"AdHoc_DataScience_Queue\", \"priority\": \"LOW\"}]"
              },
              {
                id: "short_query_acceleration",
                label: "Short Query Acceleration (SQA)",
                awsParam: "WlmConfiguration.ShortQueryAcceleration",
                type: "toggle",
                defaultValue: "Enabled",
                recommendedValue: "Enabled (Maximum run time: 5 seconds)",
                options: [],
                whyOption: "Automatically routes quick queries (e.g. primary key lookups, dashboard filter queries taking <5 seconds) ahead of large multi-gigabyte aggregations into a dedicated high-speed ephemeral queue.",
                alternatives: "Disabling SQA forces sub-second dashboard lookups to wait behind a 20-minute heavy ETL aggregation query in the execution queue.",
                costPerfImpact: "Delivers sub-second UI responsiveness for dashboard viewers without provisioning additional cluster nodes.",
                samplePayload: "{\"shortQueryAcceleration\": true, \"maxExecutionTimeSeconds\": 5}"
              }
            ]
          },
          {
            sectionTitle: "Query monitoring rules (QMR) & protective circuit breakers",
            description: "Define metric thresholds and automated actions (abort, hop, log) for runaway queries.",
            fields: [
              {
                id: "qmr_execution_time_rule",
                label: "Max query execution time rule (AdHoc Queue)",
                awsParam: "WlmConfiguration.QueryMonitoringRules.ExecutionTime",
                type: "code",
                defaultValue: "query_execution_time > 1800 -> abort",
                recommendedValue: "RULE: abort_runaway_adhoc_query\nMETRIC: query_execution_time\nOPERATOR: >\nVALUE: 300 (seconds)\nACTION: abort\nQUEUE: AdHoc_DataScience_Queue",
                options: [],
                whyOption: "Hard financial and operational circuit breaker: terminates any ad-hoc analytical query executing for longer than 5 minutes (300 seconds), preventing runaway Cartesian joins from locking cluster tables.",
                alternatives: "Without execution time limits, accidental runaway queries run for days, consuming thousands of dollars in serverless RPU capacity.",
                samplePayload: "{\"rule_name\": \"abort_runaway_adhoc\", \"metric\": \"query_execution_time\", \"operator\": \">\", \"value\": 300, \"action\": \"abort\"}"
              },
              {
                id: "qmr_temp_disk_spill_rule",
                label: "Disk spillover circuit breaker rule",
                awsParam: "WlmConfiguration.QueryMonitoringRules.QueryTempBlocksToDisk",
                type: "code",
                defaultValue: "query_temp_blocks_to_disk > 100000 -> abort",
                recommendedValue: "RULE: abort_excessive_disk_spill\nMETRIC: query_temp_blocks_to_disk\nOPERATOR: >\nVALUE: 100000 (1 MB blocks = 100 GB temp disk)\nACTION: abort\nQUEUE: ALL",
                options: [],
                whyOption: "Protects cluster disk storage: if a poorly planned hash join or Cartesian product spills over 100 GB of intermediate temporary blocks to disk/S3, Redshift aborts the query before cluster disk is exhausted.",
                alternatives: "Unbounded disk spills degrade I/O for all concurrent users and can fill cluster storage completely, throwing 'Disk Full' errors.",
                costPerfImpact: "Prevents cluster freezes and massive temporary storage write costs.",
                samplePayload: "{\"rule_name\": \"abort_excessive_disk_spill\", \"metric\": \"query_temp_blocks_to_disk\", \"operator\": \">\", \"value\": 100000, \"action\": \"abort\"}"
              },
              {
                id: "qmr_cpu_skew_rule",
                label: "CPU skew / bad distribution rule",
                awsParam: "WlmConfiguration.QueryMonitoringRules.CpuSkewPercent",
                type: "code",
                defaultValue: "cpu_skew_percent > 80 -> log",
                recommendedValue: "RULE: log_severe_cpu_skew\nMETRIC: query_cpu_time > 60 AND cpu_skew_percent > 80\nACTION: log\nQUEUE: ALL",
                options: [],
                whyOption: "Identifies queries suffering from severe data distribution skew (where one slice processes 80%+ of the data while other slices sit idle). Logs actionable alerts to STL_WLM_RULE_ACTION for DBA schema review.",
                alternatives: "Leaving CPU skew unmonitored allows tables with bad DISTKEYs to silently bottleneck queries without DBA notification.",
                samplePayload: "SELECT query, rule_name, action, record_time FROM STL_WLM_RULE_ACTION WHERE action = 'abort';"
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
