/**
 * Amazon EMR (Elastic MapReduce) - Interactive Console Walkthrough Dataset
 * Authoritative Big Data Distributed Compute (EC2 Fleets, EKS & Serverless) Specification
 * Source: AWS Management Console & spec_miner_1 architectural report
 */

(function () {
  'use strict';

  const serviceData = {
    id: "emr",
    title: "Amazon EMR",
    fullTitle: "Amazon EMR (EC2, EKS & Serverless)",
    category: "Catalog & ETL",
    categoryId: "etl",
    icon: "emr",
    summary: "Exhaustive click-by-click console guide for enterprise distributed big data: EMR on EC2 instance fleets with capacity-optimized Graviton Spot nodes, centralized AWS Glue Data Catalog integration, EMR Managed Scaling, EMR on EKS virtual clusters, and EMR Serverless pre-initialized worker pools.",
    consolePath: "Amazon EMR > Clusters > Create cluster",
    steps: [
      {
        stepNumber: 1,
        stepTitle: "Cluster Architecture & Deployment Mode",
        screenHeader: "EMR > Clusters > Create cluster > Cluster basics & Software",
        breadcrumbs: ["Amazon EMR", "Clusters", "Create cluster"],
        infoAlert: {
          type: "info",
          title: "Modern Distributed Engine Deployment",
          content: "Configures release runtime, specialized application bundles, and 64-bit ARM Graviton processor architecture for maximum price-performance."
        },
        sections: [
          {
            sectionTitle: "Software configuration",
            description: "Select release versions and application bundles.",
            fields: [
              {
                id: "emr_cluster_name",
                label: "Cluster name",
                awsParam: "Name",
                type: "text",
                recommendedValue: "corp-telemetry-batch-cluster-prod",
                whyOption: "Descriptive cluster identifier indicating domain, workload type (batch vs streaming), and environment for CloudWatch and cost allocation billing tags.",
                alternatives: "Default names make it difficult to attribute EC2 instance usage to specific analytics workloads.",
                costPerfImpact: "Improves FinOps cost center attribution.",
                samplePayload: "corp-telemetry-batch-cluster-prod"
              },
              {
                id: "emr_release",
                label: "Amazon EMR release",
                awsParam: "ReleaseLabel",
                type: "select",
                recommendedValue: "emr-7.2.0 (Latest - Spark 3.5.0, Hadoop 3.3.6, Hive 3.1.3)",
                options: [
                  {
                    value: "emr-7.2.0",
                    label: "emr-7.2.0 (Latest - Spark 3.5.0, Hadoop 3.3.6, Hive 3.1.3)",
                    recommended: true,
                    description: "Amazon Linux 2023, Java 17, Apache Spark 3.5.0, and deep AWS Graviton3/4 optimizations."
                  },
                  {
                    value: "emr-6.15.0",
                    label: "emr-6.15.0 (Spark 3.4.1, Hadoop 3.3.3)",
                    recommended: false,
                    description: "Previous generation runtime lacking Spark 3.5 dynamic features."
                  },
                  {
                    value: "emr-5.36.0",
                    label: "emr-5.36.0 (Legacy Spark 2.4)",
                    recommended: false,
                    description: "End-of-life runtime with security vulnerabilities and unpatched CVEs."
                  }
                ],
                whyOption: "emr-7.2.0 introduces Amazon Linux 2023, Apache Spark 3.5.0, Java 17 runtime, and native optimizations for AWS Graviton3 processors. Delivers up to 30% faster Spark runtimes compared to EMR 6.x and supports modern Iceberg and Delta Lake table formats natively.",
                alternatives: "Legacy EMR 6.x and 5.x releases lack native Apache Iceberg vectorization, run older Java 8/11 runtimes, and lack Graviton3 instruction tuning.",
                costPerfImpact: "Reduces Spark compute duration by up to 30%, directly lowering EC2 runtime costs.",
                samplePayload: "emr-7.2.0"
              },
              {
                id: "application_bundle",
                label: "Application bundle",
                awsParam: "Applications",
                type: "radio",
                recommendedValue: "Spark (Spark 3.5.0, Hadoop 3.3.6, Hive 3.1.3)",
                options: [
                  {
                    value: "Spark",
                    label: "Spark (Spark 3.5.0, Hadoop 3.3.6, Hive 3.1.3)",
                    recommended: true,
                    description: "Installs only Spark, YARN, and Hive client daemons for memory-optimized analytics."
                  },
                  {
                    value: "Core Hadoop",
                    label: "Core Hadoop (Hadoop 3.3.6, Hive 3.1.3, Pig, Hue, Tez)",
                    recommended: false,
                    description: "Legacy Hadoop stack launching multiple idle daemons."
                  },
                  {
                    value: "Custom",
                    label: "Custom applications",
                    recommended: false,
                    description: "Manual selection of individual ecosystem tools."
                  }
                ],
                whyOption: "Selecting Spark installs only YARN, Spark, and Hive Metastore client components. Avoids launching unused daemon processes (e.g., Hue, Pig, Tez, HBase) that consume Primary node RAM and slow down cluster initialization.",
                alternatives: "Core Hadoop launches multiple idle daemons that consume 4 GB+ of master node RAM without delivering analytical value.",
                costPerfImpact: "Frees up master node memory for YARN ResourceManager scheduling.",
                samplePayload: ["Spark", "Hadoop", "Hive"]
              },
              {
                id: "cpu_architecture",
                label: "Architecture",
                awsParam: "Architecture",
                type: "radio",
                recommendedValue: "ARM64 (AWS Graviton3)",
                options: [
                  {
                    value: "ARM64",
                    label: "ARM64 (AWS Graviton3 / Graviton4)",
                    recommended: true,
                    description: "High-efficiency AWS silicon providing superior memory bandwidth and lower hourly cost."
                  },
                  {
                    value: "x86_64",
                    label: "x86_64 (Intel Xeon / AMD EPYC)",
                    recommended: false,
                    description: "Traditional x86 architecture with higher hourly billing rates."
                  }
                ],
                whyOption: "AWS Graviton3 (r7g, m7g, c7g) processor instances deliver 20% to 35% better price-performance for memory-intensive Spark workloads, offer higher DDR5 memory bandwidth, and significantly reduce energy consumption.",
                alternatives: "x86_64 instances have higher hourly pricing ($0.03-$0.10 higher per instance-hour) and lower memory throughput on big data shuffle operations.",
                costPerfImpact: "Direct 20% savings on EC2 instance hourly pricing compared to equivalent x86 instances.",
                samplePayload: "ARM64"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 2,
        stepTitle: "Node Fleets & Instance Allocation",
        screenHeader: "EMR > Clusters > Create cluster > Hardware & Instance fleets",
        breadcrumbs: ["Amazon EMR", "Clusters", "Create cluster", "Hardware configuration"],
        infoAlert: {
          type: "warning",
          title: "Production Spot Fleet Architecture",
          content: "Configures diversified Instance Fleets across Graviton types with capacity-optimized Spot allocation, protecting against Spot reclamation while saving 70-90% on compute."
        },
        sections: [
          {
            sectionTitle: "Fleet sizing",
            description: "Configure master, core, and task spot instance fleets.",
            fields: [
              {
                id: "cluster_topology",
                label: "Cluster topology",
                awsParam: "InstanceFleets",
                type: "radio",
                recommendedValue: "Instance Fleets (Recommended)",
                options: [
                  {
                    value: "Instance Fleets",
                    label: "Instance Fleets (Recommended)",
                    recommended: true,
                    description: "Allows up to 30 EC2 instance types per fleet across On-Demand and Spot with capacity-optimized routing."
                  },
                  {
                    value: "Instance Groups",
                    label: "Instance Groups (Legacy)",
                    recommended: false,
                    description: "Locked to a single EC2 instance type per group."
                  }
                ],
                whyOption: "The Production Spot Best Practice: Instance Groups allow only a single EC2 instance type per role. If AWS runs out of Spot capacity for that single instance type in that AZ, the cluster terminates or fails to scale. Instance Fleets allow specifying up to 30 instance types per fleet across multiple instance families (r7g, m7g, c7g). Combined with the capacity-optimized allocation strategy, AWS dynamically routes around Spot pools with high preemption risk.",
                alternatives: "Instance Groups suffer frequent Spot allocation failures during cluster scaling when individual instance types experience high market demand.",
                costPerfImpact: "Ensures 99.9% Spot fulfillment rate during peak scaling hours.",
                samplePayload: "INSTANCE_FLEETS"
              },
              {
                id: "primary_node_type",
                label: "Primary node fleet (Master)",
                awsParam: "MasterInstanceFleet:OnDemandUnits",
                type: "select",
                recommendedValue: "m7g.xlarge (AWS Graviton3 - 4 vCPU, 16 GB RAM, On-Demand)",
                options: [
                  {
                    value: "m7g.xlarge On-Demand",
                    label: "m7g.xlarge (On-Demand - 4 vCPU, 16 GB RAM)",
                    recommended: true,
                    description: "Stable On-Demand capacity hosting YARN ResourceManager and Spark History Server."
                  },
                  {
                    value: "Spot Primary",
                    label: "Spot Primary Node",
                    recommended: false,
                    description: "Catastrophic anti-pattern: cluster terminates upon AWS Spot preemption."
                  }
                ],
                whyOption: "Strict DE Rule: NEVER use Spot instances for the Primary node. If the Primary node is reclaimed by AWS, the YARN ResourceManager and Spark History Server die instantly, terminating the entire cluster and failing all running jobs.",
                alternatives: "Running the Primary node on Spot causes random, unrecoverable cluster terminations whenever AWS reclaims capacity.",
                costPerfImpact: "Guarantees cluster control-plane survivability.",
                samplePayload: "m7g.xlarge"
              },
              {
                id: "core_instance_type",
                label: "Core instance type",
                awsParam: "CoreInstanceFleet:OnDemandUnits",
                type: "select",
                recommendedValue: "r7g.xlarge (Graviton3 - 4 vCPU, 32 GB RAM, On-Demand)",
                options: [
                  {
                    value: "r7g.xlarge",
                    label: "r7g.xlarge (Graviton3 - 4 vCPU, 32 GB RAM, On-Demand)",
                    recommended: true,
                    description: "Memory-optimized Graviton3 instances maximize Spark in-memory shuffle and cache performance."
                  },
                  {
                    value: "r6g.2xlarge",
                    label: "r6g.2xlarge (Graviton2 - 8 vCPU, 64 GB RAM, On-Demand)",
                    recommended: false,
                    description: "Previous generation Graviton memory instance."
                  },
                  {
                    value: "m5.xlarge",
                    label: "m5.xlarge (x86 General Purpose)",
                    recommended: false,
                    description: "General purpose instances often encounter Spark Executor OOM during heavy joins."
                  }
                ],
                whyOption: "Memory-optimized Graviton3 instances maximize Spark in-memory shuffle and cache performance. Core nodes run HDFS DataNodes and YARN compute. Storing primary data in S3 (EMRFS) means HDFS is only used for temporary shuffle spill. Provisioning 1-2 core nodes On-Demand ensures baseline cluster stability.",
                alternatives: "General purpose instances (m5) often encounter Spark Executor OOM during heavy joins. Running Core nodes entirely on Spot risks HDFS quorum loss.",
                costPerfImpact: "Ensures baseline cluster quorum while keeping On-Demand footprint minimal.",
                samplePayload: "r7g.xlarge"
              },
              {
                id: "task_node_fleet",
                label: "Task node fleet (Spot allocation)",
                awsParam: "TaskInstanceFleet:TargetSpotCapacity",
                type: "select",
                recommendedValue: "Target Spot units: 64 units (Allocation strategy: capacity-optimized)",
                whyOption: "Task nodes run pure YARN compute workers without storing any HDFS data. If AWS reclaims a Spot task node, YARN simply reruns the lost task on an alternate node without data loss. Delivers 70-90% cost savings on compute-intensive Spark pipelines.",
                alternatives: "Running task nodes On-Demand increases cluster computing bills by 300% to 500% with zero durability benefit when data is stored in S3.",
                costPerfImpact: "Saves 70-90% compared to On-Demand compute pricing.",
                samplePayload: "TargetSpotCapacity: 64"
              },
              {
                id: "spot_allocation_strategy",
                label: "Spot allocation strategy",
                awsParam: "LaunchSpecifications:SpotSpecification:AllocationStrategy",
                type: "radio",
                recommendedValue: "capacity-optimized",
                options: [
                  {
                    value: "capacity-optimized",
                    label: "capacity-optimized (Recommended)",
                    recommended: true,
                    description: "Allocates instances from the deepest Spot pools with the lowest preemption probability."
                  },
                  {
                    value: "lowest-price",
                    label: "lowest-price",
                    recommended: false,
                    description: "Picks cheapest pool, which often faces imminent capacity exhaustion and high preemptions."
                  }
                ],
                whyOption: "capacity-optimized analyzes real-time EC2 capacity metrics to allocate Spot instances from pools with the highest available capacity and lowest preemption frequency, minimizing task recomputation overhead.",
                alternatives: "lowest-price picks pools nearing capacity exhaustion, triggering frequent 2-minute Spot preemption notices and repeated Spark shuffle stage retries.",
                costPerfImpact: "Reduces task re-computation delays and maintains reliable batch SLAs.",
                samplePayload: "CAPACITY_OPTIMIZED"
              },
              {
                id: "task_candidate_types",
                label: "Candidate Graviton instance types",
                awsParam: "InstanceTypeConfigs",
                type: "text",
                recommendedValue: "r7g.2xlarge, r7g.4xlarge, m7g.2xlarge, m7g.4xlarge, c7g.4xlarge",
                whyOption: "Diversifies candidate Spot types across multiple Graviton instance families (memory-optimized r7g, general-purpose m7g, compute-optimized c7g). Prevents scaling bottlenecks by giving the EMR fleet 30 distinct capacity pools to draw from.",
                alternatives: "Specifying only a single instance type makes Spot scaling fail as soon as that single pool experiences local AZ demand spikes.",
                costPerfImpact: "Guarantees Spot availability during peak daytime business hours.",
                samplePayload: ["r7g.2xlarge", "r7g.4xlarge", "m7g.2xlarge", "m7g.4xlarge", "c7g.4xlarge"]
              }
            ]
          }
        ]
      },
      {
        stepNumber: 3,
        stepTitle: "Cluster Scaling & Lifecycle Governance",
        screenHeader: "EMR > Clusters > Create cluster > Cluster scaling & Lifecycle",
        breadcrumbs: ["Amazon EMR", "Clusters", "Create cluster", "Lifecycle"],
        infoAlert: {
          type: "info",
          title: "Closed-Loop Elasticity & Budget Safeguards",
          content: "Configures EMR Managed Scaling sampling YARN pending containers every 60 seconds and sets an automatic termination timer on idle clusters."
        },
        sections: [
          {
            sectionTitle: "Scaling and Lifecycle policies",
            description: "Define dynamic capacity bounds and automatic idle shutdown timers.",
            fields: [
              {
                id: "emr_managed_scaling",
                label: "Cluster scaling",
                awsParam: "ManagedScalingPolicy",
                type: "radio",
                recommendedValue: "EMR Managed Scaling (Min: 2 units, Max: 100 units)",
                options: [
                  {
                    value: "EMR Managed Scaling",
                    label: "EMR Managed Scaling (Recommended)",
                    recommended: true,
                    description: "Continuously samples YARN container pending ratios and dynamically resizes task fleets."
                  },
                  {
                    value: "Custom rules",
                    label: "Custom auto-scaling rules",
                    recommended: false,
                    description: "Static CloudWatch alarm thresholds that react slowly to bursty loads."
                  },
                  {
                    value: "Off",
                    label: "Off (Fixed cluster sizing)",
                    recommended: false,
                    description: "Fixed capacity continuously bills for unneeded nodes."
                  }
                ],
                whyOption: "EMR Managed Scaling monitors active YARN resource metrics (ContainerPendingRatio, AllocatedMemoryPercentage) every 60 seconds, scaling task nodes up within minutes during heavy shuffle stages and rapidly scaling down when queues clear.",
                alternatives: "Fixed sizing wastes thousands of dollars when jobs complete early; custom CloudWatch alarm scaling is slow and often misses short-lived burst stages.",
                costPerfImpact: "Reduces overall compute spend by 30-40% compared to static cluster sizing.",
                samplePayload: {
                  "ComputeLimits": {
                    "UnitType": "InstanceFleetUnits",
                    "MinimumCapacityUnits": 2,
                    "MaximumCapacityUnits": 100,
                    "MaximumOnDemandCapacityUnits": 4,
                    "MaximumCoreCapacityUnits": 4
                  }
                }
              },
              {
                id: "auto_termination",
                label: "Auto-termination",
                awsParam: "AutoTerminationPolicy",
                type: "toggle",
                recommendedValue: "Enabled (Timeout: 60 minutes)",
                whyOption: "Critical FinOps Guardrail: Automatically shuts down and terminates the EMR cluster after 60 minutes of zero active YARN applications. Prevents runaway bills if an engineer forgets to terminate an interactive cluster before the weekend.",
                alternatives: "Disabled auto-termination leaves idle clusters running for days or weeks, draining thousands of dollars in unmonitored compute charges.",
                costPerfImpact: "Prevents runaway weekend cluster billing incidents.",
                samplePayload: {
                  "IdleTimeout": 3600
                }
              },
              {
                id: "termination_protection",
                label: "Termination protection",
                awsParam: "TerminationProtected",
                type: "toggle",
                recommendedValue: "Disabled (for transient batch pipelines) / Enabled (for 24/7 clusters)",
                whyOption: "For transient batch pipelines orchestrated by AWS Step Functions or Apache Airflow, keep Disabled so orchestration tools can terminate the cluster cleanly upon job completion.",
                alternatives: "Enabling termination protection on transient pipelines blocks automated termination scripts, causing clusters to remain active indefinitely after jobs finish.",
                costPerfImpact: "Enables automated pipeline lifecycle management.",
                samplePayload: "false"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 4,
        stepTitle: "Software Settings & Centralized Glue Metastore",
        screenHeader: "EMR > Clusters > Create cluster > Software settings",
        breadcrumbs: ["Amazon EMR", "Clusters", "Create cluster", "Software settings"],
        infoAlert: {
          type: "warning",
          title: "Enterprise Metastore Integration",
          content: "Injects Hive and Spark configuration classifications binding EMR directly to the AWS Glue Data Catalog, replacing the ephemeral local Derby metastore."
        },
        sections: [
          {
            sectionTitle: "Software configuration JSON classifications",
            description: "JSON configuration classifying spark-defaults, hive-site, and emrfs-site properties.",
            fields: [
              {
                id: "glue_catalog_metastore",
                label: "AWS Glue Data Catalog integration (hive-site)",
                awsParam: "Configurations:hive-site",
                type: "code",
                recommendedValue: "com.amazonaws.glue.catalog.metastore.AWSGlueDataCatalogHiveClientFactory",
                whyOption: "Binds EMR Spark and Hive directly to the centralized AWS Glue Data Catalog. All tables created by EMR Spark jobs are instantly visible and queryable in Amazon Athena, AWS Glue, and Amazon Redshift Spectrum without manual schema synchronization.",
                alternatives: "Default embedded Derby metastore stores table definitions locally on the Primary node EC2 disk; when the cluster terminates, all catalog metadata is permanently lost!",
                costPerfImpact: "Enables persistent serverless catalog metadata sharing at zero infrastructure cost.",
                samplePayload: {
                  "Classification": "hive-site",
                  "Properties": {
                    "hive.metastore.client.factory.class": "com.amazonaws.glue.catalog.metastore.AWSGlueDataCatalogHiveClientFactory"
                  }
                }
              },
              {
                id: "spark_defaults_tuning",
                label: "Spark configuration flags (spark-defaults)",
                awsParam: "Configurations:spark-defaults",
                type: "code",
                recommendedValue: "Adaptive Query Execution (AQE) & Dynamic Allocation JSON",
                whyOption: "Configures Spark runtime flags: spark.sql.adaptive.enabled=true for dynamic shuffle partition coalescing, spark.dynamicAllocation.enabled=true for elastic executor management, and KryoSerializer for fast in-memory serialization.",
                alternatives: "Default un-tuned Spark configurations use static 200 shuffle partitions, causing massive task overhead on small datasets or out-of-memory spills on multi-terabyte datasets.",
                costPerfImpact: "Maximizes Graviton memory utilization and reduces shuffle stage runtimes by up to 35%.",
                samplePayload: [
                  {
                    "Classification": "spark-defaults",
                    "Properties": {
                      "spark.sql.adaptive.enabled": "true",
                      "spark.sql.adaptive.coalescePartitions.enabled": "true",
                      "spark.dynamicAllocation.enabled": "true",
                      "spark.serializer": "org.apache.spark.serializer.KryoSerializer",
                      "spark.driver.memory": "4g",
                      "spark.executor.memory": "14g",
                      "spark.executor.cores": "4",
                      "spark.executor.memoryOverhead": "2g"
                    }
                  },
                  {
                    "Classification": "emrfs-site",
                    "Properties": {
                      "fs.s3.multipart.th.put.byte.size": "104857600",
                      "fs.s3.multipart.part.size": "67108864",
                      "fs.s3.enable.multipart.uploads": "true"
                    }
                  }
                ]
              }
            ]
          }
        ]
      },
      {
        stepNumber: 5,
        stepTitle: "EMR on EKS Virtual Clusters & EMR Serverless",
        screenHeader: "EMR > Virtual clusters & EMR Serverless > Create application",
        breadcrumbs: ["Amazon EMR", "EMR Serverless", "Create application"],
        infoAlert: {
          type: "info",
          title: "Modern Containerized & Serverless Compute",
          content: "Configures EMR on EKS for shared Kubernetes clusters and EMR Serverless with pre-initialized worker pools and maximum capacity safety limits."
        },
        sections: [
          {
            sectionTitle: "EMR on EKS Virtual Cluster",
            description: "Map an EMR logical execution plane to an Amazon EKS Kubernetes namespace.",
            fields: [
              {
                id: "virtual_cluster_name",
                label: "Virtual cluster name",
                awsParam: "VirtualCluster:Name",
                type: "text",
                recommendedValue: "emr-eks-analytics-prod",
                whyOption: "Logical abstraction representing an EMR operational control plane mapped to a Kubernetes namespace in an existing Amazon EKS cluster.",
                alternatives: "Running dedicated EC2 clusters for every team causes massive compute idle waste and high management overhead.",
                costPerfImpact: "Enables multi-tenant sharing of physical Kubernetes nodes with Karpenter autoscaling.",
                samplePayload: "emr-eks-analytics-prod"
              },
              {
                id: "eks_cluster_name",
                label: "EKS cluster",
                awsParam: "VirtualCluster:ContainerProvider:Id",
                type: "select",
                recommendedValue: "prod-data-platform-eks-cluster",
                whyOption: "Consolidates compute infrastructure. Enables Spark jobs to share physical EC2 nodes with microservices, leveraging cluster autoscalers like Karpenter for rapid Graviton node provisioning.",
                alternatives: "Running isolated EC2 clusters for each team prevents resource sharing and increases total AWS bills.",
                costPerfImpact: "Improves overall cluster CPU and RAM utilization from ~30% to over 75%.",
                samplePayload: "prod-data-platform-eks-cluster"
              },
              {
                id: "kubernetes_namespace",
                label: "Namespace",
                awsParam: "VirtualCluster:ContainerProvider:Info:EksInfo:Namespace",
                type: "text",
                recommendedValue: "emr-workloads",
                whyOption: "Kubernetes namespace isolation allows applying strict CPU and Memory ResourceQuotas, network policies, and dedicated IAM Roles for Service Accounts (IRSA) per data workload.",
                alternatives: "Deploying workloads to the default namespace creates security risks and prevents fine-grained resource quota caps.",
                costPerfImpact: "Enforces multi-tenant compute quotas.",
                samplePayload: "emr-workloads"
              }
            ]
          },
          {
            sectionTitle: "EMR Serverless Application Configuration",
            description: "Provision on-demand serverless Spark with pre-warmed capacity and cost ceilings.",
            fields: [
              {
                id: "serverless_app_name",
                label: "Application name",
                awsParam: "Application:Name",
                type: "text",
                recommendedValue: "telemetry-serverless-spark-prod",
                whyOption: "Serverless Spark application eliminating all EC2 and Kubernetes cluster management overhead. Automatically scales workers up and down with data volume.",
                alternatives: "Managing persistent EC2 clusters requires patching AMIs, monitoring daemons, and tuning YARN node managers.",
                costPerfImpact: "Pay per vCPU-second only for active job processing.",
                samplePayload: "telemetry-serverless-spark-prod"
              },
              {
                id: "serverless_engine",
                label: "Type & Architecture",
                awsParam: "Application:Type / Architecture",
                type: "select",
                recommendedValue: "Spark 3.5.0 (emr-7.2.0, ARM64 Graviton)",
                options: [
                  { value: "Spark ARM64", label: "Spark 3.5.0 (ARM64 AWS Graviton)", recommended: true },
                  { value: "Spark x86_64", label: "Spark 3.5.0 (x86_64)", recommended: false },
                  { value: "Hive ARM64", label: "Hive (Legacy batch)", recommended: false }
                ],
                whyOption: "ARM64 Graviton architecture provides lower per-second vCPU and memory rates while improving Spark execution throughput.",
                alternatives: "x86_64 architecture incurs higher hourly compute rates for identical Spark processing loads.",
                costPerfImpact: "Direct 20% discount on serverless vCPU-hour rates.",
                samplePayload: "SPARK_ARM64"
              },
              {
                id: "pre_initialized_capacity",
                label: "Pre-initialized capacity (Hot standby workers)",
                awsParam: "InitialCapacity",
                type: "toggle",
                recommendedValue: "Enabled (Drivers: 2, Executors: 10)",
                whyOption: "Maintains a hot standby pool of pre-warmed workers in memory, delivering sub-second job start times for SLA-critical pipelines and event-driven triggers. Eliminates the 20 to 45-second worker boot latency.",
                alternatives: "Disabled pre-initialized capacity introduces a 20-45s cold start delay on every job submission.",
                costPerfImpact: "Incurs small idle capacity charge until auto-stop timeout fires.",
                samplePayload: {
                  "Driver": { "WorkerCount": 2, "WorkerConfiguration": { "Cpu": "2 vCPU", "Memory": "4 GB" } },
                  "Executor": { "WorkerCount": 10, "WorkerConfiguration": { "Cpu": "4 vCPU", "Memory": "16 GB" } }
                }
              },
              {
                id: "maximum_capacity_limits",
                label: "Maximum capacity limits (Budget protection)",
                awsParam: "MaximumCapacity",
                type: "code",
                recommendedValue: "vCPU: 400, Memory: 1600 GB, Disk: 2000 GB",
                whyOption: "Critical Cost Governance: Serverless engines scale automatically with input data volume. A rogue recursive job or sudden 100x traffic spike can spin up 10,000 workers, resulting in massive billing surprises. The maximum capacity ceiling acts as a hard safety governor.",
                alternatives: "Default unbounded limits allow runaway queries or infinite retry loops to spin up thousands of workers, causing devastating cloud billing spikes.",
                costPerfImpact: "Caps maximum possible financial exposure across all concurrent serverless jobs.",
                samplePayload: {
                  "Cpu": "400 vCPU",
                  "Memory": "1600 GB",
                  "Disk": "2000 GB"
                }
              },
              {
                id: "serverless_idle_timeout",
                label: "Auto-stop idle timeout",
                awsParam: "AutoStopConfiguration:IdleTimeoutMinutes",
                type: "number",
                recommendedValue: "15 minutes",
                whyOption: "When all jobs finish, workers become idle. After 15 minutes of inactivity, EMR Serverless stops the application and releases all pre-initialized resources, stopping billing completely.",
                alternatives: "Disabled auto-stop keeps pre-initialized standby capacity running and billing 24/7 even when no jobs are running.",
                costPerfImpact: "Eliminates overnight and weekend idle capacity charges.",
                samplePayload: "15"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 6,
        stepTitle: "Bootstrap Actions, Step Concurrency & Spot Resiliency",
        screenHeader: "Amazon EMR > Clusters > Create cluster > Bootstrap actions & Advanced step configuration",
        breadcrumbs: ["Amazon EMR", "Clusters", "Create cluster", "Bootstrap actions & Step concurrency"],
        infoAlert: {
          type: "info",
          title: "Automated Cluster Customization & High-Throughput Orchestration",
          content: "Automates cluster node customization via bootstrap shell scripts prior to daemon initialization, scales step concurrency up to 256 for parallel DAG job pipelines, and configures YARN graceful decommissioning for seamless Spot instance rebalance resilience."
        },
        sections: [
          {
            sectionTitle: "Bootstrap Actions & Node Initialization",
            description: "Run custom shell scripts on all cluster nodes before Hadoop and Spark daemons start.",
            fields: [
              {
                id: "emr_bootstrap_action_script",
                label: "Script location (S3 URI)",
                awsParam: "BootstrapActions:ScriptBootstrapAction:Path",
                type: "text",
                recommendedValue: "s3://company-lakehouse-bronze-prod-us-east-1/scripts/emr/bootstrap_init_spark_env.sh",
                whyOption: "Executes a bash script on all cluster nodes (master and core/task workers) before Hadoop, Spark, and YARN daemons start. Used to install OS packages ('yum install -y libffi-devel'), custom Python libraries ('pip install polars duckdb pyarrow'), configure custom system limits ('sysctl'), or inject enterprise CA certificates.",
                alternatives: "Installing dependencies manually after cluster boot fails on auto-scaled task nodes, causing Spark executor task crashes when distributed code encounters missing libraries.",
                costPerfImpact: "Guarantees 100% environment reproducibility across dynamically scaled worker nodes.",
                samplePayload: "s3://company-lakehouse-bronze-prod-us-east-1/scripts/emr/bootstrap_init_spark_env.sh"
              },
              {
                id: "emr_bootstrap_failure_action",
                label: "Action on failure",
                awsParam: "BootstrapActions:ScriptBootstrapAction:OnFailure",
                type: "radio",
                recommendedValue: "Terminate cluster (Prevent running with corrupted or missing dependencies)",
                options: [
                  {
                    value: "TERMINATE_CLUSTER",
                    label: "Terminate cluster (Prevent running with corrupted or missing dependencies)",
                    recommended: true,
                    description: "Fails fast and immediately terminates the cluster if the script exits with non-zero."
                  },
                  {
                    value: "CONTINUE",
                    label: "Continue (Ignore bootstrap failure and start daemons)",
                    recommended: false,
                    description: "Proceeds with cluster launch despite bootstrap failure."
                  }
                ],
                whyOption: "Fail-Fast Architecture: If a bootstrap script fails (e.g. invalid pip dependency, network timeout, corrupt script), immediately terminating the cluster prevents expensive multi-node EC2 clusters from sitting idle in an unusable state, and alerts the engineering team instantly.",
                alternatives: "Setting to Continue starts a degraded cluster where tasks randomly fail midway through a 4-hour batch job due to missing modules, wasting thousands of dollars in wasted compute.",
                costPerfImpact: "Prevents compute billing waste on non-functional, broken clusters.",
                samplePayload: "TERMINATE_CLUSTER"
              },
              {
                id: "emr_bootstrap_arguments",
                label: "Optional arguments",
                awsParam: "BootstrapActions:ScriptBootstrapAction:Args",
                type: "text",
                recommendedValue: "--environment=prod --enable-monitoring --custom-repo=https://pypi.corp.internal/simple",
                whyOption: "Passes runtime parameters to the bootstrap bash script, allowing a single parameterized bootstrap script to be shared across Dev, Staging, and Production clusters.",
                alternatives: "Maintaining duplicate bootstrap scripts for each environment causes configuration drift and deployment errors.",
                costPerfImpact: "Promotes infrastructure-as-code parameterization.",
                samplePayload: [
                  "--environment=prod",
                  "--enable-monitoring",
                  "--custom-repo=https://pypi.corp.internal/simple"
                ]
              }
            ]
          },
          {
            sectionTitle: "Step Concurrency & Execution Flow",
            description: "Scale parallel step execution for high-throughput pipeline orchestrators.",
            fields: [
              {
                id: "emr_step_concurrency",
                label: "Step concurrency (Concurrent running steps)",
                awsParam: "Cluster:StepConcurrencyLevel",
                type: "number",
                recommendedValue: "10 (Supports up to 256 parallel steps)",
                whyOption: "High-Throughput Orchestration: By default, EMR clusters run steps sequentially (concurrency = 1). When orchestrated via AWS Step Functions, Airflow, or Luigi, independent batch Spark jobs queued as EMR steps can run concurrently (up to 256), sharing cluster YARN resources and dramatically reducing pipeline turnaround time.",
                alternatives: "Leaving concurrency at 1 forces all steps into a single-file sequential queue, leaving massive multi-node clusters underutilized while jobs wait.",
                costPerfImpact: "Increases cluster resource utilization from 25% to 85%, cutting total cluster run hours and AWS EC2 spend by over 40%.",
                samplePayload: 10
              },
              {
                id: "emr_step_execution_failure_action",
                label: "Step failure action",
                awsParam: "StepConfig:ActionOnFailure",
                type: "radio",
                recommendedValue: "CONTINUE (Allow remaining independent concurrent steps to proceed)",
                options: [
                  {
                    value: "CONTINUE",
                    label: "CONTINUE (Allow remaining independent concurrent steps to proceed)",
                    recommended: true,
                    description: "Only the failed step is marked as FAILED; other steps continue running."
                  },
                  {
                    value: "TERMINATE_CLUSTER",
                    label: "TERMINATE_CLUSTER (Shut down cluster immediately on step failure)",
                    recommended: false,
                    description: "Abruptly tears down the entire cluster on step error."
                  },
                  {
                    value: "CANCEL_AND_WAIT",
                    label: "CANCEL_AND_WAIT (Cancel pending steps but leave cluster running)",
                    recommended: false,
                    description: "Cancels remaining steps."
                  }
                ],
                whyOption: "In multi-tenant or concurrent step architectures where multiple independent DAG branches run side-by-side, a single failed step in domain A should not terminate the cluster or cancel unrelated jobs in domain B.",
                alternatives: "TERMINATE_CLUSTER aborts all other running concurrent steps, destroying in-flight work and forcing expensive job restarts.",
                costPerfImpact: "Isolates job failures and preserves progress of successful concurrent steps.",
                samplePayload: "CONTINUE"
              }
            ]
          },
          {
            sectionTitle: "Spot Resiliency & Graceful Decommissioning",
            description: "Survive EC2 Spot interruptions without job restarts or shuffle data loss.",
            fields: [
              {
                id: "emr_graceful_decommissioning",
                label: "Graceful decommissioning for YARN NodeManagers",
                awsParam: "YarnConfiguration:yarn.resourcemanager.decommissioning.timeout",
                type: "toggle",
                recommendedValue: "Enabled (Timeout: 300 seconds / 5 minutes)",
                whyOption: "Critical Spot Resiliency: When AWS issues an EC2 Spot Instance 2-minute termination warning or rebalance recommendation, YARN gracefully stops routing new tasks to the node, waits for active tasks to finish, and migrates intermediate Spark shuffle data to surviving nodes before the EC2 instance terminates.",
                alternatives: "Immediate hard termination abruptly kills running containers, resulting in Spark shuffle fetch failures (FetchFailedException), task retries, and eventual stage/job failure.",
                costPerfImpact: "Delivers up to 90% cost savings using Spot instances without sacrificing pipeline reliability or triggering job restarts.",
                samplePayload: "300"
              },
              {
                id: "emr_spot_allocation_strategy_resilience",
                label: "Spot allocation strategy & Capacity-optimized fallback",
                awsParam: "InstanceFleets:SpotAllocationStrategy",
                type: "select",
                recommendedValue: "Capacity-optimized (Deepest EC2 spot pool selection)",
                options: [
                  {
                    value: "capacity-optimized",
                    label: "Capacity-optimized (Deepest EC2 spot pool selection)",
                    recommended: true,
                    description: "Provisions from the Spot pools with the greatest available EC2 capacity."
                  },
                  {
                    value: "price-capacity-optimized",
                    label: "Price-capacity-optimized",
                    recommended: false,
                    description: "Considers both price and capacity."
                  },
                  {
                    value: "lowest-price",
                    label: "Lowest-price (Legacy)",
                    recommended: false,
                    description: "Selects the cheapest pool regardless of interruption risk."
                  }
                ],
                whyOption: "Inspects real-time EC2 capacity across all configured instance types in the fleet (e.g. r6g.4xlarge, r6gd.4xlarge, r7g.4xlarge) and provisions nodes from the deepest available Spot pool. Reduces Spot interruption rates by up to 75% compared to the lowest-price strategy.",
                alternatives: "Lowest-price strategy frequently selects volatile Spot pools with impending interruptions, leading to cascading node terminations during peak market hours.",
                costPerfImpact: "Minimizes Spot rebalances and avoids costly task rework.",
                samplePayload: "capacity-optimized"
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
