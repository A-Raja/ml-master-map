/**
 * AWS Data Engineering Service Registry & Data Store
 * Provides central registration, query, and search capabilities across all AWS services.
 */

(function () {
  'use strict';

  // Master Category Definitions
  const CATEGORIES = [
    {
      id: "storage",
      name: "Core Storage & Lake",
      icon: "database",
      services: ["s3", "lakeformation"],
      description: "Foundational object storage, lakehouse partitioning, and granular data lake governance."
    },
    {
      id: "etl",
      name: "Catalog & ETL",
      icon: "layers",
      services: ["glue", "emr"],
      description: "Metadata cataloging, schema crawlers, distributed Spark/Ray jobs, and big data clusters."
    },
    {
      id: "query",
      name: "Query & Analytics",
      icon: "search",
      services: ["athena", "redshift"],
      description: "Serverless ad-hoc SQL lake queries and petabyte-scale cloud data warehousing."
    },
    {
      id: "streaming",
      name: "Streaming & Ingestion",
      icon: "activity",
      services: ["kinesis_streams", "kinesis_firehose", "msk", "dms", "datasync"],
      description: "Real-time event streaming, continuous CDC database replication, and hybrid file synchronization."
    },
    {
      id: "security",
      name: "Orchestration, Compute & Security",
      icon: "shield",
      services: ["lambda", "stepfunctions", "iam", "kms", "vpc_endpoints"],
      description: "Serverless DAG orchestration, micro-batching compute, least-privilege IAM, envelope KMS encryption, and PrivateLink networking."
    }
  ];

  // Base Service Metadata Registry
  const SERVICE_METADATA = {
    s3: {
      id: "s3",
      title: "Amazon S3",
      fullTitle: "Amazon Simple Storage Service (S3)",
      category: "storage",
      categoryName: "Core Storage & Lake",
      icon: "s3",
      summary: "End-to-end data lake object storage: bucket naming, KMS SSE-KMS encryption, lifecycle transitions, S3 Object Ownership, and Gateway endpoints.",
      consolePath: "Amazon S3 > Buckets > Create bucket",
      stepCount: 8,
      fieldCount: 42
    },
    lakeformation: {
      id: "lakeformation",
      title: "AWS Lake Formation",
      fullTitle: "AWS Lake Formation Data Lake Governance",
      category: "storage",
      categoryName: "Core Storage & Lake",
      icon: "lakeformation",
      summary: "Centralized data lake security: LF-Tags, database and table grants, column and cell-level filtering, data filter expressions, and RAM cross-account shares.",
      consolePath: "AWS Lake Formation > Data lake permissions > Grant",
      stepCount: 6,
      fieldCount: 28
    },
    glue: {
      id: "glue",
      title: "AWS Glue",
      fullTitle: "AWS Glue (Catalog, Crawlers & Spark ETL)",
      category: "etl",
      categoryName: "Catalog & ETL",
      icon: "glue",
      summary: "Serverless data integration: Glue Data Catalog, automated schema crawlers, Spark G.1X/G.2X worker provisioning, job bookmarks, and EventBridge triggers.",
      consolePath: "AWS Glue > ETL jobs > Script editor / Visual ETL",
      stepCount: 8,
      fieldCount: 43
    },
    emr: {
      id: "emr",
      title: "Amazon EMR",
      fullTitle: "Amazon EMR (EC2, EKS & Serverless)",
      category: "etl",
      categoryName: "Catalog & ETL",
      icon: "emr",
      summary: "Enterprise big data compute: Instance fleets, Graviton worker nodes, Spot allocation strategies, custom Spark configurations, and Lake Formation integration.",
      consolePath: "Amazon EMR > Clusters > Create cluster",
      stepCount: 6,
      fieldCount: 33
    },
    athena: {
      id: "athena",
      title: "Amazon Athena",
      fullTitle: "Amazon Athena (Trino Engine v3)",
      category: "query",
      categoryName: "Query & Analytics",
      icon: "athena",
      summary: "Interactive serverless SQL: Athena Engine version 3, Workgroup query limits, S3 output encryption, partition projection, and AWS Glue catalog integration.",
      consolePath: "Amazon Athena > Workgroups > Create workgroup",
      stepCount: 4,
      fieldCount: 18
    },
    redshift: {
      id: "redshift",
      title: "Amazon Redshift",
      fullTitle: "Amazon Redshift (Serverless & Provisioned RA3)",
      category: "query",
      categoryName: "Query & Analytics",
      icon: "redshift",
      summary: "Cloud analytics warehouse: Serverless Workgroups/Namespaces, base RPUs, RA3 managed storage, Redshift Spectrum external tables, and VPC routing.",
      consolePath: "Amazon Redshift > Serverless dashboard > Create workgroup",
      stepCount: 5,
      fieldCount: 24
    },
    kinesis_streams: {
      id: "kinesis_streams",
      title: "Amazon Kinesis Data Streams",
      fullTitle: "Amazon Kinesis Data Streams",
      category: "streaming",
      categoryName: "Streaming & Ingestion",
      icon: "kinesis",
      summary: "Real-time streaming ingestion: On-demand vs provisioned capacity modes, 365-day retention policies, Enhanced Fan-Out (EFO) HTTP/2 consumers, and KMS encryption.",
      consolePath: "Amazon Kinesis > Data streams > Create data stream",
      stepCount: 4,
      fieldCount: 18
    },
    kinesis_firehose: {
      id: "kinesis_firehose",
      title: "Amazon Data Firehose",
      fullTitle: "Amazon Data Firehose (formerly Kinesis Firehose)",
      category: "streaming",
      categoryName: "Streaming & Ingestion",
      icon: "firehose",
      summary: "Continuous streaming delivery: Buffer sizing (128MB / 300s anti-small-file optimization), inline Lambda JSON transformation, Apache Parquet conversion, and S3 error logging.",
      consolePath: "Amazon Data Firehose > Delivery streams > Create delivery stream",
      stepCount: 5,
      fieldCount: 22
    },
    msk: {
      id: "msk",
      title: "Amazon MSK",
      fullTitle: "Amazon Managed Streaming for Apache Kafka (MSK)",
      category: "streaming",
      categoryName: "Streaming & Ingestion",
      icon: "msk",
      summary: "Managed Apache Kafka: Provisioned multi-AZ brokers, Kafka 3.6+, EBS tiered storage, SASL/SCRAM and IAM client authentication, and MSK Connect connectors.",
      consolePath: "Amazon MSK > Clusters > Create cluster",
      stepCount: 5,
      fieldCount: 24
    },
    dms: {
      id: "dms",
      title: "AWS DMS",
      fullTitle: "AWS Database Migration Service (DMS)",
      category: "streaming",
      categoryName: "Streaming & Ingestion",
      icon: "dms",
      summary: "Database replication & CDC: Multi-AZ replication instances, PostgreSQL/Oracle endpoints, S3 target CDC parquet formatting, and LOB handling settings.",
      consolePath: "AWS DMS > Database migration tasks > Create task",
      stepCount: 5,
      fieldCount: 22
    },
    datasync: {
      id: "datasync",
      title: "AWS DataSync",
      fullTitle: "AWS DataSync",
      category: "streaming",
      categoryName: "Streaming & Ingestion",
      icon: "datasync",
      summary: "High-speed hybrid data transfer: PrivateLink VPC agent activation, NFS/SMB on-prem locations, S3 lake destinations, verify-data-integrity modes, and bandwidth caps.",
      consolePath: "AWS DataSync > Tasks > Create task",
      stepCount: 4,
      fieldCount: 18
    },
    lambda: {
      id: "lambda",
      title: "AWS Lambda",
      fullTitle: "AWS Lambda (Serverless Compute & Micro-ETL)",
      category: "security",
      categoryName: "Orchestration, Compute & Security",
      icon: "lambda",
      summary: "Event-driven ETL compute: Python 3.12 / Java 21 runtimes, Graviton2 arm64 architecture, 10GB ephemeral /tmp staging, Hyperplane VPC ENIs, and Kinesis triggers.",
      consolePath: "AWS Lambda > Functions > Create function",
      stepCount: 6,
      fieldCount: 28
    },
    stepfunctions: {
      id: "stepfunctions",
      title: "AWS Step Functions",
      fullTitle: "AWS Step Functions (Workflow Studio & ASL DAGs)",
      category: "security",
      categoryName: "Orchestration, Compute & Security",
      icon: "stepfunctions",
      summary: "Enterprise data pipeline orchestration: Standard workflows, Workflow Studio, Glue/EMR/Athena .sync integrations, exponential backoff retries, and Distributed Map.",
      consolePath: "AWS Step Functions > State machines > Create state machine",
      stepCount: 5,
      fieldCount: 24
    },
    iam: {
      id: "iam",
      title: "AWS IAM",
      fullTitle: "AWS Identity and Access Management (IAM)",
      category: "security",
      categoryName: "Orchestration, Compute & Security",
      icon: "iam",
      summary: "Security foundation: Trust relationships for Glue/EMR/Redshift service principals, customer managed policies, permission boundaries, and s3:prefix condition keys.",
      consolePath: "AWS IAM > Roles > Create role",
      stepCount: 4,
      fieldCount: 20
    },
    kms: {
      id: "kms",
      title: "AWS KMS",
      fullTitle: "AWS Key Management Service (KMS)",
      category: "security",
      categoryName: "Orchestration, Compute & Security",
      icon: "kms",
      summary: "Envelope encryption: Symmetric SYMMETRIC_DEFAULT keys, multi-service cross-engine key policy for S3/Glue/Athena/Redshift, and automatic key rotation.",
      consolePath: "AWS KMS > Customer managed keys > Create key",
      stepCount: 5,
      fieldCount: 18
    },
    vpc_endpoints: {
      id: "vpc_endpoints",
      title: "VPC Endpoints",
      fullTitle: "AWS VPC Endpoints & PrivateLink",
      category: "security",
      categoryName: "Orchestration, Compute & Security",
      icon: "vpc_endpoints",
      summary: "Private lakehouse networking: $0/GB S3 Gateway endpoints, route table injection, PrivateLink Interface endpoints for Glue/KMS/Lambda, and Private DNS resolution.",
      consolePath: "VPC > Virtual private cloud > Endpoints > Create endpoint",
      stepCount: 5,
      fieldCount: 20
    }
  };

  // Modern Data Architecture Topology Graph Definition
  const TOPOLOGY_DATA = {
    phases: [
      { id: "all", name: "Full Architecture" },
      { id: "ingestion", name: "Streaming & Ingestion" },
      { id: "storage", name: "Lakehouse Storage" },
      { id: "etl", name: "Catalog & Processing" },
      { id: "analytics", name: "Serving & Analytics" },
      { id: "security", name: "Security & Orchestration" }
    ],
    stages: [
      {
        id: "stage_ingestion",
        name: "1. Ingestion Sources & CDC",
        phase: "ingestion",
        services: ["dms", "datasync", "kinesis_streams", "msk"]
      },
      {
        id: "stage_buffer",
        name: "2. Streaming Buffer & Delivery",
        phase: "ingestion",
        services: ["kinesis_firehose"]
      },
      {
        id: "stage_storage",
        name: "3. Lakehouse Storage & Governance",
        phase: "storage",
        services: ["s3", "lakeformation"]
      },
      {
        id: "stage_etl",
        name: "4. Catalog & Processing",
        phase: "etl",
        services: ["glue", "emr"]
      },
      {
        id: "stage_serving",
        name: "5. Serving & Cloud Warehouse",
        phase: "analytics",
        services: ["athena", "redshift"]
      }
    ],
    foundationalSecurity: [
      { id: "iam", name: "AWS IAM", role: "Service Principals & Least-Privilege Policies" },
      { id: "kms", name: "AWS KMS", role: "Symmetric Envelope Encryption & Key Policy" },
      { id: "vpc_endpoints", name: "VPC Endpoints", role: "$0 S3 Gateway + PrivateLink ENIs" },
      { id: "lambda", name: "AWS Lambda", role: "Micro-ETL, Event Triggers & Catalog Sync" },
      { id: "stepfunctions", name: "AWS Step Functions", role: "DAG Orchestration, Retries & Distributed Map" }
    ]
  };

  // Internal Service Data Store (rich walkthrough datasets)
  const serviceStore = {};

  // Registry Public Object
  const AWS_DE_REGISTRY = {
    categories: CATEGORIES,
    metadata: SERVICE_METADATA,
    services: serviceStore,

    /**
     * Registers or updates a full service walkthrough dataset.
     * @param {Object} serviceData 
     */
    registerService(serviceData) {
      if (!serviceData || !serviceData.id) {
        console.error("Invalid service data registered: missing id", serviceData);
        return;
      }
      serviceStore[serviceData.id] = serviceData;
      
      // Update metadata step count if available
      if (SERVICE_METADATA[serviceData.id] && Array.isArray(serviceData.steps)) {
        SERVICE_METADATA[serviceData.id].stepCount = serviceData.steps.length;
        let fieldCount = 0;
        serviceData.steps.forEach(step => {
          if (Array.isArray(step.sections)) {
            step.sections.forEach(sec => {
              if (Array.isArray(sec.fields)) {
                fieldCount += sec.fields.length;
              }
            });
          }
        });
        if (fieldCount > 0) {
          SERVICE_METADATA[serviceData.id].fieldCount = fieldCount;
        }
      }

      // Dispatch change event for subscribers
      if (typeof window !== 'undefined' && window.dispatchEvent) {
        window.dispatchEvent(new CustomEvent('aws_de_service_registered', { detail: { serviceId: serviceData.id } }));
      }
    },

    /**
     * Retrieves full service data or generates a fallback schema from metadata.
     * @param {string} serviceId 
     * @returns {Object}
     */
    getService(serviceId) {
      if (serviceStore[serviceId]) {
        return serviceStore[serviceId];
      }

      // Check if authoritative fixtures or datasets are available in global context
      if (typeof window !== 'undefined' && window.TestFixtures && window.TestFixtures.fixtures && window.TestFixtures.fixtures[serviceId]) {
        return window.TestFixtures.fixtures[serviceId];
      }
      
      const meta = SERVICE_METADATA[serviceId];
      if (!meta) return null;

      // Return starter walkthrough shell if rich dataset is not yet registered
      return {
        id: meta.id,
        title: meta.title,
        fullTitle: meta.fullTitle,
        category: meta.categoryName,
        categoryId: meta.category,
        summary: meta.summary,
        consolePath: meta.consolePath,
        steps: [
          {
            stepNumber: 1,
            stepTitle: "Overview & Console Initialization",
            screenHeader: `${meta.title} > Overview & Configuration`,
            breadcrumbs: [meta.categoryName, meta.title, "Getting Started"],
            infoAlert: {
              type: "info",
              title: "Data Engineering Architecture Pattern",
              content: `This console walkthrough guides you through production-grade configuration for ${meta.fullTitle} adhering to AWS Well-Architected Data & Analytics standards.`
            },
            sections: [
              {
                sectionTitle: "Console Entry & Configuration Parameters",
                description: "Primary configuration boundaries and initial service provisioning.",
                fields: [
                  {
                    id: `${meta.id}_config_mode`,
                    label: "Configuration Standard",
                    awsParam: "DeploymentProfile",
                    type: "radio",
                    recommendedValue: "Production Lakehouse Architecture",
                    whyOption: `Pre-configures security boundaries, encryption, and scaling parameters matching enterprise data lake best practices for ${meta.title}.`,
                    alternatives: [
                      {
                        choice: "Quick default settings",
                        consequence: "Omits explicit encryption keys, fine-grained access policies, and scalable worker allocations.",
                        verdict: "Anti-pattern for production enterprise lakehouses"
                      }
                    ],
                    costPerfImpact: "Ensures predictable cost and eliminates compute throttling under heavy concurrent data pipelines."
                  }
                ]
              }
            ]
          }
        ]
      };
    },

    /**
     * Checks if a service ID exists in the registry.
     */
    hasService(serviceId) {
      if (!serviceId || typeof serviceId !== 'string') return false;
      return Object.prototype.hasOwnProperty.call(this.metadata || SERVICE_METADATA, serviceId);
    },

    /**
     * Returns list of all service metadata items.
     */
    getAllServices() {
      return Object.values(SERVICE_METADATA);
    },

    /**
     * Returns the 5 categories.
     */
    getCategories() {
      return CATEGORIES;
    },

    /**
     * Returns topology data for architecture map.
     */
    getTopologyData() {
      return TOPOLOGY_DATA;
    },

    /**
     * Searches services, steps, fields, and rationales.
     * @param {string} rawQuery 
     * @returns {Array} Search result items
     */
    searchServices(rawQuery) {
      if (!rawQuery || typeof rawQuery !== 'string') return [];
      const query = rawQuery.trim().toLowerCase();
      if (!query) return [];

      const results = [];

      Object.keys(SERVICE_METADATA).forEach(serviceId => {
        const meta = SERVICE_METADATA[serviceId];
        const fullService = this.getService(serviceId);

        // 1. Match service title / summary
        const titleMatch = meta.title.toLowerCase().includes(query) || meta.fullTitle.toLowerCase().includes(query);
        const summaryMatch = meta.summary.toLowerCase().includes(query);

        if (titleMatch || summaryMatch) {
          results.push({
            type: "service",
            serviceId: meta.id,
            serviceTitle: meta.title,
            category: meta.categoryName,
            stepNumber: 1,
            title: meta.fullTitle,
            snippet: meta.summary,
            matchField: titleMatch ? "Service Title" : "Service Overview"
          });
        }

        // 2. Match within steps and fields
        if (fullService && Array.isArray(fullService.steps)) {
          fullService.steps.forEach(step => {
            const stepTitleMatch = step.stepTitle && step.stepTitle.toLowerCase().includes(query);
            if (stepTitleMatch) {
              results.push({
                type: "step",
                serviceId: meta.id,
                serviceTitle: meta.title,
                category: meta.categoryName,
                stepNumber: step.stepNumber,
                title: `${meta.title} - Step ${step.stepNumber}: ${step.stepTitle}`,
                snippet: step.screenHeader || step.stepTitle,
                matchField: "Step Title"
              });
            }

            if (Array.isArray(step.sections)) {
              step.sections.forEach(section => {
                if (Array.isArray(section.fields)) {
                  section.fields.forEach(field => {
                    const labelMatch = field.label && field.label.toLowerCase().includes(query);
                    const paramMatch = field.awsParam && field.awsParam.toLowerCase().includes(query);
                    const valMatch = field.recommendedValue && String(field.recommendedValue).toLowerCase().includes(query);
                    const whyMatch = field.whyOption && field.whyOption.toLowerCase().includes(query);
                    let altMatch = false;

                    if (typeof field.alternatives === 'string') {
                      altMatch = field.alternatives.toLowerCase().includes(query);
                    } else if (Array.isArray(field.alternatives)) {
                      altMatch = field.alternatives.some(a => 
                        (a.choice && a.choice.toLowerCase().includes(query)) ||
                        (a.consequence && a.consequence.toLowerCase().includes(query))
                      );
                    }

                    if (labelMatch || paramMatch || valMatch || whyMatch || altMatch) {
                      let snippet = "";
                      let matchField = "Configuration";
                      if (whyMatch) {
                        snippet = field.whyOption;
                        matchField = "DE Rationale ('Why this option?')";
                      } else if (altMatch) {
                        snippet = typeof field.alternatives === 'string' ? field.alternatives : field.alternatives[0].consequence;
                        matchField = "Alternative Choices";
                      } else if (valMatch) {
                        snippet = `Recommended: ${field.recommendedValue}`;
                        matchField = "Recommended Value";
                      } else {
                        snippet = `Field: ${field.label} (${field.awsParam || field.type})`;
                        matchField = "Field Label";
                      }

                      results.push({
                        type: "field",
                        serviceId: meta.id,
                        serviceTitle: meta.title,
                        category: meta.categoryName,
                        stepNumber: step.stepNumber,
                        fieldId: field.id,
                        title: `${meta.title} > ${field.label}`,
                        snippet: snippet,
                        matchField: matchField
                      });
                    }
                  });
                }
              });
            }
          });
        }
      });

      return results;
    }
  };

  // Expose globally
  window.AWS_DE_REGISTRY = AWS_DE_REGISTRY;
})();
