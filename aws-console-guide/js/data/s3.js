/**
 * Amazon S3 (Simple Storage Service) - Interactive Console Walkthrough Dataset
 * Authoritative Enterprise Data Lake & Lakehouse Object Storage Specification
 * Source: AWS Management Console & spec_miner_1 architectural report
 */

(function () {
  'use strict';

  const serviceData = {
    id: "s3",
    title: "Amazon S3",
    fullTitle: "Amazon Simple Storage Service (S3)",
    category: "Core Storage & Lake",
    categoryId: "storage",
    icon: "s3",
    summary: "Exhaustive click-by-click console guide for modern data lake object storage: bucket provisioning, SSE-KMS CMK envelope encryption with Bucket Keys, intelligent tiering & multipart lifecycle garbage collection, bucket owner enforced ownership, TLS/VPC endpoint policies, and S3 Object Lambda.",
    consolePath: "Amazon S3 > Buckets > Create bucket",
    steps: [
      {
        stepNumber: 1,
        stepTitle: "General Configuration & Bucket Type",
        screenHeader: "Create bucket > General configuration",
        breadcrumbs: ["Amazon S3", "Buckets", "Create bucket"],
        infoAlert: {
          type: "info",
          title: "Data Lake Storage Foundation",
          content: "Configures foundational bucket identity, multi-AZ durability boundaries, and eliminates legacy Access Control List (ACL) security anti-patterns."
        },
        sections: [
          {
            sectionTitle: "General configuration",
            description: "Define global bucket identity and storage boundaries for data lake tiers.",
            fields: [
              {
                id: "bucket_type",
                label: "Bucket type",
                awsParam: "BucketType",
                type: "radio",
                recommendedValue: "General purpose",
                options: [
                  {
                    value: "General purpose",
                    label: "General purpose",
                    recommended: true,
                    description: "Standard multi-AZ data lakehouse storage supporting all tiers, lifecycles, and engines."
                  },
                  {
                    value: "Directory",
                    label: "Directory (S3 Express One Zone)",
                    recommended: false,
                    description: "Single-AZ high-speed directory storage optimized for sub-10ms latency."
                  }
                ],
                whyOption: "General purpose provides 99.999999999% (11 9s) durability across 3 or more Availability Zones, multi-tier lifecycle transitions, and full AWS Lake Formation, Athena, and Glue catalog support. Snappy Parquet columnar compression for analytics data files achieves maximum cost efficiency in this tier.",
                alternatives: "Directory type (S3 Express One Zone) provides single-digit millisecond latency for Spark shuffle scratchpads or Iceberg write buffers, but is locked to a single AZ, lacks tiering to Glacier, and costs ~10x more per GB storage.",
                costPerfImpact: "Ensures $0.023/GB base cost with automatic tiering eligibility down to $0.00099/GB.",
                samplePayload: null
              },
              {
                id: "bucket_name",
                label: "Bucket name",
                awsParam: "BucketName",
                type: "text",
                recommendedValue: "company-lakehouse-bronze-prod-us-east-1",
                whyOption: "Adheres to DNS naming conventions with lowercase letters, numbers, and hyphens. Critical Data Engineering Rule: Never use periods/dots (.) in bucket names because wildcard SSL certificates (*.s3.amazonaws.com) fail certificate validation, breaking HTTPS REST drivers in Spark, Athena, and Presto.",
                alternatives: "Non-compliant names fail DNS validation. Using periods causes TLS/SSL handshake failures in distributed Java/Scala clients and REST connectors across EMR and Glue.",
                costPerfImpact: "Prevents pipeline deployment failures and SSL handshake negotiation timeouts.",
                samplePayload: "company-lakehouse-bronze-prod-us-east-1"
              },
              {
                id: "aws_region",
                label: "AWS Region",
                awsParam: "LocationConstraint",
                type: "select",
                recommendedValue: "US East (N. Virginia) us-east-1",
                whyOption: "Co-locates lakehouse storage in the exact same AWS Region as EMR, Glue, Athena, and Redshift compute clusters, eliminating cross-region latency (20-80ms) and avoiding $0.02/GB inter-region data transfer egress costs.",
                alternatives: "Cross-region storage incurs severe network egress bills and high byte-range fetch latency, severely bottlenecking distributed Parquet and ORC query performance.",
                costPerfImpact: "Saves $20.00 per TB in cross-region network egress charges for all analytics queries.",
                samplePayload: "us-east-1"
              },
              {
                id: "copy_settings",
                label: "Copy settings from existing bucket",
                awsParam: "CopySettingsFromBucket",
                type: "select",
                recommendedValue: "None (Fresh production configuration)",
                whyOption: "Explicitly configuring all settings prevents inheriting stale or insecure development configurations like disabled KMS encryption or overly permissive bucket policies.",
                alternatives: "Copying settings from test buckets frequently clones insecure configurations such as missing Bucket Keys or disabled versioning into production.",
                costPerfImpact: "Guarantees zero-trust baseline configuration compliance.",
                samplePayload: null
              }
            ]
          },
          {
            sectionTitle: "Object Ownership",
            description: "Manage ownership of uploaded objects and Access Control List (ACL) enforcement.",
            fields: [
              {
                id: "object_ownership",
                label: "Object Ownership",
                awsParam: "OwnershipControls",
                type: "radio",
                recommendedValue: "ACLs disabled (recommended)",
                options: [
                  {
                    value: "ACLs disabled (recommended)",
                    label: "ACLs disabled (recommended) (BucketOwnerEnforced)",
                    recommended: true,
                    description: "All objects in this bucket are owned by the bucket owner account. ACLs are completely disabled."
                  },
                  {
                    value: "ACLs enabled",
                    label: "ACLs enabled (BucketOwnerPreferred or ObjectWriter)",
                    recommended: false,
                    description: "External object writers retain ownership and control permissions via legacy ACLs."
                  }
                ],
                whyOption: "Enforces BucketOwnerEnforced ownership. 100% of uploaded objects are owned automatically by the bucket owner account, eliminating legacy ACL fragmentation where external ETL ingestion accounts retain object control and block reads.",
                alternatives: "ACLs enabled (BucketOwnerPreferred or ObjectWriter) introduces legacy access control fragmentation where uploaders retain ownership, causing permission deadlocks when cross-account partners push data.",
                costPerfImpact: "Prevents operational blockage and pipeline failures caused by unreadable cross-account objects.",
                samplePayload: "BucketOwnerEnforced"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 2,
        stepTitle: "Security & Encryption Configuration",
        screenHeader: "Create bucket > Default encryption & Public access block",
        breadcrumbs: ["Amazon S3", "Buckets", "Create bucket", "Default encryption"],
        infoAlert: {
          type: "warning",
          title: "Cryptographic Protection & Cost Optimization",
          content: "Enforcing Customer Managed KMS Keys (SSE-KMS) alongside S3 Bucket Keys provides hardware-grade cryptographic governance while reducing KMS request costs by 99%."
        },
        sections: [
          {
            sectionTitle: "Default encryption",
            description: "Configure server-side encryption for lakehouse data at rest.",
            fields: [
              {
                id: "encryption_type",
                label: "Encryption type",
                awsParam: "ServerSideEncryptionConfiguration",
                type: "radio",
                recommendedValue: "Server-side encryption with AWS Key Management Service keys (SSE-KMS)",
                options: [
                  {
                    value: "SSE-S3",
                    label: "Amazon S3 managed keys (SSE-S3)",
                    recommended: false,
                    description: "Basic encryption at rest using AWS managed keys (AES-256)."
                  },
                  {
                    value: "SSE-KMS",
                    label: "Server-side encryption with AWS Key Management Service keys (SSE-KMS)",
                    recommended: true,
                    description: "FIPS 140-2 validated envelope encryption using Customer Managed Keys (CMK) with CloudTrail auditability."
                  },
                  {
                    value: "DSSE-KMS",
                    label: "Dual-layer server-side encryption with AWS KMS (DSSE-KMS)",
                    recommended: false,
                    description: "Dual independent cryptographic layers for top-secret defense compliance."
                  }
                ],
                whyOption: "Enforces cryptographic separation of duties. IAM principals cannot decrypt data lake files without explicit kms:Decrypt permissions on the KMS key policy, providing independent audit trails in CloudTrail.",
                alternatives: "SSE-S3 (AES256) lacks independent key-level audit logging, cannot enforce separate KMS decryption policies, and cannot support cross-account Lake Formation STS role trust.",
                costPerfImpact: "Complies with enterprise security requirements while maintaining envelope encryption.",
                samplePayload: "aws:kms"
              },
              {
                id: "kms_key_selection",
                label: "AWS KMS key",
                awsParam: "KMSMasterKeyId",
                type: "select",
                recommendedValue: "Choose from your AWS KMS keys (Customer Managed Key ARN)",
                options: [
                  {
                    value: "aws/s3",
                    label: "Default AWS managed key (aws/s3)",
                    recommended: false,
                    description: "Shared AWS-managed key cannot be shared cross-account or customized."
                  },
                  {
                    value: "Customer Managed Key",
                    label: "Customer Managed Key (CMK)",
                    recommended: true,
                    description: "Custom KMS key with custom key policy, annual rotation, and cross-account grant support."
                  }
                ],
                whyOption: "Customer Managed Keys (CMK) permit explicit cross-account role grants required by Lake Formation and external query engines. The default aws/s3 key cannot have its key policy modified and cannot be shared across AWS accounts.",
                alternatives: "AWS managed key (aws/s3) prevents cross-account data mesh access and disables customer-audited annual key rotation.",
                costPerfImpact: "$1.00/month per CMK provides full organizational compliance and multi-account data sharing.",
                samplePayload: "arn:aws:kms:us-east-1:012345678901:key/a1b2c3d4-e5f6-7890-abcd-1234567890ab"
              },
              {
                id: "bucket_key",
                label: "Bucket Key",
                awsParam: "BucketKeyEnabled",
                type: "toggle",
                recommendedValue: "Enable",
                whyOption: "Critical DE Cost Optimization: S3 Bucket Keys cache short-lived symmetric data keys in S3, reducing AWS KMS API request traffic by up to 99% ($0.03 per 10,000 calls). In big data scans of 100M Parquet files, KMS API bills drop from $3,000+ to under $30.",
                alternatives: "Disabling Bucket Keys triggers an individual KMS Decrypt API call for every Parquet footer and byte-range split read by Athena, EMR, or Glue, causing massive unexpected billing spikes.",
                costPerfImpact: "Saves up to 99% on AWS KMS API request fees ($0.03/10k requests).",
                samplePayload: "true"
              }
            ]
          },
          {
            sectionTitle: "Block Public Access settings for this bucket",
            description: "Master circuit breaker protecting analytical lake storage from unauthorized public exposure.",
            fields: [
              {
                id: "block_public_access",
                label: "Block all public access",
                awsParam: "PublicAccessBlockConfiguration",
                type: "toggle",
                recommendedValue: "Enabled (Block all public access)",
                whyOption: "Complete security circuit breaker against accidental data leaks. For data lakes storing customer, transactional, or analytical records, zero public access is mandatory. Cross-account access is mediated cleanly via IAM policies, Lake Formation, and VPC endpoints.",
                alternatives: "Disabling leaves lake vulnerable to accidental public bucket policies, unauthorized data harvesting, and regulatory non-compliance fines.",
                costPerfImpact: "Protects against catastrophic data breaches and millions of dollars in regulatory liability.",
                samplePayload: {
                  "BlockPublicAcls": true,
                  "IgnorePublicAcls": true,
                  "BlockPublicPolicy": true,
                  "RestrictPublicBuckets": true
                }
              },
              {
                id: "block_public_acls",
                label: "Block public access to buckets and objects granted through *new* ACLs",
                awsParam: "BlockPublicAcls",
                type: "checkbox",
                recommendedValue: "true",
                whyOption: "Rejects PUT requests specifying public ACL headers like x-amz-acl: public-read, protecting automated batch ingestion jobs from misconfigured writer scripts.",
                alternatives: "Unchecked allows rogue ingestion scripts to make individual files publicly accessible via upload headers.",
                costPerfImpact: "Enforces automated pipeline hygiene.",
                samplePayload: "true"
              },
              {
                id: "ignore_public_acls",
                label: "Block public access to buckets and objects granted through *any* ACLs",
                awsParam: "IgnorePublicAcls",
                type: "checkbox",
                recommendedValue: "true",
                whyOption: "Directs S3 to ignore any existing public ACLs on objects, rendering all objects private regardless of legacy metadata flags.",
                alternatives: "Unchecked exposes historically uploaded objects if ACLs were set to public.",
                costPerfImpact: "Eliminates historical security loopholes.",
                samplePayload: "true"
              },
              {
                id: "block_public_policy",
                label: "Block public access to buckets and objects granted through *new* public bucket policies",
                awsParam: "BlockPublicPolicy",
                type: "checkbox",
                recommendedValue: "true",
                whyOption: "Rejects any bucket policy that grants access to wildcard (* or Principal: *) or non-AWS principals.",
                alternatives: "Unchecked allows administrators or IaC pipelines to accidentally attach permissive public policies.",
                costPerfImpact: "Hard stop against policy misconfiguration.",
                samplePayload: "true"
              },
              {
                id: "restrict_public_buckets",
                label: "Block public and cross-account access granted through *any* public bucket policies",
                awsParam: "RestrictPublicBuckets",
                type: "checkbox",
                recommendedValue: "true",
                whyOption: "Restricts access to public buckets to only AWS services and authorized users within the bucket owner account.",
                alternatives: "Unchecked allows cross-account external accounts to access the bucket if a public policy exists.",
                costPerfImpact: "Enforces strict tenant isolation.",
                samplePayload: "true"
              }
            ]
          },
          {
            sectionTitle: "Bucket Versioning & Advanced Protection",
            description: "Protects historical object commits and safeguards against catastrophic data loss.",
            fields: [
              {
                id: "bucket_versioning",
                label: "Bucket Versioning",
                awsParam: "VersioningConfiguration",
                type: "radio",
                recommendedValue: "Enable",
                options: [
                  {
                    value: "Enable",
                    label: "Enable",
                    recommended: true,
                    description: "Maintains full version history for all uploaded, modified, and deleted objects."
                  },
                  {
                    value: "Disable",
                    label: "Disable",
                    recommended: false,
                    description: "Objects overwritten or deleted are permanently destroyed immediately."
                  }
                ],
                whyOption: "Protects Bronze/Silver data lakes against accidental overwrites, malicious deletions, and failed pipeline mutations. Required for S3 Object Lock, Cross-Region Replication, and ACID delta compaction safety.",
                alternatives: "Disabling versioning permanently destroys overwritten analytical partitions when upstream pipelines re-run with flawed logic.",
                costPerfImpact: "Controlled via automated Lifecycle rules to prevent unconstrained noncurrent storage growth.",
                samplePayload: "Enabled"
              },
              {
                id: "object_lock",
                label: "Object Lock",
                awsParam: "ObjectLockConfiguration",
                type: "radio",
                recommendedValue: "Disable (Data Lake Tables) / Enable (Audit Log WORM)",
                options: [
                  {
                    value: "Disable",
                    label: "Disable",
                    recommended: true,
                    description: "Standard data lake tables supporting partition compaction, vacuuming, and updates."
                  },
                  {
                    value: "Enable",
                    label: "Enable",
                    recommended: false,
                    description: "Write-Once-Read-Many (WORM) immutable compliance storage (SEC 17a-4 / FINRA)."
                  }
                ],
                whyOption: "For production analytics tables (Parquet, Iceberg, Delta Lake), keep Disabled; otherwise, partition updates, schema evolutions, and compactions will fail with AccessDenied. For immutable raw regulatory audit buckets, enable in Compliance mode.",
                alternatives: "Enabling Object Lock on analytical tables completely breaks Iceberg snapshot expiration, Delta VACUUM, and partition overwrites.",
                costPerfImpact: "Avoids write failure lockups and pipeline breakage.",
                samplePayload: "Disabled"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 3,
        stepTitle: "Lifecycle Rules & Garbage Collection",
        screenHeader: "Amazon S3 > Buckets > [bucket-name] > Management > Create lifecycle rule",
        breadcrumbs: ["Amazon S3", "Buckets", "Management", "Lifecycle rules", "Create rule"],
        infoAlert: {
          type: "info",
          title: "Multi-Tier Automated Cost Optimization",
          content: "Automatically migrates ageing lake partitions to lower-cost storage classes and permanently purges orphaned multipart upload chunks left behind by failed Spark jobs."
        },
        sections: [
          {
            sectionTitle: "Rule Scope & Filtering",
            description: "Define which objects and prefixes are governed by automated storage transitions.",
            fields: [
              {
                id: "lifecycle_rule_name",
                label: "Lifecycle rule name",
                awsParam: "RuleName",
                type: "text",
                recommendedValue: "enterprise-datalake-tiering-and-cleanup-rule",
                whyOption: "Descriptive name indicating tiering and cleanup responsibilities for transparent infrastructure audits.",
                alternatives: "Ambiguous names obscure lifecycle intent during cross-team storage governance reviews.",
                costPerfImpact: "Simplifies governance auditing.",
                samplePayload: "enterprise-datalake-tiering-and-cleanup-rule"
              },
              {
                id: "rule_scope",
                label: "Choose a rule scope",
                awsParam: "Filter",
                type: "radio",
                recommendedValue: "Limit the scope of this rule using one or more filters",
                options: [
                  {
                    value: "Limit the scope of this rule using one or more filters",
                    label: "Limit the scope of this rule using one or more filters",
                    recommended: true,
                    description: "Applies rule only to designated prefix paths and minimum object size boundaries."
                  },
                  {
                    value: "Apply to all objects in the bucket",
                    label: "Apply to all objects in the bucket",
                    recommended: false,
                    description: "Blunt global rule affecting every prefix indiscriminately."
                  }
                ],
                whyOption: "Enforces prefix-specific tiering (e.g., telemetry/raw/) and mandates a 128 KB minimum object size filter to avoid S3 Standard-IA / Glacier 128KB minimum billable padding penalties.",
                alternatives: "Applying globally without size filters forces small files (<128 KB) into Standard-IA, causing S3 to bill for 128 KB of capacity and dramatically inflating bills.",
                costPerfImpact: "Prevents small-file billing penalties on high-frequency streaming ingest.",
                samplePayload: "telemetry/raw/"
              },
              {
                id: "min_object_size",
                label: "Minimum object size",
                awsParam: "ObjectSizeGreaterThan",
                type: "number",
                recommendedValue: "131072 (128 KB)",
                whyOption: "Crucial DE Anti-Trap Rule: S3 Standard-IA, Glacier Instant Retrieval, and Intelligent-Tiering enforce a 128 KB minimum billable capacity. Filtering out objects < 128 KB ensures only appropriately sized Parquet files transition.",
                alternatives: "Omitting the 128 KB minimum size causes thousands of 1 KB JSON/CSV chunks to be billed as 128 KB each, increasing storage costs by up to 100x.",
                costPerfImpact: "Eliminates phantom storage charges for sub-128 KB objects.",
                samplePayload: "131072"
              }
            ]
          },
          {
            sectionTitle: "Storage Class Transitions & Expirations",
            description: "Define temporal boundaries for tiered storage classes and automatic data retirement.",
            fields: [
              {
                id: "transition_intelligent_tiering",
                label: "Transition current versions to S3 Intelligent-Tiering",
                awsParam: "Transition:INTELLIGENT_TIERING",
                type: "number",
                recommendedValue: "30 days",
                whyOption: "Automatically shifts unpredictable data lake partitions between Frequent Access ($0.023/GB), Infrequent Access ($0.0125/GB), and Archive Instant Access ($0.004/GB) without retrieval fees or operational overhead.",
                alternatives: "Static transition to Standard-IA incurs $0.01/GB data retrieval fees whenever downstream ad-hoc queries scan older partitions.",
                costPerfImpact: "Delivers 40-60% storage cost reduction on cold partitions with zero retrieval fees.",
                samplePayload: "30"
              },
              {
                id: "transition_glacier_ir",
                label: "Transition current versions to S3 Glacier Instant Retrieval",
                awsParam: "Transition:GLACIER_IR",
                type: "number",
                recommendedValue: "90 days",
                whyOption: "Provides sub-second retrieval latency for quarterly compliance and annual audit scans at $0.004/GB-mo (68% savings compared to Standard storage).",
                alternatives: "Glacier Flexible Retrieval requires 3 to 5 hours asynchronous restore API calls before queries can read objects, breaking interactive Athena and EMR pipelines.",
                costPerfImpact: "Cuts storage bill to $0.004/GB while maintaining interactive sub-second SQL queries.",
                samplePayload: "90"
              },
              {
                id: "cleanup_noncurrent_versions",
                label: "Permanently delete noncurrent versions of objects",
                awsParam: "NoncurrentVersionExpiration",
                type: "number",
                recommendedValue: "90 days",
                whyOption: "Garbage-collects old Parquet file versions generated by frequent pipeline overwrites and Delta/Iceberg compactions after 90 days, reclaiming storage while providing a 3-month disaster recovery rollback window.",
                alternatives: "Leaving noncurrent versions indefinitely causes storage costs to double or triple every year as incremental pipelines overwrite partitions.",
                costPerfImpact: "Caps storage growth and prevents unbounded billing inflation.",
                samplePayload: "90"
              },
              {
                id: "cleanup_incomplete_multipart",
                label: "Delete expired object delete markers or incomplete multipart uploads",
                awsParam: "AbortIncompleteMultipartUpload",
                type: "number",
                recommendedValue: "7 days",
                whyOption: "Critical DE Rule: When Spark, Glue, or Kinesis Firehose multipart uploads crash midway due to OOM or network timeout, uploaded parts remain stored invisibly and are billed at full S3 rates. Setting a 7-day abort rule automatically reclaims wasted storage.",
                alternatives: "Disabled incomplete multipart upload abort leads to thousands of hidden gigabytes billed forever that never appear in standard object listings.",
                costPerfImpact: "Saves gigabytes of wasted storage charges caused by transient pipeline crashes.",
                samplePayload: "7"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 4,
        stepTitle: "Production Bucket Security Policy & Network Isolation",
        screenHeader: "Amazon S3 > Buckets > [bucket-name] > Permissions > Bucket policy",
        breadcrumbs: ["Amazon S3", "Buckets", "Permissions", "Bucket policy"],
        infoAlert: {
          type: "warning",
          title: "Zero-Trust Data Lake Perimeter",
          content: "Enforces TLS 1.2+ encryption in transit, mandates explicit KMS Customer Managed Keys, and restricts lake access strictly to private VPC Endpoints at $0/GB data transfer."
        },
        sections: [
          {
            sectionTitle: "Bucket policy configuration",
            description: "JSON access policy enforcing transit security, key governance, and VPC endpoint routing.",
            fields: [
              {
                id: "enforce_tls_transport",
                label: "Enforce TLS in transit",
                awsParam: "aws:SecureTransport",
                type: "code",
                recommendedValue: "Deny all s3:* requests when aws:SecureTransport is false",
                whyOption: "Enforces cryptographic TLS 1.2+ in transit. Denies unencrypted HTTP connections, satisfying CIS AWS Benchmark 2.1.1 and PCI-DSS / HIPAA compliance requirements.",
                alternatives: "Allowing plain HTTP permits man-in-the-middle sniffing of raw data packets across local subnets and transit gateways.",
                costPerfImpact: "Mandatory zero-cost compliance enforcement.",
                samplePayload: {
                  "Sid": "EnforceTLSRequestsOnly",
                  "Effect": "Deny",
                  "Principal": "*",
                  "Action": "s3:*",
                  "Resource": [
                    "arn:aws:s3:::company-lakehouse-bronze-prod-us-east-1",
                    "arn:aws:s3:::company-lakehouse-bronze-prod-us-east-1/*"
                  ],
                  "Condition": {
                    "Bool": {
                      "aws:SecureTransport": "false"
                    }
                  }
                }
              },
              {
                id: "enforce_kms_cmk",
                label: "Enforce Customer Managed KMS Key (CMK)",
                awsParam: "s3:x-amz-server-side-encryption-aws-kms-key-id",
                type: "code",
                recommendedValue: "Deny s3:PutObject without designated KMS CMK Key ARN",
                whyOption: "Ensures rogue scripts or misconfigured uploaders cannot write objects with default unapproved encryption keys or unencrypted headers, maintaining strict envelope encryption compliance.",
                alternatives: "Without this denial, pipelines can write unencrypted or SSE-S3 encrypted objects that bypass KMS key policies and fail cross-account Lake Formation sharing.",
                costPerfImpact: "Guarantees unified encryption governance across all lakehouse partitions.",
                samplePayload: {
                  "Sid": "DenyUnapprovedKMSKey",
                  "Effect": "Deny",
                  "Principal": "*",
                  "Action": "s3:PutObject",
                  "Resource": "arn:aws:s3:::company-lakehouse-bronze-prod-us-east-1/*",
                  "Condition": {
                    "StringNotEqualsIfExists": {
                      "s3:x-amz-server-side-encryption-aws-kms-key-id": "arn:aws:kms:us-east-1:012345678901:key/a1b2c3d4-e5f6-7890-abcd-1234567890ab"
                    }
                  }
                }
              },
              {
                id: "restrict_vpce",
                label: "Restrict Access to VPC Gateway Endpoint",
                awsParam: "aws:sourceVpce",
                type: "code",
                recommendedValue: "Deny s3:* unless request originates from vpce-0123456789abcdef0",
                whyOption: "Restricts all data lake traffic to the company VPC Gateway Endpoint. Eliminates public internet traversal, guarantees $0/GB internal AWS data routing, and blocks data exfiltration from external IPs.",
                alternatives: "Without VPC endpoint restriction, data routes through expensive NAT Gateways ($0.045/GB) and is susceptible to external IP spoofing or unauthorized IP access.",
                costPerfImpact: "Saves $45.00 per TB in NAT Gateway data processing fees.",
                samplePayload: {
                  "Sid": "RestrictAccessToVPCEndpoint",
                  "Effect": "Deny",
                  "Principal": "*",
                  "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"],
                  "Resource": "arn:aws:s3:::company-lakehouse-bronze-prod-us-east-1/*",
                  "Condition": {
                    "StringNotEquals": {
                      "aws:sourceVpce": "vpce-0123456789abcdef0"
                    },
                    "ArnNotLike": {
                      "aws:PrincipalArn": [
                        "arn:aws:iam::012345678901:role/LakeFormationDataAccessRole",
                        "arn:aws:iam::012345678901:role/DataOpsAdminRole"
                      ]
                    }
                  }
                }
              }
            ]
          },
          {
            sectionTitle: "Cross-Origin Resource Sharing (CORS)",
            description: "Allows authenticated browser dashboards and interactive notebooks to access signed URLs.",
            fields: [
              {
                id: "cors_configuration",
                label: "CORS configuration",
                awsParam: "CORSConfiguration",
                type: "code",
                recommendedValue: "Allow GET, HEAD from internal corporate analytics domain",
                whyOption: "Required when browser-based reporting tools, Jupyter notebooks, or Athena query result visualizers download Parquet or CSV snippets directly via pre-signed S3 URLs.",
                alternatives: "Wildcard CORS (AllowedOrigins: *) allows untrusted external websites to trigger authenticated browser downloads of private corporate data.",
                costPerfImpact: "Enables direct browser downloads without intermediate proxy server compute costs.",
                samplePayload: [
                  {
                    "AllowedHeaders": ["Authorization", "Content-Type", "x-amz-date", "x-amz-user-agent"],
                    "AllowedMethods": ["GET", "HEAD"],
                    "AllowedOrigins": ["https://analytics.corp.internal"],
                    "ExposeHeaders": ["ETag", "x-amz-meta-custom-header"],
                    "MaxAgeSeconds": 3600
                  }
                ]
              }
            ]
          }
        ]
      },
      {
        stepNumber: 5,
        stepTitle: "Storage Monitoring, Audit Logging & S3 Inventory",
        screenHeader: "Amazon S3 > Buckets > [bucket-name] > Properties > Event & inventory monitoring",
        breadcrumbs: ["Amazon S3", "Buckets", "Properties", "Monitoring & Logging"],
        infoAlert: {
          type: "info",
          title: "Lake Observability & Metadata Harvesting",
          content: "Configures daily Parquet inventory manifests for instant SQL auditing and enables event-driven pipeline orchestration via EventBridge."
        },
        sections: [
          {
            sectionTitle: "Access Logging & CloudTrail Events",
            description: "Forensic audit logging for access analysis, threat detection, and pipeline event triggers.",
            fields: [
              {
                id: "server_access_logging",
                label: "Server access logging",
                awsParam: "LoggingEnabled",
                type: "toggle",
                recommendedValue: "Enabled (Target: corp-lakehouse-audit-logs-prod-us-east-1-012345678901)",
                whyOption: "Records detailed access records for every API call against the lake bucket (requester, client IP, action, response code). Target bucket must be a dedicated separate bucket to avoid recursive logging loops.",
                alternatives: "Targeting the source bucket itself triggers an infinite recursive logging loop that rapidly exhausts storage capacity and cloud budget.",
                costPerfImpact: "Minimal storage cost in dedicated logging bucket provides forensic non-repudiation.",
                samplePayload: "s3-access-logs/company-lakehouse-bronze/"
              },
              {
                id: "cloudtrail_data_events",
                label: "AWS CloudTrail data events",
                awsParam: "EventBridgeConfiguration",
                type: "toggle",
                recommendedValue: "Enabled (Read & Write events sent to Amazon EventBridge)",
                whyOption: "Emits real-time object-level events (PutObject, CompleteMultipartUpload) directly to Amazon EventBridge. Enables event-driven ETL pipelines (triggering AWS Step Functions or AWS Glue jobs instantly upon file landing).",
                alternatives: "Polling S3 repeatedly with ListObjectsV2 wastes API calls, incurs high LIST request charges, and introduces 5 to 15-minute pipeline delays.",
                costPerfImpact: "Sub-second event trigger response with zero polling compute overhead.",
                samplePayload: "Enabled"
              }
            ]
          },
          {
            sectionTitle: "S3 Inventory Configuration",
            description: "Automated daily Apache Parquet object manifests for large-scale data lake auditing.",
            fields: [
              {
                id: "inventory_name",
                label: "Inventory configuration name",
                awsParam: "InventoryConfiguration:Id",
                type: "text",
                recommendedValue: "daily-parquet-inventory-report",
                whyOption: "When a data lake exceeds 10M objects, executing aws s3 ls or REST ListObjects takes hours, exhausts API limits, and incurs high request charges. S3 Inventory generates a daily Athena-ready manifest of all objects.",
                alternatives: "Running ListObjects scans on 50M+ files takes hours, exhausts the 5,500 GET/s prefix limit, and incurs hundreds of dollars in LIST API costs.",
                costPerfImpact: "Cuts metadata discovery costs by 95% compared to active API crawling.",
                samplePayload: "daily-parquet-inventory-report"
              },
              {
                id: "inventory_format",
                label: "Output format",
                awsParam: "Destination:Format",
                type: "select",
                recommendedValue: "Apache Parquet",
                options: [
                  { value: "Apache Parquet", label: "Apache Parquet", recommended: true },
                  { value: "Apache ORC", label: "Apache ORC", recommended: false },
                  { value: "CSV", label: "CSV", recommended: false }
                ],
                whyOption: "Parquet provides columnar compression and high-speed predicate pushdown in Athena and Presto, allowing data engineers to audit cold partitions and storage waste using standard SQL.",
                alternatives: "CSV format is uncompressed, multi-gigabyte, slow to query, and costs significantly more to scan in Athena.",
                costPerfImpact: "Reduces scanned bytes in Athena inventory queries by 85%.",
                samplePayload: "Parquet"
              },
              {
                id: "inventory_frequency",
                label: "Frequency",
                awsParam: "Schedule:Frequency",
                type: "radio",
                recommendedValue: "Daily",
                options: [
                  { value: "Daily", label: "Daily", recommended: true },
                  { value: "Weekly", label: "Weekly", recommended: false }
                ],
                whyOption: "Daily manifests provide continuous tracking of storage tier distribution, uncompressed files, and newly written partitions.",
                alternatives: "Weekly manifests leave data platform teams blind to rapid uncompressed data spikes or anomalous ingestion for up to 7 days.",
                costPerfImpact: "Optimal balance between metadata freshness and low generation cost.",
                samplePayload: "Daily"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 6,
        stepTitle: "Advanced Access Points & S3 Object Lambda",
        screenHeader: "Amazon S3 > Object Lambda Access Points > Create Object Lambda Access Point",
        breadcrumbs: ["Amazon S3", "Object Lambda Access Points", "Create"],
        infoAlert: {
          type: "info",
          title: "Dynamic Serverless Transformation",
          content: "Injects AWS Lambda compute directly into the S3 GET path to mask PII columns or tokenize sensitive records on the fly without maintaining duplicate datasets."
        },
        sections: [
          {
            sectionTitle: "Object Lambda Access Point configuration",
            description: "Define the transformed access endpoint and bind the transformation Lambda function.",
            fields: [
              {
                id: "object_lambda_name",
                label: "Object Lambda Access Point name",
                awsParam: "ObjectLambdaAccessPointName",
                type: "text",
                recommendedValue: "olap-masked-financial-data",
                whyOption: "Names the specialized access endpoint exposing dynamically masked datasets to downstream analyst tools.",
                alternatives: "Maintaining duplicate unmasked and masked S3 buckets doubles raw storage costs and requires complex synchronizing pipelines.",
                costPerfImpact: "Saves 50% on storage by dynamically transforming records on-the-fly rather than duplicating TBs of data.",
                samplePayload: "olap-masked-financial-data"
              },
              {
                id: "supporting_access_point",
                label: "Supporting Access Point",
                awsParam: "ObjectLambdaConfiguration:SupportingAccessPoint",
                type: "text",
                recommendedValue: "arn:aws:s3:us-east-1:012345678901:accesspoint/ap-raw-financial",
                whyOption: "Binds the Object Lambda endpoint to a foundational S3 Access Point that possesses read permissions on the underlying encrypted bucket.",
                alternatives: "Binding directly to public endpoints violates network security and exposes raw data.",
                costPerfImpact: "Enforces least-privilege delegated IAM network routing.",
                samplePayload: "arn:aws:s3:us-east-1:012345678901:accesspoint/ap-raw-financial"
              },
              {
                id: "lambda_transform_function",
                label: "Transformation function",
                awsParam: "TransformationConfiguration:ContentTransformation:AwsLambda:FunctionArn",
                type: "select",
                recommendedValue: "arn:aws:lambda:us-east-1:012345678901:function:mask-pii-columns",
                whyOption: "Invokes a Python 3.12 or Java 21 Lambda function to parse Parquet/CSV payloads during the GET call, redacting sensitive columns (SSNs, credit card numbers) before returning bytes to the client.",
                alternatives: "Pre-generating sanitized tables requires complex ETL pipelines, introduces sync lag, and risks accidental exposure if masking jobs fail.",
                costPerfImpact: "Serverless pay-per-request compute scales down to zero when queries are idle.",
                samplePayload: "arn:aws:lambda:us-east-1:012345678901:function:mask-pii-columns"
              },
              {
                id: "transformation_payload",
                label: "Function payload (Optional parameters)",
                awsParam: "FunctionPayload",
                type: "code",
                recommendedValue: "{\"mask_ssn\": true, \"hash_account_number\": true, \"redact_dob\": true}",
                whyOption: "Passes runtime transformation configuration flags to the Lambda handler, enabling reusable masking logic across multiple access points.",
                alternatives: "Hardcoding masking rules inside Lambda code requires redeploying Lambda binaries whenever masking policies evolve.",
                costPerfImpact: "Simplifies governance updates without code redeployments.",
                samplePayload: {
                  "mask_ssn": true,
                  "hash_account_number": true,
                  "redact_dob": true
                }
              }
            ]
          }
        ]
      },
      {
        stepNumber: 7,
        stepTitle: "S3 Properties & Day-2 Network Acceleration",
        screenHeader: "Amazon S3 > Buckets > [bucket-name] > Properties > Transfer acceleration & Network settings",
        breadcrumbs: ["Amazon S3", "Buckets", "Properties", "Transfer acceleration & Requester pays"],
        infoAlert: {
          type: "info",
          title: "Global Edge Ingestion & Egress Cost Shifting",
          content: "Maximizes global ingestion throughput using Amazon CloudFront edge locations, enables IPv4/IPv6 dual-stack addressing, enforces strict DNS dot naming constraints, and shifts data egress costs to external consumer accounts via Requester Pays."
        },
        sections: [
          {
            sectionTitle: "S3 Transfer Acceleration (S3TA) & Global Edge Ingestion",
            description: "Route geographically distributed client ingestion over the dedicated high-bandwidth AWS global private backbone network.",
            fields: [
              {
                id: "s3_transfer_acceleration",
                label: "Transfer acceleration",
                awsParam: "AccelerateConfiguration:Status",
                type: "radio",
                recommendedValue: "Enabled",
                options: [
                  {
                    value: "Enabled",
                    label: "Enabled",
                    recommended: true,
                    description: "Enables routing through CloudFront globally distributed edge locations over the AWS private fiber network."
                  },
                  {
                    value: "Suspended",
                    label: "Suspended",
                    recommended: false,
                    description: "Reverts uploads to standard public internet routing over the regional S3 endpoint."
                  }
                ],
                whyOption: "Leverages Amazon CloudFront's globally distributed Edge Locations to route data over AWS's optimized private backbone network instead of public internet routing. Achieves 50% to 500% speed improvements for inter-continental uploads (e.g., Tokyo or Frankfurt clients ingesting into us-east-1). Only pay when transfer is accelerated.",
                alternatives: "Public internet direct uploads suffer from high packet loss, TCP slow-start resets, and variable BGP routing latency across trans-oceanic transit providers. If S3TA does not accelerate the upload, AWS automatically waives the S3TA transfer fee.",
                costPerfImpact: "Costs $0.04/GB for data transferred in/out; AWS guarantee: charges are waived if S3TA does not accelerate the transfer over standard S3 internet transfer.",
                samplePayload: "Enabled"
              },
              {
                id: "s3ta_speed_comparison",
                label: "Speed comparison tool & Benchmark evaluation",
                awsParam: "S3TransferAcceleration:SpeedComparisonBenchmark",
                type: "select",
                recommendedValue: "Run benchmark (Evaluate upload speedup across 50+ global edge locations)",
                options: [
                  {
                    value: "Run benchmark",
                    label: "Run benchmark (Evaluate upload speedup across 50+ global edge locations)",
                    recommended: true,
                    description: "Runs an in-browser speed comparison from the client to AWS edge locations vs direct S3."
                  },
                  {
                    value: "Skip benchmark",
                    label: "Skip benchmark test",
                    recommended: false,
                    description: "Proceeds directly without validating edge speedup."
                  }
                ],
                whyOption: "The S3 Transfer Acceleration speed comparison tool benchmarks direct uploads versus accelerated uploads across 50+ worldwide edge locations. Ingestion clients located far from the destination bucket region (e.g. Asia/Europe to us-east-1) observe 200% to 500% throughput gains, while clients in the same region observe negligible (<10%) gain.",
                alternatives: "Enabling S3TA blindly for local regional data pipelines incurs $0.04/GB without measurable performance improvements. Always run the speed comparison benchmark before reconfiguring pipeline endpoints.",
                costPerfImpact: "Eliminates wasted data transfer spend by proving ROI prior to production SDK reconfiguration.",
                samplePayload: "s3-accelerate-benchmark-evaluation"
              },
              {
                id: "s3_dns_dot_restriction_check",
                label: "Bucket DNS naming compliance (DNS dot restrictions)",
                awsParam: "AccelerateConfiguration:DnsComplianceCheck",
                type: "text",
                recommendedValue: "Compliant (No periods/dots in bucket name; complies with RFC 1123 & TLS wildcard)",
                whyOption: "Mandatory S3TA Architectural Requirement: S3 Transfer Acceleration endpoints follow the format 'bucketname.s3-accelerate.amazonaws.com'. If a bucket name contains periods/dots (e.g. 'my.corp.lakehouse'), the resulting accelerated endpoint fails wildcard TLS/SSL certificate validation because wildcard '*.s3-accelerate.amazonaws.com' does not match multi-level domain labels. AWS S3 explicitly blocks S3TA on dot-containing buckets.",
                alternatives: "Buckets with periods cannot enable S3TA (returns InvalidBucketName). Furthermore, dots in bucket names break HTTPS REST drivers in Spark, Presto, and Athena due to TLS handshake failures.",
                costPerfImpact: "Prevents pipeline deployment failures and catastrophic TLS certificate handshake negotiation timeouts.",
                samplePayload: "Compliant-No-Dots"
              }
            ]
          },
          {
            sectionTitle: "Dual-Stack Endpoints & Network Protocol Configuration",
            description: "Support modern IPv6-only enterprise networks and eliminate carrier NAT bottlenecks.",
            fields: [
              {
                id: "s3_dualstack_endpoint_routing",
                label: "Dual-stack addressing (IPv4 & IPv6)",
                awsParam: "EndpointConfiguration:DualStackAddressing",
                type: "radio",
                recommendedValue: "Dual-stack endpoint enabled (s3.dualstack.[region].amazonaws.com)",
                options: [
                  {
                    value: "Dual-stack",
                    label: "Dual-stack endpoint enabled (s3.dualstack.[region].amazonaws.com)",
                    recommended: true,
                    description: "Resolves to both IPv6 (AAAA) and IPv4 (A) records."
                  },
                  {
                    value: "IPv4-only",
                    label: "IPv4-only standard endpoint (s3.[region].amazonaws.com)",
                    recommended: false,
                    description: "Legacy single-protocol addressing."
                  }
                ],
                whyOption: "Dual-stack endpoints resolve to both IPv6 (AAAA) and IPv4 (A) records. This allows modern edge IoT gateways, mobile clients, and IPv6-only enterprise VPCs to communicate directly with S3 without traversing NAT Gateways or suffering Carrier-Grade NAT (CGNAT) latency and connection tracking limits.",
                alternatives: "IPv4-only endpoints require maintaining expensive NAT Gateways and fail in modern IPv6-only enterprise subnets, resulting in connection timeouts.",
                costPerfImpact: "Zero additional AWS cost; eliminates NAT gateway data processing fees ($0.045/GB) for IPv6-native environments.",
                samplePayload: "s3.dualstack.us-east-1.amazonaws.com"
              }
            ]
          },
          {
            sectionTitle: "Requester Pays Governance & Data Sharing",
            description: "Protect the data lake storage account from unpredictable network egress bills when sharing datasets.",
            fields: [
              {
                id: "s3_requester_pays",
                label: "Requester Pays",
                awsParam: "RequestPaymentConfiguration:Payer",
                type: "radio",
                recommendedValue: "Enabled (Requester pays transfer and request costs)",
                options: [
                  {
                    value: "Requester",
                    label: "Enabled (Requester pays transfer and request costs)",
                    recommended: true,
                    description: "The account requesting data pays for data transfer egress and API requests."
                  },
                  {
                    value: "BucketOwner",
                    label: "Disabled (Bucket owner pays all data transfer and request costs)",
                    recommended: false,
                    description: "The bucket owner account absorbs all egress and request charges."
                  }
                ],
                whyOption: "Essential Data Mesh & Open Data Pattern: When sharing terabyte or petabyte datasets across accounts or with external research partners, Requester Pays shifts all GET/LIST request costs and inter-region/internet data transfer egress fees to the querying AWS account.",
                alternatives: "Leaving Requester Pays disabled exposes the bucket owner's AWS account to uncapped cloud egress charges whenever external consumers execute large Athena scans or bulk exports.",
                costPerfImpact: "Prevents thousands of dollars in surprise cloud egress bills by guaranteeing 100% cost recovery from consumers.",
                samplePayload: "Requester"
              },
              {
                id: "s3_requester_pays_policy_enforcement",
                label: "Anonymous access restriction & Payer header enforcement",
                awsParam: "RequestPaymentConfiguration:AuthenticationEnforcement",
                type: "toggle",
                recommendedValue: "Enabled (Enforce authenticated IAM principal with x-amz-request-payer header)",
                whyOption: "When Requester Pays is active, AWS strictly rejects anonymous (unauthenticated) requests because AWS cannot bill an anonymous caller. All caller SDK clients, Spark hadoop-aws connectors ('fs.s3a.requester-pays.apps=true'), and AWS CLI commands must include '--request-payer requester' to successfully authenticate.",
                alternatives: "Consumers who omit the 'x-amz-request-payer: requester' header receive HTTP 403 AccessDenied errors. Data engineering documentation must clearly communicate this requirement to external consumers.",
                costPerfImpact: "Guarantees zero unauthorized billing leakage to the host data lake bucket.",
                samplePayload: "true"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 8,
        stepTitle: "S3 Management: Replication & Event-Driven Decoupling",
        screenHeader: "Amazon S3 > Buckets > [bucket-name] > Management > Replication rules & Event decoupling",
        breadcrumbs: ["Amazon S3", "Buckets", "Management", "Replication rules & EventBridge"],
        infoAlert: {
          type: "info",
          title: "Disaster Recovery SLAs & Event-Driven Decoupling",
          content: "Configures Cross-Region Replication (CRR) with 15-minute 99.99% Replication Time Control (RTC) SLA, customer-managed KMS re-encryption, replica ownership transfer, EventBridge event fanout, and Multi-Region Access Points (MRAP)."
        },
        sections: [
          {
            sectionTitle: "Cross-Region (CRR) & Same-Region (SRR) Replication Rules",
            description: "Continuous asynchronous data replication for enterprise business continuity and cross-account data isolation.",
            fields: [
              {
                id: "s3_replication_rule_name",
                label: "Replication rule name",
                awsParam: "ReplicationConfiguration:Rules:ID",
                type: "text",
                recommendedValue: "crr-bronze-lake-to-backup-region-rtc",
                whyOption: "Identifies the replication policy replicating raw and bronze lake objects to a secondary disaster recovery region (e.g. us-east-1 to us-west-2). Clear naming reflects source tier, target DR region, and SLA tier.",
                alternatives: "Lack of cross-region replication leaves lakehouse assets vulnerable to regional AWS service outages and violates enterprise RPO/RTO regulatory mandates (SOC 2, ISO 27001).",
                costPerfImpact: "Incurs standard inter-region data transfer ($0.02/GB) and destination storage fees.",
                samplePayload: "crr-bronze-lake-to-backup-region-rtc"
              },
              {
                id: "s3_replication_status",
                label: "Status",
                awsParam: "ReplicationConfiguration:Rules:Status",
                type: "radio",
                recommendedValue: "Enabled",
                options: [
                  {
                    value: "Enabled",
                    label: "Enabled",
                    recommended: true,
                    description: "Replication rule is active and processes newly uploaded objects immediately."
                  },
                  {
                    value: "Disabled",
                    label: "Disabled",
                    recommended: false,
                    description: "Replication is paused."
                  }
                ],
                whyOption: "Activates live continuous replication of newly written objects and object versions. Requires versioning enabled on both source and destination buckets.",
                alternatives: "Disabling replication causes destination backup to drift out of sync with the primary lakehouse, violating recovery point objectives (RPO).",
                costPerfImpact: "Continuous operational synchronization.",
                samplePayload: "Enabled"
              },
              {
                id: "s3_replication_destination_bucket",
                label: "Destination bucket",
                awsParam: "ReplicationConfiguration:Rules:Destination:Bucket",
                type: "text",
                recommendedValue: "arn:aws:s3:::company-lakehouse-bronze-dr-us-west-2",
                whyOption: "Specifies the destination bucket located in a geographically separated AWS region (CRR) for high-availability disaster recovery or in the same region (SRR) for developer sandboxes.",
                alternatives: "Replicating to a bucket in the same AZ or region fails to protect against regional disasters.",
                costPerfImpact: "Complies with enterprise business continuity standards.",
                samplePayload: "arn:aws:s3:::company-lakehouse-bronze-dr-us-west-2"
              }
            ]
          },
          {
            sectionTitle: "Replication Time Control (RTC) & Replica Re-encryption",
            description: "Enforce contractual 15-minute replication SLAs and isolate cryptographic failure domains.",
            fields: [
              {
                id: "s3_replication_time_control",
                label: "S3 Replication Time Control (S3 RTC)",
                awsParam: "ReplicationConfiguration:Rules:Destination:ReplicationTime:Status",
                type: "toggle",
                recommendedValue: "Enabled (15-minute 99.99% SLA)",
                whyOption: "Provides a guaranteed SLA backed by AWS: 99.99% of new objects are replicated within 15 minutes, with CloudWatch metrics for ReplicationLatency, OperationsPendingReplication, and BytesPendingReplication. Essential for downstream analytics clusters in the DR region that depend on predictable data freshness.",
                alternatives: "Standard replication operates on best-effort without an SLA; during regional network spikes or large bulk backfills, replication can lag by hours without triggering any operational alerts.",
                costPerfImpact: "Costs $0.015/GB replication time control charge plus CloudWatch replication metrics fees ($0.01/1000 metrics).",
                samplePayload: "Enabled"
              },
              {
                id: "s3_replication_kms_reencryption",
                label: "Replicate objects encrypted with AWS KMS",
                awsParam: "ReplicationConfiguration:Rules:SourceSelectionCriteria:SseKmsEncryptedObjects",
                type: "toggle",
                recommendedValue: "Enabled (Re-encrypt with destination KMS CMK)",
                whyOption: "By default, S3 skips replicating KMS-encrypted objects. Enabling this setting ensures encrypted Parquet files are replicated. Furthermore, S3 re-encrypts the replica object using a dedicated destination-region Customer Managed Key (CMK), preventing single-point-of-failure key dependency across regions.",
                alternatives: "Leaving disabled silently drops KMS-encrypted objects from replication, leaving the DR bucket completely empty for SSE-KMS protected tables.",
                costPerfImpact: "Destination KMS GenerateDataKey API charges ($0.03/10k requests).",
                samplePayload: {
                  "Status": "Enabled",
                  "DestinationKeyArn": "arn:aws:kms:us-west-2:012345678901:key/b2c3d4e5-f6a7-8901-bcde-2345678901ab"
                }
              },
              {
                id: "s3_replication_ownership_override",
                label: "Change object ownership to destination bucket owner",
                awsParam: "ReplicationConfiguration:Rules:Destination:AccessControlTranslation:Owner",
                type: "toggle",
                recommendedValue: "Enabled (Destination bucket owner)",
                whyOption: "Critical for cross-account replication: shifts object ownership of the replicated objects to the destination AWS account. Eliminates permission denials where the source account retains ownership and the destination team's Athena/Glue jobs cannot read the replicated Parquet files.",
                alternatives: "If disabled, source account retains ownership, requiring complex cross-account bucket and KMS policy workarounds in the DR account.",
                costPerfImpact: "Prevents permission deadlocks and operational failures in disaster recovery failover.",
                samplePayload: "DestinationBucketOwner"
              }
            ]
          },
          {
            sectionTitle: "Event-Driven Decoupling & Multi-Region Access Points (MRAP)",
            description: "Decouple lakehouse events into multi-consumer event streams and provide global active-active access.",
            fields: [
              {
                id: "s3_eventbridge_notification_routing",
                label: "Event notification engine (EventBridge vs S3 Standard Notifications)",
                awsParam: "NotificationConfiguration:EventBridgeConfiguration",
                type: "radio",
                recommendedValue: "Amazon EventBridge (Advanced schema filtering, multi-target fanout, cross-account)",
                options: [
                  {
                    value: "EventBridge",
                    label: "Amazon EventBridge (Advanced schema filtering, multi-target fanout, cross-account)",
                    recommended: true,
                    description: "Direct integration emitting PutObject and CompleteMultipartUpload events into the default EventBridge bus."
                  },
                  {
                    value: "StandardNotifications",
                    label: "S3 Standard Event Notifications (SQS/SNS/Lambda with prefix/suffix only)",
                    recommended: false,
                    description: "Legacy notifications constrained by prefix overlap conflicts."
                  }
                ],
                whyOption: "S3 Standard Notifications allow only 1 target rule per prefix and cannot fan out to multiple accounts or filter on metadata. Amazon EventBridge receives sub-second S3 events, supports rich JSON content filtering patterns, and directly routes events to 30+ AWS targets (Step Functions, Glue Workflows, Lambda, Kinesis, SQS) across multiple accounts without custom broker code.",
                alternatives: "Legacy S3 notifications require maintaining complex SNS fan-out topics and SQS queues, and frequently deadlock due to prefix/suffix overlap conflicts.",
                costPerfImpact: "First 100M events/month are free; $1.00/million events thereafter.",
                samplePayload: "EventBridge"
              },
              {
                id: "s3_multi_region_access_point",
                label: "Multi-Region Access Point (MRAP) & Failover routing",
                awsParam: "MultiRegionAccessPoint:RoutingConfiguration",
                type: "select",
                recommendedValue: "Active-Active global MRAP endpoint with automatic latency-based routing & failover",
                options: [
                  {
                    value: "Active-Active MRAP",
                    label: "Active-Active global MRAP endpoint with automatic latency-based routing & failover",
                    recommended: true,
                    description: "Global DNS endpoint backed by CloudFront internet routing across multi-region buckets."
                  },
                  {
                    value: "Single-Region AP",
                    label: "Single-region standard access point",
                    recommended: false,
                    description: "Regional endpoint requiring client-side failover logic."
                  }
                ],
                whyOption: "Provides a single global DNS endpoint (e.g. 'mrap-global-lake.mrap.accesspoint.s3-global.amazonaws.com') spanning buckets in us-east-1 and us-west-2. S3 MRAP dynamically routes client traffic over AWS's global network to the lowest-latency bucket, and allows instant 1-click active-passive failover in seconds without modifying application configuration or client SDK connection strings.",
                alternatives: "Managing individual regional bucket hostnames requires manual DNS cutovers or client-side retry logic during regional outages.",
                costPerfImpact: "Costs $0.0033/GB routing fee plus $0.0025/10k requests; delivers 99.999% availability across multi-region lakehouse deployments.",
                samplePayload: "arn:aws:s3::012345678901:accesspoint/mrap-global-lake"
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
