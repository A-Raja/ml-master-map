/**
 * AWS Data Engineering Console Walkthrough Dataset: AWS KMS
 * Authoritative click-by-click console guide for envelope encryption and cryptographic data lake governance.
 *
 * Covers:
 * - Symmetric key specification (SYMMETRIC_DEFAULT - 256-bit AES-GCM)
 * - Key aliases for multi-environment Infrastructure as Code decoupling
 * - Annual automatic cryptographic key rotation
 * - Separation of key administration from data processing roles
 * - Cross-service key policy granting access to Glue, EMR, Athena, Redshift, and S3
 * - Encryption context binding to prevent ciphertext replay attacks
 */

(function () {
  'use strict';

  const serviceData = {
    id: "kms",
    title: "AWS KMS",
    fullTitle: "AWS Key Management Service (KMS)",
    category: "Orchestration, Compute & Security",
    categoryId: "security",
    icon: "kms-icon",
    summary: "Cryptographic envelope encryption and key policy governance for S3 data lakes, Glue Data Catalog metadata, Athena query staging, and Redshift clusters.",
    consolePath: "AWS KMS > Customer managed keys > Create key",
    steps: [
      {
        stepNumber: 1,
        stepTitle: "Key Type & Cryptographic Spec",
        screenHeader: "KMS > Customer managed keys > Create key",
        breadcrumbs: ["AWS KMS", "Customer managed keys", "Create key"],
        infoAlert: {
          type: "info",
          title: "Symmetric vs Asymmetric Keys for Data Lakes",
          content: "Always choose Symmetric keys for storage encryption at rest. Symmetric 256-bit AES-GCM keys natively integrate with S3 SSE-KMS, Glue Catalog encryption, Athena workgroups, and Redshift clusters."
        },
        sections: [
          {
            sectionTitle: "Key configuration",
            description: "Select cryptographic specification and material origin.",
            fields: [
              {
                id: "key_type",
                label: "Key type",
                type: "radio",
                recommendedValue: "Symmetric",
                options: [
                  { value: "Symmetric", label: "Symmetric (SYMMETRIC_DEFAULT - 256-bit AES-GCM)", recommended: true },
                  { value: "Asymmetric", label: "Asymmetric (RSA / ECC public-private key pairs)", recommended: false },
                  { value: "HMAC", label: "HMAC (Hash-based message authentication)", recommended: false }
                ],
                whyOption: "256-bit AES-GCM (SYMMETRIC_DEFAULT) is natively integrated with S3 SSE-KMS, Glue, EMR, Athena, Redshift, and Kinesis for high-performance transparent envelope encryption.",
                alternatives: "Asymmetric keys are designed for digital signatures and public/private key exchanges. They cannot be used for S3 transparent SSE-KMS encryption and have much lower TPS limits. HMAC is for message verification.",
                samplePayload: "SYMMETRIC_DEFAULT",
                category: "Cryptography"
              },
              {
                id: "key_alias",
                label: "Alias",
                type: "text",
                recommendedValue: "alias/de-lakehouse-master-key",
                whyOption: "Enables infrastructure-as-code to reference stable alias names instead of hardcoded UUIDs across environments. AWS SDKs and Glue configs can reference alias/de-lakehouse-master-key cleanly.",
                alternatives: "Omitting aliases requires hardcoding GUID ARNs across every Glue job, Terraform script, and pipeline config, making key migrations and multi-region replication painful.",
                samplePayload: "alias/de-lakehouse-master-key",
                category: "Alias"
              },
              {
                id: "key_usage",
                label: "Key usage",
                type: "radio",
                recommendedValue: "Encrypt and decrypt",
                options: [
                  { value: "Encrypt and decrypt", label: "Encrypt and decrypt", recommended: true },
                  { value: "Sign and verify", label: "Sign and verify", recommended: false }
                ],
                whyOption: "Standard mode for storage-at-rest envelope encryption across data platform services.",
                alternatives: "Sign and verify is for cryptographic signatures; incompatible with storage encryption engines.",
                samplePayload: "ENCRYPT_DECRYPT",
                category: "Usage Mode"
              },
              {
                id: "key_origin",
                label: "Key material origin",
                type: "radio",
                recommendedValue: "KMS (AWS Key Management Service)",
                options: [
                  { value: "KMS", label: "KMS (AWS Key Management Service HSMs)", recommended: true },
                  { value: "External", label: "External (Import key material)", recommended: false },
                  { value: "Custom key store", label: "Custom key store (AWS CloudHSM)", recommended: false }
                ],
                whyOption: "Keys generated and protected within AWS FIPS 140-3 validated Hardware Security Modules (HSMs). Guarantees 99.999% availability and automatic multi-region durability.",
                alternatives: "Imported key material requires manual key expiration monitoring; if imported keys expire, your data lake becomes completely unreadable instantly. CloudHSM costs $1,000+/mo per cluster and is unnecessary unless required by strict banking mandates.",
                samplePayload: "AWS_KMS",
                category: "Key Material"
              },
              {
                id: "key_regionality",
                label: "Regionality",
                type: "radio",
                recommendedValue: "Single-Region key (or Multi-Region for cross-region lake replication)",
                options: [
                  { value: "Single-Region key", label: "Single-Region key", recommended: true },
                  { value: "Multi-Region key", label: "Multi-Region key", recommended: false }
                ],
                whyOption: "Single-region key satisfies most data architectures. Choose Multi-Region key if replicating an S3 Data Lake cross-region (e.g., us-east-1 to us-west-2) so the replica bucket can decrypt data using the replica key ID without re-encrypting.",
                alternatives: "Migrating a Single-Region key to Multi-Region later is not supported; requires creating a new key and re-encrypting all petabytes of data.",
                samplePayload: "SINGLE_REGION",
                category: "Regionality"
              },
              {
                id: "description",
                label: "Description",
                type: "text",
                recommendedValue: "Master encryption key for S3 lakehouse, Glue catalog, and Redshift storage",
                whyOption: "Explicitly documents the key purpose and scope for SOC2, HIPAA, and PCI-DSS compliance audits.",
                alternatives: "Vague descriptions fail compliance audits and complicate key lifecycle reviews.",
                samplePayload: "Master encryption key for S3 lakehouse, Glue catalog, and Redshift storage",
                category: "Documentation"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 2,
        stepTitle: "Cross-Service Key Policy & Rotation",
        screenHeader: "KMS > Customer managed keys > Key policy",
        breadcrumbs: ["AWS KMS", "Customer managed keys", "Key policy"],
        infoAlert: {
          type: "warning",
          title: "Automatic Key Rotation Mechanics",
          content: "Enabling annual key rotation rotates the underlying cryptographic backing material automatically without changing the Key ARN or Key ID. All existing data encrypted under previous versions remains completely readable without re-encrypting."
        },
        sections: [
          {
            sectionTitle: "Key policy and rotation",
            description: "Authorize data engineering service roles and enable automatic rotation.",
            fields: [
              {
                id: "key_rotation",
                label: "Automatically rotate this KMS key every year",
                type: "checkbox",
                recommendedValue: "Enabled (Checked)",
                whyOption: "Rotates backing cryptographic material annually without changing Key ARN or Key ID. Required for HIPAA, PCI-DSS, and SOC2 compliance. AWS transparently handles decrypting older ciphertext with the previous backing keys.",
                alternatives: "Disabled key rotation fails regulatory compliance audits and exposes long-lived cryptographic keys to attack vectors over time.",
                samplePayload: "true",
                category: "Key Rotation"
              },
              {
                id: "rotation_period",
                label: "Rotation period",
                type: "text",
                recommendedValue: "365 days (Annual)",
                whyOption: "Standard AWS KMS automatic rotation schedule.",
                alternatives: "Custom rotation schedules require complex manual key rotation automation scripts and ARN updates across pipelines.",
                samplePayload: "365",
                category: "Rotation Schedule"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 3,
        stepTitle: "Key Administrative Permissions",
        screenHeader: "KMS > Customer managed keys > Define key administrative permissions",
        breadcrumbs: ["AWS KMS", "Customer managed keys", "Administrative permissions"],
        infoAlert: {
          type: "info",
          title: "Separation of Duties in Cryptography",
          content: "Always separate Key Administrators from Key Users. Administrators can manage key policies and schedules but should NOT have permissions to encrypt or decrypt data payloads."
        },
        sections: [
          {
            sectionTitle: "Key Administrators",
            description: "Designate administrative IAM roles for key lifecycle management.",
            fields: [
              {
                id: "key_administrators",
                label: "Key administrators",
                type: "select",
                recommendedValue: "role/DE-Platform-Admin",
                whyOption: "Delegates administrative authority (Create, Describe, Enable, Put, Update, Tag, Delete) to the data platform engineering team while strictly separating administration from data access.",
                alternatives: "Granting administrative permissions to ETL worker roles allows compromised jobs or malicious code to delete the key, permanently destroying all encrypted data in the lakehouse.",
                samplePayload: "arn:aws:iam::123456789012:role/DE-Platform-Admin",
                category: "Administration"
              },
              {
                id: "key_deletion",
                label: "Key deletion permission",
                type: "checkbox",
                recommendedValue: "Allow key administrators to delete this key (with 30-day waiting period)",
                whyOption: "Enforces a mandatory 7 to 30-day soft-delete waiting period before permanent cryptographic erasure, providing a recovery safety net for accidental deletions.",
                alternatives: "Immediate key deletion is impossible in AWS KMS by design, preventing catastrophic irreversible accidental data loss.",
                samplePayload: "true",
                category: "Deletion Protection"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 4,
        stepTitle: "Data Platform Multi-Service Key Policy JSON",
        screenHeader: "KMS > Customer managed keys > Key policy > JSON view",
        breadcrumbs: ["AWS KMS", "Customer managed keys", "Key policy JSON"],
        infoAlert: {
          type: "warning",
          title: "The KMS Key Policy Primacy Rule",
          content: "In AWS KMS, the Key Policy is the ultimate gatekeeper. Even if an IAM policy grants kms:*, access is completely denied unless the Key Policy explicitly allows the principal or delegates access to the account root."
        },
        sections: [
          {
            sectionTitle: "Full Multi-Service Key Policy Document",
            description: "JSON policy authorizing S3, Glue, EMR, Athena, and Redshift service roles.",
            fields: [
              {
                id: "key_policy_json",
                label: "Key policy document (JSON)",
                type: "code",
                recommendedValue: "{\n  \"Version\": \"2012-10-17\",\n  \"Id\": \"de-lakehouse-key-policy\",\n  \"Statement\": [\n    {\n      \"Sid\": \"EnableIAMUserPermissions\",\n      \"Effect\": \"Allow\",\n      \"Principal\": {\n        \"AWS\": \"arn:aws:iam::123456789012:root\"\n      },\n      \"Action\": \"kms:*\",\n      \"Resource\": \"*\"\n    },\n    {\n      \"Sid\": \"AllowKeyAdministration\",\n      \"Effect\": \"Allow\",\n      \"Principal\": {\n        \"AWS\": \"arn:aws:iam::123456789012:role/DE-Platform-Admin\"\n      },\n      \"Action\": [\n        \"kms:Create*\",\n        \"kms:Describe*\",\n        \"kms:Enable*\",\n        \"kms:List*\",\n        \"kms:Put*\",\n        \"kms:Update*\",\n        \"kms:Revoke*\",\n        \"kms:Disable*\",\n        \"kms:Get*\",\n        \"kms:Delete*\",\n        \"kms:TagResource\",\n        \"kms:UntagResource\",\n        \"kms:ScheduleKeyDeletion\",\n        \"kms:CancelKeyDeletion\"\n      ],\n      \"Resource\": \"*\"\n    },\n    {\n      \"Sid\": \"AllowS3AndGlueDataProcessing\",\n      \"Effect\": \"Allow\",\n      \"Principal\": {\n        \"AWS\": [\n          \"arn:aws:iam::123456789012:role/de-glue-etl-role\",\n          \"arn:aws:iam::123456789012:role/de-lambda-pipeline-role\",\n          \"arn:aws:iam::123456789012:role/EMR_EC2_DefaultRole\",\n          \"arn:aws:iam::123456789012:role/de-redshift-spectrum-s3-role\"\n        ]\n      },\n      \"Action\": [\n        \"kms:Decrypt\",\n        \"kms:DescribeKey\",\n        \"kms:Encrypt\",\n        \"kms:GenerateDataKey*\",\n        \"kms:ReEncrypt*\"\n      ],\n      \"Resource\": \"*\",\n      \"Condition\": {\n        \"StringEquals\": {\n          \"kms:CallerAccount\": \"123456789012\"\n        }\n      }\n    },\n    {\n      \"Sid\": \"AllowDirectAWSInternalServices\",\n      \"Effect\": \"Allow\",\n      \"Principal\": {\n        \"Service\": [\n          \"s3.amazonaws.com\",\n          \"glue.amazonaws.com\",\n          \"kinesis.amazonaws.com\"\n        ]\n      },\n      \"Action\": [\n        \"kms:Decrypt\",\n        \"kms:GenerateDataKey*\"\n      ],\n      \"Resource\": \"*\"\n    }\n  ]\n}",
                whyOption: "The definitive cross-service KMS key policy. Grants account root delegation, restricts admin operations strictly to DE-Platform-Admin, authorizes Glue, Lambda, EMR, and Redshift roles for envelope encryption/decryption with caller account verification, and permits internal AWS service principals.",
                alternatives: "Omitting service principals causes S3 SSE-KMS background replication and Athena query output staging to fail with KMS.AccessDeniedException.",
                samplePayload: "{\n  \"Version\": \"2012-10-17\",\n  \"Statement\": [\n    {\n      \"Sid\": \"EnableIAMUserPermissions\",\n      \"Effect\": \"Allow\",\n      \"Principal\": {\"AWS\": \"arn:aws:iam::123456789012:root\"},\n      \"Action\": \"kms:*\",\n      \"Resource\": \"*\"\n    }\n  ]\n}",
                category: "Key Policy Document"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 5,
        stepTitle: "CloudTrail Auditing & Cryptographic Verification",
        screenHeader: "AWS KMS > Customer managed keys > Key details > Monitoring",
        breadcrumbs: ["AWS KMS", "Customer managed keys", "Monitoring & Audit"],
        infoAlert: {
          type: "info",
          title: "Cryptographic Audit Trails",
          content: "Every kms:Decrypt API call emits a CloudTrail event containing the caller identity, source IP, timestamp, and encryption context. This provides an immutable audit log of all data lake reads."
        },
        sections: [
          {
            sectionTitle: "Audit & Compliance Logging",
            description: "Verify cryptographic access logs and encryption context conditions.",
            fields: [
              {
                id: "cloudtrail_logging",
                label: "CloudTrail key usage logging",
                type: "radio",
                recommendedValue: "Enabled (via AWS CloudTrail)",
                options: [
                  { value: "Enabled (via AWS CloudTrail)", label: "Enabled (Automatic via CloudTrail Management Events)", recommended: true },
                  { value: "Disabled", label: "Disabled", recommended: false }
                ],
                whyOption: "Logs every kms:Decrypt and kms:GenerateDataKey API call with caller identity and encryption context (bucket and object ARN) for SOC2, HIPAA, and ISO 27001 compliance.",
                alternatives: "Disabling CloudTrail management events leaves zero forensic trace of who decrypted sensitive data lake records during a security breach.",
                samplePayload: "ENABLED",
                category: "Auditing"
              },
              {
                id: "encryption_context_enforcement",
                label: "Encryption context enforcement",
                type: "select",
                recommendedValue: "aws:s3:arn condition enforcement",
                options: [
                  { value: "aws:s3:arn condition enforcement", label: "aws:s3:arn condition enforcement (Cryptographic Binding)", recommended: true },
                  { value: "Optional encryption context", label: "Optional encryption context", recommended: false }
                ],
                whyOption: "Cryptographically binds decryption requests to specific S3 bucket ARNs, preventing ciphertext replay attacks across different buckets or environments.",
                alternatives: "Omitting encryption context allows any role with kms:Decrypt permissions to decrypt ciphertext even if it was copied to an unauthorized personal bucket.",
                samplePayload: "aws:s3:arn",
                category: "Security Binding"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 6,
        stepTitle: "Multi-Region Keys (Primary/Replica) & Ephemeral KMS Grants",
        screenHeader: "AWS KMS > Customer managed keys > Multi-Region replication & Grants management",
        breadcrumbs: ["AWS KMS", "Customer managed keys", "Key details", "Regionality & Grants"],
        infoAlert: {
          type: "info",
          title: "Multi-Region Key Architecture vs Cross-Region S3 Replication",
          content: "Standard KMS keys are strictly single-Region; ciphertext encrypted in us-east-1 CANNOT be decrypted in us-west-2 without re-encrypting. Multi-Region Keys share the exact same key ID, key material, and algorithm across regions, enabling zero-re-encryption decryption of replicated S3 lakehouse objects."
        },
        sections: [
          {
            sectionTitle: "Multi-Region Key Architecture (Primary & Replica Replication)",
            description: "Manage global disaster recovery cryptographic keys with synchronized key material.",
            fields: [
              {
                id: "regionality_type",
                label: "Regionality",
                type: "radio",
                recommendedValue: "Multi-Region key (Primary key with replica in target regions)",
                options: [
                  { value: "Multi-Region key (Primary key with replica in target regions)", label: "Multi-Region key (Synchronized key material across AWS regions)", recommended: true },
                  { value: "Single-Region key", label: "Single-Region key (Default regional isolation)", recommended: false }
                ],
                whyOption: "Enables creating replica keys in disaster recovery or cross-region lakehouse replication targets (e.g. us-east-1 primary, us-west-2 replica). Ciphertext encrypted by S3 SSE-KMS in us-east-1 can be replicated to us-west-2 and decrypted locally without making cross-region KMS network calls.",
                alternatives: "Single-Region keys require S3 Cross-Region Replication (CRR) to decrypt and re-encrypt every object under a local destination key, doubling KMS API costs, introducing latency, and requiring cross-region key policy trust.",
                samplePayload: "MULTI_REGION",
                category: "Global Encryption"
              },
              {
                id: "replica_regions",
                label: "Replica regions",
                type: "select",
                recommendedValue: "us-west-2 (Oregon) [Secondary Lakehouse DR Site]",
                options: [
                  { value: "us-west-2 (Oregon) [Secondary Lakehouse DR Site]", label: "us-west-2 (Oregon - Active DR)", recommended: true },
                  { value: "eu-west-1 (Ireland)", label: "eu-west-1 (Ireland - EU Compliance)", recommended: false },
                  { value: "ap-southeast-1 (Singapore)", label: "ap-southeast-1 (Singapore - APAC Data Residency)", recommended: false }
                ],
                whyOption: "Synchronizes the master key material to your secondary data lake region. In disaster recovery failover, read replicas, Athena queries, and EMR clusters in us-west-2 continue decrypting replicated datasets with zero cryptographic downtime.",
                alternatives: "Replicating without matching KMS key regionality causes disaster recovery read tests to fail with AccessDeniedException: KMS key does not exist in target region.",
                samplePayload: "us-west-2",
                category: "DR Readiness"
              }
            ]
          },
          {
            sectionTitle: "Ephemeral KMS Grants for Transient Analytics Compute",
            description: "Programmatically authorize dynamic EMR clusters, Glue sessions, and transient jobs without policy bloat.",
            fields: [
              {
                id: "grantee_principal",
                label: "Grantee principal",
                type: "text",
                recommendedValue: "arn:aws:iam::123456789012:role/de-emr-ephemeral-worker-node-role",
                whyOption: "Delegates cryptographic permissions (kms:Decrypt, kms:GenerateDataKey) to dynamic or short-lived analytics workers (e.g. auto-scaled EMR Spot fleets, Athena query workers, or transient Glue Interactive Sessions) programmatically via kms:CreateGrant.",
                alternatives: "Hardcoding temporary worker roles into the permanent KMS Key Policy violates the 32 KB policy size limit and requires administrative key policy modifications on every cluster launch.",
                samplePayload: "arn:aws:iam::123456789012:role/de-emr-ephemeral-worker-node-role",
                category: "Ephemeral Authorization"
              },
              {
                id: "grant_operations",
                label: "Grant operations",
                type: "select",
                recommendedValue: "Decrypt, GenerateDataKey, DescribeKey",
                options: [
                  { value: "Decrypt, GenerateDataKey, DescribeKey", label: "Decrypt, GenerateDataKey, DescribeKey (Standard ETL worker operations)", recommended: true },
                  { value: "Decrypt only", label: "Decrypt only (Read-only consumer)", recommended: false },
                  { value: "All operations (Including admin)", label: "All operations (Dangerous)", recommended: false }
                ],
                whyOption: "Restricts the grant strictly to data-plane envelope encryption operations required for reading/writing encrypted Parquet datasets, preventing the temporary compute role from modifying key policies or scheduling key deletion.",
                alternatives: "Granting administrative actions like kms:ScheduleKeyDeletion or kms:PutKeyPolicy allows rogue compute jobs to destroy master enterprise keys.",
                samplePayload: "[\"Decrypt\", \"GenerateDataKey\", \"DescribeKey\"]",
                category: "Least Privilege Operations"
              },
              {
                id: "grant_token_enforcement",
                label: "Grant token eventual consistency mitigation (GrantTokens)",
                type: "checkbox",
                recommendedValue: "Enabled (Checked - Pass GrantToken to downstream SDK clients)",
                whyOption: "KMS Grants are eventually consistent across AWS regions and edge locations. Passing the returned GrantToken in downstream SDK requests (e.g. S3 PutObject or KMS Decrypt) guarantees immediate read-after-write consistency, preventing race condition AccessDenied errors during rapid job boot.",
                alternatives: "Omitting GrantTokens causes newly spun-up EMR nodes or Lambda instances to occasionally fail for the first 5-10 seconds after grant creation due to distributed KMS cache propagation delays.",
                samplePayload: "true",
                category: "Consistency Guarantee"
              }
            ]
          }
        ]
      }
    ]
  };

  // Register in AWS DE Global Registry
  if (typeof window !== 'undefined' && window.AWS_DE_REGISTRY) {
    window.AWS_DE_REGISTRY.registerService(serviceData);
  }

  // Export for CommonJS / Node test runners
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = serviceData;
  }
})();
