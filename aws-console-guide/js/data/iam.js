/**
 * AWS Data Engineering Console Walkthrough Dataset: AWS IAM
 * Authoritative click-by-click console guide for modern data lake identity and access management.
 *
 * Covers:
 * - Service principals & trust relationships (Glue, EMR, Redshift, Lambda)
 * - Customer Managed Policies vs AWS Managed Policies (least privilege S3 bucket scoping)
 * - Permission boundaries for multi-tenant data engineering environments
 * - EMR dual-role model (EMR_DefaultRole vs EMR_EC2_DefaultRole)
 * - Fine-grained condition keys (s3:prefix partition isolation, kms:ViaService, aws:SourceArn confused deputy protection)
 */

(function () {
  'use strict';

  const serviceData = {
    id: "iam",
    title: "AWS IAM",
    fullTitle: "AWS Identity and Access Management (IAM)",
    category: "Orchestration, Compute & Security",
    categoryId: "security",
    icon: "iam-icon",
    summary: "Security foundation governing service principals, trust relationships, least-privilege customer managed policies, permission boundaries, and S3 condition keys.",
    consolePath: "AWS IAM > Roles > Create role",
    steps: [
      {
        stepNumber: 1,
        stepTitle: "Trusted Entity & Service Principal",
        screenHeader: "IAM > Roles > Create role",
        breadcrumbs: ["AWS IAM", "Roles", "Create role"],
        infoAlert: {
          type: "info",
          title: "Service Principals in AWS Data Engineering",
          content: "AWS compute services (AWS Glue, Amazon EMR, Amazon Redshift, AWS Lambda) must be granted explicit permission to assume an IAM role via sts:AssumeRole. Selecting the exact service principal is the first prerequisite."
        },
        sections: [
          {
            sectionTitle: "Trusted entity type",
            description: "Allow AWS services to assume roles via AWS Security Token Service (STS).",
            fields: [
              {
                id: "trusted_entity",
                label: "Trusted entity type",
                type: "radio",
                recommendedValue: "AWS service",
                options: [
                  { value: "AWS service", label: "AWS service (Glue, EMR, Redshift, Lambda)", recommended: true },
                  { value: "AWS account", label: "AWS account (Cross-account access)", recommended: false },
                  { value: "Web identity", label: "Web identity (OIDC for GitHub Actions or EKS)", recommended: false },
                  { value: "SAML 2.0 federation", label: "SAML 2.0 federation (Corporate SSO)", recommended: false }
                ],
                whyOption: "Allows an AWS service (Glue, EMR, Lambda, Redshift) to assume the role via AWS Security Token Service (sts:AssumeRole) to perform data lake actions on your behalf.",
                alternatives: "AWS account is used only for cross-account data shares. Web identity (OIDC) is used for CI/CD runners or Kubernetes pod identities. Selecting the wrong trusted entity blocks AWS managed services from assuming the role.",
                samplePayload: "AWS_SERVICE",
                category: "Trust Architecture"
              },
              {
                id: "service_principal",
                label: "Use case",
                type: "select",
                recommendedValue: "Glue",
                options: [
                  { value: "Glue", label: "Glue (AWS Glue ETL & Crawlers)", recommended: true },
                  { value: "EMR", label: "EMR (Elastic MapReduce Clusters)", recommended: false },
                  { value: "Lambda", label: "Lambda (Serverless Compute)", recommended: false },
                  { value: "Redshift - Customizable", label: "Redshift - Customizable (Spectrum & COPY)", recommended: false }
                ],
                whyOption: "Configures glue.amazonaws.com in the role trust relationship document, enabling AWS Glue ETL jobs and schema crawlers to authenticate and run securely.",
                alternatives: "Selecting the wrong service principal (e.g. EC2 instead of Glue) prevents the Glue service from assuming the role, resulting in immediate InvalidRoleException during job dispatch.",
                samplePayload: "glue.amazonaws.com",
                category: "Principal Binding"
              },
              {
                id: "trust_policy_json",
                label: "Trust relationship policy document",
                type: "code",
                recommendedValue: "{\n  \"Version\": \"2012-10-17\",\n  \"Statement\": [\n    {\n      \"Effect\": \"Allow\",\n      \"Principal\": {\n        \"Service\": \"glue.amazonaws.com\"\n      },\n      \"Action\": \"sts:AssumeRole\"\n    }\n  ]\n}",
                whyOption: "The authoritative STS AssumeRole trust policy. Explicitly authorizes the Glue service principal to exchange its identity for temporary role credentials.",
                alternatives: "Omitting the trust policy or misspelling the service domain prevents the service from assuming the role entirely.",
                samplePayload: "{\n  \"Version\": \"2012-10-17\",\n  \"Statement\": [\n    {\n      \"Effect\": \"Allow\",\n      \"Principal\": {\n        \"Service\": \"glue.amazonaws.com\"\n      },\n      \"Action\": \"sts:AssumeRole\"\n    }\n  ]\n}",
                category: "Trust Document"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 2,
        stepTitle: "Customer Managed Policies & Boundaries",
        screenHeader: "IAM > Policies > Create policy",
        breadcrumbs: ["AWS IAM", "Policies", "Create policy"],
        infoAlert: {
          type: "warning",
          title: "The AWS Managed Policy Pitfall (AWSGlueServiceRole)",
          content: "Attaching only AWSGlueServiceRole to a Glue job causes immediate '403 Access Denied' when reading S3! AWS managed policies grant access to Glue APIs, but contain ZERO permissions for your custom S3 data lake buckets or KMS keys."
        },
        sections: [
          {
            sectionTitle: "Policy definition",
            description: "Least-privilege S3 bucket ARN scoping and KMS decryption permissions.",
            fields: [
              {
                id: "policy_type",
                label: "Policy type",
                type: "radio",
                recommendedValue: "Customer managed policy",
                options: [
                  { value: "Customer managed policy", label: "Customer managed policy (Scoped least privilege)", recommended: true },
                  { value: "AWS managed policy", label: "AWS managed policy (AWSGlueServiceRole / AdministratorAccess)", recommended: false }
                ],
                whyOption: "Customer Managed Policies allow precise scoping to enterprise lakehouse buckets (raw, curated) and KMS encryption key ARNs, enforcing least-privilege security compliance.",
                alternatives: "AWS managed policies (e.g. AWSGlueServiceRole) lack S3 bucket permissions or grant overly broad wildcard access (*:*). Attaching AdministratorAccess is an extreme security anti-pattern.",
                samplePayload: "CUSTOMER_MANAGED",
                category: "Governance"
              },
              {
                id: "permissions_boundary",
                label: "Set permissions boundary",
                type: "select",
                recommendedValue: "DE-Engineer-Permission-Boundary",
                options: [
                  { value: "DE-Engineer-Permission-Boundary", label: "DE-Engineer-Permission-Boundary (Enterprise Guardrail)", recommended: true },
                  { value: "None", label: "None (Unbounded)", recommended: false }
                ],
                whyOption: "Sets the maximum permissions boundary that this role can ever have, preventing privilege escalation even if someone attaches AdministratorAccess later.",
                alternatives: "Omitting boundaries in multi-tenant environments allows developers to create roles with higher privileges than their own, violating SOC2 security boundaries.",
                samplePayload: "arn:aws:iam::123456789012:policy/DE-Engineer-Permission-Boundary",
                category: "Guardrails"
              },
              {
                id: "policy_name",
                label: "Policy name",
                type: "text",
                recommendedValue: "de-glue-datalake-access-policy",
                whyOption: "Follows clear naming conventions identifying service and purpose (de-glue-datalake-access-policy), simplifying auditing and Infrastructure as Code tracking.",
                alternatives: "Vague policy names make permission discovery and routine security audits painful across large engineering organizations.",
                samplePayload: "de-glue-datalake-access-policy",
                category: "Naming"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 3,
        stepTitle: "Data Engineering Policy Document JSON",
        screenHeader: "IAM > Policies > Create policy > JSON Editor",
        breadcrumbs: ["AWS IAM", "Policies", "Create policy", "JSON"],
        infoAlert: {
          type: "info",
          title: "Scoped Data Lake Policy Structure",
          content: "A complete data engineering policy must grant: 1) S3 bucket read/write, 2) Glue Data Catalog metadata access, 3) KMS key decrypt with kms:ViaService condition, and 4) CloudWatch log streaming."
        },
        sections: [
          {
            sectionTitle: "Permissions Policy Document",
            description: "JSON policy document granting granular lakehouse access.",
            fields: [
              {
                id: "policy_json",
                label: "Policy document (JSON)",
                type: "code",
                recommendedValue: "{\n  \"Version\": \"2012-10-17\",\n  \"Statement\": [\n    {\n      \"Sid\": \"DataLakeS3Access\",\n      \"Effect\": \"Allow\",\n      \"Action\": [\n        \"s3:GetObject\",\n        \"s3:PutObject\",\n        \"s3:DeleteObject\",\n        \"s3:ListBucket\"\n      ],\n      \"Resource\": [\n        \"arn:aws:s3:::company-lakehouse-raw\",\n        \"arn:aws:s3:::company-lakehouse-raw/*\",\n        \"arn:aws:s3:::company-lakehouse-curated\",\n        \"arn:aws:s3:::company-lakehouse-curated/*\"\n      ]\n    },\n    {\n      \"Sid\": \"GlueCatalogAccess\",\n      \"Effect\": \"Allow\",\n      \"Action\": [\n        \"glue:GetDatabase\",\n        \"glue:GetDatabases\",\n        \"glue:GetTable\",\n        \"glue:GetTables\",\n        \"glue:GetPartition\",\n        \"glue:GetPartitions\",\n        \"glue:CreateTable\",\n        \"glue:UpdateTable\",\n        \"glue:BatchCreatePartition\",\n        \"glue:BatchUpdatePartition\"\n      ],\n      \"Resource\": \"*\"\n    },\n    {\n      \"Sid\": \"KMSDataKeyAccess\",\n      \"Effect\": \"Allow\",\n      \"Action\": [\n        \"kms:Decrypt\",\n        \"kms:GenerateDataKey\"\n      ],\n      \"Resource\": \"arn:aws:kms:us-east-1:123456789012:key/de-lakehouse-kms-key\",\n      \"Condition\": {\n        \"StringEquals\": {\n          \"kms:ViaService\": \"s3.us-east-1.amazonaws.com\"\n        }\n      }\n    },\n    {\n      \"Sid\": \"CloudWatchLogging\",\n      \"Effect\": \"Allow\",\n      \"Action\": [\n        \"logs:CreateLogGroup\",\n        \"logs:CreateLogStream\",\n        \"logs:PutLogEvents\"\n      ],\n      \"Resource\": \"arn:aws:logs:us-east-1:123456789012:log-group:/aws-glue/*\"\n    }\n  ]\n}",
                whyOption: "Production least-privilege customer managed policy. Scopes S3 access specifically to lakehouse buckets (raw, curated), grants Glue Data Catalog schema operations, restricts KMS decryption strictly to requests originating via S3 (kms:ViaService), and enables CloudWatch logging.",
                alternatives: "Wildcard policies (Resource: *) expose sensitive operational buckets to accidental writes or deletions, violating data governance standards.",
                samplePayload: "{\n  \"Version\": \"2012-10-17\",\n  \"Statement\": [\n    {\n      \"Sid\": \"DataLakeS3Access\",\n      \"Effect\": \"Allow\",\n      \"Action\": [\"s3:GetObject\", \"s3:PutObject\", \"s3:ListBucket\"],\n      \"Resource\": [\"arn:aws:s3:::company-lakehouse-raw/*\", \"arn:aws:s3:::company-lakehouse-raw\"]\n    }\n  ]\n}",
                category: "Policy Document"
              },
              {
                id: "policy_validation",
                label: "IAM Policy Simulator validation",
                type: "radio",
                recommendedValue: "Zero Errors (IAM Policy Simulator Validated)",
                options: [
                  { value: "Zero Errors (IAM Policy Simulator Validated)", label: "Zero Errors (IAM Policy Simulator Validated)", recommended: true },
                  { value: "Syntax warnings ignored", label: "Syntax warnings ignored", recommended: false }
                ],
                whyOption: "Validates all Action and Resource statements against AWS IAM schema models, preventing malformed ARNs from causing silent job aborts.",
                alternatives: "Deploying unvalidated policies risks syntax errors that cause entire data pipelines to halt unexpectedly in production.",
                samplePayload: "VALIDATED",
                category: "Validation"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 4,
        stepTitle: "DE Service Roles & Condition Keys",
        screenHeader: "IAM > Roles > Role details > Trust relationships & Condition keys",
        breadcrumbs: ["AWS IAM", "Roles", "Role details", "Trust relationships"],
        infoAlert: {
          type: "warning",
          title: "The Confused Deputy Defense",
          content: "When configuring cross-service invocations or external account roles, always enforce aws:SourceAccount and aws:SourceArn condition keys in trust policies to prevent cross-tenant confused deputy exploits."
        },
        sections: [
          {
            sectionTitle: "Cross-Service Trust & ABAC Isolation",
            description: "EMR dual-role model, Redshift Spectrum permissions, and fine-grained condition keys.",
            fields: [
              {
                id: "emr_dual_role_model",
                label: "EMR Dual-Role Architecture",
                type: "radio",
                recommendedValue: "Dual-Role (EMR_DefaultRole for service + EMR_EC2_DefaultRole for EC2)",
                options: [
                  { value: "Dual-Role (EMR_DefaultRole for service + EMR_EC2_DefaultRole for EC2)", label: "Dual-Role (Separated Service Role & Instance Profile)", recommended: true },
                  { value: "Single Combined Role", label: "Single Combined Role (Shared Permissions)", recommended: false }
                ],
                whyOption: "EMR requires two distinct roles: 1) EMR Service Role (elasticmapreduce.amazonaws.com) to provision EC2 instances, EBS volumes, and security groups; 2) EMR EC2 Instance Profile (ec2.amazonaws.com) assigned to cluster worker nodes to read/write S3 data lakes and access Glue Catalog.",
                alternatives: "Attempting to assign a single role introduces security vulnerabilities where EC2 worker user code gains cluster termination and infrastructure provisioning permissions.",
                samplePayload: "EMR_DUAL_ROLE",
                category: "EMR Security"
              },
              {
                id: "redshift_spectrum_role",
                label: "Amazon Redshift S3 Access Role",
                type: "select",
                recommendedValue: "de-redshift-spectrum-s3-role (Principal: redshift.amazonaws.com)",
                whyOption: "Assumed by redshift.amazonaws.com. Grants s3:GetObject and s3:ListBucket for Redshift Spectrum external tables and COPY commands, plus s3:PutObject for UNLOAD commands.",
                alternatives: "Without this role explicitly associated in Redshift Console (Clusters > Actions > Manage IAM roles), Spectrum queries fail with 'User does not have permission to assume role'.",
                samplePayload: "arn:aws:iam::123456789012:role/de-redshift-spectrum-s3-role",
                category: "Redshift Security"
              },
              {
                id: "condition_s3_prefix",
                label: "S3 Partition Isolation Condition Key",
                type: "text",
                recommendedValue: "s3:prefix: ['curated/finance/*']",
                whyOption: "Enforces folder and partition path isolation directly in IAM. Ensures finance data pipelines can only access finance partitions, preventing lateral data exfiltration across departments.",
                alternatives: "Without prefix conditions, any role with s3:GetObject on the bucket ARN can read all departmental folders and raw historical dumps.",
                samplePayload: "{\"StringLike\": {\"s3:prefix\": [\"curated/finance/*\"]}}",
                category: "Data Isolation"
              },
              {
                id: "condition_confused_deputy",
                label: "Confused Deputy Protection Keys",
                type: "text",
                recommendedValue: "aws:SourceAccount and aws:SourceArn",
                whyOption: "Defends against the Confused Deputy problem by ensuring AWS services only assume your IAM role when responding to requests originating specifically from your designated pipeline resource ARN.",
                alternatives: "Omitting SourceAccount and SourceArn allows malicious actors in other AWS accounts to trick AWS services into assuming your role to read your private data lake.",
                samplePayload: "{\"StringEquals\": {\"aws:SourceAccount\": \"123456789012\"}}",
                category: "Confused Deputy"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 5,
        stepTitle: "Permissions Boundaries & Cross-Account STS AssumeRole with ExternalId",
        screenHeader: "IAM > Roles > Create role / Edit role > Permissions boundary & Trust relationships",
        breadcrumbs: ["AWS IAM", "Roles", "Role details", "Permissions Boundary & Trust Policy"],
        infoAlert: {
          type: "warning",
          title: "The Confused Deputy Attack Vector",
          content: "When delegating role assumption to a third-party SaaS vendor (e.g., Databricks, Snowflake, Fivetran, Starburst), an attacker can register with that same vendor and supply YOUR role ARN. If the vendor does not require and pass a unique sts:ExternalId, the vendor's service becomes a confused deputy, allowing the attacker to read your enterprise data lake."
        },
        sections: [
          {
            sectionTitle: "Permissions Boundary for Delegated Admin",
            description: "Establish an immutable security ceiling for delegated IAM role creation.",
            fields: [
              {
                id: "permissions_boundary_policy",
                label: "Permissions boundary policy",
                type: "select",
                recommendedValue: "arn:aws:iam::123456789012:policy/DE-Developer-Permissions-Boundary",
                options: [
                  { value: "arn:aws:iam::123456789012:policy/DE-Developer-Permissions-Boundary", label: "DE-Developer-Permissions-Boundary (Enforces maximum permission ceiling)", recommended: true },
                  { value: "None (Unbounded)", label: "Create role without a permissions boundary", recommended: false }
                ],
                whyOption: "Enforces a strict maximum permission ceiling on roles created by Data Platform engineers or CI/CD pipelines. Even if an engineer attaches AdministratorAccess to a new Lambda or Glue role, the role can NEVER exceed the boundary (e.g., cannot delete CloudTrail logs, access billing, or modify security VPCs).",
                alternatives: "Omitting permissions boundaries creates privilege escalation vulnerabilities where non-admin data engineers can create a role with iam:* and take over the entire AWS organization.",
                samplePayload: "{\n  \"Version\": \"2012-10-17\",\n  \"Statement\": [\n    {\n      \"Sid\": \"AllowDataServicesOnly\",\n      \"Effect\": \"Allow\",\n      \"Action\": [\n        \"s3:*\",\n        \"glue:*\",\n        \"athena:*\",\n        \"kms:Decrypt\",\n        \"kms:GenerateDataKey*\",\n        \"logs:*\"\n      ],\n      \"Resource\": \"*\"\n    },\n    {\n      \"Sid\": \"DenySecurityModifications\",\n      \"Effect\": \"Deny\",\n      \"Action\": [\n        \"iam:*\",\n        \"cloudtrail:*\",\n        \"organizations:*\",\n        \"guardduty:*\"\n      ],\n      \"Resource\": \"*\"\n    }\n  ]\n}",
                category: "Governance & Guardrails"
              },
              {
                id: "boundary_enforcement_condition",
                label: "Boundary self-enforcement condition (iam:PermissionsBoundary)",
                type: "code",
                recommendedValue: "StringEquals: { 'iam:PermissionsBoundary': 'arn:aws:iam::123456789012:policy/DE-Developer-Permissions-Boundary' }",
                whyOption: "In the data engineer's IAM policy, allows iam:CreateRole and iam:PutRolePolicy ONLY IF the request includes the specified permissions boundary. Prevents developers from creating unbound backdoor roles.",
                alternatives: "Without condition enforcement, engineers can simply bypass the boundary by creating new roles with PermissionsBoundary=None.",
                samplePayload: "{\n  \"Sid\": \"EnforceRoleBoundaryOnCreation\",\n  \"Effect\": \"Allow\",\n  \"Action\": [\n    \"iam:CreateRole\",\n    \"iam:AttachRolePolicy\",\n    \"iam:PutRolePolicy\"\n  ],\n  \"Resource\": \"arn:aws:iam::123456789012:role/de-*\",\n  \"Condition\": {\n    \"StringEquals\": {\n      \"iam:PermissionsBoundary\": \"arn:aws:iam::123456789012:policy/DE-Developer-Permissions-Boundary\"\n    }\n  }\n}",
                category: "Privilege Escalation Defense"
              }
            ]
          },
          {
            sectionTitle: "Cross-Account Trust Policy & ExternalId (Confused Deputy Mitigation)",
            description: "Securely configure trust policies for third-party platforms and cross-account analytics.",
            fields: [
              {
                id: "trusted_principal_arn",
                label: "Trusted cross-account entity",
                type: "text",
                recommendedValue: "arn:aws:iam::987654321098:root",
                whyOption: "Explicitly designates the foreign AWS account or third-party data vendor authorized to request temporary credentials via sts:AssumeRole.",
                alternatives: "Using wildcard * or broad principal definitions allows any AWS entity to attempt role assumption.",
                samplePayload: "arn:aws:iam::987654321098:root",
                category: "Cross-Account Trust"
              },
              {
                id: "external_id_condition",
                label: "sts:ExternalId condition",
                type: "text",
                recommendedValue: "c8e14d23-74a9-4b68-b8c7-98319f35e912 (Unique tenant GUID)",
                whyOption: "Mitigates the Confused Deputy vulnerability. When a SaaS analytics vendor assumes the role on your behalf, it MUST supply this secret tenant identifier. A rogue third-party customer cannot trick the SaaS provider into assuming your role without knowing your unique ExternalId.",
                alternatives: "Omitting sts:ExternalId in cross-account vendor trust relationships exposes your AWS environment to unauthorized access via third-party platform confused deputy attacks.",
                samplePayload: "{\n  \"Version\": \"2012-10-17\",\n  \"Statement\": [\n    {\n      \"Effect\": \"Allow\",\n      \"Principal\": {\n        \"AWS\": \"arn:aws:iam::987654321098:root\"\n      },\n      \"Action\": \"sts:AssumeRole\",\n      \"Condition\": {\n        \"StringEquals\": {\n          \"sts:ExternalId\": \"c8e14d23-74a9-4b68-b8c7-98319f35e912\"\n        }\n      }\n    }\n  ]\n}",
                category: "Confused Deputy Defense"
              },
              {
                id: "mfa_requirement",
                label: "MFA authentication condition (aws:MultiFactorAuthPresent)",
                type: "radio",
                recommendedValue: "Optional for automated SaaS / Enforce true for human interactive assume-role",
                options: [
                  { value: "Optional for automated SaaS / Enforce true for human interactive assume-role", label: "Enforce MFA for human roles, bypass for machine automated STS calls", recommended: true },
                  { value: "Enforce MFA for all assume role operations", label: "Enforce MFA globally (Breaks non-interactive automation)", recommended: false }
                ],
                whyOption: "Permits automated cross-account pipeline jobs (e.g., automated overnight replication sync) to assume roles via API keys while enforcing hardware MFA tokens for interactive cross-account administrative troubleshooting.",
                alternatives: "Enforcing MFA across automated API integrations causes batch scripts and third-party data sync tools to crash with AccessDenied: Multi-Factor Authentication required.",
                samplePayload: "{\n  \"Bool\": {\n    \"aws:MultiFactorAuthPresent\": \"true\"\n  }\n}",
                category: "Session Security"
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
