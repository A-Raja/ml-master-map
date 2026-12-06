/**
 * AWS Lake Formation - Interactive Console Walkthrough Dataset
 * Authoritative Centralized Data Lake Security & Granular Governance Specification
 * Source: AWS Management Console & spec_miner_1 architectural report
 */

(function () {
  'use strict';

  const serviceData = {
    id: "lakeformation",
    title: "AWS Lake Formation",
    fullTitle: "AWS Lake Formation Data Lake Governance",
    category: "Core Storage & Lake",
    categoryId: "storage",
    icon: "lakeformation",
    summary: "Comprehensive click-by-click console guide for zero-trust data lake security: LF-Tags (ABAC), fine-grained column/row/cell-level filtering, credential vending (STS token synthesis), catalog default permission hardening, and cross-account AWS RAM resource sharing.",
    consolePath: "AWS Lake Formation > Data lake permissions > Grant",
    steps: [
      {
        stepNumber: 1,
        stepTitle: "Data Lake Administrators & Storage Registration",
        screenHeader: "Lake Formation > Administration > Data lake administrators & Storage locations",
        breadcrumbs: ["AWS Lake Formation", "Administration", "Data lake administrators"],
        infoAlert: {
          type: "warning",
          title: "Root Authority & Credential Vending",
          content: "Configures central administrative IAM execution roles and registers underlying S3 storage prefixes with scoped STS credential vending."
        },
        sections: [
          {
            sectionTitle: "Data lake administrators",
            description: "Assign platform security officers with global data lake rights.",
            fields: [
              {
                id: "admin_principals",
                label: "Data lake administrators",
                awsParam: "DataLakeAdminRole",
                type: "select",
                recommendedValue: "DE-Lake-Admin-Role (arn:aws:iam::012345678901:role/DataPlatformAdminRole)",
                options: [
                  {
                    value: "DE-Lake-Admin-Role",
                    label: "DE-Lake-Admin-Role (arn:aws:iam::012345678901:role/DataPlatformAdminRole)",
                    recommended: true,
                    description: "Dedicated federated IAM role assumed by Data Platform operations engineers."
                  },
                  {
                    value: "IAM User",
                    label: "Individual IAM User / Root Account",
                    recommended: false,
                    description: "Individual user account lacking centralized session tracking."
                  }
                ],
                whyOption: "Dedicated IAM role separates governance administration from individual user accounts or compute execution roles. Lake Formation administrators possess global authority to grant/revoke any permission, view any table schema, and register underlying S3 locations.",
                alternatives: "Assigning individual IAM users or the AWS root account violates the principle of least privilege and introduces severe organizational security risk if credentials leak.",
                costPerfImpact: "Ensures centralized, auditable data lake access management.",
                samplePayload: "arn:aws:iam::012345678901:role/DataPlatformAdminRole"
              },
              {
                id: "database_creators",
                label: "Database creators",
                awsParam: "CreateDatabaseDefaultPermissions",
                type: "select",
                recommendedValue: "arn:aws:iam::012345678901:role/DataOpsPipelineRole",
                whyOption: "Restricts CREATE DATABASE permissions strictly to automated CI/CD deployment roles and data architects. Prevents uncontrolled sprawl of temporary or duplicate databases in the Data Catalog.",
                alternatives: "Leaving IAM_ALLOWED_PRINCIPALS in Database Creators allows any IAM role with basic Glue permissions to create unmanaged, ungoverned databases.",
                costPerfImpact: "Eliminates catalog namespace clutter and schema sprawl.",
                samplePayload: "arn:aws:iam::012345678901:role/DataOpsPipelineRole"
              }
            ]
          },
          {
            sectionTitle: "Data lake locations (Storage Registration)",
            description: "Register physical S3 storage prefixes under Lake Formation credential vending authority.",
            fields: [
              {
                id: "s3_data_lake_path",
                label: "Amazon S3 path",
                awsParam: "ResourceArn",
                type: "text",
                recommendedValue: "s3://company-lakehouse-bronze-prod-us-east-1/curated/",
                whyOption: "Registering prefix-specific paths (e.g., curated/, raw/) allows binding distinct IAM data access roles and segregating KMS keys per business domain, reinforcing multi-tenant domain boundaries.",
                alternatives: "Registering only the top-level bucket forces all domains and tiers to share a single IAM credential vending role and KMS key.",
                costPerfImpact: "Enables granular storage auditing per business domain.",
                samplePayload: "s3://company-lakehouse-bronze-prod-us-east-1/curated/"
              },
              {
                id: "lake_formation_role",
                label: "IAM role for credential vending",
                awsParam: "RoleArn",
                type: "select",
                recommendedValue: "Choose an existing IAM role: LakeFormationDataAccessRole",
                options: [
                  {
                    value: "AWSServiceRoleForLakeFormationDataAccess",
                    label: "AWSServiceRoleForLakeFormationDataAccess (Service-Linked Role)",
                    recommended: false,
                    description: "Default service-linked role cannot access cross-account buckets or custom CMKs."
                  },
                  {
                    value: "LakeFormationDataAccessRole",
                    label: "Choose an existing IAM role: LakeFormationDataAccessRole",
                    recommended: true,
                    description: "Custom user-managed IAM role supporting cross-account trust and custom KMS CMK decryption."
                  }
                ],
                whyOption: "A custom user-managed IAM role gives complete control over trust policies and STS token vending. The default Service-Linked Role cannot access cross-account S3 buckets, cannot assume roles across AWS Organizations, and cannot integrate with custom KMS Customer Managed Keys with strict key policies.",
                alternatives: "The default Service-Linked Role fails immediately in multi-account data lake environments or when using Customer Managed KMS Keys.",
                costPerfImpact: "Enables seamless multi-account data lake credential synthesis.",
                samplePayload: "arn:aws:iam::012345678901:role/LakeFormationDataAccessRole"
              },
              {
                id: "permission_mode",
                label: "Permission mode",
                awsParam: "HybridAccessEnabled",
                type: "radio",
                recommendedValue: "Hybrid access mode",
                options: [
                  {
                    value: "Lake Formation access mode only",
                    label: "Lake Formation access mode only",
                    recommended: false,
                    description: "Direct S3/IAM access is immediately disabled; queries must use Lake Formation."
                  },
                  {
                    value: "Hybrid access mode",
                    label: "Hybrid access mode",
                    recommended: true,
                    description: "Evaluates both Lake Formation and legacy IAM policies concurrently during migration."
                  }
                ],
                whyOption: "In standard mode, registering a location revokes direct S3/IAM access, instantly breaking existing Spark or EC2 applications that lack Lake Formation client drivers. Hybrid access mode evaluates both Lake Formation and IAM policies concurrently, allowing legacy workloads to function while new engines (Athena, Redshift) use LF-tags.",
                alternatives: "Disabling Hybrid access mode during an in-flight migration instantly breaks legacy ETL pipelines, data science Jupyter notebooks, and unmigrated Spark jobs with HTTP 403 AccessDenied errors.",
                costPerfImpact: "Guarantees zero downtime migration across enterprise analytical workloads.",
                samplePayload: "Hybrid access mode"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 2,
        stepTitle: "LF-Tags & Fine-Grained Access Control",
        screenHeader: "Lake Formation > Permissions > LF-Tags & Data permissions > Grant",
        breadcrumbs: ["AWS Lake Formation", "Permissions", "Data permissions", "Grant"],
        infoAlert: {
          type: "info",
          title: "Attribute-Based Access Control (ABAC)",
          content: "Replaces thousands of brittle point-to-point grants with scalable metadata tags that automatically cascade from databases down to tables and individual columns."
        },
        sections: [
          {
            sectionTitle: "LF-Tag Based Access Control",
            description: "Attribute-based access control for databases and tables.",
            fields: [
              {
                id: "lf_tag_key",
                label: "LF-Tag key",
                awsParam: "TagKey",
                type: "text",
                recommendedValue: "Confidentiality",
                whyOption: "Enables scalable Attribute-Based Access Control (ABAC) tagging across thousands of tables without individual IAM policy updates. Defines security classifications like Public, Internal, Confidential, and Restricted_PII.",
                alternatives: "Direct principal grants scale poorly and exceed IAM policy size limits. Maintaining point-to-point table grants requires updating permissions every time a new table is created ($O(N)$ vs $O(1)$).",
                costPerfImpact: "Reduces administrative access management overhead by 90% across large catalog estates.",
                samplePayload: "Confidentiality"
              },
              {
                id: "lf_tag_values",
                label: "LF-Tag values",
                awsParam: "TagValues",
                type: "text",
                recommendedValue: "Public, Internal, Confidential, Restricted_PII",
                whyOption: "Establishes discrete sensitivity classifications matching organizational data governance standards. Tags cascade downward: Database Tags -> Table Tags -> Column Tags.",
                alternatives: "Using unstandardized tag values causes permission fragmentation and policy evaluation ambiguities across analytics teams.",
                costPerfImpact: "Standardizes compliance reporting for GDPR, HIPAA, and SOC2 audits.",
                samplePayload: ["Public", "Internal", "Confidential", "Restricted_PII"]
              },
              {
                id: "lf_tag_domain_key",
                label: "Domain LF-Tag key",
                awsParam: "DomainTagKey",
                type: "text",
                recommendedValue: "BusinessDomain",
                whyOption: "Implements domain-driven data mesh architecture boundaries: Finance, Marketing, SupplyChain, and Telemetry. Allows granting domain-specific analytical roles bulk access to all current and future domain tables.",
                alternatives: "Without domain tags, cross-functional teams must grant explicit table access manually on each newly created dataset.",
                costPerfImpact: "Accelerates time-to-market for new data products in data mesh environments.",
                samplePayload: "BusinessDomain"
              }
            ]
          },
          {
            sectionTitle: "LF-Tag Assignments",
            description: "Bind governance tags to Catalog databases, tables, and sensitive columns.",
            fields: [
              {
                id: "database_tag_assignment",
                label: "Assign tags to database",
                awsParam: "LFTagsOnDatabase",
                type: "select",
                recommendedValue: "Assign BusinessDomain=Finance, Confidentiality=Confidential to database: finance_curated",
                whyOption: "Applying tags at the database level automatically inherits down to all tables and columns within that database, establishing a secure baseline classification with minimal operational touchpoints.",
                alternatives: "Tagging every individual table manually requires continuous maintenance and invites human error when new tables are added.",
                costPerfImpact: "Zero-effort automatic inheritance for all newly created tables.",
                samplePayload: {
                  "database": "finance_curated",
                  "tags": [
                    { "key": "BusinessDomain", "value": "Finance" },
                    { "key": "Confidentiality", "value": "Confidential" }
                  ]
                }
              },
              {
                id: "column_tag_override",
                label: "Assign tags to sensitive columns",
                awsParam: "LFTagsOnColumns",
                type: "text",
                recommendedValue: "Assign Confidentiality=Restricted_PII to columns: ssn, credit_card_number, tax_id",
                whyOption: "Explicit column-level LF-Tags override inherited database-level tags. This prevents general financial analysts from querying sensitive PII fields while retaining full access to non-sensitive columns.",
                alternatives: "Failing to tag sensitive columns at the column level exposes PII to anyone with general table query privileges.",
                costPerfImpact: "Eliminates need to maintain separate duplicate sanitized tables.",
                samplePayload: {
                  "columns": ["ssn", "credit_card_number", "tax_id"],
                  "tag": { "key": "Confidentiality", "value": "Restricted_PII" }
                }
              }
            ]
          }
        ]
      },
      {
        stepNumber: 3,
        stepTitle: "Catalog Settings & Zero-Trust Governance",
        screenHeader: "Lake Formation > Data Catalog > Settings",
        breadcrumbs: ["AWS Lake Formation", "Data Catalog", "Settings"],
        infoAlert: {
          type: "warning",
          title: "The #1 Lake Formation Anti-Pattern",
          content: "Default AWS Glue Catalog settings grant ALL permissions to IAM_ALLOWED_PRINCIPALS, completely bypassing Lake Formation. You must uncheck both default IAM checkboxes to enforce zero-trust security."
        },
        sections: [
          {
            sectionTitle: "Default permissions for newly created databases and tables",
            description: "Master governance settings controlling legacy IAM fallbacks.",
            fields: [
              {
                id: "default_db_iam_access",
                label: "Use only IAM access control for new databases",
                awsParam: "CreateTableDefaultPermissions:Empty",
                type: "checkbox",
                recommendedValue: "Disabled (Unchecked)",
                whyOption: "The #1 Lake Formation Anti-Pattern: When checked, AWS automatically grants ALL permissions to IAM_ALLOWED_PRINCIPALS on new databases. This bypasses Lake Formation completely, falling back to legacy coarse IAM/S3 policies. Unchecking this enforces Lake Formation governance as the sole authorization authority.",
                alternatives: "Leaving checked allows any IAM principal with s3:GetObject to query entire tables, rendering column masking and row filters completely ineffective.",
                costPerfImpact: "Enforces true zero-trust analytical access control.",
                samplePayload: false
              },
              {
                id: "default_table_iam_access",
                label: "Use only IAM access control for new tables in new databases",
                awsParam: "CreateTableDefaultPermissions:NoIAMAllowedPrincipals",
                type: "checkbox",
                recommendedValue: "Disabled (Unchecked)",
                whyOption: "Must be unchecked. If enabled, any table discovered by a Glue Crawler inherits IAM_ALLOWED_PRINCIPALS, exposing entire tables to anyone with raw S3 read permissions.",
                alternatives: "Checked enables automatic bypass of Lake Formation for all crawler-generated tables.",
                costPerfImpact: "Guarantees that automated schema discovery adheres to security boundaries.",
                samplePayload: false
              },
              {
                id: "cross_account_version",
                label: "Cross-account version settings",
                awsParam: "CrossAccountVersion",
                type: "radio",
                recommendedValue: "Version 4 (Cross-account LF-Tag and RAM sharing enabled)",
                options: [
                  {
                    value: "Version 4",
                    label: "Version 4 (Recommended)",
                    recommended: true,
                    description: "Enables LF-Tags and cross-account AWS Resource Access Manager (RAM) resource links."
                  },
                  {
                    value: "Version 1-3",
                    label: "Version 1 to 3 (Legacy)",
                    recommended: false,
                    description: "Legacy versions supporting only named catalog resource point-to-point grants."
                  }
                ],
                whyOption: "Version 4 enables sharing Catalog resources across AWS accounts using LF-Tags and AWS Resource Access Manager (RAM). Allows central data governance without data duplication.",
                alternatives: "Legacy versions 1-3 require named resource grants that do not scale across multiple business unit accounts.",
                costPerfImpact: "Enables multi-account data mesh architecture without custom synchronization tools.",
                samplePayload: "Version 4"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 4,
        stepTitle: "Data Permissions & Grant Workflow",
        screenHeader: "Lake Formation > Permissions > Data permissions > Grant",
        breadcrumbs: ["AWS Lake Formation", "Permissions", "Data permissions", "Grant"],
        infoAlert: {
          type: "info",
          title: "Least Privilege Permission Granting",
          content: "Grants granular SELECT and DESCRIBE query privileges to designated analytical roles via LF-Tag boolean expressions."
        },
        sections: [
          {
            sectionTitle: "Principals & Resources",
            description: "Define the recipient IAM roles and target Catalog resources.",
            fields: [
              {
                id: "grant_principal_type",
                label: "Principals",
                awsParam: "Principal",
                type: "select",
                recommendedValue: "arn:aws:iam::012345678901:role/FinancialDataAnalystRole",
                whyOption: "Roles enable role-based session assignment via Okta, Ping, or AWS IAM Identity Center. Never grant data lake permissions to individual IAM users.",
                alternatives: "Granting permissions to individual IAM users creates administrative sprawl, breaks auditing, and leads to orphaned grants when staff leave the organization.",
                costPerfImpact: "Integrates with enterprise Single Sign-On (SSO) governance.",
                samplePayload: "arn:aws:iam::012345678901:role/FinancialDataAnalystRole"
              },
              {
                id: "resource_selection_mode",
                label: "LF-Tags or catalog resources",
                awsParam: "ResourceMode",
                type: "radio",
                recommendedValue: "Resources matched by LF-Tags",
                options: [
                  {
                    value: "Resources matched by LF-Tags",
                    label: "Resources matched by LF-Tags",
                    recommended: true,
                    description: "Attribute-based matching: automatically applies to all tables matching tag criteria."
                  },
                  {
                    value: "Named data catalog resources",
                    label: "Named data catalog resources",
                    recommended: false,
                    description: "Point-to-point selection of specific database and table names."
                  }
                ],
                whyOption: "Named resources require creating individual grants for every table. When 500 new tables are added, 500 grants must be generated. With LF-Tags, newly created tables tagged BusinessDomain=Finance are automatically accessible to the role without administrative intervention ($O(1)$ scaling vs $O(N)$).",
                alternatives: "Named resource grants create massive operational friction, requiring manual tickets for every newly ingested table.",
                costPerfImpact: "Reduces ticket queue volume and automated permission provisioning delays.",
                samplePayload: "Resources matched by LF-Tags"
              },
              {
                id: "lf_tag_expression",
                label: "LF-Tag expression",
                awsParam: "Expression",
                type: "code",
                recommendedValue: "Tag key: BusinessDomain = Finance AND Tag key: Confidentiality IN (Internal, Confidential)",
                whyOption: "Specifies boolean matching criteria. Any database, table, or column satisfying this expression is immediately queryable by the principal.",
                alternatives: "Overly broad expressions (e.g. wildcard tags) risk granting access to Restricted_PII columns.",
                costPerfImpact: "Enforces fine-grained least-privilege query boundaries.",
                samplePayload: [
                  { "TagKey": "BusinessDomain", "TagValues": ["Finance"] },
                  { "TagKey": "Confidentiality", "TagValues": ["Internal", "Confidential"] }
                ]
              }
            ]
          },
          {
            sectionTitle: "Table & Database Permissions",
            description: "Select the specific SQL actions authorized for the principal.",
            fields: [
              {
                id: "table_permissions",
                label: "Table permissions",
                awsParam: "Permissions",
                type: "checkbox",
                recommendedValue: "Select, Describe",
                whyOption: "Least-privilege read access. Data analysts require Describe on the database to view catalog schemas, and Select + Describe on tables to execute Athena or EMR queries. Write/Alter permissions (Insert, Alter, Drop) are strictly reserved for ETL execution pipelines.",
                alternatives: "Granting Super, Alter, or Drop allows analysts to inadvertently drop production tables or corrupt catalog metadata.",
                costPerfImpact: "Prevents accidental production data loss and schema corruption.",
                samplePayload: ["SELECT", "DESCRIBE"]
              },
              {
                id: "grantable_permissions",
                label: "Grantable permissions",
                awsParam: "PermissionsWithGrantOption",
                type: "checkbox",
                recommendedValue: "None (Unchecked)",
                whyOption: "Setting Grantable permissions allows the recipient principal to delegate and grant their permissions to other users. Keep unchecked for standard analytical users and only assign to authorized Data Stewards.",
                alternatives: "Granting grantable permissions leads to uncontrolled permission delegation and privilege escalation across teams.",
                costPerfImpact: "Guarantees strict auditability of permission grants.",
                samplePayload: []
              }
            ]
          }
        ]
      },
      {
        stepNumber: 5,
        stepTitle: "Cell-Level Security: Data Filters (Row & Column Masking)",
        screenHeader: "Lake Formation > Data filters > Create data filter",
        breadcrumbs: ["AWS Lake Formation", "Data filters", "Create"],
        infoAlert: {
          type: "warning",
          title: "Granular Row & Column Access Control",
          content: "Configures row-level SQL boolean predicates and column whitelists, filtering sensitive records before data leaves S3 and enters the query engine."
        },
        sections: [
          {
            sectionTitle: "Column-level access",
            description: "Define column projection boundaries using a whitelist approach.",
            fields: [
              {
                id: "data_filter_name",
                label: "Data filter name",
                awsParam: "Name",
                type: "text",
                recommendedValue: "filter-us-analysts-transactions",
                whyOption: "Declarative filter identifier connecting target persona and table scope for simplified compliance audits.",
                alternatives: "Cryptic or ambiguous filter names make security audits difficult.",
                costPerfImpact: "Simplifies security auditability.",
                samplePayload: "filter-us-analysts-transactions"
              },
              {
                id: "target_database_table",
                label: "Target database & table",
                awsParam: "DatabaseName / TableName",
                type: "select",
                recommendedValue: "finance_curated.transactions",
                whyOption: "Binds the security filter directly to the catalog table metadata.",
                alternatives: "Binding to the wrong table causes query planning errors.",
                costPerfImpact: "Direct catalog binding.",
                samplePayload: "finance_curated.transactions"
              },
              {
                id: "column_access_type",
                label: "Column-level access",
                awsParam: "ColumnFilterMode",
                type: "radio",
                recommendedValue: "Include columns (Whitelist approach)",
                options: [
                  {
                    value: "Include columns",
                    label: "Include columns (Whitelist approach)",
                    recommended: true,
                    description: "Explicitly selects authorized columns; newly added columns are hidden automatically."
                  },
                  {
                    value: "Exclude columns",
                    label: "Exclude columns (Blacklist approach)",
                    recommended: false,
                    description: "Hides specific columns; any newly added columns are exposed by default."
                  }
                ],
                whyOption: "Whitelisting ensures zero-trust compliance. If an upstream ETL pipeline evolves the schema by adding a new sensitive column (e.g., credit_card_cvv), an Include filter hides the new column automatically. An Exclude filter exposes the new column by default until manually updated.",
                alternatives: "Blacklisting (Exclude columns) accidentally leaks newly evolved sensitive attributes whenever upstream ingestion schemas change.",
                costPerfImpact: "Prevents accidental PII leaks during schema evolution.",
                samplePayload: "Include columns"
              },
              {
                id: "included_columns",
                label: "Select columns",
                awsParam: "IncludedColumnNames",
                type: "text",
                recommendedValue: "transaction_id, customer_id, amount, currency, transaction_date",
                whyOption: "Excludes confidential columns like ssn, bank_account_number, and internal_cost_basis from the projection returned to analysts.",
                alternatives: "Including unmasked PII violates GDPR and PCI-DSS compliance regulations.",
                costPerfImpact: "Restricts scanned column data in Athena, saving query scan costs.",
                samplePayload: ["transaction_id", "customer_id", "amount", "currency", "transaction_date"]
              }
            ]
          },
          {
            sectionTitle: "Row-level access",
            description: "Define deterministic SQL predicates for partition and record pruning.",
            fields: [
              {
                id: "row_filter_mode",
                label: "Row-level access mode",
                awsParam: "RowFilterMode",
                type: "radio",
                recommendedValue: "Filter rows",
                options: [
                  { value: "All rows", label: "All rows", recommended: false },
                  { value: "Filter rows", label: "Filter rows", recommended: true }
                ],
                whyOption: "Enforces row-level filtering based on deterministic boolean expressions. Unmatched rows are pruned prior to memory materialization in Athena or EMR.",
                alternatives: "Selecting All rows exposes international data or sensitive records across jurisdictional boundaries.",
                costPerfImpact: "Ensures data residency compliance (e.g. GDPR EU-only vs US-only).",
                samplePayload: "Filter rows"
              },
              {
                id: "row_filter_expression",
                label: "Row filter expression (Athena/Presto SQL boolean)",
                awsParam: "FilterExpression",
                type: "code",
                recommendedValue: "region = 'US' AND is_fraudulent = false AND transaction_date >= '2025-01-01'",
                whyOption: "Lake Formation pushes the SQL predicate down into the query planner. Rows evaluating to FALSE or NULL are discarded before query execution. Critical Rule: Subqueries, JOINs, and aggregate functions are unsupported in row filters.",
                alternatives: "Attempting to use subqueries or aggregations causes InvalidFilterException during filter creation.",
                costPerfImpact: "Pushes filtering to the engine planner, reducing query memory usage.",
                samplePayload: "region = 'US' AND is_fraudulent = false AND transaction_date >= '2025-01-01'"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 6,
        stepTitle: "Hybrid Access Mode & Cross-Account Data Sharing via AWS RAM",
        screenHeader: "AWS Lake Formation > Data sharing & Hybrid access > Cross-account & IAM migration",
        breadcrumbs: ["AWS Lake Formation", "Permissions", "Hybrid access mode & RAM sharing"],
        infoAlert: {
          type: "info",
          title: "Dual IAM Governance & Federated Data Mesh",
          content: "Enables zero-downtime migration from legacy IAM to centralized Lake Formation governance via Hybrid Access Mode, and orchestrates cross-account data mesh sharing using AWS Resource Access Manager (RAM) without duplicating underlying S3 storage."
        },
        sections: [
          {
            sectionTitle: "Hybrid Access Mode (Dual IAM + Lake Formation Governance)",
            description: "Safely modernize access control from IAM to Lake Formation without breaking legacy data pipelines.",
            fields: [
              {
                id: "lf_hybrid_access_mode",
                label: "Hybrid access mode for catalog resources",
                awsParam: "CatalogResource:HybridAccessMode",
                type: "toggle",
                recommendedValue: "Enabled (Opt-in granular LF permissions alongside existing IAM policies)",
                whyOption: "Critical Day-2 Migration Feature: In legacy environments, thousands of existing IAM policies and ETL scripts access Glue tables directly. Enabling Hybrid Access Mode allows administrators to assign Lake Formation permissions to specific modern analytical roles (Athena, QuickSight) while allowing legacy workloads (EMR, Glue jobs) with IAM policies to continue operating without interruption.",
                alternatives: "Forcing an immediate cutover to Lake Formation breaks legacy workloads whose IAM roles have not yet been granted LF permissions, causing catastrophic enterprise-wide pipeline failures.",
                costPerfImpact: "Enables incremental, non-disruptive zero-trust security modernization.",
                samplePayload: "true"
              },
              {
                id: "lf_hybrid_engine_delegation",
                label: "Engine compatibility & LakeFormationEngineMode",
                awsParam: "EngineAccess:LakeFormationEngineMode",
                type: "radio",
                recommendedValue: "Dual authorization check (IAM or Lake Formation passes)",
                options: [
                  {
                    value: "DUAL_AUTH",
                    label: "Dual authorization check (IAM or Lake Formation passes)",
                    recommended: true,
                    description: "If IAM permits, access is granted; if Lake Formation permits, access is granted."
                  },
                  {
                    value: "LF_ONLY",
                    label: "Enforce Lake Formation only (Deny all unmanaged IAM)",
                    recommended: false,
                    description: "Strict enforcement; rejects pure IAM access."
                  }
                ],
                whyOption: "During the migration phase, if a principal possesses valid IAM permissions ('s3:GetObject' + 'glue:GetTable'), the engine grants access. If a principal is registered in Lake Formation, LF grants access with cell-level filters. Once all teams are migrated, the switch to 'Lake Formation only' is flipped cleanly.",
                alternatives: "Strict enforcement before all consumer roles are mapped results in widespread AccessDeniedException across production reporting pipelines.",
                costPerfImpact: "Provides zero-risk migration runway for enterprise data platforms.",
                samplePayload: "DUAL_AUTHORIZATION"
              }
            ]
          },
          {
            sectionTitle: "Cross-Account Data Sharing via AWS RAM",
            description: "Decentralized Data Mesh catalog sharing with zero S3 data duplication.",
            fields: [
              {
                id: "lf_cross_account_share_type",
                label: "Cross-account sharing method",
                awsParam: "DataShare:SharingMechanism",
                type: "radio",
                recommendedValue: "AWS Resource Access Manager (AWS RAM) resource share",
                options: [
                  {
                    value: "AWS_RAM",
                    label: "AWS Resource Access Manager (AWS RAM) resource share",
                    recommended: true,
                    description: "Native catalog sharing without S3 data duplication."
                  },
                  {
                    value: "IAM_ASSUME_ROLE",
                    label: "Direct cross-account IAM role assumption",
                    recommended: false,
                    description: "Legacy point-to-point role assumption."
                  }
                ],
                whyOption: "Modern Data Mesh Foundation: Shares Glue Catalog databases and tables directly with consumer AWS Accounts or entire AWS Organizations OU trees via AWS RAM. Underlying S3 data stays in the producer account; zero data is copied or replicated, completely eliminating duplicate storage costs.",
                alternatives: "Cross-account role assumption requires granting consumer users broad IAM assume-role privileges, losing fine-grained column/row level governance and complicating audit trails.",
                costPerfImpact: "Saves 100% on cross-account storage duplication costs ($0.023/GB/month for petabyte-scale data lakes).",
                samplePayload: "AWS_RAM_RESOURCE_SHARE"
              },
              {
                id: "lf_ram_target_principals",
                label: "Target AWS Account ID or Organization ARN",
                awsParam: "DataShare:Principals",
                type: "text",
                recommendedValue: "arn:aws:organizations::012345678901:ou/o-corp1234/ou-analytics-consumers",
                whyOption: "Targets an entire Organizational Unit (OU) or specific consumer AWS Account ID (e.g. 112233445566). All accounts within the OU receive the catalog share invitation automatically via AWS RAM.",
                alternatives: "Sharing with individual account IDs one by one creates administrative overhead when onboarding dozens of departmental analytical accounts.",
                costPerfImpact: "Streamlines enterprise-wide data product monetization and internal data exchange.",
                samplePayload: "arn:aws:organizations::012345678901:ou/o-corp1234/ou-analytics-consumers"
              },
              {
                id: "lf_consumer_resource_links",
                label: "Consumer catalog resource link creation",
                awsParam: "DataShare:CreateResourceLink",
                type: "toggle",
                recommendedValue: "Enabled (Create local Resource Link pointing to shared producer database)",
                whyOption: "Two-Step Governance Pattern: When the consumer account accepts the RAM share, the shared database appears as a shared resource. The consumer data lake admin creates a local 'Resource Link' (e.g. 'shared_producer_finance_db') in their own local Glue Catalog. Local queries ('SELECT * FROM shared_producer_finance_db.transactions') execute seamlessly as if the table were local.",
                alternatives: "Without a resource link, local Athena and EMR engines cannot resolve the foreign catalog ARN, preventing standard SQL syntax.",
                costPerfImpact: "Delivers seamless local query experience over federated remote data lake assets.",
                samplePayload: {
                  "ResourceLinkName": "link_producer_bronze_telemetry",
                  "TargetDatabase": "company_lakehouse_bronze"
                }
              },
              {
                id: "lf_cross_account_grantable_permissions",
                label: "Grantable permissions (Delegated administration)",
                awsParam: "DataShare:GrantOption",
                type: "checkbox",
                recommendedValue: "Describe, Select (With Grant Option)",
                whyOption: "Grant Option allows the consumer account's Data Lake Administrator to sub-grant access to specific internal IAM roles, analysts, or groups within their account, without requiring the producer account to micromanage individual consumer identities.",
                alternatives: "Omitting Grant Option requires the producer account security team to manage permissions for thousands of consumer users individually, completely breaking decentralized Data Mesh ownership.",
                costPerfImpact: "Decentralizes governance, eliminating administrative bottlenecks between central IT and business domains.",
                samplePayload: [
                  "DESCRIBE",
                  "SELECT",
                  "GRANT_OPTION"
                ]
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
