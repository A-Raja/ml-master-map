/**
 * AWS Data Engineering Console Walkthrough Dataset: AWS VPC Endpoints & PrivateLink
 * Authoritative click-by-click console guide for private lakehouse networking and cost elimination.
 *
 * Covers:
 * - S3 Gateway Endpoints: $0.00 / FREE zero-cost data transfer, prefix list route table injection
 * - Interface Endpoints (AWS PrivateLink): Glue, KMS, Athena, Lambda ENIs
 * - Private DNS name resolution mechanics
 * - Multi-AZ ENI high availability architecture
 * - VPC Endpoint policies restricting traffic exclusively to enterprise lake buckets (exfiltration defense)
 * - VPC DNS hostnames and DNS resolution prerequisites
 */

(function () {
  'use strict';

  const serviceData = {
    id: "vpc_endpoints",
    title: "VPC Endpoints & PrivateLink",
    fullTitle: "AWS VPC Endpoints & PrivateLink",
    category: "Orchestration, Compute & Security",
    categoryId: "security",
    icon: "vpce-icon",
    summary: "Private lakehouse networking: $0/GB S3 Gateway endpoints, route table injection, PrivateLink Interface endpoints for Glue/KMS/Lambda, and Private DNS resolution.",
    consolePath: "VPC > Virtual private cloud > Endpoints > Create endpoint",
    steps: [
      {
        stepNumber: 1,
        stepTitle: "S3 Gateway Endpoint ($0/GB Private Access)",
        screenHeader: "VPC > Endpoints > Create endpoint",
        breadcrumbs: ["Amazon VPC", "Endpoints", "Create endpoint"],
        infoAlert: {
          type: "info",
          title: "The $0.00 / FREE S3 Gateway Endpoint",
          content: "Always use Gateway Endpoints for Amazon S3 and DynamoDB. S3 Gateway endpoints are completely FREE ($0.00/hour, $0.00/GB processed), eliminating NAT Gateway data processing fees ($0.045/GB) and saving thousands of dollars monthly."
        },
        sections: [
          {
            sectionTitle: "Endpoint configuration",
            description: "Configure route table prefixes for zero-cost S3 data lake access.",
            fields: [
              {
                id: "service_category",
                label: "Service category",
                type: "radio",
                recommendedValue: "AWS services",
                options: [
                  { value: "AWS services", label: "AWS services (S3, DynamoDB, Glue, KMS, Athena)", recommended: true },
                  { value: "PrivateLink Ready partner services", label: "PrivateLink Ready partner services (Snowflake, Databricks)", recommended: false },
                  { value: "Other endpoint services", label: "Other endpoint services (Custom Endpoint Services)", recommended: false }
                ],
                whyOption: "Standard AWS managed service endpoint.",
                alternatives: "PrivateLink partner services route to third-party SaaS providers like Snowflake or Databricks. Custom endpoint services route to internal private services.",
                samplePayload: "AWS_SERVICES",
                category: "Category"
              },
              {
                id: "s3_endpoint_type",
                label: "Services",
                type: "select",
                recommendedValue: "com.amazonaws.us-east-1.s3 (Gateway)",
                options: [
                  { value: "com.amazonaws.us-east-1.s3 (Gateway)", label: "com.amazonaws.us-east-1.s3 (Type: Gateway - FREE $0/GB)", recommended: true },
                  { value: "com.amazonaws.us-east-1.s3 (Interface)", label: "com.amazonaws.us-east-1.s3 (Type: Interface - $0.01/hr + $0.01/GB)", recommended: false }
                ],
                whyOption: "Completely FREE: zero hourly charge, zero per-GB data transfer fee for petabyte data lakes. Connects private subnets directly to the S3 network fabric.",
                alternatives: "Interface endpoint for S3 costs $0.01/GB processed, adding thousands in monthly data fees. For a 100TB data lake, the Interface endpoint adds $1,000/month, whereas the Gateway endpoint is completely FREE!",
                samplePayload: "com.amazonaws.us-east-1.s3",
                category: "Service Selection"
              },
              {
                id: "gateway_vpc",
                label: "VPC",
                type: "select",
                recommendedValue: "vpc-0a1b2c3d4e (Data-Platform-VPC)",
                whyOption: "Selects the VPC where Glue, EMR, and Lambda compute workloads execute.",
                alternatives: "Selecting the wrong VPC isolates compute from private S3 route table routes.",
                samplePayload: "vpc-0a1b2c3d4e",
                category: "VPC Binding"
              },
              {
                id: "route_tables",
                label: "Route tables",
                type: "select",
                recommendedValue: "rtb-private-etl-subnets (All private route tables)",
                whyOption: "Automatically injects a prefix list route (pl-63a5400a -> vpce-xxxx) into selected route tables. Any traffic from private subnets to S3 IPs is immediately redirected across AWS internal private backbone without leaving the VPC.",
                alternatives: "Forgetting to check private route tables means traffic continues routing to the NAT Gateway (or drops entirely if no NAT exists).",
                samplePayload: "rtb-private-etl-subnets",
                category: "Route Table Injection"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 2,
        stepTitle: "Interface Endpoints (PrivateLink for Glue, KMS, Athena)",
        screenHeader: "VPC > Endpoints > Create endpoint",
        breadcrumbs: ["Amazon VPC", "Endpoints", "Create endpoint (Interface)"],
        infoAlert: {
          type: "warning",
          title: "Private DNS Name Resolution is CRITICAL",
          content: "Always check 'Enable Private DNS name'. This ensures standard SDK endpoint hostnames (e.g. glue.us-east-1.amazonaws.com) resolve directly to the private ENI IP addresses, requiring ZERO code changes in Spark, Boto3, or Python scripts."
        },
        sections: [
          {
            sectionTitle: "Interface PrivateLink settings",
            description: "Deploy private ENIs and configure Private DNS resolution.",
            fields: [
              {
                id: "enable_private_dns",
                label: "Enable Private DNS name",
                type: "checkbox",
                recommendedValue: "Enabled (Checked)",
                whyOption: "Resolves standard service hostnames (glue.us-east-1.amazonaws.com) directly to private ENIs, allowing application code, Spark scripts, and Boto3 SDK calls to work seamlessly without overriding endpoint URLs.",
                alternatives: "Disabled requires manually rewriting endpoint URLs in every Python SDK and Spark script. Otherwise, SDK calls resolve to public AWS IPs, resulting in connection timeouts from private subnets lacking NAT.",
                samplePayload: "true",
                category: "DNS Resolution"
              },
              {
                id: "interface_services",
                label: "Services",
                type: "select",
                recommendedValue: "com.amazonaws.us-east-1.glue (and kms, athena, kinesis-streams)",
                options: [
                  { value: "com.amazonaws.us-east-1.glue", label: "com.amazonaws.us-east-1.glue (AWS Glue API)", recommended: true },
                  { value: "com.amazonaws.us-east-1.kms", label: "com.amazonaws.us-east-1.kms (AWS KMS API)", recommended: false },
                  { value: "com.amazonaws.us-east-1.athena", label: "com.amazonaws.us-east-1.athena (Amazon Athena API)", recommended: false },
                  { value: "com.amazonaws.us-east-1.kinesis-streams", label: "com.amazonaws.us-east-1.kinesis-streams (Kinesis Data Streams API)", recommended: false }
                ],
                whyOption: "Creates elastic network interfaces (ENIs) with private IP addresses in your VPC subnets, allowing private ETL code to call AWS APIs without a NAT Gateway or internet gateway.",
                alternatives: "If missing, Glue jobs or Lambdas inside a private VPC cannot reach glue.us-east-1.amazonaws.com or kms.us-east-1.amazonaws.com and timeout.",
                samplePayload: "com.amazonaws.us-east-1.glue",
                category: "API Endpoints"
              },
              {
                id: "interface_vpc",
                label: "VPC",
                type: "select",
                recommendedValue: "vpc-0a1b2c3d4e (Data-Platform-VPC)",
                whyOption: "Target data platform VPC hosting private compute workloads.",
                alternatives: "Selecting wrong VPC provisions ENIs in disconnected network boundaries.",
                samplePayload: "vpc-0a1b2c3d4e",
                category: "VPC Binding"
              },
              {
                id: "interface_subnets",
                label: "Subnets",
                type: "select",
                recommendedValue: "Select 1 subnet in each AZ (subnet-private-1a, 1b, 1c)",
                whyOption: "Deploys an Interface ENI in each AZ, guaranteeing resilience if one AZ experiences downtime.",
                alternatives: "Choosing only 1 subnet causes regional single-point-of-failure; if that AZ experiences an impairment, all ETL API calls fail.",
                samplePayload: "subnet-private-1a,subnet-private-1b,subnet-private-1c",
                category: "Multi-AZ Resilience"
              },
              {
                id: "interface_security_groups",
                label: "Security groups",
                type: "select",
                recommendedValue: "sg-vpce-https-inbound",
                whyOption: "Security group attached to the Interface ENI must allow inbound TCP port 443 (HTTPS) from your VPC compute security group (Glue, EMR, Lambda).",
                alternatives: "Blocking port 443 causes all API requests to hang indefinitely and fail with connection timeouts.",
                samplePayload: "sg-vpce-https-inbound",
                category: "Network Access Control"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 3,
        stepTitle: "Gateway Endpoint Policy (Least Privilege & Exfiltration Prevention)",
        screenHeader: "VPC > Endpoints > Endpoints details > Policy",
        breadcrumbs: ["Amazon VPC", "Endpoints", "Endpoint details", "Policy"],
        infoAlert: {
          type: "info",
          title: "Data Exfiltration Defense",
          content: "A custom S3 Endpoint Policy ensures that compute nodes inside your VPC can only communicate with your approved corporate data lake buckets, preventing malicious or accidental data transfers to personal external S3 buckets."
        },
        sections: [
          {
            sectionTitle: "Endpoint Policy Definition",
            description: "Restrict VPC egress strictly to enterprise lakehouse buckets.",
            fields: [
              {
                id: "endpoint_policy",
                label: "Policy",
                type: "radio",
                recommendedValue: "Custom (Restricting S3 access to Enterprise Lake Buckets only)",
                options: [
                  { value: "Custom (Restricting S3 access to Enterprise Lake Buckets only)", label: "Custom (Restricted to corporate lakehouse buckets)", recommended: true },
                  { value: "Full access", label: "Full access (Default - Allows any bucket in AWS)", recommended: false }
                ],
                whyOption: "Restricts VPC compute from exfiltrating sensitive data to external personal S3 buckets.",
                alternatives: "Full access allows any S3 action to any bucket in the world, enabling potential data exfiltration by compromised worker nodes.",
                samplePayload: "CUSTOM",
                category: "Exfiltration Control"
              },
              {
                id: "endpoint_policy_json",
                label: "Endpoint policy document (JSON)",
                type: "code",
                recommendedValue: "{\n  \"Version\": \"2012-10-17\",\n  \"Statement\": [\n    {\n      \"Sid\": \"AllowEnterpriseDataLakeOnly\",\n      \"Effect\": \"Allow\",\n      \"Principal\": \"*\",\n      \"Action\": [\n        \"s3:GetObject\",\n        \"s3:PutObject\",\n        \"s3:ListBucket\"\n      ],\n      \"Resource\": [\n        \"arn:aws:s3:::company-lakehouse-raw\",\n        \"arn:aws:s3:::company-lakehouse-raw/*\",\n        \"arn:aws:s3:::company-lakehouse-curated\",\n        \"arn:aws:s3:::company-lakehouse-curated/*\"\n      ]\n    }\n  ]\n}",
                whyOption: "Production endpoint policy. Explicitly restricts all S3 Get, Put, and List actions transiting the endpoint strictly to company-lakehouse-raw and company-lakehouse-curated bucket ARNs.",
                alternatives: "Omitting resource restrictions allows malicious scripts on EC2/Glue to upload proprietary company data to personal S3 buckets.",
                samplePayload: "{\n  \"Version\": \"2012-10-17\",\n  \"Statement\": [\n    {\n      \"Sid\": \"AllowEnterpriseDataLakeOnly\",\n      \"Effect\": \"Allow\",\n      \"Principal\": \"*\",\n      \"Action\": [\"s3:GetObject\", \"s3:PutObject\", \"s3:ListBucket\"],\n      \"Resource\": [\"arn:aws:s3:::company-lakehouse-raw/*\", \"arn:aws:s3:::company-lakehouse-raw\"]\n    }\n  ]\n}",
                category: "Policy Document"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 4,
        stepTitle: "Interface Endpoint Subnet & Security Group Architecture",
        screenHeader: "VPC > Security groups > Edit inbound rules",
        breadcrumbs: ["Amazon VPC", "Security Groups", "sg-vpce-https-inbound", "Inbound Rules"],
        infoAlert: {
          type: "warning",
          title: "PrivateLink Security Group Inbound Rules",
          content: "Interface Endpoint ENIs require a dedicated security group permitting inbound TCP 443 from your private compute security group. If port 443 is blocked, ETL jobs will hang indefinitely trying to connect to the AWS service API."
        },
        sections: [
          {
            sectionTitle: "Security Group Rules for PrivateLink ENIs",
            description: "Configure inbound HTTPS 443 rules referencing compute security groups.",
            fields: [
              {
                id: "sg_inbound_rule",
                label: "Inbound rule",
                type: "text",
                recommendedValue: "Type: HTTPS | Protocol: TCP | Port: 443 | Source: sg-glue-emr-compute",
                whyOption: "Restricts access to PrivateLink ENIs exclusively to authorized data platform compute security groups (Glue, EMR, Lambda), following network least privilege.",
                alternatives: "Opening port 443 to 0.0.0.0/0 allows unmonitored lateral traversal inside the VPC from unapproved subnets.",
                samplePayload: "HTTPS:443:sg-glue-emr-compute",
                category: "Inbound Firewall"
              },
              {
                id: "sg_outbound_rule",
                label: "Outbound rule",
                type: "text",
                recommendedValue: "Type: All Traffic | Destination: 0.0.0.0/0 (Default)",
                whyOption: "Allows response packets back to requesting compute instances. Security groups in AWS VPC are stateful, but standard practice permits full outbound.",
                alternatives: "Restricting outbound without understanding stateful connection rules breaks TLS handshakes.",
                samplePayload: "ALL:0.0.0.0/0",
                category: "Outbound Firewall"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 5,
        stepTitle: "Private DNS Resolution & Validation",
        screenHeader: "VPC > Virtual private cloud > Your VPCs > Edit VPC settings",
        breadcrumbs: ["Amazon VPC", "Your VPCs", "Edit VPC settings"],
        infoAlert: {
          type: "info",
          title: "VPC DNS Settings Prerequisite",
          content: "For Private DNS names on Interface Endpoints to work, both 'Enable DNS hostnames' and 'Enable DNS resolution' MUST be enabled on the VPC. If either is disabled, private DNS resolution fails."
        },
        sections: [
          {
            sectionTitle: "VPC DNS Hostnames & Resolution",
            description: "Verify Route 53 Resolver settings enabling private service domain lookups.",
            fields: [
              {
                id: "enable_dns_hostnames",
                label: "Enable DNS hostnames",
                type: "checkbox",
                recommendedValue: "Enabled (Checked)",
                whyOption: "Required prerequisite for Private DNS name resolution on Interface Endpoints. Allows instances with public IPs to receive public DNS hostnames and VPC Route 53 Resolver to map private hosted zones.",
                alternatives: "Disabled prevents Route 53 private hosted zones from overriding public DNS records, breaking seamless private API resolution.",
                samplePayload: "true",
                category: "VPC DNS Setting"
              },
              {
                id: "enable_dns_resolution",
                label: "Enable DNS resolution",
                type: "checkbox",
                recommendedValue: "Enabled (Checked)",
                whyOption: "Ensures the VPC Route 53 Resolver (AmazonProvidedDNS at the VPC base network + 2 IP) resolves internal and private DNS queries.",
                alternatives: "Disabling DNS resolution breaks all internal domain lookups, causing all AWS SDK and JDBC database connections to fail with host resolution errors.",
                samplePayload: "true",
                category: "VPC DNS Setting"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 6,
        stepTitle: "Data Exfiltration Prevention Policies & Cross-Account PrivateLink Sharing",
        screenHeader: "Amazon VPC > Endpoints & Endpoint Services > Security policy & Cross-account sharing",
        breadcrumbs: ["Amazon VPC", "Endpoints", "Endpoint services", "Exfiltration Policy & Sharing"],
        infoAlert: {
          type: "warning",
          title: "S3 Data Exfiltration via VPC Endpoints",
          content: "Default VPC Endpoint policies allow Action: * and Resource: *. This allows malicious code or compromised EC2/EMR instances within your VPC to copy sensitive lakehouse data directly into an external S3 bucket owned by an attacker in an unrelated AWS account. Always attach an organizational perimeter policy."
        },
        sections: [
          {
            sectionTitle: "Data Exfiltration Prevention Endpoint Policy (aws:PrincipalOrgID / aws:ResourceOrgID)",
            description: "Lock down VPC endpoint traffic strictly to your corporate AWS Organization.",
            fields: [
              {
                id: "endpoint_policy_boundary",
                label: "Endpoint policy boundary",
                type: "radio",
                recommendedValue: "Custom (Enforce AWS Organization Perimeter via aws:PrincipalOrgID / aws:ResourceOrgID)",
                options: [
                  { value: "Custom (Enforce AWS Organization Perimeter via aws:PrincipalOrgID / aws:ResourceOrgID)", label: "Custom (Restrict access to enterprise AWS Organization only)", recommended: true },
                  { value: "Full access (Default AWS policy)", label: "Full access (Permits traffic to any AWS account's resources)", recommended: false }
                ],
                whyOption: "Locks down the VPC Endpoint so that only IAM principals belonging to your AWS Organization (aws:PrincipalOrgID) can access resources, and requests can only target S3 buckets / KMS keys owned by your organization (aws:ResourceOrgID). Completely stops compromised ETL jobs from exfiltrating data to external personal buckets.",
                alternatives: "Leaving 'Full access' active leaves your VPC vulnerable to data exfiltration: any script running in your VPC with AWS credentials for a personal account can upload gigabytes of proprietary data over the endpoint.",
                samplePayload: "{\n  \"Version\": \"2012-10-17\",\n  \"Statement\": [\n    {\n      \"Sid\": \"RestrictToOrgResourcesOnly\",\n      \"Effect\": \"Allow\",\n      \"Principal\": \"*\",\n      \"Action\": \"s3:*\",\n      \"Resource\": \"*\",\n      \"Condition\": {\n        \"StringEquals\": {\n          \"aws:PrincipalOrgID\": \"o-a1b2c3d4e5\",\n          \"aws:ResourceOrgID\": \"o-a1b2c3d4e5\"\n        }\n      }\n    }\n  ]\n}",
                category: "Exfiltration Perimeter"
              },
              {
                id: "block_unauthorized_s3_actions",
                label: "S3 sensitive action filtering",
                type: "select",
                recommendedValue: "Allow GetObject/PutObject/ListBucket | Deny DeleteBucket/PutBucketPolicy",
                options: [
                  { value: "Allow GetObject/PutObject/ListBucket | Deny DeleteBucket/PutBucketPolicy", label: "Read/Write Lakehouse Only (Deny destructive bucket alterations)", recommended: true },
                  { value: "Allow all s3:* actions", label: "Allow all actions (Unrestricted)", recommended: false }
                ],
                whyOption: "Restricts endpoint operations to genuine data engineering workflows (ingesting, querying, listing) while explicitly preventing accidental or malicious bucket deletion or bucket policy modifications from compute instances.",
                alternatives: "Granting s3:* allows an attacker or compromised dependency to delete production bucket versions or remove bucket encryption settings.",
                samplePayload: "GET_PUT_LIST_ONLY",
                category: "Action Filtering"
              }
            ]
          },
          {
            sectionTitle: "Cross-Account PrivateLink Sharing (VPC Endpoint Service)",
            description: "Publish internal data APIs and Trino/Presto query clusters safely to other AWS accounts.",
            fields: [
              {
                id: "endpoint_service_nlb",
                label: "Load balancer type for Endpoint Service",
                type: "select",
                recommendedValue: "Network Load Balancer (nlb-internal-de-query-serving)",
                options: [
                  { value: "Network Load Balancer (nlb-internal-de-query-serving)", label: "Network Load Balancer (TCP/TLS low latency)", recommended: true },
                  { value: "Gateway Load Balancer", label: "Gateway Load Balancer (Third-party firewall inspection)", recommended: false }
                ],
                whyOption: "PrivateLink Endpoint Services require a Network Load Balancer (NLB) to expose internal data services (e.g. Trino query gateway, internal REST feature store, or metadata API) across VPC and account boundaries without public IP exposure or internet transit.",
                alternatives: "Application Load Balancers (ALBs) cannot directly back a VPC Endpoint Service without an NLB fronting them.",
                samplePayload: "arn:aws:elasticloadbalancing:us-east-1:123456789012:loadbalancer/net/nlb-internal-de-query-serving/50dc6c495c0c9188",
                category: "Service Architecture"
              },
              {
                id: "allowed_principals_list",
                label: "Allowed principals for cross-account consumption",
                type: "text",
                recommendedValue: "arn:aws:iam::987654321098:root, arn:aws:iam::555444333222:root",
                whyOption: "Whitelists authorized consumer AWS account IDs or organizational units allowed to discover and connect to your Endpoint Service. Rejects connection attempts from unauthorized accounts automatically.",
                alternatives: "Using wildcard * allows any AWS account that guesses your service name to initiate connection requests, requiring constant manual triage.",
                samplePayload: "arn:aws:iam::987654321098:root",
                category: "Consumer Authorization"
              },
              {
                id: "acceptance_required",
                label: "Acceptance required for endpoint connections",
                type: "checkbox",
                recommendedValue: "Enabled (Checked - Require manual or automated API verification)",
                whyOption: "Enforces an administrative handshake before traffic can flow. When a consumer VPC creates an Interface Endpoint targeting your service, the connection remains in PendingAcceptance until approved, enabling connection auditing and capacity validation.",
                alternatives: "Disabling acceptance allows whitelisted accounts to immediately connect and flood your internal NLB without prior operational coordination.",
                samplePayload: "true",
                category: "Connection Handshake"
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
