/**
 * AWS Data Engineering Console Walkthrough Dataset: AWS Lambda
 * Authoritative click-by-click console guide for event-driven serverless compute and micro-ETL.
 *
 * Covers:
 * - Function authoring from scratch
 * - Python 3.12 & Java 21 runtimes
 * - Graviton2 arm64 architecture (~20% cost savings & pandas acceleration)
 * - Proportional vCPU / Memory sizing (2048 MB = 1 full vCPU)
 * - 10GB Ephemeral storage (/tmp) buffer staging
 * - Hyperplane VPC ENI multi-AZ private networking
 * - Streaming triggers (Kinesis Data Streams batching & bisect-on-error)
 * - Reserved concurrency and SQS Dead-Letter Queues (DLQ)
 */

(function () {
  'use strict';

  const serviceData = {
    id: "lambda",
    title: "AWS Lambda",
    fullTitle: "AWS Lambda (Serverless Compute & Micro-ETL)",
    category: "Orchestration, Compute & Security",
    categoryId: "security",
    icon: "lambda-icon",
    summary: "Event-driven serverless compute for micro-batch ETL, file format conversion, real-time streaming transformations, and metadata catalog sync.",
    consolePath: "AWS Lambda > Functions > Create function",
    steps: [
      {
        stepNumber: 1,
        stepTitle: "Basic Information & Runtime Selection",
        screenHeader: "AWS Lambda > Functions > Create function",
        breadcrumbs: ["AWS Lambda", "Functions", "Create function"],
        infoAlert: {
          type: "info",
          title: "Micro-ETL Architecture Principle",
          content: "Lambda excels at event-driven file validation, format conversion, and S3 event handling under 15 minutes. For multi-hour heavy distributed transformations, coordinate via Step Functions or dispatch to AWS Glue / EMR."
        },
        sections: [
          {
            sectionTitle: "Basic information",
            description: "Function identity, execution runtime, and CPU architecture.",
            fields: [
              {
                id: "function_name",
                label: "Function name",
                type: "text",
                recommendedValue: "de-raw-s3-parquet-converter",
                whyOption: "Follows standard domain-stage-source-action naming taxonomy (de-raw-s3-parquet-converter), ensuring seamless multi-environment governance, automated CloudWatch log grouping, and IAM resource-level tagging.",
                alternatives: "Generic names obscure function role and hinder multi-environment IAM governance and automated deployment scripts.",
                samplePayload: "de-raw-s3-parquet-converter",
                category: "Naming & Governance"
              },
              {
                id: "runtime",
                label: "Runtime",
                type: "select",
                recommendedValue: "Python 3.12",
                options: [
                  { value: "Python 3.12", label: "Python 3.12 (Recommended for DE)", recommended: true },
                  { value: "Java 21", label: "Java 21 (Corretto with SnapStart)", recommended: false },
                  { value: "Node.js 20.x", label: "Node.js 20.x", recommended: false },
                  { value: "provided.al2023", label: "Custom runtime on Amazon Linux 2023", recommended: false }
                ],
                whyOption: "Python 3.12 delivers the fastest cold-start times, native AWS SDK (boto3) integration, and out-of-the-box support for the official AWS SDK for pandas (awswrangler) layer, enabling 2-line Parquet writes to S3.",
                alternatives: "Node.js lacks native scientific/columnar libraries (pandas, pyarrow, numpy). Java 21 offers superior sustained throughput but suffers high cold starts unless SnapStart is enabled. Custom runtimes carry high maintenance overhead.",
                samplePayload: "python3.12",
                category: "Execution Runtime"
              },
              {
                id: "architecture",
                label: "Architecture",
                type: "radio",
                recommendedValue: "arm64 (Graviton2)",
                options: [
                  { value: "arm64 (Graviton2)", label: "arm64 (AWS Graviton2)", recommended: true },
                  { value: "x86_64", label: "x86_64", recommended: false }
                ],
                whyOption: "Graviton2 arm64 delivers ~20% lower cost per millisecond and up to 19% faster pandas execution and columnar memory operations compared to legacy x86_64 processors.",
                alternatives: "x86_64 costs more per millisecond and offers lower compute efficiency for Python workloads. Use x86_64 only if bundling legacy pre-compiled C-extensions that lack an ARM64 wheel (e.g. ancient proprietary ODBC database drivers).",
                samplePayload: "arm64",
                category: "Hardware Architecture"
              },
              {
                id: "creation_option",
                label: "Creation option",
                type: "radio",
                recommendedValue: "Author from scratch",
                options: [
                  { value: "Author from scratch", label: "Author from scratch", recommended: true },
                  { value: "Use a blueprint", label: "Use a blueprint", recommended: false },
                  { value: "Container image", label: "Container image", recommended: false },
                  { value: "Browse serverless app repository", label: "Browse serverless app repository", recommended: false }
                ],
                whyOption: "Gives full control over runtime, architecture, execution role, layers, and VPC bindings necessary for custom ETL workflows.",
                alternatives: "Pre-baked blueprints use legacy runtimes and overly broad IAM roles. Container images are recommended only when deployment packages exceed 250MB unzipped or require custom C/C++ system libraries (e.g., GDAL, proprietary drivers).",
                samplePayload: "scratch",
                category: "Packaging"
              },
              {
                id: "execution_role",
                label: "Execution role",
                type: "radio",
                recommendedValue: "Create a new role with basic Lambda permissions",
                options: [
                  { value: "Create a new role with basic Lambda permissions", label: "Create a new role with basic Lambda permissions", recommended: true },
                  { value: "Use an existing role", label: "Use an existing role", recommended: false },
                  { value: "Create a new role from AWS policy templates", label: "Create a new role from AWS policy templates", recommended: false }
                ],
                whyOption: "Creates a clean IAM execution role with AWSLambdaBasicExecutionRole (CloudWatch logs creation). Scoped S3 data lake and VPC network policies will be attached specifically in subsequent steps adhering to least privilege.",
                alternatives: "Using pre-existing generic roles often bundles wildcards or excessive permissions. AWS policy templates typically grant wildcard access across entire services, violating security compliance standards.",
                samplePayload: null,
                category: "Permissions"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 2,
        stepTitle: "Compute Sizing & Ephemeral Storage",
        screenHeader: "AWS Lambda > Functions > Configuration > General configuration",
        breadcrumbs: ["AWS Lambda", "Functions", "Function details", "General configuration"],
        infoAlert: {
          type: "warning",
          title: "Memory to vCPU Scaling Ratio",
          content: "In AWS Lambda, CPU power, thread allocation, and network bandwidth scale strictly proportionally with allocated memory. 1,769 MB grants exactly 1 full dedicated vCPU. Sizing at 2048 MB cuts execution wall-clock time in half for Parquet compression."
        },
        sections: [
          {
            sectionTitle: "Memory and storage sizing",
            description: "Allocate memory, vCPU proportional share, and /tmp disk space.",
            fields: [
              {
                id: "memory_size",
                label: "Memory (MB)",
                type: "number",
                recommendedValue: "2048 MB",
                whyOption: "In AWS Lambda, CPU power and network bandwidth scale linearly with memory. At 1,769 MB, Lambda allocates exactly 1 full vCPU. 2048 MB provides dedicated multi-threading for PyArrow/Pandas compression, cutting execution time dramatically and often reducing total cost compared to 128MB.",
                alternatives: "128MB (Default) allocates only ~0.07 vCPU. Columnar compression or Parquet serializing can time out, causing out-of-memory (OOM) crashes and higher billing due to slow execution. 10,240MB allocates 6 vCPUs and is only needed for massive in-memory DuckDB aggregations.",
                samplePayload: "2048",
                category: "Compute Resources"
              },
              {
                id: "ephemeral_storage",
                label: "Ephemeral storage (/tmp)",
                type: "number",
                recommendedValue: "2048 MB",
                whyOption: "Data engineering workloads frequently need to stage intermediate data files (e.g. unzipping multi-file tarballs, staging SQLite/DuckDB index files, or buffering Parquet chunks) before uploading to S3. 2048 MB provides ample disk headroom.",
                alternatives: "512 MB default fails with '[Errno 28] No space left on device' when processing files larger than a few hundred megabytes. Ephemeral storage is wiped when the container shuts down; do not use for persistent state.",
                samplePayload: "2048",
                category: "Disk Storage"
              },
              {
                id: "timeout",
                label: "Timeout",
                type: "text",
                recommendedValue: "5 min 0 sec (300 seconds)",
                whyOption: "Accommodates API bursts, S3 I/O fluctuations, and downstream Glue catalog registration latency while preventing runaway billing if an external endpoint hangs. Maximum supported is 15 minutes.",
                alternatives: "3 seconds default will trigger immediate failure during cold starts or when reading S3 objects larger than 5 MB. 15 minutes max without socket timeouts burns maximum compute charges on hung connections.",
                samplePayload: "300",
                category: "Execution Bounds"
              },
              {
                id: "snapstart",
                label: "SnapStart (Java 21 only)",
                type: "radio",
                recommendedValue: "PublishedVersions (Enabled)",
                options: [
                  { value: "PublishedVersions (Enabled)", label: "PublishedVersions (Enabled)", recommended: true },
                  { value: "None", label: "None (Disabled)", recommended: false }
                ],
                whyOption: "Initializes the function once during publication, takes a snapshot of the Firecracker microVM memory state, and caches it. Drops Java cold starts from 6-10 seconds down to <200ms, essential for real-time streaming pipelines.",
                alternatives: "Disabled (None) subjects every cold-start invocation to 6-10 second JVM bootstrap delays, degrading real-time stream ingestion SLAs.",
                samplePayload: "PublishedVersions",
                category: "Cold Start Optimization"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 3,
        stepTitle: "Code Source, Layers & awswrangler",
        screenHeader: "AWS Lambda > Functions > Code > Code source & Runtime settings",
        breadcrumbs: ["AWS Lambda", "Functions", "Function details", "Code source"],
        infoAlert: {
          type: "info",
          title: "Optimized AWS SDK for pandas (awswrangler)",
          content: "Use the managed AWSSDKPandas layer rather than bundling PyArrow into your zip. It provides pre-compiled C-extensions optimized for Graviton2 Linux microVMs."
        },
        sections: [
          {
            sectionTitle: "Runtime settings & Handler",
            description: "Configure code entrypoint and import shared scientific layers.",
            fields: [
              {
                id: "handler",
                label: "Handler",
                type: "text",
                recommendedValue: "lambda_function.lambda_handler",
                whyOption: "Points to file lambda_function.py and entry point function lambda_handler(event, context). For Java runtimes: com.company.de.Handler::handleRequest.",
                alternatives: "Misconfigured handler strings trigger instant runtime initialization crashes (Runtime.HandlerNotFound) before any code executes.",
                samplePayload: "lambda_function.lambda_handler",
                category: "Entrypoint"
              },
              {
                id: "layers",
                label: "Add a layer",
                type: "select",
                recommendedValue: "AWSSDKPandas-Python312-Arm64 (AWS SDK for pandas)",
                options: [
                  { value: "AWSSDKPandas-Python312-Arm64 (AWS SDK for pandas)", label: "AWSSDKPandas-Python312-Arm64 (AWS Managed Layer)", recommended: true },
                  { value: "Custom layer zip upload", label: "Custom layer zip upload", recommended: false },
                  { value: "None", label: "None", recommended: false }
                ],
                whyOption: "AWS SDK for pandas (awswrangler) allows direct reading and writing of Parquet, ORC, CSV to S3, Glue Data Catalog registration, and Redshift loading in 2 lines of Python with optimized C-extensions.",
                alternatives: "Uploading custom layer zip compiled on Windows or macOS will fail on Linux microVMs due to missing ELF binaries and mismatched glibc versions. Layer limit is 5 layers and 250MB total uncompressed.",
                samplePayload: "arn:aws:lambda:us-east-1:336392948345:layer:AWSSDKPandas-Python312-Arm64:5",
                category: "Dependencies"
              },
              {
                id: "code_source",
                label: "Lambda Function Code (Python 3.12)",
                type: "code",
                recommendedValue: "import json\nimport os\nimport awswrangler as wr\nimport pandas as pd\n\ndef lambda_handler(event, context):\n    for record in event.get('Records', []):\n        bucket = record['s3']['bucket']['name']\n        key = record['s3']['object']['key']\n        df = wr.s3.read_json(f's3://{bucket}/{key}')\n        df['ingest_ts'] = pd.Timestamp.utcnow()\n        wr.s3.to_parquet(\n            df=df,\n            path=f\"s3://{os.environ['TARGET_LAKE']}/curated/orders/\",\n            dataset=True,\n            partition_cols=['order_date'],\n            compression='snappy'\n        )\n    return {'status': 'SUCCESS', 'records': len(event.get('Records', []))}",
                whyOption: "Production-ready event-driven S3 Parquet loader. Reads raw JSON payloads, appends UTC ingestion audit metadata, and writes partitioned Snappy Parquet directly into the curated data lake layer using awswrangler.",
                alternatives: "Vanilla python json parsing with custom multi-part upload logic requires hundreds of lines of code, lacks memory-efficient streaming, and fails on large multi-megabyte payloads.",
                samplePayload: "import json\nimport os\nimport awswrangler as wr\nimport pandas as pd\n\ndef lambda_handler(event, context):\n    for record in event.get('Records', []):\n        bucket = record['s3']['bucket']['name']\n        key = record['s3']['object']['key']\n        df = wr.s3.read_json(f's3://{bucket}/{key}')\n        df['ingest_ts'] = pd.Timestamp.utcnow()\n        wr.s3.to_parquet(\n            df=df,\n            path=f\"s3://{os.environ['TARGET_LAKE']}/curated/orders/\",\n            dataset=True,\n            partition_cols=['order_date'],\n            compression='snappy'\n        )\n    return {'status': 'SUCCESS', 'records': len(event.get('Records', []))}",
                category: "Code Implementation"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 4,
        stepTitle: "VPC Networking & Security Configuration",
        screenHeader: "AWS Lambda > Functions > Configuration > VPC",
        breadcrumbs: ["AWS Lambda", "Functions", "Function details", "VPC configuration"],
        infoAlert: {
          type: "warning",
          title: "VPC Hyperplane ENI Mechanics",
          content: "Connecting Lambda to a VPC uses AWS Hyperplane ENIs. A Lambda in a VPC cannot reach the public internet or public AWS services (like S3) without either a NAT Gateway or VPC Endpoints!"
        },
        sections: [
          {
            sectionTitle: "VPC connectivity and security groups",
            description: "Attach Lambda to private subnets for RDS, Redshift, MSK, and PrivateLink access.",
            fields: [
              {
                id: "vpc",
                label: "Virtual Private Cloud (VPC)",
                type: "select",
                recommendedValue: "vpc-0a1b2c3d4e (Data-Platform-VPC)",
                whyOption: "Required if Lambda needs private connectivity to Amazon Redshift, Amazon RDS/Aurora, Amazon MSK (Kafka), or EC2-hosted databases without exposing public internet endpoints.",
                alternatives: "No VPC (Default) runs Lambda in the AWS-managed public pool. It cannot connect to private database subnets without opening firewalls to 0.0.0.0/0, violating corporate security policies.",
                samplePayload: "vpc-0a1b2c3d4e",
                category: "Networking"
              },
              {
                id: "subnets",
                label: "Subnets",
                type: "select",
                recommendedValue: "subnet-private-1a, subnet-private-1b, subnet-private-1c (Multi-AZ)",
                whyOption: "Lambda provisions Hyperplane ENIs in each specified subnet. Selecting minimum 2-3 AZs guarantees continuous execution during an AWS Availability Zone impairment.",
                alternatives: "Selecting public subnets does NOT give Lambda a public IP. Without a NAT Gateway or VPC Endpoints, a Lambda in a VPC cannot reach external APIs or even Amazon S3!",
                samplePayload: "subnet-private-1a,subnet-private-1b,subnet-private-1c",
                category: "High Availability"
              },
              {
                id: "security_groups",
                label: "Security groups",
                type: "select",
                recommendedValue: "sg-lambda-de-egress",
                whyOption: "Security group should have egress rules permitting outbound traffic to Redshift (5439), RDS Postgres (5432), MSK (9092/9094), and HTTPS (443) for VPC Endpoints.",
                alternatives: "Reusing database ingress security groups for Lambda introduces circular dependencies and open ingress security holes.",
                samplePayload: "sg-lambda-de-egress",
                category: "Network Firewall"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 5,
        stepTitle: "Triggers & Event Source Mappings (Kinesis & S3)",
        screenHeader: "AWS Lambda > Functions > Configuration > Triggers > Add trigger",
        breadcrumbs: ["AWS Lambda", "Functions", "Function details", "Triggers"],
        infoAlert: {
          type: "info",
          title: "Stream Processing Poison Pill Isolation",
          content: "Always enable 'Bisect batch on function error'. Without it, a single malformed JSON payload in Kinesis will deadlock the entire shard for the duration of the retention period."
        },
        sections: [
          {
            sectionTitle: "Trigger configuration",
            description: "Attach event sources for streaming micro-batching and event-driven file processing.",
            fields: [
              {
                id: "trigger_type",
                label: "Trigger configuration",
                type: "select",
                recommendedValue: "Kinesis",
                options: [
                  { value: "Kinesis", label: "Kinesis Data Streams (Real-time events)", recommended: true },
                  { value: "S3", label: "Amazon S3 (ObjectCreated events)", recommended: false },
                  { value: "EventBridge", label: "Amazon EventBridge (CloudWatch Events schedule)", recommended: false },
                  { value: "SQS", label: "Amazon SQS (Message queue)", recommended: false }
                ],
                whyOption: "Kinesis processes real-time event streams; S3 triggers event-driven file processing; EventBridge schedules recurring cron ETL jobs. Kinesis triggers utilize Lambda pollers managed by AWS.",
                alternatives: "Selecting the wrong trigger type causes payload deserialization errors because event envelope schemas differ completely across services.",
                samplePayload: "kinesis",
                category: "Event Sources"
              },
              {
                id: "kinesis_stream",
                label: "Kinesis stream",
                type: "select",
                recommendedValue: "kinesis-clickstream-raw",
                whyOption: "Target streaming data pipeline receiving raw clickstream or IoT telemetry.",
                alternatives: "Attaching to an ingestion stream without capacity will cause read throughput limits (GetRecords 2MB/sec per shard).",
                samplePayload: "arn:aws:kinesis:us-east-1:123456789012:stream/kinesis-clickstream-raw",
                category: "Stream Binding"
              },
              {
                id: "batch_size",
                label: "Batch size",
                type: "number",
                recommendedValue: "100 records",
                whyOption: "Balances processing latency with compute efficiency. For micro-batching, 100-500 records allows efficient bulk Parquet compression and reduces Lambda invocation costs by 99%.",
                alternatives: "Batch size 1 (Min) causes massive invocation overhead and explodes Lambda billing. Batch size 10,000 (Max) risks exceeding the 15-minute function timeout on heavy payloads.",
                samplePayload: "100",
                category: "Micro-Batching"
              },
              {
                id: "batch_window",
                label: "Batch window",
                type: "number",
                recommendedValue: "30 seconds",
                whyOption: "Lambda poller waits up to 30 seconds to accumulate records up to 'Batch size'. Crucial for high-throughput cost reduction during low-traffic periods.",
                alternatives: "0 seconds (Default) invokes Lambda immediately upon arrival of a single record, multiplying invocation counts and fragmenting S3 data lakes into thousands of tiny files.",
                samplePayload: "30",
                category: "Buffering"
              },
              {
                id: "starting_position",
                label: "Starting position",
                type: "select",
                recommendedValue: "LATEST",
                options: [
                  { value: "LATEST", label: "LATEST (Process newest stream records)", recommended: true },
                  { value: "TRIM_HORIZON", label: "TRIM_HORIZON (Replay from beginning)", recommended: false },
                  { value: "AT_TIMESTAMP", label: "AT_TIMESTAMP (Replay from specific date)", recommended: false }
                ],
                whyOption: "LATEST reads newest streaming records as they arrive. TRIM_HORIZON is used only when rebuilding or replaying a damaged downstream data store.",
                alternatives: "TRIM_HORIZON on a backlogged stream will process gigabytes of historical data, potentially flooding downstream systems or failing due to expired credentials.",
                samplePayload: "LATEST",
                category: "Stream Offset"
              },
              {
                id: "bisect_on_error",
                label: "Bisect batch on function error",
                type: "checkbox",
                recommendedValue: "Enabled (Checked)",
                whyOption: "When a record in a batch causes an uncaught error, Lambda splits the batch in two and retries each half recursively until the poison-pill record is isolated and sent to the On-Failure destination.",
                alternatives: "Disabled (Unchecked) causes the shard poller to retry the entire failing batch repeatedly, creating a poison-pill deadlock that freezes stream processing until records expire (default 24h).",
                samplePayload: "true",
                category: "Resilience"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 6,
        stepTitle: "Concurrency, Retries & Dead-Letter Queues (DLQ)",
        screenHeader: "AWS Lambda > Functions > Configuration > Concurrency and Asynchronous configuration",
        breadcrumbs: ["AWS Lambda", "Functions", "Function details", "Concurrency & Invocations"],
        infoAlert: {
          type: "warning",
          title: "Connection Pool Starvation Protection",
          content: "Always configure Reserved Concurrency when Lambda connects to relational data stores (RDS/Aurora/Redshift). A sudden dump of 10,000 files into S3 can spawn 1,000 Lambdas in 5 seconds, exhausting database connection pools."
        },
        sections: [
          {
            sectionTitle: "Concurrency controls and asynchronous resilience",
            description: "Throttling limits, provisioned execution capacity, and dead-letter queues.",
            fields: [
              {
                id: "reserved_concurrency",
                label: "Reserved concurrency",
                type: "number",
                recommendedValue: "50",
                whyOption: "Caps maximum concurrent instances of this function. Vital for data engineering to protect downstream RDS/Redshift connection pools from connection exhaustion during sudden S3 file dumps.",
                alternatives: "Unreserved concurrency (Default) allows function to scale up to the account limit (default 1,000), starving all other Lambdas in the account or crashing downstream database connection managers.",
                samplePayload: "50",
                category: "Resource Capping"
              },
              {
                id: "provisioned_concurrency",
                label: "Provisioned concurrency",
                type: "number",
                recommendedValue: "0 (or 5 for strict SLA)",
                whyOption: "Keeps pre-initialized execution environments warm. For streaming or REST ETL endpoints requiring sub-100ms latency, eliminates cold starts completely.",
                alternatives: "Provisioned concurrency incurs continuous hourly charges whether invoked or not. Unnecessary for asynchronous batch S3 ingestion pipelines.",
                samplePayload: "0",
                category: "Warm Pool"
              },
              {
                id: "retry_attempts",
                label: "Retry attempts",
                type: "select",
                recommendedValue: "2",
                options: [
                  { value: "2", label: "2 attempts (Default Recommended)", recommended: true },
                  { value: "1", label: "1 attempt", recommended: false },
                  { value: "0", label: "0 attempts (No retry)", recommended: false }
                ],
                whyOption: "Automatically retries transient network or S3 503 SlowDown throttling errors twice with exponential backoff before routing to DLQ.",
                alternatives: "0 retries causes any temporary network hiccup to drop the event permanently. High retries can delay poison-pill isolation.",
                samplePayload: "2",
                category: "Async Retries"
              },
              {
                id: "dead_letter_queue",
                label: "Dead-letter queue (DLQ)",
                type: "select",
                recommendedValue: "Amazon SQS queue (arn:aws:sqs:us-east-1:123456789012:de-lambda-dlq)",
                options: [
                  { value: "Amazon SQS queue (arn:aws:sqs:us-east-1:123456789012:de-lambda-dlq)", label: "Amazon SQS queue (de-lambda-dlq)", recommended: true },
                  { value: "Amazon SNS topic", label: "Amazon SNS topic", recommended: false },
                  { value: "None", label: "None (Disabled)", recommended: false }
                ],
                whyOption: "Retains raw payloads of failed asynchronous invocations (e.g. malformed JSON files or corrupted parquet headers) for manual inspection, forensic debugging, and re-drive.",
                alternatives: "Setting to 'None' causes failed payloads to be permanently discarded into the ether with zero ability to recover the lost business data.",
                samplePayload: "arn:aws:sqs:us-east-1:123456789012:de-lambda-dlq",
                category: "Error Auditing"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 7,
        stepTitle: "ReportBatchItemFailures (Partial Batch Response) & Provisioned Concurrency",
        screenHeader: "AWS Lambda > Functions > Function details > Configuration > Event source mappings & Concurrency",
        breadcrumbs: ["AWS Lambda", "Functions", "Function details", "Event source mappings & Concurrency"],
        infoAlert: {
          type: "warning",
          title: "Batch Reprocessing Poison Pill Warning",
          content: "Without 'ReportBatchItemFailures', if 1 record in a batch of 1,000 SQS/Kinesis records fails, Lambda marks the ENTIRE batch as failed. SQS/Kinesis then redelivers all 1,000 records, reprocessing 999 successful items repeatedly and causing duplicate database inserts or massive throttling."
        },
        sections: [
          {
            sectionTitle: "Event Source Mapping Batch Failure Reporting (SQS & Kinesis)",
            description: "Fine-tune stream and queue consumer behavior to isolate individual failing records and optimize batch packing.",
            fields: [
              {
                id: "report_batch_item_failures",
                label: "Report batch item failures (FunctionResponseTypes)",
                type: "checkbox",
                recommendedValue: "Enabled (ReportBatchItemFailures)",
                whyOption: "Enables partial batch responses. Lambda only returns the specific failed message IDs (e.g. batchItemFailures: [{ itemIdentifier: 'msg-123' }]). SQS or Kinesis deletes successfully processed records from the stream/queue, redelivering ONLY the failed message, preventing duplicate processing and infinite retry loops.",
                alternatives: "Leaving disabled causes Lambda to fail the entire batch when an unhandled exception occurs on a single bad record. In high-throughput Kafka or SQS pipelines, this wastes compute, triggers downstream duplicate inserts, and blocks shard processing.",
                samplePayload: "{\n  \"batchItemFailures\": [\n    {\n      \"itemIdentifier\": \"c71a3982-f54e-4e4b-9f6e-987823f6d71b\"\n    }\n  ]\n}",
                category: "Batch Resilience"
              },
              {
                id: "batch_window_seconds",
                label: "Maximum batching window in seconds",
                type: "number",
                recommendedValue: "30 seconds",
                whyOption: "Buffers streaming events up to 30 seconds before invoking the function if the batch size limit hasn't been met. Maximizes batch density for micro-ETL operations (e.g., aggregating micro-batches into snappy Parquet chunks), cutting total invocations and billing duration.",
                alternatives: "Setting to 0 invokes Lambda immediately upon receiving any record, resulting in millions of small 1-record invocations that dramatically increase cost and degrade Parquet compression efficiency.",
                samplePayload: "30",
                category: "Invocation Efficiency"
              },
              {
                id: "tumbling_window_duration",
                label: "Tumbling window in seconds",
                type: "number",
                recommendedValue: "60 seconds (or 0 for stateless)",
                whyOption: "Maintains state across multiple Lambda invocations over a fixed window (up to 15 minutes) for streaming aggregations (e.g. running count, sum, moving average) before passing state to the next invocation.",
                alternatives: "Without tumbling windows, stateful aggregations require external caching layers (DynamoDB / ElastiCache), introducing network latency and provisioning costs.",
                samplePayload: "60",
                category: "Streaming Analytics"
              }
            ]
          },
          {
            sectionTitle: "Cold Start Optimization: SnapStart & Provisioned Concurrency Auto-Scaling",
            description: "Eliminate multi-second initialization latency for latency-sensitive streaming and interactive micro-ETL.",
            fields: [
              {
                id: "snapstart_activation",
                label: "SnapStart setting",
                type: "radio",
                recommendedValue: "PublishedVersions (Enabled for Java/Corretto runtimes)",
                options: [
                  { value: "PublishedVersions (Enabled for Java/Corretto runtimes)", label: "PublishedVersions (Snapshot Firecracker microVM on publish)", recommended: true },
                  { value: "None", label: "None (Standard cold initialization)", recommended: false }
                ],
                whyOption: "Initializes the JVM, loads heavy dependency classes (Spark, awswrangler, JDBC drivers), takes an encrypted snapshot of the Firecracker microVM memory state, and caches it. On invocation, resumes from cache in <200ms instead of 6-10 second JVM bootstrap.",
                alternatives: "Disabling SnapStart on Java runtimes exposes streaming pipelines to multi-second cold-start spikes that trigger Kinesis iterator age alarms and consumer lag.",
                samplePayload: "PublishedVersions",
                category: "Cold Start Mitigation"
              },
              {
                id: "provisioned_concurrency_autoscaling",
                label: "Application Auto Scaling for Provisioned Concurrency",
                type: "radio",
                recommendedValue: "Target tracking scaling policy (Utilization: 70%)",
                options: [
                  { value: "Target tracking scaling policy (Utilization: 70%)", label: "Target tracking scaling policy (70% utilization with min/max bounds)", recommended: true },
                  { value: "Scheduled scaling", label: "Scheduled scaling (Cron-based pre-warming)", recommended: false },
                  { value: "Static allocation", label: "Static provisioned concurrency (Fixed count)", recommended: false }
                ],
                whyOption: "Dynamically scales warm Lambda execution environments between min (5) and max (100) based on ProvisionedConcurrencyUtilization, maintaining a buffer of warm instances during intraday ETL peak ingestion windows without overpaying overnight.",
                alternatives: "Static allocation incurs 24/7 provisioned charges even during zero-traffic windows. Scheduled scaling cannot react to unexpected flash crowd events or sudden upstream S3 bulk deliveries.",
                samplePayload: "{\n  \"PredefinedMetricSpecification\": {\n    \"PredefinedMetricType\": \"LambdaProvisionedConcurrencyUtilization\"\n  },\n  \"TargetValue\": 0.7\n}",
                category: "Concurrency Management"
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
