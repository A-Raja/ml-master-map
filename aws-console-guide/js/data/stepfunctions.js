/**
 * AWS Data Engineering Console Walkthrough Dataset: AWS Step Functions
 * Authoritative click-by-click console guide for serverless DAG pipeline orchestration.
 *
 * Covers:
 * - Workflow Studio visual canvas vs ASL code authoring
 * - Standard vs Express state machine execution semantics
 * - Direct .sync task integrations (AWS Glue, EMR, Athena, Lambda)
 * - Exponential backoff retry policies (BackoffRate: 2.0)
 * - Error catch routing with SNS on-call incident alerting
 * - Distributed Map state for petabyte-scale parallel S3 processing (up to 10,000 workers)
 * - Observability with CloudWatch full execution logging and AWS X-Ray tracing
 */

(function () {
  'use strict';

  const serviceData = {
    id: "stepfunctions",
    title: "AWS Step Functions",
    fullTitle: "AWS Step Functions (Workflow Studio & ASL DAGs)",
    category: "Orchestration, Compute & Security",
    categoryId: "security",
    icon: "stepfunctions-icon",
    summary: "Serverless visual DAG orchestrator coordinating AWS Glue ETL, EMR clusters, Athena queries, and Lambda tasks with automated retries, error catching, and Distributed Map.",
    consolePath: "AWS Step Functions > State machines > Create state machine",
    steps: [
      {
        stepNumber: 1,
        stepTitle: "Workflow Type & Authoring Method",
        screenHeader: "Step Functions > State machines > Create state machine",
        breadcrumbs: ["AWS Step Functions", "State machines", "Create state machine"],
        infoAlert: {
          type: "info",
          title: "Standard vs Express Workflow Selection",
          content: "Always choose Standard Workflows for data engineering pipelines. Standard Workflows support multi-hour executions, guarantee exactly-once task execution, and retain visual execution history for 90 days."
        },
        sections: [
          {
            sectionTitle: "State machine configuration",
            description: "Select execution duration semantics and visual canvas.",
            fields: [
              {
                id: "workflow_type",
                label: "Type",
                type: "radio",
                recommendedValue: "Standard",
                options: [
                  { value: "Standard", label: "Standard Workflow (Up to 1 year, Exactly-once)", recommended: true },
                  { value: "Express", label: "Express Workflow (Max 5 minutes, At-least-once)", recommended: false }
                ],
                whyOption: "Standard Workflows support executions lasting up to 1 year, guarantee exactly-once execution semantics, provide visual step-by-step audit history retained for 90 days, and support execution pause/resume with human approval. Essential for multi-hour Glue and EMR batch pipelines.",
                alternatives: "Express Workflows have a hard 5-minute maximum execution duration, execute at-least-once (meaning idempotent logic is required), and flush logs only to CloudWatch without visual console audits. Running multi-hour Glue or EMR jobs in Express is impossible due to the 5m hard cap.",
                samplePayload: "STANDARD",
                category: "Execution Engine"
              },
              {
                id: "authoring_method",
                label: "Authoring method",
                type: "radio",
                recommendedValue: "Design your workflow visually (Workflow Studio)",
                options: [
                  { value: "Design your workflow visually", label: "Design your workflow visually (Workflow Studio)", recommended: true },
                  { value: "Write your workflow in code", label: "Write your workflow in code (ASL JSON/YAML)", recommended: false },
                  { value: "Choose a template", label: "Choose a template", recommended: false }
                ],
                whyOption: "Workflow Studio provides an interactive drag-and-drop canvas with real-time Amazon States Language (ASL) JSON generation, auto-validation, and inline state inspector, significantly speeding up pipeline design.",
                alternatives: "Writing workflows directly in code requires manually constructing raw ASL JSON/YAML; syntax errors or misspelled Resource ARNs easily lead to runtime parsing failures. Pre-built templates rarely match enterprise lakehouse directory conventions.",
                samplePayload: "VISUAL",
                category: "Canvas"
              },
              {
                id: "state_machine_name",
                label: "State machine name",
                type: "text",
                recommendedValue: "de-lakehouse-daily-batch-orchestrator",
                whyOption: "Clear domain-tier-cadence naming taxonomy facilitates automated EventBridge cron scheduling, IAM policy scoping, and CloudWatch metrics dashboard filtering.",
                alternatives: "Generic names obscure orchestration responsibility and make cross-team debugging difficult in enterprise multi-pipeline accounts.",
                samplePayload: "de-lakehouse-daily-batch-orchestrator",
                category: "Naming"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 2,
        stepTitle: "Task Integrations & Error Handling",
        screenHeader: "Step Functions > Workflow Studio > Task inspector",
        breadcrumbs: ["AWS Step Functions", "Workflow Studio", "Task details"],
        infoAlert: {
          type: "warning",
          title: "The Synchronous .sync Task Pattern",
          content: "Always append .sync to Glue, EMR, or Athena service ARNs (e.g. arn:aws:states:::glue:startJobRun.sync). This ensures Step Functions waits for job completion before transitioning to dependent states."
        },
        sections: [
          {
            sectionTitle: "Direct service integrations",
            description: "Configure synchronous task polling and exponential retry backoff.",
            fields: [
              {
                id: "integration_pattern",
                label: "Integration pattern",
                type: "radio",
                recommendedValue: "Wait for task to complete (.sync)",
                options: [
                  { value: "Wait for task to complete (.sync)", label: "Wait for task to complete (.sync - Synchronous)", recommended: true },
                  { value: "Request response (Fire and forget)", label: "Request response (Fire and forget)", recommended: false },
                  { value: "Wait for a callback with the task token (.waitForTaskToken)", label: "Wait for a callback with the task token (.waitForTaskToken)", recommended: false }
                ],
                whyOption: "Appends .sync to the service ARN. Step Functions pauses execution, polls the underlying service (Glue/EMR/Athena), and transitions to next state only when the job succeeds or fails, capturing output job metadata (RunId, ExecutionTime).",
                alternatives: "Request-response (Fire and forget) triggers the job and immediately advances to the next state while the job is still executing. Downstream tasks expecting table data will crash because data has not been written yet. Callback with task token requires custom code to call SendTaskSuccess via API.",
                samplePayload: "sync",
                category: "Integration Semantics"
              },
              {
                id: "retry_backoff",
                label: "Backoff rate",
                type: "number",
                recommendedValue: "2.0",
                whyOption: "Multiplies the retry interval by 2.0 after every failed attempt (e.g. 30s -> 60s -> 120s). Prevents the 'thundering herd' problem on shared data warehouse clusters and avoids triggering AWS API rate throttling during massive concurrent batch failures.",
                alternatives: "Backoff rate = 1.0 (Linear): Retries at constant intervals, squeezing downstream systems that are already under resource pressure. Backoff rate > 5.0: Retry delay explodes too rapidly, causing small transient glitches to delay pipelines by multiple hours.",
                samplePayload: "2.0",
                category: "Resilience"
              },
              {
                id: "retry_error_equals",
                label: "Retry - Error equals",
                type: "text",
                recommendedValue: "Glue.ConcurrentRunsExceededException, States.TaskFailed, Lambda.ServiceException",
                whyOption: "Intercepts transient cloud throttles, temporary service outages, and worker allocation limits, giving the underlying AWS infrastructure time to auto-recover without failing the whole pipeline.",
                alternatives: "Omitting ErrorEquals causes immediate pipeline failure on the first temporary 503 or concurrency throttle from AWS APIs.",
                samplePayload: "[\"Glue.ConcurrentRunsExceededException\", \"States.TaskFailed\"]",
                category: "Error Interception"
              },
              {
                id: "retry_interval",
                label: "Retry - Interval",
                type: "number",
                recommendedValue: "30",
                whyOption: "Wait time in seconds before the first retry attempt. Big data services like Glue and EMR take tens of seconds to minutes to de-allocate executors and free capacity.",
                alternatives: "Setting to 1 second hammers recovering services before worker capacity is available, exhausting retry attempts prematurely.",
                samplePayload: "30",
                category: "Retry Timing"
              },
              {
                id: "retry_max_attempts",
                label: "Retry - Max attempts",
                type: "number",
                recommendedValue: "3",
                whyOption: "Attempts the task up to 3 additional times before escalating to the Catch block. Catches 99% of transient network and concurrency spikes.",
                alternatives: "0 attempts means zero resilience against transient network hiccups. Setting 10+ attempts can mask permanent code bugs or malformed SQL queries, running up thousands of dollars in redundant compute costs.",
                samplePayload: "3",
                category: "Retry Limit"
              },
              {
                id: "catch_error_equals",
                label: "Catch - Error equals",
                type: "text",
                recommendedValue: "States.ALL",
                whyOption: "Catches all fatal errors not resolved by retries and diverts flow to a dedicated failure notification state, preventing silent unhandled crashes.",
                alternatives: "If no Catch block is configured, the entire state machine abruptly terminates into a hard FAILED status without notifying on-call engineers.",
                samplePayload: "[\"States.ALL\"]",
                category: "Failure Routing"
              },
              {
                id: "catch_result_path",
                label: "Catch - ResultPath",
                type: "text",
                recommendedValue: "$.errorInfo",
                whyOption: "Injects the error message, stack trace, and cause into $.errorInfo while preserving the original execution input payload in the state output for downstream alerting context.",
                alternatives: "Default ($) overwrites the entire execution state with the error object, destroying original task parameters and data context needed for root-cause incident forensics.",
                samplePayload: "$.errorInfo",
                category: "Payload Preservation"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 3,
        stepTitle: "Visual Workflow Studio & ASL Pipeline Definition",
        screenHeader: "Step Functions > Workflow Studio > Amazon States Language (ASL)",
        breadcrumbs: ["AWS Step Functions", "Workflow Studio", "Code & Definition"],
        infoAlert: {
          type: "info",
          title: "Declarative Lakehouse Orchestration",
          content: "The complete ASL JSON definition below sequences: 1) Glue PySpark curation job (.sync), 2) Athena gold partition repair (.sync), and 3) SNS pipeline completion notifications with automated error routing."
        },
        sections: [
          {
            sectionTitle: "ASL state machine definition",
            description: "Production Amazon States Language JSON orchestrating Glue, Athena, and SNS.",
            fields: [
              {
                id: "asl_definition",
                label: "State machine definition (ASL JSON)",
                type: "code",
                recommendedValue: "{\n  \"Comment\": \"End-to-End Enterprise Data Lakehouse Pipeline\",\n  \"StartAt\": \"TriggerGlueRawToCurated\",\n  \"States\": {\n    \"TriggerGlueRawToCurated\": {\n      \"Type\": \"Task\",\n      \"Resource\": \"arn:aws:states:::glue:startJobRun.sync\",\n      \"Parameters\": {\n        \"JobName\": \"de-orders-curation-job\",\n        \"Arguments\": {\n          \"--PROCESS_DATE.$\": \"$$.Execution.StartTime\",\n          \"--TARGET_ENV\": \"production\"\n        }\n      },\n      \"Retry\": [\n        {\n          \"ErrorEquals\": [\n            \"Glue.ConcurrentRunsExceededException\",\n            \"Glue.ResourceNumberLimitExceededException\"\n          ],\n          \"IntervalSeconds\": 60,\n          \"MaxAttempts\": 3,\n          \"BackoffRate\": 2.0\n        }\n      ],\n      \"Catch\": [\n        {\n          \"ErrorEquals\": [\"States.ALL\"],\n          \"ResultPath\": \"$.errorInfo\",\n          \"Next\": \"PublishFailureAlert\"\n        }\n      ],\n      \"Next\": \"RunAthenaPartitionAggregations\"\n    },\n    \"RunAthenaPartitionAggregations\": {\n      \"Type\": \"Task\",\n      \"Resource\": \"arn:aws:states:::athena:startQueryExecution.sync\",\n      \"Parameters\": {\n        \"QueryString\": \"MSCK REPAIR TABLE curated_lake.orders_gold;\",\n        \"WorkGroup\": \"primary\",\n        \"ResultConfiguration\": {\n          \"OutputLocation\": \"s3://de-analytics-query-results/step-functions/\"\n        }\n      },\n      \"Next\": \"PublishPipelineSuccess\"\n    },\n    \"PublishPipelineSuccess\": {\n      \"Type\": \"Task\",\n      \"Resource\": \"arn:aws:states:::sns:publish\",\n      \"Parameters\": {\n        \"TopicArn\": \"arn:aws:sns:us-east-1:123456789012:de-pipeline-notifications\",\n        \"Message\": \"Pipeline Succeeded: Orders gold tables refreshed.\",\n        \"Subject\": \"DATA PIPELINE SUCCESS\"\n      },\n      \"End\": true\n    },\n    \"PublishFailureAlert\": {\n      \"Type\": \"Task\",\n      \"Resource\": \"arn:aws:states:::sns:publish\",\n      \"Parameters\": {\n        \"TopicArn\": \"arn:aws:sns:us-east-1:123456789012:de-pipeline-alerts\",\n        \"Message.$\": \"$.errorInfo\",\n        \"Subject\": \"ALERT: Orders Pipeline Failed in Step Functions\"\n      },\n      \"End\": true\n    }\n  }\n}",
                whyOption: "Production-grade ASL DAG. Implements synchronous waiting on Glue ETL and Athena query execution, automated exponential retry on resource throttles, and separate success/failure SNS alert pathways.",
                alternatives: "Ad-hoc bash scripts or cron jobs lack distributed state tracking, cannot recover from intermediate step failures, and require custom infrastructure maintenance.",
                samplePayload: "{\n  \"Comment\": \"End-to-End Enterprise Data Lakehouse Pipeline\",\n  \"StartAt\": \"TriggerGlueRawToCurated\",\n  \"States\": {\n    \"TriggerGlueRawToCurated\": {\n      \"Type\": \"Task\",\n      \"Resource\": \"arn:aws:states:::glue:startJobRun.sync\",\n      \"Parameters\": {\n        \"JobName\": \"de-orders-curation-job\"\n      },\n      \"Next\": \"RunAthenaPartitionAggregations\"\n    }\n  }\n}",
                category: "ASL Architecture"
              },
              {
                id: "execution_timeout",
                label: "Timeout (Seconds)",
                type: "number",
                recommendedValue: "7200",
                whyOption: "Sets a 2-hour hard timeout ceiling for the entire state machine execution. Protects against orphaned long-running Glue jobs from consuming budget indefinitely.",
                alternatives: "Leaving timeout unset allows state machine to run up to 1 year, causing silent hanging jobs to consume resources undetected.",
                samplePayload: "7200",
                category: "Circuit Breaker"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 4,
        stepTitle: "Flow Control & Distributed Map States",
        screenHeader: "Step Functions > Workflow Studio > Distributed Map",
        breadcrumbs: ["AWS Step Functions", "Workflow Studio", "Map state configuration"],
        infoAlert: {
          type: "warning",
          title: "Distributed Map vs Inline Map",
          content: "Use Distributed Map mode for processing large data lake objects. Distributed Map can spawn up to 10,000 parallel executions and iterate directly over Amazon S3 prefixes, bypassing the 256KB Step Functions payload limit."
        },
        sections: [
          {
            sectionTitle: "High-scale parallel batch processing",
            description: "Configure distributed parallel iterations over S3 object keys and datasets.",
            fields: [
              {
                id: "map_mode",
                label: "Processing mode",
                type: "radio",
                recommendedValue: "Distributed",
                options: [
                  { value: "Distributed", label: "Distributed Mode (Up to 10,000 parallel child executions)", recommended: true },
                  { value: "Inline", label: "Inline Mode (Max 40 concurrent, 256KB payload limit)", recommended: false }
                ],
                whyOption: "Distributed Map executes parallel iterations as child workflow executions. Can process millions of S3 objects or CSV/Parquet records concurrently with up to 10,000 parallel workers.",
                alternatives: "Inline Map is limited to array payloads in execution state (max 256KB payload limit) and max 40 concurrent iterations. Cannot handle large S3 batch processing or large directory scans.",
                samplePayload: "DISTRIBUTED",
                category: "Concurrency Mode"
              },
              {
                id: "item_reader_source",
                label: "Item reader - Source",
                type: "select",
                recommendedValue: "Amazon S3 (S3:ListObjectsV2)",
                options: [
                  { value: "Amazon S3 (S3:ListObjectsV2)", label: "Amazon S3 (S3:ListObjectsV2 - Read bucket prefix)", recommended: true },
                  { value: "Amazon S3 (CSV / JSON data file)", label: "Amazon S3 (CSV / JSON data file)", recommended: false },
                  { value: "State input JSON array", label: "State input JSON array", recommended: false }
                ],
                whyOption: "Iterates directly over an S3 bucket prefix containing thousands of raw files without needing pre-indexing or intermediate database tables.",
                alternatives: "Reading from a state input JSON array hits the 256KB Step Functions payload limit after only a few hundred object keys.",
                samplePayload: "s3_list_objects",
                category: "Input Source"
              },
              {
                id: "map_concurrency_limit",
                label: "Concurrency limit",
                type: "number",
                recommendedValue: "100",
                whyOption: "Limits parallel child invocations to 100 concurrent workers. Prevents exceeding downstream service limits (e.g. S3 GET request limits of 5,500/sec, or target database connection pool limits).",
                alternatives: "Leaving concurrency uncapped risks triggering severe AWS API rate throttling or crashing downstream databases under sudden 10,000-way parallel load.",
                samplePayload: "100",
                category: "Rate Limiting"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 5,
        stepTitle: "State Machine Settings, IAM & Tracing",
        screenHeader: "Step Functions > State machines > Create state machine > Specify details",
        breadcrumbs: ["AWS Step Functions", "State machines", "Create state machine", "Settings"],
        infoAlert: {
          type: "info",
          title: "End-to-End Distributed Tracing",
          content: "Enabling AWS X-Ray creates a unified service map correlating Step Functions state transitions with downstream Glue job runs, Lambda invocations, and Athena queries."
        },
        sections: [
          {
            sectionTitle: "Execution role, logging, and observability",
            description: "Permissions, CloudWatch execution logs, and X-Ray distributed trace configuration.",
            fields: [
              {
                id: "execution_role",
                label: "Execution role",
                type: "radio",
                recommendedValue: "Create new role",
                options: [
                  { value: "Create new role", label: "Create new role (Auto-generate least privilege)", recommended: true },
                  { value: "Choose an existing role", label: "Choose an existing role", recommended: false }
                ],
                whyOption: "Step Functions analyzes your ASL definition and auto-generates a scoped IAM role containing only the specific glue:StartJobRun, athena:StartQueryExecution, and sns:Publish permissions required by the states.",
                alternatives: "Reusing an overly broad admin role violates security auditing compliance and creates security vulnerabilities.",
                samplePayload: null,
                category: "Permissions"
              },
              {
                id: "log_level",
                label: "Log level",
                type: "select",
                recommendedValue: "ALL",
                options: [
                  { value: "ALL", label: "ALL (Inputs, outputs, and state transitions)", recommended: true },
                  { value: "ERROR", label: "ERROR (Failures only)", recommended: false },
                  { value: "FATAL", label: "FATAL", recommended: false },
                  { value: "OFF", label: "OFF", recommended: false }
                ],
                whyOption: "ALL logs all state inputs, outputs, and execution events to Amazon CloudWatch Logs. Critical for debugging data transformation regressions and verifying intermediate payloads.",
                alternatives: "OFF leaves zero execution records in CloudWatch; impossible to diagnose pipeline failures after the default 90-day console history window expires.",
                samplePayload: "ALL",
                category: "Logging"
              },
              {
                id: "xray_tracing",
                label: "Enable AWS X-Ray",
                type: "checkbox",
                recommendedValue: "Enabled (Checked)",
                whyOption: "Active tracing maps end-to-end distributed latency across Step Functions, Lambda, API calls, and Glue jobs in visual trace service maps.",
                alternatives: "Disabled makes troubleshooting distributed latency bottlenecks require manual log correlation across separate disparate services.",
                samplePayload: "true",
                category: "Tracing"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 6,
        stepTitle: "Wait for Task Token (.waitForTaskToken) & S3 Claim Check Pattern",
        screenHeader: "Step Functions > State machines > Edit state machine > Task state callback & payload sizing",
        breadcrumbs: ["AWS Step Functions", "State machines", "State machine details", "Task Token & Claim Check"],
        infoAlert: {
          type: "warning",
          title: "Step Functions 256KB Payload Ceiling",
          content: "Step Functions enforces a hard limit of 256 KB on state input, output, and execution history. Passing raw data frames, large JSON payloads, or file content directly through state transitions will trigger an ExecutionFailed or States.DataLimitExceeded fatal error. Always use S3 Claim Check for large data payloads."
        },
        sections: [
          {
            sectionTitle: "Asynchronous Callback Pattern (.waitForTaskToken)",
            description: "Coordinate tasks that pause and wait for external system, human, or container callbacks.",
            fields: [
              {
                id: "task_token_integration_pattern",
                label: "Task integration pattern",
                type: "radio",
                recommendedValue: "Wait for callback with task token (.waitForTaskToken)",
                options: [
                  { value: "Wait for callback with task token (.waitForTaskToken)", label: "Wait for callback with task token (.waitForTaskToken)", recommended: true },
                  { value: "Run a job (.sync)", label: "Run a job (.sync - Poll for job completion)", recommended: false },
                  { value: "Request response", label: "Request response (Fire-and-forget default)", recommended: false }
                ],
                whyOption: "Pauses state machine execution and generates a unique cryptographically secure TaskToken. Passes the token to an external worker (SQS queue, human approval email via SES, or container task). Step Functions stays paused with ZERO state transition billing until the worker calls SendTaskSuccess or SendTaskFailure.",
                alternatives: "Using .sync ties Step Functions to supported synchronous AWS services only. Polling loops in state machines consume unnecessary state transitions ($0.025 per 1,000 transitions) and can cause execution history limit overflows.",
                samplePayload: "{\n  \"Resource\": \"arn:aws:states:::sqs:sendMessage.waitForTaskToken\",\n  \"Parameters\": {\n    \"QueueUrl\": \"https://sqs.us-east-1.amazonaws.com/123456789012/de-manual-approval-queue\",\n    \"MessageBody\": {\n      \"TaskToken.$\": \"$$.Task.Token\",\n      \"PipelineRunId.$\": \"$.executionId\",\n      \"DataQualityScore.$\": \"$.dqSummary.overallScore\"\n    }\n  }\n}",
                category: "Asynchronous Callbacks"
              },
              {
                id: "callback_heartbeat_seconds",
                label: "Heartbeat timeout (HeartbeatSeconds)",
                type: "number",
                recommendedValue: "300 seconds (5 minutes)",
                whyOption: "Forces the external worker to call SendTaskHeartbeat every 5 minutes. If the worker crashes, host dies, or process OOMs, Step Functions detects the missing heartbeat within 300s, marks the state timed out (States.HeartbeatTimeout), and executes retry/catch policies rather than hanging indefinitely.",
                alternatives: "Omitting HeartbeatSeconds means if the external worker crashes without reporting back, the execution remains frozen until the global TimeoutSeconds (which could be up to 1 year) expires, stalling the entire data pipeline.",
                samplePayload: "300",
                category: "Liveness Check"
              },
              {
                id: "callback_timeout_seconds",
                label: "State execution timeout (TimeoutSeconds)",
                type: "number",
                recommendedValue: "86400 seconds (24 hours)",
                whyOption: "Enforces a strict upper bound on how long the asynchronous task (e.g., human compliance sign-off or off-peak big data job) has to complete before auto-aborting or routing to an alert DLQ.",
                alternatives: "Leaving TimeoutSeconds unbounded allows forgotten human review requests to stay in 'Running' status for up to 365 days, accumulating clutter and blocking year-end audits.",
                samplePayload: "86400",
                category: "Execution Bounds"
              }
            ]
          },
          {
            sectionTitle: "S3 Claim Check Pattern for Big Data State Transitions",
            description: "Bypass 256KB payload limits by passing lightweight URI pointers across ASL states.",
            fields: [
              {
                id: "claim_check_staging_bucket",
                label: "Claim Check S3 Payload Staging URI",
                type: "text",
                recommendedValue: "s3://company-lakehouse-state-store-prod/claim-checks/${$.executionId}/",
                whyOption: "Instead of passing megabytes of raw parquet schemas, intermediate CSV records, or large arrays through ASL state transitions, the producer Lambda/Glue task writes data to S3 and passes only a lightweight metadata descriptor ({ s3Bucket, s3Key, eTag, recordCount }) to Step Functions.",
                alternatives: "Passing full payloads directly into state machine inputs triggers States.DataLimitExceeded as soon as payload exceeds 256 KB, instantly crashing the pipeline.",
                samplePayload: "{\n  \"claimCheck\": {\n    \"s3Uri\": \"s3://company-lakehouse-state-store-prod/claim-checks/exec-982341/step_output.json\",\n    \"recordCount\": 1500000,\n    \"checksumSha256\": \"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855\"\n  }\n}",
                category: "Large Payload Management"
              },
              {
                id: "claim_check_lifecycle_policy",
                label: "Claim Check S3 Bucket Lifecycle Expiration",
                type: "select",
                recommendedValue: "Expire after 7 days (Abort incomplete multipart uploads after 1 day)",
                options: [
                  { value: "Expire after 7 days (Abort incomplete multipart uploads after 1 day)", label: "Expire after 7 days (Automated cleanup)", recommended: true },
                  { value: "Retain indefinitely", label: "Retain indefinitely (No lifecycle policy)", recommended: false },
                  { value: "Expire after 24 hours", label: "Expire after 24 hours (Aggressive cleanup)", recommended: false }
                ],
                whyOption: "Automatically purges temporary claim check state payloads after 7 days, providing ample time for forensic troubleshooting of failed pipeline runs without accumulating terabytes of abandoned scratch data in S3.",
                alternatives: "Retaining indefinitely causes abandoned pipeline payloads to build up perpetually, driving up unnecessary monthly S3 storage costs.",
                samplePayload: "7",
                category: "State Storage Hygiene"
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
