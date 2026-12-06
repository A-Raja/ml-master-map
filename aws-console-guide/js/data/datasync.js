/**
 * AWS Data Engineering Console Walkthrough: AWS DataSync
 * Covers PrivateLink VPC agent activation, NFS/SMB on-prem locations, S3 lake destinations, verify-data-integrity modes, and bandwidth caps.
 */
(function () {
  'use strict';

  const serviceData = {
    id: "datasync",
    title: "AWS DataSync",
    fullTitle: "AWS DataSync (High-Speed Hybrid Data Transfer)",
    category: "Streaming & Ingestion",
    categoryId: "streaming",
    icon: "datasync-icon",
    summary: "Hardware-accelerated automated data transfer between on-premises storage (NFS, SMB, HDFS) and AWS (Amazon S3, EFS, FSx) with end-to-end cryptographic integrity verification and bandwidth scheduling.",
    consolePath: "AWS DataSync > Tasks > Create task",
    steps: [
      {
        stepNumber: 1,
        stepTitle: "Agent Activation & PrivateLink",
        screenHeader: "AWS DataSync > Agents > Create agent",
        breadcrumbs: ["AWS DataSync", "Agents", "Create agent"],
        stepDescription: "Deploy the DataSync agent virtual machine on-premises and activate it securely using private VPC endpoints.",
        infoAlert: {
          type: "info",
          title: "Zero-Public-Internet PrivateLink Transfer",
          content: "Configuring DataSync agents with VPC endpoints using AWS PrivateLink guarantees that transferred data and control-plane commands stay strictly on private network circuits (AWS Direct Connect / VPN), preventing data transit across the public internet."
        },
        sections: [
          {
            sectionTitle: "Service endpoint",
            description: "Private network connectivity for data transfer agents.",
            fields: [
              {
                id: "hypervisor",
                label: "Hypervisor",
                awsParam: "Agent.Hypervisor",
                type: "select",
                recommendedValue: "VMware ESXi",
                options: [
                  {
                    value: "VMware ESXi",
                    label: "VMware ESXi (recommended for on-prem enterprise)",
                    recommended: true,
                    description: "High-performance enterprise hypervisor running the DataSync virtual appliance."
                  },
                  {
                    value: "Microsoft Hyper-V",
                    label: "Microsoft Hyper-V",
                    recommended: false,
                    description: "Windows-native virtualization platform."
                  },
                  {
                    value: "KVM",
                    label: "Linux KVM",
                    recommended: false,
                    description: "Open-source kernel-based virtual machine."
                  },
                  {
                    value: "Amazon EC2",
                    label: "Amazon EC2",
                    recommended: false,
                    description: "In-cloud testing or cross-region file movement."
                  }
                ],
                whyOption: "Deploying the official DataSync OVA virtual appliance directly onto enterprise VMware ESXi hosts provides multi-threaded CPU acceleration and direct high-speed network access to on-premise storage arrays.",
                alternatives: "Running manual rsync or rclone scripts on shared jumpboxes lacks hardware optimization, parallel network streaming, and automated checksum verification.",
                samplePayload: "VMware ESXi 7.0+"
              },
              {
                id: "endpoint_type",
                label: "Endpoint type",
                awsParam: "EndpointType",
                type: "radio",
                recommendedValue: "VPC endpoints using AWS PrivateLink",
                options: [
                  {
                    value: "VPC endpoints using AWS PrivateLink",
                    label: "VPC endpoints using AWS PrivateLink (recommended for security)",
                    recommended: true,
                    description: "Connects agent to AWS over private network lines via VPC Interface Endpoint."
                  },
                  {
                    value: "Public service endpoints",
                    label: "Public service endpoints",
                    recommended: false,
                    description: "Connects agent to AWS over public internet; requires public IP routing."
                  },
                  {
                    value: "FIPS service endpoints",
                    label: "FIPS service endpoints",
                    recommended: false,
                    description: "Public endpoint using FIPS 140-2 validated cryptographic modules."
                  }
                ],
                whyOption: "Keeps transferred file payloads entirely on private network backbone, bypassing public internet. Satisfies corporate zero-trust compliance by routing all migration traffic through AWS Direct Connect or Site-to-Site VPN directly into the private data VPC.",
                alternatives: "Public endpoints route sensitive corporate file data over public WAN IPs, increasing exposure to network interception and requiring firewall port openings.",
                samplePayload: null
              },
              {
                id: "activation_key",
                label: "Activation key method",
                awsParam: "ActivationKey",
                type: "radio",
                recommendedValue: "Automatically obtain activation key from agent IP address",
                options: [
                  {
                    value: "Automatically obtain activation key from agent IP address",
                    label: "Automatically obtain activation key from agent IP (recommended)",
                    recommended: true,
                    description: "Browser queries local agent private IP over port 80/443 to retrieve signed key."
                  },
                  {
                    value: "Manually enter activation key",
                    label: "Manually enter activation key",
                    recommended: false,
                    description: "Requires manual curl/CLI invocation from on-prem network."
                  }
                ],
                whyOption: "The console queries the agent's private IP (e.g. https://192.168.1.50/?gatewayType=SYNC) to establish a cryptographically signed link binding the physical appliance to your AWS account without exposing credentials.",
                alternatives: "Manual key generation requires configuring complex CLI commands on the internal network.",
                samplePayload: "https://192.168.1.50/?gatewayType=SYNC&endpointType=PRIVATE_LINK"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 2,
        stepTitle: "Task Verification & Bandwidth Controls",
        screenHeader: "AWS DataSync > Tasks > Create task",
        breadcrumbs: ["AWS DataSync", "Tasks", "Create task"],
        stepDescription: "Configure data verification modes, incremental transfer detection, and network bandwidth throttling.",
        infoAlert: {
          type: "info",
          title: "Verification Mode Performance Trade-off",
          content: "Verifying all data in destination reads back every byte from destination S3 to recompute checksums, which can double task execution time. Verifying only transferred data computes checksums in-flight, perfectly balancing data integrity with execution speed."
        },
        sections: [
          {
            sectionTitle: "Data verification options",
            description: "Cryptographic checksum validation for moved files.",
            fields: [
              {
                id: "task_name",
                label: "Task name",
                awsParam: "TaskName",
                type: "text",
                recommendedValue: "datasync-onprem-nfs-to-s3-daily",
                options: [],
                whyOption: "Uniquely describes the data migration path and execution cadence for monitoring dashboards and operational alerting.",
                alternatives: "Generic task names create ambiguity when managing multiple storage sync tasks.",
                samplePayload: "datasync-onprem-nfs-to-s3-daily"
              },
              {
                id: "transfer_mode",
                label: "Data transfer mode",
                awsParam: "Options.TransferMode",
                type: "radio",
                recommendedValue: "Transfer only data that has changed",
                options: [
                  {
                    value: "Transfer only data that has changed",
                    label: "Transfer only data that has changed (recommended for recurring sync)",
                    recommended: true,
                    description: "Scans metadata and transfers only new or modified files based on size and timestamp."
                  },
                  {
                    value: "Transfer all data",
                    label: "Transfer all data",
                    recommended: false,
                    description: "Transfers entire dataset on every run regardless of destination state."
                  }
                ],
                whyOption: "Scans destination metadata and transfers only new or modified files based on file size and modification timestamps (mtime), minimizing network bandwidth and reducing daily transfer windows from hours to minutes.",
                alternatives: "Transferring all data re-copies unchanged petabytes repeatedly, creating massive redundant network traffic and high S3 PUT request costs.",
                samplePayload: "CHANGED"
              },
              {
                id: "verify_mode",
                label: "Verify data",
                awsParam: "Options.VerifyMode",
                type: "radio",
                recommendedValue: "Verify only transferred data",
                options: [
                  {
                    value: "Verify only transferred data",
                    label: "Verify only transferred data (recommended for ongoing syncs)",
                    recommended: true,
                    description: "Computes checksum on transferred chunks, verifying integrity at rest in S3."
                  },
                  {
                    value: "Verify all data in destination",
                    label: "Verify all data in destination (recommended for final migration cutover)",
                    recommended: false,
                    description: "Re-reads every byte in destination S3; doubles sync runtime."
                  },
                  {
                    value: "Do not verify",
                    label: "Do not verify",
                    recommended: false,
                    description: "Skips integrity verification; risks silent byte-level data corruption."
                  }
                ],
                whyOption: "Computes checksum on transferred chunks, balancing data integrity with fast sync execution. Verifies file integrity at rest in S3 without incurring a massive scan overhead on untouched destination objects.",
                alternatives: "Verify all data in destination reads back entire petabyte lake, doubling transfer runtimes; Do not verify risks silent data corruption.",
                samplePayload: "POINT_IN_TIME_CONSISTENT"
              },
              {
                id: "bandwidth_limit",
                label: "Set bandwidth limit (MiB/s)",
                awsParam: "Options.BytesPerSecond",
                type: "number",
                recommendedValue: "2,000 Mbps (250 MiB/s)",
                options: [],
                whyOption: "Throttling bandwidth prevents DataSync from saturating 100% of the enterprise AWS Direct Connect pipeline during peak working hours. DataSync supports scheduling bandwidth caps (e.g. throttle during 8 AM - 6 PM, unlimited at night).",
                alternatives: "Unthrottled transfers can consume all available network bandwidth, starving other business applications of WAN connectivity.",
                samplePayload: "262144000"
              },
              {
                id: "overwrite_mode",
                label: "Overwrite files",
                awsParam: "Options.OverwriteMode",
                type: "radio",
                recommendedValue: "Always overwrite",
                options: [
                  {
                    value: "Always overwrite",
                    label: "Always overwrite (recommended)",
                    recommended: true,
                    description: "Ensures target files in S3 match the latest source version."
                  },
                  {
                    value: "Never overwrite",
                    label: "Never overwrite",
                    recommended: false,
                    description: "Skips modified files on target; risks silent divergence."
                  }
                ],
                whyOption: "Ensures that destination S3 lake objects accurately reflect source file updates, content modifications, and re-writes.",
                alternatives: "Never overwrite skips updating existing files even if their contents have changed on the source, creating data divergence.",
                samplePayload: "ALWAYS"
              }
            ]
          }
        ]
      },
      {
        stepNumber: 3,
        stepTitle: "Source & Destination Locations",
        screenHeader: "AWS DataSync > Locations > Create location",
        breadcrumbs: ["AWS DataSync", "Locations", "Create location"],
        stepDescription: "Configure on-premises network storage protocols and Amazon S3 destination bucket parameters.",
        sections: [
          {
            sectionTitle: "Storage locations configuration",
            description: "Define network mount paths, storage protocols, and S3 lake folders.",
            fields: [
              {
                id: "source_location",
                label: "Source location type",
                awsParam: "LocationType",
                type: "select",
                recommendedValue: "Network File System (NFS 4.1)",
                options: [
                  {
                    value: "Network File System (NFS 4.1)",
                    label: "Network File System (NFS 4.1 - recommended)",
                    recommended: true,
                    description: "Standard UNIX/Linux file system protocol supporting high parallelism."
                  },
                  {
                    value: "Server Message Block (SMB)",
                    label: "Server Message Block (SMB)",
                    recommended: false,
                    description: "Windows file shares."
                  },
                  {
                    value: "HDFS",
                    label: "Hadoop Distributed File System (HDFS)",
                    recommended: false,
                    description: "On-premise Hadoop clusters."
                  }
                ],
                whyOption: "NFS 4.1 supports multi-threaded parallel file chunking and preserves Linux POSIX permissions (UID, GID, mode, mtime) when moving data into AWS storage.",
                alternatives: "Using NFS 3 lacks stateful session management and advanced locking support.",
                samplePayload: "nfs://192.168.1.100/data/lake_archive"
              },
              {
                id: "destination_location",
                label: "Destination location type",
                awsParam: "DestinationLocationArn",
                type: "select",
                recommendedValue: "Amazon S3 (company-de-lake-prod-us-east-1)",
                options: [
                  {
                    value: "Amazon S3 (company-de-lake-prod-us-east-1)",
                    label: "Amazon S3 (company-de-lake-prod-us-east-1)",
                    recommended: true,
                    description: "Object storage landing zone for lakehouse ingestion."
                  },
                  {
                    value: "Amazon EFS",
                    label: "Amazon EFS",
                    recommended: false,
                    description: "Serverless elastic file system."
                  },
                  {
                    value: "Amazon FSx for Lustre",
                    label: "Amazon FSx for Lustre",
                    recommended: false,
                    description: "High-performance compute scratch storage."
                  }
                ],
                whyOption: "Amazon S3 provides durable, scalable, low-cost object storage for historical archives and active analytical data lakes.",
                alternatives: "Syncing directly to EFS costs substantially more per GB ($0.30/GB vs $0.023/GB for S3).",
                samplePayload: "s3://company-de-lake-prod-us-east-1/archive/onprem_nfs_sync/"
              },
              {
                id: "storage_class",
                label: "S3 storage class",
                awsParam: "S3StorageClass",
                type: "select",
                recommendedValue: "Intelligent-Tiering",
                options: [
                  {
                    value: "Intelligent-Tiering",
                    label: "Intelligent-Tiering (recommended)",
                    recommended: true,
                    description: "Automatically moves objects between frequent, infrequent, and archive access tiers."
                  },
                  {
                    value: "Standard",
                    label: "Standard",
                    recommended: false,
                    description: "Highest storage cost tier for frequently accessed objects."
                  },
                  {
                    value: "Glacier Flexible Retrieval",
                    label: "Glacier Flexible Retrieval",
                    recommended: false,
                    description: "Low-cost cold archive with retrieval fees."
                  }
                ],
                whyOption: "S3 Intelligent-Tiering automatically moves migrated files to infrequent access and archive tiers when access drops, delivering up to 70% storage cost savings with zero operational lifecycle management.",
                alternatives: "Storing migrated archives in S3 Standard leaves older, cold files incurring premium storage fees indefinitely.",
                samplePayload: "INTELLIGENT_TIERING",
                costPerfImpact: "Saves up to 70% on storage costs for cold data without retrieval fees or lifecycle rule maintenance."
              }
            ]
          }
        ]
      },
      {
        stepNumber: 4,
        stepTitle: "Task Scheduling & CloudWatch Logging",
        screenHeader: "AWS DataSync > Tasks > Schedule & Logging",
        breadcrumbs: ["AWS DataSync", "Tasks", "Task settings"],
        stepDescription: "Automate recurring synchronization schedules and configure error-level CloudWatch logging.",
        sections: [
          {
            sectionTitle: "Automation & monitoring",
            description: "Configure Cron execution schedules and CloudWatch log levels.",
            fields: [
              {
                id: "cron_schedule",
                label: "Schedule",
                awsParam: "Schedule.ScheduleExpression",
                type: "text",
                recommendedValue: "cron(0 2 * * ? *) - 02:00 AM UTC Daily",
                options: [],
                whyOption: "Automates daily batch replication during the lowest traffic window before morning ETL transformations run, ensuring data is synchronized before downstream Spark or dbt jobs commence.",
                alternatives: "Manual task execution relies on human intervention and leads to missed sync windows and stale lakehouse tables.",
                samplePayload: "cron(0 2 * * ? *)"
              },
              {
                id: "log_level",
                label: "CloudWatch log level",
                awsParam: "CloudWatchLogGroupArn.LogLevel",
                type: "radio",
                recommendedValue: "Transfer errors only",
                options: [
                  {
                    value: "Transfer errors only",
                    label: "Transfer errors only (recommended)",
                    recommended: true,
                    description: "Logs only failed files or connection errors; prevents log inflation."
                  },
                  {
                    value: "All transferred objects",
                    label: "All transferred objects",
                    recommended: false,
                    description: "Generates massive log volumes on large file migrations."
                  },
                  {
                    value: "Off",
                    label: "Off",
                    recommended: false,
                    description: "No CloudWatch logging."
                  }
                ],
                whyOption: "Logging all objects for migrations with millions of files generates excessive CloudWatch ingestion charges. 'Transfer errors only' captures broken symlinks, permission denials, and read failures without inflating log costs.",
                alternatives: "Logging all transferred objects on a 50-million-file sync can generate thousands of dollars in CloudWatch ingestion and storage charges.",
                samplePayload: "TRANSFER_ERRORS_ONLY",
                costPerfImpact: "Avoids costly CloudWatch log ingestion charges (saving hundreds to thousands of dollars on petabyte migrations)."
              }
            ]
          }
        ]
      },
      {
        stepNumber: 5,
        stepTitle: "Bandwidth Throttling Schedules & Advanced Filtering",
        screenHeader: "AWS DataSync > Tasks > Edit task > Bandwidth throttling & Filter patterns",
        breadcrumbs: ["AWS DataSync", "Tasks", "Bandwidth schedules & Advanced filters"],
        stepDescription: "Configure scheduled bandwidth caps to prevent daytime saturation of corporate Direct Connect lines, author granular POSIX/glob file exclude filters, and utilize DataSync Discovery for migration profiling.",
        infoAlert: {
          type: "info",
          title: "Network Bandwidth Governance & Precision Migration Filtering",
          content: "DataSync transfers data at up to 10 Gbps and can easily saturate enterprise WAN or Direct Connect circuits. Bandwidth schedules enforce automatic daytime caps, while advanced exclude patterns prevent syncing temporary lockfiles, caches, and developer artifacts."
        },
        sections: [
          {
            sectionTitle: "Network bandwidth throttling schedule",
            description: "Establish weekly schedules to protect corporate WAN during peak business hours.",
            fields: [
              {
                id: "bandwidth_throttling_type",
                label: "Bandwidth throttling mode",
                awsParam: "Task.Options.BytesPerSecond",
                type: "radio",
                defaultValue: "Scheduled bandwidth throttling",
                recommendedValue: "Scheduled bandwidth throttling (Dynamic peak/off-peak limits)",
                options: [
                  {
                    value: "Scheduled bandwidth throttling",
                    label: "Scheduled bandwidth throttling (recommended)",
                    recommended: true,
                    description: "Applies daytime bandwidth caps during business hours and unlocks full network speed overnight."
                  },
                  {
                    value: "Constant limit",
                    label: "Constant limit (Fixed 24/7 limit)",
                    recommended: false,
                    description: "Caps bandwidth at a single rate around the clock."
                  },
                  {
                    value: "Unlimited",
                    label: "Unlimited (No throttling)",
                    recommended: false,
                    description: "Consumes 100% of available network pipe; risks saturating corporate WAN."
                  }
                ],
                whyOption: "Guarantees that large file migrations do not saturate the corporate AWS Direct Connect or VPN circuit during business hours, preventing disruptions to employee application traffic.",
                alternatives: "Running unconstrained transfers can consume the full 10 Gbps pipe, causing dropped packets, VoIP stutter, and outages across core enterprise services.",
                costPerfImpact: "Eliminates network congestion penalties and avoids purchasing emergency temporary bandwidth upgrades.",
                samplePayload: "Scheduled"
              },
              {
                id: "peak_bandwidth_limit",
                label: "Peak hours bandwidth limit (MiB/s)",
                awsParam: "Task.Schedule.PeakLimitBytesPerSecond",
                type: "number",
                defaultValue: "100 MiB/s",
                recommendedValue: "100 MiB/s (~800 Mbps cap)",
                options: [],
                whyOption: "Caps DataSync consumption to ~800 Mbps on a 10 Gbps Direct Connect circuit, leaving over 90% of network capacity reserved for enterprise business operations between 08:00 and 18:00.",
                alternatives: "Setting peak limit too low (e.g. 10 MiB/s) causes migrations of millions of files to take months longer than planned.",
                samplePayload: "104857600"
              },
              {
                id: "peak_hours_schedule",
                label: "Peak hours schedule (Cron / Days)",
                awsParam: "Task.Schedule.PeakHoursSchedule",
                type: "text",
                defaultValue: "Mon-Fri: 08:00-18:00 Local Time",
                recommendedValue: "Mon-Fri: 08:00-18:00 Local Time (Off-peak: Nights & Weekends Unlimited)",
                options: [],
                whyOption: "Automatically transitions the DataSync agent to max wire speed at 18:01 on Friday and runs at 100% throughput throughout the weekend when office networks are idle.",
                alternatives: "Manual throttling toggling requires operations staff to log in at 8 AM and 6 PM every day to adjust settings.",
                samplePayload: "cron(0 8 ? * MON-FRI *)"
              }
            ]
          },
          {
            sectionTitle: "File selection & exclusion pattern rules",
            description: "Exclude temporary lockfiles, source control directories, and oversized unparsed core dumps.",
            fields: [
              {
                id: "exclude_filter_patterns",
                label: "Exclude filter patterns (POSIX & Glob)",
                awsParam: "Task.Excludes",
                type: "code",
                defaultValue: "*.tmp|*.lock|.*",
                recommendedValue: "*.tmp|*.lock|*.swp|.*|*/.git/*|*/node_modules/*|*/__pycache__/*|*/$RECYCLE.BIN/*|*.core",
                options: [],
                whyOption: "Prevents syncing useless, transient, or corrupt files into the data lake. Excludes developer caches (node_modules, pycache), hidden files (.*), active lockfiles (*.lock), and OS recycle bins, saving terabytes of S3 storage and millions of unnecessary PUT requests.",
                alternatives: "Syncing without filters transfers millions of 0-byte lockfiles and node_modules folders, dramatically increasing Glue catalog crawl times and S3 API costs.",
                costPerfImpact: "Saves millions of S3 PUT API requests ($0.005 per 1,000 requests) and prevents data lake pollution.",
                samplePayload: "[{\"FilterType\": \"SIMPLE_PATTERN\", \"Value\": \"*.tmp\"}, {\"FilterType\": \"SIMPLE_PATTERN\", \"Value\": \"*/.git/*\"}, {\"FilterType\": \"SIMPLE_PATTERN\", \"Value\": \"*/__pycache__/*\"}]"
              },
              {
                id: "filter_by_timestamp",
                label: "Transfer files by modification timestamp",
                awsParam: "Task.Options.FilterByTimestamp",
                type: "radio",
                defaultValue: "Transfer only files modified after specified date",
                recommendedValue: "Transfer only files modified after specified date (Incremental Migration)",
                options: [
                  {
                    value: "Transfer only files modified after specified date",
                    label: "Transfer only files modified after specified date (recommended)",
                    recommended: true,
                    description: "Only evaluates files modified on or after specified timestamp; dramatically speeds up incremental syncs."
                  },
                  {
                    value: "Transfer all files",
                    label: "Transfer all files",
                    recommended: false,
                    description: "Evaluates every object in source directory regardless of modification date."
                  }
                ],
                whyOption: "Massive execution acceleration: For recurring daily sync tasks on file shares with 50+ million files, filtering by timestamp tells DataSync to skip scanning millions of unmodified historical files, cutting task preparation time from 4 hours to 5 minutes.",
                alternatives: "Scanning all 50 million files every day creates immense metadata read load on on-premise NAS arrays and delays pipeline execution.",
                samplePayload: "2026-01-01T00:00:00Z"
              }
            ]
          },
          {
            sectionTitle: "DataSync Discovery storage profiling",
            description: "Profile on-premise storage arrays (NetApp, Dell EMC) to generate AWS architecture recommendations.",
            fields: [
              {
                id: "discovery_job_enabled",
                label: "DataSync Discovery profiling job",
                awsParam: "DiscoveryJob.Status",
                type: "toggle",
                defaultValue: "true",
                recommendedValue: "true (Run 14-day discovery profiling)",
                options: [],
                whyOption: "Automated migration planning: Discovers storage utilization, access frequency, and peak IOPS on on-prem NetApp ONTAP or Dell EMC storage arrays without installing host agents.",
                alternatives: "Manual storage sizing based on vendor spreadsheets frequently leads to over-provisioning AWS storage classes by 200-400%.",
                samplePayload: "aws datasync start-discovery-job --storage-system-arn arn:aws:datasync:us-east-1:123456789012:system/storage-netapp-01 --collection-duration-minutes 20160"
              },
              {
                id: "discovery_recommendations_target",
                label: "AWS storage recommendations engine output",
                awsParam: "DiscoveryJob.RecommendationTarget",
                type: "select",
                defaultValue: "Amazon S3 Intelligent-Tiering",
                recommendedValue: "Amazon S3 Intelligent-Tiering & Amazon FSx for NetApp ONTAP",
                options: [
                  {
                    value: "Amazon S3 Intelligent-Tiering & Amazon FSx for NetApp ONTAP",
                    label: "Amazon S3 Intelligent-Tiering & Amazon FSx for NetApp ONTAP (recommended)",
                    recommended: true,
                    description: "Intelligently tiers inactive cold files to S3 while preserving high-IOPS NFS performance in FSx."
                  },
                  {
                    value: "Amazon EFS Standard",
                    label: "Amazon EFS Standard",
                    recommended: false,
                    description: "Fully managed elastic NFS file system."
                  },
                  {
                    value: "Amazon S3 Standard",
                    label: "Amazon S3 Standard",
                    recommended: false,
                    description: "Direct object landing without tiered cold storage lifecycle."
                  },
                  {
                    value: "Amazon FSx for Windows File Server",
                    label: "Amazon FSx for Windows File Server",
                    recommended: false,
                    description: "Native SMB file storage for Windows environments."
                  }
                ],
                whyOption: "DataSync Discovery analyzes file access heatmaps and automatically recommends placement: cold infrequently accessed files map to S3 Intelligent-Tiering, while active NFS volumes map to Amazon FSx, saving up to 60% on migration TCO.",
                alternatives: "Moving all on-prem files indiscriminately to S3 Standard incurs high ongoing storage costs for data that is never read.",
                costPerfImpact: "Identifies cold data candidates, saving up to 60% in ongoing cloud storage costs.",
                samplePayload: "Amazon S3 Intelligent-Tiering"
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
