"""
HR ASSISTANT - CDK STACK
==========================
Ye stack pura infrastructure banata hai:

  1. ECS Fargate Cluster        -> Docker container (humara FastAPI app) chalane ke liye
  2. Application Load Balancer  -> internet se traffic accept karke container ko bhejta hai
  3. IAM Role                   -> container ko Bedrock + SageMaker call karne ki permission
  4. CloudWatch Logs            -> app ke logs dekhne ke liye
  5. Auto Scaling                -> traffic badhne par extra containers apne aap chalu honge

Deploy hone ke baad, CDK aapko ek public URL dega jahan se API accessible hogi.
"""

from aws_cdk import (
    Stack,
    Duration,
    aws_ec2 as ec2,
    aws_ecs as ecs,
    aws_ecs_patterns as ecs_patterns,
    aws_iam as iam,
    aws_logs as logs,
    CfnOutput,
)
from constructs import Construct


class HrAssistantStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # ---------------------------------------------------------
        # 1. VPC -- network jahan container chalega
        #    (max_azs=2 -> 2 availability zones, high availability ke liye)
        # ---------------------------------------------------------
        vpc = ec2.Vpc(
            self, "HrAssistantVpc",
            max_azs=2,
            nat_gateways=1,  # cost bachane ke liye 1 hi rakha hai (production mein 2 rakho)
        )

        # ---------------------------------------------------------
        # 2. ECS Cluster
        # ---------------------------------------------------------
        cluster = ecs.Cluster(
            self, "HrAssistantCluster",
            vpc=vpc,
            cluster_name="hr-assistant-cluster",
        )

        # ---------------------------------------------------------
        # 3. IAM Role -- container ko Bedrock aur SageMaker call
        #    karne ki permission deta hai
        # ---------------------------------------------------------
        task_role = iam.Role(
            self, "HrAssistantTaskRole",
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
            description="HR Assistant container ke liye Bedrock/SageMaker access",
        )

        task_role.add_to_policy(
            iam.PolicyStatement(
                effect=iam.Effect.ALLOW,
                actions=[
                    "bedrock:InvokeModel",
                    "bedrock:InvokeModelWithResponseStream",
                ],
                resources=["*"],  # Production mein specific model ARNs use karo
            )
        )

        task_role.add_to_policy(
            iam.PolicyStatement(
                effect=iam.Effect.ALLOW,
                actions=["sagemaker:InvokeEndpoint"],
                resources=["*"],  # Production mein specific endpoint ARN use karo
            )
        )

        # ---------------------------------------------------------
        # 4. Fargate Service + Load Balancer
        #    Ye ek hi construct 4 cheezein banata hai:
        #    - Task Definition (Dockerfile se image banega)
        #    - Fargate Service
        #    - Application Load Balancer
        #    - Security Groups
        # ---------------------------------------------------------
        fargate_service = ecs_patterns.ApplicationLoadBalancedFargateService(
            self, "HrAssistantService",
            cluster=cluster,
            cpu=512,                 # 0.5 vCPU
            memory_limit_mib=1024,   # 1 GB RAM (LangChain + Chroma ke liye kaafi)
            desired_count=1,         # kitne containers hamesha chalte rahenge
            public_load_balancer=True,
            task_image_options=ecs_patterns.ApplicationLoadBalancedTaskImageOptions(
                # ".." -> project root, jahan Dockerfile hai
                image=ecs.ContainerImage.from_asset("../"),
                container_port=8000,
                task_role=task_role,
                environment={
                    "USE_BEDROCK": "true",
                    "AWS_REGION": self.region,
                    "USE_SAGEMAKER_ENDPOINT": "true",
                    "SAGEMAKER_ENDPOINT_NAME": "hr-query-classifier",
                },
                log_driver=ecs.LogDrivers.aws_logs(
                    stream_prefix="hr-assistant",
                    log_retention=logs.RetentionDays.ONE_WEEK,
                ),
            ),
        )

        # Health check -- humare FastAPI app ka /health endpoint use karega
        fargate_service.target_group.configure_health_check(
            path="/health",
            healthy_http_codes="200",
            interval=Duration.seconds(30),
        )

        # ---------------------------------------------------------
        # 5. Auto Scaling -- CPU 70% se zyada ho to naye containers add karo
        # ---------------------------------------------------------
        scaling = fargate_service.service.auto_scale_task_count(
            min_capacity=1,
            max_capacity=4,
        )
        scaling.scale_on_cpu_utilization(
            "CpuScaling",
            target_utilization_percent=70,
            scale_in_cooldown=Duration.seconds(60),
            scale_out_cooldown=Duration.seconds(60),
        )

        # ---------------------------------------------------------
        # 6. Output -- deploy hone ke baad ye URL terminal mein dikhega
        # ---------------------------------------------------------
        CfnOutput(
            self, "ApiUrl",
            value=f"http://{fargate_service.load_balancer.load_balancer_dns_name}",
            description="HR Assistant API ka public URL",
        )
