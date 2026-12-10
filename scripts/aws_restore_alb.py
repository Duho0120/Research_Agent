"""Bring the deployed research-agent web app back after its load balancer was
deleted to save cost.

The ALB (about $24/month) is the one always-on piece. Everything else the app
needs survives its deletion and is reused here, unchanged: the target group
(the ECS service points at it), the ALB security group (the task's firewall
only accepts port 8080 from that group), the ECS service/task definition, the
EFS data, and the CloudFront distribution (whose origin is re-pointed).

    python scripts/aws_restore_alb.py            # dry run: reads AWS, validates requests, changes nothing
    python scripts/aws_restore_alb.py --apply    # recreate ALB + listener, re-point CloudFront, scale to 1

Order matters and is the reason this is a script: the ECS service must not be
scaled up until the target group is attached to a live ALB listener again.
Safe to re-run; every step checks what already exists first.

Needs boto3 and AWS credentials able to manage ELB, CloudFront and ECS.
"""
from __future__ import annotations

import argparse
import sys
import time

import boto3
from botocore.exceptions import ClientError
from botocore.validate import ParamValidator

REGION = "ap-northeast-2"
LB_NAME = "research-agent-web"
LB_SUBNETS = ["subnet-066fc45b1b5e9f948", "subnet-0b2fa2fe2621b54f1"]
LB_SECURITY_GROUP = "sg-06c5ce78c4a2f4f6c"
TARGET_GROUP_ARN = (
    "arn:aws:elasticloadbalancing:ap-northeast-2:123456789012:targetgroup/research-agent-web/633874237c6d3d9f"
)
LISTENER_PORT = 80
CLUSTER = "research-agent-cluster"
SERVICE = "research-agent-web"
CF_DISTRIBUTION_ID = "EZPFGY86SAYYG"
CF_ORIGIN_ID = "research-agent-alb"


def validate(client, operation: str, params: dict) -> None:
    """Offline check of request shape against the botocore service model, so a
    typo in a parameter name shows up in the dry run, not mid-restore."""
    shape = client.meta.service_model.operation_model(operation).input_shape
    report = ParamValidator().validate(params, shape)
    if report.has_errors():
        sys.exit(f"invalid {operation} request: {report.generate_report()}")


def find_load_balancer(elbv2):
    try:
        found = elbv2.describe_load_balancers(Names=[LB_NAME])["LoadBalancers"]
    except ClientError as error:
        if error.response["Error"]["Code"] == "LoadBalancerNotFound":
            return None
        raise
    return found[0] if found else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true", help="actually change AWS (default is a dry run)")
    parser.add_argument("--no-start", action="store_true", help="recreate the ALB/CloudFront but leave the service off")
    args = parser.parse_args()

    elbv2 = boto3.client("elbv2", region_name=REGION)
    ec2 = boto3.client("ec2", region_name=REGION)
    ecs = boto3.client("ecs", region_name=REGION)
    cloudfront = boto3.client("cloudfront")

    # Preconditions: everything we reuse must still exist.
    elbv2.describe_target_groups(TargetGroupArns=[TARGET_GROUP_ARN])
    ec2.describe_security_groups(GroupIds=[LB_SECURITY_GROUP])
    service = ecs.describe_services(cluster=CLUSTER, services=[SERVICE])["services"][0]
    if service["status"] != "ACTIVE":
        sys.exit(f"ECS service {SERVICE} is {service['status']}, expected ACTIVE")
    distribution = cloudfront.get_distribution(Id=CF_DISTRIBUTION_ID)["Distribution"]
    print(f"reusing: target group, security group {LB_SECURITY_GROUP}, ECS service (desired={service['desiredCount']}), "
          f"CloudFront https://{distribution['DomainName']}")

    lb = find_load_balancer(elbv2)
    create_lb = {
        "Name": LB_NAME, "Subnets": LB_SUBNETS, "SecurityGroups": [LB_SECURITY_GROUP],
        "Scheme": "internet-facing", "Type": "application", "IpAddressType": "ipv4",
    }
    validate(elbv2, "CreateLoadBalancer", create_lb)
    lb_arn = lb["LoadBalancerArn"] if lb else "arn:aws:elasticloadbalancing:ap-northeast-2:0:loadbalancer/app/x/0"
    create_listener = {
        "LoadBalancerArn": lb_arn, "Protocol": "HTTP", "Port": LISTENER_PORT,
        "DefaultActions": [{"Type": "forward", "TargetGroupArn": TARGET_GROUP_ARN}],
    }
    validate(elbv2, "CreateListener", create_listener)

    cf = cloudfront.get_distribution_config(Id=CF_DISTRIBUTION_ID)
    cf_config, etag = cf["DistributionConfig"], cf["ETag"]
    origin = next((o for o in cf_config["Origins"]["Items"] if o["Id"] == CF_ORIGIN_ID), None)
    if origin is None:
        sys.exit(f"CloudFront origin {CF_ORIGIN_ID} not found in {CF_DISTRIBUTION_ID}")
    probe_origin_domain = origin["DomainName"]
    origin["DomainName"] = "placeholder.ap-northeast-2.elb.amazonaws.com"
    validate(cloudfront, "UpdateDistribution", {"Id": CF_DISTRIBUTION_ID, "IfMatch": etag, "DistributionConfig": cf_config})
    origin["DomainName"] = probe_origin_domain
    update_service = {"cluster": CLUSTER, "service": SERVICE, "desiredCount": 1}
    validate(ecs, "UpdateService", update_service)

    print("load balancer:", f"exists ({lb['DNSName']})" if lb else "missing -> will be created")
    if not args.apply:
        print("DRY RUN OK: all preconditions hold and every request validates. Nothing was changed.")
        return

    if lb is None:
        lb = elbv2.create_load_balancer(**create_lb)["LoadBalancers"][0]
        print("created", lb["LoadBalancerArn"], "- waiting until active...", flush=True)
        elbv2.get_waiter("load_balancer_available").wait(LoadBalancerArns=[lb["LoadBalancerArn"]])
    lb_arn, dns = lb["LoadBalancerArn"], lb["DNSName"]

    listeners = elbv2.describe_listeners(LoadBalancerArn=lb_arn)["Listeners"]
    if not any(l["Port"] == LISTENER_PORT for l in listeners):
        create_listener["LoadBalancerArn"] = lb_arn
        elbv2.create_listener(**create_listener)
        print(f"created listener :{LISTENER_PORT} -> target group", flush=True)

    cf = cloudfront.get_distribution_config(Id=CF_DISTRIBUTION_ID)
    cf_config, etag = cf["DistributionConfig"], cf["ETag"]
    origin = next(o for o in cf_config["Origins"]["Items"] if o["Id"] == CF_ORIGIN_ID)
    cf_changed = False
    if origin["DomainName"] != dns:
        origin["DomainName"] = dns
        cloudfront.update_distribution(Id=CF_DISTRIBUTION_ID, IfMatch=etag, DistributionConfig=cf_config)
        cf_changed = True
        # CloudFront takes 5-15 min to propagate; don't hold the service start behind it.
        print("re-pointed CloudFront origin (deploys in the background)", flush=True)

    if not args.no_start:
        ecs.update_service(**update_service)
        print("service scaled to 1; waiting for the task to start...", flush=True)
        ecs.get_waiter("services_stable").wait(cluster=CLUSTER, services=[SERVICE], WaiterConfig={"Delay": 15, "MaxAttempts": 60})
        deadline = time.time() + 600
        while time.time() < deadline:
            states = [t["TargetHealth"]["State"] for t in elbv2.describe_target_health(TargetGroupArn=TARGET_GROUP_ARN)["TargetHealthDescriptions"]]
            print("target health:", states, flush=True)
            if "healthy" in states:
                break
            time.sleep(15)

    print(f"\nload balancer is up (HTTP, new address): http://{dns}", flush=True)
    if cf_changed:
        print("waiting for CloudFront to finish deploying (5-15 min)...", flush=True)
        cloudfront.get_waiter("distribution_deployed").wait(Id=CF_DISTRIBUTION_ID, WaiterConfig={"Delay": 30, "MaxAttempts": 60})
    print(f"\nDONE\n  app (HTTPS, same link as before): https://{distribution['DomainName']}\n  load balancer (HTTP, new address):  http://{dns}")


if __name__ == "__main__":
    main()
