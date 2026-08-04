#!/usr/bin/env python3
"""
CDK APP ENTRY POINT
====================
Chalane ka tarika:
    cd cdk
    pip install -r requirements.txt
    cdk bootstrap        # (sirf pehli baar, account/region ke liye)
    cdk deploy
"""

import aws_cdk as cdk
from hr_assistant_stack import HrAssistantStack

app = cdk.App()

HrAssistantStack(
    app,
    "HrAssistantStack",
    env=cdk.Environment(
        account=app.node.try_get_context("account"),
        region=app.node.try_get_context("region") or "us-east-1",
    ),
)

app.synth()
