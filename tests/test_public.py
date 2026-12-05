"""Public acceptance tests for admission policy review."""

from __future__ import annotations

import pytest

from admission import (
    STAGES,
    bind_params,
    compile_policy,
    decide_verdict,
    evaluate_rules,
    match_request,
    profile,
    run_admission,
)

TIER = {"op": "eq", "left": {"op": "field", "path": "object.metadata.labels.tier"}, "right": {"op": "lit", "value": "prod"}}
REPLICAS = {"op": "eq", "left": {"op": "field", "path": "object.spec.replicas"}, "right": {"op": "lit", "value": True}}


def validation(ident="v1", expression=None, message="denied", reason="Invalid", annotations=None):
    return {
        "id": ident,
        "expression": TIER if expression is None else expression,
        "message": message,
        "reason": reason,
        "annotations": {} if annotations is None else annotations,
    }


def policy(
    operations=("CREATE", "UPDATE"),
    resources=None,
    labels=None,
    conditions=None,
    variables=None,
    validations=None,
    failure="Fail",
    param=None,
):
    return {
        "policy": {
            "name": "require-tier",
            "failurePolicy": failure,
            "matchConstraints": {
                "operations": list(operations),
                "resources": resources
                or [{"group": "apps", "version": "v1", "resource": "deployments"}],
                "namespaceSelector": {"matchLabels": {"tier": "prod"} if labels is None else labels},
            },
            "matchConditions": list(conditions or []),
            "variables": list(variables or []),
            "validations": [validation()] if validations is None else validations,
            "param": param,
        }
    }


def request(
    operation="CREATE",
    group="apps",
    resource="deployments",
    namespace="prod",
    labels=None,
    replicas=1,
    tier="prod",
):
    return {
        "operation": operation,
        "group": group,
        "version": "v1",
        "resource": resource,
        "namespace": namespace,
        "name": "web",
        "object": {"metadata": {"labels": {"tier": tier}}, "spec": {"replicas": replicas}},
        "oldObject": None,
        "userInfo": {"username": "alice", "groups": ["dev"]},
        "namespaceLabels": {"tier": "prod"} if labels is None else labels,
    }


PARAMS = {"kind": "ConfigMap", "name": "limits", "namespace": "prod", "data": {"ceiling": 3}}


def test_profile_and_policy_compilation():
    front = profile()
    assert front["stages"] == list(STAGES)
    assert front["operations"] == ["CREATE", "UPDATE", "DELETE", "CONNECT"]
    assert front["max_validations"] == 6 and front["max_variables"] == 4
    assert front["roots"] == ["object", "oldObject", "request", "params"]
    assert compile_policy(policy())["state"] == "compiled"

    with pytest.raises(ValueError):
        compile_policy(policy(variables=[{"name": "object", "expression": {"op": "lit", "value": 1}}]))

    with pytest.raises(ValueError):
        compile_policy(policy(conditions=[{"op": "regex", "left": {"op": "lit", "value": "a"}}]))

    with pytest.raises(ValueError):
        compile_policy(policy(validations=[]))


def test_binding_variables_and_params():
    bound = match_request(compile_policy(policy()), request())
    assert bound["state"] == "bound" and bound["matched"] is True
    assert bound["stages"] == list(STAGES[:2])

    with pytest.raises(ValueError):
        match_request(compile_policy(policy()), request(operation="create"))

    wild = policy(resources=[{"group": "*", "version": "v1", "resource": "*"}])
    assert match_request(compile_policy(wild), request(group="custom.io"))["state"] == "bound"

    other = match_request(compile_policy(policy()), request(labels={"tier": "dev"}))
    assert other["state"] == "skipped" and other["reason"] == "namespace"

    forward = policy(
        variables=[
            {"name": "alpha", "expression": {"op": "eq", "left": {"op": "field", "path": "object.spec.replicas"}, "right": {"op": "lit", "value": 2}}},
            {"name": "zulu", "expression": {"op": "lit", "value": 1}},
        ]
    )
    assert bind_params(match_request(compile_policy(forward), request()), None)["state"] == "prepared"

    late = policy(
        variables=[
            {"name": "alpha", "expression": {"op": "var", "name": "zulu"}},
            {"name": "zulu", "expression": {"op": "lit", "value": 1}},
        ]
    )
    with pytest.raises(ValueError):
        compile_policy(late)

    with pytest.raises(ValueError):
        compile_policy(policy(variables=[{"name": "alpha", "expression": {"op": "var", "name": "alpha"}}]))

    spec = policy(param={"kind": "ConfigMap", "name": "limits", "namespace": "prod"})
    assert bind_params(match_request(compile_policy(spec), request()), PARAMS)["params"] == {"ceiling": 3}
    with pytest.raises(ValueError):
        bind_params(
            match_request(compile_policy(spec), request()),
            {"kind": "ConfigMap", "name": "limits", "namespace": "dev", "data": {"ceiling": 3}},
        )


def test_expression_types_are_strict():
    strict = policy(validations=[validation(expression=REPLICAS)])
    evaluated = evaluate_rules(bind_params(match_request(compile_policy(strict), request(replicas=1)), None), request(replicas=1))
    assert evaluated["state"] == "evaluated"
    assert [item["id"] for item in evaluated["violations"]] == ["v1"]

    integer = policy(
        validations=[
            validation(
                expression={
                    "op": "eq",
                    "left": {"op": "field", "path": "object.spec.replicas"},
                    "right": {"op": "lit", "value": 1},
                }
            )
        ]
    )
    assert evaluate_rules(bind_params(match_request(compile_policy(integer), request(replicas=1)), None), request(replicas=1))["violations"] == []

    inside = policy(
        validations=[
            validation(
                expression={
                    "op": "in",
                    "left": {"op": "field", "path": "object.metadata.labels.tier"},
                    "right": {"op": "lit", "value": ["prod", "staging"]},
                }
            )
        ]
    )
    ok = evaluate_rules(bind_params(match_request(compile_policy(inside), request()), None), request())
    assert ok["violations"] == []

    wrong = policy(
        validations=[
            validation(
                expression={
                    "op": "in",
                    "left": {"op": "field", "path": "object.metadata.labels.tier"},
                    "right": {"op": "lit", "value": "production"},
                }
            )
        ]
    )
    with pytest.raises(ValueError):
        evaluate_rules(bind_params(match_request(compile_policy(wrong), request()), None), request())

    replaced = policy(validations=[validation(expression={"op": "var", "name": "absent"})])
    with pytest.raises(ValueError):
        compile_policy(replaced)


def test_conditions_and_failure_policy():
    twin = policy(
        conditions=[
            {"op": "eq", "left": {"op": "field", "path": "object.spec.replicas"}, "right": {"op": "lit", "value": 1}},
            {"op": "eq", "left": {"op": "field", "path": "request.name"}, "right": {"op": "lit", "value": "other"}},
        ]
    )
    skipped = evaluate_rules(bind_params(match_request(compile_policy(twin), request()), None), request())
    assert skipped["state"] == "skipped" and skipped["stages"] == list(STAGES[:4])

    broken = policy(
        validations=[
            validation(
                expression={
                    "op": "lt",
                    "left": {"op": "field", "path": "object.metadata.labels.tier"},
                    "right": {"op": "lit", "value": 3},
                }
            )
        ]
    )
    with pytest.raises(ValueError):
        evaluate_rules(bind_params(match_request(compile_policy(broken), request()), None), request())

    forgiving = policy(
        failure="Ignore",
        validations=[
            validation(
                expression={
                    "op": "lt",
                    "left": {"op": "field", "path": "object.metadata.labels.tier"},
                    "right": {"op": "lit", "value": 3},
                }
            )
        ],
    )
    out = evaluate_rules(bind_params(match_request(compile_policy(forgiving), request()), None), request())
    assert out["state"] == "evaluated" and out["violations"] == []
    assert out["warnings"] == [{"id": "v1", "reason": "expression_error"}]


def test_annotation_aggregation_and_verdict():
    two = policy(
        validations=[
            validation("v1", message="first", annotations={"check": "tier"}),
            validation("v2", message="second", annotations={"owner": "platform"}),
        ]
    )
    out = run_admission(two, None, request(tier="dev"))
    assert out["state"] == "denied" and out["stages"] == list(STAGES)
    assert out["violations"] == ["v1", "v2"]
    assert out["annotations"] == {"check": "tier", "owner": "platform"}
    assert out["reason"] == "Invalid" and out["message"] == "first"

    clean = run_admission(policy(), None, request())
    assert clean["state"] == "admitted" and clean["annotations"] == {} and clean["reason"] == ""

    clash = policy(
        validations=[
            validation("v1", annotations={"check": "a"}),
            validation("v2", annotations={"check": "b"}),
        ]
    )
    denied = run_admission(clash, None, request(tier="dev"))
    assert denied["state"] == "rejected" and denied["stage"] == "decide"
    assert denied["stages"] == list(STAGES) and denied["annotations"] == {}
