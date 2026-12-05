"""Admission policy review: matching, variables, validation and verdict."""

from __future__ import annotations

ERROR = "invalid admission policy"
STAGES = ("parse", "bind", "variables", "evaluate", "decide")
OPERATIONS = ("CREATE", "UPDATE", "DELETE", "CONNECT")
FAILURE = ("Fail", "Ignore")
REASONS = ("Forbidden", "Invalid", "Unauthorized")
ROOTS = ("object", "oldObject", "request", "params")
MAX_OPERATIONS = 4
MAX_RESOURCES = 4
MAX_VARIABLES = 4
MAX_VALIDATIONS = 6
MAX_CONDITIONS = 3
MAX_ANNOTATIONS = 3
MAX_PARAMS = 8
MAX_LABELS = 4
IDENT_CHARS = "abcdefghijklmnopqrstuvwxyz0123456789_"


def _label(value, limit):
    if not isinstance(value, str) or not value.isascii():
        raise ValueError(ERROR)
    if not 1 <= len(value) <= limit:
        raise ValueError(ERROR)
    return value


def _ident(value, limit=24):
    text = _label(value, limit)
    if not text[0].islower() or text[0] not in IDENT_CHARS:
        raise ValueError(ERROR)
    if any(char not in IDENT_CHARS for char in text):
        raise ValueError(ERROR)
    return text


def _list(value, low, high):
    if not isinstance(value, list) or not low <= len(value) <= high:
        raise ValueError(ERROR)
    return value


def _scalar(value):
    if isinstance(value, bool):
        return True
    if isinstance(value, int):
        return True
    if isinstance(value, str):
        return value.isascii() and 1 <= len(value) <= 32
    return False


def _plain_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _truth(value):
    if not isinstance(value, bool):
        raise ValueError(ERROR)
    return value


def _equal(left, right):
    # Equality requires identical types: bool and int never compare equal.
    if type(left) is not type(right):
        return False
    return left == right


def _lookup(path, env):
    node = env
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _eval(node, env):
    op = node["op"]
    if op == "lit":
        return node["value"]
    if op == "var":
        return env["vars"].get(node["name"])
    if op == "field":
        return _lookup(node["path"], env)
    if op == "and":
        for item in node["args"]:
            if not _truth(_eval(item, env)):
                return False
        return True
    if op == "or":
        for item in node["args"]:
            if _truth(_eval(item, env)):
                return True
        return False
    if op == "not":
        return not _truth(_eval(node["arg"], env))
    if op in ("eq", "ne"):
        same = _equal(_eval(node["left"], env), _eval(node["right"], env))
        return same if op == "eq" else not same
    if op in ("lt", "gt"):
        left = _eval(node["left"], env)
        right = _eval(node["right"], env)
        if not _plain_int(left) or not _plain_int(right):
            raise ValueError(ERROR)
        return left < right if op == "lt" else left > right
    if op == "in":
        left = _eval(node["left"], env)
        right = _eval(node["right"], env)
        if not isinstance(right, list):
            raise ValueError(ERROR)
        return any(_equal(left, item) for item in right)
    if op == "contains":
        left = _eval(node["left"], env)
        right = _eval(node["right"], env)
        if isinstance(left, str) and isinstance(right, str):
            return right in left
        if isinstance(left, list):
            return any(_equal(right, item) for item in left)
        raise ValueError(ERROR)
    raise ValueError(ERROR)


def _compile_term(node, allowed):
    if not isinstance(node, dict) or "op" not in node:
        raise ValueError(ERROR)
    op = node["op"]
    if op == "lit":
        if set(node) != {"op", "value"}:
            raise ValueError(ERROR)
        value = node["value"]
        if isinstance(value, list):
            if not 1 <= len(value) <= 6 or not all(_scalar(item) for item in value):
                raise ValueError(ERROR)
            return {"op": "lit", "value": list(value)}
        if not _scalar(value):
            raise ValueError(ERROR)
        return {"op": "lit", "value": value}
    if op == "var":
        if set(node) != {"op", "name"}:
            raise ValueError(ERROR)
        name = node["name"]
        if not isinstance(name, str) or name not in allowed:
            raise ValueError(ERROR)
        return {"op": "var", "name": name}
    if op == "field":
        if set(node) != {"op", "path"}:
            raise ValueError(ERROR)
        path = node["path"]
        if not isinstance(path, str) or not 1 <= len(path) <= 96:
            raise ValueError(ERROR)
        parts = path.split(".")
        if not 1 <= len(parts) <= 5:
            raise ValueError(ERROR)
        if parts[0] not in ROOTS:
            raise ValueError(ERROR)
        for part in parts:
            if not part or not part[0].islower() or any(char not in IDENT_CHARS for char in part):
                raise ValueError(ERROR)
        return {"op": "field", "path": path}
    raise ValueError(ERROR)


def _compile_expr(node, allowed):
    if not isinstance(node, dict) or "op" not in node:
        raise ValueError(ERROR)
    op = node["op"]
    if op in ("and", "or"):
        if set(node) != {"op", "args"}:
            raise ValueError(ERROR)
        args = _list(node["args"], 1, 4)
        return {"op": op, "args": [_compile_expr(item, allowed) for item in args]}
    if op == "not":
        if set(node) != {"op", "arg"}:
            raise ValueError(ERROR)
        return {"op": "not", "arg": _compile_expr(node["arg"], allowed)}
    if op in ("eq", "ne", "lt", "gt", "in", "contains"):
        if set(node) != {"op", "left", "right"}:
            raise ValueError(ERROR)
        return {
            "op": op,
            "left": _compile_term(node["left"], allowed),
            "right": _compile_term(node["right"], allowed),
        }
    if op in ("lit", "var", "field"):
        return _compile_term(node, allowed)
    raise ValueError(ERROR)


def _compile_variables(raw):
    items = _list(raw, 0, MAX_VARIABLES)
    out = []
    seen = []
    for item in items:
        if not isinstance(item, dict) or set(item) != {"name", "expression"}:
            raise ValueError(ERROR)
        name = _ident(item["name"])
        if name in seen or name in ROOTS:
            raise ValueError(ERROR)
        seen.append(name)
        # Only previously declared variables are referenceable.
        out.append({"name": name, "expression": _compile_expr(item["expression"], tuple(seen[:-1]))})
    return out


def _compile_param(raw):
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) != {"kind", "name", "namespace"}:
        raise ValueError(ERROR)
    return {
        "kind": _label(raw["kind"], 32),
        "name": _label(raw["name"], 32),
        "namespace": _label(raw["namespace"], 40),
    }


def _compile_constraints(raw):
    if not isinstance(raw, dict):
        raise ValueError(ERROR)
    if set(raw) != {"operations", "resources", "namespaceSelector"}:
        raise ValueError(ERROR)
    operations = []
    for item in _list(raw["operations"], 1, MAX_OPERATIONS):
        if item not in OPERATIONS or item in operations:
            raise ValueError(ERROR)
        operations.append(item)
    resources = []
    for item in _list(raw["resources"], 1, MAX_RESOURCES):
        if not isinstance(item, dict) or set(item) != {"group", "version", "resource"}:
            raise ValueError(ERROR)
        if item["group"] == "*":
            group = "*"
        else:
            group = _label(item["group"], 40) if item["group"] else ""
        version = _label(item["version"], 16)
        if version == "*":
            raise ValueError(ERROR)
        resource = _label(item["resource"], 40) if item["resource"] != "*" else "*"
        if resource != "*" and (not resource.islower() or "_" in resource):
            raise ValueError(ERROR)
        resources.append({"group": group, "version": version, "resource": resource})
    selector = raw["namespaceSelector"]
    if not isinstance(selector, dict) or set(selector) != {"matchLabels"}:
        raise ValueError(ERROR)
    labels = selector["matchLabels"]
    if not isinstance(labels, dict) or len(labels) > MAX_LABELS:
        raise ValueError(ERROR)
    for key, value in labels.items():
        _label(key, 40)
        _label(value, 32)
    return {"operations": operations, "resources": resources, "labels": dict(labels)}


def _compile_validations(raw, allowed):
    items = _list(raw, 1, MAX_VALIDATIONS)
    out = []
    seen = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError(ERROR)
        if set(item) != {"id", "expression", "message", "reason", "annotations"}:
            raise ValueError(ERROR)
        ident = _label(item["id"], 24)
        if ident in seen:
            raise ValueError(ERROR)
        seen.append(ident)
        if item["reason"] not in REASONS:
            raise ValueError(ERROR)
        annotations = item["annotations"]
        if not isinstance(annotations, dict) or len(annotations) > MAX_ANNOTATIONS:
            raise ValueError(ERROR)
        for key, value in annotations.items():
            _ident(key, 24)
            _label(value, 48)
        out.append(
            {
                "id": ident,
                "expression": _compile_expr(item["expression"], allowed),
                "message": _label(item["message"], 96),
                "reason": item["reason"],
                "annotations": dict(annotations),
            }
        )
    return out


def profile():
    """Report the admission vocabulary and the policy budgets."""
    return {
        "stages": list(STAGES),
        "operations": list(OPERATIONS),
        "failure": list(FAILURE),
        "reasons": list(REASONS),
        "props": ["paramKind", "matchConditions", "matchConstraints", "variables", "validations"],
        "roots": list(ROOTS),
        "max_validations": MAX_VALIDATIONS,
        "max_variables": MAX_VARIABLES,
    }


def compile_policy(document):
    """Validate one policy document and compile every expression."""
    if not isinstance(document, dict) or set(document) != {"policy"}:
        raise ValueError(ERROR)
    raw = document["policy"]
    fields = {
        "name",
        "failurePolicy",
        "matchConstraints",
        "matchConditions",
        "variables",
        "validations",
        "param",
    }
    if not isinstance(raw, dict) or set(raw) != fields:
        raise ValueError(ERROR)
    name = _label(raw["name"], 40)
    if raw["failurePolicy"] not in FAILURE:
        raise ValueError(ERROR)
    constraints = _compile_constraints(raw["matchConstraints"])
    variables = _compile_variables(raw["variables"])
    names = tuple(item["name"] for item in variables)
    conditions = [_compile_expr(item, names) for item in _list(raw["matchConditions"], 0, MAX_CONDITIONS)]
    validations = _compile_validations(raw["validations"], names)
    param = _compile_param(raw["param"])
    return {
        "state": "compiled",
        "stage": "parse",
        "stages": list(STAGES[:1]),
        "name": name,
        "failurePolicy": raw["failurePolicy"],
        "constraints": constraints,
        "conditions": conditions,
        "variables": variables,
        "validations": validations,
        "param": param,
    }


def _resource_match(resources, request):
    for row in resources:
        if row["group"] != "*" and row["group"] != request["group"]:
            continue
        if row["version"] != request["version"]:
            continue
        if row["resource"] != "*" and row["resource"] != request["resource"]:
            continue
        return True
    return False


def _normalize_request(raw):
    if not isinstance(raw, dict):
        raise ValueError(ERROR)
    fields = {
        "operation",
        "group",
        "version",
        "resource",
        "namespace",
        "name",
        "object",
        "oldObject",
        "userInfo",
        "namespaceLabels",
    }
    if set(raw) != fields:
        raise ValueError(ERROR)
    if raw["operation"] not in OPERATIONS:
        raise ValueError(ERROR)
    if not isinstance(raw["object"], dict):
        raise ValueError(ERROR)
    if raw["oldObject"] is not None and not isinstance(raw["oldObject"], dict):
        raise ValueError(ERROR)
    user = raw["userInfo"]
    if not isinstance(user, dict) or set(user) != {"username", "groups"}:
        raise ValueError(ERROR)
    _label(user["username"], 64)
    for item in _list(user["groups"], 0, 8):
        _label(item, 64)
    labels = raw["namespaceLabels"]
    if not isinstance(labels, dict) or len(labels) > MAX_LABELS:
        raise ValueError(ERROR)
    for key, value in labels.items():
        _label(key, 40)
        _label(value, 32)
    return {
        "operation": raw["operation"],
        "group": _label(raw["group"], 40) if raw["group"] else "",
        "version": _label(raw["version"], 16),
        "resource": _label(raw["resource"], 40),
        "namespace": _label(raw["namespace"], 40) if raw["namespace"] else "",
        "name": _label(raw["name"], 64),
        "object": raw["object"],
        "oldObject": raw["oldObject"],
        "userInfo": {"username": user["username"], "groups": list(user["groups"])},
        "namespaceLabels": dict(labels),
    }


def _skipped(stage, reason, variables=None):
    return {
        "state": "skipped",
        "stage": stage,
        "reason": reason,
        "stages": list(STAGES[: STAGES.index(stage) + 1]),
        "allowed": True,
        "message": "",
        "annotations": {},
        "violations": [],
        "warnings": [],
        "variables": dict(variables or {}),
    }


def match_request(compiled, request):
    """Match the request operation, resource and namespace labels."""
    if compiled.get("state") != "compiled":
        return compiled
    request = _normalize_request(request)
    constraints = compiled["constraints"]
    if request["operation"] not in constraints["operations"]:
        return _skipped("bind", "operation")
    if not _resource_match(constraints["resources"], request):
        return _skipped("bind", "resource")
    labels = request["namespaceLabels"]
    for key, value in constraints["labels"].items():
        if labels.get(key) != value:
            return _skipped("bind", "namespace")
    state = dict(compiled)
    state["state"] = "bound"
    state["stage"] = "bind"
    state["stages"] = list(STAGES[:2])
    state["matched"] = True
    state["request"] = request
    state["namespace"] = request["namespace"]
    return state


def _resolve_params(bound, params):
    spec = bound["param"]
    if spec is None:
        if params not in (None, {}):
            raise ValueError(ERROR)
        return {}
    if not isinstance(params, dict) or set(params) != {"kind", "name", "namespace", "data"}:
        raise ValueError(ERROR)
    if (
        params["kind"] != spec["kind"]
        or params["name"] != spec["name"]
        or params["namespace"] != spec["namespace"]
    ):
        raise ValueError(ERROR)
    data = params["data"]
    if not isinstance(data, dict) or len(data) > MAX_PARAMS:
        raise ValueError(ERROR)
    clean = {}
    for key, value in data.items():
        _ident(key, 24)
        if not _scalar(value):
            raise ValueError(ERROR)
        clean[key] = value
    return clean


def _root_env(request, data):
    return {
        "object": request["object"],
        "oldObject": request["oldObject"],
        "request": request,
        "params": data,
        "vars": {},
    }


def _check_value(value):
    if value is None:
        raise ValueError(ERROR)
    if isinstance(value, list):
        if not 1 <= len(value) <= 6 or not all(_scalar(item) for item in value):
            raise ValueError(ERROR)
        return list(value)
    if not _scalar(value):
        raise ValueError(ERROR)
    return value


def bind_params(bound, params):
    """Resolve the parameter object and expand variables in declaration order."""
    if bound.get("state") != "bound":
        return bound
    data = _resolve_params(bound, params)
    env = _root_env(bound["request"], data)
    values = {}
    env["vars"] = values
    for item in bound["variables"]:
        values[item["name"]] = _check_value(_eval(item["expression"], env))
    state = dict(bound)
    state["state"] = "prepared"
    state["stage"] = "variables"
    state["stages"] = list(STAGES[:3])
    state["params"] = dict(data)
    state["variables"] = dict(values)
    return state


def evaluate_rules(prepared, request):
    """Evaluate match conditions and validation expressions in order."""
    if prepared.get("state") != "prepared":
        return prepared
    env = _root_env(prepared["request"], prepared["params"])
    env["vars"] = dict(prepared["variables"])
    forgiving = prepared["failurePolicy"] == "Ignore"
    # Every match condition must be true; an empty list vacuously passes.
    for condition in prepared["conditions"]:
        try:
            matched = _truth(_eval(condition, env))
        except ValueError:
            if forgiving:
                matched = False
            else:
                raise ValueError(ERROR)
        if not matched:
            return _skipped("evaluate", "conditions", prepared["variables"])
    violations = []
    warnings = []
    for item in prepared["validations"]:
        try:
            passed = _truth(_eval(item["expression"], env))
        except ValueError:
            if forgiving:
                warnings.append({"id": item["id"], "reason": "expression_error"})
                continue
            raise ValueError(ERROR)
        if not passed:
            violations.append(
                {
                    "id": item["id"],
                    "reason": item["reason"],
                    "message": item["message"],
                    "annotations": dict(item["annotations"]),
                }
            )
    state = dict(prepared)
    state["state"] = "evaluated"
    state["stage"] = "evaluate"
    state["stages"] = list(STAGES[:4])
    state["violations"] = violations
    state["warnings"] = warnings
    return state


def decide_verdict(evaluated):
    """Aggregate annotations and turn the violation list into a verdict."""
    if evaluated.get("state") != "evaluated":
        return evaluated
    violations = evaluated["violations"]
    annotations = {}
    # Merge annotations of every violation in declaration order; the same key
    # carrying different values is a conflict and rejects the whole request.
    for item in violations:
        for key, value in item["annotations"].items():
            if key in annotations and annotations[key] != value:
                raise ValueError(ERROR)
            annotations.setdefault(key, value)
    state = dict(evaluated)
    state["state"] = "decided"
    state["stage"] = "decide"
    state["stages"] = list(STAGES)
    state["allowed"] = not violations
    state["annotations"] = annotations
    state["reason"] = violations[0]["reason"] if violations else ""
    state["message"] = violations[0]["message"] if violations else ""
    return state


def _reject(stage, reason):
    return {
        "state": "rejected",
        "stage": stage,
        "reason": reason,
        "stages": list(STAGES[: STAGES.index(stage) + 1]),
        "allowed": False,
        "message": "",
        "annotations": {},
        "violations": [],
        "warnings": [],
        "variables": {},
    }


def run_admission(policy, params, request):
    """Drive parse, bind, variables, evaluate and decide over one request."""
    try:
        compiled = compile_policy(policy)
    except ValueError:
        return _reject("parse", "malformed_policy")
    try:
        bound = match_request(compiled, request)
    except ValueError:
        return _reject("bind", "request_mismatch")
    if bound["state"] == "skipped":
        return bound
    try:
        prepared = bind_params(bound, params)
    except ValueError:
        return _reject("variables", "params_missing")
    try:
        evaluated = evaluate_rules(prepared, request)
    except ValueError:
        return _reject("evaluate", "expression_error")
    if evaluated["state"] == "skipped":
        return evaluated
    try:
        decided = decide_verdict(evaluated)
    except ValueError:
        return _reject("decide", "annotation_conflict")
    return {
        "state": "admitted" if decided["allowed"] else "denied",
        "stage": "decide",
        "reason": decided["reason"],
        "stages": list(STAGES),
        "allowed": decided["allowed"],
        "message": decided["message"],
        "annotations": dict(decided["annotations"]),
        "violations": [item["id"] for item in decided["violations"]],
        "warnings": [item["id"] for item in decided["warnings"]],
        "variables": dict(decided["variables"]),
    }
