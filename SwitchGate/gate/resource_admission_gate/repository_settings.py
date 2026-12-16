"""Extract source settings without executing repository Python or loading weights.

This is a deliberately small reader for the ETRI repository's checked-in Python,
simple YAML, and Markdown. It records source defaults, not installed dependency
versions, verified checkpoint dimensions, measured performance, or hardware
certification. Unsupported YAML/Python expressions fail instead of executing.
"""

import ast
import hashlib
import math
from pathlib import Path
import re


class _Source:
    def __init__(self, root, relative):
        self.path = root / relative
        resolved = self.path.resolve()
        if root != resolved and root not in resolved.parents:
            raise ValueError("source path leaves repository root: " + relative)
        data = self.path.read_bytes()
        if len(data) > 2 * 1024 * 1024:
            raise ValueError("source file exceeds 2 MiB: " + relative)
        self.relative = relative
        self.text = data.decode("utf-8-sig")
        self.lines = self.text.splitlines()
        self.sha256 = hashlib.sha256(data).hexdigest()
        self.tree = ast.parse(self.text, filename=relative) if relative.endswith(".py") else None

    def evidence(self, line=1, kind="code"):
        return {"path": self.relative, "line": line, "kind": kind,
                "sha256": self.sha256}

    def line_containing(self, text):
        return next((index for index, line in enumerate(self.lines, 1) if text in line), 1)


def _value(node, arguments=None):
    """Evaluate only bounded numeric/container literals and known source syntax."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (str, int, float, bool, type(None))):
            return node.value
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_value(item, arguments) for item in node.elts]
    if isinstance(node, ast.Dict):
        return {_value(key, arguments): _value(value, arguments)
                for key, value in zip(node.keys, node.values)}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        result = _value(node.operand, arguments)
        return result if isinstance(node.op, ast.UAdd) else -result
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        if node.value.id in ("np", "numpy", "math") and node.attr == "pi":
            return math.pi
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        left, right = _value(node.left, arguments), _value(node.right, arguments)
        if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
            raise ValueError("only numeric arithmetic is supported")
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        return left / right
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if (isinstance(node.func.value, ast.Name) and node.func.value.id in ("np", "numpy")
                and node.func.attr == "array" and len(node.args) == 1 and not node.keywords):
            return _value(node.args[0], arguments)
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        if node.value.id == "args" and arguments is not None:
            return arguments.get(_value(node.slice, arguments))
    raise ValueError("unsupported source expression: " + type(node).__name__)


def _assignment(source, name, function=None):
    scopes = [source.tree] if function is None else [node for node in ast.walk(source.tree)
                                                   if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                                                   and node.name == function]
    for scope in scopes:
        for node in ast.walk(scope):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if ((isinstance(target, ast.Name) and target.id == name)
                            or (isinstance(target, ast.Attribute) and target.attr == name)):
                        return node.value, node.lineno
    raise ValueError("missing source assignment {} in {}".format(name, source.relative))


def _commentless(text):
    quote = None
    escaped = False
    for index, char in enumerate(text):
        if char == "\\" and quote:
            escaped = not escaped
            continue
        if char in ("'", '"') and not escaped:
            quote = None if quote == char else char if quote is None else quote
        if char == "#" and quote is None:
            return text[:index]
        escaped = False
    return text


def _yaml_scalar(value):
    if not value:
        return {}
    if value.startswith(("!", "&", "*", "|", ">")):
        raise ValueError("YAML tags, aliases, and multiline scalars are unsupported")
    if value.lower() in ("true", "false", "null", "none"):
        return {"true": True, "false": False, "null": None, "none": None}[value.lower()]
    if value[0] in "[{'\"" or re.fullmatch(r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?", value):
        return ast.literal_eval(value)
    return value


def _simple_yaml(source):
    """Read only the checked-in mapping/scalar/list syntax; never use YAML tags."""
    result, evidence = {}, {}
    stack = [(-1, result, "")]
    index = 0
    while index < len(source.lines):
        raw, first_line = source.lines[index], index + 1
        index += 1
        content = _commentless(raw).rstrip()
        if not content.strip():
            continue
        if "\t" in content[:len(content) - len(content.lstrip())]:
            raise ValueError("YAML tab indentation is unsupported")
        match = re.match(r"^( *)([A-Za-z_][A-Za-z_0-9]*):(?:\s*(.*))?$", content)
        if not match:
            # Hydra 'defaults: - /...' is irrelevant to the source setting maps.
            if content.lstrip().startswith("- "):
                continue
            raise ValueError("unsupported YAML at {}:{}".format(source.relative, first_line))
        indent, key, value = len(match[1]), match[2], match[3].strip()
        while value.startswith("[") and value.count("[") > value.count("]"):
            if index >= len(source.lines):
                raise ValueError("unterminated YAML list")
            value += " " + _commentless(source.lines[index]).strip()
            index += 1
        while stack[-1][0] >= indent:
            stack.pop()
        parent, prefix = stack[-1][1], stack[-1][2]
        path = prefix + "." + key if prefix else key
        if key in parent:
            raise ValueError("duplicate YAML mapping key: " + path)
        parent[key] = _yaml_scalar(value)
        evidence[path] = source.evidence(first_line, "configuration")
        if value == "":
            stack.append((indent, parent[key], path))
    return result, evidence


def _markdown_rows(source):
    rows = []
    for number, line in enumerate(source.lines, 1):
        if line.startswith("|"):
            columns = [item.replace("**", "").strip() for item in line.strip("|").split("|")]
            if len(columns) >= 2 and not set(columns[0]) <= {"-", ":", " "}:
                rows.append((columns[0], columns[1], number))
    return rows


def _dependencies(source):
    wanted = {"torch", "torchaudio", "torchvision", "numpy", "pin", "pinocchio", "nlopt", "isaacsim", "curobo", "nvidia_curobo"}
    values = {}
    for number, line in enumerate(source.lines, 1):
        line = _commentless(line).strip()
        match = re.match(r"([A-Za-z0-9_-]+)(.*)$", line)
        if match and match[1].replace("-", "_").lower() in wanted:
            values[match[1]] = {"requirement": line, "specifier": match[2] or None,
                                 "provenance": source.evidence(number, "dependency_declaration")}
    return values


def extract_repository_settings(repo_root):
    """Return JSON-safe settings and evidence from an unpacked ETRI repository.

    ``repo_root`` must be the directory containing teleop/, act-plus-plus/,
    config/topic.yaml, and ckpt/README.md. No source modules are imported and no
    pickle/checkpoint contents are read. Values are declared defaults, unless a
    field explicitly says it is a historical claim from the documentation.
    """
    root = Path(repo_root).resolve()
    provenance, sources = {}, {}

    def read(relative):
        source = _Source(root, relative)
        sources[relative] = {"sha256": source.sha256, "size_bytes": source.path.stat().st_size}
        return source

    topics_source = read("config/topic.yaml")
    topics, topic_evidence = _simple_yaml(topics_source)
    config_source = read("teleop/cfg/config.yaml")
    teleop_cfg, config_evidence = _simple_yaml(config_source)
    topics = {mode: topics[mode] for mode in ("sim", "real")}
    for mode, values in topics.items():
        if not isinstance(values.get("action_names"), list):
            raise ValueError("topic action_names must be a list")
        values["action_joint_count"] = len(values["action_names"])
    provenance.update({"topics." + key: value for key, value in topic_evidence.items()})

    teleoperation = read("teleop/teleoperation.py")
    solver_imports = [node for node in ast.walk(teleoperation.tree) if isinstance(node, ast.ImportFrom)
                      and any(alias.name == "KinovaGen3DualArmIK" for alias in node.names)]
    if len(solver_imports) != 1:
        raise ValueError("expected exactly one selected KinovaGen3DualArmIK source import")
    selected = solver_imports[0]
    relative_solver = selected.module.replace(".", "/") + ".py"
    solver = read(relative_solver)
    parameters = {}
    for name in ("eps", "IT_MAX", "DT", "damp"):
        node, line = _assignment(solver, name, "inverse_kinematics_solver")
        parameters[name] = _value(node)
        provenance["ik.parameters." + name] = solver.evidence(line)
    bounds = {}
    for name, output in (("joint_min", "joint_lower_limits_rad"), ("joint_max", "joint_upper_limits_rad")):
        node, line = _assignment(solver, name, "inverse_kinematics_solver")
        bounds[output] = _value(node)
        provenance["ik." + output] = solver.evidence(line)
    urdf_node, urdf_line = _assignment(teleoperation, "urdf_path", "__init__")
    urdf_reference = _value(urdf_node)
    ik = {"implementation": "pinocchio_damped_least_squares_nullspace",
          "selected_solver_module": selected.module,
          "selected_solver_file": relative_solver, "parameters": parameters, **bounds,
          "model_urdf_reference": urdf_reference,
          "model_urdf_path": str((root / "teleop" / urdf_reference).resolve()),
          "bounds_kind": "active_teleoperation_software_clipping_not_hardware_certification",
          "gpu_planner_in_selected_path": False}
    provenance["ik.selected_solver_module"] = teleoperation.evidence(selected.lineno)
    provenance["ik.model_urdf_reference"] = teleoperation.evidence(urdf_line)
    for name, output in (("robot_arm_len", "robot_arm_length_m"), ("human_arm_len", "human_arm_length_m")):
        node, line = _assignment(teleoperation, name, "__init__")
        ik[output] = _value(node)
        provenance["ik." + output] = teleoperation.evidence(line)
    ik["vr_position_scale"] = ik["robot_arm_length_m"] / ik["human_arm_length_m"]
    for node in ast.walk(teleoperation.tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "KinovaGen3DualArmIK":
            for keyword in node.keywords:
                if keyword.arg in ("shoulder_offset", "neck_offset"):
                    ik[keyword.arg + "_m"] = _value(keyword.value)
                    provenance["ik." + keyword.arg + "_m"] = teleoperation.evidence(node.lineno)

    control = {"teleop": {"rate_hz": teleop_cfg["dataset"]["rate"],
                           **teleop_cfg["control"],
                           "frequency_kind": "configured_loop_target_not_measured_rate"}, "real_arm": {}}
    provenance["control.teleop.rate_hz"] = config_evidence["dataset.rate"]
    for name in ("mode", "p_gain", "d_gain"):
        provenance["control.teleop." + name] = config_evidence["control." + name]
    for side in ("left", "right"):
        relative = "teleop/ros2_pkgs/etri_kinova_pos_sender/etri_kinova_pos_sender/" + side + "_arm_pos_sender.py"
        source = read(relative)
        values = {}
        for name in ("p_gain", "d_gain", "max_velocity", "target_deg_list"):
            node, line = _assignment(source, name, "__init__")
            output = {"max_velocity": "max_velocity_deg_s", "target_deg_list": "initial_target_deg"}.get(name, name)
            values[output] = _value(node)
            provenance["control.real_arm." + side + "." + output] = source.evidence(line)
        timer = next(node for node in ast.walk(source.tree) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Attribute) and node.func.attr == "create_timer")
        values["period_s"] = _value(timer.args[0])
        values["rate_hz"] = 1.0 / values["period_s"]
        values["max_velocity_rad_s"] = math.radians(values["max_velocity_deg_s"])
        values["source_role"] = "real_arm_PD_command_cap_not_complete_planner_dynamics"
        provenance["control.real_arm." + side + ".period_s"] = source.evidence(timer.lineno)
        control["real_arm"][side] = values

    evaluation = read("act-plus-plus/evaluation.py")
    defaults, defaults_evidence = {}, {}
    for node in ast.walk(evaluation.tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument" and node.args and isinstance(node.args[0], ast.Constant)):
            name = str(node.args[0].value).lstrip("-")
            if any(keyword.arg == "action" and isinstance(keyword.value, ast.Constant)
                   and keyword.value.value == "store_true" for keyword in node.keywords):
                defaults[name] = False
            for keyword in node.keywords:
                if keyword.arg == "default":
                    defaults[name] = _value(keyword.value)
                    defaults_evidence[name] = evaluation.evidence(node.lineno, "code_default")
    policy_node, policy_line = _assignment(evaluation, "policy_config", "__init__")
    policy_config = _value(policy_node, defaults)
    runtime = {"state_dim": teleop_cfg["sim"]["qpos_dim"],
               "state_dim_basis": "declared_config_and_50_entry_joint_map_not_checkpoint_verification",
               "action_dim": policy_config["action_dim"], "default_chunk_size": defaults["chunk_size"],
               "policy_config_defaults": policy_config,
               "inference_trigger": "camera_image_callback", "fixed_frequency_timer": False,
               "query_every_eligible_callbacks": defaults["chunk_size"],
               "temporal_aggregation_enabled": policy_config["temporal_agg"]}
    image_callback = next(node for node in ast.walk(evaluation.tree)
                          if isinstance(node, ast.FunctionDef) and node.name == "image_callback")
    branches = [node for node in ast.walk(image_callback) if isinstance(node, ast.If)
                and any(isinstance(item, ast.BinOp) and isinstance(item.op, ast.Mod)
                        for item in ast.walk(node.test))]
    skips = False
    if branches:
        branch = branches[0]
        calls = lambda nodes: {item.func.attr for statement in nodes for item in ast.walk(statement)
                              if isinstance(item, ast.Call) and isinstance(item.func, ast.Attribute)}
        skips = "publish_joint_command" not in calls(branch.body) and "publish_joint_command" in calls(branch.orelse)
        provenance["act.runtime.skips_publish_on_query_callback"] = evaluation.evidence(branch.lineno)
    runtime["skips_publish_on_query_callback"] = skips
    runtime["query_callback_zero_action_not_published"] = skips
    runtime["warnings"] = (["Source query callback computes a chunk but publishes only in the else branch; chunk index zero is skipped."] if skips else [])
    provenance["act.runtime.policy_config_defaults"] = evaluation.evidence(policy_line, "code_default")
    provenance["act.runtime.default_chunk_size"] = defaults_evidence["chunk_size"]
    provenance["act.runtime.state_dim"] = config_evidence["sim.qpos_dim"]
    provenance["act.runtime.inference_trigger"] = evaluation.evidence(image_callback.lineno)

    documentation = read("ckpt/README.md")
    rows = _markdown_rows(documentation)
    def row(label):
        value, line = next((value, line) for key, value, line in rows if key == label)
        return {"value": value, "provenance": documentation.evidence(line, "documented_claim")}
    architecture = {label: row(label) for label in (
        "Backbone", "Main Transformer", "CVAE Encoder", "Hidden / FFN Dim",
        "입력 (Image)", "입력 (State)", "출력 (Action)", "Action Chunk Size", "전체 파라미터", "Checkpoint 크기 (FP32)")}
    historical = {"measured_by_this_workspace": False, "checkpoint_verified": False,
                  "measurement_scope": "documented_ACT_forward_action_chunk_not_motion_planning",
                  "environment": {label: row(label) for label in ("GPU", "CUDA", "PyTorch", "정밀도", "측정 방법")},
                  "metrics": {label: row(label) for label in ("평균", "중앙값", "표준편차", "p90", "p95", "p99", "최대(최악)", "최소")}}
    deps = {"root": _dependencies(read("requirements.txt")),
            "teleop": _dependencies(read("teleop/requirements.txt"))}
    contradictions = []
    for name in sorted(set(deps["root"]) & set(deps["teleop"])):
        if deps["root"][name]["requirement"] != deps["teleop"][name]["requirement"]:
            contradictions.append({"package": name, "root": deps["root"][name]["requirement"],
                                   "teleop": deps["teleop"][name]["requirement"]})
    checkpoint_files = [path for path in (root / "ckpt").rglob("*") if path.is_file()
                        and path.suffix.lower() in (".ckpt", ".pkl", ".pth", ".pt", ".safetensors")]
    return {"schema_version": 1, "source_root": str(root), "source_kind": "unpacked_local_repository",
            "checkpoint_verified": False, "source_code_executed": False,
            "topics": topics, "ik": ik, "control": control,
            "act": {"runtime": runtime, "documented_architecture": architecture,
                    "historical_benchmark": historical},
            "dependencies": {"declared": deps, "contradictions": contradictions,
                             "installed_versions_verified": False,
                             "curobo_version_declared": any("curobo" in name for values in deps.values() for name in values)},
            "checkpoint_inventory": {"present_files": [str(path.relative_to(root)) for path in checkpoint_files],
                                     "contents_loaded": False},
            "sources": sources, "provenance": provenance,
            "warnings": ["Source defaults and documented measurements are not verified checkpoint or hardware limits.",
                         "The selected original teleoperation IK path is CPU Pinocchio; the optional cuRobo backend is a separate integration."]}
