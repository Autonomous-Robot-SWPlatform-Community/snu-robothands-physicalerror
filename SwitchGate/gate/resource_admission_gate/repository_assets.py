"""Read-only provenance audit of an extracted ETRI source repository.

Source modules, launch scripts, checkpoints, and pickles are never imported or
executed. Paths in the result distinguish workspace-relative artifact paths
from paths relative to the extracted repository. Binary USD metadata requires
a separate USD-capable inspection; a USDC header is not a geometry export.
"""

import ast
from collections import Counter, defaultdict
import hashlib
import math
import os
from pathlib import Path
import re
import xml.etree.ElementTree as ET


SOURCE_FILES = {
    'README.md': 'repository_overview',
    'ckpt/README.md': 'checkpoint_documentation',
    'launch.sh': 'application_launcher',
    'config.yaml': 'root_configuration',
    'config/topic.yaml': 'topic_and_named_joint_mapping',
    'teleop/cfg/config.yaml': 'teleoperation_dimensions_and_control_configuration',
    'teleop/cfg/allegro_hand.yml': 'hand_retargeting_configuration',
    'teleop/teleoperation.py': 'teleoperation_state_and_ik_integration',
    'teleop/teleop_ros.py': 'teleoperation_command_adapter',
    'act-plus-plus/evaluation.py': 'act_inference_implementation',
    'act-plus-plus/benchmark_inference.py': 'act_benchmark_implementation',
    'act-plus-plus/policy.py': 'act_policy_definition',
    'act-plus-plus/detr/models/detr_vae.py': 'act_vae_model',
    'act-plus-plus/detr/models/transformer.py': 'act_transformer_model',
    'act-plus-plus/detr/models/backbone.py': 'act_image_backbone',
    'act-plus-plus/detr/models/position_encoding.py': 'act_position_encoding',
    'run_etri_dualarm_robot.sh': 'hardware_launch_script_not_executed',
    'run_all_msg_converter.sh': 'command_converter_launcher_not_executed',
    'teleop/assets/isaacsim/usd/open_usd.py': 'isaac_scene_loader_not_executed',
    'teleop/etri_arm_retargeting/kinova_arm_ik_solver/kinova_gen3_dual_arm_ik.py': 'active_pinocchio_ik',
    'teleop/etri_arm_retargeting/kinova_arm_ik_solver/etri_dualarm_prototype_description/urdf/kinova_gen3_7dof/singlearm_ik.urdf': 'active_ik_single_arm_model',
    'teleop/etri_arm_retargeting/kinova_arm_ik_solver/etri_dualarm_prototype_description/config/joint_limits.yaml': 'prototype_joint_limit_configuration',
    'teleop/etri_arm_retargeting/etri/arms/gen3/7dof/config/joint_limits.yaml': 'generic_kinova_gen3_joint_limits',
    'teleop/ros2_pkgs/etri_kinova_pos_sender/etri_kinova_pos_sender/left_arm_pos_sender.py': 'left_arm_pd_velocity_clamp',
    'teleop/ros2_pkgs/etri_kinova_pos_sender/etri_kinova_pos_sender/right_arm_pos_sender.py': 'right_arm_pd_velocity_clamp',
}

_SOURCE_SIZE_LIMIT = 64 * 1024 * 1024
_IGNORED_DIRECTORIES = {'.git', '.venv', 'venv', 'node_modules', '__pycache__', '.pytest_cache'}


def discover_repository_root(path):
    """Accept the inner repository or up to three extracted wrapper folders."""
    initial = Path(path).expanduser().resolve()
    if not initial.is_dir():
        raise ValueError('repository path must be a directory')
    candidates = [initial]
    for _ in range(4):
        matches = [candidate for candidate in candidates
                   if (candidate / 'README.md').is_file() and (candidate / 'ckpt').is_dir()
                   and (candidate / 'teleop').is_dir()]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError('multiple extracted repositories found; choose the inner repository explicitly')
        following = []
        for candidate in candidates:
            directories = sorted((child for child in candidate.iterdir()
                                  if child.is_dir() and not child.is_symlink()
                                  and child.name not in _IGNORED_DIRECTORIES), key=lambda child: child.name)
            if len(directories) > 64:
                raise ValueError('repository discovery exceeds its directory bound')
            following.extend(directories)
        candidates = following
    raise ValueError('no extracted repository with README.md, ckpt/, and teleop/ found')


def _workspace_path(path):
    # The caller's workspace root is its working directory. No absolute user
    # home is baked into generated metadata or portable profile references.
    return Path(os.path.relpath(str(Path(path).resolve()), str(Path.cwd().resolve()))).as_posix()


def _sha256(path):
    if path.stat().st_size > _SOURCE_SIZE_LIMIT:
        raise ValueError('source asset exceeds the 64 MiB audit hashing limit: ' + path.name)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _record(path, repository, role=None):
    record = {'repository_relative_path': path.relative_to(repository).as_posix(),
              'workspace_relative_path': _workspace_path(path),
              'size_bytes': path.stat().st_size, 'sha256': _sha256(path)}
    if role:
        record['role'] = role
    return record


def _text(path):
    if not path.is_file():
        return ''
    if path.stat().st_size > 2 * 1024 * 1024:
        raise ValueError('source text exceeds the 2 MiB parsing limit: ' + path.name)
    return path.read_text(encoding='utf-8-sig')


def _inventory(repository):
    paths = []
    for directory, subdirectories, filenames in os.walk(repository, followlinks=False):
        subdirectories[:] = sorted(name for name in subdirectories
                                   if name not in _IGNORED_DIRECTORIES
                                   and not (Path(directory) / name).is_symlink())
        for name in sorted(filenames):
            path = Path(directory) / name
            if not path.is_symlink():
                paths.append(path)
                if len(paths) > 100000:
                    raise ValueError('repository exceeds the 100000-file audit bound')
    return paths


def _urdf_summary(path):
    if path.stat().st_size > 10 * 1024 * 1024:
        raise ValueError('URDF exceeds its 10 MiB audit parsing limit')
    document = ET.parse(path).getroot()
    joints = document.findall('joint')
    return {'robot_name': document.get('name'), 'link_count': len(document.findall('link')),
            'joint_count': len(joints),
            'movable_joint_count': sum(joint.get('type') != 'fixed' for joint in joints),
            'joint_type_counts': dict(Counter(joint.get('type') for joint in joints))}


def _yaml_lists(text):
    """Read only plain named lists used by the source Kinova limit YAMLs."""
    result, current = {}, None
    for line in text.splitlines():
        heading = re.fullmatch(r'([A-Za-z_][A-Za-z_0-9]*):\s*(?:#.*)?', line)
        if heading:
            current = heading.group(1)
            result[current] = []
            continue
        item = re.fullmatch(r'\s+-\s+([^#]+?)(?:\s+#.*)?', line)
        if item and current:
            value = item.group(1).strip()
            try:
                numeric = float(value)
                if not math.isfinite(numeric):
                    raise ValueError('nonfinite source YAML list item')
                value = numeric
            except ValueError:
                pass
            result[current].append(value)
    return result


def _source_numeric(node):
    """Fold only literal arithmetic and np.pi; this never evaluates Python."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) \
            and node.value.id in ('np', 'numpy', 'math') and node.attr == 'pi':
        return math.pi
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _source_numeric(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        a, b = _source_numeric(node.left), _source_numeric(node.right)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        return a / b
    raise ValueError('source expression is not literal numeric arithmetic')


def _ik_bounds(text):
    if not text:
        return {}
    tree, result = ast.parse(text), {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if not isinstance(target, ast.Name) or target.id not in ('joint_min', 'joint_max'):
                continue
            value = node.value
            if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) \
                    and isinstance(value.func.value, ast.Name) and value.func.value.id == 'np' \
                    and value.func.attr == 'array' and len(value.args) == 1:
                value = value.args[0]
            if isinstance(value, (ast.List, ast.Tuple)):
                try:
                    result[target.id] = [_source_numeric(item) for item in value.elts]
                except (ValueError, ZeroDivisionError):
                    pass
    return result


def audit_repository(repository_path, reference_urdf_path):
    """Return source facts without executing source code or reading weights.

    Relative artifact paths use the caller's current working directory as the
    workspace root. Repository-relative paths remain separately named.
    """
    repository = discover_repository_root(repository_path)
    reference = Path(reference_urdf_path).expanduser().resolve()
    reference_digest = _sha256(reference)
    reference_summary = _urdf_summary(reference)
    reference_summary.update(workspace_relative_path=_workspace_path(reference), sha256=reference_digest)
    files = _inventory(repository)
    by_name = defaultdict(list)
    for path in files:
        by_name[path.name.casefold()].append(path)
    sources, missing_sources = [], []
    for relative, role in SOURCE_FILES.items():
        path = repository / relative
        if path.is_file():
            sources.append(_record(path, repository, role))
        else:
            missing_sources.append(relative)
    urdfs, identical_urdfs = [], []
    urdf_files = [path for path in files if path.suffix.lower() == '.urdf']
    if len(urdf_files) > 256:
        raise ValueError('repository contains more than 256 URDF files')
    for path in urdf_files:
        record = _record(path, repository)
        try:
            record.update(_urdf_summary(path))
        except (ValueError, ET.ParseError) as error:
            record['parse_error'] = str(error)
        urdfs.append(record)
        if record['sha256'] == reference_digest:
            identical_urdfs.append(record['repository_relative_path'])
    mesh_references = sorted({node.get('filename') for node in ET.parse(reference).getroot().findall('.//mesh')
                              if node.get('filename')})
    mapping, basename_matches, sha_matches = [], 0, 0
    for mesh_reference in mesh_references:
        basename = mesh_reference.replace('\\', '/').rsplit('/', 1)[-1]
        candidates = by_name.get(basename.casefold(), [])
        original = reference.parent / mesh_reference
        original_digest = _sha256(original) if original.is_file() else None
        matches = [_record(candidate, repository) for candidate in candidates]
        verified = [item['repository_relative_path'] for item in matches
                    if original_digest is not None and item['sha256'] == original_digest]
        basename_matches += bool(matches)
        sha_matches += bool(verified)
        mapping.append({'reference': mesh_reference, 'basename_candidates': matches,
                        'sha256_verified_repository_matches': verified,
                        'identity_status': ('sha256_verified' if verified else
                                            'basename_candidate_only_reference_file_absent'
                                            if matches and original_digest is None else
                                            'basename_candidates_differ' if matches else 'missing')})
    usd_assets = []
    for path in files:
        if path.suffix.lower() not in ('.usd', '.usda', '.usdc'):
            continue
        record = _record(path, repository)
        with path.open('rb') as stream:
            header = stream.read(16)
        record['format'] = ('binary_usdc' if header.startswith(b'PXR-USDC') else
                            'ascii_usda' if header.startswith(b'#usda') else 'unverified_usd_format')
        record['embedded_kinematics_or_meshes_extracted'] = False
        usd_assets.append(record)
    launcher = _text(repository / 'launch.sh')
    selected = re.search(r'^\s*SCENE_USD=[\"\']\$SCRIPT_DIR/([^\"\']+)[\"\']', launcher, re.MULTILINE)
    scene = selected.group(1) if selected else None
    checkpoint_root = repository / 'ckpt'
    checkpoint_tasks = sorted(child.name for child in checkpoint_root.iterdir()
                              if child.is_dir() and not child.is_symlink() and child.name not in _IGNORED_DIRECTORIES)
    weight_paths = [path for path in files if checkpoint_root in path.parents
                    and path.suffix.lower() in ('.ckpt', '.pt', '.pth', '.safetensors')]
    weights = [{'repository_relative_path': path.relative_to(repository).as_posix(),
                'workspace_relative_path': _workspace_path(path), 'size_bytes': path.stat().st_size,
                'content_read_or_deserialized': False} for path in weight_paths]
    limits = []
    for relative, role in SOURCE_FILES.items():
        if relative.endswith('/joint_limits.yaml') and (repository / relative).is_file():
            limits.append({'repository_relative_path': relative,
                           'settings': _yaml_lists(_text(repository / relative)),
                           'scope': 'repository_software_configuration_not_hardware_verified'})
    pd_clamps = []
    for relative, role in SOURCE_FILES.items():
        if 'pd_velocity_clamp' not in role:
            continue
        text = _text(repository / relative)
        clamp = re.search(r'self\.max_velocity\s*=\s*([0-9.]+)\s*#\s*deg/s', text)
        if clamp:
            degrees = float(clamp.group(1))
            pd_clamps.append({'repository_relative_path': relative,
                              'max_velocity_deg_s': degrees, 'max_velocity_rad_s': math.radians(degrees),
                              'scope': 'source_pd_command_clamp_not_hardware_limit'})
    ik_path = 'teleop/etri_arm_retargeting/kinova_arm_ik_solver/kinova_gen3_dual_arm_ik.py'
    return {
        'schema_version': 1,
        'remote_reference_status': 'local_extracted_repository_inspected',
        'remote_commit_verified': False,
        'repository_workspace_relative_path': _workspace_path(repository),
        'source_execution_performed': False, 'checkpoint_deserialization_performed': False,
        'source_files': sources, 'missing_relevant_source_files': missing_sources,
        'reference_urdf': reference_summary,
        'reference_urdf_identical_repository_paths': identical_urdfs,
        'reference_urdf_identity_with_selected_usd_verified': False,
        'repository_urdf_inventory': urdfs,
        'mesh_reference_count': len(mesh_references), 'mesh_basename_match_count': basename_matches,
        'mesh_sha256_match_count': sha_matches, 'mesh_mapping': mapping,
        'all_reference_meshes_resolved_by_hash': sha_matches == len(mesh_references),
        'usd_assets': usd_assets, 'selected_scene_repository_relative_path': scene,
        'selected_scene_exists': bool(scene and (repository / scene).is_file()),
        'usd_geometry_inspection_status': 'not_extracted_requires_usd_capable_environment',
        'checkpoint_task_count': len(checkpoint_tasks), 'checkpoint_task_names': checkpoint_tasks,
        'checkpoint_weight_file_count': len(weights), 'checkpoint_weight_files': weights,
        'checkpoint_status': 'weights_present_not_loaded' if weights else 'no_weights_in_supplied_repository',
        'source_joint_limit_configurations': limits, 'source_arm_pd_velocity_clamps': pd_clamps,
        'source_ik_clip_bounds_rad': {'repository_relative_path': ik_path,
                                     'settings': _ik_bounds(_text(repository / ik_path)),
                                     'scope': 'software_ik_search_clipping_not_hardware_limits'},
        'model_replacement_policy': 'do_not_replace_reference_with_different_topology_prototype_or_uninspected_usd',
    }
