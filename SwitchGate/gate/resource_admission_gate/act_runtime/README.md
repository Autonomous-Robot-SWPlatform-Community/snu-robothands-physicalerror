These architecture files are adapted from the supplied ETRI repository:
`etri-robot-hands-main/etri-robot-hands-main/act-plus-plus/detr/models/`.

The source copyright notices and accompanying ACT and DETR licenses are retained
in `LICENSE_ACT.txt` and `LICENSE_DETR.txt`. The ACT root license identifies Tony
Zhao; the DETR files retain the Facebook copyright notice.

The model structure and parameter names follow the source DETRVAE, ResNet-18
backbone with FrozenBatchNorm, sine position encoding and transformer. Changes
remove interactive/debug imports and unrelated `util.misc` imports, create the
same sinusoidal buffer without NumPy, and explicitly disable pretrained-backbone
downloads (`weights=None`). The builder avoids the source command-line parser,
training optimizer, policy ROS node and unrelated diffusion dependencies.

No trained parameters or normalization statistics are included. Architecture
mode uses random parameters throughout, including the ResNet backbone. It is a
compute experiment and does not reproduce a trained policy's actions.

The source ACT builder already uses state_dim=50 and the evaluation config uses
action_dim=51; these dimensions were not changed. Source decoder behavior is
preserved: it computes all configured layers and DETRVAE selects the first
returned intermediate decoder representation. In inference the CVAE latent is
zero; its encoder parameters remain in the model but are not run on actions.

The executed configuration contains **98,049,076 parameters**. The supplied
ckpt README states **98,120,500**. This difference is unresolved: the archive
contains neither trained weights nor the historical benchmark implementation
and saved configuration. The CPU result describes the supplied source graph
with the recorded settings; it does not establish checkpoint or numerical
equivalence to that historical benchmark. `load_state_dict(strict=True)` will
reject missing, extra or mismatched tensors when actual weights are supplied.

## Connecting a trained checkpoint

The default mode is `checkpoint`. All three assets must exist; there is no
automatic architecture-only or CPU fallback:

| Profile field | Required content |
| --- | --- |
| `checkpoint_path` | PyTorch tensor state dict, or a dictionary containing `state_dict`. All state-dict values must be tensors. An all-keys `model.` prefix from ACTPolicy is removed. Loading uses `torch.load(weights_only=True)` and strict matching. |
| `policy_config_json` | UTF-8 JSON object, optionally wrapped in `policy_config`, as below. |
| `normalization_json` | UTF-8 JSON object containing all four vectors in the following table. |

Paths are resolved relative to the gate's ACT profile JSON. The supplied
`act_checkpoint.json` points to a `checkpoints/` directory beside that profile.
Both metadata files must have `.json` extensions; each is limited to 1 MiB.
The runtime does not read the original pickle configuration/statistics.

Example `policy_config.json` for the current source architecture:

```json
{
  "policy_config": {
    "num_queries": 100,
    "hidden_dim": 512,
    "dim_feedforward": 3200,
    "enc_layers": 5,
    "dec_layers": 8,
    "nheads": 8,
    "camera_names": ["head_camera"],
    "action_dim": 51,
    "vq": false,
    "no_encoder": false
  }
}
```

Use the checkpoint's actual training configuration. Supported fixed settings
are state50/action51/latent32, ResNet-18, FrozenBatchNorm, float32, dropout .1,
non-VQ with CVAE encoder, sine encoding and post-norm transformer. Other
architectures need an explicit adapter. Query count is bounded to 1..400;
hidden_dim must be divisible by nheads and by four. The gate profile sets image
height/width (source profile 480/640), device, gpu_id, seed and warmup count.

Required normalization fields are finite JSON numeric arrays:

| Field | Length | Meaning |
| --- | ---: | --- |
| `qpos_mean` | 50 | Training state mean in source sim joint-name order |
| `qpos_std` | 50 | Training state standard deviation; every element > 0 |
| `action_mean` | 51 | Training raw action mean, including base/dummy coordinates |
| `action_std` | 51 | Training raw action standard deviation; every element > 0 |

Export the real training values as plain lists in a trusted training
environment. No dummy normalization file is installed: zeros/ones are used
only by explicit architecture-only mode. State rotary units are rad and lift
units are m; raw action layout follows source_ros_mapping.json. The isolated
benchmark currently accepts synthetic images only, including checkpoint mode;
camera acquisition and actual robot command mapping are separate integrations.

The measured full query includes synthetic image creation, source-order qpos
normalization, image normalization, transfer, synchronized forward, full-chunk
CPU transfer, denormalization and JSON-ready output. CUDA is synchronized before
and after work. Initialization/warmup and queue wait are recorded separately.
The returned chunk has no goal-reached guarantee and is never published as a
robot command by this runtime.
