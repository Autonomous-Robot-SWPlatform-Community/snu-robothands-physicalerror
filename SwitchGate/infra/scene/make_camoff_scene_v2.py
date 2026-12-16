#!/usr/bin/env python3
"""v2: 안 쓰는 카메라의 render product 노드에 inputs:enabled = false 를 덮어쓴 씬 사본을 만든다.
원본 USD 는 읽기만 하고 저장하지 않는다.

  bash usd_py.sh make_camoff_scene_v2.py

v1(active = false) 은 Isaac 에서 노드가 계속 실행되어 실패함 (2026-12-05 확인).
v2 는 IsaacCreateRenderProduct 의 공식 입력 enabled 를 쓴다:
  "Set to false to disable downstream execution and RP creation" (OgnIsaacCreateRenderProduct.ogn)
카메라 헬퍼 노드는 건드리지 않음 (실행 신호가 안 오므로 실행되지 않음)

만드는 파일: etri_dualarm_rors2_ctr_can_camoff_v2.usda (이 폴더)
"""
import os
import sys
from pxr import Sdf, Usd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'common'))
from paths import get as sg_path   # noqa: E402
ORIG = sg_path('scene_src_usd')
OUT = os.path.join(HERE, 'etri_dualarm_rors2_ctr_can_camoff_v2.usda')
R = '/World/etri_dualarm_robot/'

OFF = {
    R + 'Cameras/isaac_create_render_product_01': '머리 depth (+ points)',
    R + 'Cameras/isaac_create_render_product_02': '왼손목 컬러',
    R + 'Cameras/isaac_create_render_product_03': '왼손목 depth',
    R + 'Cameras/isaac_create_render_product_04': '오른손목 컬러',
    R + 'Cameras/isaac_create_render_product_05': '오른손목 depth',
    R + 'ROS_Camera/RenderProduct': 'ROS_Camera 그래프 (머리 컬러 추가 RP, 발행 없음)',
}
KEEP = R + 'Cameras/isaac_create_render_product'
NODE_TYPE = 'isaacsim.core.nodes.IsaacCreateRenderProduct'

if os.path.exists(OUT):
    raise SystemExit(f'이미 있음: {OUT} (덮어쓰지 않음)')

orig = Sdf.Layer.FindOrOpen(ORIG)
for p in OFF:
    spec = orig.GetPrimAtPath(p)
    if not spec:
        raise SystemExit(f'원본에 없음: {p}')
    nt = spec.attributes.get('node:type')
    if not nt or nt.default != NODE_TYPE:
        raise SystemExit(f'노드 종류가 다름: {p} ({nt.default if nt else None})')

new = Sdf.Layer.CreateNew(OUT)
for key in orig.pseudoRoot.ListInfoKeys():
    if key not in ('subLayers', 'subLayerOffsets', 'primChildren', 'documentation', 'customLayerData'):
        new.pseudoRoot.SetInfo(key, orig.pseudoRoot.GetInfo(key))
cld = dict(orig.customLayerData)
cld.pop('omni_layer', None)   # 편집 대상이 원본 쪽으로 잡히지 않게
new.customLayerData = cld
new.documentation = f'camoff v2 override of {ORIG} (원본 수정 없음). inputs:enabled=false: ' + \
    ', '.join(p.replace(R, '') for p in OFF)
new.subLayerPaths.append(ORIG)
for p in OFF:
    spec = Sdf.CreatePrimInLayer(new, p)
    spec.specifier = Sdf.SpecifierOver
    attr = Sdf.AttributeSpec(spec, 'inputs:enabled', Sdf.ValueTypeNames.Bool)
    attr.default = False
new.Save()
print('[make v2] 저장:', OUT)

stage = Usd.Stage.Open(OUT)
for p, desc in OFF.items():
    pr = stage.GetPrimAtPath(p)
    print(f'  off  {p}  active={pr.IsActive()} inputs:enabled={pr.GetAttribute("inputs:enabled").Get()}  # {desc}')
pr = stage.GetPrimAtPath(KEEP)
a = pr.GetAttribute('inputs:enabled')
print(f'  keep {KEEP}  active={pr.IsActive()} inputs:enabled={a.Get() if a else "(기본값 true)"}')
print('  defaultPrim =', stage.GetDefaultPrim().GetPath(), '| metersPerUnit =', stage.GetMetadata('metersPerUnit'),
      '| upAxis =', stage.GetMetadata('upAxis'), '| customLayerData keys =', list(new.customLayerData.keys()))
