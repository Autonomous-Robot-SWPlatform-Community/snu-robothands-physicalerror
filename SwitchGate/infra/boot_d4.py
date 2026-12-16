"""실험 D4 Isaac --exec: 원래 viewport_off_boot.py (open_usd.py + viewport 끔) 를 그대로 실행하고,
Auto-Play 뒤 isaac_dataset_services.py (v17, 사용자가 Script Editor 에서 돌리던 파일) 를 자동으로 실행.
그리고 로드된 오른팔 joint 3~7 maxJointVelocity 를 로그에 찍어 override 가 적용됐는지 확인. 기존 파일은 수정 안 함."""
import asyncio
import os
import runpy

import omni.kit.app
import omni.timeline
import omni.usd

SG_INFRA = os.environ['SG_INFRA']   # d4_isaac.sh / infra.sh 가 넘김 (SwitchGate/infra)
runpy.run_path(os.path.join(SG_INFRA, 'scene', 'viewport_off_boot.py'))
SERVICES = os.path.join(SG_INFRA, 'isaac_dataset_services.py')
J = ['right_half_arm_1_link/right_joint_3', 'right_half_arm_2_link/right_joint_4', 'right_forearm_link/right_joint_5',
     'right_spherical_wrist_1_link/right_joint_6', 'right_spherical_wrist_2_link/right_joint_7']


async def services_after_play():
    app = omni.kit.app.get_app(); tl = omni.timeline.get_timeline_interface()
    for _ in range(20000):
        await app.next_update_async()
        if tl.is_playing():
            break
    for _ in range(300):
        await app.next_update_async()
    st = omni.usd.get_context().get_stage()
    vals = []
    for j in J:
        p = st.GetPrimAtPath('/World/etri_dualarm_robot/' + j)
        a = p.GetAttribute('physxJoint:maxJointVelocity') if p else None
        vals.append(None if not a else round(a.Get(), 1))
    print(f'✅ [d4] 오른팔 joint3~7 maxJointVelocity = {vals}', flush=True)
    try:
        runpy.run_path(SERVICES, run_name='__d4_services__')
        print('✅ [d4] 서비스 스크립트 자동 실행', flush=True)
    except Exception as e:
        print(f'❌ [d4] 서비스 스크립트 실패: {e}', flush=True)


asyncio.ensure_future(services_after_play())
