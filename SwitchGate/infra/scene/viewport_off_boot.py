"""Isaac Sim --exec 용: 원래 open_usd.py 를 그대로 실행한 뒤, Auto-Play 가 시작되면 GUI 화면(viewport) 업데이트를 끈다.
open_usd.py 는 수정하지 않는다 (runpy 로 그대로 실행).

  SG_OPEN_USD_SCRIPT=<open_usd.py> isaac-sim.sh --exec <SwitchGate>/infra/scene/viewport_off_boot.py
  (보통은 infra/d4_isaac.sh 나 infra/infra.sh isaac 이 config/paths.yaml 의 open_usd_script 로 넘김)

- 머리 카메라 등 OmniGraph render product 는 viewport 와 별개라 계속 렌더링된다 (확인 대상)
- 로그에 "[viewport_off] ..." 를 남긴다
"""
import asyncio
import os
import runpy

import carb
import omni.kit.app
import omni.timeline

OPEN_USD = os.environ['SG_OPEN_USD_SCRIPT']
SETTLE_FRAMES = 120   # Auto-Play 뒤 이만큼 기다렸다가 끔 (첫 프레임들은 그대로)

runpy.run_path(OPEN_USD)   # open_usd.py 의 asyncio.ensure_future(load_stage(...)) 가 그대로 등록됨


async def turn_off_viewport():
    app = omni.kit.app.get_app()
    timeline = omni.timeline.get_timeline_interface()
    for _ in range(20000):           # Auto-Play 를 기다림 (최대 약 수 분)
        await app.next_update_async()
        if timeline.is_playing():
            break
    else:
        print('❌ [viewport_off] timeline 이 재생되지 않아 viewport 를 끄지 않음', flush=True)
        return
    for _ in range(SETTLE_FRAMES):
        await app.next_update_async()
    try:
        from omni.kit.viewport.utility import get_active_viewport
        vp = get_active_viewport()
        if vp is None:
            print('❌ [viewport_off] active viewport 없음', flush=True)
            return
        before = vp.updates_enabled
        vp.updates_enabled = False
        for _ in range(5):
            await app.next_update_async()
        print(f'✅ [viewport_off] viewport {vp.camera_path} updates_enabled {before} -> {vp.updates_enabled} '
              f'(resolution {vp.resolution})', flush=True)
    except Exception as e:
        carb.log_error(f'[viewport_off] 실패: {e}')
        print(f'❌ [viewport_off] 실패: {e}', flush=True)


asyncio.ensure_future(turn_off_viewport())
