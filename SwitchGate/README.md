# SwitchGate — 동적 전환 + GPU 작업 보류 실험 코드

오른팔에 물리 오류(팔 뻗기)가 들어왔을 때 ACT 정책에서 안전 제어기(SC)로 전환하는 relay 와,
GPU 작업(job)을 받아 줄지 보류할지 정하는 자원 허용 gate 를 함께 돌리는 Isaac Sim 실험 코드입니다.
최종 그림용 15세트 실험(작업 세트 × case a·b·c)에 쓴 코드만 모았습니다.

- case a: 정적 전환, 보류 없음 / case b: 동적 전환, 보류 없음 / case c: 동적 전환 + 보류
- 이탈 = SC 시작 때 오른팔 min V > 1

## 폴더

```text
SwitchGate/
├── common/      경로 설정 읽기 (paths.py, paths.sh)
├── config/      paths.example.yaml (→ paths.yaml 로 복사해 씀)
├── gate/        ROS 2 자원 허용 gate 패키지 (resource_admission_gate)
├── relay/       동적 전환 + 보류 판정 relay, SE 모델 (se_final/)
├── infra/       Isaac Sim 부팅, gate·노이즈 노드 실행, 측정 도구
├── runner/      run 1회 실행, 작업 세트 실행기 (d2ws.py), 집계 (collect.py), ACT 덮어쓰기 파일 (act/)
├── sets/        작업 세트 정의 (*.yaml), 최종 15세트 선택 (final_15.yaml)
├── analysis/    15세트 모으기, 그림 데이터·그림
└── tests/       세트 정의·생성기·실행 순서·경로 검사
```

## 준비

1. **경로 설정**: `config/paths.example.yaml` 을 `config/paths.yaml` 로 복사해 값을 고칩니다 (`paths.yaml` 은 커밋하지 않음).
   다른 위치의 파일은 `SWITCHGATE_PATHS=<파일>`, 키 하나는 `SG_<키 대문자>` 환경변수로 덮어쓸 수 있습니다.
2. **gate 빌드**: colcon 워크스페이스(`gate_ws`)의 `src/resource_admission_gate` 에 `gate/` 를 두고 빌드합니다.
   ```bash
   ln -s <SwitchGate>/gate <gate_ws>/src/resource_admission_gate
   cd <gate_ws> && colcon build --packages-select resource_admission_gate
   ```
3. **외부 파일** (저장소에 없음, 따로 받아 둠. 기계별 파일이라 커밋하지 않음)
   - `gate/config/etri/etri_dualarm_robot.urdf`: ETRI-Dual-Hand-Arm-Robot 의 `urdf/etri_dualarm_robot.urdf` 를 받아 둡니다.
     없으면 gate 테스트 중 이 파일을 쓰는 것은 이유를 남기고 건너뜁니다.
   - `gate/config/etri/meshes/*.obj`: URDF 충돌 메시. gate 의 `trajectory_cpu`·`curobo` backend 에서만 읽습니다.
     15세트 실험은 `torch_cuda` backend 라 쓰지 않았습니다 (코드상 판단, 메시 없이 실행해 확인하지는 않음).
4. **ACT**: `runner/act/` 의 파일은 etri-robot-hands 저장소 `act-plus-plus` (커밋 `dd041c2`) 위에 덮어쓰는 수정본입니다.
   나머지 ACT 코드(`policy.py` 등)는 그 저장소 것을 씁니다. `constants.py` 의 학습 데이터 경로는
   `ACT_DATA_DIR`, `ACT_FLAT_DIR` 환경변수로 줍니다 (추론에는 안 씀).
5. 파이썬: ROS 2 Humble, Isaac Sim 4.5.0, numpy, PyYAML. 분석에 matplotlib, scipy.

## 실행

```bash
# 인프라: Isaac (v2 씬), gate, 이미지 노이즈 노드
bash infra/d4_isaac.sh 1
bash infra/infra.sh gate
bash infra/infra.sh noise

# 세트 하나 (case a·b·c 각 1회). 결과: <results_dir>/<세트 파일 name>/
cd runner
python3 d2ws.py --sets T1_T31.yaml --set T7 --cases a,b,c --n 1

# 세트 파일 전체를 차례로 (이어 돌리기: --from T13, 명령만 보기: --dry-run)
bash run_all.sh T1_T31.yaml --from T13

# 허용 세트 다시 만들기 (v1 = T2~T31 job 2개, v2 = T7~T31 job 3개)
python3 gen_sets.py v2
```

- 무효 run (오류 전 오검출 등) 은 빼고, case 별 유효 run 이 `--n` 개가 될 때까지 다시 돌립니다 (자리당 최대 3번).
- 실험이 끝나면 `collect.py` 가 `SUMMARY.md` 를 만듭니다.

## 분석

```bash
python3 analysis/build_final.py            # 15세트 모으기 → <results_dir>/final_15sets/ (runs.csv, decisions.csv, RESULT.md)
python3 analysis/extract.py <출력 폴더>     # 그림 B·C 데이터
python3 analysis/plot_figs.py              # (그 폴더에서) figB, figC
python3 analysis/allow_timeline.py         # 오류 기준 시각별 허용 job 길이 분포
python3 analysis/plot_holdA.py [holdA 폴더] # 그림 A
```

## 테스트

```bash
cd gate && python3 -m pytest test      # gate 단위 테스트
python3 -m pytest tests                # 세트 정의·생성기·실행 순서·홈 경로 검사
```

## 외부 출처 파일과 라이선스

이 폴더의 다른 코드와 출처가 다른 파일입니다. 원래 라이선스와 저작권 표기를 그대로 둡니다.

| 파일 | 출처 | 원래 라이선스 | 원작자 (저작권 표기) |
|---|---|---|---|
| `infra/isaac_dataset_services.py` | ETRI-Dual-Hand-Arm-Robot 작업 사본의 `src/sample_etri_dualarm_ctr/sample_etri_dualarm_ctr/robot_skeleton/synced_dataset/isaac_dataset_services.py`. 원 저장소에서 git 이 추적하지 않던 파일(로컬에서 추가)이고, 백업 저장소에 있는 같은 이름의 판과 내용이 다릅니다 (62번째 줄부터). 실험에는 이 작업 사본 판을 그대로 썼습니다 | 파일에 표기 없음. 들어 있던 저장소는 Apache-2.0 | 파일에 표기 없음 |
| `gate/config/etri/etri_dualarm_robot.urdf` (저장소에 없음) | ETRI-Dual-Hand-Arm-Robot `urdf/` 에서 받아 둠 (위 준비 3 참고) | ETRI-Dual-Hand-Arm-Robot: Apache-2.0 | ETRI (Electronics and Telecommunications Research Institute), 2025 |
| `gate/config/etri/etri_planning_proxy.urdf` | gate 패키지에 들어 있던 계획용 대리 모델 | gate 패키지 표기 (아래) | gate 패키지 표기 (아래) |
| `gate/` (resource_admission_gate) | GPU 실험용으로 따로 만든 ROS 2 패키지. git 저장소가 아니었음 | `package.xml`·`setup.py` 표기: Apache-2.0, MIT (LICENSE 파일 없음) | `package.xml` 표기: "GPU experiment maintainers" |
| `gate/resource_admission_gate/act_runtime/` | etri-robot-hands `act-plus-plus/detr/models/` 를 고쳐 씀 (`act_runtime/README.md`) | ACT: MIT (`LICENSE_ACT.txt`), DETR: Apache-2.0 (`LICENSE_DETR.txt`) | 각 LICENSE 파일의 저작권 표기 (ACT 원저자, Facebook) |
| `runner/act/` | etri-robot-hands `act-plus-plus` (커밋 `dd041c2`) 의 커밋 안 된 수정본 | act-plus-plus 원래 라이선스를 따름 | act-plus-plus 원래 표기 |
| `relay/se_final/` | 내부 SE 모델 (Safety Envelope: R_res 예산 `se_rres.py`, 경로 층 `se_path.py`, 인증 파라미터 json). 받은 최종본을 수정 없이 그대로 넣었습니다 | 표기 없음 | 표기 없음 (내부 SE 담당) |
