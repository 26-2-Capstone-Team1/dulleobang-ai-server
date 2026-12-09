# 둘러방 AI 서버

iPhone으로 촬영한 방(사진, LiDAR 깊이, ARKit 카메라 위치, RoomPlan)을 받아, 앱에서 둘러볼 수 있는 3D 방과
가구별 3D 모델, 충돌 데이터를 만드는 AI 파이프라인입니다. 백엔드의 AI 워커가 촬영 한 건마다 실행합니다.

## 파이프라인

| 단계 | 모듈 | 하는 일 |
|---|---|---|
| 1 촬영 입력 | `capture`, `scene`, `segment` | 촬영 데이터를 장면 번들로 변환, SAM 3로 가구·사람·유리 분할 |
| 2 위치·깊이 보정 | `poses`, `depth` | 특징점 번들 조정으로 카메라 위치 보정, PromptDA 깊이를 이웃 시점끼리 맞춤 |
| 3 방 형상 | `shell`, `shell_fill`, `planes` | TSDF 융합, 구멍·떠 있는 조각 정리, 가구 분리, 무대 탐지, 개구부에서 잘린 평면 벽 |
| 4 사진 굽기 | `bake` | 가림 마스크를 적용한 다중 사진 텍스처 (Triton 커널) |
| 5 가구 | `tags`, `segment`, `sam3d`, `sam3d_infer`, `objects` | RAM++ → SAM 3 가구 목록 → 가구마다 SAM 3D 생성 → 배치·검증 |
| 6 미촬영 영역 채우기 | `fill`, `fill_gen` | 사진에 안 찍힌 텍셀만 SDXL inpainting + ControlNet + LoRA로 생성 |
| 7 구조 정리 | `structure`, `publish` | 깎기, 잔해·문틀, 벽 뒷면, 앞뒤 중복 면 제거, 부위별 버전 기록 |
| 8 앱 내보내기 | `export` | `export/space.json`, `room.glb`, `collision.glb`, `objects/*.glb` (ARKit 좌표) |

가구 촬영 복원(앱의 "내 가구")은 `dulleobang_ai/furniture/`에 있습니다. 가구 한 점의 촬영을 받아 모델 GLB,
충돌 GLB, 가구 정보 JSON을 만듭니다.

## 실행

```bash
# 앱이 촬영 중에 나눠 올린 묶음을 검증하고 촬영 폴더 하나로 합치기
python -m dulleobang_ai.capture merge_chunks --session session.json --chunks <묶음 폴더> --out <촬영 폴더>

# 방 한 건 (단계별로 필요한 Python 환경을 골라 실행합니다)
python -m dulleobang_ai.run_room --capture capture_<id8> --capture-dir <압축 푼 촬영 폴더> --gpu 0

# 일부 단계만
python -m dulleobang_ai.run_room --capture capture_<id8> --stages bake fill structure

# 모듈의 개별 명령
python -m dulleobang_ai.planes stage_box --capture capture_<id8> --glb room_geom.glb --out stage --find 1

# 결과를 백엔드에 올린 뒤, 이 촬영이 AI 서버에 남긴 파일 지우기
python -m dulleobang_ai.run_room --capture capture_<id8> --clean

# 가구 촬영 한 건 (작업 경로와 옵션은 환경변수로 받습니다)
python -m dulleobang_ai.furniture.pipeline pipeline
```

백엔드 AI 워커가 부르는 순서와 종료 코드는 [docs/worker.md](docs/worker.md)에 있습니다.

각 단계는 결과 파일이 있으면 건너뛰고(`--force`로 다시 실행), 단계별 시간은 `runs/<capture>_room/timing.json`에
기록됩니다.

## 실행 환경

Python 환경은 네 개입니다. SAM 3(transformers 5), RAM++(transformers 4.x), SAM 3D(torch 2.5 + pytorch3d)가
서로 다른 버전을 요구해 한 환경에 함께 둘 수 없고, 나머지는 모두 `base` 하나에서 실행합니다.
패키지 목록은 `requirements/<환경>.txt`, 자세한 내용은 [docs/environments.md](docs/environments.md)에 있습니다.

| 환경 | 주요 패키지 | 쓰는 모듈 |
|---|---|---|
| base | torch 2.7, nvdiffrast, triton, open3d, trimesh, xatlas | capture, scene, poses, depth, shell, shell_fill, planes, bake, objects, sam3d, fill, structure, publish, export, furniture |
| sam3 | transformers 5 (SAM 3, Grounding DINO), diffusers, peft | segment, fill_gen |
| ram | transformers 4.46, timm 0.4 (RAM++) | tags |
| sam3d | torch 2.5, pytorch3d, kaolin (SAM 3D Objects 다시점 포크) | sam3d_infer |

## 문서

- [docs/pipeline.md](docs/pipeline.md): 단계별 설계와 입력·출력
- [docs/environments.md](docs/environments.md): 실행 환경과 모델 가중치
- [docs/worker.md](docs/worker.md): 백엔드 AI 워커와의 연동(촬영 묶음, 실행, 정리, 종료 코드)
