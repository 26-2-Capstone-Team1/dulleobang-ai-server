# 실행 환경

GPU 한 장에서 단계별로 실행합니다. `run_room`은 각 명령을 그 환경의 인터프리터로 실행하며, 인터프리터 경로는
`PY_<이름>` 환경변수(`PY_BASE`, `PY_SAM3`, `PY_RAM`, `PY_SAM3D`)로 바꿀 수 있습니다.

| 환경 | Python | 묶인 버전 | 모듈 | 패키지 목록 |
|---|---|---|---|---|
| base | 3.11 | torch 2.7.1 (CUDA 12.6), numpy 1.26 | capture, scene, poses, depth, shell, shell_fill, planes, bake, objects, sam3d, fill, structure, publish, export, common, util, furniture | `requirements/base.txt` |
| sam3 | 3.12 | transformers 5, numpy 2 | segment, fill_gen | `requirements/sam3.txt` |
| ram | 3.12 | transformers 4.46, timm 0.4.12 | tags | `requirements/ram.txt` |
| sam3d | 3.11 | torch 2.5.1 (CUDA 12.1), pytorch3d, kaolin | sam3d_infer | `requirements/sam3d.txt` |

환경을 나눈 이유는 세 모델의 버전 충돌입니다.

- SAM 3는 transformers 5가 필요하고, RAM++는 transformers 4.x와 timm 0.4에서만 동작합니다.
- SAM 3D Objects는 pytorch3d와 kaolin이 torch 2.5.1 + CUDA 12.1에 맞춰 빌드되어 있어 torch를 올릴 수 없습니다.
- 그 밖의 단계(메시, 렌더링, 굽기, 내보내기)는 모두 `base` 하나에서 실행합니다.

| 변수 | 기본값 | 내용 |
|---|---|---|
| `ART` | `/data/indoor-ai-poc` | 데이터 루트: `scenes/`(장면 번들), `runs/`(단계별 로그), `web/pointmesh/`(결과 방), `models/`, `checkpoints/`, `ext/`(PromptDA 등 외부 코드) |
| `ENV_ROOT` | `/workspace/envs` | 환경 루트: `<ENV_ROOT>/<환경>/bin/python` |
| `HF_HOME` | `/cache/huggingface` | 모델 가중치 캐시 |

## 모델 가중치

| 모델 | 용도 |
|---|---|
| SAM 3 (`facebook/sam3`) | 가구·사람·유리·물체 분할 |
| Grounding DINO | 벽 부착물 위치 탐지 |
| RAM++ Swin-L | 사진 속 물체 단어 |
| PromptDA | LiDAR 깊이 고해상도화 |
| SAM 3D Objects | 가구 3D 생성 |
| SDXL inpainting + ControlNet-Union + LoRA | 미촬영 영역 채우기 (LoRA는 `FILL_LORA`로 지정, 비우면 LaMa만으로 채움) |
| LaMa (`$ART/checkpoints/big-lama.pt`) | 미촬영 영역의 빠른 채우기 |

작업 중에는 아무것도 내려받지 않습니다(`HF_HUB_OFFLINE=1`). 가중치는 미리 캐시에 둡니다.

채우기 모델 파일

| 파일 | 위치 |
|---|---|
| LoRA | `$ART/models/fill_lora/v2/lora_selected.safetensors` (기본값, `FILL_LORA`로 변경) |
| SDXL inpainting | `diffusers/stable-diffusion-xl-1.0-inpainting-0.1` (fp16) |
| ControlNet-Union | `xinsir/controlnet-union-sdxl-1.0`의 `config_promax.json`, `diffusion_pytorch_model_promax.safetensors` |
| VAE | `madebyollin/sdxl-vae-fp16-fix` |

세 기본 모델은 작업 전에 `HF_HOME` 캐시에 받아 둡니다. ControlNet은 LoRA 폴더 옆 `_controlnet/`에 자동으로 연결되므로
그 폴더에 쓰기 권한이 있어야 합니다.
