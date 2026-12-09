# AI 워커 연동

백엔드의 AI 워커는 작업을 가져와 이 패키지의 명령을 차례로 실행하고, 결과를 백엔드가 준 서명 URL로 올립니다.
AI 서버는 백엔드나 버킷에 직접 접근하지 않습니다. 파일은 워커가 받은 URL로만 오갑니다.

## 방 촬영 한 건

| 순서 | 명령 | 하는 일 |
|---|---|---|
| 1 | `python -m dulleobang_ai.capture merge_chunks --session session.json --chunks DIR --out CAPTURE_DIR` | 앱이 촬영 중에 나눠 올린 묶음을 검증하고 촬영 폴더 하나로 합칩니다. |
| 2 | `python -m dulleobang_ai.run_room --capture capture_<id8> --capture-dir CAPTURE_DIR --gpu N` | 방 복원 전 단계를 실행합니다. 결과는 `$ART/web/pointmesh/<capture>/export/`에 있습니다. |
| 3 | (워커) `export/space.json`과 파일을 백엔드 형식으로 바꿔 업로드 | |
| 4 | `python -m dulleobang_ai.run_room --capture capture_<id8> --clean` | 업로드가 끝난 뒤, 이 촬영이 AI 서버에 남긴 파일(방 하나에 수 GB)을 지웁니다. 성공·실패와 관계없이 실행합니다. |

`<id8>`은 촬영 ID의 앞 8자리(16진수)입니다. 작업마다 다른 ID를 써야 다른 작업의 결과와 섞이지 않습니다.

### 촬영 묶음

앱은 촬영 중에 묶음 ZIP을 만들어 GCS에 바로 올립니다(묶음당 최대 128 MiB, 약 200프레임. 세션당 최대 60개, 6 GB).
워커는 묶음을 `chunk-0000.zip`, `chunk-0001.zip`, ... 이름으로 한 폴더에 받습니다.

    chunk.json          {"format": 1, "sessionId", "index", "frames": [첫 프레임, 끝 프레임), "last",
                         "poses": [프레임별 행], "depthFrames": [프레임별 행]}
    frames/NNNNNN.jpg   depth/NNNNNN.png   confidence/NNNNNN.png   (depth_vis/, confidence_vis/는 선택)
    마지막 묶음에만:     meta.json, depth.json(frames 제외), capture_log.json, roomplan.json 등

`NNNNNN`은 촬영 전체에서의 프레임 번호입니다. `session.json`은 백엔드가 세션을 닫을 때 기록한 내용입니다.

    {"sessionId", "chunkCount", "frameCount", "chunks": [{"index", "sha256", "byteSize"}]}

`merge_chunks`는 아래를 모두 확인한 뒤에만 촬영 폴더를 만듭니다. 폴더는 옆에서 만든 다음 이름을 바꿔 넣으므로,
결과는 완성된 폴더이거나 아예 없습니다.

- 묶음마다 크기와 SHA-256이 세션 기록과 같은지
- ZIP이 안전한지: 절대 경로, `..`, 링크가 없고, 항목 수·풀린 크기·압축률이 한도 안인지
- 모든 묶음이 같은 세션, 아는 형식 버전인지
- 프레임 범위가 0부터 빈칸·겹침 없이 이어지는지, 전체 프레임 수가 세션 기록과 같은지
- 마지막 묶음이 정확히 하나이고 번호가 가장 큰지
- 묶음마다 프레임 파일과 프레임별 행이 빠짐없이 있고, 행의 `frameId`가 자기 프레임 번호인지
- 타임스탬프(`ts`)가 촬영 전체에서 계속 증가하는지
- `meta.json`의 `frameCount`가 합친 프레임 수와 같은지

같은 세션으로 다시 실행하면 이미 합친 폴더를 그대로 둡니다.

재위치화 뒤 이어 찍은 촬영도 하나의 촬영입니다. 앱은 `meta.json`에 `"resumed": true`를 넣고, 프레임 번호와
타임스탬프는 이어서 매깁니다. 기존 단일 ZIP 업로드로 들어온 작업은 묶음 합치기 없이 압축을 푼 폴더로 바로 2번부터
실행합니다.

## 가구 촬영 한 건

| 명령 | 하는 일 |
|---|---|
| `python -m dulleobang_ai.furniture.pipeline pipeline` | 환경변수 `CAPTURE_DIR`, `OUTPUT`, `WORK`, `DEADLINE_EPOCH`, `MEASURED` 등을 읽어 모델 GLB, 충돌 GLB, 가구 정보 JSON을 만듭니다. |
| `python -m dulleobang_ai.furniture.export self_check OUTPUT` | 만든 결과를 업로드 전에 검사합니다. |

## 종료 코드

| 코드 | 뜻 | 워커가 할 일 |
|---|---|---|
| 0 | 성공 | 다음 단계로 |
| 2 | 입력이 유효하지 않음(`merge_chunks`: 출력 폴더 옆 `error.json`) | 재시도 없이 실패로 보고. 사용자에게 다시 촬영 안내 |
| 3 | 의존성 없음(가구: 환경, GPU 사용 중) | 잠시 뒤 재시도 |
| 그 밖 | 실행 오류(`runs/<capture>_room/<단계>.log`에 로그) | 재시도 가능 오류로 보고 |
