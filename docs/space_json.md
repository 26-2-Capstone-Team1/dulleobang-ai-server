# space.json

`export/space.json`은 앱이 방을 열 때 받는 파일입니다. 좌표는 촬영한 ARKit 월드 좌표(미터, Y-up, 오른손)
그대로이고, 다시 중심을 옮기지 않습니다.

| 키 | 내용 |
|---|---|
| `frame` | `"ARKit world, metres, Y up"` |
| `meshRoom.uri` | 사진 텍스처를 입힌 방 (`room.glb`) |
| `collisionGeometryUri` | 충돌 판정용 방 메시 (`collision.glb`) |
| `roomGeometry` | 바닥 높이, 천장 높이, 벽·문·창·개구부 |
| `objects[]` | 가구: `objectId`, `category`, `position`, `rotation.yaw`, `dimensions`, `removable`, `separated`, `meshUri` |
| `glass[]` | 유리창: 위치, 방향, 크기 |
| `selfCheck` | 방 좌표 변환이 정확한지, 가구가 제자리에 놓이는지(1 mm 이내), 바닥 높이가 RoomPlan과 맞는지(8 cm 이내) |

## 가구 좌표

`objects/<objectId>.glb`는 가구 자기 상자의 중심을 원점으로 하고, 앱은 다음으로 방에 놓습니다.

    world = R_y(yaw) · local + position,   R_y = [[cos, 0, sin], [0, 1, 0], [-sin, 0, cos]]

- `removable`: 이사할 때 빠지는 물건인가 (싱크대·변기 같은 붙박이만 false)
- `separated`: AI가 방 메시에서 따로 떼어낸 가구인가 (true면 `meshUri`가 있음)
