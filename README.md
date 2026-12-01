# Dolbat Toy Project · ROS2 Humble

녹화 주행영상에서 차선을 검출하고 B-spline 중앙 경로와 Pure Pursuit 조향각을 계산합니다. 기존 CPU 기반 프로젝트를 **Ubuntu 22.04 + ROS2 Humble**의 주차별 노드로 나눴습니다. 실제 차량에 조향 명령을 보내지는 않습니다.

원본 `data/dolbat_toyproject.mp4`와 설정·기준 수치를 저장소에 포함했습니다. 영상 파일을 따로 내려받거나 Windows 폴더 경로를 수정할 필요가 없습니다.

## 가상 차량으로 주행하기

[과거 계획과 실제 주행의 간격을 cm로 보는 영상](validation/webots/plan_gap/README.md) · [두 관찰 시점의 주행 영상](validation/webots/path_views/README.md) · [실제 영상 회귀 검증](validation/webots/README.md)

Ubuntu 22.04 amd64와 ROS2 Humble에서 저장소를 업데이트한 뒤 실행합니다. 첫 실행은 공식 Webots R2025a(약 163 MB)와 필요한 의존성을 설치하며 `sudo` 암호를 요청할 수 있습니다.

```bash
git pull --ff-only
./scripts/run_sim.sh
```

창이 열리면 고정 코스에서 차량이 출발합니다. Webots의 3D 뷰를 클릭하고 **1 추적 · 2 상공 · 3 측면 · 4 운전석**으로 관찰하세요. 별도 진단 창에서는 같은 프레임의 전방 영상, BEV, 마스크, Sliding Window, 중앙 경로와 추종점을 볼 수 있습니다. **Q**를 누르면 실행을 마무리하고 영상과 그래프를 저장합니다.

```bash
# 시드 7의 도로를 주행하며 앞쪽 구간을 계속 생성
./scripts/run_sim.sh track:=procedural seed:=7 mode:=realtime

# 1 m/s 목표 속도로 고정 코스 검증, 화면 녹화 포함
./scripts/run_sim.sh track:=fixed speed_mps:=1.0 frames:=1340

# 동일한 인식 설정으로 카메라가 아래로 3도 틀어졌을 때의 결과 측정
./scripts/run_sim.sh camera_pitch_offset_deg:=3.0 frames:=360
```

인식의 입력은 차체에 고정한 카메라의 **640×480 전방 컬러 영상**입니다. 원본 영상과 동일한 메시지에 픽셀, 프레임 번호, 시각, 재생률을 담습니다. 전처리는 미리 저장한 카메라별 ROI·BEV 보정을 사용합니다. 고정 설정 이후 카메라가 움직이면 그 오차가 그대로 영상에 나타납니다. 원본에 사용한 차선 검출, B-spline 경로 생성과 Pure Pursuit가 이 픽셀로 조향각을 계산합니다. 외부 관찰 화면과 도로의 정답 좌표는 각각 표시와 횡오차 평가에만 사용합니다.

차량은 축간거리 0.55 m의 운동학적 자전거 모델로 움직입니다. 조향은 좌회전이 양수이고, 유효 경로가 사라지면 감속합니다. 타이어 미끄러짐과 실제 구동기의 응답 지연은 이번 모델의 범위 밖입니다. 시뮬레이션 카메라 간격은 42 ms(23.81 Hz)입니다. 한 프레임의 제어 응답이 와야 다음 차량 위치로 진행하며 실제 처리 속도와 지연은 각 실행에서 측정합니다.

결과는 `outputs/sim_…/`에 저장됩니다. 실시간 진단 창과 `diagnostic.mp4`에서는 슬라이딩 윈도우, 생성 경로, 후륜 중심의 최근 주행 궤적, 뒤쪽과 상공에서 본 화면을 같은 프레임에서 확인할 수 있습니다.

| 영상 | 볼 수 있는 내용 |
|---|---|
| `sliding_paths.mp4` | 녹화 종료 후 생성됩니다. 얇은 초록선은 그 프레임에서 저장한 계획, 분홍 점선은 이후 후륜의 실제 궤적입니다. 확대 화면에서 1.7 m 주행 후의 좌우 간격을 cm로 읽을 수 있습니다. |
| `spectator_chase.mp4` | 차량 뒤에서 높이 3.2 m로 내려다보는 추적 화면 |
| `spectator_top.mp4` | 높이 9 m에서 차량 전방 2.7 m를 화면 중심에 둔 상공 화면 |
| `spectator.mp4` | 주행 중 키로 선택한 관찰 시점 |
| `camera.mp4` | 인식에 사용한 전방 컬러 영상 |

`telemetry.csv`에 후륜 위치, 조향, 속도, 횡오차, 처리 시간, 전방 픽셀 해시가 남고 `performance.png`와 `summary.json`에서 실행 전체를 확인할 수 있습니다. 장시간 주행 중 저장 공간이나 연산량을 줄이려면 `record:=false display:=false`로 실행하세요.

실시간 진단 화면은 후륜이 약 1.7 m 전에 생성했던 계획선을 다시 불러와 현재 위치에 겹칩니다. 격자의 초록선에는 이미 지나온 구간의 계획도 남습니다. 표시된 간격은 과거 계획선의 가장 가까운 점에서 후륜까지 잰 거리입니다. 진행 방향의 왼쪽은 양수입니다. 출발 직후처럼 비교할 구간이 없으면 수치를 비워 둡니다. `path_history.png`에서 주행 전체의 두 궤적과 거리별 편차를 볼 수 있습니다. `telemetry.csv`의 `plan_error_cm`은 이 계획 대비 편차이고, `lateral_error_m`은 도로 중앙 대비 편차입니다. 녹화 시 각 프레임에서 생성한 계획 좌표도 `frame_plans.jsonl`로 저장합니다.

GitHub Actions는 원본 녹화의 564프레임을 시뮬레이션 추가 전 커밋(`62d1df3`)의 경로·조향 결과와 비교합니다. 별도 Webots 검사에서는 고정 코스 한 바퀴와 시드 도로를 주행하고, 관찰 시점을 바꿔도 전방 픽셀과 조향이 같은지 확인합니다. 원본 영상 비교는 기존 계산의 재현성 검사입니다. 실제 차량의 횡오차는 녹화만으로 측정할 수 없습니다.

## Ubuntu에서 실행

ROS2 Humble이 `/opt/ros/humble`에 설치된 Ubuntu 22.04에서 실행합니다.

```bash
git clone https://github.com/tjsong1234/Dolbat_Toyproject.git
cd Dolbat_Toyproject
./scripts/run.sh
```

첫 실행은 필요한 apt 의존성을 확인하고, 없으면 설치를 진행합니다. 이때 `sudo` 암호가 필요할 수 있습니다. 이어서 저장소 안의 `ros2_ws`를 빌드하고 전체 영상을 처리합니다. 시스템 Python을 바꾸거나 `.bashrc`를 수정하지 않습니다. **Humble의 시스템 Python 3.10을 사용하며 기존 Windows Python 3.12 가상환경을 복사하지 않습니다.**

이미 clone한 뒤 새 버전을 받을 때는 다음 두 명령이면 됩니다.

```bash
git pull --ff-only
./scripts/run.sh
```

기본 실행은 화면 창 없이 영상을 저장합니다. Ubuntu 데스크톱에서 실행 화면도 보려면 다음처럼 실행합니다.

```bash
./scripts/run.sh --display
```

설치와 실행을 분리하거나 의존성을 미리 확인할 수도 있습니다.

```bash
./scripts/setup_ubuntu.sh
./scripts/setup_ubuntu.sh --check-only
./scripts/run.sh --no-install
```

`run.sh`는 빌드를 매번 호출하지만 바뀐 소스만 갱신합니다. **pull로 코드를 바꾼 뒤에는 `--no-build`를 사용하지 마세요.** 이미 빌드한 같은 코드의 재실행에만 `./scripts/run.sh --no-install --no-build`를 사용할 수 있습니다.

## 노드와 데이터 흐름

```mermaid
flowchart LR
  S[영상 입력] --> P[1주차 전처리·BEV]
  P --> L[2주차 Sliding Window]
  L --> G[3주차 거리 환산·경로]
  G --> C[4주차 Pure Pursuit]
  S --> V[동기화·시각화·저장]
  L --> V
  G --> V
  C --> V
  V -. 프레임 완료 ACK .-> S
```

| 역할 | 처리 내용 | 주요 토픽 |
|---|---|---|
| 영상 입력 | 원본 영상 읽기, 시각·프레임 번호 부여 | `/dolbat/video` |
| 1주차 전처리 | 기존 ROI, BEV, 차선 마스크와 노면 표시 억제 | `/dolbat/preprocessed` |
| 2주차 차선 검출 | Sliding Window, 좌우·부분 관측과 실패 상태 | `/dolbat/lanes`, `/dolbat/sliding_debug` |
| 3주차 경로 생성 | 픽셀→cm, B-spline 중앙선·폭 공동 추정 | `/dolbat/path` |
| 4주차 제어 계산 | 후륜축 좌표 변환, 원 교점 LP, 조향각 | `/dolbat/control` |
| 동기화·저장 | 같은 프레임의 네 화면 합성, CSV·MP4 저장 | `/dolbat/frame_done` |

전처리 이미지 전체를 이후 모든 노드로 계속 복사하지 않습니다. 차선 검출 다음에는 실제 관측과 경로에 필요한 수치 자료를 전달하고, 시각화는 프레임 번호가 같은 원본·검출 화면·경로·제어 결과를 모읍니다. 입력은 완료 ACK를 기준으로 진행 중인 프레임 수를 제한합니다. 처리 속도가 느려지면 기다리며 프레임을 건너뛰지 않습니다.

녹화와 시뮬레이션은 다음 패키지를 공유합니다.

```text
ros2_ws/src/
├── dolbat_core/        # ROS2와 독립된 기존 인지·계획·제어 계산
├── dolbat_interfaces/  # 프레임 번호·상태·수치의 메시지 정의
├── dolbat_pipeline/    # 주차별 ROS2 노드와 launch
└── dolbat_sim/         # 가상 카메라·차량·도로와 측정 기록
```

## 설정과 실행 옵션

기존 ROI·BEV·검출·B-spline 설정과 과제 제공 치수는 `dolbat_core`의 `resources`에 포함합니다. 조향각은 전방 X·왼쪽 Y를 기준으로 **좌회전 +, 우회전 -**이며 도와 라디안을 함께 기록합니다. LD는 1.7m, 축간거리는 0.55m입니다. 후륜축에서 **원본 영상 하단**까지 0.9m라는 제공 값을 사용하며 BEV 하단에 무조건 0.9m를 더하지 않습니다. 영상 중앙과 차량 중심선, BEV 전방축과 차량 heading의 정렬은 가정입니다.

```bash
# 원본 영상 속도로 재생: 기본값
./scripts/run.sh replay_rate:=1.0

# 입력 시각을 유지하고, 완료 ACK가 허용하는 속도로 처리량 측정
./scripts/run.sh replay_rate:=0.0

# 출력 폴더를 명시하고 창 없이 실행
./scripts/run.sh output:="$HOME/dolbat_results/run_01" display:=false

# 진행 중인 프레임 수 제한 조정: 기본 4
./scripts/run.sh max_in_flight:=4
```

원본 영상은 640×480, 24FPS, 564프레임(23.5초)입니다. 저장 영상의 재생 FPS와 실제 파이프라인 처리량은 구분합니다. ROS2의 통신·직렬화 비용이 추가되므로 Windows 단일 프로그램에서 측정한 25.3FPS를 ROS2의 성능이라고 보고하지 않습니다. 실제 ROS2 처리량은 실행 결과의 `summary.json`을 확인하세요.

## 결과 확인

기본 결과는 `outputs/날짜_시간/`에 생성됩니다.

- `01_final_four_panels.mp4`: 원본, BEV Sliding Window, 경계·경로·LP, 조향각의 네 화면
- `02_green_path_control.mp4`: 초록색 경로와 목표점 LP, 조향각
- `records/control.csv`, `records/rear_paths.csv`: 프레임별 목표점·조향각·경로
- `graphs/`, `images/`: 시간 그래프와 대표 실행 화면
- `summary.json`: 프레임 수·실행 상태·측정 처리량

입력·출력의 프레임 수와 순서를 확인하고, 마지막 프레임까지 저장한 뒤 노드들이 종료됩니다. LP가 없거나 검출에 실패하면 상태로 구분하며, 과거 조향각을 정상 결과처럼 재사용하지 않습니다.

## 테스트와 전체 영상 검증

```bash
# 한 번 빌드한 뒤
./scripts/test.sh

# 원본 전체를 ROS2 노드로 처리한 뒤 기준 결과와 비교
./scripts/run.sh replay_rate:=0.0 output:="$PWD/outputs/check"
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
/usr/bin/python3 scripts/verify_ros_run.py --output outputs/check
```

검증기는 같은 Ubuntu/OpenCV 환경에서 ROS 통신 없는 순수 알고리즘 기준을 먼저 만들고, ROS2 결과와 엄격 비교합니다. 564개 프레임의 순서와 누락, 경로·조향각의 수치 차이, LP의 원·선분 관계, 고정 좌표축, 저장한 두 영상의 전체 디코딩을 확인합니다. 기준은 `records/native_reference/`에 저장하며 `windows_comparison.json`에 기존 Windows 결과와의 차이도 별도로 남깁니다. OpenCV·영상 디코더 버전 차이로 관측 픽셀과 관측 구간이 달라질 수 있으므로, Windows와의 차이를 ROS 메시지 손실로 간주하거나 비교 허용 오차를 임의로 늘리지 않습니다.

[GitHub Actions](https://github.com/tjsong1234/Dolbat_Toyproject/actions)는 Ubuntu 22.04 기반 `ros:humble-ros-base-jammy`에서 빌드·테스트·실제 전체 영상 실행을 수행합니다. 실행별 성공 여부와 산출물은 Actions의 로그와 `humble-…-validation` artifact를 확인하세요. 이 검증은 녹화영상 처리 검증이며 실제 차량의 폐루프 추종 성능이나 실시간 카메라의 지연 보장은 아닙니다.

설치·운영 문제는 [Ubuntu 실행 안내](docs/ubuntu_setup.md)를 참고하세요.
