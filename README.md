# Sylvidia 0.1.4 Beta

DaVinci Resolve용 3D Light Scattering OpenFX 플러그인입니다. 장면의 깊이와 카메라 움직임을 분석해서, 빛의 산란(헤이즈), 빛줄기, 가상 조명, 먼지를 화면이 아니라 장면 공간에 놓습니다.

- **Windows**, **macOS** (Apple Silicon, Intel), **Linux** 지원
- GPU 렌더링: NVIDIA는 **CUDA**, Mac은 **Metal**, 그 외에는 **OpenCL**. GPU 처리가 실패하면 그 프레임은 CPU로 렌더합니다. GPU에 아예 연결할 수 없으면 Resolve에 GPU 렌더 실패를 알립니다.
- DaVinci Intermediate, ACES, 카메라 로그, Rec.709 등 15개 색공간을 지원합니다 (기본값 Rec.709 Gamma 2.4). 산란은 scene linear에서 계산합니다. 헤이즈를 더해도 화면의 평균 밝기를 유지합니다.

> 베타 버전입니다. 검증된 범위는 [아래](#검증-상태)를 확인하세요.

**[사용 설명서](docs/MANUAL.md)**: 설치, 장면 분석, 모든 파라미터, 상황별 설정, 문제 해결<br>
**[변경 내역](CHANGELOG.md)**

![예시](docs/preview.jpg)

*자동 테스트에 쓰는 CG 장면입니다. 위: 원본, 3D 헤이즈, 3D 빛줄기. 아래: 가상 조명, 깊이, 포인트 클라우드.*

## 설치

[Actions](../../actions/workflows/build.yml)에서 최신 빌드의 Artifacts에 있는 설치 파일을 받아 실행하고 Resolve를 다시 시작합니다.

| OS | 설치 파일 | 설치되는 폴더 |
|---|---|---|
| Windows | `…-Windows-Setup.exe` | `C:\Program Files\Common Files\OFX\Plugins` |
| macOS 13.4 이상 | `…-macOS.pkg` | `/Library/OFX/Plugins` |
| Linux (Rocky 8 이상) | `sh …-Linux.run` | `/usr/OFX/Plugins` |

설치 파일에는 아직 코드 서명과 Apple 공증이 없어 처음 열 때 경고가 나옵니다. 여는 방법과 제거 방법은 [설명서](docs/MANUAL.md#1-설치)에 있습니다.

## 사용 순서

1. Color 페이지의 노드에 **Sylvidia**를 넣고 **Color Space**를 그 노드에 들어오는 영상의 색공간으로 맞춥니다. 기본값은 Rec.709 Gamma 2.4입니다.
2. **Analyze Scene**을 누릅니다. 타임라인에서 쓴 구간의 깊이, 카메라 경로, 포인트 클라우드를 계산해서 디스크에 저장합니다.
   누르기 전에도 현재 프레임 기준으로 미리 볼 수 있습니다.
3. **Display**를 `Light Sources`로 바꾸고 **Light Source Threshold**로 빛나는 부분만 남깁니다. 광원이 없는 장면은 **Motivation**을 `Ambient`로 둡니다.
4. **Density**, **Airlight Luminance / Falloff**로 헤이즈를 잡고, 필요하면 Volumetric Light, Virtual Light, Air Texture, Dust를 더합니다.
5. `Point Cloud` 화면이나 **Inset View**로 조명 위치와 Haze Bounds를 확인합니다. Inset View는 최종 렌더 전에 끕니다.

위치 값(X, Y, Depth)은 분석한 첫 프레임의 화면 기준입니다. X와 Y는 0에서 1까지가 화면 안쪽이고, Depth는 0이 가장 가까운 곳, 1이 가장 먼 곳입니다. 창문으로 빛이 들어오게 하려면 광원을 창문 뒤(Depth 1 이상)에 둡니다.

Resolve의 Depth Map처럼 외부에서 만든 깊이를 쓰려면 노드에 OFX 입력을 추가해 연결하고 **Depth Source**를 `External`로 바꿉니다.

## 동작 방식

| 단계 | 방법 |
|---|---|
| 깊이 | Depth Anything V2 Small을 ONNX Runtime으로 실행하고, 원본 해상도 색을 따라 경계를 다시 맞춥니다. `Finest`는 전체 화면 결과에 9개 타일의 세부를 더합니다. |
| 안정화 | 추적한 점들의 3D 위치에 매 프레임의 깊이를 맞춰 깜박임을 없앱니다. 스케일과 오프셋을 먼저 맞추고, 남는 차이는 영역별로 보정합니다. 이어서 앞뒤 프레임을 움직임을 제외하고 평균합니다. |
| 카메라 | Lucas-Kanade 추적과 슬라이딩 윈도 번들 조정. 렌즈 화각도 움직임에서 추정합니다. |
| 3D 헤이즈 | 밝은 표면을 점광원 무리로 묶고, 시선 위의 산란을 보이는 표면까지 해석적으로 적분합니다. 그래서 앞쪽 물체 위로 빛이 새지 않고, 화면 밖으로 나간 광원의 빛도 남습니다. |
| 3D 빛줄기 | 시선을 따라가며 각 지점에서 광원 쪽으로 깊이 버퍼를 추적합니다. 창문은 빛을 통과시키고 물체는 그림자를 만듭니다. |

커널은 [`SyKernels.h`](src/kernels/SyKernels.h) 하나로 작성되어 CUDA, Metal, OpenCL, CPU가 같은 식을 계산합니다.

장면 분석은 깊이 네트워크를 최대 12프레임 간격의 기준 프레임에서만 실행하고, 그 사이 프레임은 화면의 움직임을 따라 앞뒤 기준 프레임의 깊이를 옮겨 섞습니다. 장면이 바뀌거나 움직임이 크면 기준 프레임이 촘촘해집니다.

깊이 네트워크는 Windows에서 DirectML, Mac에서 CoreML, Linux에서 CPU로 실행됩니다. NVIDIA에서 깊이 추정도 CUDA로 돌리려면 [`scripts/add_cuda_depth.py`](scripts/add_cuda_depth.py)로 약 2GB의 라이브러리를 추가합니다.

## 알아둘 점

- 분석은 장면이 고정되어 있다고 가정합니다. 카메라와 따로 움직이는 광원은 3D 헤이즈에 정확히 반영되지 않으니 Screen Space를 쓰세요.
- 깊이는 한 대의 카메라 영상에서 추정한 상대값입니다. 실제 거리가 아니며, 유리와 거울에서는 틀릴 수 있습니다.
- 분석 결과는 노드마다 `%LOCALAPPDATA%\Sylvidia\Cache`, `~/Library/Caches/Sylvidia`, `~/.cache/Sylvidia`에 저장됩니다. 다른 위치를 쓰려면 환경 변수 `SYLVIDIA_CACHE`를 지정합니다. **Clear Analysis**는 이 노드를 복사한 노드가 함께 쓰는 결과도 지웁니다.
- 분석 후 상태에 `Every frame was the same picture`가 나오면 정지 화면이거나, Resolve가 다른 시간의 프레임을 주지 않은 것입니다. 움직이는 클립에서 나오면 알려 주세요.
- 문제가 생기면 캐시 폴더의 `sylvidia.log`를 보내 주세요. 어떤 GPU로 렌더했는지, Resolve가 알려 준 프레임 범위, 오류가 기록됩니다. 다른 파일에 기록하려면 환경 변수 `SYLVIDIA_LOG`에 경로를 지정합니다.

## 검증 상태

**실제 DaVinci Resolve 안에서는 아직 어떤 OS에서도 실행해 보지 않았습니다.** 아래 결과는 OpenFX 규약대로 플러그인을 불러와 분석과 렌더를 실행하는 테스트 호스트에서 확인한 것입니다.

| 환경 | 확인한 것 | 아직 확인하지 않은 것 |
|---|---|---|
| Windows (Server 2022) | 빌드, 플러그인 로딩, 분석, CPU 렌더 | CUDA와 OpenCL 렌더, DirectML 깊이 추정 (테스트 장비에 GPU가 없음) |
| macOS 15 (Apple Silicon) | 빌드, 플러그인 로딩, 분석, CoreML 깊이 추정, **Metal 렌더가 CPU 결과와 일치** (가상 머신의 GPU) | Intel Mac에서의 실행 (빌드만 확인), Apple 공증 |
| Linux (AlmaLinux 8) | 빌드, 플러그인 로딩, 분석, CPU 렌더 | 실제 GPU에서의 CUDA와 OpenCL 렌더 |
| OpenCL | CPU용 구현(PoCL)에서 CPU 결과와 일치 | AMD와 Intel GPU |
| CUDA | 커널이 NVIDIA 어셈블러를 통과함. API 호출 순서는 모의 드라이버로 확인 | **실제 NVIDIA GPU에서의 실행**, CUDA 깊이 추정 |

카메라 경로와 깊이 안정화는 정답을 아는 CG 장면으로만 수치를 검사했습니다. 실사 클립에서의 정확도와 Resolve Depth Map과의 비교는 아직 측정하지 않았습니다.

## 빌드

CMake 3.20 이상과 C++17 컴파일러가 필요합니다. Windows에서는 설치 파일을 만드는 [NSIS 3](https://nsis.sourceforge.io)도 설치합니다 (`winget install NSIS.NSIS`). CUDA SDK는 필요 없습니다. ONNX Runtime과 깊이 모델은 해시를 확인하며 내려받습니다.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

빌드가 끝나면 그 운영체제용 설치 파일이 `build/installer`에 생깁니다. 필요 없으면 `-DSYLVIDIA_INSTALLER=OFF`를 붙입니다. macOS에서 서명하려면 환경 변수 `SYLVIDIA_SIGN_APP`과 `SYLVIDIA_SIGN_PKG`에 Developer ID 인증서 이름을 넣고 빌드합니다.

커널을 고친 뒤에는 `pip install nvidia-cuda-nvrtc-cu11==11.8.89`를 하고 `python3 scripts/gen_ptx.py`로 PTX를 다시 만들어야 합니다.

`ofxhost`는 Resolve 없이 플러그인을 실행하는 작은 호스트입니다.

```sh
build/ofxhost build/Sylvidia.ofx.bundle/Contents/Linux-x86-64/Sylvidia.ofx --gpu opencl --press analyze --frame 10 --set view=1 --out depth.ppm
```

외부 구성 요소와 라이선스는 [THIRD_PARTY.md](THIRD_PARTY.md)에 있습니다.
