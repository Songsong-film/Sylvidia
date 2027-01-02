# Sylvidia 0.1.5 Beta 사용 설명서

DaVinci Resolve에서 장면 안에 헤이즈, 빛줄기, 가상 조명, 먼지를 놓는 OpenFX 플러그인입니다.

> **베타 버전입니다.** 아직 실제 DaVinci Resolve 안에서 실행해 확인하지 못했습니다. 이 설명서는 플러그인 코드와 자체 테스트 프로그램의 결과를 바탕으로 썼고, 이미지도 테스트용 CG 장면을 그 프로그램으로 렌더한 것입니다. Resolve에서 메뉴 위치나 표시가 조금 다를 수 있습니다. 확인된 범위는 [README](../README.md#검증-상태)에 있습니다.

## 목차

1. [설치](#1-설치)
2. [처음 써 보기](#2-처음-써-보기)
3. [장면 분석](#3-장면-분석)
4. [화면 종류](#4-화면-종류)
5. [파라미터](#5-파라미터)
6. [상황별 설정](#6-상황별-설정)
7. [외부 깊이 쓰기](#7-외부-깊이-쓰기)
8. [렌더와 프로젝트 이동](#8-렌더와-프로젝트-이동)
9. [문제 해결](#9-문제-해결)

## 1. 설치

GitHub의 [빌드 페이지](https://github.com/Songsong-film/Sylvidia/actions/workflows/build.yml)에서 최신 빌드를 열고, 아래쪽 Artifacts에서 운영체제에 맞는 설치 파일을 받습니다. GitHub 로그인이 필요합니다. Resolve를 종료하고 설치한 다음 다시 시작합니다.

| OS | 설치 파일 | 설치 방법 |
|---|---|---|
| Windows | `Sylvidia-…-Windows-Setup.exe` | 더블클릭합니다. |
| macOS 13.4 이상 | `Sylvidia-…-macOS.pkg` | 더블클릭합니다. |
| Linux (Rocky 8 이상) | `Sylvidia-…-Linux.run` | 터미널에서 `sh Sylvidia-…-Linux.run`을 실행합니다. |

설치 파일에는 아직 개발자 서명이 없어서 처음 열 때 경고가 나옵니다.

- **Windows**: `Windows의 PC 보호` 창이 나오면 **추가 정보**, **실행**을 차례로 누릅니다.
- **macOS**: 열 수 없다는 창이 나오면 닫고, **시스템 설정 > 개인정보 보호 및 보안**을 아래로 내려 **그래도 열기**를 누릅니다.

새 버전은 그대로 덮어 설치하면 됩니다. 이전 버전은 교체되고 장면 분석 결과는 유지됩니다. `add_cuda_depth.py`로 추가한 CUDA 라이브러리는 함께 지워지니 다시 실행해야 합니다.

**지울 때**

| OS | 방법 |
|---|---|
| Windows | **설정 > 앱**에서 Sylvidia를 제거합니다. |
| macOS | 터미널에서 `sudo rm -rf /Library/OFX/Plugins/Sylvidia.ofx.bundle` |
| Linux | `sh Sylvidia-…-Linux.run --uninstall` |

분석 결과는 [캐시 폴더](#캐시-폴더)에 따로 남습니다.

플러그인은 Windows의 `C:\Program Files\Common Files\OFX\Plugins`, macOS의 `/Library/OFX/Plugins`, Linux의 `/usr/OFX/Plugins`에 설치됩니다.

버전은 파라미터 맨 아래 **More (version 0.1.5 Beta)** 그룹의 이름에서 확인합니다.

## 2. 처음 써 보기

1. Color 페이지에서 노드를 하나 추가하고 Effects 목록에서 **Sylvidia**를 끌어다 놓습니다.
2. **Color Space**를 그 노드에 들어오는 영상의 색공간으로 맞춥니다. 기본값은 Rec.709 Gamma 2.4입니다. 로그 영상이 그대로 들어온다면 반드시 바꿔야 합니다. 이 설정이 틀리면 광원 선택과 밝기가 모두 어긋납니다.
3. **Will Analyze**의 프레임 수가 타임라인의 클립 길이와 맞는지 보고 **Analyze Scene**을 누르고 끝날 때까지 기다립니다. 진행 창에서 취소할 수 있습니다.
4. **Display**를 `Light Sources`로 바꿉니다. 창문이나 전등만 남을 때까지 **Light Source Threshold**를 조절합니다. 밝은 광원이 없는 장면이면 **Motivation**을 `Ambient`로 둡니다.
5. **Display**를 `Final`로 되돌리고 **Density**와 **Airlight Luminance**로 헤이즈의 양을 잡습니다. 처음에는 영상의 밝기를 바꾸지 않으므로, 광원이 적은 장면에서는 변화가 작습니다.
6. 필요하면 Volumetric Light, Virtual Light, Air Texture, Dust를 더합니다.

깊이는 분석하지 않아도 나옵니다. 기본값인 `Live`는 보고 있는 프레임의 깊이를 바로 추정하고, 앞서 본 프레임들과 이어지도록 맞춥니다. 다만 분석하기 전에는 카메라가 고정된 것으로 보므로, 카메라가 움직이는 장면에서는 빛이 화면을 따라다닐 수 있습니다. 빛을 장면에 고정하려면 분석하세요.

![기본 결과 여섯 가지](preview.jpg)

*위: 원본, 3D 헤이즈, 3D 빛줄기. 아래: 가상 조명, 깊이, 포인트 클라우드.*

## 3. 장면 분석

**Analyze Scene**은 타임라인에서 쓴 구간의 모든 프레임에서 깊이를 구하고, 화면 속 점들을 추적해 카메라 경로와 3D 위치를 구합니다. 이 결과로 빛을 장면에 고정합니다.

분석한 뒤에도 **Depth Source**는 `Live`로 남습니다. 이때는 분석한 카메라 경로와 광원만 쓰고, 깊이는 프레임마다 새로 추정합니다. 분석한 깊이를 쓰려면 **Depth Source**를 `Stable (analyzed)`로 바꾸세요. 둘의 차이는 다음과 같습니다.

| | Live | Stable |
|---|---|---|
| 깊이 추정 | 렌더할 때 프레임마다 | 분석할 때 한 번 |
| 재생 속도 | 느림 | 빠름 |
| 깊이를 맞추는 기준 | 앞서 본 프레임 | 분석한 구간의 앞뒤 프레임 |

다시 분석해야 하는 경우는 다음과 같습니다.

- **Color Space**, **Depth Detail**, **Camera Motion**, **Frames**, **Lens FOV**, **Far/Near Ratio**를 바꿨을 때
- 앞 노드에서 영상을 크게 바꿨거나 클립을 교체했을 때
- 분석한 범위 밖의 프레임을 쓸 때

그 밖의 파라미터는 다시 분석하지 않아도 됩니다. `Stable`에서도 분석 범위 밖의 프레임은 `Live`처럼 그 자리에서 추정합니다.

### 상태 읽기

| 표시 | 예 | 뜻 |
|---|---|---|
| **Status** | `Done in 12 s` | 지금 상태. 끝났으면 걸린 시간이 나옵니다. |
| **Will Analyze** | `91-241 (151 fr)` | Analyze Scene을 누르면 분석할 첫 프레임, 마지막 프레임, 프레임 수 |
| **Analyzed** | `91-241 (151 fr)` | 저장되어 있는 분석의 프레임 |
| **Depth Device** | `CoreML` | 깊이 추정을 실행한 장치. `CUDA`, `DirectML`, `CoreML`, `CPU (slow)` 중 하나입니다. **효과를 렌더하는 GPU와는 별개입니다.** |

Status에는 다음 문구가 나올 수 있습니다.

- `Cut changed: analyze`: 타임라인에서 클립을 늘려서, 분석하지 않은 프레임이 쓰입니다. 다시 분석하세요.
- `Analyze again`: 저장된 분석이 이 컴퓨터에 없거나 이전 버전의 것입니다.
- `Set Custom Range`: 쓰인 구간을 알 수 없어 물어봤을 때 전체 분석을 거절했습니다. `Custom Range`로 범위를 넣으세요.
- `Stopped: see details`: 오류로 멈췄습니다.
- `Done, but all same`: 모든 프레임이 같은 그림이었습니다. 정지 화면이 아니라면 알려 주세요.

**Show Details**를 누르면 분석한 구간을 어떻게 정했는지, 깊이 추정이 느린 이유, 단계별로 걸린 시간, 사용한 화각(FOV), 추적 오차(작을수록 좋습니다), 효과를 렌더한 장치, 오류 내용, 로그 파일의 위치가 창에 나옵니다.

### 분석할 구간

**Frames**가 `Used in Timeline`이면 타임라인에서 쓴 구간만 분석합니다. 렌더할 때 핸들을 붙이거나 나중에 클립을 조금 늘릴 수 있다면 **Handles**에 프레임 수를 넣으세요. 앞뒤로 그만큼 더 분석하며, 원본에 없는 프레임은 넘지 않습니다. Resolve의 렌더 설정에 있는 핸들 값은 플러그인이 읽을 수 없어서 직접 넣어야 합니다.

누르기 전에 **Will Analyze**의 프레임 수가 타임라인의 클립 길이와 맞는지 확인하세요. 원본 전체의 길이가 나온다면 Resolve가 쓰인 구간을 알려 주지 않은 것입니다. 이때 300프레임이 넘으면 분석하기 전에 전체를 분석할지 묻습니다. 클립을 처음부터 끝까지 한 번 재생하고 **Show Details**를 누르면 범위를 다시 확인합니다. 그래도 같으면 `Custom Range`로 범위를 직접 넣으세요.

### 분석이 잘 되는 장면

- 카메라가 옆이나 앞으로 움직여 앞뒤 물체가 서로 다르게 움직이는 장면이 가장 좋습니다.
- 카메라가 제자리에서 돌기만 하면 거리의 단서가 없어, 깊이 추정 결과에 의존합니다.
- 화면 대부분이 움직이는 인물이나 물, 연기이면 카메라 경로가 틀릴 수 있습니다. `Point Cloud` 화면에서 벽과 바닥이 겹치지 않고 하나로 보이는지 확인하세요.
- 유리, 거울, 하늘의 깊이는 틀릴 수 있습니다. 깊이는 실제 거리가 아니라 상대값입니다.

## 4. 화면 종류

![화면 여섯 가지](manual-display.jpg)

*위: Final, Depth, Normals. 아래: Light Sources, Scattered Light Only, Point Cloud.*

| Display | 용도 |
|---|---|
| `Final` | 최종 결과 |
| `Depth` | 깊이. 가까운 곳이 흰색이며 Near Limit과 Far Limit이 반영됩니다. |
| `Normals` | 표면의 방향. 깊이의 굴곡과 경계를 확인합니다. |
| `Light Sources` | 광원으로 잡힌 부분만 표시 |
| `Scattered Light Only` | 원본에 더해지는 빛만 표시 |
| `Point Cloud` | 장면의 3D 모습, 카메라 경로, 조명 위치, Haze Bounds |

## 5. 파라미터

범위는 슬라이더의 범위입니다. 밝기나 위치 같은 일부 항목은 숫자를 직접 입력해 더 큰 값을 넣을 수 있습니다. 소수 값 슬라이더와 색에는 키프레임을 줄 수 있고, 선택 메뉴와 체크박스, 정수 값에는 줄 수 없습니다. 지금 설정에서 쓰이지 않는 항목은 대부분 회색으로 잠깁니다.

### 위치 값

광원과 조명의 X, Y, Depth는 **분석한 첫 프레임의 화면**을 기준으로 합니다. X는 0이 왼쪽 끝, 1이 오른쪽 끝입니다. Y는 0이 아래쪽 끝, 1이 위쪽 끝입니다. Depth는 0이 가장 가까운 곳, 1이 가장 먼 곳입니다. 0보다 작거나 1보다 크면 화면 밖이나 배경 뒤에 놓입니다.

### 맨 위 항목

| 항목 | 기본값 | 범위 | 하는 일 |
|---|---|---|---|
| **Color Space** | Rec.709 Gamma 2.4 | 선택 | 노드에 들어오는 영상의 색공간입니다. 산란은 이 설정으로 영상을 scene linear로 바꿔 계산하고 같은 색공간으로 되돌립니다. 분석한 뒤에 바꾸면 광원 밝기를 어림해서 보여 주므로 다시 분석하세요. |
| **Scatter Space** | World Space (3D) | 선택 | `World Space (3D)`는 빛과 공기를 장면에 고정합니다. `Screen Space (2D)`는 화면 기준이며 분석 없이도 쓸 수 있습니다. |
| **Display** | Final | 선택 | 노드가 내보내는 화면입니다. [화면 종류](#4-화면-종류)를 보세요. |
| **Inset View** | Off | 선택 | 오른쪽 아래에 작은 화면을 하나 더 띄웁니다. **출력에도 그대로 찍히니 최종 렌더 전에 끕니다.** |
| **Quality** | Standard (1/2) | 선택 | 산란을 계산하는 해상도입니다. 경계는 항상 원본 해상도의 깊이를 따릅니다. |
| **Mix** | 1 | 0 ~ 1 | 원본과 섞는 비율입니다. 0이면 원본 그대로입니다. |

지원하는 색공간은 DaVinci WG/Intermediate, ACEScct, ACEScc, ACEScg, Rec.709(Gamma 2.4, 2.2, Linear), sRGB, Rec.2020 Gamma 2.4, ARRI LogC3(EI 800)과 LogC4, Sony S-Log3, Panasonic V-Log, RED Log3G10, Blackmagic Film Gen 5입니다.

0.1.1까지의 프로젝트를 열면 Color Space는 저장된 값과 관계없이 Rec.709 Gamma 2.4가 됩니다. 로그 영상에 쓰던 노드라면 다시 골라 주세요.

### Scene Analysis

| 항목 | 기본값 | 범위 | 하는 일 |
|---|---|---|---|
| **Analyze Scene** | - | 버튼 | 쓰인 구간의 깊이, 카메라 경로, 포인트 클라우드를 계산해 디스크에 저장합니다. |
| **Status**<br>**Will Analyze**<br>**Analyzed**<br>**Depth Device** | - | 표시 | 분석 상태와 프레임 범위를 보여 줍니다. [상태 읽기](#상태-읽기)를 보세요. |
| **Show Details** | - | 버튼 | 마지막 분석의 자세한 내용과 로그 파일의 위치를 창으로 보여 줍니다. |
| **Camera Motion** | Handheld / Complex | 선택 | `Handheld / Complex`는 추적한 그대로, `Smooth`는 경로를 부드럽게 다듬습니다. `Locked Off`는 카메라가 움직이지 않는다고 보고 깊이만 안정화합니다. 고정된 카메라는 대개 자동으로 알아보지만, 그래도 빛이 흔들리면 직접 고릅니다. 분석할 때 쓰입니다. |
| **Frames** | Used in Timeline | 선택 | `Used in Timeline`은 타임라인에서 쓴 구간, `Whole Clip`은 원본 전체, `Custom Range`는 First Frame과 Last Frame 사이만 분석합니다. [분석할 구간](#분석할-구간)을 보세요. |
| **Handles** | 0 | 0 ~ 1000 | `Used in Timeline`에서 앞뒤로 더 분석할 프레임 수입니다. |
| **First Frame**<br>**Last Frame** | 0<br>100 | 0 ~ 1000000 | `Custom Range`의 첫 프레임과 마지막 프레임입니다. 클립의 프레임 번호는 `Whole Clip`을 골랐을 때 **Will Analyze**에서 볼 수 있습니다. |
| **Lens FOV (0 = Auto)** | 0 | 0 ~ 120 | 렌즈의 수평 화각(도)입니다. 0이면 카메라 움직임에서 추정하고, 단서가 부족하면 50도로 둡니다. 렌즈를 알면 직접 넣는 편이 정확합니다. 분석할 때 쓰입니다. |
| **Far/Near Ratio (0 = Auto)** | 0 | 0 ~ 100 | 가장 먼 배경이 가장 가까운 물체보다 몇 배 먼지입니다. 0이면 자동입니다. 카메라가 움직이면 분석이 이 값을 다시 맞춥니다. |
| **Smooth Camera Path** | 0 | 0 ~ 1 | 분석한 카메라 경로에 남은 떨림을 줄입니다. 다시 분석하지 않아도 바로 적용됩니다. |
| **Clear Analysis** | - | 버튼 | 저장된 분석을 지웁니다. 이 노드를 복사해 만든 노드도 같은 분석을 쓰므로 함께 사라집니다. |

### Depth

| 항목 | 기본값 | 범위 | 하는 일 |
|---|---|---|---|
| **Depth Source** | Live (per frame) | 선택 | `Stable`은 분석한 깊이, `Live`는 현재 프레임에서 바로 추정한 깊이, `External`은 두 번째 입력의 깊이를 씁니다. `Off`는 화면 전체를 같은 거리로 봅니다. |
| **Depth Detail** | Fine | 선택 | 깊이 추정의 해상도입니다. `Standard`는 `Fine`보다 두 배 가까이 빠르지만 얼굴과 옷의 굴곡이 덜 나옵니다. `Finest (tiled)`는 화면을 겹치는 타일로 나눠 세부를 더하며 `Standard`보다 10배쯤 오래 걸립니다. 바꾼 뒤에는 다시 분석합니다. |
| **Edge Refinement** | 0.6 | 0 ~ 1 | 깊이의 경계를 원본 영상의 경계에 맞춥니다. |
| **Deflicker Strength** | 0.5 | 0 ~ 1 | 깊이의 깜박임을 줄입니다. `Live`에서는 앞서 본 프레임들과, `Stable`에서는 분석한 앞뒤 두 프레임씩과 평균합니다. |
| **Deflicker Threshold** | 0.08 | 0.005 ~ 0.5 | 이보다 큰 차이는 움직임으로 보고 평균에서 뺍니다. 움직이는 물체 뒤에 잔상이 보이면 낮춥니다. |
| **Near Limit**<br>**Far Limit** | 0<br>1 | 0 ~ 1 | 깊이의 시작과 끝을 다시 정합니다. 2D와 `Ambient`에서는 Near보다 가까운 곳에 공기 산란이 생기지 않습니다. **3D `Highlights`의 광원 빛은 이 값으로 잘리지 않으니** Haze Bounds를 쓰세요. |
| **Near Limit Fade** | 1 | 0.1 ~ 4 | Near Limit 뒤에서 헤이즈가 늘어나는 모양입니다. 1보다 크면 더 천천히 시작합니다. |
| **Soften** | 0 | 0 ~ 1 | 깊이 맵을 흐리게 합니다. |
| **Contract / Expand** | 0 | -1 ~ 1 | 깊이 맵에서 앞쪽 물체의 영역을 넓히거나(+) 좁힙니다(-). 경계에 띠가 남을 때 씁니다. |
| **External Channel** | RGB | 선택 | 외부 깊이를 읽을 채널입니다. |
| **External: Near Is White** | 켬 | 켬/끔 | 외부 깊이에서 가까운 곳이 흰색이면 켭니다. |
| **External: Inverse Depth** | 켬 | 켬/끔 | Resolve의 Depth Map 같은 AI 깊이면 켜고, 3D 프로그램에서 뽑은 거리 패스면 끕니다. |
| **Depth to Alpha** | 끔 | 켬/끔 | 깊이를 알파 채널로 내보냅니다. 가까운 곳이 흰색입니다. |

### Light Scattering

![헤이즈 설정 비교](manual-haze.jpg)

*위: Airlight Falloff 0, Airlight Falloff 1, Density 2.5. 아래: Air Texture Strength 1.2, Haze / Smoke (Airlight Luminance 0.2), Ambient.*

| 항목 | 기본값 | 범위 | 하는 일 |
|---|---|---|---|
| **Motivation** | Highlights | 선택 | `Highlights`는 화면에 보이는 밝은 광원의 빛을 퍼뜨립니다. `Ambient`는 광원이 없는 장면에서 화면 전체의 빛을 퍼뜨립니다. |
| **Light Source Threshold** | 0.5 | -4 ~ 6 | 이보다 밝아야 광원으로 봅니다. 중간 회색을 0으로 하는 스톱 단위입니다. |
| **Threshold Softness** | 1.5 | 0 ~ 4 | 광원으로 넘어가는 구간의 폭(스톱)입니다. |
| **Source Near Limit** | 0 | 0 ~ 1 | 이 깊이보다 가까운 밝은 물체는 광원에서 뺍니다. 앞쪽의 흰 옷이나 자막을 제외할 때 씁니다. |
| **Density** | 1 | 0 ~ 4 | 공기 중 헤이즈의 양입니다. 공기 산란, 빛줄기, 가상 조명이 함께 변합니다. 0으로 해도 Halo는 남습니다. |
| **Extinction** | 0.35 | 0 ~ 2 | 헤이즈가 뒤쪽 영상을 가려 어둡게 하는 정도입니다. Hold Exposure가 1이면 더해진 빛만큼만 적용되고, 이 값이 상한이 됩니다. |
| **Hold Exposure** | 1 | 0 ~ 1 | 1이면 헤이즈와 Halo를 더해도 화면의 평균 밝기를 원본과 같게 유지합니다. 0이면 밝기를 맞추지 않습니다. 직접 더한 조명(Virtual Light, Volumetric Light)과 Dust는 그대로 화면을 밝게 합니다. |
| **Depth Response** | 0.6 | 0.1 ~ 3 | 거리에 따라 헤이즈가 쌓이는 모양입니다. 1보다 작으면 카메라 가까이부터, 크면 배경 쪽에 쌓입니다. 3D `Highlights`에서는 Extinction에만 영향을 줍니다. |
| **Airlight Luminance** | 2 | 0 ~ 4 | 광원 주변에 퍼지는 빛의 밝기입니다. |
| **Airlight Falloff** | 0.35 | 0 ~ 1 | 낮으면 빛이 공간 전체로 퍼지고, 높으면 광원 가까이에 머뭅니다. |
| **Halo Luminance**<br>**Halo Falloff** | 0.25<br>0.35 | 0 ~ 2<br>0 ~ 1 | 밝은 부분에 바로 붙는 좁은 번짐의 밝기와 크기입니다. Falloff가 높을수록 작아집니다. |
| **Particle Type (3D)** | Uniform | 선택 | 공기 입자의 종류입니다. `Uniform`은 모든 방향으로 고르게, `Fine Mist`는 앞뒤로 조금 더, `Haze / Smoke`는 광원을 마주 볼 때 가장 강하게 빛납니다. 3D의 공기 산란, 빛줄기, Virtual Light에 모두 적용됩니다. **`Haze / Smoke`는 광원 쪽을 볼 때 훨씬 밝아지므로 Airlight Luminance를 0.2 정도로 낮추고, 빛줄기와 Virtual Light를 쓰고 있으면 각각의 Luminance도 함께 낮추세요.** |
| **Saturation** | 1 | 0 ~ 2 | 공기 산란과 Virtual Light의 채도입니다. Halo와 빛줄기에는 영향을 주지 않습니다. |
| **Airlight Color**<br>**Airlight Temperature**<br>**Airlight Tint**<br>**Airlight RGB** | Use Scene<br>5600<br>0<br>흰색 | 선택<br>1700 ~ 15000<br>-1 ~ 1<br>색상 | 공기 산란의 색입니다. `Use Scene`은 광원의 색을 그대로 씁니다. **`Color Temperature`나 `RGB`로 바꾸면 Virtual Light의 빛도 이 색을 따릅니다.** |

### Air Texture

공기의 농도를 고르지 않게 만듭니다. 헤이즈와 빛줄기에 함께 적용됩니다.

| 항목 | 기본값 | 범위 | 하는 일 |
|---|---|---|---|
| **Strength** | 0 | 0 ~ 2 | 공기의 불균일함입니다. 0이면 꺼집니다. |
| **Pivot** | 0.5 | 0 ~ 1 | 짙은 곳과 맑은 곳의 균형입니다. 올리면 전체가 맑아지고, 내리면 짙어집니다. |
| **Scale** | 1 | 0.1 ~ 4 | 무늬의 크기입니다. |
| **Large Pockets** | 0.3 | 0 ~ 1 | 크고 느린 농도 변화입니다. |
| **Wisps** | 0.2 | 0 ~ 1 | 실처럼 가는 연기입니다. |
| **Swirl** | 0.4 | 0 ~ 1 | 무늬가 말리는 정도입니다. |
| **Angle** | 0 | -180 ~ 180 | 무늬의 방향(도)입니다. |
| **Near Fade** | 0.1 | 0 ~ 1 | 렌즈 가까이에서 무늬를 약하게 합니다. |
| **Seed** | 1 | 0 ~ 1000 | 무늬를 다른 모양으로 바꿉니다. |
| **Flow Speed** | 0.3 | 0 ~ 3 | 공기가 흐르는 속도입니다. |
| **Flow X**<br>**Flow Y**<br>**Flow Z** | 1<br>0.1<br>0 | -1 ~ 1 | 흐르는 방향입니다. 오른쪽, 위, 카메라에서 멀어지는 쪽이 +입니다. |
| **Evolution** | 0.3 | 0 ~ 3 | 무늬의 모양이 스스로 변하는 속도입니다. |
| **Vortex Rate**<br>**Vortex Center Depth** | 0<br>0.5 | -3 ~ 3<br>0 ~ 1 | 세로축을 중심으로 공기를 돌리는 속도와 그 축의 깊이입니다. |

### Volumetric Light

![빛과 먼지 설정 비교](manual-light.jpg)

*위: Angular, Break Up Rays 1, Spot Light. 아래: Virtual Light와 Mark Sources, Dust 1, Haze Bounds.*

#### 빛줄기 방식

| Mode | 설명 |
|---|---|
| `Point Source` | 화면 속 밝은 부분의 빛이 한 점에서 퍼져 나오는 것처럼 빛줄기를 만듭니다. |
| `Angular` | 화면 속 밝은 부분의 빛이 햇빛처럼 한 방향으로 나란히 들어옵니다. |
| `Spot Light (3D)` | 화면의 광원과 상관없는 새 조명입니다. 물체가 빛을 막아 그림자가 생깁니다. |

`Point Source`와 `Angular`는 **광원으로 잡힌 밝은 부분이 있어야** 보입니다. 3D에서는 빛이 지나는 창문이나 전등이 지금 화면 안에 있어야 하며, 화면 밖으로 나가면 그 빛줄기도 사라집니다. 3D 헤이즈는 광원이 화면 밖으로 나가도 남습니다.

| 항목 | 기본값 | 범위 | 하는 일 |
|---|---|---|---|
| **Mode** | Off | 선택 | [빛줄기 방식](#빛줄기-방식)을 보세요. |
| **Luminance** | 1 | 0 ~ 5 | 빛줄기의 밝기입니다. Density와 곱해집니다. |
| **Source X**<br>**Source Y**<br>**Source Depth (3D)** | 0.5<br>1.1<br>1.1 | -0.5 ~ 1.5<br>-0.5 ~ 1.5<br>0 ~ 1.5 | `Point Source`와 `Spot Light`의 위치입니다. Depth는 3D와 `Spot Light`에서만 쓰입니다. |
| **Aim X (Spot)**<br>**Aim Y (Spot)**<br>**Aim Depth (Spot)** | 0.5<br>0.2<br>0.5 | -0.5 ~ 1.5<br>-0.5 ~ 1.5<br>0 ~ 1.5 | `Spot Light`가 바라보는 지점입니다. |
| **Cone Angle (Spot)**<br>**Cone Softness (Spot)** | 35<br>0.4 | 1 ~ 150<br>0 ~ 1 | `Spot Light`가 퍼지는 각도(도)와 가장자리의 부드러움입니다. |
| **Angle (2D)** | 60 | -180 ~ 180 | 2D `Angular`에서 빛이 오는 방향(도)입니다. 0은 오른쪽, 90은 위쪽입니다. |
| **Pitch (3D)**<br>**Yaw (3D)** | 35<br>20 | -90 ~ 90<br>-180 ~ 180 | 3D `Angular`에서 빛의 높이와 방향(도)입니다. Yaw 0은 장면 뒤쪽, 180은 카메라 뒤쪽입니다. |
| **Length** | 0.6 | 0.01 ~ 2 | 빛줄기가 닿는 거리입니다. 2D와 3D `Angular`에서 쓰입니다. |
| **Decay** | 1.5 | 0 ~ 8 | 멀어질수록 빛이 약해지는 정도입니다. |
| **Spread (2D)** | 0.2 | 0 ~ 1 | 2D에서 빛줄기가 멀어지며 퍼지는 정도입니다. |
| **Obstruction** | 0.5 | 0 ~ 1 | 물체가 빛을 막는 정도입니다. 2D에서는 앞쪽 물체 위의 빛줄기를 줄이고, 3D에서는 물체의 두께를 두껍게 봅니다. |
| **Source Proximity Limit** | 1 | 0.01 ~ 1 | `Point Source`에서 광원 위치와 이 거리 안에 있는 밝은 부분만 빛줄기를 만듭니다. 1이면 제한이 없습니다. |
| **Break Up Rays** | 0 | 0 ~ 1 | 나뭇잎이나 구름을 지난 것처럼 빛줄기를 쪼갭니다. |
| **Break Up Scale**<br>**Break Up Softness**<br>**Break Up Speed** | 1<br>0.5<br>0 | 0.1 ~ 4<br>0 ~ 1<br>0 ~ 2 | 틈의 크기, 가장자리의 부드러움, 움직이는 속도입니다. |
| **Ray Color**<br>**Ray Temperature**<br>**Ray Tint**<br>**Ray RGB** | Use Scene<br>5600<br>0<br>흰색 | 선택<br>1700 ~ 15000<br>-1 ~ 1<br>색상 | 빛줄기의 색입니다. `Spot Light`에서 `Use Scene`은 흰색입니다. |

### Virtual Light

헤이즈 속에 전구 하나를 놓습니다. 공기를 밝힐 뿐, 물체의 표면을 밝히거나 그림자를 만들지는 않습니다.

| 항목 | 기본값 | 범위 | 하는 일 |
|---|---|---|---|
| **Luminance** | 0 | 0 ~ 10 | 조명의 밝기입니다. 0이면 꺼집니다. Density와 곱해지므로 Density가 0이면 보이지 않습니다. |
| **Position X**<br>**Position Y**<br>**Depth** | 0.5<br>0.8<br>0.5 | -0.5 ~ 1.5<br>-0.5 ~ 1.5<br>0 ~ 1.5 | 조명의 위치입니다. [위치 값](#위치-값)을 보세요. |
| **Falloff** | 1 | 0 ~ 4 | 높을수록 빛이 조명 가까이에 머뭅니다. |
| **Size** | 0.02 | 0.002 ~ 0.3 | 조명의 크기입니다. |
| **Light Color**<br>**Light Temperature**<br>**Light Tint**<br>**Light RGB** | Use Scene<br>5600<br>0<br>흰색 | 선택<br>1700 ~ 15000<br>-1 ~ 1<br>색상 | 조명의 색입니다. `Use Scene`은 3D에서 장면 광원의 평균 색을 따르고, 광원이 없거나 2D이면 흰색입니다. |
| **Mark Sources** | 끔 | 켬/끔 | 가상 조명, `Point Source`, `Spot Light`의 위치에 축을 그립니다. **출력에도 찍히니 렌더 전에 끕니다.** |

### Dust

| 항목 | 기본값 | 범위 | 하는 일 |
|---|---|---|---|
| **Amount** | 0 | 0 ~ 1 | 먼지가 밝게 보이는 정도입니다. 0이면 꺼집니다. 주변의 산란된 빛을 받아 빛납니다. 입자의 수는 Density로 정합니다. |
| **Size** | 0.3 | 0 ~ 1 | 입자의 크기입니다. |
| **Density** | 0.5 | 0 ~ 1 | 공간에 떠 있는 입자의 수입니다. |
| **Speed** | 0.3 | 0 ~ 3 | 떠다니는 속도입니다. |
| **Seed** | 1 | 0 ~ 1000 | 입자의 배치를 바꿉니다. |

### Haze Bounds (3D)

헤이즈를 상자 안으로 제한합니다. 바닥에 깔리는 안개나 특정 방에만 있는 연기에 씁니다. 상자는 `Point Cloud` 화면에 회색 선으로 보입니다.

| 항목 | 기본값 | 범위 | 하는 일 |
|---|---|---|---|
| **Limit Haze to Box** | 끔 | 켬/끔 | 켜면 상자 안에서만 광원의 빛, 가상 조명, 빛줄기가 산란합니다. Halo, Extinction, `Ambient`에는 적용되지 않습니다. |
| **Left**<br>**Right** | -1<br>1 | -2 ~ 2 | 왼쪽과 오른쪽 끝입니다. 화면 중심이 0, 가장 먼 배경에서 화면 폭의 절반이 1입니다. |
| **Bottom**<br>**Top** | -1<br>1 | -2 ~ 2 | 아래쪽과 위쪽 끝입니다. 화면 높이의 절반이 1입니다. |
| **Front**<br>**Back** | 0<br>1 | -1 ~ 2 | 앞쪽과 뒤쪽 끝입니다. 카메라가 0, 가장 먼 배경이 1입니다. |
| **Feather** | 0.05 | 0 ~ 0.5 | 3D 빛줄기에서 상자 경계를 부드럽게 합니다. |

### Point Cloud Viewer

`Point Cloud` 화면에서만 쓰입니다. 최종 결과에는 영향을 주지 않습니다.

| 항목 | 기본값 | 범위 | 하는 일 |
|---|---|---|---|
| **View Mode** | Orbit | 선택 | `Orbit`은 자유롭게 둘러보고, `Shot Camera`는 분석한 카메라의 눈으로 봅니다. |
| **Tilt**<br>**Yaw**<br>**Roll** | 15<br>25<br>0 | -90 ~ 90<br>-180 ~ 180<br>-180 ~ 180 | `Orbit`에서 보는 각도(도)입니다. |
| **Pan X**<br>**Pan Y**<br>**Dolly** | 0<br>0<br>0 | -1 ~ 1<br>-1 ~ 1<br>-2 ~ 4 | `Orbit`에서 옆, 위아래, 앞뒤로 움직입니다. |
| **Cloud Colors** | Scene | 선택 | `Scene`은 원래 색, `Depth`는 가까운 곳이 빨강, 먼 곳이 파랑입니다. `Light Sources Only`는 광원으로 잡힌 점만 보여 줍니다. |
| **Point Size** | 2 | 1 ~ 10 | 점의 크기입니다. |
| **Show Cameras** | 켬 | 켬/끔 | 카메라 경로를 그립니다. 현재 프레임의 카메라는 주황색입니다. |

### More

| 항목 | 기본값 | 범위 | 하는 일 |
|---|---|---|---|
| **Release Depth Model** | - | 버튼 | 깊이 추정 모델이 쓰던 메모리를 비웁니다. 필요하면 다시 불러옵니다. 메모리 부족 등으로 깊이 추정이 CPU로 넘어간 뒤라면 다음 추정 때 GPU를 다시 시도합니다. |

## 6. 상황별 설정

시작점으로 쓰는 값입니다. 영상에 따라 조절하세요.

| 원하는 느낌 | 설정 |
|---|---|
| 창으로 들어오는 아침 햇살 | Volumetric Light **Mode** `Angular`, **Luminance** 2, **Pitch** 35, **Yaw** ±20, **Airlight Luminance** 0.3 |
| 연기 낀 실내 | **Density** 1.5–2, **Air Texture Strength** 1, **Wisps** 0.5 |
| 바닥에 깔린 안개 | **Limit Haze to Box** 켬, **Top** -0.1, **Airlight Luminance** 2.5 |
| 흐린 날의 먼 안개 | **Motivation** `Ambient`, **Depth Response** 1.5, **Near Limit** 0.1 |
| 화면 밖 조명 하나 추가 | Volumetric Light **Mode** `Spot Light (3D)`, **Source Y** 1.2, **Aim Y** 0, **Luminance** 3 |
| 따뜻한 실내등 | Virtual Light **Luminance** 3, **Light Color** `Color Temperature`, **Light Temperature** 2700 |
| 떠다니는 먼지 | **Dust Amount** 0.3–0.5. 빛줄기와 함께 쓰면 더 잘 보입니다. |

## 7. 외부 깊이 쓰기

Resolve의 Depth Map이나 3D 프로그램의 깊이 패스를 쓸 수 있습니다.

1. Sylvidia가 있는 노드에 OFX 입력을 추가하고(노드 우클릭 메뉴) 깊이 영상을 연결합니다.
2. **Depth Source**를 `External (2nd input)`으로 바꿉니다. 연결이 없으면 화면 전체를 같은 거리로 봅니다.
3. **Display**를 `Depth`로 두고 가까운 곳이 흰색인지 확인합니다. 반대면 **External: Near Is White**를 바꿉니다.
4. AI 깊이면 **External: Inverse Depth**를 켜고, 거리 값 그대로인 패스면 끕니다.

깊이 영상은 색 변환을 거치지 않은 0에서 1 사이의 값이어야 합니다. 외부 깊이를 써도 빛을 장면에 고정하려면 **Analyze Scene**이 필요합니다. 외부 깊이와 분석 결과의 거리 비율은 자동으로 맞춰지지 않으므로, 빛이 물체와 어긋나 보이면 `Stable`을 쓰세요.

## 8. 렌더와 프로젝트 이동

최종 렌더 전에 다음을 확인합니다.

- **Display**는 `Final`
- **Inset View**는 `Off`
- **Mark Sources**는 끔
- **Quality**는 필요하면 `Full`

분석 결과는 Resolve 프로젝트 파일이 아니라 컴퓨터의 캐시 폴더에 저장됩니다. **다른 컴퓨터로 프로젝트를 옮기거나 다른 컴퓨터에서 렌더하면 그곳에서 다시 분석해야 합니다.**

### 캐시 폴더

| OS | 폴더 |
|---|---|
| Windows | `%LOCALAPPDATA%\Sylvidia\Cache` |
| macOS | `~/Library/Caches/Sylvidia` |
| Linux | `~/.cache/Sylvidia` |

- 다른 위치를 쓰려면 환경 변수 `SYLVIDIA_CACHE`에 폴더 경로를 지정합니다.
- 기록은 같은 폴더의 `sylvidia.log`에 남습니다.
- 용량은 **Depth Detail**이 `Standard`이면 프레임당 약 0.5MB, `Fine`이면 약 1MB, `Finest`이면 약 2MB입니다.
- 다시 분석하거나 노드를 지워도 이전 결과는 폴더에 남습니다. Resolve를 종료하고 폴더를 비우면 정리되며, 이후에는 필요한 클립을 다시 분석해야 합니다.

## 9. 문제 해결

| 증상 | 확인할 것 |
|---|---|
| Effects 목록에 Sylvidia가 없음 | Resolve를 다시 시작합니다. 그래도 없으면 [설치 폴더](#1-설치)에 `Sylvidia.ofx.bundle`이 있는지 보고, 없으면 다시 설치합니다. |
| 효과가 전혀 보이지 않음 | `Light Sources` 화면이 검으면 Threshold를 낮추거나 `Ambient`로 바꿉니다. Mix와 Density가 0이 아닌지 봅니다. 광원이 작거나 어두우면 Airlight Luminance나 Density를 올립니다. |
| 헤이즈를 올리면 앞쪽 물체가 어두워짐 | Hold Exposure가 평균 밝기를 맞추는 중입니다. 헤이즈만큼 화면이 밝아지게 하려면 Hold Exposure를 낮춥니다. |
| 화면 전체가 하얗게 뜸 | Color Space가 들어오는 영상과 맞는지 확인하고, Threshold를 올리거나 Density와 Airlight Luminance를 낮춥니다. |
| `Haze / Smoke`로 바꾸자 너무 밝음 | Airlight Luminance를 0.2 정도로 낮춥니다. 빛줄기나 가상 조명이 밝으면 Volumetric Light와 Virtual Light의 Luminance도 각각 낮춥니다. |
| 헤이즈가 깜박이거나 깊이가 변함 | Deflicker Strength를 올립니다. 그래도 남으면 Analyze Scene을 누르고 Depth Source를 `Stable`로 바꿔 비교합니다. |
| 재생이 느림 | Depth Detail을 `Standard`로 낮추거나, 분석한 뒤 Depth Source를 `Stable`로 바꿉니다. |
| 물체 가장자리에 띠가 보임 | Edge Refinement, Contract / Expand를 조절하거나 Depth Detail을 올려 다시 분석합니다. |
| 움직이는 물체 뒤에 잔상이 남음 | Deflicker Threshold를 낮춥니다. |
| 빛이 장면에서 미끄러짐 | `Point Cloud` 화면에서 장면이 겹쳐 보이는지 확인합니다. Lens FOV를 직접 넣고 다시 분석하거나 `Screen Space (2D)`를 씁니다. |
| 광원이 카메라와 따로 움직임 | 3D 헤이즈는 고정된 광원을 가정합니다. `Screen Space (2D)`를 씁니다. |
| 가상 조명의 색이 바뀌지 않음 | Airlight Color가 `Use Scene`인지 봅니다. 다른 값이면 가상 조명도 그 색이 됩니다. |
| 분석이 매우 느림 | **Will Analyze**의 프레임 수가 타임라인의 클립보다 많으면 [분석할 구간](#분석할-구간)을 보세요. **Depth Device**가 `CPU (slow)`이면 깊이 추정이 GPU 없이 실행된 것이고, 이유는 **Show Details**에 나옵니다. 장면이 자주 바뀌거나 움직임이 큰 클립은 네트워크를 더 자주 실행하므로 오래 걸립니다. GPU 메모리가 부족했다면 다른 프로그램을 닫고 **Release Depth Model**을 누른 뒤 다시 분석합니다. Depth Detail을 `Fast`로 낮춥니다. NVIDIA에서는 [추가 라이브러리](../README.md#동작-방식)로 CUDA를 쓰게 할 수 있습니다. |
| `Done, but all same` | 정지 화면이거나 Resolve가 다른 시간의 프레임을 주지 않은 것입니다. 움직이는 클립에서 나오면 알려 주세요. |
| `Analysis stopped: the host did not deliver frame …` | Resolve가 그 프레임을 주지 못했습니다. `Custom Range`로 범위를 줄여 다시 분석합니다. |

### 문제를 알릴 때

[캐시 폴더](#캐시-폴더)의 `sylvidia.log`에 버전, 렌더에 쓴 장치, Resolve가 알려 준 프레임 범위, 오류가 기록됩니다. **Show Details**에서 정확한 위치를 볼 수 있습니다. 이 파일과 운영체제, GPU, Resolve 버전을 함께 알려 주세요.
