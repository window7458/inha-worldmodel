# 로봇 행동 조건 영상 생성 (INHA AI Challenge, World Model)

로봇 팔(SO-100)의 첫 화면 1장과 이후 16스텝의 관절 명령을 입력받아, 그 행동을 수행했을 때의 16프레임 영상을 생성하는 과제임.
NVIDIA Cosmos-Predict2.5-2B는 동결하고 LoRA와 액션 임베더만 학습함.

| 항목 | 내용 |
|---|---|
| 대회 | INHA AI Challenge (데이콘), 행동 조건 로봇 영상 생성 |
| 기간 | 2026.07.16 – 2026.08.20 |
| 팀 | 김진명(팀장), 박주영(아이디어 구상, 모델 학습, 실험 설계·수행) |
| 최종 성적 | 리더보드 0.1872 (낮을수록 좋음, 정지 영상 기준선 0.3032 대비 −0.116) |
| 원본 저장소 | [JM-KIMM/inha_worldmodel](https://github.com/JM-KIMM/inha_worldmodel) |

## 평가

점수 = `0.3 × DINO 시각 거리 + 0.3 × Video(r3d_18) 거리 + 0.4 × Action MAE`
생성 영상이 시각적으로 맞아야 하고, 명령한 관절 움직임대로 움직여야 함.

## 해법 요약 ([SOLUTION.md](SOLUTION.md))

| 항목 | 내용 |
|---|---|
| 기반 모델 | Cosmos-Predict2.5-2B (action-conditioned, bf16), 전체 동결 |
| 학습 대상 | LoRA r32(q/k/v/out, MLP, 280개 모듈) + 6축 액션 임베더, 113.4M 파라미터, 95,500 샘플 |
| 액션 주입 | (16, 6) 명령을 (4, 24)로 묶어 잠재 프레임마다 다른 액션을 주고, 타임스텝 임베딩과 28개 블록의 adaLN에 더함 |
| 추론 | 30스텝, shift 5.0, 오토가이던스 0.6(LoRA를 끈 기본 모델과의 차이를 키움), 첫 잠재 프레임 고정 |

전체 개선폭 −0.116 중 −0.101은 학습, −0.015는 추론 설정에서 나옴.

## 실험 ([docs/EXPERIMENTS.md](docs/EXPERIMENTS.md), [docs/RETROSPECTIVE.md](docs/RETROSPECTIVE.md))

- 학습 레시피 6가지와 LoRA 배율, 스텝 수, shift, 오토가이던스, 액션 CFG, 색차 인코딩 등 10개 축을 리더보드로 측정해 최종값을 정함.
- 리더보드가 총점 하나만 제공하는 조건에서 오프라인 대리 지표를 4번 만들었으나 모두 실패함. 그 과정과 원인(DINOv2 + r3d 재현 32조합이 공식 점수와 부호가 반대였던 점 등)을 기록함.
- 제출 전에 예상 점수를 적어 두고 결과와 비교하는 방식으로 제출 횟수를 아낌.

## 폴더

```
cosmos/train/   학습, 추론, 검증 코드 (train_lora.py, generate_eval.py, validate.py, 잠재 사전 계산, 데이터 정제)
cosmos/port/    Cosmos DiT 불러오기, 제로샷 생성
docs/           실험 기록, 회고, 대회 패키지 안내
SOLUTION.md     최종 구성과 재현 방법
submission_auto06_s30.csv   최종 제출물
```

대회 데이터, 제출 키트(채점 모델 포함), Cosmos 원본, 가중치(잠재 40GB 포함)는 이용약관과 용량 문제로 포함하지 않음. 재현 방법은 [SOLUTION.md](SOLUTION.md) 참고.
