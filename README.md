# 로봇 미래 행동 영상 생성 — World Model (INHA AI Challenge)

> 로봇 팔(SO-100) 첫 화면 1장 + 앞으로 16스텝 관절 명령 → **그 행동을 했을 때의 16프레임 영상**을 생성한다.
> NVIDIA **Cosmos-Predict2.5-2B** 를 얼리고 **LoRA + 액션 임베더**만 학습했다.

| | |
|---|---|
| 대회 | INHA AI Challenge (데이콘) · 행동 조건 로봇 영상 생성 |
| 기간 | 2026.07.16 – 2026.08.20 |
| 팀 | 김진명(팀장) · **박주영 — 아이디어 구상 · 모델 학습 · 실험 설계/수행** |
| 최종 성적 | **리더보드 0.1872** (낮을수록 좋음 · 정지영상 기준선 0.3032 대비 −0.116) |
| 원본 저장소 | [JM-KIMM/inha_worldmodel](https://github.com/JM-KIMM/inha_worldmodel) |

## 문제
점수 = `0.3 × DINO 시각 거리 + 0.3 × Video(r3d_18) 거리 + 0.4 × Action MAE`.
생성 영상이 **보기에도 맞고**(시각) **명령한 관절 움직임대로 움직여야**(액션) 한다.

## 해법 요약 ([SOLUTION.md](SOLUTION.md))
| | |
|---|---|
| 기반 | Cosmos-Predict2.5-2B (action-conditioned, bf16) — 전부 동결 |
| 학습 | LoRA r32 (q/k/v/out + MLP, 280모듈) + 6축용 액션 임베더 = 113.4M 파라미터, 95,500 샘플 |
| 액션 주입 | (16, 6) 명령 → (4, 24)로 묶어 **잠재 프레임마다 다른 액션** · 타임스텝 임베딩 + 28블록 adaLN 에 더함 |
| 추론 | 30스텝 · shift 5.0 · **오토가이던스 0.6**(LoRA 끈 기본 모델과의 차이를 키움) · 첫 잠재 프레임 고정 |

개선폭 −0.116 중 **−0.101 이 학습**, −0.015 가 추론 설정에서 나왔다.

## 실험 ([docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) · [docs/RETROSPECTIVE.md](docs/RETROSPECTIVE.md))
- 학습 레시피 6방향, LoRA 배율 · 스텝 · shift · 오토가이던스 · 액션 CFG · 색차 인코딩 등 **10개 축을 리더보드로 전수 측정**해 최종값 확정.
- 리더보드가 총점 하나만 주는 조건에서 **오프라인 대리 지표를 4번 만들었고 4번 다 실패**한 과정과 이유
  (DINOv2 + r3d 재현 32조합이 공식과 부호 반대 등)를 그대로 기록했다.
- 제출 전에 예측을 적고 결과로 예측을 채점하는 방식으로 제출 횟수를 아꼈다.

## 폴더
```
cosmos/train/   학습 · 추론 · 검증 코드 (train_lora.py, generate_eval.py, validate.py, 잠재 사전계산, 데이터 정제)
cosmos/port/    Cosmos DiT 불러오기 · 제로샷 생성
docs/           실험 기록 · 회고 · 대회 패키지 안내
SOLUTION.md     최종 구성과 재현 방법
submission_auto06_s30.csv   최종 제출물
```
대회 데이터 · 제출킷(채점 모델 포함) · Cosmos 원본 · 가중치(40 GB 잠재 포함)는 이용약관과 용량 때문에 넣지 않았다. 재현은 [SOLUTION.md](SOLUTION.md) 참고.
