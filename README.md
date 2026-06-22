# 🚀 Tiny GPT-2 Text Generation Project

PyTorch를 활용하여 문자(Character) 단위로 다음 토큰을 예측하는 **GPT-2 아키텍처 아키텍처 기반의 언어 모델**을 구현하고, Penn Treebank(PTB) 데이터셋을 활용해 학습시킨 프로젝트입니다.

## 📌 주요 특징 및 구조
본 프로젝트는 안드레 카파시(Andrej Karpathy)의 nanoGPT 설계를 참고하여, GPT-2의 핵심 메커니즘을 다운사이징하여 구현했습니다.

* **Pre-LN 구조 (Transformer Block)**: 학습 안정성을 위해 레이어 정규화(Layer Normalization)를 어텐션 및 피드포워드 연산 직전에 수행하는 GPT-2의 설계를 따랐습니다.
* **Causal Multi-Head Attention**: 미래의 토큰 정보를 참조하지 못하도록 하삼각행렬 마스크(Tril Mask)를 적용한 인과적 어텐션을 병렬로 수행합니다.
* **Autoregressive Sampling**: 생성(Generation) 단계에서는 마지막 타임스텝의 확률 분포(Softmax)를 기반으로 Multinomial 샘플링을 진행하여 텍스트를 문맥에 맞게 이어 나갑니다.

## 🛠 하이퍼파라미터 설정 (Hyperparameters)
* `Batch Size`: 64
* `Block Size (Context Length)`: 256
* `Embedding Dimension (C)`: 384
* `Heads / Layers`: 6 Heads / 6 Layers
* `Learning Rate`: 3e-4 (AdamW Optimizer, Gradient Clipping 적용)

## 💻 실행 방법
```bash
python sos_project.py
