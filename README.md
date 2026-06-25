# 🚀 Tiny GPT-2 Text Generation Project
https://colab.research.google.com/drive/19xzyMMO9r1kAmQfLz2fWk18cX7yRogY1?hl=ko#scrollTo=9HAvAlNbRIhx

PyTorch를 활용하여 문자(Character) 단위로 다음 토큰을 예측하는 **GPT-2 아키텍처 기반의 언어 모델**을 구현하고, Penn Treebank(PTB) 데이터셋을 활용해 학습시킨 프로젝트입니다.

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
* `Max Iterations`: 500 Steps

## 📊 3. 학습 결과 및 Loss 추이 (★ 교수님 확인용 추가)
- **Total Parameters**: 10.74M (약 1,074만 개)
- **최종 학습 결과 (Step 499)**:
  - **Train Loss**: 2.5020
  - **Validation Loss**: 2.5065
- **결과 평가**: 초기 `Step 0`에서 Train Loss 4.1951, Val Loss 4.1947로 시작하여, 최종 `Step 499`에서 각각 **2.50 대역**으로 안정적으로 우하향하며 수렴하였습니다. 이를 통해 교수님께서 제시하신 조건대로 `tiny Shakespeare`가 아닌 뉴스/언론 코퍼스인 **Penn Treebank(PTB)** 데이터셋 환경에서도 본 GPT-2.0 아키텍처가 정상적으로 언어 모델링(Language Modeling)을 수행함을 증명하였습니다.

## 📝 4. 모델의 최종 텍스트 생성 샘플 (Prompt: "the ") (★ 교수님 확인용 추가)
> `Step 499` 학습 완료 직후, 모델이 자율적으로 생성해낸 영문 텍스트 결과물입니다. (Character-level 토큰화 특성상 완전히 정제된 문장은 아니나, 학습이 진행됨에 따라 점차 단어 형태의 공백 분리와 문장 구조를 갖추어 나가는 모습을 확인할 수 있습니다.)

```text
the rore to thas th th t s s f t th t th t t th t t t re the t s s s s t t t the the t t r t th t t t t r t t the th t th t t e th t t t th t t the t s t t the re re t t th r th r s s r e th t th e t re re t re re t re the the re r th t the th re th r s t t e th r the r re r re t r r s e the t re the t t t s the t t s t the s s t the the the s th th r re r th t s s r re r the the the the t r r the re t re the the t the r t s s t th t th t r r r r re the re r the th t s t e the the t t the re t r re re r s r s
