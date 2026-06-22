import os
import urllib.request
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ==========================================
# 1. 하이퍼파라미터 및 환경 설정
# ==========================================
batch_size = 64        # 한 번에 학습할 배치 크기 (B)
block_size = 256       # 모델이 한 번에 쳐다보는 최대 문맥 길이 (T)
max_iters = 500       # 전체 학습 반복 횟수, 시간 문제로 작게 변경, 증감 가능
eval_interval = 100    # 손실(Loss) 평가 주기, 전체 학습 반복 횟수에 맞춰 조정
learning_rate = 3e-4   # 학습률 (AdamW)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200       # 에러 평가 시 사용할 배치 수
n_embd = 384           # 임베딩 차원 크기 (C)
n_head = 6             # 멀티헤드 어텐션의 헤드 개수 (각 헤드 차원 = 384 / 6 = 64)
n_layer = 6            # 트랜스포머 블록을 쌓을 층수
dropout = 0.2          # 과적합 방지용 드롭아웃 비율

print(f"Using device: {device}")

# ==========================================
# 2. 데이터셋 로드 및 전처리
# ==========================================
# https://github.com/wojzaremba/lstm (Penn Treebank dataset)
data_url = "https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb.train.txt"
data_filename = "input.txt"

if not os.path.exists(data_filename):
    print("Downloading Penn Treebank dataset...")
    urllib.request.urlretrieve(data_url, data_filename)

with open(data_filename, 'r', encoding='utf-8') as f:
    text = f.read()

# 고유한 문자들(Vocab) 정의
chars = sorted(list(set(text)))
vocab_size = len(chars)

# 문자 <-> 정수 매핑 생성
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]          # 문자열 -> 정수 리스트
decode = lambda l: ''.join([itos[i] for i in l])  # 정수 리스트 -> 문자열

# 데이터를 PyTorch 텐서로 변환 및 Train/Val 분리
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data)) # 90%는 학습용, 10%는 검증용
train_data = data[:n]
val_data = data[n:]

# GPT 스타일 데이터셋 정의 (X: [t1, t2, t3], Y: [t2, t3, t4])
class PennTreebankDataset(Dataset):
    def __init__(self, split_data, block_size):
        self.data = split_data
        self.block_size = block_size
        
    def __len__(self):
        return len(self.data) - self.block_size
        
    def __getitem__(self, idx):
        x = self.data[idx : idx + self.block_size]
        y = self.data[idx + 1 : idx + self.block_size + 1]
        return x, y

train_dataset = PennTreebankDataset(train_data, block_size)
val_dataset = PennTreebankDataset(val_data, block_size)

# 셔플 및 병렬 처리를 위한 DataLoader 설정
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=True)

# ==========================================
# 3. GPT 핵심 모듈 구현
# ==========================================

# 3-1. Single-Head Attention
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # 미래 정보를 지우기 위한 하삼각행렬 마스크 정의
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)   # (B, T, head_size)
        q = self.query(x) # (B, T, head_size)
        
        # 1. Attention Score 계산 (Q @ K^T / sqrt(d_k))
        wei = q @ k.transpose(-2, -1) * (C**-0.5) # (B, T, head_size) @ (B, head_size, T) -> (B, T, T)
        # 2. Causal Mask 적용 (미래 토큰 영향 방지)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1) # (B, T, T)
        wei = self.dropout(wei)
        
        # 3. Value와의 가중합 계산
        v = self.value(x) # (B, T, head_size)
        out = wei @ v     # (B, T, T) @ (B, T, head_size) -> (B, T, head_size)
        return out

# 3-2. Multi-Head Attention (여러 개의 헤드를 병렬 처리)
class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd) # 잔차 연결을 위한 투영층
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # 각각의 헤드 결과를 가로로 이어붙임 (Concatenate)
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

# 3-3. FeedForward Network (어텐션 이후 각 위치별 비선형 처리)
class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), # GPT-2 설계대로 4배 확장
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd), # 원래 크기로 축소
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

# 3-4. Transformer Block (Attention + FeedForward + Residual + LayerNorm)
class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        # GPT-2의 특징: Pre-LN 구조 적용 (정규화를 연산 직전에 수행)
        x = x + self.sa(self.ln1(x))    # 잔차 연결 (Residual Connection)
        x = x + self.ffwd(self.ln2(x))  # 잔차 연결 (Residual Connection)
        return x

# ==========================================
# 4. 최종 Tiny GPT 모델 클래스
# ==========================================
class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        # 글자 자체를 숫자로 변환하는 토큰 임베딩
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        # 글자의 '위치' 정보를 주는 위치 임베딩
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        # 트랜스포머 블록을 순서대로 적층 (Block Stacking)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        # 최종 출력을 위한 레이어 정규화 및 선형 분류층
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        # 1. 임베딩 합성 (Token Embedding + Position Embedding)
        tok_emb = self.token_embedding_table(idx) # (B, T, C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device)) # (T, C)
        x = tok_emb + pos_emb # (B, T, C) 브로드캐스팅 연산

        # 2. 트랜스포머 레이어 통과
        x = self.blocks(x)  # (B, T, C)
        x = self.ln_f(x)    # (B, T, C)
        logits = self.lm_head(x) # (B, T, vocab_size)

        # 3. 손실(Loss) 계산
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    # 새로운 텍스트 문장을 생성해내는 함수 (Autoregressive Sampling)
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            # 문맥이 block_size를 넘어가면 잘라내기
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            # 마지막 타임스텝의 예측값만 가져옴
            logits = logits[:, -1, :] # (B, C)
            probs = F.softmax(logits, dim=-1) # (B, C)
            # 확률 분포에 따라 다음 글자 샘플링
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # 기존 문맥 뒤에 새로운 글자 추가
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx

# ==========================================
# 5. 모델 평가 함수 및 학습 루프 실행
# ==========================================
@torch.no_grad()
def estimate_loss(model):
    """현재 모델의 Train 및 Validation Loss를 측정하는 함수"""
    out = {}
    model.eval()
    for split, loader in [('train', train_loader), ('val', val_loader)]:
        losses = torch.zeros(eval_iters)
        for k, (X, Y) in enumerate(loader):
            if k >= eval_iters: break
            X, Y = X.to(device), Y.to(device)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# 모델 및 옵티마이저 선언
model = TinyGPT().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

print(f"Total parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

# 훈련 시작
print("Starting training...")
train_iter = iter(train_loader)

for step in range(max_iters):
    # DataLoader로부터 데이터 무한 공급 (에포크 리셋 처리)
    try:
        xb, yb = next(train_iter)
    except StopIteration:
        train_iter = iter(train_loader)
        xb, yb = next(train_iter)

    xb, yb = xb.to(device), yb.to(device)

    # Loss 계산 및 가중치 업데이트
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    # 그라디언트 폭발 방지 안전장치 추가
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    # 주기적인 중간 평가 및 샘플링 결과 출력 (테스트용이라 없애도 됨)
    if step % eval_interval == 0 or step == max_iters - 1:
        losses = estimate_loss(model)
        print(f"step {step:4d} | train loss {losses['train']:.4f} | val loss {losses['val']:.4f}")
        
        # 중간 결과 창조물 확인하기 (the 로 시작) 테스트용이라 없애도
        print("--- [AI Generated Text Sample] ---")
        context = torch.tensor([encode("the ")], dtype=torch.long, device=device)
        generated_chars = model.generate(context, max_new_tokens=200)[0].tolist()
        print(decode(generated_chars))
        print("----------------------------------")

# ==========================================
# 6. 최종 완성본 테스트 (500글자 생성) 그냥 테스트용이라 없애도 됨
# ==========================================
print("\n=== Training Finished! Generating Final Text ===")
context = torch.tensor([encode("the ")], dtype=torch.long, device=device)
final_text = model.generate(context, max_new_tokens=500)[0].tolist()
print(decode(final_text))