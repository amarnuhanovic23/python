import torch
import torch.nn as nn
import torch.nn.functional as F
import random

# ---- Tokenizer ----
class CharTokenizer:
    def __init__(self, data):
        chars = sorted(list(set(data)))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
        self.vocab_size = len(chars)

    def encode(self, text):
        return [self.stoi[c] for c in text]

    def decode(self, tokens):
        return ''.join([self.itos[i] for i in tokens])


# ---- Model Configuration ----
class GPTConfig:
    def __init__(self, vocab_size, block_size, n_layers=6, n_heads=8, n_embd=512):
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.n_embd = n_embd


# ---- GPT Model ----
class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.tok_embed = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_embed = nn.Parameter(torch.zeros(1, config.block_size, config.n_embd))
        self.blocks = nn.Sequential(*[
            nn.TransformerEncoderLayer(config.n_embd, config.n_heads, config.n_embd * 4, batch_first=True)
            for _ in range(config.n_layers)
        ])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.block_size = config.block_size
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx):
        B, T = idx.size()
        assert T <= self.block_size, "Input too long"
        token_embeddings = self.tok_embed(idx)
        position_embeddings = self.pos_embed[:, :T, :]
        x = token_embeddings + position_embeddings
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)
        return logits


# ---- Load and Encode Dataset ----
def load_text_dataset(path="input.txt", block_size=128):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    tokenizer = CharTokenizer(text)
    data = tokenizer.encode(text)
    inputs = []
    targets = []
    for i in range(0, len(data) - block_size - 1, block_size):
        inputs.append(data[i:i+block_size])
        targets.append(data[i+1:i+1+block_size])
    return torch.tensor(inputs), torch.tensor(targets), tokenizer


# ---- Training Loop ----
def train_gpt(model, inputs, targets, epochs=5, batch_size=64, lr=3e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    dataset = torch.utils.data.TensorDataset(inputs, targets)
    loader = torch.utils.data.DataLoader(dataset, shuffle=True, batch_size=batch_size)

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch+1}: Loss = {avg_loss:.4f}")


# ---- Text Generation ----
@torch.no_grad()
def generate_text(model, tokenizer, prompt, max_new_tokens=100):
    model.eval()
    device = next(model.parameters()).device
    input_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long).to(device)

    for _ in range(max_new_tokens):
        input_crop = input_ids[:, -model.block_size:]
        logits = model(input_crop)
        next_token_logits = logits[:, -1, :]
        probs = F.softmax(next_token_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        input_ids = torch.cat((input_ids, next_token), dim=1)

    return tokenizer.decode(input_ids[0].tolist())


# ---- Run Everything ----
if __name__ == "__main__":
    print("Loading data...")
    inputs, targets, tokenizer = load_text_dataset("input.txt", block_size=128)

    print("Building model...")
    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=128,
        n_layers=8,     # increase for bigger models
        n_heads=8,
        n_embd=512
    )
    model = GPT(config)

    print("Training model...")
    train_gpt(model, inputs, targets, epochs=10)

    prompt = input("Enter prompt to generate text:\n> ")
    print("\nGenerated:\n" + generate_text(model, tokenizer, prompt))
