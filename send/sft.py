import copy
import torch
import torch.nn as nn

torch.manual_seed(0)

vocab = ["<bos>", "Q:", "2+2", "A:", "4", "<eos>"]
BOS, EOS = 0, 5

# One toy example:
x = torch.tensor([BOS, 1, 2, 3])  # Prompt:   <bos> Q: 2+2 A:
y = torch.tensor([4, EOS])        # Response: 4 <eos>
z = torch.tensor([1, 2, 3, 4, EOS])  # Pre-training text, without BOS

sft_data = [(x, y)]
pt_data = [z]


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(len(vocab), 16)
        self.rnn = nn.GRU(16, 32, batch_first=True)
        self.output = nn.Linear(32, len(vocab))

    def forward(self, prefix):
        # prefix: a 1D sequence of token IDs
        embeddings = self.embedding(prefix.unsqueeze(0))
        hidden, _ = self.rnn(embeddings)

        # The final position predicts the next token.
        return self.output(hidden[0, -1])  # [vocabulary_size]


def next_token_log_probs(model, prefix):
    logits = model(prefix)
    # Numerically stable computation of log(softmax(logits)).
    return torch.log_softmax(logits, dim=-1)

# for autoregressive generation
@torch.no_grad()
def generate(model, prompt, max_new_tokens=5):
    model.eval()
    prefix = prompt.clone()

    for _ in range(max_new_tokens):
        # p_theta(. | x, y_<t)
        log_probs = next_token_log_probs(model, prefix)
        probs = log_probs.exp()

        # Sample y_t from that distribution.
        next_token = torch.multinomial(probs, num_samples=1)
        # for greedy, next_token = probs.argmax().reshape(1)

        # The sampled token becomes part of the next context.
        prefix = torch.cat([prefix, next_token])

        if next_token.item() == EOS:
            break

    return prefix

# for sft
def L_sft(model, dataset):
    total_loss = 0
    for x, y in dataset:
        prefix = x.clone()
        example_loss = 0.0
        for y_t in y:
            log_probs = next_token_log_probs(model, prefix)
            example_loss = example_loss - log_probs[y_t]
            prefix = torch.cat([prefix, y_t.reshape(1)])
        total_loss = total_loss + example_loss
    return total_loss / len(dataset)

def L_pt(model, dataset):
    total_loss = 0
    for z in dataset:
        prefix = torch.tensor([BOS])
        example_loss = 0.0
        for z_t in z:
            log_probs = next_token_log_probs(model, prefix)
            example_loss = example_loss - log_probs[z_t]
            prefix = torch.cat([prefix, z_t.reshape(1)])
        total_loss = total_loss + example_loss
    return total_loss / len(dataset)

# Pre-train.
pt_model = TinyLM()
pt_model.train()
optimizer = torch.optim.Adam(pt_model.parameters(), lr=0.02)

for step in range(100):
    optimizer.zero_grad()
    loss = L_pt(pt_model, pt_data)
    loss.backward()
    optimizer.step()

# Fine-tune a copy of the pretrained model.
sft_model = copy.deepcopy(pt_model)
sft_model.train()
optimizer = torch.optim.Adam(sft_model.parameters(), lr=0.005)

for step in range(50):
    optimizer.zero_grad()
    loss = L_sft(sft_model, sft_data)
    loss.backward()
    optimizer.step()


# Generate a response.
result = generate(sft_model, x)
print(" ".join(vocab[token] for token in result.tolist()))
# Expected after fitting: <bos> Q: 2+2 A: 4 <eos>