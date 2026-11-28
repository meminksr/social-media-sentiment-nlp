from collections import Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from gensim.models import Word2Vec
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
import config


class TweetDataset(Dataset):
    def __init__(self, token_lists, labels, word2idx, max_len):
        self.sequences = [self._encode(toks, word2idx, max_len) for toks in token_lists]
        self.labels = labels

    @staticmethod
    def _encode(tokens, word2idx, max_len):
        ids = [word2idx.get(t, 1) for t in tokens[:max_len]]  # 1 = <UNK>
        if len(ids) < max_len:
            ids += [0] * (max_len - len(ids))                 # 0 = <PAD>
        return ids

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.sequences[idx], dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


class SelfAttention(nn.Module):
    """
    Additive / Context Attention (Bahdanau-style)
    BiLSTM çıktısındaki her kelime adımına önem ağırlığı (attention weight) atar.
    Böylece tüm kelimeleri düz ortalamak yerine, duygu taşıyan kelimelere odaklanır.
    """
    def __init__(self, hidden_dim):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1, bias=False),
        )

    def forward(self, lstm_output, mask=None):
        # lstm_output: (batch_size, seq_len, hidden_dim)
        scores = self.projection(lstm_output).squeeze(-1)  # (batch_size, seq_len)
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=-1)           # (batch_size, seq_len)
        context = torch.bmm(weights.unsqueeze(1), lstm_output).squeeze(1)  # (batch_size, hidden_dim)
        return context, weights


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes, embedding_matrix=None):
        super().__init__()
        if embedding_matrix is not None:
            self.embedding = nn.Embedding.from_pretrained(
                torch.tensor(embedding_matrix, dtype=torch.float32),
                freeze=False,      # Fine-tuning açık: Word2Vec vektörleri duyguya göre ince ayarla
                padding_idx=0,
            )
        else:
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        self.embed_dropout = nn.Dropout(0.2)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        # Çift yönlü LSTM olduğu için hidden_dim * 2
        self.attention = SelfAttention(hidden_dim * 2)
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(hidden_dim * 2, num_classes),
        )

    def forward(self, x, return_attention=False):
        mask = (x != 0)                               # Gerçek kelimeler True, <PAD> False
        emb = self.embed_dropout(self.embedding(x))
        lstm_out, _ = self.lstm(emb)                  # (Batch, MaxLen, Hidden*2)
        context, attn_weights = self.attention(lstm_out, mask)
        logits = self.classifier(context)
        if return_attention:
            return logits, attn_weights
        return logits


def build_vocab_and_embedding(train_tokens):
    print("\n--- [FAZ 4A] Word2Vec Eğitimi ve Embedding Matrisi ---")
    w2v = Word2Vec(
        sentences=train_tokens,
        vector_size=config.W2V_EMBED_DIM,
        window=config.W2V_WINDOW,
        min_count=config.W2V_MIN_COUNT,
        sg=1,
        workers=4,
        epochs=config.W2V_EPOCHS,
        seed=config.SEED,
    )
    w2v.save(str(config.MODELS_DIR / "word2vec.model"))

    counter = Counter(tok for sent in train_tokens for tok in sent)
    word2idx = {"<PAD>": 0, "<UNK>": 1}
    for word, freq in counter.items():
        if freq >= config.W2V_MIN_COUNT:
            word2idx[word] = len(word2idx)

    vocab_size = len(word2idx)
    rng = np.random.default_rng(config.SEED)
    embedding_matrix = rng.normal(0, 0.1, (vocab_size, config.W2V_EMBED_DIM)).astype(np.float32)
    embedding_matrix[0] = np.zeros(config.W2V_EMBED_DIM, dtype=np.float32)

    hits = 0
    for word, idx in word2idx.items():
        if word in w2v.wv:
            embedding_matrix[idx] = w2v.wv[word]
            hits += 1

    print(f"  Sözlük boyutu: {vocab_size} | Word2Vec eşleşme: {hits}")
    return word2idx, embedding_matrix


def train_w2v_lstm(train_tokens, y_train, val_tokens, y_val, label_names):
    torch.manual_seed(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n--- [FAZ 4B] PyTorch BiLSTM Eğitimi (Cihaz: {device}) ---")

    word2idx, embedding_matrix = build_vocab_and_embedding(train_tokens)
    num_classes = len(label_names)

    train_loader = DataLoader(
        TweetDataset(train_tokens, y_train, word2idx, config.MAX_LEN),
        batch_size=config.BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        TweetDataset(val_tokens, y_val, word2idx, config.MAX_LEN),
        batch_size=config.BATCH_SIZE,
        shuffle=False,
    )

    model = BiLSTMClassifier(
        vocab_size=len(word2idx),
        embed_dim=config.W2V_EMBED_DIM,
        hidden_dim=config.HIDDEN_DIM,
        num_classes=num_classes,
        embedding_matrix=embedding_matrix,
    ).to(device)

    # Sınıf dengesizliği için ağırlıklı kayıp fonksiyonu
    weights = compute_class_weight("balanced", classes=np.arange(num_classes), y=y_train)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=1e-4)

    history = {"train_loss": [], "val_loss": [], "val_f1": []}
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(1, config.EPOCHS + 1):
        # Eğitim adımı
        model.train()
        total_train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_train_loss += loss.item() * batch_x.size(0)

        avg_train_loss = total_train_loss / len(train_loader.dataset)

        # Doğrulama adımı
        model.eval()
        total_val_loss = 0.0
        val_preds, val_true = [], []
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                total_val_loss += loss.item() * batch_x.size(0)
                val_preds.extend(logits.argmax(dim=1).cpu().numpy())
                val_true.extend(batch_y.cpu().numpy())

        avg_val_loss = total_val_loss / len(val_loader.dataset)
        val_f1 = f1_score(val_true, val_preds, average="macro")

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_f1"].append(val_f1)

        print(
            f"  Epoch {epoch:02d}/{config.EPOCHS} | "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Macro F1: {val_f1:.4f}"
        )

        # Early Stopping ve en iyi checkpoint'i kaydetme
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "word2idx": word2idx,
                    "label_names": label_names,
                    "vocab_size": len(word2idx),
                    "embed_dim": config.W2V_EMBED_DIM,
                    "hidden_dim": config.HIDDEN_DIM,
                    "num_classes": num_classes,
                    "max_len": config.MAX_LEN,
                },
                config.MODELS_DIR / "bilstm_checkpoint.pt",
            )
        else:
            patience_counter += 1
            if patience_counter >= config.PATIENCE:
                print(f"  Early Stopping tetiklendi ({epoch}. epoch).")
                break

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["train_loss"], label="Train Loss", marker="o")
    axes[0].plot(history["val_loss"], label="Val Loss", marker="o")
    axes[0].set_title("BiLSTM Kayıp (Loss) Eğrisi")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history["val_f1"], label="Val Macro F1", color="green", marker="o")
    axes[1].set_title("Validation Macro F1 Gelişimi")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(config.OUTPUTS_DIR / "lstm_training_curves.png", dpi=150)
    plt.close()