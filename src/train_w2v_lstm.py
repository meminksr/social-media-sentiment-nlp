"""
Saf Word2Vec ve Self-Attention Destekli BiLSTM Modeli Eğitim Modülü.

Eğitim korpusu üzerinde sıfırdan Skip-Gram Word2Vec modeli eğitir ve PyTorch
2 katmanlı çift yönlü LSTM (BiLSTM) ile Bahdanau Self-Attention katmanını kurarak
duygu sınıflandırması gerçekleştirir.
"""

from typing import List, Tuple, Dict, Any, Optional
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from gensim.models import Word2Vec
from sklearn.metrics import accuracy_score, f1_score
import config


class TweetDataset(Dataset):
    """PyTorch için tweet dizilerini ve etiketlerini tensöre çeviren Dataset sınıfı."""

    def __init__(
        self,
        token_lists: List[List[str]],
        labels: np.ndarray,
        word2idx: Dict[str, int],
        max_len: int
    ) -> None:
        self.sequences = [self._encode(toks, word2idx, max_len) for toks in token_lists]
        self.labels = labels

    @staticmethod
    def _encode(tokens: List[str], word2idx: Dict[str, int], max_len: int) -> List[int]:
        ids = [word2idx.get(t, 1) for t in tokens[:max_len]]  # 1 = <UNK>
        if len(ids) < max_len:
            ids += [0] * (max_len - len(ids))                 # 0 = <PAD>
        return ids

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.sequences[idx], dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


class SelfAttention(nn.Module):
    """
    Bahdanau-style Additive Context Attention Mekanizması.

    BiLSTM çıkışındaki tüm kelime adımlarına dinamik bir önem katsayısı (attention weight) atar.
    Böylece düz ortalama yerine duygu taşıyan kritik kelimeler öne çıkarılır.
    """

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1, bias=False),
        )

    def forward(
        self,
        lstm_output: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = self.projection(lstm_output).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)

        weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), lstm_output).squeeze(1)
        return context, weights


class BiLSTMClassifier(nn.Module):
    """
    Saf Word2Vec Gömmesi + 2 Katmanlı Çift Yönlü LSTM (BiLSTM) +
    Bahdanau Self-Attention ve Max-Pooling tabanlı metin sınıflandırma modeli.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_classes: int,
        embedding_matrix: Optional[np.ndarray] = None,
        num_layers: int = config.NUM_LAYERS,
    ) -> None:
        super().__init__()
        if embedding_matrix is not None:
            self.embedding = nn.Embedding.from_pretrained(
                torch.tensor(embedding_matrix, dtype=torch.float32),
                freeze=False,
                padding_idx=0,
            )
        else:
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        self.spatial_dropout = nn.Dropout1d(0.20)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.25 if num_layers > 1 else 0.0,
        )

        lstm_out_dim = hidden_dim * 2
        self.attention = SelfAttention(lstm_out_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(lstm_out_dim * 2),
            nn.Dropout(0.35),
            nn.Linear(lstm_out_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False
    ) -> Any:
        mask = (x != 0)
        lengths = mask.sum(dim=1).clamp(min=1)

        emb = self.embedding(x)
        emb = self.spatial_dropout(emb.permute(0, 2, 1)).permute(0, 2, 1)

        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        lstm_out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=x.size(1)
        )

        context, attn_weights = self.attention(lstm_out, mask)

        masked_out = lstm_out.masked_fill(~mask.unsqueeze(-1), -1e9)
        max_pooled = masked_out.max(dim=1).values
        max_pooled = torch.where(mask.any(dim=1, keepdim=True), max_pooled, torch.zeros_like(max_pooled))

        combined = torch.cat([context, max_pooled], dim=-1)
        logits = self.classifier(combined)

        if return_attention:
            return logits, attn_weights
        return logits


def build_vocab_and_embedding(
    train_tokens: List[List[str]]
) -> Tuple[Dict[str, int], np.ndarray]:
    """Eğitim verisi üzerinde sıfırdan Skip-Gram Word2Vec eğitir ve gömme matrisini üretir."""
    print("\n--- [FAZ 4A] Saf Word2Vec (Skip-Gram) Eğitimi ve Embedding Matrisi ---")
    w2v = Word2Vec(
        sentences=train_tokens,
        vector_size=config.W2V_EMBED_DIM,
        window=config.W2V_WINDOW,
        min_count=config.W2V_MIN_COUNT,
        sg=1,  # Skip-Gram mimarisi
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
    embedding_matrix = np.zeros((vocab_size, config.W2V_EMBED_DIM), dtype=np.float32)

    hits = 0
    for word, idx in word2idx.items():
        if word in w2v.wv:
            embedding_matrix[idx] = w2v.wv[word]
            hits += 1

    # Bilinmeyen kelimeler (<UNK>) için tüm öğrenilen kelime vektörlerinin ortalamasını ata
    if vocab_size > 2:
        embedding_matrix[1] = embedding_matrix[2:].mean(axis=0)

    print(f"  Sözlük boyutu: {vocab_size} | Word2Vec eşleşme: {hits}")
    return word2idx, embedding_matrix


def train_w2v_lstm(
    train_tokens: List[List[str]],
    y_train: np.ndarray,
    val_tokens: List[List[str]],
    y_val: np.ndarray,
    label_names: List[str]
) -> None:
    """Saf Word2Vec gömmeli BiLSTM modelini eğitir, early stopping uygular ve en iyi modeli kaydeder."""
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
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
        batch_size=config.BATCH_SIZE * 2,
        shuffle=False,
    )

    model = BiLSTMClassifier(
        vocab_size=len(word2idx),
        embed_dim=config.W2V_EMBED_DIM,
        hidden_dim=config.HIDDEN_DIM,
        num_classes=num_classes,
        embedding_matrix=embedding_matrix,
        num_layers=config.NUM_LAYERS,
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.03)

    # İlk 2 epoch Word2Vec vektörlerini koruyarak BiLSTM ve Attention katmanlarını ısıt
    model.embedding.weight.requires_grad = False
    non_embed_params = [p for n, p in model.named_parameters() if not n.startswith("embedding.")]
    optimizer = torch.optim.AdamW(non_embed_params, lr=config.LEARNING_RATE, weight_decay=1e-4)
    scheduler: Optional[torch.optim.lr_scheduler.ReduceLROnPlateau] = None

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_f1": [], "val_acc": []}
    best_val_acc = -1.0
    patience_counter = 0

    for epoch in range(1, config.EPOCHS + 1):
        if epoch == config.WARMUP_EPOCHS + 1:
            model.embedding.weight.requires_grad = True
            optimizer = torch.optim.AdamW(
                [
                    {"params": non_embed_params, "lr": config.FINETUNE_LR},
                    {"params": [model.embedding.weight], "lr": config.FINETUNE_LR * 0.5},
                ],
                weight_decay=1e-4,
            )
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=0.5, patience=1
            )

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
        val_acc = float(accuracy_score(val_true, val_preds))
        val_f1 = float(f1_score(val_true, val_preds, average="macro"))

        if scheduler is not None:
            scheduler.step(val_acc)

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_f1"].append(val_f1)
        history["val_acc"].append(val_acc)

        print(
            f"  Epoch {epoch:02d}/{config.EPOCHS} | "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} | Val Macro F1: {val_f1:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "word2idx": word2idx,
                    "label_names": label_names,
                    "vocab_size": len(word2idx),
                    "embed_dim": config.W2V_EMBED_DIM,
                    "hidden_dim": config.HIDDEN_DIM,
                    "num_layers": config.NUM_LAYERS,
                    "num_classes": num_classes,
                    "max_len": config.MAX_LEN,
                },
                config.MODELS_DIR / "bilstm_checkpoint.pt",
            )
        elif epoch > config.WARMUP_EPOCHS:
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

    axes[1].plot(history["val_acc"], label="Val Accuracy", color="royalblue", marker="s")
    axes[1].plot(history["val_f1"], label="Val Macro F1", color="green", marker="o")
    axes[1].set_title("Validation Accuracy & Macro F1 Gelişimi")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(config.OUTPUTS_DIR / "lstm_training_curves.png", dpi=150)
    plt.close()
