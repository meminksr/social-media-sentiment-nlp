"""
Hibrit Word2Vec (Hazır 300d Mikolov + Yerel 100d Skip-Gram) ve
Çok Ölçekli Conv-BiLSTM (Self-Attention) Eğitim Modülü.

600 milyar kelimelik külliyatta eğitilmiş hazır 300d vektörleri, korpus üzerinde
eğitilen 100d Skip-Gram Word2Vec ve FastText alt-kelime vektörleriyle doğrusal köprü
(Ridge Bridge) üzerinden 400 boyutlu birleşik bir gömme uzayında birleştirir.
Üzerinde 1D N-Gram Evrişim + 2 Katmanlı Çift Yönlü LSTM + Bahdanau Self-Attention
ve Hibrit Havuzlama ile sınıflandırma gerçekleştirir.
"""

from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from collections import Counter
import copy
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from gensim.models import Word2Vec, FastText
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
import config

SCRATCH_MIKOLOV_PATH = Path(
    r"C:\Users\mehme\.gemini\antigravity\brain\27cd2a31-dbbb-4b37-96b9-206b2925329a\scratch\mikolov_top200k_300d.npz"
)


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
    """Bahdanau-style Additive Context Attention Mekanizması."""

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
    400d Hibrit Word2Vec Gömmesi + Öğrenilebilir Artık Bağdaştırıcı (Residual Adapter) +
    Çok Ölçekli Evrişim (Bigram/Trigram Conv1D) + 2 Katmanlı BiLSTM + Self-Attention Modeli.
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
                freeze=True,  # Gömme uzayı dondurulur; duygu adaptasyonu adapter katmanında öğrenilir
                padding_idx=0,
            )
        else:
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.embedding.weight.requires_grad = False

        self.embed_norm = nn.LayerNorm(embed_dim)
        self.embed_adapter = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(embed_dim // 2, embed_dim),
        )
        self.spatial_dropout = nn.Dropout1d(0.25)

        # Yerel ikili (not happy) ve üçlü (not at all) kelime öbeklerini yakalayan evrişim dalları
        conv_channels = 96
        self.conv_bigram = nn.Conv1d(embed_dim, conv_channels, kernel_size=2, padding=1)
        self.conv_trigram = nn.Conv1d(embed_dim, conv_channels, kernel_size=3, padding=1)

        lstm_in_dim = embed_dim + conv_channels * 2
        self.lstm = nn.LSTM(
            input_size=lstm_in_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.25 if num_layers > 1 else 0.0,
        )

        lstm_out_dim = hidden_dim * 2
        self.attention = SelfAttention(lstm_out_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(lstm_out_dim * 3),
            nn.Dropout(0.40),
            nn.Linear(lstm_out_dim * 3, hidden_dim),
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
        seq_len = x.size(1)

        base_emb = self.embed_norm(self.embedding(x))
        emb = base_emb + self.embed_adapter(base_emb)
        emb = emb * mask.unsqueeze(-1).float()

        emb_t = self.spatial_dropout(emb.permute(0, 2, 1))
        c2 = torch.nn.functional.gelu(self.conv_bigram(emb_t)[:, :, :seq_len])
        c3 = torch.nn.functional.gelu(self.conv_trigram(emb_t)[:, :, :seq_len])

        seq_features = torch.cat([emb_t, c2, c3], dim=1).permute(0, 2, 1)

        packed = nn.utils.rnn.pack_padded_sequence(
            seq_features, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        lstm_out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=seq_len
        )

        context, attn_weights = self.attention(lstm_out, mask)

        mask_float = mask.unsqueeze(-1).float()
        mean_pooled = (lstm_out * mask_float).sum(dim=1) / lengths.unsqueeze(-1).float()

        masked_out = lstm_out.masked_fill(~mask.unsqueeze(-1), -1e9)
        max_pooled = masked_out.max(dim=1).values
        max_pooled = torch.where(mask.any(dim=1, keepdim=True), max_pooled, torch.zeros_like(max_pooled))

        combined = torch.cat([context, mean_pooled, max_pooled], dim=-1)
        logits = self.classifier(combined)

        if return_attention:
            return logits, attn_weights
        return logits


def _load_pretrained_dict() -> Dict[str, np.ndarray]:
    """Önbellekteki hazır 300d kelime vektörlerini sözlük olarak yükler."""
    source_path = config.PRETRAINED_NPZ_PATH if config.PRETRAINED_NPZ_PATH.exists() else SCRATCH_MIKOLOV_PATH
    if not source_path.exists():
        raise FileNotFoundError(f"Hazır kelime vektörleri bulunamadı: {source_path}")

    data = np.load(source_path, allow_pickle=False)
    words = data["words"]
    vectors = data["vectors"].astype(np.float32)
    return {str(w): vectors[i] for i, w in enumerate(words)}


def build_vocab_and_embedding(
    train_tokens: List[List[str]]
) -> Tuple[Dict[str, int], np.ndarray]:
    """Yerel Word2Vec/FastText (100d) ile hazır 300d vektörleri 400d uzayda birleştirir."""
    print("\n--- [FAZ 4A] Hibrit Word2Vec (100d) + Hazır 300d Embedding Matrisi ---")
    w2v = Word2Vec(
        sentences=train_tokens,
        vector_size=config.W2V_DOMAIN_DIM,
        window=config.W2V_WINDOW,
        min_count=config.W2V_MIN_COUNT,
        sg=1,
        workers=4,
        epochs=config.W2V_EPOCHS,
        seed=config.SEED,
    )
    w2v.save(str(config.MODELS_DIR / "word2vec.model"))

    ft = FastText(
        sentences=train_tokens,
        vector_size=config.W2V_DOMAIN_DIM,
        window=config.W2V_WINDOW,
        min_count=2,
        sg=1,
        workers=4,
        epochs=config.W2V_EPOCHS,
        seed=config.SEED,
    )

    pretrained = _load_pretrained_dict()

    # Proje içine taşınabilir sıkıştırılmış alt küme kaydet
    if not config.PRETRAINED_NPZ_PATH.exists():
        keep_words = list(pretrained.keys())[:70000]
        np.savez_compressed(
            config.PRETRAINED_NPZ_PATH,
            words=np.array(keep_words),
            vectors=np.asarray([pretrained[w] for w in keep_words], dtype=np.float16),
        )

    counter = Counter(tok for sent in train_tokens for tok in sent)
    word2idx: Dict[str, int] = {"<PAD>": 0, "<UNK>": 1}

    # 1. Eğitim kümesinde geçen kelimeleri ekle (en sık geçenlerden başlayarak)
    for word, freq in counter.most_common():
        if freq >= 2 or word in pretrained:
            if len(word2idx) < config.MAX_VOCAB_SIZE:
                word2idx[word] = len(word2idx)

    # 2. Eğitim kümesinde hiç geçmese bile en yaygın İngilizce kelimeleri sözlüğe ekle (Test OOV = ~%0)
    for word in pretrained:
        if len(word2idx) >= config.MAX_VOCAB_SIZE:
            break
        if word not in word2idx:
            word2idx[word] = len(word2idx)

    # 3. Ortak kelimeler üzerinde 300d <-> 100d doğrusal hizalama köprüleri (Ridge) kur
    shared_pre, shared_dom = [], []
    for word, freq in counter.items():
        if freq >= config.W2V_MIN_COUNT and word in pretrained and word in w2v.wv:
            vp = pretrained[word]
            vp = vp / (np.linalg.norm(vp) + 1e-8)
            vd = 0.65 * (w2v.wv[word] / (np.linalg.norm(w2v.wv[word]) + 1e-8)) + \
                 0.35 * (ft.wv[word] / (np.linalg.norm(ft.wv[word]) + 1e-8))
            vd = vd / (np.linalg.norm(vd) + 1e-8)
            shared_pre.append(vp)
            shared_dom.append(vd)

    X_pre = np.asarray(shared_pre, dtype=np.float32)
    Y_dom = np.asarray(shared_dom, dtype=np.float32)
    bridge_pre_to_dom = Ridge(alpha=10.0).fit(X_pre, Y_dom)
    bridge_dom_to_pre = Ridge(alpha=10.0).fit(Y_dom, X_pre)

    vocab_size = len(word2idx)
    embedding_matrix = np.zeros((vocab_size, config.W2V_EMBED_DIM), dtype=np.float32)
    scale_pre = float(np.sqrt(config.PRETRAINED_DIM))
    scale_dom = float(np.sqrt(config.W2V_DOMAIN_DIM))

    pre_hits = 0
    for word, idx in word2idx.items():
        if idx < 2:
            continue

        in_pre = word in pretrained
        in_train = word in counter

        if in_pre:
            vp = pretrained[word]
            vp = vp / (np.linalg.norm(vp) + 1e-8)
            pre_hits += 1
        else:
            vd_tmp = ft.wv[word]
            vd_tmp = vd_tmp / (np.linalg.norm(vd_tmp) + 1e-8)
            vp = bridge_dom_to_pre.predict(vd_tmp.reshape(1, -1))[0]
            vp = vp / (np.linalg.norm(vp) + 1e-8)

        if in_train:
            v_ft = ft.wv[word] / (np.linalg.norm(ft.wv[word]) + 1e-8)
            if word in w2v.wv:
                v_w = w2v.wv[word] / (np.linalg.norm(w2v.wv[word]) + 1e-8)
                vd = 0.65 * v_w + 0.35 * v_ft
            else:
                vd = v_ft
            vd = vd / (np.linalg.norm(vd) + 1e-8)
        else:
            vd = bridge_pre_to_dom.predict(vp.reshape(1, -1))[0]
            vd = vd / (np.linalg.norm(vd) + 1e-8)

        embedding_matrix[idx, :config.PRETRAINED_DIM] = vp * scale_pre
        embedding_matrix[idx, config.PRETRAINED_DIM:] = vd * scale_dom

    if vocab_size > 2:
        embedding_matrix[1] = embedding_matrix[2:].mean(axis=0)

    print(
        f"  Sözlük boyutu: {vocab_size} | Hazır 300d eşleşme: {pre_hits} | "
        f"Ortak köprü kelimesi: {len(shared_pre)}"
    )
    return word2idx, embedding_matrix


def train_w2v_lstm(
    train_tokens: List[List[str]],
    y_train: np.ndarray,
    val_tokens: List[List[str]],
    y_val: np.ndarray,
    label_names: List[str]
) -> None:
    """Hibrit 400d Conv-BiLSTM modelini eğitir, en iyi epoch ağırlıklarını ortalar (SWA) ve kaydeder."""
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n--- [FAZ 4B] PyTorch Hibrit Conv-BiLSTM Eğitimi (Cihaz: {device}) ---")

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

    if config.CLASS_WEIGHT_POWER > 0:
        raw_weights = compute_class_weight("balanced", classes=np.arange(num_classes), y=y_train)
        smooth_weights = raw_weights ** config.CLASS_WEIGHT_POWER
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(smooth_weights, dtype=torch.float32, device=device),
            label_smoothing=0.03,
        )
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=0.03)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=config.LEARNING_RATE, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.EPOCHS, eta_min=1e-4
    )

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_f1": [], "val_acc": []}
    top_snapshots: List[Tuple[float, Dict[str, torch.Tensor]]] = []
    best_acc = -1.0
    patience_counter = 0

    for epoch in range(1, config.EPOCHS + 1):
        model.train()
        total_train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            total_train_loss += loss.item() * batch_x.size(0)

        scheduler.step()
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

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_f1"].append(val_f1)
        history["val_acc"].append(val_acc)

        print(
            f"  Epoch {epoch:02d}/{config.EPOCHS} | "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} | Val Macro F1: {val_f1:.4f}"
        )

        # SWA için yalnızca eğitilebilir parametrelerin en iyi 3 kopyasını bellekte tut
        snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k != "embedding.weight"}
        top_snapshots.append((val_acc, snap))
        top_snapshots.sort(key=lambda item: item[0], reverse=True)
        top_snapshots = top_snapshots[:3]

        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.PATIENCE and epoch >= 7:
                print(f"  Early Stopping tetiklendi ({epoch}. epoch).")
                break

    # En iyi tekil epoch ile en iyi 3 epoch ağırlık ortalamasını (SWA) doğrulama kümesinde kıyasla
    best_single_acc, best_single_snap = top_snapshots[0]
    final_snap = best_single_snap

    if len(top_snapshots) >= 2:
        avg_snap: Dict[str, torch.Tensor] = {}
        for key in best_single_snap:
            avg_snap[key] = torch.stack([s[key].float() for _, s in top_snapshots], dim=0).mean(dim=0)

        state = model.state_dict()
        state.update(avg_snap)
        model.load_state_dict(state)
        model.eval()
        swa_preds = []
        with torch.no_grad():
            for batch_x, _ in val_loader:
                swa_preds.extend(model(batch_x.to(device)).argmax(dim=1).cpu().numpy())
        swa_acc = float(accuracy_score(y_val, swa_preds))
        swa_f1 = float(f1_score(y_val, swa_preds, average="macro"))
        print(f"  SWA (Top-{len(top_snapshots)} Ortalama) -> Val Acc: {swa_acc:.4f} | Val Macro F1: {swa_f1:.4f}")
        if swa_acc >= best_single_acc:
            final_snap = avg_snap

    final_state = model.state_dict()
    final_state.update(final_snap)
    model.load_state_dict(final_state)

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
