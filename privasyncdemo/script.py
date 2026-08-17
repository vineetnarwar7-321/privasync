# ===========================================================================
# IMPORTS
# ===========================================================================
import asyncio
import base64
import io
import json
import logging
import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import websockets

# ===========================================================================
# LOGGING
# ===========================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ===========================================================================
# CONSTANTS
# ===========================================================================
WS_URL = "ws://localhost:8000/ws/train"
CHUNK_SIZE = 1024 * 1024          # 1 MB per WebSocket chunk
RECV_TIMEOUT_SECONDS = 120        # max seconds to wait for server ack
CONFIG_PATH = "config.json"

# Locations searched for the global model file (in order)
MODEL_SEARCH_PATHS = [
    os.path.expanduser("~/Downloads/global_model.pt"),
    os.path.expanduser("~/Downloads/global_model_initial.pt"),
    "global_model.pt",
    "global_model_initial.pt",
]

# ===========================================================================
# 1. CONFIGURATION DATACLASSES
# ===========================================================================
@dataclass
class ModelConfig:
    vocab_size: int     = 5000
    embedding_dim: int  = 128
    hidden_dim: int     = 256
    num_layers: int     = 2
    dropout: float      = 0.2
    seq_len: int        = 64


@dataclass
class TrainConfig:
    epochs_per_round: int  = 3
    batch_size: int        = 32
    learning_rate: float   = 3e-4
    grad_clip: float       = 1.0


# ===========================================================================
# 2. TOKENIZER
# ===========================================================================
PAD_TOKEN      = "<pad>"
UNK_TOKEN      = "<unk>"
BOS_TOKEN      = "<bos>"
EOS_TOKEN      = "<eos>"
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]


class WordTokenizer:
    def __init__(self, vocab: Dict[str, int] = None):
        self.vocab: Dict[str, int] = vocab or {}
        self.inverse_vocab: Dict[int, str] = {i: w for w, i in self.vocab.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Lowercase and split on word boundaries (handles punctuation cleanly)."""
        return re.findall(r"\b\w+\b", text.lower())

    def build_vocab(self, corpus: List[str], max_vocab_size: int = 5000) -> None:
        """Build vocabulary from a list of text strings. Use only for testing."""
        counts: Counter = Counter()
        for doc in corpus:
            counts.update(self._tokenize(doc))
        most_common = [w for w, _ in counts.most_common(max_vocab_size - len(SPECIAL_TOKENS))]
        tokens = SPECIAL_TOKENS + most_common
        self.vocab = {tok: idx for idx, tok in enumerate(tokens)}
        self.inverse_vocab = {idx: tok for tok, idx in self.vocab.items()}

    def encode(self, text: str) -> List[int]:
        unk_id = self.vocab[UNK_TOKEN]
        return [self.vocab.get(w, unk_id) for w in self._tokenize(text)]

    def decode(self, ids: List[int]) -> str:
        return " ".join(self.inverse_vocab.get(i, UNK_TOKEN) for i in ids)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.vocab, f)

    @classmethod
    def load(cls, path: str) -> "WordTokenizer":
        with open(path, "r", encoding="utf-8") as f:
            vocab = json.load(f)
        return cls(vocab)


# ===========================================================================
# 3. DATASET
# ===========================================================================
class LocalTextDataset(Dataset):
    

    def __init__(self, text: str, tokenizer: WordTokenizer, seq_len: int = 64):
        token_ids = tokenizer.encode(text)

        if len(token_ids) <= seq_len:
            raise ValueError(
                f"Not enough text: got {len(token_ids)} tokens but need > {seq_len}. "
                "Provide more training text."
            )

        self.seq_len   = seq_len
        self.token_ids = token_ids

    def __len__(self) -> int:
        return len(self.token_ids) - self.seq_len

    def __getitem__(self, idx: int):
        x = self.token_ids[idx          : idx + self.seq_len]
        y = self.token_ids[idx + 1      : idx + self.seq_len + 1]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


# ===========================================================================
# 4. MODEL
# ===========================================================================
class GRULanguageModel(nn.Module):
    

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.embedding_dim, padding_idx=0)
        self.gru = nn.GRU(
            input_size  = cfg.embedding_dim,
            hidden_size = cfg.hidden_dim,
            num_layers  = cfg.num_layers,
            dropout     = cfg.dropout if cfg.num_layers > 1 else 0.0,
            batch_first = True,
        )
        self.dropout = nn.Dropout(cfg.dropout)
        self.head    = nn.Linear(cfg.hidden_dim, cfg.vocab_size)

    def forward(self, x: torch.Tensor, hidden: torch.Tensor = None):
        embedded        = self.embedding(x)
        output, hidden  = self.gru(embedded, hidden)
        output          = self.dropout(output)
        logits          = self.head(output)        # (batch, seq_len, vocab_size)
        return logits, hidden


# ===========================================================================
# 5. SERIALIZATION
# ===========================================================================
def weights_to_bytes(state_dict: dict) -> bytes:
    """Serialize a PyTorch state_dict to raw bytes."""
    buf = io.BytesIO()
    torch.save(state_dict, buf)
    return buf.getvalue()


def bytes_to_weights(data: bytes) -> dict:
    
    buf = io.BytesIO(data)
    return torch.load(buf, map_location="cpu", weights_only=True)


def weights_to_b64(state_dict: dict) -> str:
    
    return base64.b64encode(weights_to_bytes(state_dict)).decode("utf-8")


def b64_to_weights(b64_string: str) -> dict:
    """Decode a base64 string back to a state_dict."""
    return bytes_to_weights(base64.b64decode(b64_string))


# ===========================================================================
# 6. LOCAL TRAINING
# ===========================================================================
def train_locally(
    model:     GRULanguageModel,
    dataset:   LocalTextDataset,
    train_cfg: TrainConfig,
) -> bytes:
    
    device = torch.device(
        "mps"  if torch.backends.mps.is_available()  else
        "cuda" if torch.cuda.is_available()           else
        "cpu"
    )
    logger.info(f"Training device: {device}")

    model.to(device)
    model.train()

    loader    = DataLoader(dataset, batch_size=train_cfg.batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg.learning_rate)
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # ignore <pad> token (id=0)

    for epoch in range(1, train_cfg.epochs_per_round + 1):
        total_loss  = 0.0
        num_batches = 0

        for x, y in loader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            logits, _ = model(x)

            # logits: (batch, seq_len, vocab_size) → flatten for cross-entropy
            loss = criterion(
                logits.reshape(-1, logits.size(-1)),  # (batch*seq_len, vocab_size)
                y.reshape(-1),                         # (batch*seq_len,)
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            optimizer.step()

            total_loss  += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        logger.info(f"  Epoch {epoch}/{train_cfg.epochs_per_round} — avg loss: {avg_loss:.4f}")

    # Move back to CPU before serializing — weights must be on CPU for safe transfer
    model.to("cpu")

    # Serialize here and return bytes; the caller saves what we return,
    # not a re-query of model.state_dict() (avoids the stale-reference bug
    # present in the original script).
    return weights_to_bytes(model.state_dict())


# ===========================================================================
# 7. WEBSOCKET UPLOAD
# ===========================================================================
async def upload_weights(jwt_token: str, b64_weights: str, fl_round: int) -> bool:
    
    chunks = [
        b64_weights[i : i + CHUNK_SIZE]
        for i in range(0, len(b64_weights), CHUNK_SIZE)
    ]
    logger.info(f"Connecting to {WS_URL} | {len(chunks)} chunk(s) to send...")

    async with websockets.connect(WS_URL) as ws:

        # --- Authenticate ---
        await ws.send(json.dumps({"type": "auth", "token": jwt_token}))
        logger.info("Auth message sent.")

        # --- Send chunks ---
        for idx, chunk_data in enumerate(chunks):
            await ws.send(json.dumps({
                "type":         "weights_chunk",
                "round":        fl_round,        # from config, not hardcoded
                "chunk_index":  idx,
                "total_chunks": len(chunks),
                "data":         chunk_data,
            }))
            logger.info(f"  Sent chunk {idx + 1}/{len(chunks)}")
            await asyncio.sleep(0.05)            # yield once per chunk, not per batch

        # --- Wait for server acknowledgement (with timeout) ---
        while True:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=RECV_TIMEOUT_SECONDS)
            except asyncio.TimeoutError:
                logger.error(
                    f"No response from server after {RECV_TIMEOUT_SECONDS}s. Aborting."
                )
                return False

            msg = json.loads(raw)
            msg_type = msg.get("type")

            if msg_type == "round_complete":
                logger.info("Server confirmed round complete.")
                return True
            elif msg_type == "rejected":
                logger.warning(f"Server rejected submission: {msg.get('reason', 'no reason given')}")
                return False
            else:
                logger.info(f"Server: {msg}")   # progress ping or info — keep waiting


# ===========================================================================
# 8. CONFIG & MODEL LOADING HELPERS
# ===========================================================================
def load_config() -> dict:
    
    if not os.path.exists(CONFIG_PATH):
        raise FileNotFoundError(
            f"'{CONFIG_PATH}' not found. "
            "Download the training bundle from the PrivaSync dashboard first."
        )
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    # Delete immediately — JWT should not sit on disk after being read
    os.remove(CONFIG_PATH)
    logger.info(f"Config loaded and '{CONFIG_PATH}' deleted for security.")
    return config


def find_model_file() -> str:
    """Return the path of the first global model file found on disk."""
    for path in MODEL_SEARCH_PATHS:
        if os.path.exists(path):
            logger.info(f"Found global model: {path}")
            return path
    raise FileNotFoundError(
        "Global model file not found. Searched:\n" +
        "\n".join(f"  {p}" for p in MODEL_SEARCH_PATHS)
    )


def load_tokenizer(vocab_path: Optional[str], dataset_text: str, model_cfg: ModelConfig) -> WordTokenizer:
    
    if vocab_path and os.path.exists(vocab_path):
        logger.info(f"Loading shared vocab from: {vocab_path}")
        return WordTokenizer.load(vocab_path)

    logger.warning(
        "vocab_path not provided or file not found. "
        "Building a LOCAL vocab — this is fine for testing but INVALID for a real FL round. "
        "Every client must use the same shared vocab.json distributed by the server."
    )
    tok = WordTokenizer()
    tok.build_vocab([dataset_text], max_vocab_size=model_cfg.vocab_size)
    return tok


# ===========================================================================
# 9. MAIN PIPELINE
# ===========================================================================
async def connect_and_train() -> None:
    # ---- Step 1: Load config ----
    try:
        config = load_config()
    except (FileNotFoundError, json.JSONDecodeError) as e:
        logger.error(f"Config error: {e}")
        return

    jwt_token:    str           = config.get("jwt", "")
    dataset_text: str           = config.get("data", "")
    fl_round:     int           = config.get("round", 1)
    vocab_path:   Optional[str] = config.get("vocab_path")

    if not jwt_token:
        logger.error("Missing 'jwt' in config.json.")
        return
    if not dataset_text:
        logger.error("Missing 'data' (training text) in config.json.")
        return

    model_cfg = ModelConfig()
    train_cfg = TrainConfig()

    # ---- Step 2: Load global model from disk ----
    try:
        model_path = find_model_file()
    except FileNotFoundError as e:
        logger.error(str(e))
        return

    model = GRULanguageModel(model_cfg)
    model.load_state_dict(
        # weights_only=True here too — protects against pickle RCE on the
        # initial disk load, which the original script forgot to do.
        torch.load(model_path, map_location="cpu", weights_only=True)
    )
    logger.info("Global model weights loaded.")

    # ---- Step 3: Tokenizer + Dataset ----
    tokenizer = load_tokenizer(vocab_path, dataset_text, model_cfg)

    try:
        dataset = LocalTextDataset(dataset_text, tokenizer, seq_len=model_cfg.seq_len)
    except ValueError as e:
        logger.error(f"Dataset error: {e}")
        return

    logger.info(f"Dataset ready — {len(dataset)} training samples.")

    # ---- Step 4: Local training ----
    logger.info("Starting local training...")
    try:
        updated_weights_bytes = train_locally(model, dataset, train_cfg)
    except Exception as e:
        logger.error(f"Training failed: {e}")
        return

    # ---- Step 5: Serialize for transport ----
    b64_weights = base64.b64encode(updated_weights_bytes).decode("utf-8")
    logger.info(f"Weights serialized — {len(b64_weights):,} base64 chars.")

    # ---- Step 6: Upload via WebSocket ----
    try:
        success = await upload_weights(jwt_token, b64_weights, fl_round)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        return

    # ---- Step 7: Save updated model locally ----
    # We save from updated_weights_bytes (what we actually trained and sent),
    # not from model.state_dict() which could be stale after device moves.
    save_state = bytes_to_weights(updated_weights_bytes)
    torch.save(save_state, "local_model.pt")
    logger.info("Saved updated model to local_model.pt")

    if success:
        logger.info("Federated learning round completed successfully.")
    else:
        logger.warning("Weights uploaded but server did not confirm the round.")


# ===========================================================================
# ENTRY POINT
# ===========================================================================
if __name__ == "__main__":
    asyncio.run(connect_and_train())
