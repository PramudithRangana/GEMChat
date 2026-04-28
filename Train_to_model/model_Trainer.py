import argparse
import os
import sys
import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
import signal

# sys.path so 'src' can be imported from anywhere
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from src.dataset import NextTokenDataset
from src.model import MiniGEM, MiniGEMConfig
from src.tokenizer import SimpleTokenizer
from src.utils import load_config, set_seed, get_device

from logger.logger import setup_logging
import logging

setup_logging("logs/model_Trainer.log") # If run the program from .\Train_to_model, the log file also create inside it.
logger = logging.getLogger(__name__)
logger.info("⚡ Starting Model Training Process...")

torch.set_num_threads(4)  # Set this to the number of physical cores you have

# ======== ANSI COLORS ========
RED, GREEN, YELLOW, CYAN, RESET = "\033[91m", "\033[92m", "\033[93m", "\033[96m", "\033[0m"


class ModelTrainer:
    def __init__(self, config_path, load_from_checkpoint=None, learn_rate=None):
        self.config = load_config(config_path)
        set_seed(self.config.get("seed", 42))

        if learn_rate is not None:
            self.config["learning_rate"] = learn_rate

        self.learning_rate = self.config.get("learning_rate", 5e-4)
        self.batch_size = self.config.get("batch_size", 16)
        self.model_name = self.config.get("model_name", "miniGEM.model")

        self.start_epoch = 0
        self.current_epoch = 0

        # Setup Device
        device_cfg = self.config.get("device", "auto").lower()

        # Final device check
        if device_cfg == "cpu":
            self.device = torch.device("cpu")

        elif device_cfg == "cuda":
            if torch.cuda.is_available():
                logger.info(f"🚀 Training on GPU: {torch.cuda.get_device_name(0)}")
                print(f"{GREEN}🚀  Training on GPU: {torch.cuda.get_device_name(0)}{RESET}")

                self.device = torch.device("cuda")

            else:
                logger.info(
                    "💻 GPU not found. Training on CPU (⚠  CUDA requested but not available. Falling back to CPU).")
                print(
                    f"{YELLOW}💻  GPU not found. Training on CPU (⚠  CUDA requested but not available. Falling back to CPU).{RESET}")

                self.device = torch.device("cpu")

        else:  # auto
            self.device = get_device()

        # Components
        self.tokenizer = self._setup_tokenizer()
        self.train_loader = self._setup_dataloader()
        self.model = self._setup_model()

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate
        )

        # Resume
        if load_from_checkpoint:
            self._load_checkpoint(load_from_checkpoint)

        # CTRL+C handler
        signal.signal(signal.SIGINT, self._handle_interrupt)

    # =========================
    # SETUP
    # =========================
    def _setup_tokenizer(self):
        # Use ROOT to avoid "../" confusion
        path = os.path.join(ROOT, self.config.get("TOKENIZER_PATH", "DATA/tokenized/tokenizer.json"))
        if not os.path.exists(path):
            logger.info(f"❌ Tokenizer not found at {path}")
            raise FileNotFoundError(f"{RED}❌ Tokenizer not found at {path}{RESET}")

        tokenizer = SimpleTokenizer.load(path)
        logger.info(f"✅ Tokenizer loaded | Vocab: {tokenizer.vocab_size}")
        print(f"{GREEN}✅  Tokenizer loaded | Vocab: {tokenizer.vocab_size}{RESET}")

        return tokenizer

    def _setup_dataloader(self):
        data_path = self.config.get("TOKEN_IDS_PATH", "../DATA/tokenized/token_ids.npy")

        if not os.path.exists(data_path):
            logger.info(f"❌ Data IDs not found at {data_path}")
            raise FileNotFoundError(f"{RED} ❌ Data IDs not found at {data_path}{RESET}")

        # Load pre-tokenized data using memory mapping for efficiency
        token_ids = np.load(data_path, mmap_mode='r')

        logger.info(f"📊 Data Loaded | Total Tokens: {len(token_ids)}")
        print(f"{GREEN}📊  Data Loaded | Total Tokens: {len(token_ids)}{RESET}")

        dataset = NextTokenDataset(token_ids, seq_len=self.config.get("block_size", 64))
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=True
        )

    def _setup_model(self):
        model_cfg = MiniGEMConfig(
            vocab_size=self.tokenizer.vocab_size,
            block_size=self.config.get("block_size", 64),
            n_embd=self.config.get("n_embd", 128),
            n_head=self.config.get("n_head", 4),
            n_layer=self.config.get("n_layer", 2),
            dropout=self.config.get("dropout", 0.1),
        )
        return MiniGEM(model_cfg).to(self.device)

        # =========================

    # CHECKPOINT
    # =========================

    def _load_checkpoint(self, path):
        logger.info(f"🔄 Loading checkpoint: {path}")
        print(f"{CYAN}🔄  Loading checkpoint: {path}{RESET}")

        checkpoint = torch.load(path, map_location=self.device)

        # Check vocab
        ckpt_vocab = checkpoint.get("vocab_size")
        if ckpt_vocab and ckpt_vocab != self.tokenizer.vocab_size:
            logger.info(f"⚠ Mismatched brain size detected !")
            logger.info(f"❌ Tokenizer mismatch ! Cannot resume.")
            print(f"{RED}❌  Tokenizer mismatch ! Cannot resume.{RESET}")
            return

        try:
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            self.start_epoch = checkpoint.get("epoch", 0) + 1

            logger.info(f"✅ Successfully Resumed from epoch {self.start_epoch}")
            print(f"{GREEN}✅  Successfully Resumed from epoch {self.start_epoch}{RESET}")

        except Exception as e:
            logger.info(f"⚠ Failed to load checkpoint: {e}")
            print(f"{YELLOW}⚠  Failed to load checkpoint: {e}")

            logger.info("🚀 Starting from scratch...")
            print(f"{CYAN}🚀  Starting from scratch...{RESET}")

    # =========================
    # TRAIN
    # =========================
    def train(self):
        epochs = int(self.config.get("epochs", 5))
        save_every = self.config.get("save_every", 1)

        logger.info(f"🚀 Starting Training on {self.device}...")
        print(f"{CYAN}🚀  Starting Training on {self.device}...{RESET}\n")

        self.model.train()
        try:
            for epoch in range(self.start_epoch, epochs):
                self.current_epoch = epoch

                epoch_loss = 0.0
                progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch + 1}/{epochs}", colour="cyan")

                for x, y in progress_bar:
                    x, y = x.to(self.device), y.to(self.device)
                    # Forward Pass
                    logits, loss = self.model(x, y)

                    # Backward Pass
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()

                    epoch_loss += loss.item()
                    progress_bar.set_postfix(loss=f"{loss.item():.4f}")

                avg_loss = epoch_loss / len(self.train_loader)
                print(f"{CYAN}📉  Epoch {epoch + 1} Avg Loss: {avg_loss:.4f}{RESET}")

                if (epoch + 1) % save_every == 0:
                    self.save(f"miniGEM_epoch_{epoch + 1}.pt", epoch)

            # Final save
            self.save(self.model_name, epochs - 1)

            logger.info(f"✅ Training completed !")
            print(f"{GREEN}✅  Training completed Successfully !{RESET}")

        except KeyboardInterrupt:
            print(f"\n{YELLOW}⚠  Training interrupted! Saving checkpoint...{RESET}")
            self.save("INTERRUPTED.pt", self.current_epoch)

    def save(self, filename, epoch):
        if not filename:
            filename = "miniGEM.model"

        # Logic: If it's an 'epoch' model, put it in /checkpoints/, otherwise in /models/
        if "epoch" in filename:
            target_dir = os.path.join(ROOT, "checkpoints")
        else:
            target_dir = os.path.join(ROOT, "checkpoints", "models")

        os.makedirs(target_dir, exist_ok=True)
        path = os.path.join(target_dir, filename)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": self.config,
            "epoch": epoch,
            "vocab_size": self.tokenizer.vocab_size
        }, path)

        logger.info(f"💾 Saved: {path}")
        print(f"{CYAN}💾  Saved:{RESET} {YELLOW}{path}{RESET}")

    # =========================
    # CTRL+C HANDLER
    # =========================

    def _handle_interrupt(self, sig, frame):
        logger.info(f"🛑 CTRL+C detected ! Saving model...")
        print(f"\n{RED}🛑  CTRL+C detected !{RESET} {YELLOW}Saving model...{RESET}")
        self.save("INTERRUPTED.pt", self.start_epoch)
        sys.exit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/config.json")

    # to existing miniGEM.model
    parser.add_argument("--resume", type=str, help="Path to existing model to fine-tune")
    parser.add_argument("--lr", type=float)

    args = parser.parse_args()

    trainer = ModelTrainer(args.config, load_from_checkpoint=args.resume, learn_rate=args.lr)
    trainer.train()

# py .\model_Trainer.py --resume "..\checkpoints\miniGEM_epoch_3.pt"
# py .\Train_to_model\model_Trainer.py --resume "\checkpoints\miniGEM_epoch_3.pt
