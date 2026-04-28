import os
import glob 
import json 
import argparse 
import numpy as np 
from pathlib import Path 
import logging

from logger.logger import setup_logging
setup_logging("logs/prepare_data.log")

from src.tokenizer import SimpleTokenizer

logging.info("📝 Data Preparing..")

# ======== ANSI COLORS ========
RED, GREEN, YELLOW, CYAN, RESET = "\033[91m", "\033[92m", "\033[93m", "\033[96m", "\033[0m"


class DataPipeline: 
    """Handles the end-to-end transformation of raw text into model-ready IDs.""" 

    def __init__(self, config_path=None, _overrides=None):
        self.config = self._load_config(config_path) 
        if _overrides:
            self.config.update(_overrides)

        # Initialize the tokenizer component 
        self.tokenizer = SimpleTokenizer( 
            lowercase=self.config.get("lowercase", True), 
            remove_roman=self.config.get("remove_roman", True), 
            separate_punct=self.config.get("separate_punct", True) 
        ) 
        self.special_tokens = ["<PAD>", "<UNK>"] 

    def _load_config(self, path): 
        """Loads configuration from JSON if it exists.""" 
        if path and os.path.exists(path): 
            with open(path, "r", encoding="utf-8") as f: 
                return json.load(f) 
        return {} 

    def _get_file_iterator(self, raw_glob): 
        """Generator to yield text from files one by one (Memory Efficient).""" 
        files = glob.glob(raw_glob, recursive=True) 
        if not files:
            logging.info(f"🚫 No files found matching: {raw_glob}")
            print(f"🚫  {RED}No files found matching: {raw_glob}{RESET}")
            raise FileNotFoundError(f"No files found matching: {raw_glob}") 
        
        for file_path in files: 
            try: 
                yield Path(file_path).read_text(encoding="utf-8") 
            except Exception as e:
                logging.info(f"⚠ Error reading {file_path}: {e}")
                print(f"⚠  {YELLOW}Error reading {file_path}: {e}{RESET}")
    
    def _inject_special_tokens(self): 
        """Ensures the vocabulary starts with reserved special tokens.""" 
        new_stoi = {token: i for i, token in enumerate(self.special_tokens)} 
        offset = len(self.special_tokens) 
    
        for token, old_id in self.tokenizer.stoi.items(): 
            if token not in new_stoi: 
                new_stoi[token] = offset 
                offset += 1 

        self.tokenizer.stoi = new_stoi 
        self.tokenizer.itos = {i: t for t, i in new_stoi.items()} 

    def run(self, raw_glob, out_tokenizer, out_ids): 
        """Executes the full pipeline: Load -> Vocab -> Encode -> Save.""" 
        # 1. Build Vocabulary
        logging.info(f"📂 Phase 1: Building vocabulary from {raw_glob}")
        print(f"📂  {GREEN}Phase 1: Building vocabulary from {raw_glob}{RESET}")
        self.tokenizer.build_vocab(
            self._get_file_iterator(raw_glob),  
            min_freq=self.config.get("min_freq", 1) 
        ) 
        
        self._inject_special_tokens() 
        logging.info(f"✅ Vocab Size: {self.tokenizer.vocab_size} (Special tokens included)")
        print(f"✅  {GREEN}Vocab Size: {self.tokenizer.vocab_size} (Special tokens included){RESET}")

        # 2. Encode to Numerical IDs
        logging.info("🔢 Phase 2: Encoding text to IDs...")
        print(f"🔢  {GREEN}Phase 2: Encoding text to IDs..{RESET}")

        all_ids = []
        unk_id = self.tokenizer.stoi.get("<UNK>", 1) 
        
        for text in self._get_file_iterator(raw_glob): 
            tokens = self.tokenizer.tokenize(text) 
            ids = [self.tokenizer.stoi.get(t, unk_id) for t in tokens] 
            all_ids.extend(ids) 
        
        # 3. Persistence (Saving) 
        os.makedirs(os.path.dirname(out_ids), exist_ok=True) 
        os.makedirs(os.path.dirname(out_tokenizer), exist_ok=True) 
        
        np.save(out_ids, np.array(all_ids, dtype=np.int32)) 
        self.tokenizer.save(out_tokenizer)

        logging.info(f"🚀 Success ! Total Tokens: {len(all_ids)}")
        logging.info(f"💾 Saved to: {out_ids} and {out_tokenizer}")
        print(f"🚀  {GREEN}Success !{RESET} {YELLOW}Total Tokens:{RESET} {CYAN}{len(all_ids)}{RESET}")
        print(f"💾  {GREEN}Saved to:{RESET} {YELLOW}{out_ids}{RESET} and {CYAN}{out_tokenizer}{RESET}")


if __name__ == "__main__": 
    parser = argparse.ArgumentParser(description="Data Preparation") 

    parser.add_argument("--raw_glob", required=True) 
    parser.add_argument("--out_tokenizer", required=True) 
    parser.add_argument("--out_ids", required=True) 
    parser.add_argument("--config", default="config/config.json") 
    parser.add_argument("--remove_roman", type=str) 
    parser.add_argument("--separate_punct", type=str) 

    args = parser.parse_args() 

    # Convert CLI string flags to boolean/None 
    def clean_bool(val): 
        if val is None: return None 
        return val.lower() == "true" 
 
    overrides = { 
        "remove_roman": clean_bool(args.remove_roman), 
        "separate_punct": clean_bool(args.separate_punct)
    }

    # Filter out None values so the config default takes over 
    overrides = {k: v for k, v in overrides.items() if v is not None} 

    # Initialize and run the pipeline 
    pipeline = DataPipeline(config_path=args.config, _overrides=overrides)
    pipeline.run( 
        raw_glob=args.raw_glob, 
        out_tokenizer=args.out_tokenizer, 
        out_ids=args.out_ids 
    )

# python prepare_data.py --raw_glob "../TRAINING_DATA/*.txt" --out_tokenizer "../DATA/tokenizer.json" --out_ids "../DATA/token_ids.npy"
