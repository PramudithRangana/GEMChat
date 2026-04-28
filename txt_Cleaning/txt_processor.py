import sys
from pathlib import Path
from .utils.txtCleaner import TxtCleaner
from .utils.arg_parser import ARGParser
import logging
from logger.logger import setup_logging

# DEFINE DATA DIRECTORIES
ROOT_DIR = Path.cwd()
RAW_DIR = ROOT_DIR / "DATA" / "raw" # GLOBAL (From ROOT Dir)
# RAW_DIR = ROOT_DIR / "txt_Cleaning" / "raw_data" # LOCAL
CLEAN_DIR = ROOT_DIR / "DATA" / "processed"

# Ensure directories exist
if not RAW_DIR.exists() or not RAW_DIR.is_dir():
    print("❌ Invalid directory path")
    sys.exit(1)

# INITIALIZE LOGGER
setup_logging("logs/txt_processor.log")
logger = logging.getLogger(__name__)
logger.info("⚡ Starting text cleaning process...")

# ======== ANSI COLORS ========
RED, GREEN, YELLOW, CYAN, RESET = "\033[91m", "\033[92m", "\033[93m", "\033[96m", "\033[0m"

def process_all_files(flags):
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    for file_path in RAW_DIR.glob("*.txt"):
        if not file_path:
            logger.warning(f"⚠ No.txt files found in {RAW_DIR}")
            return
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            raw_text = f.read()

        cleaner = TxtCleaner(flags, raw_text)
        cleaned = cleaner.clean_text()

        out_path = CLEAN_DIR / file_path.name
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(cleaned)

        logger.info(f"✅ Cleaned: {file_path.name} → {out_path}")
        print(f"✅ {GREEN}Cleaned:{RESET} {YELLOW}{file_path.name}{RESET} → {CYAN}{out_path}{RESET}")


if __name__ == '__main__': 
    try:
        # 1. Parse args ONCE at the start 
        raw_flags = sys.argv[1:] 
        parsed_params = ARGParser.parse_args(raw_flags)
         
        # 2. Pass the dictionary to the processing loop 
        process_all_files(parsed_params) 
    except KeyboardInterrupt: 
        sys.exit()

# python -m txt_Cleaning.txt_processor
