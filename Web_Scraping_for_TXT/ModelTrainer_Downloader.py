from .WebToTXT import run_scraper
from .WebToTXT import SourceManager # Relative
from .QA_DatasetDownloader import DatasetDownloader # Relative
from logger.logger import setup_logging # Absolute
import logging

setup_logging("logs/train_data.log")
logger = logging.getLogger(__name__)
logger.info("⚡ Starting Web Scraping Process...")

def q_a_downloader():
    downloader = DatasetDownloader() 
     
    # Download Q&A Data (SQuAD Example - Already Downloaded !)
    # squad_url = "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json"
    # raw_json = downloader.download_file(squad_url, "squad_train.json")
    
    raw_json = "DATA/raw/squad_train.json"  # Manually set the downloaded 'json' file path
    
    if raw_json: 
        # Convert to Model-Ready Text 
        downloader.convert_squad_to_qa_txt(raw_json, "squad_qa_processed.txt", limit=2000)


def start_collection():
    selected_provider = "wikipedia"
    output_directory = "training_data"
    topics_to_download = [
        "artimis"
    ]

    for topic in topics_to_download:
        url = SourceManager.get_url(selected_provider, topic)
    
        # Refactored Check
        if SourceManager.is_visited(url):
            logger.info(f"📑 SKIPPING: {topic} (Already visited)")
            print(f"📑 SKIPPING: {topic} (Already visited)")
            continue

        logger.info(f"📥 NEW TOPIC: {topic}. Downloading...")
        print(f"📥 NEW TOPIC: {topic}. Downloading...")
        run_scraper(selected_provider, topic, output_directory)

        # Refactored Update
        SourceManager.mark_visited(url)

    logger.info("📜 --- Process Completed ---\n")
    print(f"📜 --- Process Completed ---\n")


def run_data_pipeline():
    # Download Question & Answer Data to train the model
    # q_a_downloader()

    # Wikipedia or preferred something scraping...
    start_collection()


if __name__ == "__main__":
    run_data_pipeline()

# python -m Web_Scraping_for_TXT.ModelTrainer_Downloader
