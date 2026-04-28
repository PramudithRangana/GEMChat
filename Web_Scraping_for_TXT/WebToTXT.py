import requests
from bs4 import BeautifulSoup
import os
from logger.logger import setup_logging
import logging

setup_logging("logs/WebToTXT.log")

# --- MODULE INTEGRATION --
# Dynamically add the txt_Cleaning folder to Python's search path
# We assume both folders live in the same parent directory

from pathlib import Path
import sys

CURRENT_DIR = Path(__file__).parent
CLEANER_PATH = CURRENT_DIR.parent / "txt_Cleaning"

try:
    from txt_Cleaning.utils.txtCleaner import TxtCleaner # Absolute path from root
except ImportError:
    logging.info(f"⚠ Warning: TxtCleaner module not found at {CLEANER_PATH}")
    print("⚠ Warning: TxtCleaner module not found at", CLEANER_PATH)
# -------------------------


class SourceManager:
    SOURCES = { 
        "wikipedia": "https://en.wikipedia.org/wiki/",
        "simple_wiki": "https://simple.wikipedia.org/wiki/",
        "britannica": "https://www.britannica.com/place/",
        "nasa": "https://solarsystem.nasa.gov/planets/",
        "gutenberg": "https://www.gutenberg.org/cache/epub/",
        "natgeo": "https://www.nationalgeographic.com/"
    }

    HISTORY_FILE = "current_url.txt"

    @classmethod 
    def get_url(cls, provider, topic): 
        base = cls.SOURCES.get(provider.lower()) 
        if not base: 
            raise ValueError(f"Provider {provider} not found.") 
        if provider.lower() == "gutenberg": 
            return f"{base}{topic}/pg{topic}.txt" 
        return f"{base}{topic}" 

    @classmethod
    def is_visited(cls, url):
        """Checks if the URL exists in the history file."""
        if not os.path.exists(cls.HISTORY_FILE):
            return False
        with open(cls.HISTORY_FILE, "r", encoding="utf-8") as f:
            # Using a generator for memory efficiency
            return any(line.strip() == url for line in f)

    @classmethod
    def mark_visited(cls, url):
        """Logs the URL to the history file."""
        with open(cls.HISTORY_FILE, "a", encoding="utf-8") as f:
            f.write(url + "\n")


class WebPageScraper: 
    def __init__(self):
        self.headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}

        # Default flags for the cleaner (Change these as needed)
        self.cleaning_flags = {
            "meta_whitespace": True,
            "meta_citation": True,
            "meta_unicode": True,
            "meta_apostrophes": True,
            "meta_underscores": True,
            "meta_hyphen": True,
            "meta_rm_brac": True,
            "meta_cur_per": True,
            "meta_paginate": True
        }
    
    def scrape_topic(self, provider, topic, save_dir):
        url = SourceManager.get_url(provider, topic)
        logging.info(f"⏳ Attempting to fetch: {url}")

        try:
            response = requests.get(url, headers=self.headers, timeout=15)

            if response.status_code == 404:
                logging.info(f"❗ FAILED: 404 Error. The link '{url}' does not exist.")
                return

            if response.status_code != 200:
                logging.info(f"❗ FAILED: Status {response.status_code} for {provider}")
                return

            soup = BeautifulSoup(response.text, 'html.parser')

            # IMPROVED: NatGeo and Britannica often use 'article' or 'div' tags instead of just 'p'
            if provider == "natgeo":
                # NatGeo specific content container
                content_div = soup.find('div', class_='Article__Content')
                paragraphs = content_div.find_all('p') if content_div else soup.find_all('p')
            else:
                paragraphs = soup.find_all('p')

            content = " ".join([p.get_text() for p in paragraphs if len(p.get_text().split()) > 5])

            if len(content) < 100:
                logging.info(f"❕ WARNING: Only found {len(content)} characters. Site might be blocking us or structure changed.")
                return

             # --- Call the cleaner directly from the sub-package  --
            cleaner = TxtCleaner(self.cleaning_flags, content)
            cleaned_data = cleaner.clean_text()

            # Save logic...
            file_path = os.path.join(save_dir, f"{provider}_{topic.replace('/', '_')}.txt")
            os.makedirs(save_dir, exist_ok=True)
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(cleaned_data)

            logging.info(f"✔️ SUCCESS: Saved {len(cleaned_data)} chars to {file_path}")

        except Exception as e:
            logging.info(f"❌ CRITICAL ERROR: {e}")

def run_scraper(provider, topic, save_path): 
    scraper = WebPageScraper() 
    scraper.scrape_topic(provider, topic, save_path)
