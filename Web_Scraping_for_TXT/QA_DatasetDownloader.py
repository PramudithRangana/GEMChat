import os 
import json 
import requests 
import logging

logger = logging.getLogger(__name__)


class DatasetDownloader:
    def __init__(self, base_dir="DATA/raw"):
        logger.info("⚡ Starting QA Dataset Downloading Process...")

        # Anchor everything to the project root
        self.root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.save_dir = os.path.join(self.root, base_dir)
        os.makedirs(self.save_dir, exist_ok=True)

    def download_file(self, url, filename):
        """Downloads a raw file (JSON/CSV) from a URL."""
        path = os.path.join(self.save_dir, filename)

        logger.info(f"📡 Downloading: {url}")
        print(f"📡 Downloading: {url}")

        try:
            response = requests.get(url, stream=True)
            response.raise_for_status()

            with open(path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)

            logger.info(f"✅ Downloaded to: {path}")
            print(f"✅ Downloaded to: {path}")
            return path

        except Exception as e:
            print(f"❌ Download failed: {e}")
            return None

    def convert_squad_to_qa_txt(self, json_path, output_filename, limit=1000):
        """
        Specific converter for SQuAD format.
        Turns complex JSON into: Question: ... Answer: ... ###
        """
        output_path = os.path.join(self.root, "DATA/processed", output_filename)

        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        count = 0
        with open(output_path, 'w', encoding='utf-8') as out:
            for article in data['data']:
                for paragraph in article['paragraphs']:
                    for qa in paragraph['qas']:
                        if count >= limit:
                            break
                        question = qa['question']

                        # SQuAD 2.0 has 'answers' list; we take the first one
                        if qa['answers']:
                            answer = qa['answers'][0]['text']
                            out.write(f"Question: {question}\nAnswer: {answer}\n###\n")
                            count += 1
                    if count >= limit: break
                if count >= limit: break

        logger.info(f"✨  Created {count} Q&A pairs at: {output_path}")
        print(f"✨  Created {count} Q&A pairs at: {output_path}")
