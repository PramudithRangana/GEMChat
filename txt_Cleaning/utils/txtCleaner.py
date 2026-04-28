from .numXtractor import NumberToTextConverter  # custom module
import re
import unicodedata


class TxtCleaner:
    def __init__(self, flags, text: str):
        self.flags = flags
        self.text = text

    def clean_text(self):
        text = self.text
        params = self.flags # Now a dictionary passed from outside

        if params.get("meta_apostrophes"):
            # Replace smart quotes/apostrophes with ASCII equivalents
            text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')

        if params.get("meta_unicode"):
            # Normalize unicode (e.g., Tréville → Treville)
            text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('utf-8')

        if params.get("meta_underscores"):
            # Remove multiple underscores (e.g., to_____one)
            text = re.sub(r'[_]{3,}', ' ', text)

        if params.get("meta_paginate"): 
            # Removes numbers that are on their own line with nothing else around them
            # The [ \t]* handles spaces or tabs on that line
            text = re.sub(r"^\s*\d{1,3}\s*$", "", text, flags=re.MULTILINE)

        if params.get("meta_hyphen"):
            # Fix broken words from hyphenation at line breaks
            text = re.sub(r"-\s*\n\s*", "-", text)

        if params.get("meta_whitespace"):
            # Normalize whitespace
            # Convert tabs/multiple spaces to single space
            text = re.sub(r"[ \t]+", " ", text)
            # Ensure punctuation doesn't have a space BEFORE it (optional, depends on your tokenizer)
            # Only do this if you DON'T want the tokenizer to treat punctuation as separate tokens
            # text = re.sub(r'\s+([,.!?;:])', r'\1', text)
            text = re.sub(r'\s+', ' ', text)

        if params.get("meta_ocr"):
            # Fix OCR errors
            text = text.replace(" il.", " it.")
            text = text.replace("", " ")

        if params.get("meta_decoline"):
            # Remove decorative lines like "* * * * *"
            text = re.sub(r'^\s*(\*\s*){3,}\s*$', '', text, flags=re.MULTILINE)

        if params.get("meta_romannum"):
            # Remove standalone Roman numerals (common in headers)
            text = re.sub(r"^\s*[IVXLCDM]+\s*$", "", text, flags=re.MULTILINE)

        if params.get("meta_citation"):
            text = re.sub(r'\[\d+\]', '', text)
            text = re.sub(r'\[\w+\] {1}', '', text)
            text = re.sub(r'[^a-zA-Z0-9\s\.\,\?\!\'\-\(\)]', '', text)
            text = re.sub(r'\s+', ' ', text)
        
        if params.get("meta_citation"): 
            # Remove the specific [1] [a] citations first 
            text = re.sub(r'\[\d+\]', '', text)
            text = re.sub(r'\[\w+\]\s?', '', text)

        if params.get("meta_cur_per"): 
            # include Currency and Percentages
            # Added: $ € £ ¥ % 
            text = re.sub(r'[^a-zA-Z0-9\s\.\,\?\!\'\-\(\)\$\€\£\¥\%]', '', text)
            text = re.sub(r'\s+', ' ', text)

        if params.get("meta_yeartxt"):
            # Matches 4-digit numbers (1000-2999) NOT surrounded by other digits 
            text = re.sub(r'\b([12][0-9]{3})\b',  
                          lambda m: NumberToTextConverter(int(m.group(0))).convert(),  
                          text)
        
        if params.get("meta_numtxt"): 
            # This regex matches numbers with optional commas:  
            # e.g., 950,000 or 1,234,567 or 99 
            text = re.sub(r'\b(\d{1,3}(?:,\d{3})*|\d+)\b', 
                    lambda m: NumberToTextConverter(int(m.group(0).replace(',', ''))).convert(), 
                    text) 

        if params.get("meta_rm_brac"):
            # Remove brackets ONLY (keep text inside)
            text = re.sub(r'[\[\(\{]', '', text)
            text = re.sub(r'[\]\)\}]', '', text)

        if params.get("meta_dl_brac"):
            # Remove bracketed content entirely
            text = re.sub(r'\([^)]*\)', '', text)   # ()
            text = re.sub(r'\[[^\]]*\]', '', text)  # []
            text = re.sub(r'\{[^}]*\}', '', text)   # {}

        return text.strip()
