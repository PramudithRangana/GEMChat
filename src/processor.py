import json 
import os 
import re 
from src.helpers.STOP_WORDS import STOP_WORDS


class TextProcessor: 
    def __init__(self, intents_path="DATA/intent/intents.json"): 
        self.stop_words = STOP_WORDS 
        self.intents = self._load_intents(intents_path) 
    
    def _load_intents(self, path): 
        if os.path.exists(path): 
            with open(path, 'r', encoding='utf-8') as f: 
                return json.load(f) 
        print("⚠ Warning: intents.json not found.") 
        return {}
 
    def get_keywords(self, text): 
        """Clean text and remove stop words using your custom list.""" 
        # Remove punctuation and lowercase 
        words = re.findall(r'\w+', text.lower()) 
        return [w for w in words if w not in self.stop_words] 

    def recognize_intent(self, text): 
        """ 
        Matches user input against intents.json. 
        Returns the intent name if a match is found, otherwise 'GENERAL'. 
        """ 
        text = text.lower().strip() 
         
        # 1. Check for exact or keyword matches in intents.json 
        for intent_name, examples in self.intents.items(): 
            for example in examples: 
                # If the user input is inside the example or vice versa 
                if text in example.lower() or example.lower() in text: 
                    return intent_name 
         
        # 2. Basic fallback rules (The 'steering wheel') 
        if any(w in text for w in ["how", "what", "why", "when", "who", "which"]): 
            return "QUESTION" 
         
        return "GENERAL"