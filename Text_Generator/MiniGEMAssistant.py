import random
import os
import sys
import re

# 1. Setup Paths
# This finds the 'GEMChat' folder
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)
# 2. Imports (Now that ROOT is in sys.path) 
from Text_Generator.TxtGenerate import MiniGEMGenerator
from src.processor import TextProcessor

from logger.logger import setup_logging
import logging

setup_logging("logs/mini_gem_assist.log")
logger = logging.getLogger(__name__)
logger.info("⚡ Starting Text Generating Process...")


class MiniGEMAssistant: 
    def __init__(self):
        logger.info("🔧 Initializing MiniGEM Assistant...")
        print("🔧 Initializing MiniGEM Assistant...") 
 
        # Absolute path to config 
        config_path = os.path.join(ROOT, "config", "config.json") 
         
        # Absolute path to model 
        model_path = os.path.join(ROOT, "checkpoints", "models", "miniGEM.model")
        self.generator = MiniGEMGenerator(  
            model_path=model_path,    
            config_path=config_path
        )  
        self.processor = TextProcessor( 
            intents_path=os.path.join(ROOT, "DATA", "intent", "intents.json") 
        )  

        self.user_name = "User" 
        self.history = [] # Short-term memory 
    
    def _format_prompt(self, user_input):
        """Creates a prompt including recent conversation history."""
        # 1. Start with the 'System Instruction'
        system_prompt = "Instruction: Act as a helpful assistant.\n"

        # 2. Add the last 2-3 turns of history
        context = ""
        for old_user, old_bot in self.history[-2:]:
            context += f"User: {old_user}\nAssistant: {old_bot}\n"
            # 3. Combine everything
        return f"{system_prompt}{context}User: {user_input}\nAssistant:"

    def detokenize(self, text):
        """Fixes 'word . word' to 'word. word' and handles ' ( word ) '"""
        # Fix spaces before punctuation: "hello ." -> "hello."
        text = re.sub(r'\s+([,.!?;:])', r'\1', text)

        # Fix spaces after punctuation if needed (ensure one space after)
        text = re.sub(r'([,.!?;:])(?=[^\s])', r'\1 ', text)

        # Fix parentheses: "( word )" -> "(word)"
        text = re.sub(r'\(\s+', '(', text)
        text = re.sub(r'\s+\)', ')', text)

        # Fix contractions: "don ' t" -> "don't"
        text = re.sub(r"\s+'\s+", "'", text)

        # Capitalize the first letter of the response
        text = text.strip()
        if text:
            text = text[0].upper() + text[1:]

        return text

    def run(self):
        """The main interaction loop.""" 
        print("\n" + "="*40) 
        print("🤖 MiniGEM: Hello! I am your personal assistant.") 
        print("   Type 'quit' or 'exit' to stop.") 
        print("="*40 + "\n") 
        
        while True:
            try: 
                user_input = input(f"{self.user_name}: ").strip() 
                if not user_input: 
                    continue 
                if user_input.lower() in ["exit", "quit"]: 
                    print("🤖 MiniGEM: Goodbye! Have a great day.") 
                    break 
                
                # STEP 1: Intent Recognition (The Fast Path) 
                intent = self.processor.recognize_intent(user_input) 
                
                # STEP 2: Handle specific hardcoded intents from intents.json 
                if intent == "TellJoke": 
                    # Grab a joke from your JSON instead of using the model 
                    jokes = self.processor.intents.get("TellJoke", ["I'm out of jokes!"]) 
                    print(f"🤖 MiniGEM: {random.choice(jokes)}") 
                    continue 
                                
                elif intent == "AskAboutMySelf": 
                    print("🤖 MiniGEM: I am MiniGEM, a small-scale AI running entirely on your CPU!") 
                    continue 
    
                # STEP 3: The "Think" Path (Generative AI) 
                # If it's a general question or biology query, use the model 
                print("⏳ Thinking...", end="\r") 

                prompt = self._format_prompt(user_input) 

                # We use a slightly lower temperature for 'General Knowledge'  
                # to keep facts accurate. 
                response = self.generator.generate( 
                    prompt,  
                    max_new_tokens=40,  
                    temperature=0.85,
                    top_k=40
                )

                # FIX 1: Case-insensitive split to catch 'assistant:', 'Assistant:', 'ASSISTANT:'
                # We split by the pattern and take the last piece
                parts = re.split(r'assistant:', response, flags=re.IGNORECASE)
                final_text = parts[-1].strip()

                # FIX 2: Prevent the model from hallucinating a new "User:" line
                # If the model starts typing "User: ..." after its answer, cut it off.
                final_text = re.split(r'user:', final_text, flags=re.IGNORECASE)[0].strip()
                final_text = re.split(r'instruction:', final_text, flags=re.IGNORECASE)[0].strip()
                clean_text = self.detokenize(final_text)

                # FIX 3: REMOVE ONE OF THE APPENDS. Keep only this one:
                self.history.append((user_input, clean_text))
                print(f"🤖 MiniGEM: {clean_text}")

            except KeyboardInterrupt:
                break 
            except Exception as e:
                logger.info(f"⚠ Assistant Error: {e}")
                print(f"⚠ Assistant Error: {e}") 


if __name__ == "__main__":
    assistant = MiniGEMAssistant() 
    assistant.run()
