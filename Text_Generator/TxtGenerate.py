import torch
import torch.nn.functional as F

import os
import sys
# sys.path so 'src' can be imported from anywhere
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from src.model import MiniGEM, MiniGEMConfig  
from src.tokenizer import SimpleTokenizer  
from src.utils import load_config, get_device

from logger.logger import setup_logging
import logging

setup_logging("logs/txt_Generate.log")
logger = logging.getLogger(__name__)
logger.info("⚡ Starting Text Generating Process...")


class MiniGEMGenerator:  
    def __init__(self, model_path, config_path):  
        self.config = load_config(config_path)  
        self.tokenizer = SimpleTokenizer.load(self.config["TOKENIZER_PATH"])  

        # CPU is your primary device 
        self.device = get_device()

        model_cfg = MiniGEMConfig(  
            vocab_size=self.tokenizer.vocab_size,  
            block_size=self.config.get("block_size", 64),  
            n_embd=self.config.get("n_embd", 128),  
            n_head=self.config.get("n_head", 4),  
            n_layer=self.config.get("n_layer", 2)  
        )  

        self.model = MiniGEM(model_cfg).to(self.device)  
        self._load_weights(model_path)  
        self.model.eval()  
    
    def _load_weights(self, path):  
        checkpoint = torch.load(path, map_location=self.device)  
        state_dict = checkpoint.get("model_state_dict", checkpoint)  
        self.model.load_state_dict(state_dict) 

        # We print this once during Assistant startup
        logger.info("✅ Model weights loaded.")
        print("✅ Model weights loaded.")

    @torch.no_grad()  
    def generate(self, prompt, max_new_tokens=50, temperature=1.0, top_k=None):  
       # Convert prompt to IDs 
        tokens = self.tokenizer.encode(prompt) 
        if not tokens: # Handle empty prompts
            return "" 
            
        idx = torch.tensor([tokens], dtype=torch.long).to(self.device)  
    
        for _ in range(max_new_tokens):  
            # Crop to block_size 
            idx_cond = idx[:, -self.config.get("block_size", 64):]  
            output = self.model(idx_cond)  

            # Handle the (logits, loss) vs logits return 
            logits = output[0] if isinstance(output, tuple) else output 

            # Apply temperature 
            logits = logits[:, -1, :] / max(temperature, 1e-6) 
            if top_k is not None:  
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))  
                logits[logits < v[:, [-1]]] = -float('Inf')  

            probs = F.softmax(logits, dim=-1)  
            next_id = torch.multinomial(probs, num_samples=1)  
            idx = torch.cat((idx, next_id), dim=1)  

        # Decode the full result 
        full_text = self.tokenizer.decode(idx[0].tolist()) 
        
        # ✨MODIFICATION: Return only the NEW text 
        # This allows the Assistant to display only the answer 
        return self.strip_prompt(full_text, prompt) 
        
    def strip_prompt(self, generated_text, prompt): 
        """Removes the prompt from the generated string.""" 
        if generated_text.startswith(prompt): 
            return generated_text[len(prompt):].strip() 
        return generated_text 


# This block ONLY runs if you run TxtGenerate.py directly.
# It will NOT run when imported by MiniGEMAssistant.py.
if __name__ == "__main__": 
    generator = MiniGEMGenerator(  
        model_path="checkpoints/models/miniGEM.model",
        config_path="config/config.json"  
    )
    logger.info(f"Test: {generator.generate('The', max_new_tokens=10)}")
    print(f"Test: {generator.generate('The', max_new_tokens=10)}")
