from typing import List, Optional
import re

class SmartComposeEngine:
    """
    Lightweight engine to generate suggestions based on user history.
    """
    def __init__(self, history_prompts: List[str]):
        self.history = self.process_history(history_prompts)

    def process_history(self, prompts: List[str]) -> List[str]:
        # Clean, unique prompts, sorted by length descending to find longest matches first
        unique_prompts = list(set(p.strip() for p in prompts if p and len(p.strip()) > 3))
        return sorted(unique_prompts, key=len, reverse=True)

    def update_history(self, prompts: List[str]):
        """Dynamically update the history bank."""
        self.history = self.process_history(prompts)

    def get_suggestion(self, current_text: str) -> Optional[str]:
        """
        Returns the suggested completion string (ghost text) if a match is found.
        """
        if not current_text or len(current_text) < 2:
            return None
            
        current_text_lower = current_text.lower().strip()
        if not current_text_lower:
            return None
        
        for prompt in self.history:
            prompt_lower = prompt.lower()
            if prompt_lower.startswith(current_text_lower) and len(prompt) > len(current_text):
                # We return exactly what's left to append
                # Match the case of the user's input as much as possible is complex, 
                # for now we just return the remainder of the history string.
                return prompt[len(current_text):]
        
        return None
