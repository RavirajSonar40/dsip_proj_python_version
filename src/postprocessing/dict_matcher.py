from rapidfuzz import process, fuzz
import os
from src.utils.config import NAMES_DICT_PATH, DICT_SIMILARITY_THRESHOLD, MAX_LENGTH_DIFF_FOR_DICT

class DictionarySystem:
    def __init__(self):
        self.names_dict = []
        self._load_dictionary()
        
    def _load_dictionary(self):
        """Loads definitions dynamically."""
        if os.path.exists(NAMES_DICT_PATH):
            with open(NAMES_DICT_PATH, 'r') as f:
                self.names_dict = [line.strip().upper() for line in f.readlines() if line.strip()]
                
    def get_closest_match(self, word, field_name):
        """
        Fuzzy matches a word against the dictionary if the dictionary is loaded.
        Enforces strict 'Do Not Over-Correct' rule.
        """
        # Address Protection Rule
        if field_name.lower() == 'address':
            return word, False
            
        if not self.names_dict:
            return word, False
            
        # RapidFuzz uses 0-100 scale implicitly
        match = process.extractOne(word.upper(), self.names_dict, scorer=fuzz.WRatio)
        
        if match:
            best_match_str, similarity_score, _ = match
            similarity_ratio = similarity_score / 100.0
            length_diff = abs(len(word) - len(best_match_str))
            
            # Application of Strict Rule
            if similarity_ratio >= DICT_SIMILARITY_THRESHOLD and length_diff <= MAX_LENGTH_DIFF_FOR_DICT:
                return best_match_str, True
                
        # If match is weak, return original
        return word, False
