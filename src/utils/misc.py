import re
import json
from typing import Any, Dict
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def parse_json(
        text: str,
    ) -> Dict[str, Any]:
        """
        Parse JSON object from text
        
        Args:
            text: Text containing JSON
            
        Returns:
            Parsed JSON dictionary
        """
        try:
            # Extract JSON substring using regex
            patterns = [r"\{.*\}", r"\[.*\]"]
            json_match = None
            for pattern in patterns:
                json_match = re.search(pattern, text, re.DOTALL)
                if json_match:
                    break
            if not json_match:
                raise ValueError("No JSON object found in text")
            
            json_str = json_match.group(0).strip()
            parsed_json = json.loads(json_str)
            return parsed_json
            
        except Exception as e:
            logger.error(f"Error parsing JSON: {str(e)}")
            return {}