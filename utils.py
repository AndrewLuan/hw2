from typing import List, Dict, Optional
import os
import json
from IPython import get_ipython


class preprocessing():
    def __init__(self):
        self.DATA_DIR = str(os.getcwd()) + "/ontonotes5/dataset"
        self.TRAIN_FILES: List[str] = [
            os.path.join(self.DATA_DIR, f"train0{i}.json") for i in range(0, 4)
        ]
        self.DEV_FILE: str = os.path.join(self.DATA_DIR, "valid.json")
        self.TEST_FILE: str = os.path.join(self.DATA_DIR, "test.json")

    def parse_item(self, obj: object) -> Optional[Dict[str, List[str]]]:
        """Try to extract a sentence with tokens and labels from a parsed JSON object.
        Returns a dict with keys 'tokens' and 'labels' when valid, else None.
        """
        if not isinstance(obj, dict):
            print("Obj error")
            return None
        toks = obj.get('tokens')
        labs = obj.get('tags')
        if isinstance(toks, list) and isinstance(labs, list) and len(toks) == len(labs):
            return {'tokens': list(toks), 'tags': list(labs)}
        return None

    def load_file(self, path: str) -> List[Dict[str, List[str]]]:
        """
        Each line is parsed as JSON and converted to {'tokens': [...], 'labels': [...]}
        when possible. Lines that cannot be parsed or do not contain a valid pair are skipped.
        """

        sentences: List[Dict[str, List[str]]] = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    print("Line error")
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    print("Not json error")
                    continue
                s = self.parse_item(obj)
                if s is not None:
                    sentences.append(s)
        return sentences
