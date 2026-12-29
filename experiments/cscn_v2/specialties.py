"""Use the same title definitions as the public audit."""
from .themes import VOCAB
FIELDS={k:(v["en"],v["pattern"]) for k,v in VOCAB.items()}
