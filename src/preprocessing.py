from typing import List, Set

import nltk
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

from nltk.stem import WordNetLemmatizer

_lemmatizer = WordNetLemmatizer()


def lemmatize_word(word: str) -> str:
    # try noun first, then verb, then adjective
    lemma = _lemmatizer.lemmatize(word, pos='n')
    if lemma == word:
        lemma = _lemmatizer.lemmatize(word, pos='v')
    if lemma == word:
        lemma = _lemmatizer.lemmatize(word, pos='a')
    return lemma


def load_stopwords(path: str) -> Set[str]:
    stopwords = set()
    with open(path, "r", encoding='utf-8') as f:
        for line in f:
            word = line.strip().lower()
            if word:
                stopwords.add(word)
    return stopwords

def tokenize(text:str)-> List[str]:
    text = text.lower()
    tokens = []
    current = []
    
    for ch in text:
        if ("a" <=ch <="z") or ("0"<=ch <="9"):
            current.append(ch)
        else:
            if current:
                tokens.append("".join(current))
                current = []
    if current:
        tokens.append("".join(current))
        
    return tokens

def normalize_tokens(tokens: List[str], stopwords: Set[str])->List[str]:
    cleaned = []
    for tok in tokens:
        if tok in stopwords:
            continue
        cleaned.append(lemmatize_word(tok))
    return cleaned

def preprocess_text(text: str, stopwords: Set[str]) -> List[str]:
    tokens = tokenize(text)
    return normalize_tokens(tokens, stopwords)