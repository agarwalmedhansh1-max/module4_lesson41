import math
from collections import Counter, defaultdict
from recipes import RECIPES

def tokenize(text):
    chars = [ch if ch.isalnum() else " " for ch in text.lower()]
    return "".join(chars).split()


def build_index(articles):
    index = defaultdict(dict)
    lengths = {}
    for doc_id, (title, text) in enumerate(articles):
        words = tokenize(title + " " + text)
        lengths[doc_id] = len(words)
        for word in words:
            index[word][doc_id] = index[word].get(doc_id, 0) + 1
    return index, lengths

INDEX, LENGTHS = build_index(RECIPES)
N = len(RECIPES)


def score_count(query):
    scores = Counter()
    for term in tokenize(query):
        for doc_id, count in INDEX.get(term, {}).items():
            scores[doc_id] += count
    return scores


def score_tf(query):
    scores = Counter()
    for term in tokenize(query):
        for doc_id, count in INDEX.get(term, {}).items():
            scores[doc_id] += count / LENGTHS[doc_id]
    return scores


def idf(term):
    """Rare words get a big number; a word in EVERY article gets 0."""
    docs_with_term = len(INDEX.get(term, {}))
    if docs_with_term == 0:
        return 0
    return math.log(N/docs_with_term)



def score_tfidf(query):
    scores = Counter()
    for term in tokenize(query):
        for doc_id, count in INDEX.get(term, {}).items():
            scores[doc_id] += count / LENGTHS[doc_id] * idf(term)
    return scores


RANKERS = {"COUNT": score_count, "TF": score_tf, "TF-IDF": score_tfidf}


def search(query, ranker="TF-IDF", k=3):
    scores = RANKERS[ranker](query)
    ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    return [(RECIPES[doc_id][0], score) for doc_id, score in ranked[:k] if score > 0]


def snippet(title, query, bold=False):
    text = dict(RECIPES)[title]
    terms = set(tokenize(query))
    sentences = text.replace("; ", ". ").split(". ")
    best = max(sentences, key=lambda s: sum(idf(w) for w in set(tokenize(s)) & terms))
    marked = []
    for word in best.split():
        if word.lower().strip(".,;:") in terms:
            word = f"**{word}**" if bold else word.upper()
        marked.append(word)
    return " ".join(marked)

JUDGED_QUERIES = [
    ("how to make margherita pizza", "Margherita Pizza"),
    ("ingredients for chocolate milkshake", "Chocolate Milkshake"),
    ("how to prepare honey pancakes", "Honey Pancakes"),
    ("easy chocolate cake in a mug", "Chocolate Mug Cake"),
    ("how to make paneer pizza toast", "Paneer Pizza Toast"),
    ("how to prepare a vegetable sandwich", "Vegetable Sandwich"),
    ("how to cook masala maggi", "Masala Maggi"),
    ("healthy salad made with fresh fruits", "Fruit Salad"),
    ("how to make vegetable fried rice", "Vegetable Fried Rice"),
    ("banana and milk smoothie recipe", "Banana Smoothie"),
]


def wars():
    print(f"{'query':<32}" + "".join(f"{name:<24}" for name in RANKERS))
    wins = Counter()
    for query, right in JUDGED_QUERIES:
        row = f"{query:<32}"
        for name in RANKERS:
            results= search(query, name, k=1)
            top = results[0][0] if results else "(nothing)"
            ok = top == right
            wins[name] += ok
            rows += f"{('OK' if ok else 'XX') + top[:20]:<24}"
        print(row)
    print(f"{'WINS':<32}" + "".join(f"{f'{wins[n]}/{len(JUDGED_QUERIES)}':<24}" for n in RANKERS))

def index_reports():
    print(f"Index: {len(INDEX)} differet words across {N} articles\n")
    print("Words found in the MOST articles (lowest idf)")
    for word, posting in sorted(INDEX.items(), key=lambda kv: -len(kv[1]))[:5]:
        print(f"    {word:<8} in {len(posting):<2}/{N} articles idf = {idf(word):.2f}")

BREAK_IT = ["Dinosaur", "game", "sweet food", "the"]

if __name__ =='__main__':
    index_reports()
    print()
    wars()
    print("\nBreak it")
    for query in BREAK_IT:
        found = [title for title, _ in search(query, k=5)]
        print(f"    {query!r:<13} -> {found or 'nothing found'}")
    print("\nYour turn ('quit to stop)")
    while True:
        query=input('\n>')
        if query.lower().strip()=='quit':
            break
        for rank, (title, score) in enumerate(search(query), 1):
            print(f"    {rank}. {title} (score {score:.3f})")
            print(f"    ...{snippet(title, query)}...")