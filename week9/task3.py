import pickle

with open("week9/bpe_model.pkl", "rb") as f:
    data = pickle.load(f)
    vocab = data["vocab"]
    merges = data["merges"]

pair_to_id = {pair: idx for idx, pair in merges.items()}

def get_stats(ids):
    counts = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts

def merge(ids, pair, idx):
    newids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i+1] == pair[1]:
            newids.append(idx)
            i += 2
        else:
            newids.append(ids[i])
            i += 1
    return newids

def encode(text):
    tokens = list(text.encode("utf-8"))
    while len(tokens) >= 2:
        stats = get_stats(tokens)
        best_pair = min(stats, key=lambda p: pair_to_id.get(p, float("inf")))
        if best_pair not in pair_to_id:
            break
        idx = pair_to_id[best_pair]
        tokens = merge(tokens, best_pair, idx)
    return tokens

def decode(ids):
    tokens = b"".join(vocab[idx] for idx in ids)
    return tokens.decode("utf-8", errors="replace")

print("Model saniyeler içinde yüklendi! Test ediliyor...\n")

test_metni = "Merhaba dünya! 🌍 Bugün hava çok güzel, biraz kahve içelim ☕. ç ğ ı ö ş ü"

encoded_ids = encode(test_metni)
print("Token ID'leri:", encoded_ids)

decoded_text = decode(encoded_ids)
print("Çözülen Metin:", decoded_text)

print("\nKayıpsız çevrildi mi?:", decoded_text == test_metni)