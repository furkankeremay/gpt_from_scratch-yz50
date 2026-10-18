import pickle

text = open("week9/nutuk.txt", "r", encoding="utf-8").read()
tokens = list(text.encode("utf-8"))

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

num_merges = 3000
vocab = {idx: bytes([idx]) for idx in range(256)}
merges = {}

top_20_task2 = []

print("Eğitim başlatıldı, lütfen bekleyin...")
for i in range(num_merges):
    stats = get_stats(tokens)
    if not stats: 
        break
    best_pair = max(stats, key=stats.get)
    new_token_id = 256 + i
    vocab[new_token_id] = vocab[best_pair[0]] + vocab[best_pair[1]]
    tokens = merge(tokens, best_pair, new_token_id)
    merges[new_token_id] = best_pair

    if i < 20:
        merged_text = vocab[new_token_id].decode("utf-8", errors="replace")
        top_20_task2.append(merged_text)

with open("week9/bpe_model.pkl", "wb") as f:
    pickle.dump({"vocab": vocab, "merges": merges}, f)

with open("week9/top20_task2.pkl", "wb") as f:
    pickle.dump(top_20_task2, f)

print("Eğitim bitti! dosya ve ilk 20 token bilgisi kaydedildi.")