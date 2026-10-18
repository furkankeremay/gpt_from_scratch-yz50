import pickle
import regex as re

text = open("week9/nutuk.txt", "r", encoding="utf-8").read()

GPT4_SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
text_chunks = re.findall(GPT4_SPLIT_PATTERN, text)
chunk_ids = [list(chunk.encode("utf-8")) for chunk in text_chunks]

def get_stats_chunks(chunks):
    counts = {}
    for chunk in chunks:
        for pair in zip(chunk, chunk[1:]):
            counts[pair] = counts.get(pair, 0) + 1
    return counts

def merge_chunks(chunks, pair, idx):
    new_chunks = []
    for chunk in chunks:
        new_chunk = []
        i = 0
        while i < len(chunk):
            if i < len(chunk) - 1 and chunk[i] == pair[0] and chunk[i+1] == pair[1]:
                new_chunk.append(idx)
                i += 2
            else:
                new_chunk.append(chunk[i])
                i += 1
        new_chunks.append(new_chunk)
    return new_chunks

num_merges = 3000
vocab = {idx: bytes([idx]) for idx in range(256)}
merges = {}

top_20_task2 = []
first_300 = []
last_300 = []

print("Eğitim başlatıldı, lütfen bekleyin...")
for i in range(num_merges):
    stats = get_stats_chunks(chunk_ids)
    if not stats: 
        break
    best_pair = max(stats, key=stats.get)
    new_token_id = 256 + i
    
    vocab[new_token_id] = vocab[best_pair[0]] + vocab[best_pair[1]]
    chunk_ids = merge_chunks(chunk_ids, best_pair, new_token_id)
    merges[new_token_id] = best_pair

    merged_text = vocab[new_token_id].decode("utf-8", errors="replace")
    
    if i < 20:
        top_20_task2.append(merged_text)
        
    if i < 300:
        first_300.append(f"Adım {i+1}: ID {new_token_id} -> {repr(merged_text)}")
    elif i >= num_merges - 300:
        last_300.append(f"Adım {i+1}: ID {new_token_id} -> {repr(merged_text)}")

with open("week9/bpe_model.pkl", "wb") as f:
    pickle.dump({"vocab": vocab, "merges": merges}, f)

with open("week9/top20_task2.pkl", "wb") as f:
    pickle.dump(top_20_task2, f)

with open("week9/merges_ilk_son_300.txt", "w", encoding="utf-8") as f:
    f.write("--- ILK 300 BIRLESTIRME ---\n")
    for line in first_300:
        f.write(line + "\n")
    f.write("\n--- SON 300 BIRLESTIRME ---\n")
    for line in last_300:
        f.write(line + "\n")

print("Eğitim bitti! Dosyalar ve txt raporu kaydedildi.")