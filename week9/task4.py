import regex as re
import pickle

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

num_merges = 20
vocab = {idx: bytes([idx]) for idx in range(256)}
top_20_task4 = []

print("Regex parçalamalı eğitim yapılıyor...")
for i in range(num_merges):
    stats = get_stats_chunks(chunk_ids)
    if not stats: break
    
    best_pair = max(stats, key=stats.get)
    new_token_id = 256 + i
    
    vocab[new_token_id] = vocab[best_pair[0]] + vocab[best_pair[1]]
    chunk_ids = merge_chunks(chunk_ids, best_pair, new_token_id)
    
    merged_text = vocab[new_token_id].decode("utf-8", errors="replace")
    top_20_task4.append(merged_text)

with open("week9/top20_task2.pkl", "rb") as f:
    top_20_task2 = pickle.load(f)

print("\nTask 2 (Standart BPE) vs Task 4 (Regex BPE) Karşılaştırması:")
print(f"{'Adım':<6} | {'Standart BPE (Task 2)':<25} | {'Regex BPE (Task 4)':<25}")
print("-" * 65)

for i in range(20):
    t2_val = repr(top_20_task2[i]) if i < len(top_20_task2) else "-"
    t4_val = repr(top_20_task4[i]) if i < len(top_20_task4) else "-"
    print(f"{i+1:<6} | {t2_val:<25} | {t4_val:<25}")

print("\nGPT-4 Regex Deseninin Türkçedeki Sorunu:")
test_kelimeleri = ["Ankara'dan", "İstanbul'da"]

for kelime in test_kelimeleri:
    parcalar = re.findall(GPT4_SPLIT_PATTERN, kelime)
    print(f"Orijinal: {kelime} -> Parçalanmış: {parcalar}")

# Bu regex deseni İngilizce kısaltmalar (I'm, they'd, we'll vb.) düşünülerek yazılmıştır.
# Türkçede kesme işaretiyle ayrılan ekleri ("'dan", "'da") gördüğünde, içindeki "'d" 
# veya "'t" kısımlarını İngilizcedeki "would" veya "not" kısaltmaları sanır.
# Bu yüzden kelimeyi hece veya ek köküne göre değil, "Ankara", "'d", "an" 
# şeklinde tamamen anlamsız ve Türkçeye aykırı parçalara böler.