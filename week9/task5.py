import tiktoken
import pickle
import regex as re

# 1. Metinler
text_tr = """1919 yılı Mayısının 19'uncu günü Samsun'a çıktım. Ülkenin genel durumu ve görünüşü şöyledir :
Osmanlı Devleti'nin içinde bulunduğu grup, I. Dünya Savaşı'nda yenilmiş, Osmanlı ordusu her
tarafta zedelenmiş, şartları ağır bir ateşkes anlaşması imzalanmış. Büyük Savaş'ın uzun yılları
boyunca millet yorgun ve fakir bir durumda. Milleti ve memleketi I. Dünya Savaşı'na
sürükleyenler, kendi hayatlarını kurtarma kaygısına düşerek memleketten kaçmışlar. Saltanat ve
hilâfet makamında oturan Vahdettin soysuzlaşmış, şahsını ve bir de tahtını koruyabileceğini hayal
ettiği alçakça tedbirler araştırmakta. Damat Ferit Paşa 'nın başkanlığındaki hükûmet âciz,
haysiyetsiz ve korkak. Yalnız padişahın iradesine boyun eğmekte ve onunla birlikte kendilerini
koruyabilecekleri herhangi bir duruma razı."""

text_en = """On the 19th day of May 1919, I landed at Samsun. The general situation and view of the country was as follows:
The group in which the Ottoman Empire found itself had been defeated in World War I, the Ottoman army had been 
battered on all sides, and an armistice agreement with harsh conditions had been signed. Throughout the long years 
of the Great War, the nation was tired and impoverished. Those who dragged the nation and the country into World War I 
had fled the country, falling into the anxiety of saving their own lives. Vahdettin, sitting in the seat of the sultanate 
and caliphate, had degenerated and was exploring despicable measures that he dreamed could protect his person and his throne. 
The government under the presidency of Damat Ferit Pasha was helpless, undignified, and cowardly. It merely submitted to 
the will of the sultan and was willing to accept any situation that could protect themselves along with him."""

# 2. GPT-4 Tokenizer (tiktoken) ile Karşılaştırma
enc = tiktoken.get_encoding("cl100k_base")

tokens_tr_gpt4 = enc.encode(text_tr)
tokens_en_gpt4 = enc.encode(text_en)

words_tr = len(text_tr.split())
words_en = len(text_en.split())

ratio_tr_gpt4 = len(tokens_tr_gpt4) / words_tr
ratio_en_gpt4 = len(tokens_en_gpt4) / words_en

print("--- GPT-4 (cl100k_base) Tokenizasyon Analizi ---")
print(f"İngilizce: {len(tokens_en_gpt4)} token / {words_en} kelime = {ratio_en_gpt4:.2f} token/kelime")
print(f"Türkçe:    {len(tokens_tr_gpt4)} token / {words_tr} kelime = {ratio_tr_gpt4:.2f} token/kelime")

with open("week9/bpe_model.pkl", "rb") as f:
    data = pickle.load(f)
    pair_to_id = {pair: idx for idx, pair in data["merges"].items()}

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

GPT4_SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
text_chunks = re.findall(GPT4_SPLIT_PATTERN, text_tr)
chunk_ids = [list(chunk.encode("utf-8")) for chunk in text_chunks]

while True:
    stats = get_stats_chunks(chunk_ids)
    if not stats:
        break
    best_pair = min(stats, key=lambda p: pair_to_id.get(p, float("inf")))
    if best_pair not in pair_to_id:
        break
    idx = pair_to_id[best_pair]
    chunk_ids = merge_chunks(chunk_ids, best_pair, idx)

custom_tokens = [token for chunk in chunk_ids for token in chunk]
ratio_custom = len(custom_tokens) / words_tr

print("\n--- Özel BPE Modelimiz (3000 merge + REGEX'li Nutuk Eğitimi) ---")
print(f"Türkçe:    {len(custom_tokens)} token / {words_tr} kelime = {ratio_custom:.2f} token/kelime \n")

print("-------------------------------------------------------- \n--- Özel BPE Modelimiz (3000 merge'li Nutuk Eğitimi) --- \n Türkçe:    369 token / 101 kelime = 3.65 token/kelime \n-------------------------------------------------------- \n")

print("-------------------------------------------------------- \n--- Özel BPE Modelimiz (300 merge'li Nutuk Eğitimi) --- \n Türkçe:    490 token / 101 kelime = 4.85 token/kelime \n-------------------------------------------------------- \n")

# --- Özel BPE Modelimiz (3000 merge'liNutuk Eğitimli) ---
#Türkçe:    369 token / 101 kelime = 3.65 token/kelime .