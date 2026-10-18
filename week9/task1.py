text = "Çığlık şelalesi ötüyor." # Tüm harfleri görmek için biraz değiştirelim
text = "çğıöşü abc"

for char in text:
    code_point = ord(char) # Unicode kod noktası
    utf8_bytes = char.encode('utf-8') # UTF-8 byte'larına çevrilmiş hali
    
    print(f"Karakter: '{char}' | Unicode: {code_point} | UTF-8: {list(utf8_bytes)} | Uzunluk: {len(utf8_bytes)} byte")

# ingiliz alfabesindeki harfler 1 byte tutarken türkçe karakterler 2 byte yer kaplıyor (daha fazla da kaplayabilir).
# kod noktalarını vocab olarak kullanmak mantıksızdır çünkü
# - sözlük boyutu devasa olucağı için
# - sürekli değişen bir standart olduğu için
# - context lenght'i transformerlarda sınırlı olduğu için
