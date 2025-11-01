import re
import nltk
import pandas as pd
from pandas import DataFrame
from nltk.tokenize import word_tokenize<
from nltk.corpus import stopwords

nltk.download('stopwords')
nltk.download('punkt_tab')
nltk.download('punkt')

stop_wods = set(stopwords.words('turkish'))

# 1) En az 300 kelime içeren bir Türkçe metin bulunuz.

text = """Dil, insanın kendini ve dünyayı anlama çabasının en etkileyici ürünlerinden biridir.
İnsan türü, tarih sahnesine çıktığı ilk andan itibaren çevresini anlamlandırma ve düşüncelerini aktarma ihtiyacı duymuştur.
Başlangıçta basit sesler, jestler ve işaretlerle başlayan bu süreç, zamanla karmaşık bir iletişim sistemine, yani dile dönüşmüştür.
Dilin evrimi, insan zekâsının ve sosyal yaşamının gelişimiyle paralel ilerlemiştir. İlk topluluklar arasında iletişim, hayatta kalmanın anahtarıydı.
Bir tehlikeyi bildirmek, bir planı anlatmak veya duyguları paylaşmak, dil sayesinde mümkün hâle geldi.
Fakat dil yalnızca bir araç değildi; insanın düşünme biçimini şekillendiren bir güçtü. Birçok dilbilimci, “düşünce dili belirler” görüşünü savunur.
Çünkü insanlar, dünyayı kelimelerle anlamlandırır ve her kelime, belirli bir kültürün dünyaya bakışını taşır.
Zamanla diller değişti, bazıları yok oldu, bazılarıysa diğerlerinden etkilenerek yeniden biçimlendi.
Bu değişim süreci, anlamın da dönüşümünü beraberinde getirdi.
Bir kelimenin çağrıştırdığı duygular, yüzyıllar içinde farklılaşabilir.
Örneğin “özgürlük” kavramı, antik çağlarda yalnızca birkaç sınıfın ayrıcalığıyken, bugün evrensel bir insan hakkı olarak görülmektedir.
Modern çağda ise teknoloji ve küreselleşme, dilin evrimini hiç olmadığı kadar hızlandırmıştır.
Sosyal medya, internet dili, emoji’ler ve kısaltmalar, iletişimin biçimini kökten değiştirmiştir.
Ayrıca yapay zekâ sistemleri, dilin yapısını çözümleyip anlam üretmeye başladıkça, “anlam” kavramı da yeni bir boyut kazanmıştır.
Artık kelimeler sadece insanlar arasında değil, makinelerle kurduğumuz diyaloglarda da yaşam bulmaktadır.
Sonuçta dil, yaşayan bir organizma gibidir: değişir, uyum sağlar, çoğalır ve bazen de kaybolur.
Ancak her biçimiyle, insanın en derin yaratıcı gücünün bir yansıması olmaya devam eder. Dilin evrimi, insanlığın hikâyesini anlatan sessiz bir tanıktır.
Ancak günümüzde bu evrim, hiç olmadığı kadar hız kazanmıştır.
Yapay zekâ, doğal dil işleme teknolojileri ve küresel iletişim ağları, dilin hem kullanımını hem de anlam üretme biçimini yeniden şekillendiriyor.
Artık sadece insanlar değil, makineler de “konuşabiliyor” ve bu durum dilin sınırlarını sorgulamamıza neden oluyor.
Bir yapay zekâ modeli, milyarlarca kelime üzerinde eğitilerek dilin yapısını öğrenebiliyor.
Fakat burada kritik soru şudur: Anlamı gerçekten kavrıyor mu, yoksa sadece biçimleri mi taklit ediyor?
Dilin insana özgü yönü, yalnızca sözcükleri birleştirmek değil; duygular, niyetler ve bağlamla birlikte anlam inşa etmektir.
İnsan zihni, dili duygularla harmanlar; oysa makineler için bu, henüz ulaşılamamış bir derinliktir.
Bu noktada dilin geleceği, insanla makine arasındaki iş birliğinde yatıyor.
Yapay zekâ, dilin yapısını çözümlemede mükemmel bir yardımcı olabilir, ancak anlamı koruma sorumluluğu hâlâ insana aittir.
Eğer anlam, kültür ve duygudan koparsa, dil yalnızca mekanik bir kod dizisine dönüşür.
Gelecekte, dillerin çeşitliliği de farklı bir yönde evrilebilir. Küreselleşme bazı dilleri güçlendirirken, yerel dilleri tehdit ediyor.
Fakat teknoloji aynı zamanda bu dilleri koruma fırsatı da sunuyor; ses kayıtları, dijital arşivler ve çeviri sistemleri sayesinde unutulmaya yüz tutmuş diller yeniden canlanabilir.
Sonuçta dilin geleceği, yalnızca kelimelerde değil, o kelimeleri yaşatan insanlarda saklıdır.
Her yeni nesil, dili yeniden tanımlar; yapay zekâ ise bu sürecin yeni tanığı, belki de yeni ortağıdır. Dilin yolculuğu devam ediyor — hem insanda hem de dijital dünyada."""

# 2) Bu metin üzerinde önişleme adımlarını gerçekleştiriniz.

sentences = sent_tokenize(text, language='turkish')
print(sentences)

def preprocessing(text):
  text = text.lower()
  text = re.sub(r"[^a-zçğıöşü\s]", "", text)
  tokens = word_tokenize(text)
  tokens = [w for w in tokens if w not in stop_wods]
  return ' '.join(tokens)

for i in range(len(sentences)):
  sentences[i] = preprocessing(sentences[i])
print(sentences)

# pip -q install stanza
import stanza

nlp = stanza.Pipeline("tr",processors="tokenize, lemma",tokenize_no_ssplit=False)

all_lemmas = []
for sentence in sentences:
  document = nlp(sentence)
  lemmas = [word.lemma for sent in document.sentences for word in sent.words]
  all_lemmas.append(lemmas)

print(all_lemmas)

df = pd.DataFrame({
    "sentence": sentences,
    "lemmas": all_lemmas
})

from IPython.display import display
display(df)

# 3) TF-IDF hesaplamasını yapınız ve en yüksek 10 kelimeyi listeleyiniz.

# pip install scikit-learn
from sklearn.feature_extraction.text import TfidfVectorizer

all_lemmas_str = [' '.join(lemmas) for lemmas in all_lemmas]
tfidf_vectorizer = TfidfVectorizer(max_features=10) # en yüksek 10 kelime
X_tfidf = tfidf_vectorizer.fit_transform(all_lemmas_str)

feature_names = tfidf_vectorizer.get_feature_names_out()
df_tfidf = pd.DataFrame(X_tfidf.toarray(), columns=feature_names)
df_tfidf.index = [f"Cümle {i+1}" for i in range(len(df))]

#TF-IDF tablosunu sadece 3 ondalık basamakla göster
pd.set_option("display.precision", 3)

display(df_tfidf)

# 4) Cümleleri ve cümlelerdeki kelime sayısını listeleyiniz.

# Cümle içerisindeki kelime sayıları
df["word_counts"] = df["sentence"].apply(lambda x: len(word_tokenize(x)))

# 5) Bu metindeki benzersiz kelime sayısını hesaplayınız.

# Her cümle için benzersiz lemma sayısı
df["unique_lemma_count"] = df["lemmas"].apply(lambda x: len(set(x)))

# Tüm lemmalar için benzersiz kelime sayısı
unique_all_lemma_count = len(set([lemma for lemmas in all_lemmas for lemma in lemmas]))
print("Toplam benzersiz kelime (lemmalar için) sayısı :", unique_all_lemma_count)

display(df)

# 6) Her cümleye POS tagging uygulayınız (istediğiniz bir kütüphane ile)

nlp = stanza.Pipeline("tr", processors="tokenize, pos, lemma, depparse", tokenize_no_ssplit=False)

pos_data = []
doc = nlp(sentence)
for i, sentence in enumerate(sentences, start=1):
    for sent in doc.sentences:
        for w in sent.words:
            head_word = sent.words[w.head - 1].text if w.head != 0 else "ROOT"
            pos_data.append({
                "sentence_id": i,
                "sentence": sentence,
                "word": w.text,
                "lemma": w.lemma,
                "upos": w.upos,
                "xpos": w.xpos,
                "head" : head_word,
                "deprel" : w.deprel,
            })

df_pos_tagging = pd.DataFrame(pos_data)

pd.set_option('display.max_rows', None)
display(df_pos_tagging)
pd.reset_option('display.max_rows')

#7) Cümlelerdeki dependency (bağımlılık) şemalarını oluşturunuz. (her cümle ayrı şekil)

# Stanza ile bağımlılık görselleştirmesi

import networkx as nx
import matplotlib.pyplot as plt

import stanza
import networkx as nx
import matplotlib.pyplot as plt

nlp = stanza.Pipeline("tr", processors="tokenize,pos,lemma,depparse")

for i, sentence in enumerate(sentences, start=1):
    print(f"\nSentence {i}\n")
    print(sentence)

    doc = nlp(sentence)

    G = nx.DiGraph()

    for sent in doc.sentences:
        for word in sent.words:
            if word.head != 0:
                head = sent.words[word.head - 1].text
                dep = word.text
                G.add_edge(head, dep, label=word.deprel)
            else:
                # ROOT düğüm
                G.add_node(word.text)

    # Grafik ayarları
    plt.figure(figsize=(8, 5))
    pos = nx.spring_layout(G, seed=42, k=0.8)

    nx.draw(
        G,
        pos,
        with_labels=True,
        node_color="skyblue",
        node_size=2000,
        font_size=12,
        arrows=True,
        edge_color="black"
    )

    # Kenar etiketleri (ilişki türleri)
    edge_labels = nx.get_edge_attributes(G, 'label')
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='red')

    plt.title(f'Sentence {i} - Türkçe Bağımlılık Ağı')
    plt.show()

# 8) Metin içerisinde NER (Named Entitiy Recognation) listelemesini yapınız.

text = """Dil, insanın kendini ve dünyayı anlama çabasının en etkileyici ürünlerinden biridir.
İnsan türü, tarih sahnesine çıktığı ilk andan itibaren çevresini anlamlandırma ve düşüncelerini aktarma ihtiyacı duymuştur.
Başlangıçta basit sesler, jestler ve işaretlerle başlayan bu süreç, zamanla karmaşık bir iletişim sistemine, yani dile dönüşmüştür.
Dilin evrimi, insan zekâsının ve sosyal yaşamının gelişimiyle paralel ilerlemiştir. İlk topluluklar arasında iletişim, hayatta kalmanın anahtarıydı.
Bir tehlikeyi bildirmek, bir planı anlatmak veya duyguları paylaşmak, dil sayesinde mümkün hâle geldi.
Fakat dil yalnızca bir araç değildi; insanın düşünme biçimini şekillendiren bir güçtü. Birçok dilbilimci, “düşünce dili belirler” görüşünü savunur.
Çünkü insanlar, dünyayı kelimelerle anlamlandırır ve her kelime, belirli bir kültürün dünyaya bakışını taşır.
Zamanla diller değişti, bazıları yok oldu, bazılarıysa diğerlerinden etkilenerek yeniden biçimlendi.
Bu değişim süreci, anlamın da dönüşümünü beraberinde getirdi.
Bir kelimenin çağrıştırdığı duygular, yüzyıllar içinde farklılaşabilir.
Örneğin “özgürlük” kavramı, antik çağlarda yalnızca birkaç sınıfın ayrıcalığıyken, bugün evrensel bir insan hakkı olarak görülmektedir.
Modern çağda ise teknoloji ve küreselleşme, dilin evrimini hiç olmadığı kadar hızlandırmıştır.
Sosyal medya, internet dili, emoji’ler ve kısaltmalar, iletişimin biçimini kökten değiştirmiştir.
Ayrıca yapay zekâ sistemleri, dilin yapısını çözümleyip anlam üretmeye başladıkça, “anlam” kavramı da yeni bir boyut kazanmıştır.
Artık kelimeler sadece insanlar arasında değil, makinelerle kurduğumuz diyaloglarda da yaşam bulmaktadır.
Sonuçta dil, yaşayan bir organizma gibidir: değişir, uyum sağlar, çoğalır ve bazen de kaybolur.
Ancak her biçimiyle, insanın en derin yaratıcı gücünün bir yansıması olmaya devam eder. Dilin evrimi, insanlığın hikâyesini anlatan sessiz bir tanıktır.
Ancak günümüzde bu evrim, hiç olmadığı kadar hız kazanmıştır.
Yapay zekâ, doğal dil işleme teknolojileri ve küresel iletişim ağları, dilin hem kullanımını hem de anlam üretme biçimini yeniden şekillendiriyor.
Artık sadece insanlar değil, makineler de “konuşabiliyor” ve bu durum dilin sınırlarını sorgulamamıza neden oluyor.
Bir yapay zekâ modeli, milyarlarca kelime üzerinde eğitilerek dilin yapısını öğrenebiliyor.
Fakat burada kritik soru şudur: Anlamı gerçekten kavrıyor mu, yoksa sadece biçimleri mi taklit ediyor?
Dilin insana özgü yönü, yalnızca sözcükleri birleştirmek değil; duygular, niyetler ve bağlamla birlikte anlam inşa etmektir.
İnsan zihni, dili duygularla harmanlar; oysa makineler için bu, henüz ulaşılamamış bir derinliktir.
Bu noktada dilin geleceği, insanla makine arasındaki iş birliğinde yatıyor.
Yapay zekâ, dilin yapısını çözümlemede mükemmel bir yardımcı olabilir, ancak anlamı koruma sorumluluğu hâlâ insana aittir.
Eğer anlam, kültür ve duygudan koparsa, dil yalnızca mekanik bir kod dizisine dönüşür.
Gelecekte, dillerin çeşitliliği de farklı bir yönde evrilebilir. Küreselleşme bazı dilleri güçlendirirken, yerel dilleri tehdit ediyor.
Fakat teknoloji aynı zamanda bu dilleri koruma fırsatı da sunuyor; ses kayıtları, dijital arşivler ve çeviri sistemleri sayesinde unutulmaya yüz tutmuş diller yeniden canlanabilir.
Sonuçta dilin geleceği, yalnızca kelimelerde değil, o kelimeleri yaşatan insanlarda saklıdır.
Her yeni nesil, dili yeniden tanımlar; yapay zekâ ise bu sürecin yeni tanığı, belki de yeni ortağıdır. Dilin yolculuğu devam ediyor — hem insanda hem de dijital dünyada."""

from transformers import AutoTokenizer, AutoModelForTokenClassification
from transformers import pipeline

model_name = "dbmdz/bert-base-turkish-cased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForTokenClassification.from_pretrained("savasy/bert-base-turkish-ner-cased")

nlp = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")
ner_data = nlp(text)
df_ner = pd.DataFrame([
    {"Varlık": r["word"], "Tür": r["entity_group"]}
    for r in ner_data
])

display(df_ner)

# 9) İkili ve üçlü n-gram listelemesini yapınız.

# N-grams

from nltk import ngrams
from collections import Counter

sentences = sent_tokenize(text, language='turkish')
print(sentences)

for i in range(len(sentences)):
  sentences[i] = preprocessing(sentences[i])
print(sentences)

i = 1

for sentence in sentences:
    tokens = sentence.split()

    unigrams = list(ngrams(tokens, 1))
    bigrams = list(ngrams(tokens, 2))

    print(f"sentence {i} unigrams:", unigrams)
    print(f"sentence {i} bigrams:", bigrams)

    i += 1
    print("\n")

# 10) İkili n-gram için en çok geçen kelime grubunu yazdırınız.

# Her cümlenin kendi içinde Bigram Frekans Tablosu
i =1

for sentence in sentences:
    tokens = sentence.split()

    bigrams = list(ngrams(tokens, 2))

    bigram_frequencies = Counter(bigrams)
    print(f"\nBigram Frequencies in sentence {i}:")
    i += 1
    for gram, freq in bigram_frequencies.items():
      print(f"{gram}: {freq}")

metin = " ".join(sentences)
print(metin)

# Tüm cümlelerin birleşik Bigram Frekans Tablosu

tokens = metin.split()

bigrams = list(ngrams(tokens, 2))

bigram_frequencies = Counter(bigrams)
print("\nBigram Frequencies:\n")
for gram, freq in bigram_frequencies.items():
    print(f"{gram}: {freq}")