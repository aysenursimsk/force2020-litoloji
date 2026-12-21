# Sunum Rehberi: Slayt Açıklamaları ve Olası Hoca Soruları

Bu rehber `FORCE2020_Litoloji_Sunum.pptx` için hazırlandı. Her slayt için üç bölüm var:
**Ne anlatıyoruz**, **Sonuç neden böyle** ve **Olası sorular ve cevaplar**.
Rakamların hepsi `sonuclar/` altındaki CSV'lerden ve `src/` kodundan alındı.

> **Ezberlemen gereken birkaç temel bilgi**
> - Model girdisi **28 özellik**: 14 log (`DEPTH_MD, CALI, RSHA, RMED, RDEP, RHOB, GR, NPHI, PEF, DTC, SP, BS, ROP, DRHO`) ve her biri için bir `_eksik` bayrağı.
> - 1 satır ≈ **0,152 m** (6 inç). w=17 pencere ≈ 2,6 m.
> - **XGBoost'ta sınıf ağırlığı yok**, derin modellerde var (`balanced`, üst sınır 50). Bu, sonuçların yorumunda çok önemli.
> - Test setinde **11 sınıf** var (Temel kaya yok). Macro F1 bu 11 sınıf üzerinden hesaplanıyor.
> - Test setine model seçimi için **hiç bakılmadı**: her model ailesinin sadece doğrulama kazananı teste sokuldu.
> - Her deney **tek tohumla (seed=42)** koşuldu, yani küçük farklar gürültü olabilir.

---

## Slayt 1: Kapak

**Ne anlatıyoruz:** Kuyu loglarından (derinlik boyunca ölçülen fiziksel ölçümler) kayaç türünü tahmin ediyoruz. Bu, saha jeologlarının elle yaptığı ve uzun süren bir yorumlama işi.

**Olası sorular**
- **"Bu problem gerçekte neden önemli?"**
  Karot (kayaç numunesi) almak pahalı ve her derinlikte yapılamıyor. Loglar ise her kuyuda sürekli ölçülüyor. Otomatik litoloji tahmini rezervuar modellemesini hızlandırır ve yorumcular arasındaki tutarsızlığı azaltır.
- **"FORCE 2020 nedir?"**
  Norveç'te 2020'de düzenlenen bir makine öğrenmesi yarışması. Norveç kıta sahanlığındaki (Kuzey Denizi) kuyulardan oluşan açık bir veri seti (CC BY 4.0). Biz yarışmanın etiketli `hidden_test` setini resmi test olarak kullandık.

---

## Slayt 2: Problem ve veri

**Ne anlatıyoruz:** 98 kuyu, 1,17 M satır ve 12 sınıf. Şeyl %61,6. Kuyular 84 eğitim / 14 doğrulama olarak bölündü, test için 10 ayrı kuyu var. İş akışı: loglar, temizleme, kuyu bazlı bölme, modeller ve macro F1.

**Neden böyle tasarladık**
- **%70'ten fazla eksik loglar** (DTS, SGR, RMIC, ROPA, DCAL, MUDWEIGHT, RXO) çıkarıldı. Bunları doldurmak çoğunlukla uydurma veri üretmek olurdu.
- **Fiziksel sınır dışı değerler NaN yapıldı** (ör. yoğunluk < 1 veya > 3,2 g/cm³, NPHI > 1). Bunlar ölçüm hatası.
- **Rezistiviteye log10 uygulandı**, çünkü değerler birkaç büyüklük mertebesine yayılıyor (0,1 ile 1000 ohm·m arası). Log almadan model büyük değerlere boğulur.
- **Uç değerler %0,1–%99,9'a kırpıldı, eksikler medyanla dolduruldu ve eksik bayrağı eklendi.** Bayrak, modelin "bu log bu kuyuda ölçülmemiş" bilgisini kullanabilmesini sağlıyor; medyanla doldurulmuş bir değeri gerçek ölçümden ayırabiliyor.
- **Tüm bu istatistikler sadece eğitim kuyularından öğrenildi.** Doğrulama ve test kuyularının istatistiği kullanılsaydı bu da bir sızıntı olurdu.

**Olası sorular**
- **"Neden accuracy değil de macro F1?"**
  Her satıra "Şeyl" diyen aptal bir model testte **%58,7 accuracy** alır (71.827 / 122.397), ama macro F1'i yalnızca **≈0,067** olur (şeylin F1'i ≈0,74, diğer 10 sınıf 0, 11'e bölünce). Macro F1 her sınıfa eşit ağırlık verir; nadir kayaçları bulamayan model cezalandırılır.
- **"Weighted F1 neden ana metrik değil?"**
  Weighted F1 sınıfları satır sayısıyla ağırlıklandırır, yani yine şeyl baskın olur. Biz nadir sınıfları da bulabilen bir model istiyoruz.
- **"Eksik değerleri neden medyanla doldurdunuz? Kuyu bazlı medyan daha iyi olmaz mıydı?"**
  Denedik. `scripts/temizleme_karsilastir.py` ile kuyu bazlı medyan doldurmayı test ettik ve resmi testte macro F1 **0,416'dan 0,343'e düştü**. Muhtemel neden: bir log kuyunun sadece küçük bir bölümünde ölçülmüşse, o kuyunun medyanı temsil edici değil.
- **"DEPTH_MD'yi (derinlik) özellik olarak kullanmak sorun değil mi?"**
  *Dürüst cevap:* Derinlik faydalı bir bilgi taşıyor (sıkışma, gömülme derinliği), ama aynı formasyon farklı kuyularda farklı derinliklerde olabilir. Bu yüzden derinlik modeli eğitim kuyularına özgü bir kısayola itebilir. DEPTH_MD'siz bir ablasyon yapmadık; bu, genelleme sorununu açıklamaya yardım edebilecek iyi bir sonraki deney.
- **"Neden 84/14 bölme, neden çapraz doğrulama değil?"**
  Tam veriyle her deneyin süresi nedeniyle tek bir kuyu bazlı hold-out kullandık. Bölme tohumla tekrar üretilebilir ve eğitim kuyularında 12 sınıfın hepsinin bulunması garanti edildi (`kuyu_bol`). Daha sağlam bir değerlendirme için GroupKFold öneriyoruz (Slayt 8).

---

## Slayt 3: Rastgele bölme skoru 2,5 kat şişiriyor

**Ne anlatıyoruz:** Aynı XGBoost modeli satırları rastgele bölünce doğrulamada **0,9011**, kuyu bazlı bölünce **0,3569** macro F1 alıyor. Fark **+0,544** (+%152).

**Sonuç neden böyle**
- Loglar her **0,152 m**'de bir ölçülüyor. Komşu iki satırın değerleri neredeyse aynı ve aynı litolojiye ait.
- Rastgele bölmede bir satır doğrulamaya, hemen üstündeki ve altındaki satırlar eğitime düşüyor. Model "kuralı" öğrenmek yerine **komşusunu hatırlıyor** (bir tür en yakın komşu ezberi). max_depth=8 olan ağaçlar bunu kolayca yapar.
- Nadir sınıflarda şişme en büyük: **Temel kaya +1,000, Halit +0,892, Tüf +0,823.** Temel kaya sadece 1 kuyuda var. Rastgele bölmede o kuyunun satırları iki tarafa da düşüyor ve model o kuyuyu ezberliyor. Kuyu bazlı bölmede o kuyuyu hiç görmeden tahmin etmek zorunda.
- Gerçek kullanımda model **hiç görmediği yeni bir kuyuda** çalışacak. Kuyu bazlı bölme bunu taklit ediyor.

**Olası sorular**
- **"Rastgele bölmede test skoru da yükselir mi?"**
  Hayır. Test seti zaten 10 ayrı kuyu. Rastgele bölme yalnızca *doğrulama* skorunu şişirir. Yanlış bölmeyle seçilen bir model gerçek testte iyi çıkmaz, ama ekip bunu çok geç fark eder.
- **"Bu sızıntı başka hangi alanlarda olur?"**
  Zaman serileri (gelecek bilgisinin geçmişe sızması), aynı hastadan birden fazla görüntü olan tıbbi veri, aynı konuşmacının ses kayıtları. Genel kural: **gruplar (kuyu, hasta, kullanıcı) bölünmez.**
- **"Neden doğrulama kuyusu sayısı 14?"**
  Toplam 98 kuyunun yaklaşık %15'i. Yarışmadaki test oranına yakın (10 kuyu) ve nadir sınıflar için doğrulamada da birkaç örnek kalıyor.

---

## Slayt 4: MLP ablasyonu

**Ne anlatıyoruz:** 3×128 MLP üzerinde her deneyde tek bir şey değiştirildi. En iyisi Adam ve lr=1e-2 (**0,377**). Sınıf ağırlığı olmadan accuracy yükseliyor ama macro F1 düşüyor. 8 katmanlı sigmoid ağ BatchNorm olmadan çöküyor.

**Sonuçlar neden böyle**
- **lr=1e-2 > lr=1e-3 (0,377 ve 0,309):** Batch boyutu büyük (1024) ve her katmanda BatchNorm var. BN, aktivasyonları ölçeklediği için yüksek öğrenme oranını tolere eder. Ayrıca EarlyStopping (patience=5) lr=1e-3'te modeli erken durduruyor (temel deney 8. epokta durdu); düşük lr ile model yakınsamadan duruyor. lr=1e-4 daha da kötü (0,327).
- **SGD (0,299) ve RMSprop (0,295) Adam'ın gerisinde:** SGD deneyi **30 epoğun tamamını** kullandı, yani hâlâ yakınsamamıştı. lr=1e-3 SGD için düşük. *Bu adil olmayan bir karşılaştırma*, ve hoca sorarsa bunu açıkça söyle: SGD için daha yüksek bir lr denenmedi.
- **Sınıf ağırlığı yok (cw_yok) → acc 0,738, F1 0,334:** Ağırlık olmadan kayıp fonksiyonunu şeyl domine eder ve model çoğunlukla "Şeyl" der. Accuracy, şeylin oranı (%62) civarına çıkar ama nadir sınıflar kaçırılır.
- **8 katman sigmoid, BN yok → F1 0,003:** **Kaybolan gradyan.** Sigmoid türevinin en büyük değeri 0,25. Geri yayılımda her katmanda en az 0,25 ile çarpılıyor: 0,25⁸ ≈ 1,5×10⁻⁵. İlk katmanlar hiç öğrenemiyor. Model tek bir sınıfa takılıyor (acc 0,019, yani sınıf ağırlıkları yüzünden nadir bir sınıfı tahmin ediyor).
- **8 katman sigmoid ve BN → 0,323:** BN her katmanın girdisini sıfır ortalama ve birim varyansa çekiyor. Sigmoid doymuş bölgeye (türevin ≈0 olduğu yere) girmiyor ve gradyan akıyor.
- **GaussianNoise (0,334) faydalı olmadı:** Gürültü, modeli küçük ölçüm farklarına karşı dayanıklı yapsın diye eklendi, ama kuyular arasındaki fark küçük gürültü değil; sistematik bir kayma (farklı alet, farklı çamur). Dolayısıyla bu tür bir veri artırma sorunu çözmüyor.
- **1 katman (0,363) ≈ 5 katman (0,359):** Derinlik çok fark yaratmıyor. Problemin tek satırlık bilgisi sınırlı; asıl kazanç bağlamdan geliyor (Slayt 5).

**Olası sorular**
- **"Kaybolan gradyanı anlat. ReLU neden bu sorunu yaşamaz?"**
  ReLU'nun türevi pozitif bölgede 1, yani çarpım küçülmez. Sigmoid'in türevi en fazla 0,25 ve doygun bölgede ≈0. Ayrıca `he_normal` başlatma ReLU için tasarlanmıştır.
- **"BatchNorm eğitimde ve testte nasıl farklı çalışır?"**
  Eğitimde batch'in ortalama ve varyansını, testte eğitim boyunca biriktirilen hareketli ortalamayı kullanır.
- **"Accuracy 0,738 iken neden bu modeli seçmediniz?"**
  Ana metrik macro F1. Yüksek accuracy, modelin şeyl demeyi öğrendiğinin göstergesi. Gerçek sorunumuz nadir kayaçları bulmak.
- **"Sınıf ağırlığına neden 50 üst sınırı koydunuz?"**
  `balanced` ağırlıkta Temel kaya gibi %0,01'lik bir sınıfın ağırlığı yüzlerce olur. Bu tek bir satırın kaybı patlatmasına ve eğitimin kararsız olmasına yol açar. 50 bir uzlaşma; cap=10 da denendi ve 1D-CNN'de 0,381'den 0,336'ya düşürdü.
- **"MLP'nin parametre sayısı 39.820. Nasıl hesaplanır?"**
  28→128: 28·128+128 = 3.712; BN 4·128 = 512; 128→128: 16.512 ve BN 512 (iki kez); 128→12: 1.548. Toplam **39.820**.

---

## Slayt 5: 1D-CNN ve derinlik penceresi

**Ne anlatıyoruz:** 1D-CNN her derinliği, üstündeki ve altındaki satırlarla birlikte bir pencere olarak görüyor. w=17 (~2,6 m) en iyisi: **0,440**. GAP, Flatten'a göre parametreyi %29 azaltıyor. CNN-BiLSTM (0,414) düz CNN'i geçemedi.

**Sonuçlar neden böyle**
- **w=1 → 0,315:** Bağlam yok; model tek satıra bakan bir MLP gibi.
- **w=17 → 0,440 (en iyi):** Bir jeolog da litolojiyi tek noktadan değil, log *şeklinden* tanır: GR'ın yavaşça artması, keskin bir geçiş, ince bir tabaka. 2,6 m bu tür desenleri görmek için yeterli ve tipik tabaka kalınlıklarıyla uyumlu.
- **w=65 → 0,335:** ~10 m'lik pencerede ince tabakalar komşularıyla karışıyor; merkez satırın sinyali seyreliyor. Ayrıca daha büyük pencere, modelin eğitim kuyularına özgü uzun desenleri ezberlemesini kolaylaştırıyor (w=65'te val acc 0,477'ye düşüyor).
- **GAP ve Flatten (0,440 ve 0,432):** Flatten, 4×128 = 512 değeri ayrı ayrı yoğun katmana bağlıyor (32.832 parametre). GAP ise her filtrenin ortalamasını alıyor (128 değer, 8.256 parametre). Daha az parametre daha az aşırı öğrenme demek. *Not: 0,008'lik fark tek tohumla ölçüldü ve gürültü sınırında. Asıl mesaj "aynı başarı, %29 daha az parametre".*
- **CNN-BiLSTM (0,414) ve BiGRU (0,375):** Pencere sadece 17 satır, MaxPool'dan sonra 8 adım. Bu kadar kısa bir dizide RNN'in "uzun bağımlılık" avantajı ortaya çıkmıyor; evrişim zaten yerel deseni yakalıyor. RNN daha fazla parametreyle daha fazla aşırı öğrenme riski getiriyor ve en büyük doğrulama→test düşüşü de BiLSTM'de (−0,135).

**Olası sorular**
- **"Pencerenin kenarlarında (kuyunun en üstü ve en altı) ne yaptınız?"**
  Kenar değeri tekrarlandı (`np.pad(mode="edge")`). Pencere asla iki kuyuyu karıştırmıyor; her kuyu ayrı pad'leniyor.
- **"1D-CNN parametre sayısı 59.916. Nasıl?"**
  Conv1 (28 kanal, k=5, 64 filtre): 28·5·64+64 = 9.024; BN 256; Conv2 (64→128, k=5): 41.088; BN 512; Dense 128→64: 8.256; çıktı 64→12: 780. Toplam **59.916**. Flatten'da Dense 512→64 = 32.832, toplam **84.492**.
- **"w=17 için alıcı alan (receptive field) ne kadar?"**
  İki k=5 evrişim ve araya MaxPool(2): ilk evrişim 5 satır görür, pool sonrası ikinci evrişim 5 adım × 2 = ~10 satır daha ekler. Toplam ~14 satır, yani pencerenin büyük bölümü. Bu yüzden 17 ile 33 arasında ek bilgi az, gürültü fazla.
- **"LSTM ile GRU arasındaki fark ne?"**
  LSTM'de 3 kapı (giriş, unutma, çıkış) ve ayrı bir hücre durumu var. GRU'da 2 kapı (güncelleme, sıfırlama) var ve daha az parametre. Bizde BiLSTM daha iyi çıktı (0,414 ve 0,375), ama sadece 3 deney yapıldığı için bu fark kesin değil.
- **"Neden çift yönlü (bidirectional)?"**
  Derinlikte "geçmiş" ve "gelecek" yok. Bir noktanın litolojisi hem üstündeki hem altındaki tabakadan etkilenir, o yüzden iki yönden okumak mantıklı.
- **"Neden çıktıyı her satır için değil de pencerenin ortası için veriyorsunuz (seq2seq değil)?"**
  Basitlik ve her satırın tek bir örnek olması. Seq2seq (ör. U-Net benzeri bir 1D segmentasyon) bir sonraki adım olabilir.

---

## Slayt 6: Final karşılaştırma (hidden_test)

**Ne anlatıyoruz:** 10 görülmemiş kuyuda XGBoost **0,438**, 1D-CNN **0,358**, MLP **0,302**, CNN-BiLSTM **0,279** macro F1. Doğrulamada derin modeller XGBoost'tan iyiydi (CNN 0,440 ve XGB 0,346), testte sıralama tersine döndü.

> **Bu slayt en çok soru gelecek slayt.** "Derin öğrenme dersinde neden kazanan XGBoost?" sorusuna hazır ol.

**Sonuç neden böyle: birkaç etken birlikte**
1. **Sınıf ağırlığı farkı (en önemli etken):** XGBoost'ta sınıf ağırlığı yok; derin modellerde var. Ağırlıklı modeller nadir sınıfları "fazla" tahmin ediyor: recall artıyor, **precision çöküyor** (ör. CNN'de Anhidrit P=%8). Macro F1, recall ile precision'ın harmonik ortalaması olduğu için precision kaybı da cezalandırılıyor. XGBoost ayrıca şeyli çok iyi bildiği için weighted F1 (0,728) ve accuracy (0,750) da yüksek.
2. **Model seçimi yanlılığı:** Derin modeller için ~14 MLP, ~14 CNN ve 3 RNN ayarı denendi ve her seferinde **doğrulamada en iyi olan** seçildi. Çok sayıda ayar arasından en iyiyi seçmek, doğrulama skorunu şanslı bir şekilde yukarı çeker ("winner's curse"). XGBoost'ta sadece **tek bir ayar** var, dolayısıyla doğrulama skoru daha "dürüst".
3. **14 doğrulama kuyusu küçük bir örnek:** Nadir sınıflar sadece birkaç kuyuda var. Hangi nadir sınıfın hangi kuyuda olduğu doğrulamadaki F1'i çok etkiliyor. XGBoost'un doğrulamadan teste **yükselmesi** (+0,092) bu yüzden: test setinin sınıf dağılımı ve zorluk düzeyi doğrulamadan farklı.
4. **Tablo verisi:** Literatürde, tablo verisinde gradient boosting ağaçları genellikle sinir ağlarıyla eşit ya da daha iyi. Ağaçlar eksik değerlerle doğrudan çalışabiliyor, farklı ölçekteki özelliklerden etkilenmiyor ve az ayarla iyi sonuç veriyor.
5. **Kuyular arası kayma:** Farklı kuyularda farklı alet, kalibrasyon ve sondaj çamuru kullanılıyor. Aynı kayaç iki kuyuda farklı log değerleri verebiliyor. Daha esnek modeller (çok parametreli derin ağlar) eğitim kuyularının "imzasını" daha fazla öğreniyor.

**Olası sorular**
- **"Karşılaştırma adil mi?"**
  *Dürüst cevap:* Tamamen değil. XGBoost'a sınıf ağırlığı verilmedi ve hiperparametre ayarı yapılmadı; derin modellere ise çok ayar denendi. Adil bir karşılaştırma için XGBoost'a da `sample_weight` ile aynı ağırlıkları vermek ve her iki tarafı aynı GroupKFold düzeniyle ayarlamak gerekir. Bu bir sonraki deneyimiz.
- **"O zaman derin öğrenme kullanmanın anlamı var mı?"**
  Derin öğrenme içinde bile önemli bir şey öğrendik: **bağlam (pencere) işe yarıyor.** 1D-CNN testte MLP'den +0,056 daha iyi. XGBoost tek satıra bakıyor; ona da pencere özellikleri (komşu satırların değerleri, türevler) eklenirse muhtemelen o da iyileşir. İki yaklaşımı birleştiren bir topluluk (ensemble) da makul.
- **"Test setini model seçimi için kullandınız mı?"**
  Hayır. Kodda her model ailesinin sadece doğrulama kazananı teste sokuluyor (ör. `05` defterinde "yeni ayar 0,4396'yı geçerse SADECE o kazananı test et" kuralı var).
- **"XGBoost neden sadece 51 ağaçta durdu?"**
  300'e kadar izin verdik, ama erken durdurma doğrulamada `mlogloss` 20 tur iyileşmeyince durdu. lr=0,1 görece yüksek olduğu için az ağaç yetiyor.
- **"Neden doğrulamadan teste XGBoost yükseliyor, diğerleri düşüyor?"**
  Yukarıdaki 2. ve 3. madde: tek ayar (seçim yanlılığı yok) ve test kuyularının farklı sınıf/zorluk dağılımı. Sadece 14 ve 10 kuyu üzerinden konuşuyoruz; bu yüzden kuyu bazlı çapraz doğrulama önemli.
- **"Bu skorlar iyi mi kötü mü?"**
  Referans: her şeye "Şeyl" diyen model macro F1 ≈0,067 alır. 0,438 bunun 6 katı. Ama nadir sınıflar hâlâ zayıf, yani mükemmel değil. *Not:* Yarışma macro F1 değil, jeolojik benzerliği hesaba katan bir **ceza matrisi** skoru kullanıyordu; bizim sayılarımız yarışma sıralamasıyla doğrudan kıyaslanamaz.

---

## Slayt 7: Hata analizi (1D-CNN, hidden_test)

**Ne anlatıyoruz:** Hatalar rastgele değil; fiziksel olarak benzer kayaçlarda toplanıyor. Halitin %69'u Anhidrit, Dolomitin %38'i Kireçtaşı tahmin edildi. Kömür ise %91 recall ile çok iyi yakalanıyor.

**Sonuçlar neden böyle**
- **Halit → Anhidrit (%69):** İkisi de **evaporit**: GR düşük, rezistivite yüksek, nötron düşük. Halit eğitimde **sadece 3 kuyuda**, Anhidrit 6 kuyuda var; model "evaporit imzasını" çoğunlukla Anhidritten öğrenmiş. Teorik olarak yoğunluk ayırt edici olmalı (Halit ≈2,0, Anhidrit ≈3,0 g/cm³), ama tuz bölümlerinde kuyu çeperi çözünerek genişleyebilir (washout) ve yoğunluk ölçümü bozulabilir. *Bu bir hipotez*; test kuyusundaki CALI ve RHOB değerlerine bakarak doğrulanabilir.
- **Anhidrit P=%8 ve R=%70:** Bu, yukarıdaki hatanın sonucu. Testte 6.498 Halit satırının ~4.480'i Anhidrit tahmin edilmiş; gerçek Anhidrit sadece 597 satır (~420 doğru). Yani "Anhidrit" tahminlerinin büyük kısmı aslında Halit. Precision bu yüzden çöküyor.
- **Halit P=%99 ve R=%6:** Model Halit'i nadiren tahmin ediyor, ama tahmin ettiğinde neredeyse hep doğru.
- **Dolomit → Kireçtaşı (%38):** İkisi de **karbonat**. Ayırt edici loglar yoğunluk (≈2,87 ve ≈2,71) ve PEF (≈3,1 ve ≈5,1). PEF birçok kuyuda eksik ve medyanla doldurulduğunda bu ayrım kayboluyor. Dolomit testte yalnızca 287 satır.
- **Kumtaşı/Şeyl (F1 0,30):** Bu sınıf tanımı gereği bir **geçiş** sınıfı (ara katkılı). %30'u Şeyl, %16'sı Kumtaşı tahmin ediliyor; bu, jeolojik olarak da beklenen bir belirsizlik.
- **Kömür (R=%91):** Kömürün çok belirgin bir imzası var: çok düşük yoğunluk (~1,2–1,5), yüksek nötron, yüksek sonik. Nadir olmasına rağmen kolay ayırt ediliyor. **Nadirlik tek başına sorun değil; asıl sorun benzerlik ve az kuyu.**
- **Tüf → Marn (%41):** İkisi de ince taneli ve benzer GR/yoğunluk aralığında.

**Olası sorular**
- **"Confusion matrix neden satır bazında normalize?"**
  Satır = gerçek sınıf. Her satır o sınıfın recall'ını ve nereye kaçtığını gösteriyor. Normalize edilmezse şeyl satırı her şeyi domine eder.
- **"Temel kaya satırı neden tamamen sıfır?"**
  Test setinde Temel kaya yok. Bu yüzden macro F1 11 sınıf üzerinden hesaplanıyor.
- **"Bu hataları nasıl azaltırsınız?"**
  (1) Benzer sınıflar için yanlış sınıflandırmayı daha az cezalandıran bir kayıp (yarışmanın ceza matrisi gibi) ya da focal loss; (2) nadir sınıflar için daha fazla kuyu veya veri artırma; (3) PEF ve RHOB gibi ayırt edici loglar eksikse bunu bilen bir model (zaten eksik bayrağımız var); (4) hiyerarşik sınıflandırma: önce "evaporit / karbonat / silisiklastik", sonra alt sınıf.
- **"Kuyu 15/9-23 grafiğinde (Slayt 8) ne görüyoruz?"**
  Büyük şeyl ve kireçtaşı blokları doğru. 2.300–2.500 m'de model Marn tahmin ediyor ama gerçekte Şeyl. Bu, confusion matrix'teki "Şeyl→Marn %15" hatasının görsel karşılığı.

---

## Slayt 8: Sonuç ve sonraki adımlar

**Ne anlatıyoruz:** (1) Kuyu bazlı bölme şart. (2) Derinlik bağlamı işe yarıyor. (3) Genellemede XGBoost önde. (4) Öneriler.

**Önerilerin gerekçesi ve dikkat edilecek nokta**
- **GroupKFold:** 14 kuyuluk tek bir doğrulama seti gürültülü. 98 kuyuyu örneğin 5 kata bölüp ortalama ± standart sapma raporlamak, "XGBoost val'de kötü, testte iyi" gibi çelişkileri netleştirir.
- **XGBoost + 1D-CNN topluluğu:** XGBoost şeyl ve büyük sınıflarda güçlü, CNN bağlam ve bazı nadir sınıflarda (Kömür, Tebeşir) güçlü. Olasılıkların ortalaması iki tarafın da hatasını azaltabilir.
- **Focal loss:** Kolay örneklerin (şeylin çoğu) kaybını azaltıp zor örneklere odaklanır; sınıf ağırlığına göre precision'ı daha az bozabilir.
- **⚠️ "Kuyu bazlı normalizasyon" önerisi hakkında:** Biz kuyu bazlı *eksik doldurmayı* denedik ve sonucu **düşürdü** (0,416 → 0,343). Kuyu bazlı *normalizasyon* (her kuyunun loglarını kendi ortalaması ve standart sapmasıyla ölçeklemek) farklı bir şey. Amaç kuyular arası alet ve kalibrasyon farkını gidermek. Ama hoca "bunu denediniz mi?" diye sorarsa cevap **hayır**. İstersen bu maddeyi slayttan çıkarıp yerine "DEPTH_MD'siz ablasyon" veya "XGBoost'a sınıf ağırlığı" koyabiliriz.

**Olası sorular**
- **"Bir daha yapsaydınız neyi farklı yapardınız?"**
  Baştan GroupKFold ve birkaç tohum kullanırdık. XGBoost'u da aynı sınıf ağırlıklarıyla ve aynı ayar bütçesiyle eğitirdik. DEPTH_MD'siz bir deney yapardık.
- **"En önemli bulgunuz ne?"**
  Değerlendirme yöntemi modelden daha önemli: yanlış bölmeyle 0,90, doğru bölmeyle 0,36. Ve derin modellerin doğrulamadaki üstünlüğü yeni kuyulara taşınmadı.

---

## Genel / teknik sorular (herhangi bir anda gelebilir)

| Soru | Kısa cevap |
|---|---|
| Kayıp fonksiyonu ne? | `sparse_categorical_crossentropy`, softmax çıktı (12 sınıf). |
| Aşırı öğrenmeyi nasıl engellediniz? | Dropout 0,3, L2 1e-4, BatchNorm, EarlyStopping (patience 5, en iyi ağırlıklar geri yüklenir) ve ReduceLROnPlateau (lr'yi yarıya indirir). |
| Batch boyutu? | 1024. Veri büyük (~1 M satır), küçük batch çok yavaş olurdu. |
| Kaç epoch? | En fazla 20–30, erken durdurmayla genelde 6–15 epokta duruyor. |
| Neden `he_normal`? | ReLU için tasarlanmış ağırlık başlatma; varyansı katmanlar boyunca korur. |
| Sonuçlar tekrar üretilebilir mi? | Tohum 42 sabit, bölme tohumla belirleniyor, tüm deneyler `sonuclar/*.csv`'de kayıtlı. Tek tohum olduğu için ±0,01–0,02'lik farklara güvenmemek gerekir. |
| GPU kullandınız mı? | MLP CPU'da epoch başına ~10 sn. CNN/RNN için Colab kullanılabiliyor. (Kendi deneyiminize göre cevaplayın.) |
| Neden 12 sınıf, birleştirmediniz mi? | Yarışma tanımı 12 sınıf. Benzer sınıfları birleştirmek skoru yükseltir ama problemi değiştirir; hiyerarşik yaklaşım bir sonraki adım olabilir. |

---

## Zayıf noktalar: sormadan önce bil

Hocalar genellikle zayıf noktayı sorar. Savunmaya geçmeden kabul edip ne yapılacağını söylemek en iyi strateji.

1. **XGBoost ile derin modeller aynı koşullarda değil** (sınıf ağırlığı ve ayar bütçesi). → "Farkındayız; sonraki adım XGBoost'a da aynı ağırlıklar."
2. **Tek tohum, tek bölme.** → "Küçük farkları (ör. GAP ve Flatten için 0,008) kesin bulgu olarak sunmuyoruz."
3. **DEPTH_MD bir özellik.** → "Ablasyon yapmadık, genelleme sorununun bir kaynağı olabilir."
4. **SGD ve RMSprop yalnızca lr=1e-3 ile denendi.** → "Optimizer karşılaştırması o lr için geçerli; SGD 30 epokta hâlâ yakınsamamıştı."
5. **Halit/Anhidrit açıklaması hipotez.** → "Test kuyusunun CALI/RHOB değerlerine bakarak doğrulanabilir."
