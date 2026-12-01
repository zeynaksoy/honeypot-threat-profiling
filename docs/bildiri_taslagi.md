# Bal Küpü (Honeypot) Günlüklerinden Tehdit Aktörü Profilleme: K-Means ve DBSCAN Tabanlı Karşılaştırmalı Analiz (Metodoloji ve Bulgular Taslağı)

## 3. Metodoloji

Bu çalışmada, SSH/Telnet tabanlı bal küpü (honeypot) günlüklerinden saldırgan davranış profillerinin gözetimsiz öğrenme (unsupervised learning) yöntemleriyle çıkarılması amacıyla dört aşamalı bir analiz hattı tasarlanmıştır (`src/profile_actors.py`): (i) günlük ayrıştırma ve aktör bazlı öznitelik çıkarımı, (ii) öznitelik ölçekleme, (iii) K-Means ve DBSCAN ile kümeleme ve (iv) 2 boyutlu PCA/t-SNE izdüşümü ile görselleştirme.

### 3.1 Veri Seti ve Ön İşleme

Deneysel değerlendirmede Cowrie JSON Lines biçiminde oluşturulmuş örnek günlük veri seti (`data/cowrie_sample.json`) kullanılmıştır. Veri seti, `66` benzersiz kaynak IP adresine (`src_ip`) ait toplam `2789` bal küpü olay kaydı içermektedir. Ayrıştırma aşamasında (`load_cowrie_events`), bağlantı açılışı (`cowrie.session.connect`), başarısız/başarılı kimlik doğrulama (`cowrie.login.failed`, `cowrie.login.success`), kabuk komutu girişi (`cowrie.command.input`), dosya indirme (`cowrie.session.file_download`) ve oturum kapanışı (`cowrie.session.closed`) olayları işlenmiştir.

### 3.2 Öznitelik Çıkarımı ve Ölçekleme

Ham olay kayıtları, her bir kaynak IP adresi (`src_ip`) bir tehdit aktörü olacak şekilde toplulaştırılarak (`src/features.py`) `16` davranışsal öznitelik elde edilmiştir:

- **Oturum ve Etkileşim Hacmi:** `total_events`, `session_count`, `avg_session_duration` (öncelikle `cowrie.session.closed` olaylarındaki `duration` alanından, eksik oturumlarda ise zaman damgası farkından hesaplanmıştır).
- **Kimlik Doğrulama Dinamikleri:** `login_attempts`, `failed_logins`, `success_logins`, `login_success_rate`, `unique_usernames`, `unique_passwords`.
- **Komut ve Yük Aktivitesi:** `command_count`, `unique_commands`, `avg_cmds_per_session`, `download_count`.
- **Anlamsal Komut Oranları:** Çalıştırılan komutlar düzenli ifadeler (regex) yardımıyla üç taktiksel kategoriye ayrılmıştır:
  1. *Keşif oranı (`recon_cmd_ratio`):* `uname`, `whoami`, `id`, `lscpu`, `free`, `df`, `ps`, `uptime`, `w`, `ifconfig`, `ip addr`, `netstat` ve `/proc/cpuinfo` komutlarının toplam komuta oranı.
  2. *Zararlı yazılım/yük indirme oranı (`malware_cmd_ratio`):* `wget`, `curl`, `tftp`, `chmod +x`, `busybox`, `rm -rf`, `nohup`, `sh`, `bash`, `python`, `perl` ve `./` çalıştırma kalıplarının oranı.
  3. *Kalıcılık/yetki oranı (`persistence_cmd_ratio`):* `authorized_keys`, `crontab`, `passwd`, `useradd`, `iptables`, `systemctl`, `/etc/passwd` ve `/etc/shadow` kalıplarının oranı.

Özniteliklerin farklı ölçeklerden kaynaklanan mesafe yanlılığını önlemek amacıyla, tüm sayısal öznitelikler kümeleme ve boyut indirgeme öncesinde `StandardScaler` ile sıfır ortalama ve birim varyansa dönüştürülmüştür:

$$z = \frac{x - \mu}{\sigma}$$

### 3.3 Kümeleme Yaklaşımları: K-Means ve DBSCAN

Saldırgan aktörlerin hem küresel (centroid tabanlı) hem de yoğunluk tabanlı ayrışmasını incelemek amacıyla iki tamamlayıcı algoritma uygulanmıştır (`src/clustering.py`):

1. **K-Means (Dirsek ve Silhouette Analizi):** Küme sayısı $k \in [2, 10]$ aralığında (`random_state=42`, `n_init="auto"`) değerlendirilmiştir. Her $k$ değeri için küme içi kareler toplamı (Inertia/WCSS) ve ortalama Silhouette skoru hesaplanmış; en yüksek Silhouette skorunu üreten $k$ değeri otomatik olarak seçilmiştir. Küme merkezlerindeki baskın öznitelik değerlerine göre her kümeye betimleyici tehdit profili etiketi atanmıştır (`label_threat_profiles`).
2. **DBSCAN (Yoğunluk Tabanlı Kümeleme ve Anomali Tespiti):** `min_samples = 4` sabitlenerek, $k$-en yakın komşu mesafe dağılımının yüzdelik dilimlerinden türetilen aday `eps` değerleri taranmıştır. En az `2` küme oluşturan ve gürültü oranını `%45` sınırının altında tutan adaylar arasından $\text{Silhouette}_{\text{non-noise}} - 0.35 \times \text{noise\_ratio}$ amaç fonksiyonunu maksimize eden `eps` seçilmiştir. Yoğunluk bölgeleri dışında kalan aktörler `-1` (gürültü/aykırı aktör) olarak etiketlenmiştir.

### 3.4 Boyut İndirgeme ve Görselleştirme

Çok boyutlu öznitelik uzayındaki (`16` boyut) küme ayrışmasını görsel olarak doğrulamak amacıyla iki boyutlu Temel Bileşen Analizi (PCA) ve t-SNE (`perplexity=20`, `init="pca"`, `learning_rate="auto"`, `random_state=42`) uygulanmıştır (`src/visualization.py`).

---

## 4. Bulgular

### 4.1 Küme Sayısı Seçimi ve Boyut İndirgeme Sonuçları

K-Means algoritmasının $k=2..10$ aralığındaki performans değerleri Tablo 1'de verilmiştir. Küme içi hata (Inertia) $k$ arttıkça monoton olarak düşerken, en yüksek küme ayrışması $k=5$ noktasında $\text{Silhouette} = 0.6597$ (`Inertia = 128.5297`) ile elde edilmiştir (`outputs/kmeans_elbow_silhouette.png`).

**Tablo 1.** K-Means Dirsek (Inertia) ve Silhouette Değerlendirmesi (`outputs/kmeans_evaluation.csv`)

| $k$ | Inertia (WCSS) | Silhouette Skoru |
|---:|---:|---:|
| 2 | 461.8491 | 0.5683 |
| 3 | 319.2772 | 0.5368 |
| 4 | 208.4885 | 0.6347 |
| **5 (Seçilen)** | **128.5297** | **0.6597** |
| 6 | 100.4313 | 0.6588 |
| 7 | 78.4148 | 0.6596 |
| 8 | 67.0192 | 0.5463 |
| 9 | 51.5292 | 0.5808 |
| 10 | 43.5961 | 0.5591 |

2 boyutlu PCA izdüşümünde ilk iki temel bileşen toplam varyansın `%73.15`'ini açıklamıştır (`PC1 = %58.78`, `PC2 = %14.38`). Hem PCA (`outputs/pca_clusters.png`) hem de t-SNE (`outputs/tsne_clusters.png`) grafikleri, baskın tehdit aktörü gruplarının öznitelik uzayında belirgin biçimde ayrıştığını doğrulamıştır.

### 4.2 K-Means Tehdit Aktörü Profilleri

$k=5$ için K-Means kümelerinin ortalama öznitelik değerleri ve davranışsal dağılımları Tablo 2'de özetlenmiştir (`outputs/cluster_summary.csv`).

**Tablo 2.** K-Means (`k=5`) Küme Profilleri ve Ortalama Davranış Metrikleri

| Küme | Atanan Profil | Aktör Sayısı (%) | Ort. Oturum | Ort. Giriş (Başarı) | Ort. Komut | Ort. İndirme | Ort. Süre (sn) | Keşif / Zararlı / Kalıcılık Oranı |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 0 | Malware / Botnet Dropper | 16 (%24.24) | 2.62 | 5.12 (%46.9) | 18.12 | 6.31 | 43.30 | 0.268 / 0.538 / 0.000 |
| 1 | Interactive / Persistence Attacker | 13 (%19.70) | 2.69 | 2.69 (%100) | 23.46 | 0.31 | 216.14 | 0.402 / 0.000 / 0.598 |
| 2 | Brute-Force Credential Bot | 20 (%30.30) | 5.95 | 54.05 (%0.0) | 0.00 | 0.00 | 7.71 | 0.000 / 0.000 / 0.000 |
| 3 | Automated Reconnaissance | 16 (%24.24) | 3.06 | 3.06 (%100) | 17.56 | 0.00 | 20.50 | 1.000 / 0.000 / 0.000 |
| 4 | Malware / Botnet Dropper (2) | 1 (%1.52) | 1.00 | 40.00 (%2.5) | 24.00 | 5.00 | 600.00 | 0.500 / 0.208 / 0.250 |

Elde edilen bulgular beş belirgin aktör davranışını ortaya koymaktadır:
- **Kaba Kuvvet Botları (Küme 2, %30.30):** Ortalama `54.05` giriş denemesine karşın sıfır komut ve sıfır dosya indirme aktivitesi sergileyen, kısa süreli (`7.71` sn) otomatik parola deneme botlarıdır.
- **Zararlı Yazılım Dağıtıcıları (Küme 0, %24.24):** Başarılı erişim sonrası ortalama `6.31` dosya indiren ve komutlarının `%53.8`'i indirme/çalıştırma aşamalarından oluşan botnet yükleyici profilleridir (ayrıca düşük aktiviteli tekil `172.16.99.252` aktörü de en yakın merkez olarak bu kümeye atanmıştır).
- **Otomatik Keşif Tarayıcıları (Küme 3, %24.24):** Yalnızca sistem keşif komutları (`recon_cmd_ratio = 1.000`) çalıştıran ve dosya indirmeyen hızlı tarama ajanlarıdır (`20.50` sn).
- **Etkileşimli Kalıcılık Saldırganları (Küme 1, %19.70):** En uzun oturum süresine (`216.14` sn) sahip olup sistem keşfi (`%40.2`) ile birlikte kalıcılık ve ağ yapılandırma komutlarına (`%59.8`) odaklanmaktadır.
- **Tekil Hibrit Uç Aktör (Küme 4, %1.52):** Tek bir aktörden (`91.240.118.250`) oluşan bu küme, tek oturumda `40` giriş denemesi, `600.00` sn süre, `5` indirme ve tüm komut kategorilerini bir arada sergileyen hibrit saldırı örüntüsünü temsil etmektedir.

### 4.3 DBSCAN Yoğunluk Kümeleri ve Aykırı Aktör Tespiti

Otomatik parametre seçimi sonucunda DBSCAN (`eps = 0.774`, `min_samples = 4`) veri setinde `7` yoğunluk kümesi (`0..6`) ve `8` gürültü/aykırı aktör (`-1`, `%12.12`) belirlemiştir. Gürültü noktaları hariç tutulduğunda elde edilen Silhouette skoru `0.7831` olup, yoğun çekirdek grupların yüksek iç tutarlılığa sahip olduğunu göstermektedir (`outputs/actor_profiles.csv`).

**Tablo 3.** DBSCAN Yoğunluk Kümeleri ve Gürültü Dağılımı

| DBSCAN Kümesi | Aktör Sayısı (%) | Ort. Oturum | Ort. Giriş | Ort. Komut | Ort. İndirme | Ort. Süre (sn) | Yorum / K-Means Karşılığı |
|---:|---:|---:|---:|---:|---:|---:|---|
| **`-1` (Gürültü)** | 8 (%12.12) | 2.00 | 7.88 | 16.50 | 3.88 | 197.09 | Aykırı/hibrit aktörler (`91.240.118.250`, `103.27.14.251`), boş oturum (`172.16.99.252`) ve seyrek indirme profilleri. |
| `0` | 20 (%30.30) | 5.95 | 54.05 | 0.00 | 0.00 | 7.71 | Kaba kuvvet botları (K-Means Küme 2 ile birebir örtüşme). |
| `1` | 4 (%6.06) | 4.00 | 8.00 | 29.50 | 9.75 | 43.60 | Yüksek oturumlu/yüksek indirmeli malware dropper alt grubu. |
| `2` | 8 (%12.12) | 2.00 | 4.00 | 14.12 | 5.00 | 47.30 | Orta yoğunluklu (`2` oturumlu) malware dropper alt grubu. |
| `3` | 10 (%15.15) | 3.00 | 3.00 | 25.60 | 0.00 | 197.31 | Çekirdek etkileşimli kalıcılık aktörleri. |
| `4` | 5 (%7.58) | 4.00 | 4.00 | 22.80 | 0.00 | 18.67 | Sık oturumlu (`4` oturum) otomatik keşif tarayıcıları. |
| `5` | 7 (%10.61) | 3.00 | 3.00 | 17.43 | 0.00 | 21.36 | Orta sıklıkta (`3` oturum) otomatik keşif tarayıcıları. |
| `6` | 4 (%6.06) | 2.00 | 2.00 | 11.25 | 0.00 | 21.28 | Düşük sıklıkta (`2` oturum) otomatik keşif tarayıcıları. |

### 4.4 Yöntemlerin Karşılaştırmalı Değerlendirmesi

Sonuçlar, K-Means ve DBSCAN algoritmalarının tehdit istihbaratı üretiminde birbirini tamamladığını göstermektedir. K-Means, tüm aktörleri ana taktiksel rollere (`k=5`) ayırarak genel tehdit dağılımını özetlerken; DBSCAN yalnızca yüksek yoğunluklu davranış modlarını (örneğin keşif aktörlerini `2`, `3` ve `4` oturumlu alt kampanyalara) ayrıştırmakla kalmamış, aynı zamanda K-Means içinde ana kümelere dahil edilen düşük hacimli (`172.16.99.252`) veya çok aşamalı (`103.27.14.251`, `91.240.118.250`) uç aktörleri `-1` gürültü sınıfında izole ederek öncelikli anomali incelemesi için aday hâle getirmiştir. Bu deneysel bulgular sentetik Cowrie örnek günlükleri üzerinde elde edilmiş olup, gerçek üretim bal küpü ağlarında ek gürültü ve çoklu IP koordinasyonu gözlenebilir.
