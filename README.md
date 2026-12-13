# truba-mcp

TRUBA (TÜBİTAK ULAKBİM) hesaplama kümeleri için **MCP sunucusu**: boş kaynakları canlı gösterir, bir işi
**en erken bitirecek** kuyruğu ve bayrakları zamanlayıcının kendisine sorarak bulur, kurallara uyan sbatch
betiği üretir ve mevcut betikleri göndermeden önce denetler.

> **English summary.** An MCP (Model Context Protocol) server for the TRUBA HPC clusters (SLURM).
> It shows free resources live, ranks partitions by expected finish time using the scheduler's own
> start estimates (`sbatch --test-only`, nothing is submitted), knows the site's submit-filter rules
> (cores per GPU, cores per node, working-directory rule, array limits), learns broken nodes from your
> own job history, generates and lints batch scripts, and turns `sacct` history into right-sizing advice.
> Pure Python standard library, Python ≥ 3.9, read-only by default. Tool names and outputs are English;
> this README is Turkish.

Gayriresmî bir araçtır; TÜBİTAK ULAKBİM ile bir bağı yoktur.

- **Bağımlılık yok.** Yalnızca Python standart kütüphanesi (≥ 3.9); kullanıcı arayüzü sunucularındaki
  `/usr/bin/python3` ile doğrudan çalışır.
- **Varsayılan olarak salt okunur.** İş gönderme ve iptal araçları kapalı gelir.
- **İki küme birden.** `arf` (orfoz, hamsi, barbun, akya-cuda, barbun-cuda, debug, smp) ve `cuda`
  (kolyoz-cuda) aynı anda sorgulanır; biri yerelden, diğeri tek bir SSH bağlantısıyla.

## Ne işe yarar

| Soru | Araç |
| --- | --- |
| Şu an nerede ne boş? | `truba_status`, `truba_free` |
| Bu işi nereye, hangi bayraklarla göndermeliyim? 8 kopyayı nasıl dağıtmalıyım? | `truba_recommend` |
| Tam şu istek ne zaman başlar? Süreyi kısaltırsam öne geçer mi? | `truba_estimate` |
| İşim neden bekliyor? | `truba_queue`, `truba_job` |
| Geçmiş işlerim kaynağı verimli kullandı mı? `--time`/`--mem` ne olmalı? | `truba_history` |
| Kurallara uyan bir betik yaz | `truba_script` |
| Bu betik kabul edilir mi, hatası var mı? | `truba_validate` |
| Hangi düğümler bozuk? Limitlerim, kotam ne? | `truba_nodes`, `truba_limits`, `truba_storage` |

### "En iyi kullanım" nasıl bulunuyor

`truba_recommend` bir isteği (GPU sayısı, süre, kaç kopya) alır ve her küme/kuyruk/GPU modeli için:

1. **Kuralları uygular.** TRUBA'nın gönderim süzgeci SLURM'ün raporlamadığı kurallar koyar
   (ör. `kolyoz-cuda`'da GPU başına tam 16 çekirdek, `orfoz`'da düğüm başına 56/112 çekirdek).
   Öneri doğrudan kabul edilecek bayraklarla gelir.
2. **Süreyi donanıma göre ölçekler.** "H100'de 2 saat" dediğiniz iş V100 için ~6 saat olarak planlanır
   (`gpu_catalog` içindeki hız katsayıları; kendi iş yükünüze göre ayarlayın).
3. **Zamanlayıcıya sorar.** `sbatch --test-only` ile gerçek başlama tahmini alınır; hiçbir iş gönderilmez.
   TRUBA'da başka kullanıcıların kuyruğu görünmediği için "boş GPU sayısı" tek başına yanıltıcıdır:
   boş görünen kaynak, sırada bekleyen bir işe ayrılmış olabilir.
4. **Hesap limitlerini hesaba katar.** Zamanlayıcının kuru çalıştırması hesap limitlerini yok sayar;
   araç bunu ayrıca denetler (ör. hesap 32 çekirdekle sınırlıysa `kolyoz-cuda`'da aynı anda en çok 2 GPU).
5. **Daha kısa süreleri dener.** Kısa işler boşluklara sığdırılır (backfill); "`--time<=00:30:00` ile 4 saat
   yerine 10 dakikada başlar" gibi pencereleri raporlar.
6. **Bozuk düğümleri dışlar.** Akranlarından az GPU gösteren düğümler ve kendi işlerinizin üst üste saniyeler
   içinde öldüğü düğümler otomatik olarak `--exclude` listesine girer.
7. **Sıralar ve planlar.** Bekleme + çalışma süresine göre sıralar; `count > 1` ise kopyaları kümeler arasında,
   limitlerinize göre dağıtır ve `MaxArraySize` sınırına uyan `--array` bayraklarını verir.

Örnek (sentetik veriyle):

```text
Request: 1 GPU, 02:00:00, x6 jobs - objective finish_soonest

#1 cuda/kolyoz-cuda H100|H200 - starts in ~10m (2026-01-10 12:10 on kolyoz4) [scheduler estimate]; runs 2h 00m; done in ~2h 10m
   flags:  --partition=kolyoz-cuda --nodes=1 --ntasks=1 --cpus-per-task=16 --gres=gpu:1 --time=02:00:00 --exclude=kolyoz6,kolyoz7
   where:  submit on the cuda cluster (ssh cuda-ui)
   facts:  13 such job(s) fit in free resources now; your limits allow 0 more now; max 2 concurrent; 80 GB/GPU
   note:   add --constraint=H200 to pin H200 (141 GB/GPU, 8 fit now): same start time

#2 arf/akya-cuda V100 - starts in ~30d 0h (2026-02-09 12:00 on akya3) [scheduler estimate]; runs 6h 03m; done in ~30d 6h
   flags:  --partition=akya-cuda --nodes=1 --ntasks=1 --cpus-per-task=10 --gres=gpu:1 --time=06:05:00
   note:   walltime scaled x3.0 for V100 (relative speed 0.33)

Plan for 6 jobs (minimise the finish time of the last job):
  - 6 job(s) on cuda/kolyoz-cuda H100|H200, 2 at a time, last one done in ~6h 10m: --array=0-5%2

Insights:
  - cuda: you already use 32/32 account cores and have 5 pending task(s); new jobs queue behind your own work there
  - limits allow only 2 concurrent GPU job(s) on cuda/kolyoz-cuda: pack several runs per GPU (truba_script pack=N)
```

`truba_status` çıktısından bir kesit:

```text
CLUSTER  PARTITION    CLASS  NODES  IDLE  FREE NOW   MAXTIME     DETAIL
arf      akya-cuda    V100   3/4       0  2/12 GPU   3-00:00:00  16 GB, speed x0.33; largest block 2; 1 stranded; 10c/GPU
cuda     kolyoz-cuda  H100   3/3       0  5/12 GPU   3-00:00:00  80 GB, speed x1.00; largest block 3; 16c/GPU
cuda     kolyoz-cuda  H200   4/4       2  8/15 GPU   3-00:00:00  141 GB, speed x1.00; largest block 4; avoiding kolyoz6,kolyoz7
```

`FREE NOW` yalnızca yeni bir işin gerçekten alabileceği kaynağı sayar: boş GPU'nun yanında kuralın istediği
kadar boş çekirdek ve bellek de olmalıdır ("stranded" = GPU boş ama çekirdek kalmamış).

## Kurulum

Kurulum gerekmez; depoyu `/arf` altına klonlamak yeterlidir (iki kümeden de görünür):

```bash
git clone https://github.com/savastakan/truba-mcp.git ~/truba-mcp
cd ~/truba-mcp
python3 -m truba_mcp doctor        # iki kümeye de erişimi sınar
```

`doctor` her küme için `OK ... Slurm 23.02.5, 7 partitions, 446 nodes ...` benzeri bir satır basmalıdır.
`truba-mcp` komutunu isterseniz `pip install --user .` ile de kurabilirsiniz.

### Claude Code'a ekleme

Kullanıcı arayüzü sunucusunda (arf-ui*) çalışan Claude Code için:

```bash
claude mcp add --scope user truba -e PYTHONPATH=$HOME/truba-mcp -- python3 -m truba_mcp
```

ya da elle (`.mcp.json` veya benzer bir MCP istemci ayarı):

```json
{
  "mcpServers": {
    "truba": {
      "command": "python3",
      "args": ["-m", "truba_mcp"],
      "env": { "PYTHONPATH": "/arf/home/KULLANICI/truba-mcp" }
    }
  }
}
```

### Kendi bilgisayarınızdan (VPN açıkken)

İki yol var:

- **Sunucu sizde, komutlar SSH ile:** depoyu bilgisayarınıza klonlayın, ayar dosyasında `"user"` alanına TRUBA
  kullanıcı adınızı yazın. Sunucu her kümeye `ssh` ile bağlanır (parolasız anahtar gerekir; `ControlMaster`
  ile tek bağlantı yeniden kullanılır). `cuda-ui`'ye yalnızca arf üzerinden ulaşabiliyorsanız
  `"ssh": {"jump_host": "KULLANICI@arf-ui1"}` ekleyin.
- **Sunucu TRUBA'da, taşıma SSH:** MCP istemcinizde komut olarak
  `ssh arf-ui1 "PYTHONPATH=~/truba-mcp python3 -m truba_mcp"` verin.

## Komut satırından kullanım

Her araç MCP istemcisi olmadan da çağrılabilir:

```bash
python3 -m truba_mcp status
python3 -m truba_mcp free kind=gpu min_gpus=2
python3 -m truba_mcp recommend gpus=1 time=4h count=8
python3 -m truba_mcp recommend cpus=56 time=12h mem_gb=100
python3 -m truba_mcp estimate partition=kolyoz-cuda gpus=1 times=30,120,720
python3 -m truba_mcp script gpus=1 time=2h job_name=deneme 'commands=["python train.py"]'
python3 -m truba_mcp validate path=/arf/scratch/$USER/proje/run.sh
python3 -m truba_mcp history days=14
python3 -m truba_mcp --json queue            # yapılandırılmış JSON çıktı
python3 -m truba_mcp tools                   # araç listesi
```

## Araçlar

| Araç | Açıklama |
| --- | --- |
| `truba_status` | Tek ekranda genel durum: kuyruk ve GPU modeli başına boş kaynak, işleriniz, limitleriniz, uyarılar. |
| `truba_free` | Ayrıntılı boş kaynak dökümü; düğüm düğüm boş GPU/çekirdek/bellek. Süzgeçler: `kind`, `gpu_model`, `min_gpus`, `min_cpus`, `min_mem_gb`. |
| `truba_recommend` | Eniyileyici. `gpus`, `cpus`, `mem_gb`, `time`, `count`, `min_gpu_mem_gb`, `gpu_models`, `objective`, `allow_chain`… |
| `truba_estimate` | Belirli bir istek için zamanlayıcının başlama tahmini; birden çok süre denenebilir. |
| `truba_queue` | Çalışan ve bekleyen işleriniz; bekleme nedeni düz dille açıklanır. |
| `truba_job` | Tek bir işin her şeyi: durum, kaynak, canlı kullanım (`sstat`), bittiğinde verimlilik, günlük yolları. |
| `truba_logs` | İşin stdout/stderr dosyasının sonu (yol SLURM'den bulunur) ya da verilen dosyanın sonu. |
| `truba_history` | `sacct` geçmişinden öneri: harcanan/boşa giden GPU-saat, iş adı başına verimlilik, doğru `--time`/`--mem`, sorunlu düğümler. |
| `truba_limits` | Hesap ve QoS limitleri, kullanım, kuyruk kuralları, öncelik formülü. |
| `truba_nodes` | Sorunlu düğümler (yöneticinin yazdığı nedenle birlikte) ya da seçilen düğümlerin durumu. |
| `truba_script` | Kurallara uyan sbatch betiği üretir; ürettiğini denetler ve zamanlayıcıya sorar. |
| `truba_validate` | Var olan betiği denetler (lint) ve zamanlayıcının kabul edip etmeyeceğini sorar. |
| `truba_storage` | `/arf` üzerinde alan ve dosya sayısı kotası. |
| `truba_config` | Etkin ayarlar, bağlantı sınaması (`action=doctor`), önbelleği temizleme. |
| `truba_submit` | **Kapalı gelir.** Betiği denetleyip gönderir. |
| `truba_cancel` | **Kapalı gelir.** Yalnızca kendi etkin işlerinizi iptal eder. |

Ayrıca MCP kaynakları (`truba://guide`, `truba://status`, `truba://config`) ve hazır istemler
(`plan_job`, `why_pending`, `efficiency_review`) sunulur.

### `truba_script` neler ekler

- Seçilen kuyruğun kurallarına uyan `#SBATCH` satırları ve bozuk düğümler için `--exclude`.
- **GPU sağlamlık denetimi:** düğümde GPU görünmüyorsa iş saatlerce CPU'da çalışmak yerine saniyeler içinde
  durur ve düğümü işaretler; sonraki öneriler o düğümü dışlar.
- `array_values`: `--array=42,123,456` geçersizdir (`MaxArraySize=100`); değerler dizin→değer eşlemesiyle
  betiğin içine konur (`$VALUE`).
- `pack=N`: birden çok komutu tek GPU'da aynı anda N'li gruplar halinde çalıştırır. Hesap limiti eşzamanlı
  GPU sayısını kısıtladığında işlem hacmini katlar.
- `requeue` + `signal_seconds`: süre dolmadan önce iş yüküne `SIGUSR1` gönderir, bitmesini bekler ve işi
  yeniden kuyruğa alır (checkpoint'ten devam eden işler için).
- `gpu_monitor`: `nvidia-smi` ile GPU kullanımını kaydeder (SLURM bunu tutmuyor); `truba_job` ve
  `truba_history` bu kayıtları okur.
- conda/modül kurulumu, `OMP_NUM_THREADS`, e-posta, günlük dizini, ön/son komutlar.

## Ayarlar

Her ayarın açıklamalı listesi: [`examples/config.example.jsonc`](examples/config.example.jsonc).
Ayar dosyası zorunlu değildir; yalnızca değiştirmek istediklerinizi yazın:

```bash
python3 -m truba_mcp config --init     # ~/.config/truba-mcp/config.json oluşturur
python3 -m truba_mcp config            # etkin ayarları basar
```

Öncelik sırası: yerleşik varsayılanlar < ayar dosyası < ortam değişkenleri < `--set`.

```bash
TRUBA_MCP__advisor__objective=start_soonest python3 -m truba_mcp recommend gpus=1 time=1h
python3 -m truba_mcp --set advisor.min_speed=0.3 recommend gpus=1 time=1h
```

| Bölüm | İçerik |
| --- | --- |
| `clusters` | Giriş sunucuları, taşıma (yerel/SSH), çalışma dizini kuralı, her zaman dışlanacak düğümler |
| `ssh` | Seçenekler, zaman aşımı, `ControlMaster`, atlama sunucusu, anahtar dosyası, ad→adres eşlemesi |
| `cache`, `timeouts`, `runner` | Sorgu türü başına önbellek süresi, zaman aşımları, paralellik |
| `gpu_models`, `gpu_catalog` | GPU modelinin nasıl tanınacağı; model başına bellek ve göreli hız |
| `partition_rules`, `limit_groups` | Gönderim süzgecinin kuralları; kuyruklar arası ortak iş sınırları |
| `advisor` | Amaç (`finish_soonest` / `start_soonest` / `fastest_gpu`), ağırlıklar, tercih edilen/kaçınılan/yasak kuyruklar, süre taraması, en düşük hız |
| `bad_nodes` | Otomatik bozuk düğüm tespitinin eşikleri |
| `history`, `efficiency` | Geçmiş penceresi; "düşük verim" eşikleri ve önerilen pay |
| `script` | Üretilen betiklerin varsayılanları (conda ortamı, modüller, GPU denetimi, günlük deseni, e-posta…) |
| `permissions` | Gönderme/iptal/yazma izinleri, onay zorunluluğu, okunabilir/yazılabilir yollar |
| `output`, `tools`, `logging` | Çıktı biçimi ve sınırları, kapatılacak araçlar, günlükleme |

## Güvenlik modeli

- Sunucu kabuk komutu çalıştırmaz; yalnızca sabit bir izin listesindeki programları, argüman listesiyle
  çağırır: `scontrol show`, `sinfo`, `squeue`, `sacct`, `sacctmgr show`, `sstat`, `sbatch --test-only`,
  `lfs quota`, `tail` ve birkaç yardımcı.
- `sbatch --test-only` iş göndermez, kaynak ayırmaz; yalnızca iş numarası sayacını ilerletir.
- `truba_submit` / `truba_cancel` araçları `permissions.allow_submit` / `allow_cancel` açılmadıkça listede
  bile görünmez. Açıldığında her çağrı ayrıca `confirm=true` ister; gönderimden önce betik denetlenir,
  iptal yalnızca kendi etkin işlerinize uygulanır.
- `truba_script` betiği metin olarak döndürür; diske yazması için `permissions.allow_write` gerekir.
- Dosya okuma (`truba_logs`, `truba_validate`) `permissions.read_prefixes` ile sınırlıdır.
- Araç argümanları (iş numarası, yol, ad, bayrak) biçim denetiminden geçer.

İş göndermeyi açmak için:

```jsonc
{ "permissions": { "allow_submit": true, "allow_cancel": true, "allow_write": true } }
```

## Araca gömülü TRUBA kuralları

Aralık 2026'da `sbatch --test-only` ile doğrulanmıştır (Slurm 23.02). Kurallar değişirse `partition_rules`
ayarından güncellenebilir; değişmemiş olsa bile her öneri zamanlayıcıya ayrıca sorulur.

| Kuyruk | Kural |
| --- | --- |
| `kolyoz-cuda` | Yalnızca GPU işleri; GPU başına tam 16 çekirdek; `--nodes` zorunlu; `--gpus` kabul edilmez (`--gres=gpu:N`) |
| `akya-cuda` | Yalnızca GPU işleri; GPU başına 10 çekirdek |
| `barbun-cuda` | Yalnızca GPU işleri; GPU başına 20 çekirdek |
| `barbun` | Düğüm başına 20 ya da 40 çekirdek |
| `orfoz` | Düğüm başına 56 ya da 112 çekirdek |
| `hamsi` | Düğüm başına 56 çekirdek |
| `debug` | En çok 4 saat; GPU başına çekirdek kuralı yok |

Genel: varsayılan süre yalnızca 2 dakikadır (`--time` verilmezse iş hemen ölür); en uzun süre 3 gündür;
`MaxArraySize=100` (dizinler 0–99); `arf` kümesinde çalışma dizini `/arf/scratch/` altında olmalıdır;
başka kümeye ait bir düğümü `--exclude`'a yazmak gönderimi geçersiz kılar; kümeler arası `--dependency`
çalışmaz.

## Bilinen sınırlar

- **Başlama tahminleri üst sınırdır.** Zamanlayıcı, çalışan işlerin sürelerinin tamamını kullanacağını
  varsayar; işler erken bittikçe tahmin öne gelir. Kendi işleriniz `--time` değerinin küçük bir kısmını
  kullanıyorsa araç bunu geçmişinizden hesaplayıp belirtir.
- Başka kullanıcıların kuyruğu görünmez (`PrivateData`); kuyruk derinliği yerine zamanlayıcı tahmini
  kullanılır. `advisor.use_test_only=false` yapılırsa tahmin yalnızca boş kaynaklara dayanır.
- GPU hız katsayıları kabadır ve iş yüküne göre değişir. Sıralamayı en çok etkileyen ayar budur.
- SLURM bu kümelerde GPU kullanım oranını kaydetmez; GPU verimliliği yalnızca `gpu_monitor` ile üretilmiş
  betiklerin kayıtlarından okunur.
- Çok düğümlü (MPI) işler için öneri temel düzeydedir (`nodes` desteklenir, görev yerleşimi eniyilenmez).
- Slurm 23.02 metin çıktıları ayrıştırılır (bu kurulumda JSON eklentisi yok); büyük bir sürüm yükseltmesi
  ayrıştırıcıları etkileyebilir. `doctor` bunu ilk bakışta gösterir.

## Geliştirme

```bash
python3 -m unittest discover -v
```

Testler SLURM gerektirmez; `tests/fake.py` iki kümeli sentetik bir TRUBA taklidi içerir (gerçek kullanıcı
verisi yoktur). Protokol katmanı hem el sıkışmalı MCP sürümlerini (2024-11-05 … 2025-11-25) hem de durumsuz
2026-07-28 sürümünü (`server/discover`) destekler.

```text
truba_mcp/
  config.py     ayarlar ve varsayılanlar
  runner.py     izin listeli komut çalıştırma (yerel / SSH, önbellek)
  slurm.py      SLURM çıktılarının ayrıştırılması, küme anlık görüntüsü
  advisor.py    eniyileyici: seçenekler, tahmin, sıralama, plan, bozuk düğüm tespiti
  script.py     betik üretimi ve denetimi
  tools.py      MCP araçları
  server.py     MCP stdio sunucusu (JSON-RPC)
```

## Lisans

MIT
