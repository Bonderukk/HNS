# Projekt 2 – Skupina 10: Detekcia anomálií v EKG signáloch (ECG5000)

## Zadanie
Na datasete ECG5000 navrhnúť modely pre rozpoznávanie anomálií elektrickej aktivity srdca:
- **dvojtriedne modely:** SVM, MLP, 1D-CNN, LSTM,
- **jednotriedne modely:** autoenkóder, One-Class SVM, Isolation Forest.

Každý model trénovať 5-krát, porovnať podľa metrík klasifikácie (úspešnosť, presnosť, senzitivita, špecificita)
a porovnať najlepší dvojtriedny a najlepší jednotriedny model.

## Spustenie
```bash
./run_all.sh            # stiahne dataset, natrénuje 7 modelov × 5 behov, vygeneruje results/
./run_all.sh --force    # pretrénuje aj hotové behy
```
Celý beh trvá cca 10 minút (RTX 2060). Prostredie: venv z projektu 1 (PyTorch 2.14, scikit-learn 1.9).

| Súbor | Obsah |
|---|---|
| `src/common.py` | načítanie dát, rozdelenie 70/15/15, metriky, Youdenov prah |
| `src/models.py` | MLP, 1D-CNN, LSTM, autoenkóder (PyTorch) |
| `src/train.py` | trénovanie a testovanie všetkých modelov (5 behov) → `runs/` |
| `src/analyze.py` | analýza datasetu, tabuľky, grafy, Grad-CAM, štatistické testy → `results/` |

## 1. Analýza datasetu
- 4998 úderov srdca, každý úder = **140 vzoriek**, bez chýbajúcich hodnôt a duplikátov.
- Triedy: **normálny úder 2919 (58,4 %)**, **anomália 2079 (41,6 %)** – mierne nevyvážené.
- Každý úder je už z-normalizovaný (priemer riadku ≈ 0, smerodajná odchýlka ≈ 1). Navyše sa aplikuje
  `StandardScaler` (po vzorkách) fitovaný len na trénovacích dátach.
- Normálne údery majú výrazný R-hrot okolo vzorky 100 a ďalší kmit okolo 130; anomálie majú plochší priebeh a
  hlboký pokles na konci úderu (obr. `dataset_overview.png`). V PCA projekcii sú triedy prevažne oddelené
  (`dataset_pca.png`).

![dataset](results/dataset_overview.png)

**Pozitívna trieda = anomália.** Senzitivita = podiel zachytených anomálií, špecificita = podiel správne
rozpoznaných normálnych úderov.

## 2. Metodika
- **5 trénovaní:** pre seed 1–5 sa vytvorí nové náhodné stratifikované rozdelenie
  **70 % train (3498) / 15 % val (750) / 15 % test (750)** a nová inicializácia. V rámci jedného behu majú všetky
  modely rovnaké rozdelenie, takže porovnania sú párové.
- **Dvojtriedne modely** sa učia na oboch triedach.
  - *SVM (RBF)* – C ∈ {0.1, 1, 10, 100}, γ ∈ {scale, 0.001, 0.01, 0.1}, výber podľa úspešnosti na validácii.
  - *MLP* – 140→128→64→2, BatchNorm, ReLU, dropout 0,3 (26 818 parametrov).
  - *1D-CNN* – 3 konvolučné bloky (32/64/128 filtrov, jadrá 7/5/3, BN, ReLU, max-pooling), global average
    pooling, dropout, výstup 2 triedy (35 970 parametrov).
  - *LSTM* – 2 vrstvy, 64 skrytých neurónov, úder ako postupnosť 140 krokov, klasifikácia z posledného stavu
    (50 562 parametrov).
  - Siete: Adam (lr 1e-3, weight decay 1e-4), dávka 64, cross-entropy, ReduceLROnPlateau, early stopping
    (trpezlivosť 20 epoch, max 200) s návratom k najlepším váham podľa validačnej straty.
- **Jednotriedne modely** sa učia **iba na normálnych úderoch** trénovacej množiny a vracajú skóre anomálie.
  - *Autoenkóder* – 140-64-32-**8**-32-64-140, strata MAE; skóre = chyba rekonštrukcie (22 868 parametrov).
  - *One-Class SVM* – ν ∈ {0.01, 0.05, 0.1, 0.2}, γ ∈ {scale, 0.001, 0.003, 0.01}.
  - *Isolation Forest* – 300 stromov, max_samples ∈ {64, 256, 512}, max_features ∈ {0.5, 1}.
  - Hyperparametre OCSVM a IF sa vyberajú podľa AUC na validácii.
  - **Prah** skóre: hlavný variant – maximalizácia Youdenovho indexu (senzitivita + špecificita − 1) na
    validačných dátach. Doplnkový „čisto jednotriedny“ variant – 95. percentil skóre normálnych validačných
    úderov (nepotrebuje žiadne anomálie).
- Vyhodnotenie na testovacích dátach: úspešnosť, presnosť, senzitivita (recall), špecificita, F1, ROC-AUC,
  kontingenčné tabuľky. Porovnanie modelov párovým t-testom (5 behov) a McNemarovým testom.

## 3. Výsledky (testovacie dáta, priemer ± σ z 5 behov, v %)

| Model | Úspešnosť | Presnosť | Senzitivita | Špecificita | F1 | AUC | Typ |
|---|---|---|---|---|---|---|---|
| SVM (RBF) | 99.09 ± 0.42 | 99.35 ± 0.60 | 98.46 ± 0.57 | 99.54 ± 0.43 | 98.91 ± 0.50 | 99.76 ± 0.24 | dvojtriedny |
| **MLP** | **99.17 ± 0.29** | 99.36 ± 0.60 | 98.65 ± 0.62 | 99.54 ± 0.43 | **99.00 ± 0.35** | 99.76 ± 0.27 | dvojtriedny |
| 1D-CNN | 99.12 ± 0.48 | 99.29 ± 0.53 | 98.59 ± 0.66 | 99.50 ± 0.38 | 98.94 ± 0.58 | 99.69 ± 0.29 | dvojtriedny |
| LSTM | 98.77 ± 0.22 | 99.35 ± 0.39 | 97.69 ± 0.48 | 99.54 ± 0.28 | 98.51 ± 0.27 | 99.74 ± 0.20 | dvojtriedny |
| Autoenkóder | 96.85 ± 0.88 | 94.76 ± 1.82 | 97.88 ± 1.29 | 96.12 ± 1.43 | 96.28 ± 1.01 | 98.45 ± 1.01 | jednotriedny |
| **One-Class SVM** | **97.57 ± 0.45** | 95.60 ± 0.70 | 98.72 ± 0.82 | 96.76 ± 0.55 | **97.13 ± 0.53** | 98.59 ± 0.39 | jednotriedny |
| Isolation Forest | 94.24 ± 0.37 | 89.49 ± 0.59 | 97.63 ± 1.29 | 91.83 ± 0.59 | 93.38 ± 0.47 | 94.90 ± 0.16 | jednotriedny |

![porovnanie](results/model_comparison.png)

Kontingenčné tabuľky (súčet cez 5 behov × 750 testovacích úderov); samostatné tabuľky pre beh 1 sú v
`results/cm_<model>.png`:

![kontingenčné tabuľky](results/confusion_matrices.png)

![ROC](results/roc_curves.png)

### Jednotriedne modely s prahom bez anomálií (95. percentil normálnych úderov)

| Model | Úspešnosť | Presnosť | Senzitivita | Špecificita | F1 |
|---|---|---|---|---|---|
| Autoenkóder | 96.45 ± 0.77 | 92.62 ± 1.63 | 99.42 ± 0.42 | 94.34 ± 1.36 | 95.89 ± 0.85 |
| One-Class SVM | 96.64 ± 0.56 | 92.94 ± 1.12 | 99.49 ± 0.29 | 94.61 ± 0.92 | 96.10 ± 0.63 |
| Isolation Forest | 83.68 ± 7.00 | 89.15 ± 2.32 | 68.78 ± 17.27 | 94.29 ± 0.36 | 76.81 ± 12.54 |

Autoenkóder a OCSVM fungujú aj bez znalosti anomálií takmer rovnako dobre (senzitivita > 99 %, za cenu nižšej
špecificity). Isolation Forest pri tomto prahu zlyháva – jeho skóre normálnych úderov a anomálií sa výrazne
prekrývajú (`oneclass_scores.png`).

### Priebeh učenia
MLP dosiahne minimum validačnej straty už okolo 6. epochy, 1D-CNN a LSTM okolo 27.–29. epochy. Autoenkóder sa
učí pomaly a vyčerpal limit 200 epoch (validačná strata stále mierne klesá). Chyba rekonštrukcie normálnych a
anomálnych úderov je takmer úplne oddelená.

![história](results/training_history.png)
![AE](results/ae_reconstruction.png)

### Vizualizácia rozhodovania (Grad-CAM, 1D-CNN)
Grad-CAM na poslednej konvolučnej vrstve ukazuje, že sieť sa pri rozhodovaní najviac pozerá na **začiatok úderu
(vzorky 0–15)** a na **koniec úderu (vzorky 120–139)**, menej na oblasť R-hrotu (vzorky 100–110), teda na oblasti, kde sa priemerný normálny a anomálny
úder najviac líšia (R-hrot / koncový pokles). Chybne klasifikované údery sú typicky atypické – veľmi zašumené,
s posunutým hrotom alebo s amplitúdou mimo bežného rozsahu (až 10σ). Niektoré z nich môžu byť aj chybne
označené v datasete.

![gradcam](results/gradcam_cnn1d.png)
![gradcam priemer](results/gradcam_mean.png)

## 4. Porovnanie najlepšieho dvojtriedneho a jednotriedneho modelu

| | MLP (dvojtriedny) | One-Class SVM (jednotriedny) | rozdiel | p (párový t-test) |
|---|---|---|---|---|
| Úspešnosť | 99.17 | 97.57 | +1.60 | 0.002 |
| Presnosť | 99.36 | 95.60 | +3.76 | < 0.001 |
| Senzitivita | 98.65 | 98.72 | −0.06 | 0.923 |
| Špecificita | 99.54 | 96.76 | +2.79 | < 0.001 |
| F1 | 99.00 | 97.13 | +1.87 | 0.002 |
| AUC | 99.76 | 98.59 | +1.17 | 0.005 |

McNemarov test na všetkých 3750 testovacích predikciách: len MLP správne 76×, len OCSVM správne 16×,
χ² = 37,8, p < 10⁻⁹.

![best](results/best_two_vs_one.png)

## 5. Záver
- Všetky **dvojtriedne modely** dosahujú úspešnosť ~99 %. Najlepší je **MLP (99,17 %)**, rozdiely medzi MLP,
  SVM a 1D-CNN však nie sú štatisticky významné (p > 0,6). LSTM je o ~0,4 % horšia (p ≈ 0,03–0,05) – má
  najnižšiu senzitivitu (97,7 %), keďže rozhoduje len z posledného stavu dlhej postupnosti.
  Pretože každý úder je zarovnaný a krátky (140 vzoriek), stačí aj jednoduchý MLP; konvolúcia ani rekurencia
  neprinášajú výhodu.
- Najlepší **jednotriedny model je One-Class SVM (97,57 %)**, tesne za ním autoenkóder (96,85 %, väčší rozptyl).
  Isolation Forest je najslabší (94,24 %, špecificita 91,8 %) – náhodné osové rezy na 140-rozmerných
  korelovaných dátach zachytávajú tvar úderu horšie.
- **Dvojtriedny MLP je štatisticky významne lepší** než OCSVM v úspešnosti, presnosti, špecificite, F1 aj AUC.
  **Senzitivita je rovnaká (~98,7 %)** – jednotriedny model zachytí anomálie rovnako dobre, ale robí viac
  falošných poplachov (3,2 % vs. 0,5 % normálnych úderov).
- Jednotriedne modely majú praktickú výhodu: na učenie potrebujú iba normálne údery a s prahom z percentilu
  normálnych dát dosahujú senzitivitu > 99 %. Sú teda vhodné tam, kde nie sú k dispozícii označené anomálie
  alebo sa môžu objaviť nové, v trénovaní nevidené typy anomálií.
