# FlyPrior v3 — Specyfikacja Architektury, Protokołu Eksperymentalnego, XAI i Planu Publikacji

**Status:** Zamknięta specyfikacja projektowa do implementacji i pilotów (`v3`)  
**Repozytorium bazowe:** [`/Users/barbaraklaudel/Projects/fly-route`](file:///Users/barbaraklaudel/Projects/fly-route) (pakiet `flyprior`)  
**Cel publikacyjny:** Pełny artykuł konferencyjny (9 stron + Appendix; docelowo NeurIPS / ICLR / ICML — główny tor ML / NeuroAI)

---

## 1. Kontekst, diagnoza wersji v2 i główna teza artykułu

### 1.1 Wnioski diagnostyczne z `flyprior` v1/v2 i eksperymentów eksploracyjnych
Poprzednia iteracja projektu ([SPEC.md](file:///Users/barbaraklaudel/Projects/fly-route/SPEC.md), [report_priors.md](file:///Users/barbaraklaudel/Projects/fly-route/docs/report_priors.md), [decisions.md](file:///Users/barbaraklaudel/Projects/fly-route/docs/decisions.md), [principle_c_round3.md](file:///Users/barbaraklaudel/Projects/fly-route/docs/principle_c_round3.md)) przetestowała trzy statystyki konektomu *Drosophila* w gęstych sieciach konwolucyjnych (88 przebiegów, 8 ziaren). Analiza wyników i kodu ujawniła, że zerowe/negatywne werdykty pierwszorzędowe nie wynikały ze słabości biologicznych zasad organizacji, lecz z **trzech systematycznych barier translacji konektomu na architekturę ML**:

1. **Podatek implementacyjny w budżecie FLOPsów:**
   - W [`PrincipleA`](file:///Users/barbaraklaudel/Projects/fly-route/flyprior/models/principle_a.py#L74-L305) wielokrotne przeliczanie bloku wejściowego i wyjściowego dla statycznego obrazu, wymuszenie 55% parametrów w ciężkich blokach `ConvBlock` $3\times 3$ na ścieżkach `lat`/`fb` (kosztem obcięcia szerokości kanałów z `72` do `48`) oraz umieszczenie bramki dzielącej [`SignGate`](file:///Users/barbaraklaudel/Projects/fly-route/flyprior/models/gates.py#L42-L73) *przed* `BatchNorm` zneutralizowały zysk z rekurencji. Po usunięciu części narzutów model rekurencyjny zrównał się z `A-ff` w FLOPsach (`76.40%` vs `76.54%`) i **pobił `A-ff` o `+1.55 pkt` przy równej liczbie parametrów** (`76.40%` vs `74.85%`).
   - W [`MultiRes`](file:///Users/barbaraklaudel/Projects/fly-route/flyprior/models/principle_b.py#L81-L187) gęsta wymiana *all-to-all* [`Exchange`](file:///Users/barbaraklaudel/Projects/fly-route/flyprior/models/principle_b.py#L31-L78) oparta na łańcuchach konwolucji `stride=2` $3\times 3$ pochłonęła **33% FLOPsów i 37% parametrów** (8.5× wolniejszy trening), a otwarcie wszystkich 4 rozdzielczości już w `stem` było sprzeczne z kolumnową budową laminy muchy. Wariant **`gradual`** w pilocie B2 pobił piramidę `B-null` o **`+1.3` do `+2.0 pkt`** na Tiny-ImageNet przy równoczesnym dopasowaniu parametrów i FLOPsów.
2. **Pułapki benchmarków i asymetrie odczytu:**
   - W **B** segmentacja `Oxford-IIIT Pet` w rozdzielczości $64\times 64$ sprowadzała się do jednej dużej centralnej plamy bez drobnych obiektów, a głowica `SegHead` była asymetryczna (`seg_all=False` czytało tylko 12 kanałów $64\times 64$ w `B-fly` vs upsamplowane $8\times 8$ w `B-null`).
   - W **C** pełny zbiór `EuroSAT` (27k obrazów, 10 jednorodnych klas) miał **sufit `99.1%`** dla każdego modelu, a wycinanie pasm na jednorodnych łatkach premiowało wyłącznie liniową redundancję po globalnym uśrednieniu przestrzennym ([`LateFusion`](file:///Users/barbaraklaudel/Projects/fly-route/flyprior/models/principle_c.py#L120-L155)). Jednocześnie **`C-fly` już w v2 pobiło wszystkie kontrole o `+2.3` do `+9.6 pkt` na przesunięciach jasności i kontrastu** (`86.97%` vs `84.81%` `C-dense-late`, `81.80%` `C-null`, `77.38%` `C-dense-early`).
3. **Confoundy w protokole porównawczym:**
   - Strojenie `learning rate` wyłącznie na ramieniu `-fly` i kopiowanie go do odmiennych architektonicznie kontroli; 7-krotna rozbieżność liczby parametrów w `B-shuffle`; raportowanie spadku `clean - corrupted` zamiast bezwzględnej trafności na korupcjach.

### 1.2 Synteza teoretyczna pięciu prac źródłowych
Projekt `FlyPrior v3` łączy pięć filarów literatury:
- **[Hoeller et al. (2026, *Cell*)](file:///Users/barbaraklaudel/Library/Mobile%20Documents/iCloud~md~obsidian/Documents/Basia/PDF/Hoeller%20et%20al.%20-%202026%20-%20The%20organization%20of%20visual%20pathways%20in%20the%20Drosophila%20brain.pdf):** Pokazuje, że globalny budżet `45% FF / 43% Lat / 12% FB` rozpada się na trzy strefy funkcjonalne: neurony wejściowe (*Visual Inputs* R1–R8, L1–L3) są w **97% feedforward**, rekurencja boczna i **69% hamujący feedback** skupiają się w środkowym rdzeniu interneuronów (*VINs/VCNs*), a neurony projekcyjne (*VPNs*) prowadzą wyjściowy odczyt feedforward do mózgu centralnego. Formułuje też zasadę obfitości ($r=-0.36$ między liczebnością a rozmiarem pola recepcyjnego vs $r=+0.30$ z warstwą), zawężanie kodów kreskowych kanałów ($4.1 \to 3.2$) oraz hipotezę wyostrzania pól recepcyjnych przez hamowanie (tłumaczącą, dlaczego bezznakowe `ARF` przeszacowują fizjologiczne pola w mózgu centralnym).
- **[Duggal et al. (2026, *Latent Lattice Language Models*)](file:///Users/barbaraklaudel/Library/Mobile%20Documents/iCloud~md~obsidian/Documents/Basia/PDF/Duggal%20et%20al.%20-%202026%20-%20Latent%20Lattice%20Language%20Models.pdf):** Dostarcza czystego wzorca inżynieryjnego dla rekurencyjnego rdzenia: podział `E / L / D` (*Early forward-only / Lattice recurrent core / Late forward-only*), lekki poziomy stan towarzyszący $r^\ell_t$ aktualizowany bramkowanym równaniem aficznym, re-iniekcja wejścia (`inj`), sprzężenie zwrotne góra→dół (`J3` *Jacobi Refiner*), modulacja po normalizacji z zerową inicjalizacją, losowana liczba kroków w treningu oraz bezstanowa kontrola `Stateless Modulation` i miary rangi efektywnej $r_{\text{ent}}, r_{\text{stable}}$.
- **[Berg et al. (2026, *Cell*)](file:///Users/barbaraklaudel/Library/Mobile%20Documents/iCloud~md~obsidian/Documents/Basia/PDF/Berg%20et%20al.%20-%202026%20-%20Sexual%20dimorphism%20in%20the%20complete%20Drosophila%20male%20central%20nervous%20system%20connectome.pdf):** Wykazuje 99.7% izomorfizm peryferii sensorycznych przy skupieniu selektywnego routingu (*switchboard motifs*) w wąskich gardłach warstw pośrednich/późnych (warstwy 4–4.5), wprowadzając analizę pojemności `max-flow`.
- **[Lappalainen et al. (2024, *Nature*, `flyvis`)](file:///Users/barbaraklaudel/Library/Mobile%20Documents/iCloud~md~obsidian/Documents/Basia/PDF/Lappalainen%20et%20al.%20-%202024%20-%20Connectome-constrained%20networks%20predict%20neural%20activity%20across%20the%20fly%20visual%20system.pdf):** Dowodzi, że topologia konektomu ogranicza mechanizmy obliczeniowe wyłącznie w połączeniu z rzadkością i ekologicznie dopasowanym wymogiem zadaniowym; dostarcza metodologii klastrowania populacyjnego UMAP przez ziarna i sond fizjologicznych (`FRI`, krzywe kontrastu).
- **[Tschopp et al. (2018, *Hexagonal Lattice CNN*)](file:///Users/barbaraklaudel/Library/Mobile%20Documents/iCloud~md~obsidian/Documents/Basia/PDF/Tschopp%20et%20al.%20-%202018%20-%20A%20Connectome%20Based%20Hexagonal%20Lattice%20Convolutional%20Network%20Model%20of%20the%20Drosophila%20Visual%20System.pdf):** Wprowadza paradygmat wirtualnej elektrofizjologii na wytrenowanych sieciach: ruchome i statyczne paski w wielu kierunkach do wyznaczania wektorowych indeksów `DSI` i dwupłatowego `OSI` z hamowaniem ortogonalnym, dekompozycję przebiegów czasowych $R(t)$ na składowe wzbudzające i hamujące, korelację wag `init vs trained` oraz warstwowe schematy obwodu kolorowane funkcją.

### 1.3 Nadrzędna teza pełnego artykułu
> **Teza główna:** Makro-zasady okablowania całego układu wzrokowego *Drosophila* nie służą do maksymalizacji trafności czystej klasyfikacji na jednorodnych obrazach statycznych kosztem nieograniczonych parametrów, lecz kodują **trzy ortogonalne, ekologiczne priory Pareto** wzdłuż osi **czasu/iteracji (Zasada A)**, **skali przestrzennej (Zasada B)** oraz **kanałów spektralnych (Zasada C)**. Po wyeliminowaniu artefaktów naiwnej gęstej implementacji każda z trzech zasad wykazuje statystycznie istotną przewagę w swoim docelowym reżimie obliczeniowym i ujawnia w testach przyczynowych mechanizmy zgodne z neurofizjologią muchy.

---

## 2. Specyfikacja architektur trzech podejść (`FlyPrior v3`)

```mermaid
flowchart LR
    subgraph PA["Zasada A: Fly-Lattice (E / L / D)"]
        direction LR
        X["Wejście x lub x_t"] --> E["E: Early Input (100% FF, 97% u muchy)"]
        E -->|"inj (re-iniekcja)"| L["L: Recurrent Lattice Core (t = 1..T, Lat:FB = 43:12, 69% inh. FB)"]
        L -->|"r_t (stan boczny) + J3 (feedback)"| L
        L --> D["D: Late Readout (100% FF -> Head)"]
    end
```

### 2.1 Podejście A: `FlyLatticeA` (Podział `E / L / D` + stan towarzyszący Lattice + struktura znaku muchy)

#### Struktura blokowa `E / L / D`:
1. **Blok wejściowy `E` (*Early, forward-only*):**
   - `stem` ($3\times 3$ conv + Norm + ReLU) + `Stage 1` ($B_E$ bloków rezydualnych na pełnej rozdzielczości $H \times W$, szerokość $w_1$).
   - W trybie statycznym (**A1**) liczony **dokładnie raz** przed pętlą po $t$: $e = E(x)$.
   - W trybie sekwencyjnym/sakadowym (**A2**) liczony raz na klatkę/sakadę $t$: $e_t = E(x_t)$.
2. **Blok środkowy `L` (*Latent Lattice Core*, odwijany przez $t = 1 \dots T$):**
   - Składa się z $K$ warstw rekurencyjnych (domyślnie 2 etapy rozdzielczości: `L1` na $H/2 \times W/2$ o szerokości $w_2$ oraz `L2` na $H/4 \times W/4$ o szerokości $w_3$, po 1–2 bloki na etap).
   - **Re-iniekcja wejścia (`inj` z Lattice):** warstwa wejściowa rdzenia `L1` w każdym kroku $t$ otrzymuje czysty napęd pionowy z `E` ($u^{(1)}_t = \text{FF}_1(e_t)$), co zapobiega dryfowaniu reprezentacji przy wielu iteracjach.
   - **Lekki poziomy stan towarzyszący (*Companion Lateral State* $r^\ell_t$):**
     Dla każdej warstwy $\ell \in \{1 \dots K\}$ stan poziomy ma wymiar $d_{\text{lat},\ell} = \text{round}(\alpha_{\text{lat}} w_\ell)$ i lokalny operator kolumnowy (*depthwise* $3\times 3$ + *pointwise* $1\times 1$):
     $$c^\ell_t = \phi\big(W^{\ell}_{\text{pw}} \, \text{DWConv}_{3\times 3}(h^\ell_{t-1})\big), \qquad g^\ell_t = \sigma\big(W^\ell_g [h^\ell_{t-1}, c^\ell_t] + b^\ell_g\big)$$
     $$r^\ell_t = g^\ell_t \odot r^\ell_{t-1} + (1 - g^\ell_t) \odot c^\ell_t \quad (\text{dla } t=1:\; r^\ell_0 = 0)$$
     Wektor bramek $g^\ell_t \in (0,1)^{d_{\text{lat},\ell}}$ pełni rolę wyuczonych stałych czasowych $\tau_i$ poszczególnych typów komórek ([Lappalainen et al., 2024](file:///Users/barbaraklaudel/Library/Mobile%20Documents/iCloud~md~obsidian/Documents/Basia/PDF/Lappalainen%20et%20al.%20-%202024%20-%20Connectome-constrained%20networks%20predict%20neural%20activity%20across%20the%20fly%20visual%20system.pdf)).
   - **Sprzężenie zwrotne góra→dół (`J3` *Jacobi Refiner*):**
     Niższe warstwy rdzenia $\ell < K$ w kroku $t > 1$ otrzymują zrzutowany i przeskalowany przestrzennie stan z warstwy wyższej $h^{\ell+1}_{t-1}$ (oraz z szczytu rdzenia $h^K_{t-1}$) przez wąskie gardło feedbacku o randze $d_{\text{fb},\ell}$:
     $$f^\ell_t = \text{Upsample}\big(\phi(W^\ell_{\text{fb}} h^{\ell+1}_{t-1})\big)$$
   - **Proporcja strumieni muchy `45 / 43 / 12` wewnątrz `L`:**
     Stosunek rangi strumienia bocznego do zwrotnego jest zamrożony na proporcji konektomu muchy **`Lat : FB = 43 : 12 ≈ 3.58 : 1`** ($d_{\text{fb},\ell} = \text{round}(\frac{12}{43} d_{\text{lat},\ell})$), przy braku odcinania kanałów z pionowego strumienia FF ($\rho = 0$). Po treningu mierzony jest również wynikowy udział przepływu synaptycznego `inprop` i norm Jakobianu w całym modelu `E + L + D`.
   - **Modulacja ze znakiem muchy PO normalizacji z inicjalizacją zerową:**
     Niech $\tilde{h}^\ell_t = \text{Norm}^\ell_t(u^\ell_t)$ oznacza znormalizowany napęd pionowy w kroku $t$ (`StepBatchNorm` lub `GroupNorm`). Sygnał boczny $z^{\text{lat}} = P^\ell_{\text{lat}} r^\ell_t$ oraz zwrotny $z^{\text{fb}} = P^\ell_{\text{fb}} f^\ell_t$ mają **wagi wyjściowe $P^\ell_{\text{lat}}, P^\ell_{\text{fb}}$ inicjalizowane zerami**, dzięki czemu w $t=1$ oraz w kroku 0 optymalizacji model jest matematycznie identyczny z siecią feedforward.
     Kanały warstwy $\ell$ mają przypisane stałe maski znaku zgodne z konektomem (**FB: 69% hamujących [połowa dzielących, połowa subtraktywnych], 31% wzbudzających; Lat: 50% hamujących, 50% wzbudzających**):
     - kanały wzbudzające (`ADD`): $y_c = \tilde{h}_c \cdot (1 + \tanh(z_c)) + \beta_c z_c$,
     - kanały hamujące subtraktywne (`SUB`): $y_c = \tilde{h}_c - \text{softplus}(z_c - b_0)$,
     - kanały hamujące dzielące (`DIV`): $y_c = \tilde{h}_c \,/\, (1 + \text{softplus}(z_c - b_0))$, gdzie $b_0 = 3.0$ zapewnia startowe wzmocnienie bliskie $1.0$, a całość przechodzi przez aktywację $\text{ReLU}(y)$ i połączenie rezydualne bloku.
3. **Blok wyjściowy `D` (*Late, forward-only readout*):**
   - `Stage 4` ($B_D$ bloków rezydualnych na najniższej rozdzielczości $H/8 \times W/8$, szerokość $w_4$) + global average pooling + `ClassifierHead`. Wykonywany **raz** na wyjściu rdzenia $h^K_T$.
4. **Trening *Anytime* z losowaną liczbą kroków:**
   - W treningu (dla A1) losujemy liczbę iteracji na batch $T_{\text{batch}} \sim \text{Uniform}\{1, \dots, T_{\max}\}$ ($T_{\max}=4$) z małą wagą pomocniczej straty na krokach pośrednich ($\mathcal{L} = 0.7 \mathcal{L}_{T_{\text{batch}}} + 0.3 \frac{1}{T_{\text{batch}}-1}\sum_{t<T_{\text{batch}}} \mathcal{L}_t$). Zapewnia to wysoką jakość pojedynczego modelu dla każdego $t \in \{1, 2, 3, 4\}$ i całkowitą odporność na wyłączenie feedbacku (`fb_off`).

---

### 2.2 Podejście B: `GradualMultiResB` (Stopniowe wyłanianie rozdzielczości + prawo obfitości)

1. **Stopniowe otwieranie skal (`gradual=True`):**
   - `stem` działa wyłącznie kolumnowo na pełnej rozdzielczości $g=0$ ($1\times$, jak lamina muchy).
   - **Stage 1:** utrzymuje grupy $g \in \{0, 1\}$ ($1\times, 1/2\times$).
   - **Stage 2:** otwiera grupę $g = 2$ ($1/4\times$) z najniższej dotychczasowej grupy.
   - **Stage 3:** otwiera grupę $g = 3$ ($1/8\times$).
2. **Prawo obfitości (*Abundance Law*):**
   - Szerokości kanałów w grupach $g = 0, 1, 2, 3$ wynoszą $C_g = \text{round}(C_0 \cdot r^g)$ z $r = 2.0$ (główny wariant pre-rejestrowany; liczebność jednostek $N_g = C_g \cdot (H/2^g)(W/2^g) = N_0 \cdot (r/4)^g = N_0 / 2^g$ maleje dokładnie o połowę z każdym spadkiem rozdzielczości; $r=2.5$ jako lekka ablacja czułości).
3. **Lekka biologiczna wymiana międzyskalowa (`pool_down=True`, `neighbours=True`):**
   - Ścieżka z wyższej do niższej rozdzielczości: `AvgPool2d(2)` + `Conv1x1` + `BatchNorm` (bezpośredni odpowiednik sumowania wielu kolumn przez dendryty neuronów szerokopolowych muchy, eliminujący 33% narzut FLOPsów łańcuchów `stride=2` $3\times 3$).
   - Ścieżka z niższej do wyższej rozdzielczości: `Conv1x1` + `BatchNorm` + `BilinearUpsample(2)`.
   - Wymiana zachodzi między sąsiednimi oktawami $|i - j| \le 1$ po każdym bloku oraz przez jedną końcową fuzję wieloskalową na wyjściu Stage 3.
4. **Symetryczna głowica wieloskalowa (`seg_all=True` dla WSZYSTKICH ramion w B):**
   - Zarówno `B-fly`, jak i wszystkie kontrole (`B-pyramid`, `B-uniform`, `B-anti-fly`) przekazują cechy ze wszystkich 4 rozdzielczości $(1, 1/2, 1/4, 1/8)$ przez ujednolicone rzutowanie FPN-$1\times 1$ (do wspólnego wymiaru $D_{\text{head}}$) i konkatenację na rozdzielczości $1\times$ przed dwuwarstwową głowicą segmentacyjną `SegHead`. Wyklucza to jakikolwiek confound głowicy.

---

### 2.3 Podejście C: `SwitchboardC` (Czyste ścieżki + bramkowana opponencja retinotopowa + wąskie gardło Stage 3)

1. **Fizyczne grupy spektralne Sentinel-2:**
   - 5 grup wejściowych: `visible` (`B02, B03, B04`), `red_edge` (`B05, B06, B07`), `nir` (`B08, B8A`), `swir` (`B11, B12`), `coastal_atmos` (`B01, B09, B10` w 13-pasmowym `m-eurosat` lub `B01, B09` w 12-pasmowym `m-bigearthnet`).
2. **Stage 1 — Czyste wieże peryferyjne (izomorficzne peryferia z [Berg et al., 2026](file:///Users/barbaraklaudel/Library/Mobile%20Documents/iCloud~md~obsidian/Documents/Basia/PDF/Berg%20et%20al.%20-%202026%20-%20Sexual%20dimorphism%20in%20the%20complete%20Drosophila%20male%20central%20nervous%20system%20connectome.pdf)):**
   - 5 całkowicie rozłącznych wież konwolucyjnych na pełnej rozdzielczości $H \times W$.
   - Grupa `visible` rozdziela się na wyjściu Stage 1 (odpowiednik fotoreceptorów R1–R6 rozchodzących się na `L1, L2, L3` za pierwszą synapsą w [Hoeller et al., 2026](file:///Users/barbaraklaudel/Library/Mobile%20Documents/iCloud~md~obsidian/Documents/Basia/PDF/Hoeller%20et%20al.%20-%202026%20-%20The%20organization%20of%20visual%20pathways%20in%20the%20Drosophila%20brain.pdf)): dwie czyste gałęzie prywatne z operatorami bezparametrowymi (`lowpass` dla luminancji `L3` oraz lokalny znormalizowany `contrast` dla `L2`) oraz gałąź współdzieloną wchodzącą do mieszania. Druga czysta ścieżka sensorowa to `swir` (odpowiednik wyspecjalizowanego kanału `R7d`).
3. **Stage 2 — Retinotopowa bramkowana opponencja międzykanałowa (zamiast sztywnej konkatenacji):**
   - Czyste ścieżki (`visible-lowpass`, `visible-contrast`, `swir`) biegną całkowicie bez mieszania aż do głowicy.
   - Wieże mieszane łączą pary pozostałych grup $(i, j)$ na poziomie piksela $(x, y)$ **przed jakimkolwiek globalnym poolingiem**, używając **bramkowanego modułu rezydualno-opponencyjnego**:
     $$m_{ij} = \text{GroupNorm}\big(W_{\text{opp}} [s_i, s_j, s_i - s_j]\big), \qquad h^{\text{in}}_{ij} = \text{Proj}(s_i + s_j) + \gamma_{ij} \odot \tanh(m_{ij})$$
     gdzie $\gamma_{ij}$ startuje od małej wartości ($0.1$). Dzięki temu wieża uczy się lokalnych relacji i różnic spektralnych (jak NDVI / NDWI na poziomie kolumny $(x,y)$), a gdy jedno z pasm zostanie wyzerowane podczas awarii sensora, strumień bazowy nie zapada się przez przesunięcie statystyk `BatchNorm`.
4. **Stage 3 — Znormalizowany *Switchboard Bottleneck* (warstwy 4–4.5 z [Berg et al., 2026](file:///Users/barbaraklaudel/Library/Mobile%20Documents/iCloud~md~obsidian/Documents/Basia/PDF/Berg%20et%20al.%20-%202026%20-%20Sexual%20dimorphism%20in%20the%20complete%20Drosophila%20male%20central%20nervous%20system%20connectome.pdf)):**
   - Wyłącznie wieże mieszane wymieniają skompaktowany komunikat przestrzenny o szerokości `BOTTLENECK = 4` kanałów z normalizacją `GroupNorm`/`BatchNorm` wiadomości i wyuczoną bramką odbiorczą $\sigma(\text{Linear}(\text{GAP}(h_k)))$, podczas gdy czyste ścieżki zachowują 100% niezależności aż do liniowego odczytu końcowego.

---

## 3. Zbiory danych, reżimy zadaniowe i metryki główne

| Zasada | Eksperyment / Zbiór | Rozdzielczość i splity | Główne metryki ewaluacyjne | Dlaczego rozstrzyga hipotezę (brak sufitu / podwójna dysocjacja) |
| :--- | :--- | :--- | :--- | :--- |
| **A (Tryb A1: Statyczny)** | `CIFAR-100` + `CIFAR-100-C` + `CIFAR-100-Occluded` | $32\times 32$; 45k train / 5k val / 10k test; 15 korupcji (sev 1–5, główne: sev 3 i średnia 1–5) + przesłonięcia (20–40% kadru) | Clean Top-1, **bezwzględny `mCA` (Corrupted Top-1)** + rozbicie na 4 rodziny (*Noise, Blur, Weather, Digital*), Occluded Top-1, krzywa *anytime* $t=1..4$ | Oddziela czystą pojemność od iteracyjnego odszumiania i tłumienia przeszkód przez 69% hamujący feedback. |
| **A (Tryb A2: Sekwencyjny)** | `Saccadic & Dynamic-Clutter Tiny-ImageNet` (oraz `CIFAR-100`) | $T=4$ (oraz test uogólnienia na $T=6$) kroków $32\times 32$ / $48\times 48$: (a) sakady po obrazie $64\times 64$, (b) obiekt na tle ruchomego szumu/okluzji | Top-1 w funkcji liczby sakad/klatek $t=1..T$, zysk integracji $\Delta_{T-1} = \text{Acc}(T) - \text{Acc}(1)$ | Wejście zmienia się w każdym kroku $t$: uśrednianie bezstanowych przebiegów `A-ff` i `A-stateless-mod` nie potrafi odfiltrować dynamicznego tła między klatkami. |
| **B (Wieloskalowość)** | **B1:** `Tiny-ImageNet` <br>**B2:** `Cityscapes` (*fallback bez logowania: `ADE20K`*) | **B1:** $64\times 64$ (100k/10k/10k) + test `Scale-Shift` ($0.5\times..1.5\times$)<br>**B2:** wycinki $128\times 256$ (downsampling $\times 4$ zachowujący cienkie obiekty; 2975 train / 500 val) | **B1:** Top-1 + średnia Top-1 po skalach<br>**B2:** ogólne `mIoU`, **`Boundary IoU`** (pas 2–3 px), **`mIoU_thin`** (`pole, traffic light, sign, person, rider, bicycle`) vs **`mIoU_large`** (`road, building, sky, vegetation, car`) | W jednej scenie współistnieją 2-pikselowe słupki i wielkie płaszczyzny. `B-pyramid` gubi `mIoU_thin` i `Boundary IoU`; `B-anti-fly` gubi `mIoU_large`; `B-fly` dominuje front Pareto. |
| **C (Kanały spektralne)** | Pakiet **`GEO-Bench`** (HF Datasets):<br>**C1:** `m-eurosat` (13 pasm)<br>**C2:** `m-bigearthnet` (12 pasm, multi-label) | **C1:** krzywa próbkowa `500` / `2,000` / `full` ($64\times 64$)<br>**C2:** standardowy split `GEO-Bench` ~20k ($120\times 120 \to 64\times 64$, 43/19 klas pokrycia terenu) | **C1:** Clean Top-1 (na 2k brak sufitu!), **Photometric-Shift Top-1** (jasność, kontrast, mgła), **Band-Dropout Top-1** (1 i 2 grupy)<br>**C2:** wieloetykietowe **`mAP` (macro/micro)** + Photometric `mAP` + Band-Dropout `mAP` | Na wieloetykietowym `m-bigearthnet` `C-dense-late` przegrywa `mAP`, bo globalny pooling przed fuzją niszczy lokalną korespondencję pikseli $(x,y)$ między pasmami; `C-dense-early` rozsypuje się na fotometrii i `band dropout`. `C-fly` wygrywa oba naraz. |

---

## 4. Hipotezy badawcze, macierz Controls i rygor statystyczny

### 4.1 Zestaw ramion eksperymentalnych i Controls (eliminacja confoundów z v2)

#### Zasada A (`FlyLatticeA`, $T=4$):
1. **`A-fly` (`FlyLatticeA`):** podział `E / L / D`, `Lat:FB = 43:12`, maska znaku `69% inh. FB (34.5% DIV, 34.5% SUB) + 50% inh. Lat`, modulacja post-norm z inicjalizacją zerową.
2. **`A-ff-flops` (`PlainNet / ResNet` dopasowany w FLOPsach):** czysty model feedforward o poszerzonej liczbie kanałów tak, by koszt 1 przejścia równał się 4-krokowemu `A-fly` ($\pm 2\%$ FLOPs).
3. **`A-ff-params` (dopasowany w liczbie parametrów):** ten sam szkielet `E + L + D` uruchamiany dla $T=1$ bez parametrów rekurencyjnych (lub z dopasowaną szerokością $\pm 2\%$ Params).
4. **`A-stateless-mod` (kontrola z [Duggal et al., 2026](file:///Users/barbaraklaudel/Library/Mobile%20Documents/iCloud~md~obsidian/Documents/Basia/PDF/Duggal%20et%20al.%20-%202026%20-%20Latent%20Lattice%20Language%20Models.pdf), Fig. 10):** ten sam podział `E / L / D`, te same bramki ze znakiem muchy i ta sama liczba parametrów/FLOPsów, ale $r^\ell_t$ liczone wyłącznie z bieżącego napędu bez pamięci z $t-1$ i bez sprzężenia z wyższej warstwy. Izoluje czysty wkład dynamiki rekurencyjnej od samej nieliniowości bramek dzielących/FiLM.
5. **`A-null-sign` (kontrola znaku i proporcji):** identyczna architektura `FlyLatticeA`, lecz z odwróconą/losową strukturą znaku (np. `69% wzbudzający FB` lub losowa permutacja `Lat:FB = 12:43`).
6. **`A-free` (nieograniczona rekurencja):** te same strumienie `Lat` i `FB` z swobodnym znakiem uczonym gradientowo (do badania spontanicznej konwergencji znaków i udziałów).

#### Zasada B (`GradualMultiResB`, wszystkie ramiona z `seg_all=True` i dopasowaniem *zarówno* Params, jak i FLOPs w granicach $\pm 5\%$):
1. **`B-fly`:** stopniowe otwieranie skal (`gradual=True`) z wektorem kanałów $[C, 2C, 4C, 8C]$ ($N_g$ maleje o $1/2$ na oktawę).
2. **`B-pyramid`:** klasyczna piramida jednomodowa $1 \to 1/2 \to 1/4 \to 1/8$ z odczytem wieloskalowym FPN/`seg_all=True`.
3. **`B-uniform`:** ta sama stopniowa architektura wielorozdzielcza ze stałą szerokością kanałów $[C_u, C_u, C_u, C_u]$ ($N_g$ spada jak $1/4$ na oktawę).
4. **`B-anti-fly`:** odwrócona alokacja szerokości $[8C_a, 4C_a, 2C_a, C_a]$ (najwięcej kanałów na pełnej rozdzielczości, najmniej na najniższej; dopasowanie obu budżetów przez parę `(C_a, group_blocks)` zamiast 7-krotnego spadku parametrów z v2).

#### Zasada C (`SwitchboardC`, dopasowanie Params i FLOPs $\pm 5\%$):
1. **`C-fly`:** 5 czystych wież w Stage 1, chronione czyste ścieżki (`visible-lowpass`, `visible-contrast`, `swir`), bramkowana opponencja w Stage 2 i 4-kanałowy *switchboard* w Stage 3.
2. **`C-dense-early`:** pojedyncza piramida mieszająca wszystkie pasma od pierwszej warstwy $3\times 3$.
3. **`C-dense-late` ([`LateFusion`](file:///Users/barbaraklaudel/Projects/fly-route/flyprior/models/principle_c.py#L120-L155)):** 5 całkowicie niezależnych wież łączonych dopiero w liniowej głowicy po globalnym poolingu przestrzennym.
4. **`C-null`:** identyczna topologia rzadkiego grafu i liczba czystych ścieżek co `C-fly`, lecz z losowym przypisaniem grup pasm (odrzucającym parę fizyczną `C-fly`).
- *Czynnik ortogonalny na `m-eurosat` (2k):* trening bez dropoutu pasm vs trening z losowym `band-group dropout` ($p=0.2$), aby oddzielić czysty prior architektoniczny od regularyzacji danych.

### 4.2 Hipotezy pierwszorzędowe (`hypotheses_v3.yaml`)
- **H-A1a (Param-efficiency & Clean Parity):** `A-fly` przewyższa `A-ff-params` na czystym CIFAR-100 i dorównuje `A-ff-flops` w granicach marginesu równoważności (`±0.75 pkt`).
- **H-A1b (Corruption & Occlusion Pareto):** `A-fly` osiąga wyższą **bezwzględną trafność** na `CIFAR-100-C` (szczególnie w rodzinach *Blur/Noise*) i `CIFAR-100-Occluded` niż `A-ff-flops`, `A-stateless-mod` oraz `A-null-sign`.
- **H-A1c (Saccadic Integration):** W trybie **A2** `A-fly` osiąga wyższe `Acc(T=4)` oraz większy przyrost wielokrokowy $\Delta_{4-1}$ niż uśrednianie po klatkach w `A-ff-flops` i `A-stateless-mod`.
- **H-B1 (Multi-Scale Dense Pareto):** Na `Cityscapes` `B-fly` przewyższa `B-pyramid` w `Boundary IoU` oraz `mIoU_thin` bez utraty `mIoU_large` (wygrywając ogólne `mIoU`), a jednocześnie przewyższa `B-anti-fly` i `B-uniform` w `mIoU_large` oraz na `Tiny-ImageNet` (+ `Scale-Shift`).
- **H-C1 (Spectral Double Dissociation):** `C-fly` przewyższa `C-dense-late` w `mAP` na wieloetykietowym `m-bigearthnet` (oraz na low-data `m-eurosat` 500/2k), a jednocześnie przewyższa `C-dense-early` i `C-null` w bezwzględnej trafności przy przesunięciach fotometrycznych jasności/kontrastu oraz przy `band-group dropout`.

### 4.3 Zasady higieny eksperymentalnej i statystycznej
> [!IMPORTANT]
> **Rozdzielenie fazy pilotowej od potwierdzającej:** Wszystkie poszukiwania architektoniczne, weryfikacja budżetów i dobór `learning rate` odbywają się **wyłącznie na ziarnach pilotowych `100, 101` na zbiorze walidacyjnym**. Ziarna potwierdzające `0..7` oraz zbiory testowe są odblokowywane dopiero po zamrożeniu `hypotheses_v3.yaml` z podpisem SHA-256.

1. **Uczciwy dobór `learning rate` per ramię:** Dla każdego ramienia (a nie wyłącznie dla `-fly`!) wykonywany jest identyczny 3-punktowy przegląd LR (np. $\{0.05, 0.1, 0.2\}$ dla SGD lub $\{5\text{e-}4, 1\text{e-}3, 2\text{e-}3\}$ dla AdamW) na ziarnach `100, 101`, wybierający medianę walidacyjną.
2. **Estymacja i kontrola błędu I rodzaju:** Sparowany po ziarnach bootstrap różnic (`10,000` losowań, `95% BCa/percentile CI`), empiryczne `MDD` przy mocy 80% oraz **korekta Holma-Bonferroniego** wewnątrz każdej z trzech rodzin testów pierwszorzędowych (A, B, C).
3. **Zakaz ukrytych metryk względnych:** Każda tabela odporności raportuje **wynik bezwzględny na danych zaburzonych** obok wyniku na danych czystych oraz pełny wektor kosztów `(Params, Unrolled FLOPs, Peak VRAM, s/epoch)`.

---

## 5. Pakiet XAI i Wirtualnej Neurofizjologii (`flyprior/probes/`)

Po zakończeniu treningu każdego checkpointu (`best.pt`) automatycznie uruchamiany jest deterministyczny skrypt sond (`< 10 s` na run), łączący metody z [Tschopp et al. (2018)](file:///Users/barbaraklaudel/Library/Mobile%20Documents/iCloud~md~obsidian/Documents/Basia/PDF/Tschopp%20et%20al.%20-%202018%20-%20A%20Connectome%20Based%20Hexagonal%20Lattice%20Convolutional%20Network%20Model%20of%20the%20Drosophila%20Visual%20System.pdf), [Hoeller et al. (2026)](file:///Users/barbaraklaudel/Library/Mobile%20Documents/iCloud~md~obsidian/Documents/Basia/PDF/Hoeller%20et%20al.%20-%202026%20-%20The%20organization%20of%20visual%20pathways%20in%20the%20Drosophila%20brain.pdf), [Berg et al. (2026)](file:///Users/barbaraklaudel/Library/Mobile%20Documents/iCloud~md~obsidian/Documents/Basia/PDF/Berg%20et%20al.%20-%202026%20-%20Sexual%20dimorphism%20in%20the%20complete%20Drosophila%20male%20central%20nervous%20system%20connectome.pdf), [Lappalainen et al. (2024)](file:///Users/barbaraklaudel/Library/Mobile%20Documents/iCloud~md~obsidian/Documents/Basia/PDF/Lappalainen%20et%20al.%20-%202024%20-%20Connectome-constrained%20networks%20predict%20neural%20activity%20across%20the%20fly%20visual%20system.pdf) oraz [Duggal et al. (2026)](file:///Users/barbaraklaudel/Library/Mobile%20Documents/iCloud~md~obsidian/Documents/Basia/PDF/Duggal%20et%20al.%20-%202026%20-%20Latent%20Lattice%20Language%20Models.pdf):

1. **Sondy ruchomych i obracanych pasków (Tschopp Fig. 8–9 — `DSI` & `OSI` Polar Roses):**
   - Syntetyczne jasne (`ON`) i ciemne (`OFF`) paski w **24 kierunkach** ($0^\circ, 15^\circ, \dots, 345^\circ$) przy dwóch prędkościach: szybkiej ($\approx 1$ kolumna/krok dla `DSI` w A2) oraz quasi-statycznej ($\approx 0.1$ kolumny/krok + bodziec z paskiem ortogonalnym na otoczeniu dla dwupłatowego `OSI` i hamowania *center-surround* w A1, B, C).
   - Wyliczany bezszumowy indeks wektorowy Mazurka:
     $$\text{DSI} = \frac{\sqrt{\big(\sum_k \cos\theta_k R_k\big)^2 + \big(\sum_k \sin\theta_k R_k\big)^2}}{\sum_k R_k}, \qquad \text{OSI} = \frac{\sqrt{\big(\sum_k \cos(2\theta_k) R_k\big)^2 + \big(\sum_k \sin(2\theta_k) R_k\big)^2}}{\sum_k R_k}$$
   - Mierzona powtarzalność rozkładu `DSI`/`OSI` między 8 ziarnami (`fly` vs `null` vs `free`).
2. **Przyczynowy test hipotezy Hoellera o wyostrzaniu pól recepcyjnych przez hamujący feedback (`ERF(t)` + ablacje znaku):**
   - Zapis map 2D gradientowego pola recepcyjnego **ze znakiem** ($\partial y / \partial x$, centralne okno $33\times 33$ px pokazujące pobudzające centrum i hamujące otoczenie, jak w Tschopp Fig. 6) zarówno dla wag początkowych odtworzonych z ziarna (`init`), jak i po treningu (`trained`), w krokach $t = 1, 2, 3, 4$.
   - Interwencja przyczynowa w `A-fly`: selektywne wyzerowanie w teście wyłącznie 69% kanałów hamujących vs 31% wzbudzających i pomiar stosunku promienia $\text{ERF}(t=4) / \text{ERF}(t=1)$ na obrazach z zakłócającym tłem.
3. **Dekompozycja przebiegów czasowych $R(t)$ i geometria stanu Lattice (Tschopp Fig. 8a–b + Duggal Tabela 2):**
   - Na panelu 64 kanonicznych bodźców (czysty obiekt, obiekt z okluzją, szum, pasek w kierunku preferowanym vs *null*) zapisujemy w funkcji $t = 1 \dots T$: osobno amplitudy wkładu `FF`, `Lat`, `FB_exc`, `FB_inh` oraz **Entropy Effective Rank ($r_{\text{ent}}$)** i **Stable Rank ($r_{\text{stable}}$)** macierzy aktywacji kanałów w rdzeniu `L`.
4. **Sondy specjalizacji skal i kanałów (`FRI`, kontrast Webera, krzywe rozmiaru *Looming*, synergia spektralna $5\times 5$):**
   - **Błyski ON/OFF i rampa kontrastu** ($c \in [0.02, 1.0]$): wyliczenie *Flash Response Index* $\text{FRI} = (R_{\text{ON}} - R_{\text{OFF}}) / (|R_{\text{ON}}| + |R_{\text{OFF}}|)$ oraz stałej półnasycenia kontrastu $c_{50}$.
   - **Strojenie do rozmiaru obiektu w B (*Size Tuning*):** odpowiedź każdej z 4 grup rozdzielczości $(1, 1/2, 1/4, 1/8)$ na dyski/obiekty o średnicy $2, 4, 8, 16, 32, 64$ px (odpowiednik neuronów *small-target* `LC11` vs *looming* `LPLC2`).
   - **Funkcjonalne kody kreskowe + macierz opponencji/synergii w C + `Max-Flow`:**
     - Obok statycznych kodów kreskowych wag `inprop` liczymy **funkcjonalne kody kreskowe** metodą *Integrated Gradients* względem 5 grup spektralnych i wynikową efektywną liczbę kanałów $\exp(H_{\text{IG}})$ w funkcji głębokości,
     - Macierz nieliniowej synergii/opponencji $S_{ij} = R(\text{grupa } i + j) - R(\text{grupa } i) - R(\text{grupa } j)$ dla wszystkich par grup pasm,
     - Pojemność informacyjna wąskiego gardła Stage 3 mierzona algorytmem `max-flow` ([Berg et al., 2026](file:///Users/barbaraklaudel/Library/Mobile%20Documents/iCloud~md~obsidian/Documents/Basia/PDF/Berg%20et%20al.%20-%202026%20-%20Sexual%20dimorphism%20in%20the%20complete%20Drosophila%20male%20central%20nervous%20system%20connectome.pdf)).
5. **Warstwowe grafy obwodów i klastrowanie UMAP przez 8 ziaren (Tschopp Fig. 2–5 + Lappalainen Fig. 3):**
   - Dla każdego modelu budowany jest blokowy graf ze znakiem `W_signed`, atrybucją `W_ig` oraz wektorem korelacji wag `corr(w_init, w_trained)` per jednostka; profile odpowiedzi wszystkich jednostek z 8 ziaren rzutowane są do wspólnej przestrzeni UMAP w celu pomiaru powtarzalności wyuczonych typów komórkowych.

---

## 6. System logowania (`trackio`) i szczegółowy schemat zapisu danych

Projekt przechodzi na dwuwarstwową persystencję: **żywa telemetria i zapytania SQL przez Hugging Face `trackio`** + **samowystarczalne lokalne pliki `Parquet / NPZ` per przebieg**, tak aby każdą rycinę i dowolną dodatkową analizę statystyczną można było wygenerować w kilka sekund bez ponownego uruchamiania GPU.

### 6.1 Konfiguracja Hugging Face `trackio` (`flyprior/train/tracker.py`)
- Pakiet: `trackio` (`pip install trackio`, lokalna baza SQLite w `results/v3/trackio/` + podgląd `trackio show` w Gradio + opcjonalna synchronizacja `space_id` do prywatnego HF Space).
- Konwencja nazewnicza: `project="flyprior-v3"`, `name=f"{grid}_{arm}_s{seed}"`, pełny słownik `config` z tagami `phase` (`pilot` vs `confirm`), `principle` (`A`, `B`, `C`), `regime` (`A1`, `A2`, `B1`, `B2`, `C1`, `C2`), `arm`, `seed`.
- **Logowane strumienie w trakcie treningu:**
  - *Co epokę:* `train/loss`, `train/lr`, `train/epoch_sec`, `sys/peak_vram_mb`, `val/primary`, a także specyficzne składowe na żywo (`val/acc_t1..t4` w A; `val/miou`, `val/boundary_iou`, `val/miou_thin`, `val/miou_large` w B; `val/clean`, `val/photo_shift`, `val/band_drop` w C).
  - *Co 5 epok (telemetria mechanistyczna):* średnie wzmocnienia bramek (`mech/lat_gain`, `mech/fb_inh_gain`, `mech/fb_exc_gain`), dryf ułamka hamującego w `A-free`, ranga efektywna stanu poziomego `mech/r_ent_L`, otwarcie bramek międzykanałowych `mech/opp_gamma` i stosunek `mech/bottleneck_z_to_h_rms` w C, normy gradientów `grad/E`, `grad/L`, `grad/D`.

### 6.2 Struktura plików na dysku dla każdego przebiegu
Katalog: `results/v3/<grid>/<arm>/seed_<seed>/` (~4–8 MB łącznie poza wagami):

```text
results/v3/<grid>/<arm>/seed_<seed>/
├── manifest.json          # Pełny config, git SHA, hash preregistracji, Params, FLOPs, VRAM, skalarne podsumowanie
├── history.parquet        # Trajektoria wszystkich epok (straty, walidacja wielokrokowa, telemetria bramek i rang)
├── predictions.npz        # Predykcje per przykład testowy (y_true, y_pred, top1_logit, margin w float16) dla clean + OOD/skal/dropout
├── units.parquet          # Tabela wszystkich kanałów/jednostek: stage, group, role, sign, flow_layer, eff_ch_w, eff_ch_ig,
│                          #   erf_t1..t4, DSI, OSI, pref_angle, FRI, c50, size_pref, r_init_trained
├── xai_probes.npz         # Macierze W_signed, W_ig, max_flow; róże biegunowe [units, 24, 2, 2]; mapy 2D signed ERF [33x33]
│                          #   (init, trained, t=1..4, inh-ablated); ślady R(t) [64, T, stage, kind]; macierz synergii 5x5
└── best.pt                # Checkpoint najlepszego wyniku walidacyjnego (wagi init odtwarzane deterministycznie z ziarna)
```

---

## 7. Struktura pełnego artykułu konferencyjnego i Mapa Rycin

**Roboczy tytuł:** *Ecological Pareto Priors from a Whole-Brain Connectome: Recurrent Sharpening, Abundance-Scaled Resolution, and Sparse Spectral Routing*  
**Format:** 9 stron tekstu głównego + Appendix (wszystkie wykresy generowane z plików `Parquet/NPZ` zgodnie ze stylem domowym `figure-style`: paleta Rosé Pine Dawn, font Lato, bezpośrednie etykiety na danych, brak ramek i siatek).

| Sekcja artykułu | Objętość | Zawartość i rola w narracji | Powiązana Rycina |
| :--- | :--- | :--- | :--- |
| **1. Introduction** | ~1.2 str. | Problem: kiedy statystyki konektomu naprawdę pomagają w uczeniu głębokim? Rozróżnienie między naiwnym kopiowaniem średnich wag a trzema funkcjonalnymi osiami organizacji układu wzrokowego *Drosophila* (czas, skala, kanały). | **Fig. 1:** Schemat koncepcyjny 3 osi konektomu muchy (`Hoeller 2026` + `Berg 2026`) $\leftrightarrow$ 3 czystych architektur (`FlyLatticeA`, `GradualMultiResB`, `SwitchboardC`) i ich docelowych frontów Pareto. |
| **2. Translating Connectome Statistics into Clean Architectures** | ~2.0 str. | Równania `FlyLatticeA` (`E/L/D`, `43:12`, post-norm 69% inh. FB), `GradualMultiResB` ($N_g \propto 2^{-g}$, `pool_down`) i `SwitchboardC` (czyste ścieżki + bramkowana opponencja + *switchboard*). Zwięzła tabela lekcji diagnostycznych z v2 (*dlaczego naiwne implementacje zawodzą*). | Diagramy warstwowe obwodów kodowane 4 typami krawędzi (wzbudzające/hamujące × FF/rekurencyjne, w stylu Tschopp Fig. 2). |
| **3. Rigorous Evaluation Protocol & Controls** | ~0.8 str. | Podwójne budżety *(Params & FLOPs)*, kontrola `A-stateless-mod`, `B-anti-fly`, `C-null`, rozdzielenie ziaren pilotowych (`100–101`) od zamrożonych ziaren testowych (`0–7`), per-arm LR sweep, korekta Holma-Bonferroniego. | Tabela macierzy ramion, budżetów i hipotez. |
| **4. Empirical Results Across Three Pareto Axes (Neuro-for-AI)** | ~3.0 str. | **4.1 (A):** Krzywa *anytime* $t=1..4$, przewaga w Params, bezwzględne `CIFAR-100-C` / okluzje (A1) oraz integracja sakadowa i dynamiczne tło (A2).<br>**4.2 (B):** `Cityscapes` (`Boundary IoU` + `mIoU_thin` vs `mIoU_large`) + `Tiny-ImageNet` `Scale-Shift`.<br>**4.3 (C):** Podwójna dysocjacja na `m-eurosat` (krzywa próbkowa + fotometria + `band dropout`) i `m-bigearthnet` (`mAP`). | **Fig. 2 (Zasada A)**, **Fig. 3 (Zasada B)**, **Fig. 4 (Zasada C)** — wykresy Pareto, krzywe wielokrokowe i sparowane przedziały ufności po 8 ziarnach. |
| **5. In Silico Neurophysiology & Causal XAI (AI-for-Neuro)** | ~1.5 str. | Przyczynowe zawężanie 2D `ERF(t)` przez 69% hamujący feedback (potwierdzenie hipotezy Hoellera) i stabilizacja rangi $r_{\text{ent}}$; róże kierunkowe `DSI/OSI` i przebiegi $R(t)$ w stylu Tschoppa; dominacja obfitości nad warstwą w B; zawężanie funkcjonalnych kodów kreskowych IG i macierz opponencji $5\times 5$ w C. | **Fig. 5 (Wirtualna elektrofizjologia A & B:** mapy 2D center-surround `ERF(t)`, przebiegi $R(t)$, róże biegunowe `DSI/OSI`, strojenie do rozmiaru**)** + **Fig. 6 (Analiza obwodów C & UMAP po ziarnach)**. |
| **6. Discussion & Limitations** | ~0.5 str. | Kiedy priory biologiczne pomagają, a kiedy przegrywają z gęstym skalowaniem; otwarte pytania o plastyczność synaptyczną i pełne modele wideo. | — *(Pełne tabele per-klasa, per-korupcja, ablacje z v2 i karty pre-rejestracji w Appendixie).* |

---

## 8. Plan realizacji do podjęcia w nowej konwersacji

W kolejnej sesji prace przebiegną w czterech uporządkowanych krokach:
1. **Faza 1 — Infrastruktura danych, `trackio` i sondy XAI:** dodanie wrappera `trackio` + zapisu `Parquet/NPZ`, loaderów `Cityscapes` (`ADE20K` fallback), `GEO-Bench` (`m-eurosat`, `m-bigearthnet`), generatora sakad/okluzji oraz modułu `flyprior/probes/` z testami jednostkowymi.
2. **Faza 2 — Implementacja modeli `v3` i kontrole budżetów:** zaimplementowanie `FlyLatticeA`, `GradualMultiResB`, `SwitchboardC` oraz wszystkich kontroli (`A-stateless-mod`, `B-anti-fly`, itd.) wraz z automatycznym matcherem parametrów i FLOPsów.
3. **Faza 3 — Pilot deweloperski wyłącznie na ziarnach `100, 101`:** 3-punktowy per-arm `sweep_lr`, weryfikacja czasów epok, stabilności bramek i działania sond XAI na walidacji.
4. **Faza 4 — Zamrożenie `hypotheses_v3.yaml` (SHA-256), przebieg siatki potwierdzającej (ziarna `0..7`) i generacja rycin artykułu.**
