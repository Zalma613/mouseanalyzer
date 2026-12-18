# Automata kötegelt futtatás – útmutató (AI és ember számára)

Ez a leírás bármely vízszintes-létra (horizontal ladder) felvételsorozatra használható. Cél: a futtatás pontosan
megismételhető legyen GUI nélkül.

## 1. Környezet

| Elem | Érték |
|---|---|
| Kód | a repó gyökere (`MouseTracker.py`) |
| Videók | `<VIDEO_MAPPA>` (`.MOV` / `.MP4` / `.MTS`) |
| Fő kimenet | `<KIMENET>` (pl. `~/Documents/MouseAnalyzer_Eredmenyek`) |
| Tükör (opcionális) | `<TUKOR>` – a kimenet másolata, pl. a videók mellé |
| Gép | macOS (Apple Silicon, MPS) vagy Windows / Linux (CUDA vagy CPU) |
| Futásidő | nagyságrendileg 0,5 perc / videó 6 szálon |

**AI-ügynöknek:** a videómappa és a kimeneti mappák a munkaterületen kívül vannak, ezért az ezeket
olvasó/író parancsokat sandbox nélkül kell futtatni (felhasználói jóváhagyás kell).
A tesztek és a lint sandboxban is futnak.

## 2. Futtatás

```bash
cd <repó gyökere>

# Teljes futás (TÖRLI a kimeneti mappa Egyed_* mappáit és a fő CSV-t!)
python3 scripts/batch_analyze.py \
  --videos "<VIDEO_MAPPA>" \
  --out "<KIMENET>" \
  --mirror "<TUKOR>" \
  --workers 6

# Csak néhány videó újrafuttatása (a többi egyed érintetlen marad, a fő CSV újraépül)
python3 scripts/batch_analyze.py --videos "..." --only 3_1.MOV B_2.MOV --mirror "..."

# Ellenőrzés
python3 scripts/verify_exports.py "<KIMENET>"

# Áttekintő képlapok a lenyúlásokról (szemrevételezéshez)
python3 scripts/make_audit_sheets.py "<KIMENET>" /tmp/audit
```

A futás hosszú: AI-ügynökként háttérfeladatként indítsd, és várd meg az értesítést.

### Beállítások, amiket a szkript használ

| Beállítás | Érték | Megjegyzés |
|---|---|---|
| Kalibráció | videónként automatikus (`auto_calib=True`) | a kamera helyzete videócsoportonként eltér, ezért kötelező |
| Protokoll | 3 futás, csak Bal→Jobb (`lock_lr=True`, `bidirectional=False`) | |
| Kapuk távolsága | 60 cm (`--gate-cm`) | ebből számol px/cm-t |
| Képkocka-lépés | 2 (`--stride`) | |
| Lenyúlás-hűlési idő / min. távolság | 0,50 s / 30 px | |
| YOLO-fúzió, Kalman, zónák, kinematika | be | |
| Review ablak | **ki** (automata mód) | kézi jóváhagyáshoz lásd 6. pont |
| Tizedesjel | `.` | |

## 3. Az adatsorral kapcsolatos tudnivalók

- **Több kameraállás / képkockasebesség egy sorozatban:** az automatikus kalibráció videónként fut,
  ezért ezt jól kezeli (ROI magasság 280 px, hibavonal 70%).
- **Egyed-azonosító = fájlnév törzse** (`3_1`, `5_folyt`, `B_9` stb.).
- **Felbontott felvételek:** `5` + `5_folyt` ugyanannak az ülésnek a két része; a kötegelt futás külön
  egyedként adja ki őket, az összesítő statisztika (`stats_engine.py`) összevonja.
- Futtatás előtt érdemes leírni az elvárt futás- és egyedszámot, és a végén összevetni.

## 4. A kódban (MouseTracker.py) végzett javítások – ezek nélkül hibás az eredmény

1. **Numba összeomlás (exit 134):** `_skin_chromaticity_numba_core` → `parallel=True/prange` helyett
   `nogil=True/range` (párhuzamos szálakból hívva összeomlott).
2. **Egyed-ID ütközés:** `_append_video_list` megtartja a leíró fájlnevet (`B_1` ≠ `1`);
   csak kamera-előtagoknál (`IMG_`, `VID_`) vesz számot.
3. **Láb vs. farok:** `classify_dip_with_anatomy` / `classify_dip_features` – mély (≥18 px), rózsaszín
   vagy keskeny függőleges hátsó csúszás HÁTSÓ LÁB, nem FAROK.
4. **Hamis lenyúlás szűrése** (`_check_real_dip_below_line`): a lenyúlás csúcsa nem lehet világos
   háttér vagy változatlan létrafok-csúcs (a háttérhez képest ±14 px függőleges, ±3 px vízszintes
   eltolással keres).
5. **Futás-életciklus (a fő hiba):**
   - korábban a kísérletező keze/árnyéka a jobb kapunál 0,03–0,2 s-os „célba érést” okozott; a futás
     nem mentődött, de a számláló lépett → elveszett a valódi 3. futás;
   - most: egyképkockás nagy ugrás (> max(360 px, 750 px/s)) elvetve; a felső sávot nagy területen
     takaró kéz/kar képkocka kihagyva; túl nagy maszk elvetve;
   - futás csak akkor érvényes, ha > 0,4 s **és** az egér a kapuk közti távolság ≥ 40%-át bejárta;
     érvénytelen célba érés nem lépteti a számlálót;
   - ha a startnál megindult egér 4 s-ig nem látszik és alig haladt, visszaáll várakozásra.

Ellenőrzés: `python3 -m unittest discover -s tests` és
`ruff check --select E9,F,B MouseTracker.py mouseanalyzer_app.py tests/test_mousetracker.py scripts/`.

## 5. Automatikus képminőség-szűrés (a szkriptben, export előtt)

Lenyúlásonként, a mentett képkockán:

| Szabály | Feltétel | Művelet |
|---|---|---|
| Elmosódott kép | Laplace-variancia a ROI-ban < 12 | kizár |
| Világos háttér a csúcsnál | csúcsfolt 20. percentilis > 145 és bőrpont < 11,5 | kizár |
| Statikus fokcsúcs | átlagos abs. eltérés az első képkockától < 16,5 és bőrpont < 12 | kizár |
| Kéz/kar a felső sávban | felső 25 px sáv eltérése > 42 | kizár |
| Farok → hátsó láb | FAROK, mélység ≥ 18 és (bőrpont ≥ 10,5 vagy arány ≤ 0,85) | átsorol |

Kizárt lenyúlás nem kerül a CSV-be és nem készül róla kép.

## 6. Ismert korlát – a lábhiba-szám NEM megbízható emberi ellenőrzés nélkül

Az automata futás a mancshibák jelentős részét tévesen jelölheti: a mancs a létrafokon áll, vagy a
start-doboz papírjára esik a pont. A `batch_analyze.py` ezt nem szűri ki teljesen, ezért a nyers
mancshiba-szám emberi átnézés nélkül túlbecsült lehet.

**Ajánlott pontos eljárás:** futtatás a Review ablakkal (GUI, `var_enable_review=True`), ahol a
felhasználó minden lenyúlást maga hagy jóvá (1 = mellső, 2 = hátsó, 3 = orr, 4 = farok,
Space = elvetés, Enter = export). Utána `verify_exports.py`. Kiegészítésként érdemes 5–6 videón kézi
számolással összevetni a CSV-t.

## 7. Kimenet felépítése

```
MouseAnalyzer_Eredmenyek/
  Minden_Egyed_Meresi_Adatai.csv        # minden futás, ';' elválasztó, UTF-8 BOM
  utolso_kalibracio.json
  Egyed_<ID>_eredmenyek/
    egyed_<ID>_meresi_adatok.csv
    egyed_<ID>_futas_<n>_osszefoglalo.jpg
    egyed_<ID>_futas_<n>_heatmap.jpg / _halvany_heatmap.jpg
    egyed_<ID>_futas_<n>_lenyulas_<k>.jpg
    egyed_<ID>_OSSZESITETT_<N>_futas.jpg, _OSSZESITETT_heatmap.jpg, _TELJES_SESSION_heatmap.jpg
```

Konzisztencia-szabályok (a `verify_exports.py` ellenőrzi):
`Mancs = Mellső + Hátsó`, `Mélynyúlások = Mancs + Orr + Farok`, a lenyúlás-képek száma = a CSV
lenyúlásainak összege, a futásszámok egyedenként 1-től folytonosak.

## 8. Hibaelhárítás

| Tünet | Ok / teendő |
|---|---|
| Exit code 134 (SIGABRT) | Numba párhuzamos mag – lásd 4/1 |
| `B_1` és `1` egy mappába kerül | ID ütközés – lásd 4/2 |
| Egy videó < 3 futás, a naplóban 0,0x s-os „Run completed” | fantom célba érés – lásd 4/5 |
| `Operation not permitted` a kimeneti mappán | sandboxon kívül kell futtatni |
| Ultralytics settings.json írási hiba | ártalmatlan, figyelmen kívül hagyható |
| Python `-c` parancsban f-string idézőjel hiba | írd fájlba a szkriptet |
