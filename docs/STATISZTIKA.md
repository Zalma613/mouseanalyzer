# Kör-összesítő statisztika (`stats_engine.py`)

Egy kísérleti kör összes létra- és hotpad-eredményéből csoportösszehasonlítást, ábrákat, vak validációs mintát és PDF-jelentést készít.

```bash
python scripts/statisztika_jelentes.py "<kör mappa>/statisztika_config.json"            # → <kör>/statisztika/
python scripts/statisztika_jelentes.py --validacio kitoltott_pontozolap.csv --eredmenyek "<kör>/statisztika"
```

## Bemenet a kör mappájában

**`allatok.csv`** (`;` elválasztó): egy sor = egy állat.

| Oszlop | Példa | Jelentés |
|---|---|---|
| `Egyed_ID` | `D14` | ugyanaz az azonosító, mint a fájl-/mappanévben |
| csoportoszlopok | `Allapot=Kezelt`, `Csoport=K_MED`, `Dozis=2` | tetszőleges oszlopok, a config hivatkozik rájuk |
| `Bevon` | `igen` / `nem` | `nem` = kimarad az elemzésből |
| kovariáns (opcionális) | `Kovarians_t1` | a config `covariate_cols` mezője köti időponthoz |

**`statisztika_config.json`**

```json
{
  "name": "Példa kör",
  "times": ["t0", "t1"],
  "ladder_sources": [{"time": "t0", "glob": "letra_t0_eredmenyek/Egyed_*_eredmenyek"}],
  "hotpad_sources": [{"time": "t0", "csv": "hotpad_t0/Hotpad_Osszesito.csv"}],
  "facet": "Allapot", "color": "Csoport",
  "color_order": ["A", "A_LOW", "A_HIGH", "K", "K_LOW", "K_HIGH"],
  "comparisons": [
    {"name": "Kezelt vs Kontroll", "factor": "Allapot"},
    {"name": "Dózis-trend – Kezelt", "factor": "Dozis", "type": "numeric", "where": {"Allapot": "Kezelt"}}
  ],
  "covariate_cols": {"t1": "Kovarians_t1"}
}
```

## Azonosítók tisztítása

| Fájlnév | Döntés |
|---|---|
| `B7_ujra`, `3_megegy` | ismételt hotpad-mérés → kimarad (az első expozíció számít) |
| `B2_elso` + `B2` | az `_elso` számít |
| `5` + `5_folyt` | létra: a futások összevonva, folytatólagos sorszámmal |
| `8_1` + `8_2` | létra: csak `_1` |
| `4 egér` + `4` | a tiszta `4` számít |
| `9-es` | `9` |
| `6_felulrol` | kimarad (felülnézeti felvétel, más geometria) |
| szabad szöveg (pl. `a 3. egér, valójában a 2.`) | kimarad, a jelentés listázza |

Minden döntés az `azonositas_dontesek.csv`-be és a jelentés első oldalára kerül.

## Módszerek

- **Létra:** minden futás egy sor. Kevert modell: `mutató ~ idő × csoport + (1 | állat)`. A kérdés az, hogy a csoportok másképp változtak-e az időben; ezt az idő×csoport kölcsönhatás likelihood-arány tesztje dönti el. Az időket log-, a darabszámokat gyöktranszformáljuk. Csak azok az időpontok számítanak, ahol minden csoport mérve volt. Ha a modell nem illeszthető (vagy nincs statsmodels), az állatátlagok változását Kruskal–Wallis vagy Spearman próbával teszteljük.
- **Hotpad:** a 20 s-os pontszám lecenzúrázott adat: vagy elérte a 20 s-ot, vagy a videó a levétel előtt véget ért. Ezért Kaplan–Meier görbe és log-rank próba készül (numerikus dózisnál trendpróba), nem átlag.
- **Többszörös tesztelés:** a kör összes p-értékét együtt korrigáljuk Benjamini–Hochberg FDR-rel (`q` oszlop).
- **Validálás:** a videók rétegzett, vak mintája (12%, rétegenként legalább 1) a `validacios_pontozolap.csv`-ben van. A kitöltött lapból ICC(2,1) és Bland–Altman-egyezés számolható.

## Kimenet

`statisztika.csv`, `letra_futasok.csv`, `letra_allat_atlagok.csv`, `hotpad_allatok.csv`, `azonositas_dontesek.csv`, `validacios_pontozolap.csv` (+ kulcs), `abrak/*.png`, `jelentes_<kör>.pdf`.
