# Νέα κύρια διαδρομή: 1D transient με κοινή θερμοκρασία

```powershell
uv sync
uv run python run_project.py simulate-1d
uv run python run_project.py study-1d --config configs/axial_1d.json
uv run python run_project.py study-1d --config configs/time_1d.json
```

Δεν καλείται ο nonlinear pellet solver. Η εσωτερική διάχυση περιλαμβάνεται
με προσεγγιστικό ολοκληρωτικό Thiele/η. Διαβάστε τις παραδοχές, τις εξισώσεις,
τον συνολικό συντελεστή ψύξης και τις εντολές στο
[docs/PSEUDOHOMOGENEOUS_1D_GR.md](docs/PSEUDOHOMOGENEOUS_1D_GR.md).
Τα εκτελεσμένα αποτελέσματα περιλαμβάνονται στο `results/`.

---

# Παλαιότερη 2D διαδρομή — διατηρείται για αναφορά

# 2D Transient CO₂ Methanation Reactor

**Διπλωματική εργασία — ερευνητικός κώδικας Python**

Ενιαία διεπαφή για προσομοίωση ετερογενούς, αξονοσυμμετρικού αντιδραστήρα packed bed με μεθανοποίηση CO₂, αριθμητική επαλήθευση, μελέτες σύγκλισης και μετα-επεξεργασία. Το παλαιότερο ιστορικό ανάπτυξης διατηρείται στο `archive/`, **δεν χρειάζεται για την κύρια εκτέλεση**.

> **Επιστημονική κατάσταση:** Research prototype με επιτυχείς numerical verification checks. Δεν έχει ολοκληρωθεί πειραματική επικύρωση κινητικής/αντιδραστήρα ούτε πιστοποιημένη πλήρης ανεξαρτησία πλέγματος σε όλους τους χρόνους.

## Γρήγορη εκκίνηση
cd .\methanation_reactor

Από PowerShell, στον κύριο φάκελο:

```powershell
uv sync
uv run python run_project.py simulate --config configs/smoke.json
```

Η εντολή κάνει **πολύ μικρή πραγματική προσομοίωση**, για να ελέγξεις ότι τρέχει η εγκατάσταση.

Για το σενάριο της διπλωματικής (8×12 κελιά, 6 shells ανά pellet, film, 5 s):

```powershell
uv run python run_project.py simulate --config configs/baseline.json
```

**Προσοχή:** Αυτό είναι νέα προσομοίωση από `t=0` και μπορεί να είναι υπολογιστικά απαιτητική. Τα παλαιότερα αποτελέσματα δεν περιλαμβάνονται στο ZIP, επειδή το αρχικό ZIP τα απέκλειε.

Οι παράμετροι αλλάζουν στα αρχεία JSON του `configs/` — όχι σε πολλά διαφορετικά run scripts.
Το [`configs/baseline.json`](configs/baseline.json) περιλαμβάνει πλέον **γεωμετρία, τροφοδοσία, σύσταση,
ψύξη, μεταφορά θερμότητας/μάζας, κινητική, πλέγμα και ανοχές**.
Λεπτομέρειες και προειδοποιήσεις στο [`docs/CONFIG_PARAMETERS_GR.md`](docs/CONFIG_PARAMETERS_GR.md).
Τα παλαιότερα πενταμερή configuration JSON παραμένουν συμβατά με τις αρχικές φυσικές τιμές.
Το `study` πλέον διαβάζει τις **ίδιες φυσικές παραμέτρους** από ένα `base_config`
(π.χ. `configs/baseline.json`) και αλλάζει **μόνο μία** επιλεγμένη παράμετρο,
όπως `reactor.Nz`, `reactor.Nr` ή `pellet.shells`. Δες το
[`docs/CONVERGENCE_STUDIES_GR.md`](docs/CONVERGENCE_STUDIES_GR.md)
για τα JSON, τις εντολές και την ερμηνεία των σφαλμάτων.

### Αυτόματη αναφορά προσομοίωσης

Η κανονική `simulate` πλέον δημιουργεί και έναν φάκελο **`results/baseline/report/`**
με 7 PNG, ένα συγκεντρωτικό XLSX, `REPORT.md` και `report_summary.json`. Η αναφορά
προκύπτει από τα ήδη αποθηκευμένα πεδία, χωρίς πρόσθετη ολοκλήρωση BDF.
Η πραγματική κινητική του καταλυτικού σωματιδίου επανυπολογίζεται σε **9 επιλεγμένα
αποθηκευμένα στιγμιότυπα** (όχι σε όλο το χρονικό συνεχές). Αυτό συνεπάγεται
επιπλέον υπολογιστικό κόστος μετά το τέλος της προσομοίωσης.

Αν έχεις ήδη ολοκληρώσει το baseline των 5 s στον δικό σου υπολογιστή,
**μην το ξανατρέξεις**· απλώς εκτέλεσε:

```powershell
uv run python run_project.py report --input results/baseline/transient_reactor.npz
```

Για γρήγορη αναφορά **χωρίς** επανυπολογισμό της τοπικής κινητικής:

```powershell
uv run python run_project.py report --input results/baseline/transient_reactor.npz --kinetic-samples 0
```

Αν χρειαστεί να παραλείψεις ολόκληρη την αυτόματη αναφορά σε μια νέα εκτέλεση,
πρόσθεσε `--no-report` στην εντολή `simulate`. Το `--no-plots` παραλείπει τις
εικόνες, αλλά **κρατά** τη μηχανικά αναγνώσιμη αναφορά και τα αριθμητικά αρχεία NPZ/JSON/XLSX.
Αναλυτικό περιεχόμενο και όρια: [`docs/POSTPROCESSING_GR.md`](docs/POSTPROCESSING_GR.md).


### Αυτόματα Excel με κάθε προσομοίωση (χωρίς CSV import)

Η εντολή `simulate` αποθηκεύει πλέον, **αυτόματα και χωρίς επιπλέον flags**:

- `results/baseline/transient_reactor_history.xlsx`: σωστό αριθμητικό χρονικό ιστορικό,
  συμπεριλαμβανομένων των **ογκοσταθμισμένων** `Tg_mean_K`, `Ts_mean_K`.
- `results/baseline/report/reactor_report.xlsx`: οργανωμένα φύλλα `Summary`,
  `Final Axial`, `Final Cells`, `Final Radial`, `Kinetic Samples` και
  `Energy Audits` (τα δύο τελευταία όταν ενεργοποιείται το sampling).
- Τα `.npz`, `.json` και `.png` παραμένουν. Το ξεχωριστό `*_history.csv` δεν
  παράγεται πλέον· τα παλιά CSV αρχειοθετούνται αυτόματα σε `legacy_csv/`.

Οι τιμές μέσα στο XLSX είναι **αριθμοί Excel**, όχι κείμενο με υποδιαστολή `.`.
Άνοιξε κατευθείαν το `.xlsx` στο ελληνικό Excel — χωρίς «Κείμενο σε στήλες».
Το `--no-report` παραλείπει το αναλυτικό report, **όχι** το βασικό Excel ιστορικού.
Η `study` παράγει επίσης το αντίστοιχο `.xlsx` σύγκλισης.
Το `uv sync` εγκαθιστά πλέον και την εξάρτηση `openpyxl`.

Για την **παλιά** προσομοίωση των 5 s χωρίς νέο BDF run:

```powershell
uv sync
uv run python run_project.py repair-history --input results/baseline/transient_reactor.npz
uv run python run_project.py report --input results/baseline/transient_reactor.npz
```

Έτσι ενημερώνονται τα **δύο** Excel: ένα χρονικό history και ένα report
με όλα τα υπόλοιπα δεδομένα. Δεν υπάρχει διπλό `Time History` στο report.

### Διόρθωση παλαιών μέσων θερμοκρασιών (χωρίς νέα προσομοίωση)

Σε προηγούμενη consolidated έκδοση, τα `Tg_mean_K` και `Ts_mean_K` του
`transient_reactor_history.csv` / `.npz` είχαν σφάλμα κανονικοποίησης:
ο παρονομαστής κάλυπτε ένα αξονικό στρώμα, ενώ ο αριθμητής όλα τα `Nz`.
Έτσι στο baseline `Nz=8`, οι μέσες θερμοκρασίες εμφανίζονταν λανθασμένα
ως 4400 K αντί 550 K στην αρχή. **Οι πραγματικές θερμοκρασίες πεδίου,
η ολοκλήρωση BDF και τα ισοζύγια δεν επηρεάστηκαν**. Τα `Tg_volume_mean_K` και
`Ts_volume_mean_K` της παλιάς αναφοράς `report/time_history.csv`
υπολογίζονταν ήδη σωστά.

Για να διορθώσεις **τα ήδη αποθηκευμένα** NPZ, το ιστορικό PNG και να
παράγεις Excel, από το project root εκτέλεσε:

```powershell
uv run python run_project.py repair-history --input results/baseline/transient_reactor.npz
```

Η εντολή ανακτά τους ογκοσταθμισμένους μέσους απευθείας από τα αποθηκευμένα
2D πεδία. Δεν λύνει ξανά τον BDF, ούτε τροποποιεί τα αποθηκευμένα 2D πεδία.
Δημιουργεί μία φορά αντίγραφα ασφαλείας με κατάληξη `.before_mean_fix.bak`.
Μετά το fix, χρησιμοποίησε το `transient_reactor_history.xlsx` στο Excel.

## Κεντρικές λειτουργίες

| Λειτουργία | Εντολή | Χρήση |
|---|---|---|
| Προσομοίωση | `uv run python run_project.py simulate --config configs/baseline.json` | Ένα transient reacting run |
| Αναφορά αποτελεσμάτων | `uv run python run_project.py report --input results/baseline/transient_reactor.npz` | Offline report χωρίς νέα BDF προσομοίωση |
| Διόρθωση παλαιών mean outputs | `uv run python run_project.py repair-history --input results/baseline/transient_reactor.npz` | Διορθώνει τα παλιά NPZ/PNG και παράγει XLSX χωρίς solver |
| Μελέτη σύγκλισης | `uv run python run_project.py study --config configs/grid_study.json` | Πλέγματα αντιδραστήρα, pellets, χρονικές ανοχές |
| Έλεγχοι | `uv run python run_project.py verify` | Αυτοματοποιημένα unit/regression και numerical tests |
| Axial restriction | `uv run python run_project.py analyze axial --inputs results/.../file.npz --nr 12 --output-dir results/axial` | Σύγκριση διαφορετικού `Nz`, σταθερού `Nr` |
| Radial restriction | `uv run python run_project.py analyze radial --inputs results/.../file.npz --output-dir results/radial` | Σύγκριση διαφορετικού `Nr`, σταθερού `Nz` |
| Wall flux | `uv run python run_project.py analyze wall --inputs results/.../file.npz --output-dir results/wall` | Διακριτή Robin ροή και συνολική ισχύς |
| Προφίλ | `uv run python run_project.py analyze profiles --input results/.../file.npz --output-dir results/profiles` | Αξονικές/ακτινικές κατανομές και νόρμες |

Τα `analyze` εργαλεία διαβάζουν **outputs με τη μορφή NPZ+JSON μιας μελέτης σύγκλισης**. Δεν λειτουργούν αυτόματα πάνω στα NPZ από `simulate`, που διαθέτουν διαφορετικό, πιο πλήρες schema. Επίσης τα radial/wall analyses προϋποθέτουν σταθερό `Nz`, ενώ το axial σταθερό `Nr`.

Για ασφαλή έλεγχο των περιπτώσεων πριν ξεκινήσει ο BDF:

```powershell
uv run python run_project.py study --config configs/grid_study.json --dry-run
```

Για σύντομη φυσική μελέτη (0,1 s αντί 5 s):

```powershell
uv run python run_project.py study --config configs/grid_study_short.json
```

Για άμεση δοκιμή των εργαλείων χωρίς πολύωρα runs:

```powershell
uv run python run_project.py study --config configs/smoke_study.json --no-plots
uv run python run_project.py study --config configs/smoke_radial_study.json --no-plots
```

## Τι μοντελοποιείται

- **Χημεία:** αντιστρεπτή αντίδραση `CO₂ + 4H₂ ⇌ CH₄ + 2H₂O`, με κινητική και θερμοδυναμικά του υφιστάμενου κώδικα.
- **Αντιδραστήρας:** 2D αξονοσυμμετρική περιγραφή `(z,r)` με finite-volume διακριτοποίηση και ειδικό μη ομοιόμορφο ακτινικό πλέγμα προς το τοίχωμα.
- **Ετερογενές μοντέλο:** διαφορετικές θερμοκρασίες αερίου–στερεού, interphase heat exchange, film mass transfer και σφαιρικό τοπικό FVM pellet με διάχυση.
- **Ροή:** Ergun και ιδανικό αέριο (αξονική quasi-steady υδροδυναμική), όχι fully resolved Navier–Stokes.
- **Χρόνος:** method of lines και implicit BDF (`scipy.solve_ivp`).
- **Αριθμητικά διαγνωστικά:** ισοζύγια μάζας/ενέργειας, σφάλματα πεδίων, wall Robin flux, αναλυτικό benchmark κυλίνδρου, finite-volume conservative restriction.

**Όχι DNS / αναλυτική επίλυση μεμονωμένων πραγματικών σωματιδίων.** Το κρεβάτι μοντελοποιείται ως συνεχές μέσο· κάθε κελί αλληλεπιδρά με ένα τοπικό υποπρόβλημα pellet.

## Οργάνωση κώδικα

```text
methanation_reactor/
├── run_project.py                # μία κύρια CLI
├── pyproject.toml                # Python dependencies
├── configs/                      # αναπαραγώγιμα JSON σενάρια
├── src/
│   ├── chemistry/                # species, kinetic and thermal models
│   ├── models/reactor_2d/        # 2D coupled reactor equations and BDF solver
│   ├── numerics/                 # FVM operators, differentiation, solvers
│   └── workflows/
│       ├── reactor_factory.py    # production configuration of reactor
│       ├── transient_simulation.py # single-run execution + outputs
│       └── convergence_study.py  # spatial/pellet/time studies
├── verification/                 # benchmarks + offline FV analyses
├── validation_sources/          # source/literature data (NOT solver output)
├── tests/                       # regression and numerical tests
├── docs/                        # equations and methods
├── archive/                     # development history and legacy scripts
└── results/                     # auto-created; excluded from version control
```

Η παλιά σειρά από `run_transient_stage*.py` βρίσκεται **μόνο** στο `archive/legacy_scripts/` και διατηρείται για ιστορικό/παλαιότερους ελέγχους. Τα test imports προς το archive δεν αποτελούν dependency της παραγωγικής εκτέλεσης. Δεν αφαιρέσαμε τα στοιχεία προέλευσης ούτε προσποιούμαστε ότι δεν υπήρχαν ενδιάμεσες εκδόσεις.

## Παραμετροποίηση και outputs

`configs/baseline.json`: `Nz=8`, `Nr=12`, radial stretch `p=2`, pellet shells `6`, film `true`, `fixed_molar_flow`, `t_end=5 s`, `81` αποθηκευμένα χρονικά στιγμιότυπα, `rtol=1e-5`, `atol=1e-7`.

Το JSON ρυθμίζει **αυτά** τα στοιχεία. Η γεωμετρία, η τροφοδοσία, η ψύξη και οι συντελεστές κινητικής/μεταφοράς βρίσκονται προς το παρόν στις κλάσεις φυσικής και στο `reactor_factory.py` (δηλαδή δεν έχουν εκτεθεί όλοι σε ένα ενιαίο config). Ενδεικτικά, στο συγκεκριμένο baseline: μήκος 2 m, διάμετρος 0.025 m, συνολική τροφοδοσία 0.2 mol/s, αρχική θερμοκρασία στερεού 550 K, ψύξη 500 K, `h_wall=350 W/m²/K`.

Το `simulate` αποθηκεύει:

- `transient_reactor.json`: configuration, BDF diagnostics, τελικές ποσότητες και limitations.
- `transient_reactor.npz`: **ολόκληρες** χρονικές σειρές `Tg`, `Ts` και συγκεντρώσεων σε όλα τα κελιά, καθώς και τις ακτινικές FV faces.
- `transient_reactor_history.xlsx`: το **ένα χρονικό workbook** με μέγιστες/μέσες θερμοκρασίες, hotspot, ροές CO₂, heat loss και CO₂ inventory.
- `transient_reactor_history.png` και `transient_reactor_final_temperatures.png`.
- `report/`: `reactor_report.xlsx` με φύλλα `Summary`, `Final Axial`, `Final Cells`,
  `Final Radial`, `Kinetic Samples`, `Energy Audits` και επτά PNG, μαζί με `REPORT.md`.

Τα 81 outputs είναι χρονικά σημεία αποθήκευσης, **όχι τα εσωτερικά BDF steps**. Η τιμή `BDF_nfev` **δεν** ισούται απαραίτητα με τον πραγματικό αριθμό κλήσεων στο συνολικό nested pellet solver.

Τα `study` outputs διατηρούν συμβατό JSON/NPZ schema ώστε τα νέα offline analyzers να μπορούν να διαβάσουν και προγενέστερα αποτελέσματα.

## Verification έναντι validation

- **Verification:** τεκμηριώνει ότι οι εξισώσεις διακριτοποιούνται και ολοκληρώνονται συνεπώς. Εδώ ανήκουν τα tests, το conserved FV mass/energy audit, η σύγκλιση και το analytic Robin benchmark.
- **Validation:** εξωτερική σύγκριση με ανεξάρτητα πειραματικά ή αξιόπιστα βιβλιογραφικά δεδομένα. Υπάρχουν φάκελοι πηγών, **όχι ολοκληρωμένη πειραματική επικύρωση**.

Οι υποθέσεις quasi-steady/isothermal pellet, περιορισμένη transport physics, simplified Stefan flow και η αριθμητική/φυσική σύγκλιση σε πιο μακρούς χρόνους χρειάζονται περαιτέρω έλεγχο.

### Axial convergence at 5 s, with safe baseline reuse

Use `configs/axial_study_5s.json` to compare `Nz = 8, 12, 16` at fixed
`Nr = 12`, six pellet shells, and the physical conditions in `baseline.json`.
The existing `results/baseline/transient_reactor.npz` **and original matching
JSON metadata** are required for reuse; configuration and spatial/time grids
are checked before starting new work. Completed 12/16 cases are saved
individually for restart after interruption. See `docs/CONVERGENCE_STUDIES_GR.md`.
