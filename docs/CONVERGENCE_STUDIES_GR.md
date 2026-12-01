# Ενοποιημένες μελέτες αριθμητικής σύγκλισης

## Τι άλλαξε

Το `study` διαβάζει **το ίδιο έγκυρο reactor configuration** (`read_config` →
`options_from_config` → `build_reactor`) με το `simulate`. Όλες οι φυσικές
παράμετροι, η ψύξη, η σύσταση τροφοδοσίας, η γεωμετρία, το film και οι
παράμετροι κινητικής προέρχονται από το `base_config`. **Μόνο η παράμετρος
`study.parameter` αλλάζει** μεταξύ των runs.

Παράδειγμα `configs/grid_study.json`:

```json
{
  "base_config": "baseline.json",
  "study": {
    "parameter": "reactor.Nz",
    "values": [4, 8, 12, 16]
  },
  "output": {
    "directory": "results/axial_convergence",
    "basename": "convergence"
  }
}
```

Το `baseline.json` αναζητείται δίπλα στο αρχείο της μελέτης. Υποστηρίζεται
επίσης η διαδρομή `configs/baseline.json` όταν το πρόγραμμα εκτελείται από
τον κύριο φάκελο του project.

### Παράμετροι σύγκλισης

| `study.parameter` | Σημασία | Παράδειγμα `values` |
|---|---|---|
| `reactor.Nz` | Αξονικό FVM πλέγμα, σταθερό `Nr` | `[4,8,12,16]` |
| `reactor.Nr` | Ακτινικό FVM πλέγμα, σταθερό `Nz` | `[6,12,18,24]` |
| `pellet.shells` | Εσωτερικό FVM πλέγμα pellet | `[4,6,8,12]` |
| `time.tolerance_factor` | Πολλαπλασιάζει **και τα δύο** `rtol`/`atol` του BDF | `[1,0.3,0.1]` |

Οι τιμές πρέπει να είναι ταξινομημένες από το πιο αδρό στο πιο λεπτό.
Η τελευταία θεωρείται **reference μόνο μεταξύ των δοκιμασμένων τιμών**.

## Εντολές (PowerShell)

```powershell
# 1. Έλεγχος παραμέτρων χωρίς καμία προσομοίωση
uv run python run_project.py study --config configs/grid_study.json --dry-run

# 2. Γρήγορος λειτουργικός έλεγχος 2x2 -> 3x2
uv run python run_project.py study --config configs/smoke_study.json --no-plots

# 3. Πρώτη, σύντομη φυσική μελέτη στα t=0.1 s
uv run python run_project.py study --config configs/grid_study_short.json

# 4. Πλήρης μελέτη: ίδιο t_end=5s και λοιπές φυσικές παράμετροι με το baseline
uv run python run_project.py study --config configs/grid_study.json

# 5. Άλλες μελέτες
uv run python run_project.py study --config configs/radial_study.json
uv run python run_project.py study --config configs/pellet_study.json
uv run python run_project.py study --config configs/time_study.json
```

**Προσοχή:** `grid_study_short.json` χρησιμοποιεί `baseline_short_0p1s.json`,
το οποίο έχει τις ίδιες φυσικές συνθήκες με το `baseline.json` αλλά
`t_end_s=0.1` και 31 outputs. Τα πολύ μικρά χρονικά διαστήματα δεν
τεκμηριώνουν τη χωρική σύγκλιση στο `t=5 s`.

## Αποτελέσματα

Για παράδειγμα `results/axial_convergence/`:

- `convergence.xlsx` — φύλλα `Convergence` και `Base Configuration`, με αριθμητικές τιμές Excel.
- `convergence.json` — πλήρης αρχική διαμόρφωση, ανεξάρτητη διαμόρφωση κάθε run, endpoint metrics και διαφορές.
- `convergence.npz` — τελικά χωρικά πεδία, πλέγματα, χρονικά διαγράμματα των μεγίστων. Συμβατό με τα `analyze axial/radial/wall`.
- `convergence_reactor_convergence.png` (ή `..._pellet...`, `..._time...`) — συνοπτικά γραφήματα.

Τα αποτελέσματα αποθηκεύονται **μόνο** στον φάκελο του study. Δεν αντικαθιστούν
το `results/baseline`, ούτε αλλάζουν το `configs/baseline.json`. Η μελέτη
δεν εκτελεί αυτόματα ξεχωριστό `report` ανά πλέγμα.

### Εξειδικευμένο postprocessing

```powershell
uv run python run_project.py analyze axial --inputs results/axial_convergence/convergence.npz --nr 12 --output-dir results/axial_detail
uv run python run_project.py analyze radial --inputs results/radial_convergence/convergence.npz --output-dir results/radial_detail
uv run python run_project.py analyze wall --inputs results/radial_convergence/convergence.npz --output-dir results/wall_detail
```

Στα νέα archives ο wall-flux analyzer ανακατασκευάζει την **πραγματική**
θερμοκρασία τοιχώματος, τον συντελεστή Robin και τη γεωμετρία από την
αποθηκευμένη διαμόρφωση κάθε run. Για παλιά Stage 10I αρχεία
διατηρούνται οι αρχικοί έλεγχοι ιστορικής συμβατότητας.

## Ερμηνεία των σφαλμάτων

Οι διαφορές `to_next` συγκρίνουν διαδοχικά επίπεδα, ενώ οι `to_finest`
συγκρίνουν με το λεπτότερο **δοκιμασμένο** επίπεδο. Τα L1/L2/Linf
χρησιμοποιούν σωστή κυλινδρική ογκοστάθμιση σε κοινή διαμέριση FV.
**Δεν είναι γνωστό σφάλμα ως προς την ακριβή λύση.**

Για χωρική σύγκλιση πρέπει να διαπιστώσουμε επίσης ότι τα σφάλματα
του pellet και της χρονικής ολοκλήρωσης είναι αρκετά μικρά, ώστε να μην
καλύπτουν τα χωρικά. Χρειαζόμαστε σύγκλιση hotspot, ροής CO₂,
πεδίων και θερμικής απώλειας, όχι μόνο του `Ts_max`.

**Η numerical verification δεν αποτελεί experimental validation.**

## Αξονική σύγκλιση στα 5 s (8×12 → 12×12 → 16×12)

Για να συνεχίσουμε από το ήδη υπολογισμένο baseline 5 s χρησιμοποιούμε:

```powershell
uv run python run_project.py study --config configs/axial_study_5s.json --dry-run
uv run python run_project.py study --config configs/axial_study_5s.json
```

Το `configs/axial_study_5s.json` έχει:

```json
{
  "base_config": "baseline.json",
  "study": { "parameter": "reactor.Nz", "values": [8, 12, 16] },
  "reuse_simulation": "results/baseline/transient_reactor.npz",
  "output": {
    "directory": "results/axial_convergence_5s",
    "basename": "convergence"
  }
}
```

Η προαιρετική `reuse_simulation` είναι νέα δυνατότητα **μόνο για πλήρη NPZ histories
του `simulate`**. Χρειάζονται και **τα δύο**:
`results/baseline/transient_reactor.npz` και
`results/baseline/transient_reactor.json`. Το JSON πρέπει να είναι το
**αυθεντικό metadata του συγκεκριμένου NPZ**, όχι ένα χειροποίητο αντίγραφο.

Πριν από οποιοδήποτε BDF run, το πρόγραμμα ελέγχει ότι το αποθηκευμένο
configuration (εκτός από διαδρομές output) ταυτίζεται με ακριβώς ένα επίπεδο
της μελέτης και ότι χρόνοι, πεδία, σχήματα και πραγματικές FVM συντεταγμένες
είναι συμβατές. Αν τα δεδομένα δεν ταιριάζουν, **αρνείται να τα επαναχρησιμοποιήσει**.
Αν έχεις αλλάξει τις παραμέτρους του `baseline.json` μετά τη δημιουργία του
αρχικού NPZ, χρησιμοποίησε το αρχικό configuration ή αφαίρεσε το πεδίο
`reuse_simulation` από το study JSON για επανυπολογισμό και των τριών πλεγμάτων.

### Αποθήκευση προόδου

Κάθε **ολοκληρωμένο** νέο πλέγμα αποθηκεύεται στα:

```text
results/axial_convergence_5s/cases/case_001.npz
results/axial_convergence_5s/cases/case_001.json
results/axial_convergence_5s/cases/case_002.npz
results/axial_convergence_5s/cases/case_002.json
```

Αν διακοπεί η μελέτη, τρέχουμε **την ίδια εντολή** και οι ολοκληρωμένες
περιπτώσεις επαναχρησιμοποιούνται αφού πρώτα ελεγχθούν οι παράμετροι.
Δεν πρόκειται για επανεκκίνηση μέσα σε μισοτελειωμένο BDF integration· μόνο
τα **πλήρως ολοκληρωμένα** cases μπορούν να επαναχρησιμοποιηθούν.

Το τελικό `convergence.xlsx` διατηρεί χωριστές μετρικές στο τέλος των 5 s,
σφάλματα μεταξύ διαδοχικών πλεγμάτων και ογκοσταθμισμένα σφάλματα πεδίων.
Η καλύτερη διαθέσιμη αναφορά είναι το 16×12, όχι ακριβής continuum λύση.
