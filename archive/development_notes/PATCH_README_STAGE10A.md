# Patch 10A — ανεξάρτητο nonlinear spherical pellet FVM (verification)

## Εγκατάσταση

Εγκαθίσταται επάνω στην **συμβατή με Patch 8.2 έκδοση του Patch 9** (`methanation_stage9_compatible_8_2.zip`). Δεν χρειάζεται ούτε πρέπει να ξαναεγκαταστήσεις το παλιό `methanation_stage9_patch.zip`.

Στο PowerShell, εφόσον το ZIP έχει κατέβει στο Downloads:

```powershell
cd C:\Users\georg\Downloads\methanation_reactor
Expand-Archive -Path ..\methanation_stage10A_pellet_fvm.zip -DestinationPath . -Force
uv run python -m unittest discover -s tests -p "test_transient*.py" -v
uv run python run_pellet_fvm_stage10.py
```

Αναμένονται `Ran 86 tests`, `OK` και αρχεία:
`results/stage10_pellet_fvm_benchmark.json`, `.npz`.

## Τι υλοποιήθηκε

Ξεχωριστός στατικός ισόθερμος σφαιρικός pellet FVM solver:

- Ακτινικές κυλινδρο/σφαιρικές γεωμετρικές ροές με σφαιρικές επιφάνειες A(r)=4πr² και όγκους κελύφους.
- Μη γραμμική κινητική μεθανίωσης του υπάρχοντος project, αξιολογούμενη σε κάθε κέλυφος.
- Όλα τα species σε σταθερό ολικό C=P/(RT_s), με ίσους D_eff και απλό Stefan molar-flux correction:
  N_i=-D_eff dC_i/dr + y_i N_total,
  (1/r²)d(r² N_total)/dr=(sum ν_i) r_reaction.
- Στο κέντρο: συμμετρία/μηδενική ροή. Στην εξωτερική επιφάνεια: δεδομένο C_i,surface.
- Όλα τα τοπικά και συνολικά ισοζύγια μετρώνται σε mol/m³-pellet/s και mol/m²-pellet/s.

Για τη δοκιμή πρώτης τάξης με φ=2, το ακριβές η=0.80597208. Ο νέος FVM δίνει 0.79655389 (6 κελιά), 0.80358351 (12), 0.80537277 (24), με σύγκλιση προς το ακριβές αποτέλεσμα.

Για τη μη γραμμική κινητική και τις ίδιες αρχικές συνθήκες του Stage 9 με D_eff=1e-7 m²/s και διάμετρο pellet=2 mm:
- η_Thiele_surr=0.8151519
- η_FVM=0.8660620 (4 κελιά), 0.8751141 (8), 0.8768788 (12).
- Οι μέσοι ρυθμοί FVM: 27.581536, 27.869817, 27.926020 mol/(m³ καταλύτη·s).
- Το η του Stage 9 ΔΕΝ είναι exact reference για τη μη γραμμική κινητική. Η σύγκριση αφορά διαφορετικές υποθέσεις.

## Σημαντικοί περιορισμοί

Αυτό το patch **δεν τροποποιεί τον 2D transient solver** και **δεν ενεργοποιεί** υπολογισμό FVM μέσα σε κάθε 2D κελί. Η εξωτερική μεταφορά film δεν συνδέεται ακόμη με το νέο BVP: οι επιφανειακές συγκεντρώσεις είναι προκαθορισμένες (Dirichlet). Σταθερή θερμοκρασία σε ολόκληρο το pellet, χωρίς αποθήκευση, χωρίς μεταβολή πίεσης στους πόρους. Ίσο D_eff για όλα τα είδη και απλοποιημένη mixture-averaged Stefan σχέση, όχι Maxwell–Stefan/Dusty Gas transport. Απαιτούνται επιπλέον validation, parametric studies και σύζευξη.

Το νέο module μπορεί να χρησιμοποιηθεί για να επαληθεύσουμε σε απομονωμένο, οικονομικό πρόβλημα την επίλυση μη γραμμικής ενδοσωματιδιακής διάχυσης πριν συνδέσουμε την κάθε BDF RHS αξιολόγηση με τέτοιο BVP.

## Αρχεία

- `src/models/reactor_2d/solvers/transient/_pellet_fvm.py`: ο νέος solver.
- `tests/test_transient_pellet_fvm.py`: επτά tests FVM, stoichiometry, κλειστό κύκλο μάζας, analytical sphere, nonlinear kinetics και οριακές περιπτώσεις.
- `run_pellet_fvm_stage10.py`: standalone reproducible study.
