# Patch 10D — δομημένος Jacobian για το nonlinear spherical pellet FVM

**Εγκατάσταση πάνω στο Patch 10C**, όχι σε παλαιότερες εκδόσεις. Δεν αλλάζει η χημική κινητική, η γεωμετρία ή τα ισοζύγια.

Στο `least_squares`, αντί να προσεγγίζουμε κάθε στήλη του Jacobian του *πλήρους* pellet residual επανεκτελώντας τον υπολογισμό όλων των κελιών, συναρμολογούμε αναλυτικά τις παραγώγους της σφαιρικής FVM διάχυσης, της correction Stefan και των συνολικών ροών. Μόνο οι **τοπικές** παράγωγοι του κινητικού ρυθμού ως προς τις συγκεντρώσεις εκτιμώνται με πεπερασμένες διαφορές, διατηρώντας σταθερό το άθροισμα των συγκεντρώσεων. Περιλαμβάνεται η παράγωγος ως προς τον κοινό άγνωστο βαθμό μετατροπής του gas-film coupling. Το νέο όνομα `structured Jacobian` είναι ακριβέστερο από το `fully analytic Jacobian`.

## Ρυθμίσεις

`pellet_fvm_fast_jacobian=False` (default, ακριβώς η παλιά λειτουργία). `True` ενεργοποιεί τον νέο Jacobian. Το `pellet_fvm_fast_kinetics=True` του Patch 10C παραμένει προεπιλογή. Χωρίς warm-start, cross-time cache ή stateful approximation: τα RHS calls παραμένουν ντετερμινιστικά.

## Windows PowerShell

```powershell
cd C:\Users\georg\Downloads\methanation_reactor
Expand-Archive -Path ..\methanation_stage10D_patch.zip -DestinationPath . -Force
uv run python -m unittest tests.test_transient_pellet_fvm tests.test_transient_pellet_fvm_coupled tests.test_transient_pellet_fvm_fast tests.test_transient_pellet_fvm_jacobian -v
uv run python run_transient_stage10d.py
uv run python run_transient_stage10d.py --film
```

Για σύγκριση *πλήρων* 2×2 BDF:

```powershell
uv run python run_transient_stage10d.py --full
uv run python run_transient_stage10d.py --film --full
```

Αν υπάρχουν υπερβολικές διακυμάνσεις στη διάρκεια, προαιρετικά πριν από τις εντολές:

```powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
```

Πειραματική **μόνο τοπική** μέτρηση 3×3: `uv run python run_transient_stage10d.py --film --grid 3`. **Δεν έχει ολοκληρωθεί το full 3×3 BDF benchmark**, επομένως μην αυξήσεις τη διάρκεια ή το πλέγμα χωρίς προφίλ επιδόσεων. Τα JSON αποθηκεύονται ανά μοντέλο/πλέγμα στο `results/stage10d_jacobian_film_2x2.json`, `results/stage10d_jacobian_nofilm_2x2.json`, κτλ.

## Αποτελέσματα verification

21 targeted tests (10A, 10B, 10C, 10D) OK. Jacobian (pellet, film+pellet) έναντι ανεξάρτητου full-residual finite difference: σχετικό σφάλμα ~1e-8 στο δοκιμαστικό πεδίο. Οι τελικές λύσεις, το RHS και οι πηγές θερμότητας/ειδών συμφωνούν έως αριθμητική ακρίβεια.

Τοπικές 2×2 δοκιμές: περίπου 3–4× ταχύτερα, μεταβλητό ανά εκτέλεση. Full 2×2 BDF (περιβάλλον ελέγχου, 1 thread): ~16.9→4.2 s χωρίς film, ~13.7→4.4 s με film, ίδια nfev=12 και μέγιστη διαφορά θερμοκρασίας <=5e-13 K. Σε 3×3 **τοπική** δοκιμή film: ~1.69→0.51 s. Αυτές δεν εγγυώνται ανάλογο scaling σε μεγάλα πλέγματα. Η πλήρης ιστορική test suite ξεπέρασε το όριο χρόνου· **δεν** δηλώνεται επιτυχής.

## Όρια φυσικής

Quasi-steady isothermal pellet, ίσα pore diffusivities, απλοποιημένο Stefan correction, χωρίς pellet thermal gradients/storage, unvalidated EOS/Ergun/interface-energy closure, χωρίς πειραματικό validation ή spatial convergence. Το νέο patch αλλάζει μόνο τον τρόπο υπολογισμού του τοπικού Jacobian, όχι τη φυσική.
