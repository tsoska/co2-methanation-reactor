# Patch 8.2 — διακριτές ενθαλπίες διεπιφάνειας + EOS pressure-storage audit

**Εγκατάσταση ΜΟΝΟ πάνω σε Patch 8.1. Μην έχεις εγκαταστήσει Patch 9.**

## Στόχος

Το Patch 8.1 έδειξε ότι οι δύο προηγούμενοι τρόποι κατανομής της χημικής ενέργειας παράγουν διαφορετικές θερμοκρασίες, παρότι αμφότεροι διατηρούν συνολική ενέργεια. Το Patch 8.2 προσθέτει *μία τρίτη, σαφώς ορισμένη παραδοχή μεταφοράς ενθαλπίας ειδών* και διαγνωστικό της μεταβολής πίεσης. Δεν ισχυρίζεται μοναδική ή πειραματικά επικυρωμένη closure.

### Χημικά είδη

Για κάθε τοπική πηγή ειδών `S_i` [mol/(m³ bed·s)]:

- `S_i < 0`: το είδος απομακρύνεται από το αέριο για να αντιδράσει στο στερεό. Επιλέγουμε **ενθαλπία αερίου** `h_i(Tg)`.
- `S_i > 0`: το είδος παράγεται στην επιφάνεια και εισέρχεται στο αέριο. Επιλέγουμε **ενθαλπία καταλύτη** `h_i(Ts)`.

Άρα

```
E_interface,g = sum_i( S_i * (h_i(Ts) if S_i>=0 else h_i(Tg)) )
E_interface,s = -E_interface,g
```

Οι αρνητικές πηγές species φέρουν φυσικά αρνητική ενέργεια, ενώ οι θετικές θετική. **Δεν** προσθέτουμε επιπλέον `-DeltaH * r` στο solid, γιατί θα μετρούσαμε δύο φορές την αντίδραση: οι ενθαλπίες περιλαμβάνουν τις ενθαλπίες σχηματισμού.

Αυτό είναι «donor-temperature» approximation. Δεν λύνει την τοπική κατανομή θερμοκρασίας μέσα στο film ή την ακριβή ενέργεια προσρόφησης/εκρόφησης. Το `gas_solid_heat_transfer_W_m3_K` παραμένει ένας *ανεξάρτητος* εξιδανικευμένος συντελεστής αισθητής ανταλλαγής θερμότητας. Στο όριο `Tg=Ts` η νέα επιλογή συμπίπτει με την `enthalpy` του Patch 8.1. Εάν αντιστραφεί η αντίδραση, οι θερμοκρασίες προέλευσης επιλέγονται με βάση το πραγματικό πρόσημο `S_i`, όχι με σταθερό species list.

### Εξισώσεις αποθήκευσης και πίεση

Ο αριθμητικός solver αποθηκεύει **την εσωτερική ενέργεια του αερίου**, ανά μονάδα όγκου κλίνης:

```
Ug = eps * sum_i(C_i * u_i(Tg)),   u_i=h_i-R*Tg
```

Και χρησιμοποιεί μεταφορά **ενθαλπίας** κατά μήκος των FVM εδρών. Η μορφή σε gas enthalpy inventory είναι αλγεβρικά ισοδύναμη:

```
Hg = eps * sum_i(C_i * h_i(Tg)) = Ug + eps*P,
P = R*Tg*sum_i(C_i),
dUg/dt = dHg/dt - eps*dP/dt.
```

Το νέο audit υπολογίζει και τους τρεις ρυθμούς απευθείας από τα `dC_i/dt, dTg/dt` και εμφανίζει την υπολειμματική διαφορά. Ο όρος `eps*dP/dt` **δεν προστίθεται ξανά** ως πηγή στο διακριτοποιημένο `Ug`, διότι θα υπήρχε double counting. Αυτό δεν αποτελεί επίλυση ορμής/ιξώδους διάχυσης, και δεν περιλαμβάνει μηχανική ενέργεια της ροής ή ανεξάρτητη διακριτοποίηση radial pressure work.

### Επιλογές

```
reaction_energy_split="internal"         # προηγούμενο, default/backwards compatible
reaction_energy_split="enthalpy"         # Patch 8.1, all at Ts
reaction_energy_split="donor_enthalpy"   # ΝΕΟ Patch 8.2
```

**Το default παραμένει `internal`.** Στα συγκριτικά runs το νέο μοντέλο επιλέγεται ρητά. Δεν αναγράφεται ως «proved physical model».

## Εγκατάσταση / έλεγχοι σε Windows PowerShell

```powershell
cd C:\Users\georg\Downloads\methanation_reactor
Expand-Archive -Path ..\methanation_stage8_2_patch.zip -DestinationPath . -Force
uv run python -m unittest discover -s tests -p 'test_transient*.py' -v
uv run python run_energy_closure_patch82.py
```

Αναμένονται **68 tests OK** και δύο output files:

- `results/patch82_energy_closure_comparison.json`
- `results/patch82_energy_closure_comparison.npz`

Τα tests περιλαμβάνουν 6 νέα checks: πρόσημα / θερμοκρασίες προέλευσης (μαζί με αντίστροφη αντίδραση), ομοιόθερμο όριο, ενεργειακή συντήρηση σε film ON/OFF, μετρήσιμο όρο `eps*dP/dt`, μη αντιδρών όριο, κλειστό reacting όριο.

## Δείγμα αποτελεσμάτων σε 8×4, 0.05 s, film OFF

| Split | Tg max [K] | Ts max [K] | min(Ts-Tg) [K] |
|---|---:|---:|---:|
| internal | 551.07132878 | 550.43150979 | -0.9114071 |
| enthalpy | 550.12307126 | 550.44817657 | 0.0263091 |
| donor_enthalpy | 550.12718644 | 550.44811469 | 0.0261638 |

Στο κλειστό reacting case η νέα επιλογή δίνει Tg max≈549.0692 K, Ts max≈550.4367 K. Η αρχική ψύξη του αερίου δεν αποδεικνύει από μόνη της λάθος: το μοντέλο επιτρέπει μεταφορά ενθαλπίας ειδών αερίου→στερεού και αντίστροφα.

## Εκκρεμότητες (σημαντικές για διπλωματική)

1. Μοντέλο διεπιφανειακής μάζας και ενέργειας που να προκύπτει από resolved film/particle PDEs αντί από donor-temperature assumption.
2. Πλήρης δυναμική σύζευξη πίεσης, ορμής, μηχανικής διάχυσης και dissipation, ή ρητή τεκμηρίωση παραλείψεων για reduced-order Ergun.
3. Μελέτη σύγκλισης 2D για τη συνολική λύση, όχι μόνο για τον ακτινικό FVM τελεστή.
4. Validation με πειραματικές θερμοκρασίες/conversion και μετρημένες παραμέτρους κινητικής/μεταφοράς.

## Βιβλιογραφία / πρότυπα μοντέλων

- [IDAES Fixed Bed 1D](https://idaes-pse.readthedocs.io/en/stable/reference_guides/model_libraries/gas_solid_contactors/unit_models/fixed_bed_1D.html): διαφορετικά αέρια και στερεά ισοζύγια ενέργειας, συμμετρική μεταφορά θερμότητας, χρήση Ergun.
- [Cantera Reactor Interactions](https://www.cantera.org/stable/reference/reactors/interactions.html): species source/sink από surface chemistry και ενεργειακές αλληλεπιδράσεις.

Οι πηγές αυτές δεν αποδεικνύουν ειδικά τη donor-temperature closure που επιλέγουμε· προσφέρονται ως ανεξάρτητες αναφορές για την ανάπτυξη ενός επόμενου resolved interface model.
