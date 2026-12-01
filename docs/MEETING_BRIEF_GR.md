# Συνάντηση με επιβλέποντα — Σύνοψη προόδου

## Αντικείμενο

Ανάπτυξη μοντέλου **2D αξονοσυμμετρικού transient packed-bed reactor** με αντιστρεπτή μεθανοποίηση CO₂, διφασική ενέργεια αερίου/στερεού, interphase film και διάχυση μέσα σε σφαιρικό καταλυτικό pellet.

## Τι έχει υλοποιηθεί

1. Ισοζύγια για gas-phase species, ενέργεια αερίου και στερεού, κύλινδρος με αξονική–ακτινική διακριτοποίηση FVM και Robin ψύξη στο τοίχωμα.
2. Καταστατική quasi-steady Ergun/EOS, εξώθερμη αντιστρεπτή κινητική, gas–solid interface με μεταφορά μάζας/θερμότητας, σφαιρικό FVM pellet ανά κελί αντιδραστήρα.
3. Συναρμογή σε stiff ODE με method of lines και adaptive SciPy BDF. Επιτάχυνση επαναλαμβανόμενης τοπικής pellet επίλυσης, ειδική δομή Jacobian και warm starts.
4. Εσωτερικοί έλεγχοι FV ισοζυγίων, independent analytical wall-cooling benchmark, καμπύλες convergence ως προς `Nz`, `Nr`, pellet shells και time tolerances, conservative projection.
5. Ενιαία επιστημονική διεπαφή `run_project.py` και JSON configs· αρχεία εκτέλεσης/ελέγχου διαχωρισμένα από τον solver.
6. Αυτόματο report με 2D FVM χάρτες, χρονικές καμπύλες, προφίλ, Robin wall flux και sampled nonlinear pellet kinetics. Παράγεται και offline από προηγούμενα αποτελέσματα χωρίς νέα BDF προσομοίωση.

## Ενδεικτικό αποτέλεσμα ήδη εκτελεσμένης προσομοίωσης

**Παρακάτω αναφέρονται οι τιμές από την προγενέστερη προσομοίωση που εκτελέστηκε με τον αρχικό αριθμητικά ισοδύναμο builder — όχι νέα εκτέλεση από το παρόν ZIP.**

- Πλέγμα αντιδραστήρα: `Nz=8`, `Nr=12`, radial stretch `p=2`; 6 pellet shells, film ON, BDF.
- Μετά 1 s: `Ts,max ≈ 557.718 K`, `Tg,max ≈ 556.977 K`, μέγιστος pellet rate `≈31.035 mol/(m³cat·s)`.
- Μετά 5 s: `Ts,max ≈ 601.448 K`, `Tg,max ≈ 598.159 K`, μέγιστος pellet rate `≈60.493 mol/(m³cat·s)`.
- Στα 5 s: inlet CO₂ flux `≈0.040000 mol/s`, outlet `≈0.022289 mol/s`, reaction consumption `≈0.018579 mol/s`, CO₂ inventory derivative `≈−0.000867 mol/s`. Ισοζύγιο κλείνει αλγεβρικά.
- Το στιγμιαίο *CO₂ boundary deficit* είναι `≈44.28%`, ενώ η πραγματική στιγμιαία reaction-consumption fraction (normalized by feed) είναι `≈46.45%`. **Δεν είναι ίσες στο transient** λόγω μεταβολής αποθήκευσης.
- Η μέγιστη θερμοκρασία αυξάνεται με επιταχυνόμενο ρυθμό ως τα 5 s. Αυτή η ένδειξη **δεν αποδεικνύει μόνη της thermal ignition / runaway**.

## Επιστημονικές εκκρεμότητες (να συζητηθούν)

- Χωρική/χρονική σύγκλιση στους μεγαλύτερους φυσικούς χρόνους με εντονότερες θερμοκρασιακές κλίσεις.
- Επικύρωση κινητικής, transport coefficients και μοντέλου έναντι ανεξάρτητων δεδομένων.
- Έλεγχος quasi-steady pellet assumption έναντι πραγματικού χρόνου diffusion.
- Προσεκτική ανάλυση θερμικού feedback, ενδεχομένως φυσικά/μαθηματικά steady branches και ignition behavior.
- Επέκταση του υδροδυναμικού μοντέλου μόνο εφόσον δικαιολογείται από το ερευνητικό ζητούμενο.

## Προτεινόμενη παρουσίαση 5 λεπτών

1. **Στόχος:** φυσική του αντιδραστήρα και ερευνητικό ερώτημα.
2. **Δομή:** `run_project.py` → configuration → solver → diagnostics.
3. **Εξισώσεις:** conservation + boundary/film/pellet coupling.
4. **Επαλήθευση:** benchmark, mass/energy closure, convergence.
5. **Αποτελέσματα:** T(t), CO₂ budget, hot spot και ανοιχτά ζητήματα προς συμβουλή.

**Εικόνες για επίδειξη:** `results/baseline/report/01_temperature_history.png`, `03_reaction_rate_samples.png`, `05_final_2d_maps.png` και το `report/REPORT.md`. Δημιουργούνται αυτόματα μετά από simulation ή χωρίς νέα προσομοίωση με `uv run python run_project.py report --input results/baseline/transient_reactor.npz`.

Τα παλιά αποτελέσματα και εικόνες πρέπει να αντιγραφούν χειροκίνητα στον νέο φάκελο `results/` εφόσον θέλεις να τα παρουσιάσεις. Το αρχικό upload αποκλείει αποτελέσματα και cache.
