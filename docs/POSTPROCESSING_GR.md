# Postprocessing και research report του transient reactor

Αυτός ο φάκελος αφορά την **ενοποιημένη** έκδοση του reactor και δεν αποτελεί νέα αλλαγή φυσικού μοντέλου. Το `simulate` αποθηκεύει πρώτα τα πλήρη αριθμητικά πεδία σε `.npz` και τα τελικά διαγνωστικά σε `.json`. Κατόπιν καλεί το ίδιο εργαλείο αναφοράς που είναι διαθέσιμο και ανεξάρτητα ως `report`.

## Εντολές

Για **ήδη αποθηκευμένο** run στα 5 s:

```powershell
uv run python run_project.py report --input results/baseline/transient_reactor.npz
```

Για άλλη τοποθεσία αποτελεσμάτων:

```powershell
uv run python run_project.py report --input "results/experiment_a/transient_reactor.npz" --output-dir "results/experiment_a/figures"
```

Για επιλογή αριθμού χρονοστιγμών και audits:

```powershell
uv run python run_project.py report --input results/baseline/transient_reactor.npz --kinetic-samples 15 --audit-samples 3
```

Το `--kinetic-samples 0` παραλείπει τόσο τους υπολογισμούς κινητικής όσο και τα ακριβότερα energy audits. Το `--no-plots` παραλείπει τις εικόνες, αλλά εξακολουθεί να παράγει τα αριθμητικά αρχεία JSON/NPZ/XLSX/Markdown.

Για **νέα** προσομοίωση, το `simulate` καλεί αυτόματα την παραγωγή αναφοράς:

```powershell
uv run python run_project.py simulate --config configs/baseline.json
```

**Προσοχή:** η εντολή `simulate` επαναλαμβάνει την BDF προσομοίωση από t=0. Εάν έχεις τα αποτελέσματα ήδη, χρησιμοποίησε μόνο `report`.

## Παραγόμενα αρχεία (δύο Excel, χωρίς διπλό history)

| Θέση | Περιεχόμενο |
|---|---|
| `results/<run>/transient_reactor_history.xlsx` | **Το μοναδικό χρονικό Excel**: θερμοκρασίες, mean/max, hotspots, ροές CO₂, αποθήκευση CO₂, wall heat. Στο `report` ενημερώνεται και με τα πλήρη FVM diagnostics. |
| `results/<run>/report/reactor_report.xlsx` | Τα μη χρονικά δεδομένα σε φύλλα `Summary`, `Final Axial`, `Final Cells`, `Final Radial`, `Kinetic Samples` και `Energy Audits` (τα δύο τελευταία μόνο αν γίνεται sampling). Δεν έχει δεύτερο φύλλο `Time History`. |
| `results/<run>/transient_reactor.npz` και `.json` | Αποθηκευμένες καταστάσεις και τεκμηρίωση της προσομοίωσης. Να διατηρούνται και τα δύο. |
| `report/REPORT.md`, `report_summary.json` | Αριθμητική σύνοψη, φυσική ερμηνεία και δείγματα balances. |
| `report/01_...png` έως `07_...png` | Χρονικά διαγράμματα, FVM πεδία και αξονικά/ακτινικά προφίλ (με `--no-plots` παραλείπονται). |
| `legacy_csv/` | Αν υπάρχουν CSV από προηγούμενες εκδόσεις, μεταφέρονται εδώ ως αντίγραφα ιστορικού. Δεν διαγράφονται. |

Τα προηγούμενα `time_history.csv`, `final_axial_profiles.csv`, `final_cells.csv`,
`sampled_kinetics_and_co2_budget.csv` **δεν δημιουργούνται πλέον** από το report.
Τα ίδια δεδομένα βρίσκονται στα κατάλληλα φύλλα του `reactor_report.xlsx`,
εκτός από το χρονικό ιστορικό, που βρίσκεται αποκλειστικά στο
`transient_reactor_history.xlsx`.

Τα Excel περιέχουν **πραγματικά αριθμητικά κελιά**, όχι κείμενο με τελεία/κόμμα
που ερμηνεύεται ανάλογα με τις τοπικές ρυθμίσεις του Excel.

## Φυσική ερμηνεία και αριθμητική συνέπεια

- Η εξώθερμη αντίδραση είναι `CO₂ + 4H₂ ⇌ CH₄ + 2H₂O`.
- Οι **2D χάρτες** χρησιμοποιούν τα φυσικά όρια των FVM κυψελίδων (με μη ομοιόμορφο ακτινικό πλέγμα). Δεν γίνεται smoothing ή interpolation.
- Το `wall_heat_loss_W` είναι **θετικό όταν η θερμότητα εξέρχεται προς το τοίχωμα** και υπολογίζεται από την ίδια διακριτή συνθήκη Robin όπως ο solver.
- Οι συγκεντρώσεις αφορούν το κενό αερίου του bed, όχι τιμές μέσα στο pellet.
- Στο transient ισχύει: `CO₂ inlet - CO₂ outlet = CO₂ reaction consumption + d(CO₂ inventory)/dt`. Συνεπώς το **boundary deficit δεν είναι η καθαρή μετατροπή λόγω χημικής αντίδρασης**.
- Οι πραγματικοί instantaneous reaction rates και οι semidiscrete derivatives χρειάζονται την πλήρη nonlinear pellet επίλυση. **Επανυπολογίζονται μόνο στις επιλεγμένες χρονοστιγμές**, από τον ίδιο μηχανισμό kinetic + film + pellet coupling. Το υπόλοιπο history δεν παριστάνει επακριβώς γνωστό το reaction source.
- Η `dTs_max_dt_K_s` είναι αριθμητική παράγωγος της μέγιστης θερμοκρασίας που ενδέχεται να μετακινείται σε διαφορετικό κελί — **όχι** τοπική παράγωγος σε σταθερό `(z,r)`.
- Τα energy audits δίνουν *αλγεβρικό έλεγχο των διακριτών εξισώσεων*, όχι πειραματική επικύρωση.
- Το `report` ανακατασκευάζει τον solver **με τις τρέχουσες εργοστασιακές φυσικές παραμέτρους**. Αν αλλάξουν τα σταθερά φυσικά δεδομένα στο `reactor_factory.py`, χρειάζεται νέο audit/έλεγχος συμβατότητας πριν αναλυθούν παλιά NPZ — τα configuration JSON δεν περιέχουν ακόμη όλες τις τιμές κινητικής, γεωμετρίας και μεταφοράς.

## Αξιοπιστία για παρουσίαση

Για τον επιβλέποντα προτείνεται ως αρχικό πακέτο: `01_temperature_history.png`, `03_reaction_rate_samples.png`, `05_final_2d_maps.png`, `REPORT.md`, και το `docs/MEETING_BRIEF_GR.md`. Οι καμπύλες και οι χάρτες είναι **αποτελέσματα προσομοίωσης**, όχι πειραματικά δεδομένα, και δεν αρκούν για να χαρακτηριστεί thermal ignition/runaway ή να αποδειχθεί grid independence στα 5 s.

## Αυτόματο Excel

Η `simulate` δημιουργεί πάντοτε `*_history.xlsx` με αριθμητικές τιμές
και, αν εκτελείται report, το `report/reactor_report.xlsx` με πολλά φύλλα.
Οι μέσες θερμοκρασίες προκύπτουν από πραγματικά FVM volumes σε όλα τα
αξονικά και ακτινικά κελιά. Η μορφοποίηση δεν αλλάζει την τιμή τους.
Η `report` μπορεί να ξαναδημιουργήσει τα δύο XLSX και τα plots από το υπάρχον NPZ
**και το αντίστοιχο JSON**, χωρίς νέα χρονική ολοκλήρωση. Τα παλιά CSV
μετακινούνται στο `legacy_csv/`, αν υπάρχουν. Δεν διαγράφονται.
