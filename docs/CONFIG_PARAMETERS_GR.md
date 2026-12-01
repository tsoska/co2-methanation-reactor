# Παράμετροι του `configs/baseline.json`

Το `baseline.json` είναι **είσοδος του solver**.  Αντίθετα, τα JSON μέσα στο
`results/` είναι **αποθηκευμένα metadata / postprocessing**. Δεν τα αλλάζουμε
μετά την προσομοίωση: έτσι θα δημιουργούσαμε ασυμφωνία με το αντίστοιχο NPZ.

Η νέα έκδοση εκθέτει φυσικές και αριθμητικές παραμέτρους στο ίδιο JSON.
Η προεπιλεγμένη περίπτωση αναπαράγει τις προηγούμενες τιμές του project.

| Ομάδα | Κλειδί | Τι σημαίνει | Προεπιλογή |
|---|---|---|---:|
| `reactor` | `Nz`, `Nr`, `radial_stretch_power` | Αξονικά/ακτινικά FV κελιά και εκθετική πύκνωση κοντά στο τοίχωμα | 8, 12, 2 |
| `reactor` | `length_m`, `diameter_m` | Μήκος και εσωτερική διάμετρος packed bed, m | 2, 0.025 |
| `reactor` | `bed_porosity` | Κενό κλάσμα κλίνης | 0.42 |
| `reactor` | `particle_diameter_m` | Διάμετρος κόκκου για Ergun/transport, m | 0.002 |
| `feed` | `pressure_bar` | Ονομαστική αρχική πίεση/πίεση αναφοράς Ergun (bar) | 20 |
| `feed` | `temperature_K` | Θερμοκρασία αερίου τροφοδοσίας και αρχική θερμοκρασία αερίου, K | 550 |
| `feed` | `total_molar_flow_mol_s` | Συνολική γραμμομοριακή παροχή τροφοδοσίας, mol/s | 0.2 |
| `feed` | `mole_fractions` | Κλασματικές συστάσεις CO2, H2, CH4, H2O, N2 — άθροισμα 1 | 0.20, 0.78, 0, 0, 0.02 |
| `cooling` | `temperature_K` | **Επιβαλλόμενη σταθερή θερμοκρασία τοιχώματος** στο Robin closure, K | 500 |
| `cooling` | `wall_heat_transfer_W_m2_K` | Συντελεστής συναγωγής/τοίχωμα Robin, W/(m² K) | 350 |
| `pellet` | `shells` | Ακτινικά FV shells στον quasi-steady pellet solver | 6 |
| `pellet` | `film_mass_transfer` | Ενεργοποίηση αντίστασης εξωτερικής μεταφοράς μάζας | true |
| `pellet` | `effective_diffusivity_m2_s` | Ενεργός διαχυτότητα στο καταλυτικό pellet, m²/s | 1e-7 |
| `pellet` | `gas_solid_mass_transfer_m_s` | Συντελεστής μεταφοράς μάζας εξωτερικού film, m/s (μόνο αν film=true) | 0.002 |
| `thermal` | `initial_solid_temperature_K` | Αρχική θερμοκρασία καταλύτη, K | 550 |
| `thermal` | `gas_solid_heat_transfer_W_m3_K` | Ογκομετρικός συντελεστής ανταλλαγής gas-solid, W/(m³-bed K) | 1e5 |
| `kinetics` | `catalyst_density_kg_m3` | Πυκνότητα καταλύτη (ισχύον μοντέλο), kg/m³ | 1244 |
| `kinetics` | `k0_mol_per_m3_s_atm_order` | Προεκθετικός παράγοντας *της υφιστάμενης κινητικής* | 18000 |
| `kinetics` | `activation_energy_J_mol` | Ενέργεια ενεργοποίησης, J/mol | 70000 |
| `kinetics` | `reaction_order` | Τάξη αντίδρασης στο υφιστάμενο μοντέλο | 0.15 |
| `kinetics` | `reversible` | Ενεργοποίηση αντίστροφου όρου κινητικής | true |
| `boundary` | `inlet_flow_mode` | `fixed_molar_flow` ή `fixed_pressure` | fixed_molar_flow |
| `boundary` | `outlet_pressure_bar` | Προδιαγεγραμμένη πίεση εξόδου ή `null` για εκτίμηση αρχικοποίησης Ergun | null |
| `time` | `t_end_s`, `outputs`, `rtol`, `atol`, `max_step_s` | Τελικός χρόνος, πλήθος αποθηκευμένων στιγμών, BDF tolerances, όριο βήματος | 5, 81, 1e-5, 1e-7, null |
| `output` | `directory`, `basename` | Διαδρομή και πρόθεμα για όλα τα αποτελέσματα | results/baseline, transient_reactor |

## Δύο σημαντικές φυσικές επισημάνσεις

1. Το `cooling.temperature_K` είναι η **σταθερή θερμοκρασία αναφοράς της συνοριακής
   συνθήκης Robin**. Δεν προσομοιώνεται δυναμικά ψυκτικό ρευστό με μεταβαλλόμενη
   θερμοκρασία κατά μήκος ενός jacket. Αν θέλουμε τέτοιο μοντέλο, χρειάζεται νέα
   εξίσωση ενέργειας ψυκτικού/κατάλληλο coupling, όχι μόνο ένα νέο JSON πεδίο.
2. Στη λειτουργία **`fixed_molar_flow`**, το `feed.pressure_bar` είναι η αρχική
   ονομαστική πίεση/αναφορά αρχικοποίησης. Ο solver λύνει τη **στιγμιαία πίεση εισόδου**
   αλγεβρικά ώστε να επιβάλει την παροχή· συνεπώς **δεν επιβάλλουμε ταυτόχρονα
   σταθερή πίεση εισόδου και παροχή**. Στο `fixed_pressure` χρησιμοποιείται
   ως σταθερό inlet pressure.

## Παράδειγμα παραμετρικής μελέτης ψύξης

1. Αντέγραψε `configs/baseline.json` σε `configs/cooling_480.json`.
2. Στο νέο JSON, άλλαξε `cooling.temperature_K` από `500.0` σε `480.0`.
3. Άλλαξε επίσης `output.directory` από `results/baseline` σε `results/cooling_480`.
4. Εκτέλεσε:

   ```powershell
   uv run python run_project.py simulate --config configs/cooling_480.json
   ```

Τα νέα NPZ, JSON, δύο XLSX και τα PNG θα ανήκουν **μόνο** στη νέα εκτέλεση.
Διατηρούμε το baseline ανέπαφο ώστε να μπορούμε να συγκρίνουμε αριθμητικά.

## Παλιά configs, αναφορές και studies

- Τα παλιά simulation JSON (π.χ. `smoke.json`, αποθηκευμένο `transient_reactor.json`
  μιας προηγούμενης προσομοίωσης) διαβάζονται με τις ιστορικές φυσικές default
  τιμές όταν λείπουν οι νέες ομάδες. Αυτό διατηρεί την αναπαραγωγιμότητα.
- Το offline `report` ξαναχτίζει **ακριβώς την ίδια διαμόρφωση** από το
  αποθηκευμένο configuration JSON και το NPZ· δεν επιτρέπεται να διαβάζει
  ανεξάρτητο / τροποποιημένο `baseline.json`.
- Το `configs/grid_study.json` χρησιμοποιεί πλέον `base_config` (π.χ.
  `configs/baseline.json`) και **την ίδια validated physics διαμόρφωση** με τη
  λειτουργία `simulate`, μεταβάλλοντας μόνο τη διάσταση/ανοχή που καθορίζεται
  στο `study.parameter`. Οδηγίες στο `docs/CONVERGENCE_STUDIES_GR.md`.
  Η ιστορική μορφή study διατηρείται αναγνώσιμη για παλαιά αρχεία.
- Οι υπόλοιπες λεπτομέρειες μοντέλου, constitutive correlations και κλεισίματα
  **δεν** έγιναν όλα JSON-configurable. Η τροποποίηση φυσικών τιμών δεν υποκαθιστά
  verification/validation για το νέο φυσικό καθεστώς λειτουργίας.
