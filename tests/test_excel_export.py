"""Excel files must have numerical data regardless of the OS decimal separator."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from src.postprocessing.excel_export import write_numeric_workbook, write_csv_workbook


class ExcelExportTests(unittest.TestCase):
    def test_numeric_cells_and_multiple_sheets(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'output.xlsx'
            write_numeric_workbook(path, {
                'Temperatures': {'time_s':[0, 1.0625], 'Tg_mean_K':[550.0, 556.1234], 'Ts_mean_K':[550.0, 557.1]},
                'Metrics': {'name':['rate', 'CO2 error'], 'value':[60.493205, 1.23e-12]},
            })
            book = load_workbook(path,read_only=False,data_only=True)
            ws = book['Temperatures']
            self.assertEqual(ws['B2'].value,550.0)
            self.assertEqual(ws['A3'].value,1.0625)
            self.assertEqual(ws['C2'].value,550.0)
            self.assertEqual(ws['B3'].data_type,'n')
            self.assertEqual(ws.freeze_panes,'A2')
            self.assertEqual(book['Metrics']['B3'].value,1.23e-12)
            book.close()

    def test_convergence_csv_to_xlsx_preserves_text_and_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'convergence.csv'
            path.write_text('study,level,case_id,Tg_max_K,energy_budget_defect_W\nreactor,8x12,run_1,550.5,1.2e-12\n',encoding='utf8')
            write_csv_workbook(path)
            book=load_workbook(path.with_suffix('.xlsx'),read_only=True,data_only=True)
            ws=book['Convergence']
            self.assertEqual(ws['B2'].value,'8x12')
            self.assertEqual(ws['D2'].value,550.5)
            self.assertEqual(ws['E2'].value,1.2e-12)
            book.close()


if __name__=='__main__':
    unittest.main()
