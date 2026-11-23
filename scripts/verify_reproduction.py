"""Compare an independent fixed-config training run with the shipped evidence."""
import json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
original=json.loads((root/'artifacts/report.json').read_text())
repeated=json.loads((root/'verification/reproduced/report.json').read_text())
for key in ['configuration','split']:
    assert original[key]==repeated[key], f'{key} changed'
assert original['dataset']['sha256']==repeated['dataset']['sha256']
for family in ['evaluation','baseline']:
    for key,value in original[family].items():
        if key=='confusion_matrix':assert value==repeated[family][key]
        else:assert abs(value-repeated[family][key])<1e-10
print('Reproduced identical split, confusion matrices, baseline and metrics.')
