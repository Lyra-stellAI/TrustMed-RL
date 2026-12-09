"""Refresh the v4 name views while preserving the published imaging name revisions."""
import csv
import io
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

folder = Path(__file__).resolve().parent
source = folder / 'L1_L2_L3_selectable_orders.csv'
with source.open(encoding='utf-8-sig', newline='') as stream:
    original = list(csv.DictReader(stream))
rows = sorted(
    [{'L1': r['L1'], 'L2': r['L2'], 'L3': r['L3_name']} for r in original],
    key=lambda r: (r['L1'].casefold(), r['L2'].casefold(), r['L3'].casefold()),
)
assert len(rows) == 1609, f'Unexpected source count: {len(rows)}'
csv_path = folder / 'L1_L2_L3_names_only.csv'
json_path = folder / 'L1_L2_L3_names_only.json'

# Original display rows 84-522 (the header is row 1) are curated in the three-column CSV.
# The JSON hierarchy can restore the same names and order when rebuilding a missing CSV.
display_section = slice(84 - 2, 522 - 1)
revised_categories = {(row['L1'], row['L2']) for row in rows[display_section]}
published = None
if csv_path.is_file():
    with csv_path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['L1', 'L2', 'L3']:
            raise ValueError('Unexpected columns in the published name catalog')
        published = list(reader)
elif json_path.is_file():
    with json_path.open(encoding='utf-8-sig') as stream:
        groups = json.load(stream)
    published = [
        {'L1': l1, 'L2': l2, 'L3': name}
        for l1, sections in groups.items()
        for l2, names in sections.items()
        for name in names
    ]
if published is not None:
    rows[display_section] = [row for row in published if (row['L1'], row['L2']) in revised_categories]
assert all(all(row.values()) for row in rows)

serialized = io.StringIO(newline='')
writer = csv.DictWriter(serialized, fieldnames=['L1', 'L2', 'L3'])
writer.writeheader()
writer.writerows(rows)
csv_data = serialized.getvalue().encode('utf-8-sig')
if not csv_path.exists() or csv_path.read_bytes() != csv_data:
    with NamedTemporaryFile(dir=folder, delete=False) as pending:
        pending_path = Path(pending.name)
    try:
        pending_path.write_bytes(csv_data)
        pending_path.replace(csv_path)
    finally:
        pending_path.unlink(missing_ok=True)

hierarchy = {}
for row in rows:
    hierarchy.setdefault(row['L1'], {}).setdefault(row['L2'], []).append(row['L3'])
markdown = []
for l1, groups in hierarchy.items():
    markdown.extend([f'# {l1}', ''])
    for l2, names in groups.items():
        markdown.extend([f'## {l2}', ''])
        markdown.extend('- ' + name for name in names)
        markdown.append('')
md_path = folder / 'L1_L2_L3_names_only.md'
md_path.write_text('\n'.join(markdown), encoding='utf-8')
json_path.write_text(json.dumps(hierarchy, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

with csv_path.open(encoding='utf-8-sig', newline='') as stream:
    exported = list(csv.DictReader(stream))
assert exported == rows
assert sum(len(names) for groups in hierarchy.values() for names in groups.values()) == len(rows)
assert sum(line.startswith('- ') for line in markdown) == len(rows)
assert all('TMORD.' not in p.read_text(encoding='utf-8-sig') for p in [csv_path, md_path, json_path])
print(json.dumps({'L3_names': len(rows), 'L2_groups': sum(map(len, hierarchy.values())), 'files': [str(p) for p in [md_path, csv_path, json_path]]}, indent=2))
