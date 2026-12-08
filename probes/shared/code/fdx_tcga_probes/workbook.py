"""Read the supplied simple XLSX without changing the training environment.

Support shared/inline strings and cached numeric values; reject formulas rather
than accidentally training on stale cached formula results. No Excel dependency.
"""
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile

NS = {'x': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
REL = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'


def read_sheet(path, sheet_name):
    with zipfile.ZipFile(path) as z:
        shared = []
        if 'xl/sharedStrings.xml' in z.namelist():
            shared = [''.join(n.text or '' for n in si.findall('.//x:t', NS))
                      for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('x:si', NS)]
        links = {r.attrib['Id']: r.attrib['Target']
                 for r in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
        sheets = ET.fromstring(z.read('xl/workbook.xml')).findall('x:sheets/x:sheet', NS)
        sheet = next((s for s in sheets if s.attrib['name'] == sheet_name), None)
        if sheet is None:
            raise ValueError(f'Missing sheet {sheet_name!r}')
        target = links[sheet.attrib['{' + REL + '}id']]
        target = target.lstrip('/') if target.startswith('/') else posixpath.normpath('xl/' + target)
        rows = []
        for row in ET.fromstring(z.read(target)).findall('x:sheetData/x:row', NS):
            values = {}
            for cell in row.findall('x:c', NS):
                if cell.find('x:f', NS) is not None:
                    raise ValueError(f'Formula in annotation cell {cell.attrib["r"]}')
                v = cell.find('x:v', NS)
                value = v.text if v is not None else ''
                if cell.attrib.get('t') == 's':
                    value = shared[int(value)]
                elif cell.attrib.get('t') == 'inlineStr':
                    value = ''.join(n.text or '' for n in cell.findall('.//x:t', NS))
                values[re.sub(r'\d+', '', cell.attrib['r'])] = value
            if values:
                rows.append(values)
        header = rows[0]
        if len(set(header.values())) != len(header) or any(not s for s in header.values()):
            raise ValueError('Missing or duplicate annotation column name')
        return [{name: row.get(col, '') for col, name in header.items()} for row in rows[1:]]
