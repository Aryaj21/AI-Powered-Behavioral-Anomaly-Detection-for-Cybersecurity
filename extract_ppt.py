import zipfile
import xml.etree.ElementTree as ET

pptx_path = r'C:\Users\DELL\Downloads\IDEA_Presentation_Format.pptx'
z = zipfile.ZipFile(pptx_path)

ns = {
    'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
    'p': 'http://schemas.openxmlformats.org/presentationml/2006/main',
    'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
}

slides = [f for f in z.namelist() if f.startswith('ppt/slides/slide') and f.endswith('.xml')]
print(f'Total slides: {len(slides)}')

for s in sorted(slides):
    root = ET.fromstring(z.read(s))
    texts = []
    for t in root.iter('{http://schemas.openxmlformats.org/drawingml/2006/main}t'):
        if t.text:
            texts.append(t.text)
    print(f'\n--- {s} ---')
    print(' | '.join(texts))

print('\n\n--- Slide layouts ---')
layouts = [f for f in z.namelist() if f.startswith('ppt/slideLayouts/') and f.endswith('.xml')]
for l in sorted(layouts):
    root = ET.fromstring(z.read(l))
    texts = []
    for t in root.iter('{http://schemas.openxmlformats.org/drawingml/2006/main}t'):
        if t.text:
            texts.append(t.text)
    print(f'\n--- {l} ---')
    print(' | '.join(texts))
