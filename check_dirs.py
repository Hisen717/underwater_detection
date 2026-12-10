from pathlib import Path

det = Path(r'.')
for sub in ['data', 'dataset', 'images', 'test', 'val', 'DUO', 'duo_converted',
            'urpc', 'URPC', 'train']:
    p = det / sub
    if p.exists():
        jpgs = list(p.rglob('*.jpg'))
        pngs = list(p.rglob('*.png'))
        total = len(jpgs) + len(pngs)
        sample = [x.name for x in (jpgs + pngs)[:3]]
        print(f'{sub}: {total} images, sample={sample}')

# Also check for any turbid/real folders
for pat in ['*uieb*', '*turbid*', '*enhance*', '*real*']:
    hits = list(det.rglob(pat))[:5]
    if hits:
        print(f'Pattern {pat}: {[str(h) for h in hits]}')
