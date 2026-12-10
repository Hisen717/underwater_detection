from pathlib import Path
import json

out = Path(r'.\exp_results\duo_colorfix')
result_file = out / 'colorfix_results.json'

if result_file.exists():
    r = json.loads(result_file.read_text())
    print('RESULTS FOUND:')
    for k, v in r.items():
        c4  = v.get('core4', None)
        m50 = v.get('mAP50', None)
        if c4 is not None:
            print(f'  {k}: core4={c4:.4f}  mAP50={m50:.4f}')
        else:
            print(f'  {k}: ERROR={v.get("error","?")}')
else:
    print('No results json found.')
    if out.exists():
        print('Dirs present:', [d.name for d in sorted(out.iterdir())])
        gw = out / 'images_gw'
        if gw.exists():
            print(f'images_gw count: {len(list(gw.glob("*")))}')
    else:
        print('Output dir does not exist yet.')
