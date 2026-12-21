"""Build the two self-contained, offline material experiments."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent


def build():
    s=(ROOT/'bench.template.html').read_text(encoding='utf-8')
    for tag,src in [('ENGINE','workshop.js'),('MEASURE','measure.js'),('JOIN','join.js')]:
        marker='/*__'+tag+'__*/'
        js=(ROOT/src).read_text(encoding='utf-8')
        assert s.count(marker)==1 and '</script>' not in js.lower()
        s=s.replace(marker,js)
    out=ROOT/'results'
    out.mkdir(exist_ok=True)
    page=out/'材料工坊.html'
    page.write_text(s,encoding='utf-8')
    print(page.name, page.stat().st_size)

    template=(ROOT/'bridge.template.html').read_text(encoding='utf-8')
    data=(out/'bridge_witness.json').read_text(encoding='utf-8').strip()
    assert template.count('/*__WITNESS__*/') == 1 and '</script>' not in data.lower()
    assert len(json.loads(data)['cases'])==64
    figure=out/'六处缺口.html'
    figure.write_text(template.replace('/*__WITNESS__*/', data),encoding='utf-8')
    print(figure.name, figure.stat().st_size)


if __name__=='__main__':
    build()
