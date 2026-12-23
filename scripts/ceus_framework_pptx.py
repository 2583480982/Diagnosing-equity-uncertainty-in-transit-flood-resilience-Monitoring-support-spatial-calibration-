"""Convert the approved framework SVG into native, editable PowerPoint objects."""
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from PIL import ImageFont
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Pt


ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / 'manuscript' / 'Fig'
SVG = FIG / 'Fig_method_framework_draft.svg'
OUT = FIG / 'Fig_method_framework_editable.pptx'
XLINK = '{http://www.w3.org/1999/xlink}href'
EMU_PER_PT = 12700
TOKEN = re.compile(r'[MLCQZmlcqz]|[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?')
FONT_DIR = Path('C:/Windows/Fonts')


def tag(node):
    return node.tag.rsplit('}', 1)[-1]


def style(node):
    return dict(tuple(p.strip() for p in clause.split(':', 1))
                for clause in node.get('style', '').split(';') if ':' in clause)


def oxml(name, **attrs):
    el = OxmlElement(name)
    for k, v in attrs.items():
        el.set(k, str(v))
    return el


def emu(value):
    return round(value * EMU_PER_PT)


def path_commands(data, dx=0, dy=0):
    """The Matplotlib source emits absolute move, line, quadratic and cubic commands."""
    tokens = TOKEN.findall(data)
    sizes = {'M': 2, 'L': 2, 'Q': 4, 'C': 6, 'Z': 0}
    commands = []
    i = 0
    while i < len(tokens):
        op = tokens[i].upper()
        assert op in sizes, tokens[i]
        assert tokens[i].isupper() or op == 'Z', 'Unexpected relative path'
        n = sizes[op]
        coords = [float(v) for v in tokens[i+1:i+1+n]]
        points = [(coords[j]+dx, coords[j+1]+dy) for j in range(0,n,2)]
        commands.append((op, points))
        i += 1+n
    return commands


def color_fill(parent, value, opacity=1):
    if value == 'none':
        parent.append(oxml('a:noFill'))
        return
    assert re.fullmatch(r'#[0-9a-fA-F]{6}', value), value
    fill = oxml('a:solidFill')
    color = oxml('a:srgbClr', val=value[1:].upper())
    if opacity < 1:
        color.append(oxml('a:alpha', val=round(opacity*100000)))
    fill.append(color)
    parent.append(fill)


def native_path(slide, svg_path, attributes, name, dx=0, dy=0):
    commands = path_commands(svg_path, dx, dy)
    points = [p for _, coords in commands for p in coords]
    x0, y0 = min(p[0] for p in points), min(p[1] for p in points)
    x1, y1 = max(p[0] for p in points), max(p[1] for p in points)
    w, h = max(emu(x1-x0), 1), max(emu(y1-y0), 1)
    sp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, emu(x0), emu(y0), w, h)
    sp.name = name
    # Remove the default PowerPoint shape style: its theme supplies unwanted shadows.
    for child in list(sp._element):
        if tag(child)=='style':
            sp._element.remove(child)
    props = sp._element.spPr
    for child in list(props):
        if tag(child) != 'xfrm':
            props.remove(child)
    # Real custom geometry retains Bézier control points for PowerPoint Edit Points.
    geom = oxml('a:custGeom')
    for sub in ('a:avLst', 'a:gdLst', 'a:ahLst', 'a:cxnLst'):
        geom.append(oxml(sub))
    geom.append(oxml('a:rect', l='l', t='t', r='r', b='b'))
    path_list = oxml('a:pathLst')
    path = oxml('a:path', w=w, h=h, fill='norm', stroke='1', extrusionOk='0')
    ppt_commands = {'M':'a:moveTo', 'L':'a:lnTo', 'Q':'a:quadBezTo', 'C':'a:cubicBezTo', 'Z':'a:close'}
    for op, coords in commands:
        cmd = oxml(ppt_commands[op])
        for x,y in coords:
            cmd.append(oxml('a:pt', x=emu(x-x0), y=emu(y-y0)))
        path.append(cmd)
    path_list.append(path)
    geom.append(path_list)
    props.append(geom)

    opacity = float(attributes.get('opacity', 1))
    fill = attributes.get('fill', '#000000')
    color_fill(props, fill, opacity*float(attributes.get('fill-opacity', 1)))
    stroke = attributes.get('stroke', 'none')
    stroke_width = float(attributes.get('stroke-width', 1))
    cap = {'round':'rnd','square':'sq','butt':'flat'}.get(attributes.get('stroke-linecap'), 'flat')
    ln = oxml('a:ln', w=max(emu(stroke_width),1), cap=cap)
    color_fill(ln, stroke, opacity*float(attributes.get('stroke-opacity', 1)))
    if stroke != 'none' and 'stroke-dasharray' in attributes:
        values = [float(v) for v in re.split(r'[,\s]+', attributes['stroke-dasharray']) if v]
        assert len(values)%2==0
        dash = oxml('a:custDash')
        for d,gap in zip(values[::2],values[1::2]):
            dash.append(oxml('a:ds', d=max(1,round(d/stroke_width*100000)),
                             sp=max(1,round(gap/stroke_width*100000))))
        ln.append(dash)
    join = attributes.get('stroke-linejoin','round')
    ln.append(oxml({'round':'a:round','bevel':'a:bevel','miter':'a:miter'}[join]))
    props.append(ln)
    props.append(oxml('a:effectLst'))
    return sp


def native_text(slide, node):
    attributes = style(node)
    value = node.text or ''
    assert value
    size = float(attributes['font-size'].removesuffix('px'))
    bold = attributes.get('font-weight') in ('700','bold')
    x, y = float(node.get('x',0)), float(node.get('y',0))
    transform = node.get('transform','')
    if transform.startswith('translate'):
        tx,ty = map(float,re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?',transform))
        x += tx
        y += ty
    elif transform:
        assert transform.startswith('rotate(-0 ') or transform.startswith('rotate(0 '), transform

    font = ImageFont.truetype(str(FONT_DIR/('arialbd.ttf' if bold else 'arial.ttf')),round(size*40))
    width = font.getlength(value)/40 + size*.8
    anchor = attributes.get('text-anchor','start')
    left = {'start':x,'middle':x-width/2,'end':x-width}[anchor]
    # Compensate for SVG baseline coordinates versus a top-anchored PPT text box.
    top = y-size*.93
    shape = slide.shapes.add_textbox(emu(left),emu(top),emu(width),emu(size*1.55))
    shape.name = f'Text: {value}'
    tf=shape.text_frame
    tf.clear();tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
    tf.word_wrap=False;tf.vertical_anchor=MSO_ANCHOR.TOP
    p=tf.paragraphs[0]
    p.alignment={'start':PP_ALIGN.LEFT,'middle':PP_ALIGN.CENTER,'end':PP_ALIGN.RIGHT}[anchor]
    p.space_before=p.space_after=Pt(0)
    p.line_spacing=1.0
    run=p.add_run();run.text=value
    run.font.name='Arial';run.font.bold=bold;run.font.size=Pt(size)
    from pptx.dml.color import RGBColor
    run.font.color.rgb=RGBColor.from_string(attributes.get('fill','#000000')[1:].upper())
    return shape


def main():
    root=ET.parse(SVG).getroot()
    _,_,width,height=map(float,root.get('viewBox').split())
    definitions={e.get('id'):e for e in root.iter() if e.get('id')}
    deck=Presentation()
    deck.slide_width=emu(width);deck.slide_height=emu(height)
    slide=deck.slides.add_slide(deck.slide_layouts[6])
    index=0

    def walk(node, parent_name='Figure'):
        nonlocal index
        kind=tag(node)
        if kind in ('defs','metadata','style','clipPath'):
            return
        name=node.get('id') or parent_name
        if kind=='path':
            index+=1
            native_path(slide,node.get('d'),style(node),f'Vector {index}: {name}')
        elif kind=='use':
            reference=definitions[node.get(XLINK)[1:]]
            assert tag(reference)=='path'
            attrs={**style(reference),**style(node)}
            index+=1
            native_path(slide,reference.get('d'),attrs,f'Vector {index}: {name}',
                        float(node.get('x',0)),float(node.get('y',0)))
        elif kind=='text':
            native_text(slide,node)
        elif kind in ('svg','g'):
            assert not node.get('transform'), node.attrib
            for child in node:
                walk(child,name)
        else:
            raise ValueError(f'Unsupported SVG node: {kind}')

    walk(root)
    assert len(slide.shapes)==index+52
    deck.save(OUT)
    print(f'Saved {OUT.name}: {len(slide.shapes)} native objects ({index} vector shapes, 52 text boxes)')


if __name__=='__main__':main()
