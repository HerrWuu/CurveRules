"""只渲染说明书中的已有 SVG。没有原始采样数组时，不重建序列或进行推理。"""

import base64
from html import unescape
from io import BytesIO
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image
from resvg_py import svg_to_bytes

ROOT = Path(__file__).resolve().parent
MANUAL = ROOT / '拧紧过程特征说明书_V1.00_20261215.html'
OUTPUT = ROOT / 'examples' / 'observed'
SVG = re.compile(r'<img\b[^>]*src="data:image/svg\+xml;base64,([^"]+)"')
TITLE = {
    0: '正常两步拧紧', 4: '第一步扭矩跌落', 5: '终拧阶段扭矩跌落',
    14: '扭矩反复跌落与恢复', 15: '低斜率平台', 16: '终拧尾段变软',
}


def read_figures(source):
    """按原卡片编号提取图、示例读数、样本别名和状态，不按图形猜标签。"""
    cards = dict(re.findall(r'<article class="feature-card" id="f-(\d+)">(.*?)</article>',
                            source, flags=re.S))
    images = {0: SVG.search(source).group(1)}
    metadata = {}
    for number in (4, 5, 10, 11, 14, 15, 16):
        card = cards[str(number)]
        reading = re.search(r'<div class="readout">.*?<b>(.*?)</b><small>(.*?)</small>',
                            card, flags=re.S)
        value, sample = map(unescape, reading.groups())
        metadata[number] = (value.removesuffix(' —'), sample)
        images[number] = SVG.search(card).group(1)
    reference = re.search(r'<div class="cap">示例 <b>(\d+)</b> · (.*?) · 曲线已按峰值对齐', source)
    curve_id, source_group = reference.groups()
    if metadata[10][1] != metadata[11][1] or not metadata[10][1].endswith(source_group):
        raise ValueError('停枪衰减与停枪转角的样本来源不一致')
    metadata[0] = (f'停枪回落 {metadata[10][0]}   /   转角 {metadata[11][0]}',
                   f'{curve_id} · {source_group}')
    for n in TITLE:
        # 原 SVG 保留图中的全部路径、坐标、读数以及原作者的颜色标注。
        svg = base64.b64decode(images[n], validate=True).decode('utf-8')
        png = svg_to_bytes(svg_string=svg, dpi=216, skip_system_fonts=True, background='white')
        value, sample = metadata[n]
        if n:
            feature = re.search(r'<h3>(.*?)</h3>', cards[str(n)]).group(1)
            value = f'{unescape(feature)} = {value}'
        yield n, (bytes(png), sample, value)


def comparison(figures, numbers, name):
    """只在原图外增加来源信息；不裁剪坐标、不重绘曲线、不添加检测结果。"""
    fig = plt.figure(figsize=(11, 12.2), facecolor='#EEF3F8', dpi=180)
    fig.text(.033, .966, '拧紧过程  /  说明书实测曲线', fontsize=17, weight='bold', color='#19344E')
    fig.text(.965, .966, '原图及原标签  ·  非本次算法判定', ha='right', color='#476079', fontsize=11)
    for i, n in enumerate(numbers):
        png, sample, value = figures[n]
        alias, group, status = sample.rsplit(' · ', 2)
        color = {'NORM': '#00766E', 'RISK': '#995A0B', 'NG': '#B33522'}[status]
        top = .940 - .451 * i
        fig.text(.036, top - .023, TITLE[n], color='#132D49', fontsize=15, weight='bold')
        fig.text(.965, top - .022, value, color='#19344E', fontsize=12, ha='right')
        fig.text(.036, top - .051, f'{status}    /    {group}    /    {alias}', color=color,
                 fontsize=11, weight='bold')
        fig.text(.965, top - .051, '总览图' if n == 0 else f'说明书特征 {n:02}',
                 fontsize=10.5, ha='right', color='#476079')
        ax = fig.add_axes([.023, top - .429, .954, .364])
        ax.imshow(Image.open(BytesIO(png)))
        ax.set_axis_off()
    fig.text(.034, .015, '来源：《拧紧过程特征说明书 V1.00》  ·  2026-12-15',
             color='#476079', fontsize=10)
    fig.savefig(OUTPUT / f'{name}.png')
    plt.close(fig)


def main():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    cjk = next((name for name in ('Hiragino Sans GB', 'PingFang SC', 'Microsoft YaHei',
                'Noto Sans CJK SC', 'Arial Unicode MS', 'SimHei') if name in installed), None)
    if not cjk:
        raise RuntimeError('请安装支持中文的字体，例如 Noto Sans CJK SC')
    plt.rcParams['font.family'] = ['DejaVu Sans', cjk]
    figures = dict(read_figures(MANUAL.read_text(encoding='utf-8')))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    for n, (png, sample, value) in figures.items():
        (OUTPUT / f'original_{n:02}.png').write_bytes(png)
        print(f'{n:02}   {sample}   {value}')
    comparison(figures, (0, 5), 'stop_vs_drop')
    comparison(figures, (14, 15), 'oscillation_and_plateau')
    comparison(figures, (4, 16), 'early_drop_and_softening')


if __name__ == '__main__':
    main()
