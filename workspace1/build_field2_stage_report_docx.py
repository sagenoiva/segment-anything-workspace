#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the concise Chinese stage report for the field2 experiments."""

import json
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


PROJECT = Path(__file__).resolve().parents[1]
SKILL_SCRIPTS = Path(
    r"C:\Users\MECHREV\.codex\plugins\cache"
    r"\openai-primary-runtime\documents\26.826.12353"
    r"\skills\documents\scripts"
)
if str(SKILL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SKILL_SCRIPTS))
from table_geometry import apply_table_geometry  # noqa: E402


BLUE = RGBColor(0x2E, 0x74, 0xB5)
DARK_BLUE = RGBColor(0x1F, 0x4D, 0x78)
GRAY = RGBColor(0x66, 0x6F, 0x7A)


def set_run_font(run, size=None, bold=None, color=None):
    run.font.name = "Calibri"
    run._element.get_or_add_rPr().rFonts.set(
        qn("w:eastAsia"),
        "Microsoft YaHei",
    )
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color is not None:
        run.font.color.rgb = color


def set_paragraph_spacing(
    paragraph,
    before=0,
    after=6,
    line=1.10,
):
    paragraph.paragraph_format.space_before = Pt(before)
    paragraph.paragraph_format.space_after = Pt(after)
    paragraph.paragraph_format.line_spacing = line


def configure_styles(doc):
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(
        qn("w:eastAsia"),
        "Microsoft YaHei",
    )
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.10
    for name, size, color, before, after in [
        ("Heading 1", 16, BLUE, 16, 8),
        ("Heading 2", 13, BLUE, 12, 6),
        ("Heading 3", 12, DARK_BLUE, 8, 4),
    ]:
        style = styles[name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(
            qn("w:eastAsia"),
            "Microsoft YaHei",
        )
        style.font.size = Pt(size)
        style.font.color.rgb = color
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    fld_char_1 = OxmlElement("w:fldChar")
    fld_char_1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = " PAGE "
    fld_char_2 = OxmlElement("w:fldChar")
    fld_char_2.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char_1)
    run._r.append(instr_text)
    run._r.append(fld_char_2)
    set_run_font(run, 9, color=GRAY)


def shade_cell(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def style_table(table, header_fill="F2F4F7"):
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    header_row = table.rows[0]
    tr_pr = header_row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tr_pr.append(tbl_header)
    for row_index, row in enumerate(table.rows):
        for cell in row.cells:
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for paragraph in cell.paragraphs:
                set_paragraph_spacing(paragraph, 0, 0, 1.05)
                for run in paragraph.runs:
                    set_run_font(
                        run,
                        9.5,
                        bold=(row_index == 0),
                    )
            if row_index == 0:
                shade_cell(cell, header_fill)


def add_table(doc, headers, rows, widths_dxa, caption):
    table = doc.add_table(rows=1, cols=len(headers))
    for index, value in enumerate(headers):
        table.rows[0].cells[index].text = str(value)
    for values in rows:
        cells = table.add_row().cells
        for index, value in enumerate(values):
            cells[index].text = str(value)
    style_table(table)
    apply_table_geometry(
        table,
        widths_dxa,
        table_width_dxa=9360,
        indent_dxa=120,
        cell_margins_dxa={
            "top": 80,
            "bottom": 80,
            "start": 120,
            "end": 120,
        },
    )
    caption_paragraph = doc.add_paragraph()
    set_paragraph_spacing(caption_paragraph, 3, 6, 1.0)
    run = caption_paragraph.add_run(caption)
    set_run_font(run, 9, color=GRAY)
    return table


def add_figure(doc, path, width_inches, caption):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(2)
    picture = paragraph.add_run().add_picture(
        str(path),
        width=Inches(width_inches),
    )
    picture._inline.docPr.set("descr", caption)
    picture._inline.docPr.set("title", caption)
    picture._inline.docPr.set("name", caption)
    caption_paragraph = doc.add_paragraph()
    caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_paragraph_spacing(caption_paragraph, 0, 8, 1.0)
    run = caption_paragraph.add_run(caption)
    set_run_font(run, 9, color=GRAY)


def add_bullet(doc, text):
    paragraph = doc.add_paragraph(style="List Bullet")
    paragraph.paragraph_format.left_indent = Inches(0.5)
    paragraph.paragraph_format.first_line_indent = Inches(-0.25)
    paragraph.paragraph_format.space_after = Pt(8)
    paragraph.paragraph_format.line_spacing = 1.167
    run = paragraph.add_run(text)
    set_run_font(run, 10.5)


def add_status_callout(doc, text):
    table = doc.add_table(rows=1, cols=1)
    cell = table.rows[0].cells[0]
    cell.text = text
    shade_cell(cell, "EAF2F8")
    style_table(table, header_fill="EAF2F8")
    apply_table_geometry(
        table,
        [9360],
        table_width_dxa=9360,
        indent_dxa=180,
        cell_margins_dxa={
            "top": 120,
            "bottom": 120,
            "start": 180,
            "end": 180,
        },
    )
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def main():
    corrected = PROJECT / "workspace26_final_corrected"
    resolution = json.loads(
        (
            corrected
            / "resolution_analysis"
            / "resolution_impact.json"
        ).read_text(encoding="utf-8")
    )
    model = json.loads(
        (
            corrected
            / "model"
            / "metrics.json"
        ).read_text(encoding="utf-8")
    )
    validation_pixel = json.loads(
        (
            corrected
            / "validation_evaluation"
            / "pixel_accuracy_details.json"
        ).read_text(encoding="utf-8")
    )["pixel_metrics"]
    base_p4 = json.loads(
        (
            corrected
            / "evaluation"
            / "base_p4"
            / "evaluation_details.json"
        ).read_text(encoding="utf-8")
    )["supported_gt_excluding_255"]["metrics"]
    hsi13_p4 = json.loads(
        (
            corrected
            / "evaluation"
            / "hsi13_p4"
            / "evaluation_details.json"
        ).read_text(encoding="utf-8")
    )["supported_gt_excluding_255"]["metrics"]
    refinement = json.loads(
        (
            PROJECT
            / "workspace24_hsi_13_refine"
            / "test_prediction"
            / "refinement_details.json"
        ).read_text(encoding="utf-8")
    )
    gat_result = json.loads(
        (
            PROJECT
            / "workspace27_sam_gat"
            / "final_result.json"
        ).read_text(encoding="utf-8")
    )
    region_metrics = json.loads(
        (
            corrected
            / "validation_evaluation"
            / "regions"
            / "region_metrics.json"
        ).read_text(encoding="utf-8")
    )

    doc = Document()
    configure_styles(doc)
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    add_page_number(section.footer.paragraphs[0])

    title = doc.add_paragraph()
    title.paragraph_format.space_before = Pt(0)
    title.paragraph_format.space_after = Pt(4)
    run = title.add_run("农田识别与 SAM 多层级分类阶段报告")
    set_run_font(run, 22, bold=True, color=DARK_BLUE)
    subtitle = doc.add_paragraph()
    subtitle.paragraph_format.space_after = Pt(14)
    run = subtitle.add_run(
        "10m SAM 对象、40m 72 波段高光谱与 field2 四区域  |  2026-10-22"
    )
    set_run_font(run, 10, color=GRAY)

    add_status_callout(
        doc,
        "阶段结论：使用 final\\filed2-4final\\GT.shp 后，p4 独立测试的"
        "像素准确率为 70.13%，宏 F1 为 49.996%。将 final 中 p1-p4 "
        "全部标注合并后按标注组 90/10 训练，10%留出集像素准确率为 "
        f"{100*validation_pixel['pixel_accuracy']:.2f}%，宏 F1 为 "
        f"{100*validation_pixel['pixel_macro_f1']:.2f}%。",
    )

    doc.add_heading("1. 数据与任务", level=1)
    doc.add_paragraph(
        "研究区共使用 25 个 10m 瓦片。SAM 采用 pred_iou=0.7、"
        "stability=0.4、crop layers=2 自动生成对象掩码。高光谱为 72 波段，"
        "实际像素大小为 46.478×43.910m（约 2041m²）。"
    )
    doc.add_paragraph(
        "农田类别中，1 表示有作物覆盖的农田，3 表示裸露农田。"
        "其余类别保留，但不作为本次 1/3 光谱分析的重点。"
    )
    add_bullet(doc, "field2p1：396 个标注面")
    add_bullet(doc, "field2p2：494 个标注面")
    add_bullet(doc, "field2p3：1,220 个标注面")
    add_bullet(
        doc,
        "field2p4：来自 final\\filed2-4final\\GT.shp，2,160 个有效标注面，"
        "另排除 1 个 255 面",
    )

    doc.add_heading("2. 10m SAM 对象与 40m 高光谱的分辨率影响", level=1)
    doc.add_paragraph(
        "将每个 10m 掩码像元中心转换到高光谱坐标网格后统计其覆盖的粗像元。"
        "结果显示，大田块通常有十余个独立高光谱像元，但小对象存在明显的信息"
        "不足。"
    )
    all_masks = resolution["all_masks"]
    labeled_masks = resolution["labeled_masks"]
    add_table(
        doc,
        ["对象集合", "数量", "<1个高光谱像元", "无独占高光谱像元"],
        [
            [
                "全部SAM掩码",
                all_masks["masks"],
                f'{100*all_masks["below_1_hsi_pixel"]/all_masks["masks"]:.2f}%',
                f'{all_masks["share_no_unique_pct"]:.2f}%',
            ],
            [
                "有标签掩码",
                labeled_masks["masks"],
                f'{100*labeled_masks["below_1_hsi_pixel"]/labeled_masks["masks"]:.2f}%',
                f'{labeled_masks["share_no_unique_pct"]:.2f}%',
            ],
            [
                "类别1",
                resolution["class_1"]["masks"],
                f'{100*resolution["class_1"]["below_1_hsi_pixel"]/resolution["class_1"]["masks"]:.2f}%',
                f'{resolution["class_1"]["share_no_unique_pct"]:.2f}%',
            ],
            [
                "类别3",
                resolution["class_3"]["masks"],
                f'{100*resolution["class_3"]["below_1_hsi_pixel"]/resolution["class_3"]["masks"]:.2f}%',
                f'{resolution["class_3"]["share_no_unique_pct"]:.2f}%',
            ],
        ],
        [2800, 1600, 2480, 2480],
        "表1  10m SAM 掩码对粗分辨率高光谱像元的支持情况。",
    )
    doc.add_paragraph(
        "影响主要有两点：第一，面积不足一个粗像元的对象没有独立光谱样本；"
        "第二，没有独占粗像元的多对象共享同一光谱值，分类器无法依靠高光谱"
        "将它们在光谱上区分。"
    )
    add_figure(
        doc,
        corrected
        / "resolution_analysis"
        / "resolution_impact.png",
        5.9,
        "图1  不同类型掩码缺少独立高光谱像元的比例。",
    )

    doc.add_page_break()
    doc.add_heading("3. 类别 1/3 的敏感波段", level=1)
    doc.add_paragraph(
        "以原始训练集 1/3 掩码计算每个波段均值和标准差的 Cohen's d。"
        "最强响应集中在第33-46波段，单波段最强的为43、41、44。"
    )
    band_rows = [
        ["Top 3 均值", "43, 41, 44", "3", "81.98%", "81.63%"],
        ["Top 6 均值+标准差", "43,41,44,40,39,38", "12", "83.41%", "83.09%"],
        [
            "Top 12 均值+标准差",
            "33-45中的前12个",
            "24",
            "84.85%",
            "84.62%",
        ],
        ["全部72波段", "1-72", "144", "88.20%", "87.997%"],
    ]
    add_table(
        doc,
        ["输入组合", "波段", "维度", "验证准确率", "验证宏F1"],
        band_rows,
        [2400, 3000, 1000, 1480, 1480],
        "表2  类别1/3高光谱专家在不同波段组合下的验证表现。",
    )
    doc.add_paragraph(
        "三波段输入明显不足；增加波段后性能持续提高，完整72波段最优。"
        "因此最终采用144维全波段均值+标准差，而不是只使用三个波段。"
    )
    add_figure(
        doc,
        PROJECT
        / "workspace24_hsi_13_refine"
        / "band_sensitivity.png",
        6.4,
        "图2  类别1与类别3的逐波段区分能力。",
    )

    doc.add_heading("4. 模型与验证", level=1)
    doc.add_heading("4.1 多层级 SAM + SLCA", level=2)
    doc.add_paragraph(
        "从 patch embedding、Transformer block 1/8/16/24/32 和 neck 提取"
        "多层特征，每层做掩码内加权均值+最大值，再使用局部跨层门控、"
        "通道注意力和跨来源自注意力融合。高光谱使用独立门控分支。"
    )
    add_bullet(doc, "特征维度：16,016")
    add_bullet(doc, "参数量：2,576,685")
    add_bullet(doc, "原划分：workspace15 训练/验证，field2p4 独立测试")
    add_bullet(doc, "全标签划分：field2p1-p4 合并，按标注组90/10")

    add_table(
        doc,
        ["评估集与方式", "对象准确率", "对象宏F1", "像素准确率", "像素宏F1"],
        [
            [
                "原划分 p4 独立测试",
                "-",
                "-",
                f"{100*base_p4['accuracy']:.2f}%",
                f"{100*base_p4['macro_f1']:.2f}%",
            ],
            [
                "全标签 10%留出",
                f'{100*model["validation_metrics"]["accuracy"]:.2f}%',
                f'{100*model["validation_metrics"]["macro_f1"]:.2f}%',
                f'{100*validation_pixel["pixel_accuracy"]:.2f}%',
                f'{100*validation_pixel["pixel_macro_f1"]:.2f}%',
            ],
        ],
        [2600, 1600, 1600, 1780, 1780],
        "表3  多层级 SAM+SLCA 的区域结果。",
    )
    doc.add_heading("4.2 类别1/3高光谱校正", level=2)
    doc.add_paragraph(
        "只用高光谱训练类别1/3专家。验证集二类准确率为88.20%，"
        "基础模型在真实1/3掩码上的准确率为80.86%。但基础模型对其自身已经"
        "判为1/3的掩码准确率已达90.86%，因此采用0.85置信度阈值保守校正。"
    )
    add_table(
        doc,
        ["p4指标", "基础模型", "1/3高光谱校正", "变化"],
        [
            [
                "像素准确率",
                f"{100*base_p4['accuracy']:.3f}%",
                f"{100*hsi13_p4['accuracy']:.3f}%",
                f"{100*(hsi13_p4['accuracy']-base_p4['accuracy']):+.3f}pp",
            ],
            [
                "像素宏F1",
                f"{100*base_p4['macro_f1']:.3f}%",
                f"{100*hsi13_p4['macro_f1']:.3f}%",
                f"{100*(hsi13_p4['macro_f1']-base_p4['macro_f1']):+.3f}pp",
            ],
            [
                "类别1 F1",
                f"{100*base_p4['per_class']['1']['f1']:.3f}%",
                f"{100*hsi13_p4['per_class']['1']['f1']:.3f}%",
                f"{100*(hsi13_p4['per_class']['1']['f1']-base_p4['per_class']['1']['f1']):+.3f}pp",
            ],
            [
                "类别3 F1",
                f"{100*base_p4['per_class']['3']['f1']:.3f}%",
                f"{100*hsi13_p4['per_class']['3']['f1']:.3f}%",
                f"{100*(hsi13_p4['per_class']['3']['f1']-base_p4['per_class']['3']['f1']):+.3f}pp",
            ],
        ],
        [2600, 2200, 2500, 2060],
        "表4  p4 上类别1/3高光谱校正前后结果。",
    )
    add_figure(
        doc,
        corrected
        / "validation_evaluation"
        / "pixel_validation_confusion_matrix.png",
        4.9,
        "图3  全标签90/10留出集的像素级混淆矩阵。",
    )
    doc.add_heading("4.3 邻接图注意力 GAT", level=2)
    doc.add_paragraph(
        "将每个 SAM 掩码作为图节点，以两像素边界邻接和四个最近邻对象建边，"
        "在冻结的 384 维 SLCA 融合嵌入上训练两层四头稀疏 GAT。训练和验证"
        "使用各自诱导子图，消息不会跨划分传播。"
    )
    add_table(
        doc,
        ["指标", "基础 SLCA", "SLCA+GAT"],
        [
            [
                "验证对象宏F1",
                f'{100*gat_result["validation"]["base_macro_f1"]:.2f}%',
                f'{100*gat_result["validation"]["gat_macro_f1"]:.2f}%',
            ],
            [
                "验证像素宏F1",
                f'{100*gat_result["validation"]["base_pixel_macro_f1"]:.2f}%',
                f'{100*gat_result["validation"]["gat_pixel_macro_f1"]:.2f}%',
            ],
            [
                "p4像素准确率",
                f'{100*gat_result["p4_test"]["base_accuracy"]:.2f}%',
                f'{100*gat_result["p4_test"]["gat_accuracy"]:.2f}%',
            ],
            [
                "p4像素宏F1",
                f'{100*gat_result["p4_test"]["base_macro_f1"]:.3f}%',
                f'{100*gat_result["p4_test"]["gat_macro_f1"]:.3f}%',
            ],
        ],
        [2600, 3380, 3380],
        "表5  基础 SLCA 与邻接 GAT 的验证和 p4 测试对比。",
    )
    doc.add_paragraph(
        "GAT 在验证集大幅提高类别均衡性，但 p4 略低于无图模型，说明邻接上下文"
        "对同域对象很有效，但图结构跨区域迁移存在域偏移。当前最终模型仍保留"
        "无图 SLCA，GAT 作为验证集最优的对照方案。"
    )

    doc.add_page_break()
    doc.add_heading("5. 典型场景与整幅专题图", level=1)
    doc.add_paragraph(
        "典型场景以 tile_r007_c005 为例，同时展示40m高光谱三波段、"
        "10m人工类别、SAM对象掩码和模型预测，便于检查分辨率差异和边界贴合。"
    )
    add_figure(
        doc,
        corrected
        / "typical_samples"
        / "tile_r007_c005_typical_scene.png",
        6.5,
        "图4  tile_r007_c005 典型场景四联图。",
    )
    doc.add_paragraph(
        "25个field2瓦片的全部10,093个SAM对象完成预测后，以人工标注优先、"
        "模型预测补齐标注外区域，形成3072×3072完整专题图。"
    )
    add_figure(
        doc,
        corrected
        / "thematic"
        / "visualization"
        / "overlay_60pct.png",
        6.3,
        "图5  人工标注+模型预测的整幅专题图叠加。",
    )
    doc.add_heading("5.1 四个区域分幅结果", level=2)
    doc.add_paragraph(
        "按 field2p1、p2、p3、p4 的实际标注范围分别裁切并保留600m缓冲，"
        "得到四幅独立专题图。图中人工标注优先，标注外由模型补齐。"
    )
    add_figure(
        doc,
        corrected
        / "regions"
        / "four_regions_contact_sheet.png",
        6.4,
        "图6  field2p1-p4 四区域专题图汇总。",
    )
    add_table(
        doc,
        ["区域", "像素准确率", "像素平衡准确率", "像素宏F1", "评估像元"],
        [
            [
                source,
                f'{100*region_metrics[source]["accuracy"]:.2f}%',
                f'{100*region_metrics[source]["balanced_accuracy"]:.2f}%',
                f'{100*region_metrics[source]["macro_f1"]:.2f}%',
                region_metrics[source]["evaluated_pixels"],
            ]
            for source in ("field2p1", "field2p2", "field2p3", "field2p4")
        ],
        [2200, 1700, 1900, 1600, 1960],
        "表6  四区域10%留出组的像素级评价。",
    )
    add_figure(
        doc,
        corrected
        / "validation_evaluation"
        / "regions"
        / "four_region_confusions.png",
        6.4,
        "图7  field2p1-p4 四区域像素级混淆矩阵。",
    )

    doc.add_heading("6. 结论与下一步", level=1)
    add_bullet(
        doc,
        "多层级 SAM 特征比只使用 neck 更能保持田块边界、纹理和中间层结构，"
        "原划分 p4 宏F1从43.14%提高到49.996%。",
    )
    add_bullet(
        doc,
        "10m对象映射到40m高光谱时，约四分之一掩码没有独占光谱像元；"
        "这是小对象分类不稳定的重要客观原因。",
    )
    add_bullet(
        doc,
        "类别1/3可由高光谱明显区分，完整72波段优于三波段和少量组合。"
        "但基础模型已判为1/3的样本大多正确，保守校正是小幅正增益。",
    )
    add_bullet(
        doc,
        "待新增四位人员标注补充后，将按同一流程合并训练，并再次输出"
        "标注外预测、典型场景、混淆矩阵和最终专题图。",
    )

    output = (
        corrected
        / "report"
        / "农田识别与SAM多层级分类阶段报告.docx"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.core_properties.title = "农田识别与SAM多层级分类阶段报告"
    doc.core_properties.subject = "10m SAM对象与40m高光谱农田分类"
    doc.core_properties.author = "Codex"
    doc.save(output)
    print(output)


if __name__ == "__main__":
    main()
