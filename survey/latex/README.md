# 具身智能综述 LaTeX 稿件

主文件是 [survey.tex](survey.tex)。正文、TikZ 图和 BibTeX 数据分别在 [body.tex](body.tex)、[figures.tex](figures.tex) 和 [references.bib](references.bib)。

版式参照《计算机学报》的 XeLaTeX 投稿样例，采用 A4 双栏、中英文题名与摘要、连续图表编号和 GB/T 7714 顺序编码引用。源文件使用 CTeX 实现。作者和单位字段待填，位于主文件导言区。 [排版参考](https://www.overleaf.com/latex/templates/latextemplet-cjc-xelatex/ybmmymncrrmw)

在本目录用 TeX Live 编译。

```powershell
xelatex -halt-on-error survey.tex
bibtex survey
xelatex -halt-on-error survey.tex
xelatex -halt-on-error survey.tex
```

也可以用 Tectonic 一次编译。首次运行会下载宏包和字体。

```powershell
tectonic survey.tex
```

## 引用核对

25 篇文献均在正文引用。10 项出版 DOI 来自 Crossref，其他 15 项采用 DataCite 登记的 arXiv 版本 DOI。文献类型与 DOI 所指版本对应。本稿的实验数值属于被引用论文，取杯场景和节末的对照实验用于说明与提出研究问题。

| 正文比较 | 核对依据 |
|---|---|
| 动态高斯的参数化和输出 | Wu 等人的 4DGS、Dynamic 3D Gaussians、原生四维高斯和 PhysGaussian |
| 条件去噪、动作分词与连续流场 | Diffusion Policy、Flow Matching、π₀、OpenVLA 和 FAST |
| 想象训练、潜空间规划与联合生成 | DreamerV3、V-JEPA 2、Cosmos Policy 和 DreamZero |
| 中间信息能否用于失败诊断 | SayCan、ECoT、Revisiting ECoT 与 CoT 忠实性研究 |

