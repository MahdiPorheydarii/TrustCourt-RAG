"""Draw the controlled reader only. Run with the v9 matplotlib environment."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Polygon
from matplotlib.path import Path as MplPath

mpl.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "pdf.compression": 9})
ink, faint, blue, brick = "#1b2a35", "#53646e", "#155469", "#8a4730"
fig, ax = plt.subplots(figsize=(7.5, 3.40))
fig.subplots_adjust(0, 0, 1, 1)
ax.set(xlim=(0,750), ylim=(340,0))
ax.axis("off")

def label(x,y,s,size=9,weight="normal",color=ink,align="left"):
    ax.text(x,y,s,fontsize=size,fontweight=weight,color=color,ha=align,va="center")

def box(x,y,w,h,accent,title,items):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=6",
                 facecolor="#f6f8f8", edgecolor=accent, linewidth=1.05))
    label(x+12,y+17,title,10.6,"bold",accent)
    ax.plot([x+12,x+w-12],[y+30,y+30],color=accent,alpha=.42,lw=.7)
    for i,line in enumerate(items): label(x+12,y+45+16*i,line,8.8)

def path(points,color=ink,arrow=True,dotted=False):
    curve=MplPath(points,[MplPath.MOVETO]+[MplPath.LINETO]*(len(points)-1))
    ax.add_patch(FancyArrowPatch(path=curve,arrowstyle="-|>" if arrow else "-",
                 mutation_scale=9,lw=1.05,color=color,linestyle=":" if dotted else "-"))

label(10,13,"CONTROLLED READER",9.2,"bold",blue)
label(10,37,"Question + prior turns",9.1,"bold")
label(10,54,"Router resolves procedure, group and date",8.7)
label(376,37,"Fictional provision index",9.1,"bold")
label(376,54,"Text, source offsets, dates, scope and override links",8.7)
path([(115,64),(115,78)],blue)
path([(367,45),(340,45),(340,67),(189,67),(189,78)],blue)
box(10,79,216,87,blue,"Retrieve passages",["BM25 + character trigrams","Reciprocal rank fusion"])
box(263,79,232,87,blue,"Extract and resolve",["Match clauses and verify spans","Apply scope, date and overrides"])
box(532,79,208,87,brick,"Judge and stop",["One surviving value?","Applicability known?"])
path([(226,121),(262,121)])
path([(495,121),(531,121)])
path([(624,166),(624,193),(116,193),(116,167)],blue)
ax.add_patch(Rectangle((193,183),367,19,color="white",zorder=3))
label(376,193,"Countersearch or repair  ·  up to three searches in total",8.5,"bold",blue,"center")
path([(722,166),(722,216),(697,216)],brick)
label(687,217,"Cited answer / abstain",9.1,"bold",brick,"right")
label(10,238,"RECORDED DURING THE RUN",8,"bold",faint)
label(10,257,"Hits → candidate spans → applicability and overrides → decision",8.6)
path([(428,259),(476,259)],faint)
label(485,240,"SCORED AFTER THE RUN",8,"bold",faint)
label(485,257,"Join decisions to frozen targets",8.6)
ax.plot([10,740],[273,273],color="#b8c3c8",lw=.65)
for x,w,s in [(10,167,"Neural reranker"),(188,167,"Learned NLI")]:
    ax.add_patch(FancyBboxPatch((x,285),w,32,boxstyle="round,pad=0,rounding_size=5",
        facecolor="white",edgecolor=faint,linewidth=1,linestyle=(0,(4,3))))
    label(x+w/2,301,s,8.9,"normal",faint,"center")
label(375,292,"Solid modules ran in the controlled experiment.",8.4)
label(375,308,"Dashed modules are proposed extensions.",8.4)
fig.savefig(Path(__file__).with_name("controller.pdf"),metadata={"CreationDate":None,"ModDate":None})
