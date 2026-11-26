"""Plot the checked grid policy trajectory from the JSON result."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

here = Path(__file__).resolve().parents[1]
data = json.loads((here/'results/robot_python.json').read_text(encoding='utf8'))
fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
values=np.array(data['values']).reshape(14,20,4).min(axis=2).astype(float)
values[values>=1_000_000]=np.nan
field=ax.imshow(values,origin='lower',extent=(-.5,19.5,-.5,13.5),cmap='YlGnBu',alpha=.65)
fig.colorbar(field,ax=ax,label='Minimum cost over headings (s)',shrink=.8)
for x in range(20):
    for y in range(14):
        if (x == 9 and y <= 10 and y != 7) or (x == 14 and y >= 3 and y != 10):
            ax.add_patch(patches.Rectangle((x-.5,y-.5),1,1,color='#555555'))
path=data['path']
ax.plot([p[0] for p in path], [p[1] for p in path],color='#1762a5',linewidth=2,label='Bellman policy')
ax.scatter([path[0][0]],[path[0][1]],c='#25823b',s=80,label='Start',zorder=3)
ax.scatter([path[-1][0]],[path[-1][1]],c='#b02b2b',s=80,marker='*',label='Goal',zorder=3)
ax.set(xlim=(-.5,19.5),ylim=(-.5,13.5),xlabel='x (grid cells)',ylabel='y (grid cells)')
ax.set_aspect('equal');ax.set_xticks(range(0,20,2));ax.set_yticks(range(0,14,2));ax.grid(alpha=.2);ax.legend(loc='upper left')
fig.savefig(here.parents[2]/'figures/ch03/robot_path.png',dpi=220)
