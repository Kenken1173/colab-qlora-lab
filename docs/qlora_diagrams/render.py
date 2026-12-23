import re,json,subprocess,sys,base64,io,unicodedata
from PIL import Image
def wrap(s,n=25):
 lines=[]; l=""
 for tok in re.findall(r'[\x00-\x7F]+|[^\x00-\x7F]',s):
  parts=re.findall(r'\S+\s*|\s+',tok) if tok.isascii() else [tok]
  for p in parts:
   count=lambda v:sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in v)
   if l and count(l+p)>n: lines.append(l.rstrip());l=p.lstrip()
   else:l+=p
 if l:lines.append(l.rstrip())
 return '\n'.join(lines)
def q(s):return json.dumps(s,ensure_ascii=False)
def render(src):
 lines=src.splitlines()
 ids={}; edges=[]; clusters={}; cur=None; members={}
 atom=r'([A-Za-z]\w*)(?:\["([^"]*)"\])?'
 for line in lines[1:]:
  line=line.strip()
  if not line:continue
  if line.startswith('subgraph '):
   m=re.fullmatch(r'subgraph '+atom,line);assert m,line
   cur=m[1];clusters[cur]=m[2];members[cur]=[];continue
  if line=='end':cur=None;continue
  p=re.match(atom,line);assert p,line
  left=p[1]
  if p[2] is not None:ids[left]=p[2]
  if cur and left not in members[cur] and not any(left in v for v in members.values()) and p[2] is not None:members[cur].append(left)
  pos=p.end()
  while pos<len(line):
   e=re.match(r'\s*(-->|-\.\->)(?:\|"([^"]*)"\|)?\s*'+atom,line[pos:]);assert e,(line,pos)
   right=e[3]
   if e[4] is not None:ids[right]=e[4]
   if cur and e[4] is not None and right not in members[cur]:members[cur].append(right)
   edges.append((left,right,e[1],e[2]));left=right;pos+=e.end()
  assert pos==len(line)
 d=['digraph {','graph [rankdir=TB,bgcolor="#ffffff",pad="0.2",nodesep="0.14",ranksep="0.36",dpi=160,fontname="Noto Sans CJK JP",fontsize=12];','node [shape=box,style="rounded,filled",fillcolor="#e8f1fb",color="#47739c",fontname="Noto Sans CJK JP",fontcolor="#172d45",fontsize=12,margin="0.12,0.09"];','edge [color="#526b83",fontname="Noto Sans CJK JP",fontcolor="#334e68",fontsize=10,arrowsize=0.7];']
 for k,label in clusters.items():
  d.append(f'subgraph cluster_{k} {{ label={q(wrap(label,36))}; labelloc={"b" if k=="Merge" else "t"}; style="rounded,filled"; color="#b3c7d8"; fillcolor="#f2f7fb";')
  for node in members[k]:d.append(f'"{node}";')
  d.append('}')
 for k,v in ids.items():d.append(f'"{k}" [label={q(wrap(v,18 if len(ids)>13 else 25))}];')
 for a,b,style,label in edges:
  assert a in ids and b in ids,(a,b)
  d.append(f'"{a}" -> "{b}" [style={"dashed" if style=="-.->" else "solid"}'+(f',label={q(wrap(label,22))}' if label else '')+'];')
 # Stack independent clusters vertically for mobile viewing; invisible links do not add semantic edges.
 if clusters:
  ms=list(members.values())
  for x,y in zip(ms,ms[1:]):d.append(f'"{x[-1]}" -> "{y[0]}" [style=invis,minlen=2];')
 d.append('}')
 p=subprocess.run(['dot','-Tpng'],input='\n'.join(d).encode(),capture_output=True,check=True)
 im=Image.open(io.BytesIO(p.stdout)).convert('RGB').quantize(colors=64)
 buf=io.BytesIO();im.save(buf,format='PNG',optimize=True)
 return buf.getvalue(),len(ids),len(edges),im.size

if __name__ == "__main__":
 from pathlib import Path
 root = Path(__file__).resolve().parent
 for source in sorted(root.glob("*.mmd")):
  output, nodes, edges, size = render(source.read_text(encoding="utf-8"))
  source.with_suffix(".png").write_bytes(output)
  print(f"{source.stem}: {nodes} nodes, {edges} edges, {size}")
