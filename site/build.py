"""python build.py model.json [--demo]  ->  index.html"""
import sys,json
m=json.load(open(sys.argv[1]))
if '--demo' in sys.argv: m['demo']=1
s=open('src.html').read(); a,b=s.index('/*MODEL*/'),s.index('/*END*/')
open('index.html','w').write(s[:a]+json.dumps(m,separators=(',',':')).replace('</','<\\/')+s[b+7:])
