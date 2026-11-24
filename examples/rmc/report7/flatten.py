import re, sys, os
d=sys.argv[1]; s=open(os.path.join(d,'main.tex')).read()
s=re.sub(r'\\input\{(\w+)\}', lambda m: open(os.path.join(d, m.group(1)+'.tex')).read(), s)
open(sys.argv[2],'w').write(s)
