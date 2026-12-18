import re,json
items=json.load(open(__import__('os').path.join(__import__('os').path.dirname(__file__),'bibitems.json')))
items['efron1994bootstrap']='B. Efron and R. J. Tibshirani, \\textit{An Introduction to the Bootstrap}. New York, NY, USA: Chapman \\& Hall/CRC, 1994.'
h=open('src/head.tex').read(); b=open('src/body.tex').read()
order=[]
for m in re.finditer(r'\\cite\{([^}]*)\}',b):
    for k in m.group(1).split(','):
        k=k.strip()
        if k not in order: order.append(k)
sh={'Proc. IEEE International Conference on Robotics and Automation (ICRA)':'Proc. IEEE ICRA','Proc. IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)':'Proc. IEEE/RSJ IROS','Proc. International Conference on Machine Learning (ICML)':'Proc. ICML','Proc. Robotics: Science and Systems (RSS)':'Proc. RSS','Advances in Neural Information Processing Systems (NeurIPS)':'Proc. NeurIPS','Proc. AAAI Conference on Artificial Intelligence':'Proc. AAAI','Proc. IEEE Symposium Series on Computational Intelligence (SSCI)':'Proc. IEEE SSCI','Proc. International Conference on Methods and Models in Automation and Robotics (MMAR)':'Proc. MMAR','IEEE Robotics and Automation Letters':'IEEE RA-L'}
bib='\\begin{thebibliography}{99}\n\\footnotesize\n'
for k in order:
    t=items[k]
    for x,y in sh.items(): t=t.replace(x,y)
    bib+=f'\\bibitem{{{k}}} {t}\n'
bib+='\\end{thebibliography}\n\\end{document}\n'
open('main.tex','w').write(h+'\n'+b+'\n'+bib)
