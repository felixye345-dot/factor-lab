"""Conservative static dependency check for project Python sources."""
import ast
import sys
from src.stdlib_io import ROOT,OUT,dump,filehash

def audit():
    modules=set()
    violations=[]
    files={}
    for path in sorted(p for directory in ('src','tests') for p in (ROOT/directory).rglob('*.py')):
        rel=path.relative_to(ROOT).as_posix()
        files[rel]=filehash(path)
        tree=ast.parse(path.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            names=[]
            if isinstance(node,ast.Import):
                names=[a.name for a in node.names]
            if isinstance(node,ast.ImportFrom):
                names=[node.module or '']
                if any(a.name in ('__import__','import_module') for a in node.names):
                    violations.append([rel,node.lineno,'dynamic import'])
            if (isinstance(node,ast.Name) and node.id in ('__import__','eval','exec') or
                isinstance(node,ast.Attribute) and node.attr in ('__import__','import_module')):
                violations.append([rel,node.lineno,'dynamic execution'])
            for name in names:
                top=name.split('.')[0]
                if top in ('src','tests') and (ROOT/PathForModule(name)).exists():
                    continue
                if top not in sys.stdlib_module_names or top=='importlib':
                    violations.append([rel,node.lineno,name])
                modules.add(name)
    return dict(python=sys.version,files=files,imports=sorted(modules),roots=sorted({m.split('.')[0] for m in modules}),
                violations=violations)

def PathForModule(name):
    return name.replace('.','/')+'.py' if '.' in name else name

if __name__=='__main__':
    result=audit()
    dump(OUT/'libraries_ast_audit.json',result)
    assert not result['violations']
    print(result['imports'])